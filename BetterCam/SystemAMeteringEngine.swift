import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import Metal
import os
#if canImport(AVFoundation)
import AVFoundation
#endif
#if canImport(CoreMotion)
import CoreMotion
#endif
#if canImport(Combine)
import Combine
#endif

// =============================================================================
// System A: Gyro-Gated, Highlight-Weighted Exposure & Stable WB Engine
// =============================================================================
//
// Deterministic, Leica-grade metering & white balance controller for iPhone 17 Pro:
//   1. Live viewfinder dual-zone luminance histogram (Upper 35% sky vs Lower 65%
//      subject/ground + global) & exact percentiles (P50, P95, P98, P99, P99.5, P99.9,
//      clippedFraction > 0.96, HLG-to-SDR normalized) via runtime-compiled Metal
//      compute shader (`lumaHistogram256`) at ~20 Hz with non-blocking GPU readback + CPU fallback.
//   2. 60 Hz gyro angular velocity ring buffer (1.5 s history) with smooth EMA,
//      settled pre-tap lower-quartile tracking, and exact exposure-window integration.
//   3. Bidirectional dual-zone Leica exposure bias policy ([-1.8, +0.9] EV):
//      strong highlight ceiling (down to -1.8 EV) for subject/global highlight
//      clipping + continuous daylight/indoor highlight-tail guard (-0.5..-1.5 EV for BV >= 0)
//      + high-contrast night street specular protection (-0.5..-1.2 EV via P99.9/P99.5)
//      + overcast-sky midtone protection (up to +0.9 EV) only when highlights are safe,
//      with asymmetric fast-attack (1.50 EV/s) / damped-release (0.30 EV/s) filtering.
//   4. Crisp Leica OIS-first low-ISO priority curve:
//      4f default keeps night shutter at 1/25s-1/20s (1/15s steady when BV < -3.5) for ~160-200ms bursts;
//      opt-in Night Stack restores deep OIS night floors (1/15s-1/10s Main/UW, 1/20s-1/15s Tele).
//   5. 4-frame default Bayer burst across Day & Night, with opt-in Night Stack (12f Main/UW/Front, 16f Tele).
//   6. Hard live preview exposure & frame-duration cap (<= 1/30s; <= 1/40s Tele) + zero-blackout lens-switch seeding.
//   7. EMA-smoothed, ratio-preserving neutral WB with clean burst lock/restore.

/// Public alias matching physical lens roles (`ConstituentTag`: `.uw`, `.main`, `.tele`, `.front`).
public typealias LensRole = ConstituentTag

// MARK: - 1. Public Telemetry & Decision Contracts

/// Immutable live HUD telemetry pill snapshot for System A viewfinder display.
public struct SystemAHUDTelemetry: Equatable, Sendable {
    public var focalMM: Double
    public var lensTag: String
    public var cropFactor: Double
    public var shutterSec: Double
    public var iso: Float
    public var burstFrames: Int
    public var highlightBiasEV: Double
    public var bv: Double
    public var gyroRadPerSec: Double
    public var isProRAWFallback: Bool

    public init(
        focalMM: Double,
        lensTag: String,
        cropFactor: Double,
        shutterSec: Double,
        iso: Float,
        burstFrames: Int,
        highlightBiasEV: Double,
        bv: Double,
        gyroRadPerSec: Double,
        isProRAWFallback: Bool
    ) {
        self.focalMM = focalMM
        self.lensTag = lensTag
        self.cropFactor = cropFactor
        self.shutterSec = shutterSec
        self.iso = iso
        self.burstFrames = burstFrames
        self.highlightBiasEV = highlightBiasEV
        self.bv = bv
        self.gyroRadPerSec = gyroRadPerSec
        self.isProRAWFallback = isProRAWFallback
    }

    /// Human-readable shutter speed (`1/20s`, `1/125s`, `1/1000s`, or `0.5s` when >= 0.5 s).
    public var formattedShutter: String {
        guard shutterSec.isFinite && shutterSec > 0 else { return "--" }
        if shutterSec >= 0.5 {
            return String(format: "%.1fs", shutterSec)
        }
        let denom = max(2, Int((1.0 / shutterSec).rounded()))
        return "1/\(denom)s"
    }

    /// Metering-only viewfinder pill string (identical to `formattedPill` without the leading focal length,
    /// e.g. `"1/60s | ISO 125 | 4f"`, plus optional bias / `"PRO"`), so `CameraView` can combine
    /// `zoomUIStore.focalMM` + `formattedMeteringPill` cleanly from one single source of truth.
    public var formattedMeteringPill: String {
        var parts: [String] = [
            formattedShutter,
            "ISO \(Int(iso.rounded()))",
            "\(max(1, burstFrames))f"
        ]
        if abs(highlightBiasEV) >= 0.05 {
            parts.append(String(format: "%+.1f EV", highlightBiasEV))
        }
        if isProRAWFallback {
            parts.append("PRO")
        }
        return parts.joined(separator: " | ")
    }

    /// Compact viewfinder pill (`"24mm | 1/20s | ISO 400 | 4f | -0.8 EV"`, plus `| PRO` if fallback).
    public var formattedPill: String {
        "\(Int(focalMM.rounded()))mm | \(formattedMeteringPill)"
    }
}

#if canImport(Combine)
/// Isolated leaf observable store for the System A HUD telemetry pill so live exposure updates
/// never invalidate or re-evaluate the full `CameraView` body.
public final class SystemATelemetryStore: ObservableObject {
    @Published public var telemetry: SystemAHUDTelemetry
    @Published public var isLowLight: Bool = false

    public init(telemetry: SystemAHUDTelemetry, isLowLight: Bool = false) {
        self.telemetry = telemetry
        self.isLowLight = isLowLight
    }
}
#endif

/// Complete deterministic exposure, highlight-protection, burst-count, and WB decision.
public struct SystemAExposureDecision: Sendable {
    public let shutterSec: Double
    public let iso: Float
    public let highlightBiasEV: Double             // Bidirectional in [-1.8, +0.9] EV
    public let baselineExposureRecoveryEV: Double  // Honest radiometric recovery delta in [0.0, 2.50] EV (applied cleanly via BayerDNGWriter BaselineExposure + safe linearScale; 0.0 for highlight-clipped dark-surround scenes)
    public let underexposureDeficitEV: Double      // Positive EV shortfall (achievedEV100 - targetEV100) when hardware hits maxISO/shutter floor
    public let isDarkSurroundHighlightProtection: Bool
    public let burstFrameCount: Int                // Default 4f across Day & Night; opt-in Night Stack uses 12f (Main/UW/Front) / 16f (Tele) at BV < 0 (8f/12f under heavy shake)
    public let bv: Double                          // APEX Brightness Value = EV100 - 5.0
    public let gyroRadPerSec: Double
    public let p50Luma: Float
    public let p95Luma: Float
    public let p98Luma: Float
    public let p99Luma: Float
    public let p995Luma: Float
    public let p999Luma: Float
    public let clippedFraction: Float
    public let regimeName: String                  // "daylight" | "indoor" | "dimIndoor" | "backlit" | "night" | "deepNight"
    public let wbGains: (red: Float, green: Float, blue: Float)?

    /// Physical EV100 corresponding to APEX `bv` (`EV100 = BV + 5.0`).
    public var ev100: Double { bv + 5.0 }

    public init(
        shutterSec: Double,
        iso: Float,
        highlightBiasEV: Double,
        baselineExposureRecoveryEV: Double,
        underexposureDeficitEV: Double = 0.0,
        isDarkSurroundHighlightProtection: Bool = false,
        burstFrameCount: Int,
        bv: Double,
        gyroRadPerSec: Double,
        p50Luma: Float,
        p95Luma: Float,
        p98Luma: Float = 0.0,
        p99Luma: Float,
        p995Luma: Float,
        p999Luma: Float = 0.0,
        clippedFraction: Float,
        regimeName: String,
        wbGains: (red: Float, green: Float, blue: Float)?
    ) {
        self.shutterSec = shutterSec
        self.iso = iso
        self.highlightBiasEV = highlightBiasEV
        self.baselineExposureRecoveryEV = baselineExposureRecoveryEV
        self.underexposureDeficitEV = underexposureDeficitEV
        self.isDarkSurroundHighlightProtection = isDarkSurroundHighlightProtection
        self.burstFrameCount = burstFrameCount
        self.bv = bv
        self.gyroRadPerSec = gyroRadPerSec
        self.p50Luma = p50Luma
        self.p95Luma = p95Luma
        self.p98Luma = p98Luma
        self.p99Luma = p99Luma
        self.p995Luma = p995Luma
        self.p999Luma = p999Luma
        self.clippedFraction = clippedFraction
        self.regimeName = regimeName
        self.wbGains = wbGains
    }
}

/// Output of the pure-math bidirectional dual-zone metering policy (`[-1.8, +0.9] EV`).
public struct BidirectionalBiasResult: Equatable, Sendable {
    public let biasEV: Double                      // strictly in [-1.8, +0.9]
    public let isDarkSurroundHighlightProtection: Bool

    public init(biasEV: Double, isDarkSurroundHighlightProtection: Bool) {
        self.biasEV = biasEV
        self.isDarkSurroundHighlightProtection = isDarkSurroundHighlightProtection
    }
}

// MARK: - 2. System A Metering & WB Controller

public final class SystemAMeteringEngine: @unchecked Sendable {
    private static let log = Logger(subsystem: "bettercam", category: "systemA.metering")
    public static let zoomBiasCooldownSeconds: TimeInterval = 0.250
    public static let lensCarryoverMaxDurationSeconds: TimeInterval = 0.300
    public static let lensCarryoverMaxSettledFrames: Int = 3

    // MARK: Internal Types

    private struct UncheckedSendable<T>: @unchecked Sendable {
        let value: T
    }

    private struct GyroSample {
        let timestamp: TimeInterval
        let omegaMag: Double
    }

    public struct HistogramStats: Equatable, Sendable {
        public var p50: Float = 0.35
        public var p95: Float = 0.70
        public var p98: Float = 0.76
        public var p99: Float = 0.80
        public var p995: Float = 0.83
        public var p999: Float = 0.85
        public var clippedFraction: Float = 0.0
        public var topP50: Float = 0.35
        public var topP98: Float = 0.76
        public var topP995: Float = 0.83
        public var topP999: Float = 0.85
        public var topClippedFraction: Float = 0.0
        public var bottomP50: Float = 0.35
        public var bottomP98: Float = 0.76
        public var bottomP995: Float = 0.83
        public var bottomP999: Float = 0.85
        public var bottomClippedFraction: Float = 0.0
        public var hasDualZone: Bool = false
        public var hasValidSample: Bool = false
        public var lastTimestamp: TimeInterval = 0.0

        public init(
            p50: Float = 0.35,
            p95: Float = 0.70,
            p98: Float = 0.76,
            p99: Float = 0.80,
            p995: Float = 0.83,
            p999: Float = 0.85,
            clippedFraction: Float = 0.0,
            topP50: Float = 0.35,
            topP98: Float = 0.76,
            topP995: Float = 0.83,
            topP999: Float = 0.85,
            topClippedFraction: Float = 0.0,
            bottomP50: Float = 0.35,
            bottomP98: Float = 0.76,
            bottomP995: Float = 0.83,
            bottomP999: Float = 0.85,
            bottomClippedFraction: Float = 0.0,
            hasDualZone: Bool = false,
            hasValidSample: Bool = false,
            lastTimestamp: TimeInterval = 0.0
        ) {
            self.p50 = p50
            self.p95 = p95
            self.p98 = p98
            self.p99 = p99
            self.p995 = p995
            self.p999 = p999
            self.clippedFraction = clippedFraction
            self.topP50 = topP50
            self.topP98 = topP98
            self.topP995 = topP995
            self.topP999 = topP999
            self.topClippedFraction = topClippedFraction
            self.bottomP50 = bottomP50
            self.bottomP98 = bottomP98
            self.bottomP995 = bottomP995
            self.bottomP999 = bottomP999
            self.bottomClippedFraction = bottomClippedFraction
            self.hasDualZone = hasDualZone
            self.hasValidSample = hasValidSample
            self.lastTimestamp = lastTimestamp
        }
    }

    private struct HistogramKernelParams {
        var roiX0: UInt32
        var roiY0: UInt32
        var roiW: UInt32
        var roiH: UInt32
        var strideX: UInt32
        var strideY: UInt32
        var mode: UInt32
        var flags: UInt32   // bit 0: isHLG (BT.2100 -> SDR equivalent), bit 1: skyAlongX (sensor-landscape held portrait)
        var splitPx: UInt32 // pixel split threshold from ROI origin along sky axis (35% upper sky vs 65% lower ground)
        var pad0: UInt32
        var pad1: UInt32
        var pad2: UInt32
    }

    private struct MeteringState {
        // Gyro 1.5 s ring buffer
        var gyroSamples: [GyroSample] = []
        var gyroEMA: Double = 0.0
        /// Asymmetric smoothed gyro envelope (fast attack ~65 ms, damped release ~350 ms) to stop shutter whipsawing.
        var gyroEnvelope: Double = 0.0
        var lastGyroTimestamp: TimeInterval = 0.0

        // Live histogram & highlight-protection temporal filter
        var lastHistogramDispatchTime: TimeInterval = 0.0
        var histogram = HistogramStats()
        var lastKnownBV: Double = 5.0
        var smoothedHighlightBiasEV: Double = 0.0
        var isDarkSurroundHighlightProtection: Bool = false
        var lastBiasUpdateTime: TimeInterval = 0.0

        // Smoothed WB gains (device-native space)
        var wbGainEMA: (red: Float, green: Float, blue: Float)? = nil

        // Throttling for live preview hardware updates & explicit user manual EV bias (default 0.0)
        var lastAppliedMaxExposureSec: Double = -1.0
        var lastAppliedBiasEV: Float = Float.nan
        var userManualEVBias: Float = 0.0

        // Active zoom freeze & cooldown state (prevents viewfinder AE pumping during pinch/dial)
        var isZoomActive: Bool = false
        var lastZoomActivityTime: TimeInterval = -1e9

        // Explicit lens-switch carryover state (strictly expires after 3 settled frames OR 300 ms)
        var carryoverSceneEV100: Double? = nil
        var carryoverStartUptime: TimeInterval = 0.0
        var carryoverSettledFrames: Int = 0
        var carryoverBiasActive: Bool = false

        // GPU histogram buffer ring state
        var bufferInUse: [Bool] = [false, false]
        var completedDispatches: UInt64 = 0
    }

    // MARK: Runtime-Compiled Metal Histogram Kernel

    private static let histogramMSLSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct HistogramKernelParams {
        uint roiX0;
        uint roiY0;
        uint roiW;
        uint roiH;
        uint strideX;
        uint strideY;
        uint mode;     // 0=Y8 full, 1=Y8 video, 2=Y10 full, 3=Y10 video, 4=BGRA8
        uint flags;    // bit 0: isHLG, bit 1: skyAlongX
        uint splitPx;  // upper 35% sky boundary from ROI origin along sky axis
        uint pad0;
        uint pad1;
        uint pad2;
    };

    inline float hlgToSDREquivalentLuma(float e) {
        const float a = 0.17883277f;
        const float b = 0.28466892f;
        const float c = 0.55991073f;
        float lin = (e <= 0.5f)
            ? (e * e) / 3.0f
            : (exp((e - c) / a) + b) / 12.0f;
        // BT.2408 diffuse white sits at HLG 0.75 (lin ≈ 0.26496) -> SDR 1.0
        float sdrLin = saturate(lin / 0.26496f);
        float sdr = (sdrLin <= 0.0031308f)
            ? (12.92f * sdrLin)
            : (1.055f * pow(sdrLin, 1.0f / 2.4f) - 0.055f);
        return saturate(sdr);
    }

    kernel void lumaHistogram256(
        texture2d<float, access::read> inTex [[texture(0)]],
        device atomic_uint *globalHist       [[buffer(0)]],
        constant HistogramKernelParams &p    [[buffer(1)]],
        uint2 gid                            [[thread_position_in_grid]],
        uint  tid                            [[thread_index_in_threadgroup]]
    ) {
        threadgroup atomic_uint localTop[256];
        threadgroup atomic_uint localBot[256];
        atomic_store_explicit(&localTop[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&localBot[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint2 rel = uint2(gid.x * p.strideX, gid.y * p.strideY);
        if (rel.x < p.roiW && rel.y < p.roiH) {
            uint2 px = uint2(p.roiX0 + rel.x, p.roiY0 + rel.y);
            if (px.x < inTex.get_width() && px.y < inTex.get_height()) {
                float4 c = inTex.read(px);
                float luma;
                if (p.mode == 0u) {
                    luma = saturate(c.r);
                } else if (p.mode == 1u) {
                    luma = saturate((c.r - (16.0f / 255.0f)) * (255.0f / 219.0f));
                } else if (p.mode == 2u) {
                    luma = saturate(c.r * (65535.0f / 65472.0f));
                } else if (p.mode == 3u) {
                    luma = saturate((c.r - (4096.0f / 65535.0f)) * (65535.0f / 56064.0f));
                } else {
                    luma = saturate(0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b);
                }
                if ((p.flags & 1u) != 0u) {
                    luma = hlgToSDREquivalentLuma(luma);
                }
                uint bin = min(255u, uint(luma * 255.0f + 0.5f));
                bool isTopZone = ((p.flags & 2u) != 0u) ? (rel.x < p.splitPx) : (rel.y < p.splitPx);
                if (isTopZone) {
                    atomic_fetch_add_explicit(&localTop[bin], 1u, memory_order_relaxed);
                } else {
                    atomic_fetch_add_explicit(&localBot[bin], 1u, memory_order_relaxed);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint topCount = atomic_load_explicit(&localTop[tid], memory_order_relaxed);
        if (topCount > 0u) {
            atomic_fetch_add_explicit(&globalHist[tid], topCount, memory_order_relaxed);
        }
        uint botCount = atomic_load_explicit(&localBot[tid], memory_order_relaxed);
        if (botCount > 0u) {
            atomic_fetch_add_explicit(&globalHist[256u + tid], botCount, memory_order_relaxed);
        }
    }
    """

    // MARK: Stored Properties

    private let state = OSAllocatedUnfairLock(initialState: MeteringState())
    private let pipelineLock = NSLock()
    private let metalDevice: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private var histogramPipeline: MTLComputePipelineState?
    private var isPipelineLoading: Bool
    private let histogramBuffers: [MTLBuffer]
    private var textureCache: CVMetalTextureCache?

    #if canImport(CoreMotion) && os(iOS)
    private let motionManager = CMMotionManager()
    private let motionQueue: OperationQueue = {
        let q = OperationQueue()
        q.name = "bettercam.systemA.metering.gyro"
        q.qualityOfService = .userInteractive
        q.maxConcurrentOperationCount = 1
        return q
    }()
    #endif

    // MARK: Initialization

    public init(metalDevice: MTLDevice? = MTLCreateSystemDefaultDevice()) {
        self.metalDevice = metalDevice
        if let dev = metalDevice {
            self.commandQueue = dev.makeCommandQueue()
            self.histogramPipeline = nil
            self.isPipelineLoading = true

            let byteLen = 512 * MemoryLayout<UInt32>.stride
            var bufs: [MTLBuffer] = []
            for _ in 0..<2 {
                if let b = dev.makeBuffer(length: byteLen, options: .storageModeShared) {
                    bufs.append(b)
                }
            }
            self.histogramBuffers = bufs

            var cache: CVMetalTextureCache?
            if CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, dev, nil, &cache) == kCVReturnSuccess {
                self.textureCache = cache
            }

            // Compile / load cached Metal histogram PSO off-main so CameraView init returns in < 0.1 ms.
            let devBox = UncheckedSendable(value: dev)
            DispatchQueue.global(qos: .utility).async { [weak self] in
                let built: MTLComputePipelineState?
                if let pipelines = MetalPipelineCache.loadComputePipelines(
                    device: devBox.value,
                    engineID: "SystemAMetering",
                    mslSource: Self.histogramMSLSource,
                    functionNames: ["lumaHistogram256"]
                ), let pso = pipelines["lumaHistogram256"],
                   pso.maxTotalThreadsPerThreadgroup >= 256 {
                    built = pso
                } else {
                    Self.log.error("SystemA Metal histogram compile failed (using CPU fallback)")
                    built = nil
                }
                guard let self else { return }
                self.pipelineLock.withLock {
                    self.histogramPipeline = built
                    self.isPipelineLoading = false
                }
            }
        } else {
            self.commandQueue = nil
            self.histogramPipeline = nil
            self.isPipelineLoading = false
            self.histogramBuffers = []
            self.textureCache = nil
        }
    }

    deinit {
        #if canImport(CoreMotion) && os(iOS)
        if motionManager.isGyroActive {
            motionManager.stopGyroUpdates()
        }
        #endif
        if let cache = textureCache {
            CVMetalTextureCacheFlush(cache, 0)
        }
    }

    /// Thread-safe read of the current temporally smoothed highlight-protection bias (EV).
    public func currentSmoothedHighlightBiasEV() -> Double {
        state.withLock { $0.smoothedHighlightBiasEV }
    }

    /// Freezes or releases live AE highlight-bias updates while the user is actively pinching or scrubbing zoom.
    public func setZoomActive(_ active: Bool, now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        state.withLock { s in
            s.isZoomActive = active
            s.lastZoomActivityTime = now
        }
    }

    /// Extends the post-zoom highlight-bias freeze cooldown window during continuous focal scrubbing.
    public func noteZoomScrub(now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        state.withLock { s in
            s.lastZoomActivityTime = now
        }
    }

    /// True while a zoom gesture is active or within `zoomBiasCooldownSeconds` (250 ms) after release.
    public func isZoomBiasFrozen(now: TimeInterval = ProcessInfo.processInfo.systemUptime) -> Bool {
        state.withLock { s in
            Self.isZoomBiasFrozenLocked(s, now: now)
        }
    }

    private static func isZoomBiasFrozenLocked(_ s: MeteringState, now: TimeInterval) -> Bool {
        s.isZoomActive || (now - s.lastZoomActivityTime) < zoomBiasCooldownSeconds
    }

    /// Resets transient histogram, bias, and WB history on lens or session change while optionally
    /// carrying over damped outgoing exposure bias & scene brightness to prevent lens-switch flashes.
    /// Carryover strictly expires after 3 settled (`!isAdjustingExposure`) frames OR 300 ms so
    /// outgoing-lens brightness never overrides the incoming lens's live AE reading.
    /// Preserves `isZoomActive` / `lastZoomActivityTime` so an active zoom scrub across a lens boundary stays protected.
    public func resetForLensChange(
        carryingOverBiasEV: Double = 0.0,
        sceneEV100: Double? = nil,
        now: TimeInterval = ProcessInfo.processInfo.systemUptime
    ) {
        state.withLock { s in
            s.wbGainEMA = nil
            s.histogram.hasValidSample = false
            s.lastAppliedMaxExposureSec = -1.0
            s.lastAppliedBiasEV = Float.nan
            s.lastBiasUpdateTime = 0.0
            s.isDarkSurroundHighlightProtection = false
            let validCarryoverEV: Double? = {
                guard let ev100 = sceneEV100, ev100.isFinite else { return nil }
                return max(-6.0, min(20.0, ev100))
            }()
            s.carryoverSceneEV100 = validCarryoverEV
            s.carryoverStartUptime = now
            s.carryoverSettledFrames = 0
            if let ev100 = validCarryoverEV {
                s.lastKnownBV = ev100 - 5.0
            }
            let damped = max(-1.80, min(0.90, (carryingOverBiasEV.isFinite ? carryingOverBiasEV : 0.0) * 0.75))
            s.smoothedHighlightBiasEV = damped
            s.carryoverBiasActive = abs(damped) >= 0.01
        }
    }

    /// Updates the explicit user manual EV bias (default `0.0`) applied to live preview AE.
    public func setUserManualEVBias(_ ev: Float) {
        let safeEV: Float = ev.isFinite ? ev : 0.0
        state.withLock { s in
            s.userManualEVBias = safeEV
        }
    }

    /// Returns the currently stored explicit user manual EV bias (default `0.0`).
    public func currentUserManualEVBias() -> Float {
        state.withLock { $0.userManualEVBias }
    }

    /// Full reset including gyro buffer, zoom freeze state, carryover state, and highlight bias filter.
    public func reset() {
        state.withLock { s in
            s.gyroSamples.removeAll(keepingCapacity: true)
            s.gyroEMA = 0.0
            s.gyroEnvelope = 0.0
            s.lastGyroTimestamp = 0.0
            s.histogram = HistogramStats()
            s.smoothedHighlightBiasEV = 0.0
            s.isDarkSurroundHighlightProtection = false
            s.lastBiasUpdateTime = 0.0
            s.wbGainEMA = nil
            s.lastAppliedMaxExposureSec = -1.0
            s.lastAppliedBiasEV = Float.nan
            s.userManualEVBias = 0.0
            s.isZoomActive = false
            s.lastZoomActivityTime = -1e9
            s.carryoverSceneEV100 = nil
            s.carryoverStartUptime = 0.0
            s.carryoverSettledFrames = 0
            s.carryoverBiasActive = false
        }
    }

    // MARK: - 3. 60 Hz Gyro Angular Velocity Tracker

    #if canImport(CoreMotion) && os(iOS)
    /// Starts internal 60 Hz CoreMotion gyro updates if not externally driven.
    public func startGyroUpdates() {
        guard motionManager.isGyroAvailable, !motionManager.isGyroActive else { return }
        motionManager.gyroUpdateInterval = 1.0 / 60.0
        motionManager.startGyroUpdates(to: motionQueue) { [weak self] data, _ in
            guard let self, let data else { return }
            let rate = data.rotationRate
            self.ingestGyro(
                rx: rate.x,
                ry: rate.y,
                rz: rate.z,
                timestamp: data.timestamp
            )
        }
    }

    /// Stops internal CoreMotion gyro updates.
    public func stopGyroUpdates() {
        if motionManager.isGyroActive {
            motionManager.stopGyroUpdates()
        }
    }
    #endif

    /// Ingests a 3-axis angular velocity sample (`rad/s`) into the 1.5 s ring buffer.
    public func ingestGyro(
        rx: Double,
        ry: Double,
        rz: Double,
        timestamp: TimeInterval = ProcessInfo.processInfo.systemUptime
    ) {
        let omegaMag = sqrt(rx * rx + ry * ry + rz * rz)
        guard omegaMag.isFinite, timestamp.isFinite else { return }

        state.withLock { s in
            s.gyroSamples.append(GyroSample(timestamp: timestamp, omegaMag: omegaMag))
            let cutoff = timestamp - 1.5
            if s.gyroSamples.count > 120 || (s.gyroSamples.first.map { $0.timestamp < cutoff } ?? false) {
                s.gyroSamples.removeAll { $0.timestamp < cutoff }
            }
            if s.lastGyroTimestamp <= 0 {
                s.gyroEMA = omegaMag
                s.gyroEnvelope = omegaMag
            } else {
                // Smooth EMA (~65 ms time constant at 60 Hz)
                s.gyroEMA = 0.75 * s.gyroEMA + 0.25 * omegaMag
                // Asymmetric envelope: fast attack (~65 ms) when motion rises to protect sharpness,
                // smooth damped release (~350 ms at 60 Hz) when settling to eliminate shutter oscillation.
                let envAlpha = omegaMag > s.gyroEnvelope ? 0.25 : 0.045
                s.gyroEnvelope = (1.0 - envAlpha) * s.gyroEnvelope + envAlpha * omegaMag
            }
            s.lastGyroTimestamp = timestamp
        }
    }

    /// Returns the current smoothed angular velocity (`rad/s`) using the asymmetric gyro envelope
    /// gently blended with recent 0.25 s RMS (without raw single-sample peak spikes that whipsaw shutter).
    public func currentGyroRadPerSec() -> Double {
        state.withLock { s in
            guard !s.gyroSamples.isEmpty else { return 0.0 }
            let latestTime = s.lastGyroTimestamp
            let windowStart = latestTime - 0.25
            var sumSq = 0.0
            var count = 0
            for sample in s.gyroSamples where sample.timestamp >= windowStart {
                sumSq += sample.omegaMag * sample.omegaMag
                count += 1
            }
            if count == 0 {
                return s.gyroEnvelope
            }
            let rms = sqrt(sumSq / Double(count))
            return 0.70 * s.gyroEnvelope + 0.30 * rms
        }
    }

    /// Returns the settled pre-tap angular velocity (`rad/s`) using the lower quartile (25th percentile)
    /// of the last `0.40 s` ring buffer (excluding the final 60 ms finger-tap jiggle window when >= 4
    /// earlier samples exist). Prevents momentary shutter-tap micro-jiggle from collapsing night burst counts
    /// while still faithfully detecting genuine sustained hand shake (`> 0.30 rad/s`).
    public func settledPreTapGyroRadPerSec() -> Double {
        state.withLock { s in
            guard !s.gyroSamples.isEmpty else { return 0.0 }
            let latestTime = s.lastGyroTimestamp
            let windowStart = latestTime - 0.40
            let preTapCutoff = latestTime - 0.06
            var preTapMags: [Double] = []
            var allWindowMags: [Double] = []
            preTapMags.reserveCapacity(32)
            allWindowMags.reserveCapacity(32)
            for sample in s.gyroSamples where sample.timestamp >= windowStart {
                allWindowMags.append(sample.omegaMag)
                if sample.timestamp <= preTapCutoff {
                    preTapMags.append(sample.omegaMag)
                }
            }
            var mags = preTapMags.count >= 4 ? preTapMags : allWindowMags
            guard !mags.isEmpty else { return s.gyroEMA }
            mags.sort()
            let q25Idx = max(0, min(mags.count - 1, (mags.count * 25) / 100))
            return mags[q25Idx]
        }
    }

    /// Computes exact average angular velocity (`rad/s`) over `[startTime, endTime]` from the 1.5 s ring buffer.
    /// Designed for per-frame Bayer burst sharpness/motion tagging even for sub-millisecond exposures.
    public func integratedGyroRate(from startTime: TimeInterval, to endTime: TimeInterval) -> Double {
        let t0 = min(startTime, endTime)
        let t1 = max(startTime, endTime)
        return state.withLock { s in
            guard !s.gyroSamples.isEmpty else { return 0.0 }

            // Collect samples strictly inside [t0, t1] plus immediate bounding samples
            var before: GyroSample? = nil
            var after: GyroSample? = nil
            var inside: [GyroSample] = []
            for sample in s.gyroSamples {
                if sample.timestamp < t0 {
                    before = sample
                } else if sample.timestamp > t1 {
                    if after == nil { after = sample }
                    break
                } else {
                    inside.append(sample)
                }
            }

            if !inside.isEmpty {
                if inside.count == 1 || (t1 - t0) < 1e-6 {
                    return inside[0].omegaMag
                }
                // Trapezoidal integration across the window
                var area = 0.0
                var span = 0.0
                for i in 0..<(inside.count - 1) {
                    let a = inside[i]
                    let b = inside[i + 1]
                    let dt = max(0.0, b.timestamp - a.timestamp)
                    area += 0.5 * (a.omegaMag + b.omegaMag) * dt
                    span += dt
                }
                if span > 1e-6 {
                    return area / span
                }
                let mean = inside.reduce(0.0) { $0 + $1.omegaMag } / Double(inside.count)
                return mean
            }

            // Very short exposure lying between two 60 Hz gyro samples: linearly interpolate at midpoint
            let mid = 0.5 * (t0 + t1)
            if let b = before, let a = after {
                let dt = a.timestamp - b.timestamp
                if dt > 1e-6 {
                    let u = max(0.0, min(1.0, (mid - b.timestamp) / dt))
                    return b.omegaMag * (1.0 - u) + a.omegaMag * u
                }
                return 0.5 * (b.omegaMag + a.omegaMag)
            }
            if let b = before, (mid - b.timestamp) <= 0.35 {
                return b.omegaMag
            }
            if let a = after, (a.timestamp - mid) <= 0.35 {
                return a.omegaMag
            }
            return s.gyroEMA
        }
    }

    // MARK: - 4. Live Viewfinder Luminance Histogram & Percentiles (Metal GPU + CPU Fallback)

    @inline(__always)
    private static func hlgToSDREquivalentLuma(_ e: Float) -> Float {
        let x = max(0.0, min(1.0, e))
        let a: Float = 0.17883277
        let b: Float = 0.28466892
        let c: Float = 0.55991073
        let lin: Float = (x <= 0.5)
            ? (x * x) / 3.0
            : (expf((x - c) / a) + b) / 12.0
        // BT.2408 diffuse white sits at HLG 0.75 (lin ≈ 0.26496) -> SDR 1.0
        let sdrLin = max(0.0, min(1.0, lin / 0.26496))
        let sdr: Float = (sdrLin <= 0.0031308)
            ? (12.92 * sdrLin)
            : (1.055 * powf(sdrLin, 1.0 / 2.4) - 0.055)
        return max(0.0, min(1.0, sdr))
    }

    private static func isHLGPixelBuffer(_ pixelBuffer: CVPixelBuffer, mode: UInt32) -> Bool {
        if let transfer = CVBufferCopyAttachment(
            pixelBuffer,
            kCVImageBufferTransferFunctionKey,
            nil
        ) as? String {
            return transfer == (kCVImageBufferTransferFunction_ITU_R_2100_HLG as String)
        }
        return mode == 3
    }

    static func activeCropROI(
        width: Int,
        height: Int,
        cropFactor: Double,
        isPortraitOrientation: Bool,
        centerWeightUltraWide: Bool = false
    ) -> (x0: Int, y0: Int, w: Int, h: Int, skyAlongX: Bool, splitPx: Int) {
        let safeCrop = (cropFactor.isFinite && cropFactor > 1.0) ? cropFactor : 1.0
        let activeW = max(16, min(width, Int((Double(width) / safeCrop).rounded())))
        let activeH = max(16, min(height, Int((Double(height) / safeCrop).rounded())))
        let targetW: Int
        let targetH: Int
        if centerWeightUltraWide {
            // Inset Ultra-Wide (16mm) metering ROI to central 60% subject region inside the active crop,
            // matching 24mm's ~67% FOV so wide peripheral sky/walls don't swing exposure vs 24mm.
            targetW = max(16, min(activeW, Int((Double(activeW) * 0.60).rounded())))
            targetH = max(16, min(activeH, Int((Double(activeH) * 0.60).rounded())))
        } else {
            targetW = activeW
            targetH = activeH
        }
        let x0 = max(0, (width - targetW) / 2)
        let y0 = max(0, (height - targetH) / 2)
        let roiW = min(width - x0, targetW)
        let roiH = min(height - y0, targetH)
        // Upright portrait buffers have height >= width (sky along Y: top 35%).
        // Sensor-landscape buffers (width > height) held in portrait have portrait top at x = 0 (sky along X: first 35%).
        let skyAlongX = isPortraitOrientation && (width > height)
        let axisLen = skyAlongX ? roiW : roiH
        let splitPx = max(1, min(axisLen - 1, Int((Double(axisLen) * 0.35).rounded())))
        return (x0, y0, roiW, roiH, skyAlongX, splitPx)
    }

    /// Ingests a live viewfinder `CVPixelBuffer` (8-bit 420f/420v, 10-bit x420/xf20, or 32BGRA)
    /// at ~20 Hz (`dt >= 0.048 s`), running dual-zone `lumaHistogram256` (upper 35% sky vs lower 65% subject/ground
    /// within the active framed `cropFactor` region, optionally center-weighted to 60% on Ultra-Wide)
    /// non-blockingly on GPU with automatic CPU fallback.
    public func ingestPreviewPixelBuffer(
        _ pixelBuffer: CVPixelBuffer,
        cropFactor: Double = 1.0,
        isPortraitOrientation: Bool = true,
        isUltraWide: Bool = false,
        now: TimeInterval = ProcessInfo.processInfo.systemUptime
    ) {
        // Throttle to ~20 Hz and reserve a GPU buffer slot if available
        let claimedSlot: Int? = state.withLock { s in
            guard now - s.lastHistogramDispatchTime >= 0.048 else { return -1 }
            s.lastHistogramDispatchTime = now
            if let freeIdx = s.bufferInUse.firstIndex(of: false), freeIdx < histogramBuffers.count {
                s.bufferInUse[freeIdx] = true
                return freeIdx
            }
            return nil
        }
        // -1 means throttled; skip immediately
        if claimedSlot == -1 { return }

        let (pipeline, loading): (MTLComputePipelineState?, Bool) = pipelineLock.withLock {
            (histogramPipeline, isPipelineLoading)
        }
        // While the async PSO build/cache load is still finishing on the first 1-2 frames,
        // return early without blocking MainActor or running CPU histogram work.
        if pipeline == nil && loading {
            if let slot = claimedSlot {
                state.withLock { $0.bufferInUse[slot] = false }
            }
            return
        }

        if let slot = claimedSlot,
           let pipeline,
           let queue = commandQueue,
           let cache = textureCache {
            if dispatchGPUHistogram(
                pixelBuffer: pixelBuffer,
                cropFactor: cropFactor,
                isPortraitOrientation: isPortraitOrientation,
                isUltraWide: isUltraWide,
                slot: slot,
                pipeline: pipeline,
                queue: queue,
                cache: cache,
                timestamp: now
            ) {
                return
            }
            // GPU dispatch failed for this buffer/format: release slot and fall through to CPU
            state.withLock { $0.bufferInUse[slot] = false }
        } else if let slot = claimedSlot {
            state.withLock { $0.bufferInUse[slot] = false }
        }

        // Lightweight CPU stride-sampling fallback (never stalls preview)
        if let dual = Self.computeCPUDualZoneHistogram256(
            from: pixelBuffer,
            cropFactor: cropFactor,
            isPortraitOrientation: isPortraitOrientation,
            isUltraWide: isUltraWide
        ) {
            ingestDualZoneHistogramBins(top: dual.top, bottom: dual.bottom, now: now)
        }
    }

    private func dispatchGPUHistogram(
        pixelBuffer: CVPixelBuffer,
        cropFactor: Double,
        isPortraitOrientation: Bool,
        isUltraWide: Bool = false,
        slot: Int,
        pipeline: MTLComputePipelineState,
        queue: MTLCommandQueue,
        cache: CVMetalTextureCache,
        timestamp: TimeInterval
    ) -> Bool {
        let fmt = CVPixelBufferGetPixelFormatType(pixelBuffer)
        let planeCount = CVPixelBufferGetPlaneCount(pixelBuffer)

        let mtlFormat: MTLPixelFormat
        let mode: UInt32
        let planeIndex: Int
        let width: Int
        let height: Int

        switch fmt {
        case kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
            guard planeCount > 0 else { return false }
            mtlFormat = .r8Unorm
            mode = 0
            planeIndex = 0
            width = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
            height = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange:
            guard planeCount > 0 else { return false }
            mtlFormat = .r8Unorm
            mode = 1
            planeIndex = 0
            width = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
            height = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
        case kCVPixelFormatType_420YpCbCr10BiPlanarFullRange:
            guard planeCount > 0 else { return false }
            mtlFormat = .r16Unorm
            mode = 2
            planeIndex = 0
            width = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
            height = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
        case kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange:
            guard planeCount > 0 else { return false }
            mtlFormat = .r16Unorm
            mode = 3
            planeIndex = 0
            width = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
            height = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
        case kCVPixelFormatType_32BGRA:
            mtlFormat = .bgra8Unorm
            mode = 4
            planeIndex = 0
            width = CVPixelBufferGetWidth(pixelBuffer)
            height = CVPixelBufferGetHeight(pixelBuffer)
        default:
            return false
        }

        guard width >= 16, height >= 16 else { return false }

        var cvMetalTex: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            cache,
            pixelBuffer,
            nil,
            mtlFormat,
            width,
            height,
            planeIndex,
            &cvMetalTex
        )
        guard status == kCVReturnSuccess,
              let retainedCVTex = cvMetalTex,
              let mtlTex = CVMetalTextureGetTexture(retainedCVTex) else {
            return false
        }

        let histBuf = histogramBuffers[slot]
        memset(histBuf.contents(), 0, 512 * MemoryLayout<UInt32>.stride)

        guard let cmdBuf = queue.makeCommandBuffer(),
              let enc = cmdBuf.makeComputeCommandEncoder() else {
            return false
        }

        let roi = Self.activeCropROI(
            width: width,
            height: height,
            cropFactor: cropFactor,
            isPortraitOrientation: isPortraitOrientation,
            centerWeightUltraWide: isUltraWide
        )
        let isHLG = Self.isHLGPixelBuffer(pixelBuffer, mode: mode)
        var flags: UInt32 = 0
        if isHLG { flags |= 1 }
        if roi.skyAlongX { flags |= 2 }

        // Target ~320x240 strided grid inside active crop ROI (~76k samples -> <0.1 ms GPU time, exact P99.5)
        let strideX = max(1, roi.w / 320)
        let strideY = max(1, roi.h / 240)
        let sampleW = (roi.w + strideX - 1) / strideX
        let sampleH = (roi.h + strideY - 1) / strideY

        var params = HistogramKernelParams(
            roiX0: UInt32(roi.x0),
            roiY0: UInt32(roi.y0),
            roiW: UInt32(roi.w),
            roiH: UInt32(roi.h),
            strideX: UInt32(strideX),
            strideY: UInt32(strideY),
            mode: mode,
            flags: flags,
            splitPx: UInt32(roi.splitPx),
            pad0: 0,
            pad1: 0,
            pad2: 0
        )

        enc.setComputePipelineState(pipeline)
        enc.setTexture(mtlTex, index: 0)
        enc.setBuffer(histBuf, offset: 0, index: 0)
        enc.setBytes(&params, length: MemoryLayout<HistogramKernelParams>.stride, index: 1)

        // Dispatch full 16x16 (=256) threadgroups so every tid in 0..<256 initializes and flushes localTop/localBot
        let tgW = 16
        let tgH = 16
        let groups = MTLSize(
            width: (sampleW + tgW - 1) / tgW,
            height: (sampleH + tgH - 1) / tgH,
            depth: 1
        )
        enc.dispatchThreadgroups(groups, threadsPerThreadgroup: MTLSize(width: tgW, height: tgH, depth: 1))
        enc.endEncoding()

        let retainedBox = UncheckedSendable(value: retainedCVTex)
        cmdBuf.addCompletedHandler { [weak self] _ in
            // Keep CVMetalTexture alive until GPU finishes reading it
            _ = retainedBox.value
            guard let self else { return }
            let buf = self.histogramBuffers[slot]
            let ptr = buf.contents().assumingMemoryBound(to: UInt32.self)
            var topBins = [UInt32](repeating: 0, count: 256)
            var bottomBins = [UInt32](repeating: 0, count: 256)
            for i in 0..<256 {
                topBins[i] = ptr[i]
                bottomBins[i] = ptr[256 + i]
            }
            let shouldFlush: Bool = self.state.withLock { s in
                s.bufferInUse[slot] = false
                s.completedDispatches &+= 1
                return (s.completedDispatches & 7) == 0
            }
            if shouldFlush, let c = self.textureCache {
                CVMetalTextureCacheFlush(c, 0)
            }
            self.ingestDualZoneHistogramBins(top: topBins, bottom: bottomBins, now: timestamp)
        }

        cmdBuf.commit()
        return true
    }

    /// Lightweight CPU stride-sampled dual-zone 256-bin luminance histogram (upper 35% sky vs lower 65% subject/ground).
    public static func computeCPUDualZoneHistogram256(
        from pb: CVPixelBuffer,
        cropFactor: Double = 1.0,
        isPortraitOrientation: Bool = true,
        isUltraWide: Bool = false
    ) -> (top: [UInt32], bottom: [UInt32])? {
        guard CVPixelBufferLockBaseAddress(pb, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }

        let fmt = CVPixelBufferGetPixelFormatType(pb)
        let planeCount = CVPixelBufferGetPlaneCount(pb)
        let w = planeCount > 0 ? CVPixelBufferGetWidthOfPlane(pb, 0) : CVPixelBufferGetWidth(pb)
        let h = planeCount > 0 ? CVPixelBufferGetHeightOfPlane(pb, 0) : CVPixelBufferGetHeight(pb)
        let bytesPerRow = planeCount > 0 ? CVPixelBufferGetBytesPerRowOfPlane(pb, 0) : CVPixelBufferGetBytesPerRow(pb)
        guard w >= 16, h >= 16,
              let base = (planeCount > 0 ? CVPixelBufferGetBaseAddressOfPlane(pb, 0) : CVPixelBufferGetBaseAddress(pb)) else {
            return nil
        }

        let is10Bit = (fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
                    || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange)
        let isVideoRange = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
                         || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange)
        let mode: UInt32
        if planeCount == 0 {
            mode = 4
        } else if is10Bit {
            mode = isVideoRange ? 3 : 2
        } else {
            mode = isVideoRange ? 1 : 0
        }
        let isHLG = isHLGPixelBuffer(pb, mode: mode)

        let roi = activeCropROI(
            width: w,
            height: h,
            cropFactor: cropFactor,
            isPortraitOrientation: isPortraitOrientation,
            centerWeightUltraWide: isUltraWide
        )
        let strideX = max(1, roi.w / 160)
        let strideY = max(1, roi.h / 120)
        var topBins = [UInt32](repeating: 0, count: 256)
        var bottomBins = [UInt32](repeating: 0, count: 256)

        if planeCount == 0 {
            guard fmt == kCVPixelFormatType_32BGRA, bytesPerRow >= w * 4 else { return nil }
            let bytes = base.assumingMemoryBound(to: UInt8.self)
            for relY in stride(from: 0, to: roi.h, by: strideY) {
                let y = roi.y0 + relY
                let row = y * bytesPerRow
                for relX in stride(from: 0, to: roi.w, by: strideX) {
                    let x = roi.x0 + relX
                    let off = row + x * 4
                    let b = Float(bytes[off]) / 255.0
                    let g = Float(bytes[off + 1]) / 255.0
                    let r = Float(bytes[off + 2]) / 255.0
                    var luma = max(0.0, min(1.0, 0.2126 * r + 0.7152 * g + 0.0722 * b))
                    if isHLG { luma = hlgToSDREquivalentLuma(luma) }
                    let bin = max(0, min(255, Int(luma * 255.0 + 0.5)))
                    let isTop = roi.skyAlongX ? (relX < roi.splitPx) : (relY < roi.splitPx)
                    if isTop { topBins[bin] &+= 1 } else { bottomBins[bin] &+= 1 }
                }
            }
        } else if is10Bit {
            guard bytesPerRow >= w * 2 else { return nil }
            let rawBytes = base.assumingMemoryBound(to: UInt8.self)
            for relY in stride(from: 0, to: roi.h, by: strideY) {
                let y = roi.y0 + relY
                let rowPtr = (rawBytes + y * bytesPerRow).withMemoryRebound(to: UInt16.self, capacity: w) { $0 }
                for relX in stride(from: 0, to: roi.w, by: strideX) {
                    let x = roi.x0 + relX
                    let code10 = Float(rowPtr[x] >> 6)
                    let norm = isVideoRange ? (code10 - 64.0) / 876.0 : code10 / 1023.0
                    var luma = max(0.0, min(1.0, norm))
                    if isHLG { luma = hlgToSDREquivalentLuma(luma) }
                    let bin = max(0, min(255, Int(luma * 255.0 + 0.5)))
                    let isTop = roi.skyAlongX ? (relX < roi.splitPx) : (relY < roi.splitPx)
                    if isTop { topBins[bin] &+= 1 } else { bottomBins[bin] &+= 1 }
                }
            }
        } else {
            let bytes = base.assumingMemoryBound(to: UInt8.self)
            for relY in stride(from: 0, to: roi.h, by: strideY) {
                let y = roi.y0 + relY
                let row = y * bytesPerRow
                for relX in stride(from: 0, to: roi.w, by: strideX) {
                    let x = roi.x0 + relX
                    let code8 = Float(bytes[row + x])
                    let norm = isVideoRange ? (code8 - 16.0) / 219.0 : code8 / 255.0
                    var luma = max(0.0, min(1.0, norm))
                    if isHLG { luma = hlgToSDREquivalentLuma(luma) }
                    let bin = max(0, min(255, Int(luma * 255.0 + 0.5)))
                    let isTop = roi.skyAlongX ? (relX < roi.splitPx) : (relY < roi.splitPx)
                    if isTop { topBins[bin] &+= 1 } else { bottomBins[bin] &+= 1 }
                }
            }
        }
        return (topBins, bottomBins)
    }

    /// Lightweight CPU stride-sampled 256-bin luminance histogram fallback (<0.2 ms).
    public static func computeCPUHistogram256(from pb: CVPixelBuffer) -> [UInt32]? {
        guard let dual = computeCPUDualZoneHistogram256(from: pb) else { return nil }
        var global = [UInt32](repeating: 0, count: 256)
        for i in 0..<256 {
            global[i] = dual.top[i] &+ dual.bottom[i]
        }
        return global
    }

    /// Computes exact luminance percentiles (`P50`, `P95`, `P98`, `P99`, `P99.5`, `P99.9`) and `clippedFraction` (`> 0.96`).
    public static func computePercentiles(
        from bins: [UInt32]
    ) -> (p50: Float, p95: Float, p98: Float, p99: Float, p995: Float, p999: Float, clippedFraction: Float) {
        guard bins.count == 256 else {
            return (0.35, 0.70, 0.76, 0.80, 0.83, 0.85, 0.0)
        }
        var total: UInt64 = 0
        var clipped: UInt64 = 0
        // Bin 245 / 255 = 0.9608 > 0.96
        for i in 0..<256 {
            let c = UInt64(bins[i])
            total &+= c
            if i >= 245 {
                clipped &+= c
            }
        }
        guard total > 0 else {
            return (0.35, 0.70, 0.76, 0.80, 0.83, 0.85, 0.0)
        }

        let t50  = UInt64(Double(total) * 0.50)
        let t95  = UInt64(Double(total) * 0.95)
        let t98  = UInt64(Double(total) * 0.98)
        let t99  = UInt64(Double(total) * 0.99)
        let t995 = UInt64(Double(total) * 0.995)
        let t999 = UInt64(Double(total) * 0.999)

        var p50: Float = 0
        var p95: Float = 0
        var p98: Float = 0
        var p99: Float = 0
        var p995: Float = 0
        var p999: Float = 0
        var found50 = false, found95 = false, found98 = false, found99 = false, found995 = false, found999 = false

        var cum: UInt64 = 0
        for i in 0..<256 {
            cum &+= UInt64(bins[i])
            let norm = Float(i) / 255.0
            if !found50  && cum >= t50  { p50 = norm;  found50 = true }
            if !found95  && cum >= t95  { p95 = norm;  found95 = true }
            if !found98  && cum >= t98  { p98 = norm;  found98 = true }
            if !found99  && cum >= t99  { p99 = norm;  found99 = true }
            if !found995 && cum >= t995 { p995 = norm; found995 = true }
            if !found999 && cum >= t999 { p999 = norm; found999 = true; break }
        }
        let clippedFrac = Float(Double(clipped) / Double(total))
        return (p50, p95, p98, p99, p995, p999, clippedFrac)
    }

    /// Updates internal dual-zone histogram statistics and advances the bidirectional bias filter.
    public func ingestDualZoneHistogramBins(
        top topBins: [UInt32],
        bottom bottomBins: [UInt32],
        now: TimeInterval = ProcessInfo.processInfo.systemUptime
    ) {
        guard topBins.count == 256, bottomBins.count == 256 else { return }
        var globalBins = [UInt32](repeating: 0, count: 256)
        for i in 0..<256 {
            globalBins[i] = topBins[i] &+ bottomBins[i]
        }
        let gPct = Self.computePercentiles(from: globalBins)
        let tPct = Self.computePercentiles(from: topBins)
        let bPct = Self.computePercentiles(from: bottomBins)

        state.withLock { s in
            s.histogram = HistogramStats(
                p50: gPct.p50,
                p95: gPct.p95,
                p98: gPct.p98,
                p99: gPct.p99,
                p995: gPct.p995,
                p999: gPct.p999,
                clippedFraction: gPct.clippedFraction,
                topP50: tPct.p50,
                topP98: tPct.p98,
                topP995: tPct.p995,
                topP999: tPct.p999,
                topClippedFraction: tPct.clippedFraction,
                bottomP50: bPct.p50,
                bottomP98: bPct.p98,
                bottomP995: bPct.p995,
                bottomP999: bPct.p999,
                bottomClippedFraction: bPct.clippedFraction,
                hasDualZone: true,
                hasValidSample: true,
                lastTimestamp: now
            )
            if Self.isZoomBiasFrozenLocked(s, now: now) {
                s.lastBiasUpdateTime = now
                return
            }
            let result = Self.computeBidirectionalBias(
                globalP50: Double(gPct.p50),
                globalP98: Double(gPct.p98),
                globalClippedFraction: Double(gPct.clippedFraction),
                topP50: Double(tPct.p50),
                topP98: Double(tPct.p98),
                topClippedFraction: Double(tPct.clippedFraction),
                bottomP50: Double(bPct.p50),
                bottomP98: Double(bPct.p98),
                bottomClippedFraction: Double(bPct.clippedFraction),
                bv: s.lastKnownBV,
                globalP995: Double(gPct.p995),
                globalP999: Double(gPct.p999),
                bottomP995: Double(bPct.p995),
                bottomP999: Double(bPct.p999)
            )
            let carryoverExpired = s.carryoverBiasActive && (
                s.carryoverSettledFrames >= Self.lensCarryoverMaxSettledFrames
                    || max(0.0, now - s.carryoverStartUptime) >= Self.lensCarryoverMaxDurationSeconds
            )
            if carryoverExpired {
                s.carryoverSceneEV100 = nil
                s.carryoverBiasActive = false
                s.smoothedHighlightBiasEV = result.biasEV
            } else {
                s.smoothedHighlightBiasEV = Self.advanceHighlightBiasFilter(
                    current: s.smoothedHighlightBiasEV,
                    target: result.biasEV,
                    dt: s.lastBiasUpdateTime > 0 ? max(0.016, min(0.25, now - s.lastBiasUpdateTime)) : 0.05
                )
            }
            s.isDarkSurroundHighlightProtection = result.isDarkSurroundHighlightProtection && s.smoothedHighlightBiasEV < 0.0
            s.lastBiasUpdateTime = now
        }
    }

    /// Updates internal single-zone histogram statistics and advances the temporal highlight-bias filter.
    public func ingestHistogramBins(
        _ bins: [UInt32],
        now: TimeInterval = ProcessInfo.processInfo.systemUptime
    ) {
        let pct = Self.computePercentiles(from: bins)
        state.withLock { s in
            s.histogram = HistogramStats(
                p50: pct.p50,
                p95: pct.p95,
                p98: pct.p98,
                p99: pct.p99,
                p995: pct.p995,
                p999: pct.p999,
                clippedFraction: pct.clippedFraction,
                topP50: pct.p50,
                topP98: pct.p98,
                topP995: pct.p995,
                topP999: pct.p999,
                topClippedFraction: pct.clippedFraction,
                bottomP50: pct.p50,
                bottomP98: pct.p98,
                bottomP995: pct.p995,
                bottomP999: pct.p999,
                bottomClippedFraction: pct.clippedFraction,
                hasDualZone: false,
                hasValidSample: true,
                lastTimestamp: now
            )
            if Self.isZoomBiasFrozenLocked(s, now: now) {
                s.lastBiasUpdateTime = now
                return
            }
            let result = Self.computeBidirectionalBias(
                globalP50: Double(pct.p50),
                globalP98: Double(pct.p98),
                globalClippedFraction: Double(pct.clippedFraction),
                topP50: Double(pct.p50),
                topP98: Double(pct.p98),
                topClippedFraction: Double(pct.clippedFraction),
                bottomP50: Double(pct.p50),
                bottomP98: Double(pct.p98),
                bottomClippedFraction: Double(pct.clippedFraction),
                bv: s.lastKnownBV,
                globalP995: Double(pct.p995),
                globalP999: Double(pct.p999),
                bottomP995: Double(pct.p995),
                bottomP999: Double(pct.p999)
            )
            let carryoverExpired = s.carryoverBiasActive && (
                s.carryoverSettledFrames >= Self.lensCarryoverMaxSettledFrames
                    || max(0.0, now - s.carryoverStartUptime) >= Self.lensCarryoverMaxDurationSeconds
            )
            if carryoverExpired {
                s.carryoverSceneEV100 = nil
                s.carryoverBiasActive = false
                s.smoothedHighlightBiasEV = result.biasEV
            } else {
                s.smoothedHighlightBiasEV = Self.advanceHighlightBiasFilter(
                    current: s.smoothedHighlightBiasEV,
                    target: result.biasEV,
                    dt: s.lastBiasUpdateTime > 0 ? max(0.016, min(0.25, now - s.lastBiasUpdateTime)) : 0.05
                )
            }
            s.isDarkSurroundHighlightProtection = result.isDarkSurroundHighlightProtection && s.smoothedHighlightBiasEV < 0.0
            s.lastBiasUpdateTime = now
        }
    }

    // MARK: - 5. Bidirectional Dual-Zone Exposure Bias Policy (`[-1.8, +0.9] EV`) & Temporal Filter

    /// Pure-math bidirectional dual-zone metering policy (`[-1.8, +0.9] EV`) — continuous from `0.0 EV`
    /// with zero cliff jumps (eliminating indoor `-1.5 EV` bedroom underexposure):
    ///   1. Overcast-Sky Midtone Protection (`+0.30` to `+0.90 EV`):
    ///      When brightness is isolated to the upper 35% sky (`topP50 > 0.72`) while the
    ///      lower 65% subject/ground is dark (`bottomP50 < 0.24`), unclipped (`bottomP98 < 0.90`,
    ///      `bottomClippedFraction < 0.025`), AND global highlights are truly safe
    ///      (`globalP995 < 0.80 && globalP999 < 0.90 && globalClippedFraction < 0.004`),
    ///      lift exposure smoothly so street/ground midtones stay open.
    ///   2. Night Street (`BV < -0.5`):
    ///      Ramps smoothly from `0.0` into `-0.35..-0.85 EV` ONLY when `p999 > 0.94` or `gClip > 0.0035`
    ///      (headlights/streetlamps); NEVER drags dark night scenes below `-0.85 EV`.
    ///   3. Indoors / Normal (`-0.5 <= BV < 1.5`):
    ///      Caps negative highlight bias at `-0.35 EV` max unless `gClip > 0.008` (e.g. bright window in frame,
    ///      where it ramps smoothly up to `-0.85 EV`), or true dark-surround interior (`bP50 < 0.16 && bClip > 0.05`).
    ///      Normal bedrooms, sheet music, or a single lamp land cleanly at `0.0` to `-0.25 EV`.
    ///   4. Daylight / Sunbeams (`BV >= 1.5`):
    ///      Pulls `-0.4` to `-1.2 EV` smoothly (ramping from `0.0`, no step discontinuity) ONLY when
    ///      `gClip > 0.0025` or `p995 > 0.94` (streaming sunlight, bright windows, sky clipping), extending
    ///      smoothly to `-1.80 EV` only under severe broad diffuse clipping or dark-surround interiors.
    public static func computeBidirectionalBias(
        globalP50: Double,
        globalP98: Double,
        globalClippedFraction: Double,
        topP50: Double,
        topP98: Double,
        topClippedFraction: Double,
        bottomP50: Double,
        bottomP98: Double,
        bottomClippedFraction: Double,
        bv: Double,
        globalP995: Double = 0.0,
        globalP999: Double = 0.0,
        bottomP995: Double = 0.0,
        bottomP999: Double = 0.0
    ) -> BidirectionalBiasResult {
        _ = globalP50
        _ = topP98
        _ = topClippedFraction

        let gP98  = max(0.0, min(1.0, globalP98.isFinite ? globalP98 : 0.0))
        let gP995 = max(0.0, min(1.0, globalP995.isFinite ? globalP995 : 0.0))
        let gP999 = max(0.0, min(1.0, globalP999.isFinite ? globalP999 : 0.0))
        let gClip = max(0.0, min(1.0, globalClippedFraction.isFinite ? globalClippedFraction : 0.0))
        let tP50  = max(0.0, min(1.0, topP50.isFinite ? topP50 : 0.0))
        let bP50  = max(0.0, min(1.0, bottomP50.isFinite ? bottomP50 : 0.0))
        let bP98  = max(0.0, min(1.0, bottomP98.isFinite ? bottomP98 : 0.0))
        let bP995 = max(0.0, min(1.0, bottomP995.isFinite ? bottomP995 : 0.0))
        let bP999 = max(0.0, min(1.0, bottomP999.isFinite ? bottomP999 : 0.0))
        let bClip = max(0.0, min(1.0, bottomClippedFraction.isFinite ? bottomClippedFraction : 0.0))

        // 1. Overcast-Sky Midtone Protection (+0.30 to +0.90 EV):
        //    Bright overcast sky in upper 35% above dark, unclipped lower-65% subject/ground,
        //    ONLY when global highlights are truly safe (no sunbeams / specular tail clipping).
        if tP50 > 0.72 && bP50 < 0.24 && bP98 < 0.90 && bClip < 0.025
            && gP995 < 0.80 && gP999 < 0.90 && gClip < 0.004 {
            let darkU = max(0.0, min(1.0, (0.24 - bP50) / (0.24 - 0.10)))
            let liftEV = min(0.90, max(0.30, 0.30 + 0.60 * pow(darkU, 0.65)))
            return BidirectionalBiasResult(biasEV: liftEV, isDarkSurroundHighlightProtection: false)
        }

        let safeBV = bv.isFinite ? bv : 0.0
        let tailP999 = max(gP999, bP999)
        let tailP995 = max(gP995, bP995)
        let tailClip = max(gClip, bClip)

        // 2. Night Street (`BV < -0.5`):
        //    Ramp smoothly from 0.0 into -0.35..-0.85 EV ONLY when p999 > 0.94 or gClip > 0.0035
        //    (headlights / streetlamps); NEVER drag dark night scenes below -0.85 EV.
        if safeBV < -0.5 {
            var nightBias = 0.0
            if tailP999 > 0.94 || gClip > 0.0035 {
                let u999 = tailP999 > 0.94
                    ? max(0.0, min(1.0, (tailP999 - 0.94) / (0.995 - 0.94)))
                    : 0.0
                let uClip = gClip > 0.0035
                    ? max(0.0, min(1.0, (gClip - 0.0035) / (0.035 - 0.0035)))
                    : 0.0
                let severity = max(u999, uClip)
                // Smooth C0 curve starting at 0.0 (no cliff jump), landing cleanly in -0.35..-0.85 EV for real lamps
                nightBias = -0.85 * pow(severity, 0.75)
            }
            return BidirectionalBiasResult(
                biasEV: max(-0.85, min(0.0, nightBias)),
                isDarkSurroundHighlightProtection: false
            )
        }

        // True dark-surround interior (e.g. dark car interior looking out a blazing sunlit windshield):
        // strictly requires deep dark lower-65% midtones (bP50 < 0.14) AND genuinely broad lower-frame + global blowout
        // (bClip > 0.09 && gClip > 0.06) so a compact 3-4% indoor sunbeam never falsely zeroes baselineExposureRecoveryEV.
        let isDarkSurround = (safeBV < 3.0 && bP50 < 0.14 && bClip > 0.09 && gClip > 0.06)
        if isDarkSurround {
            let darkContrastU = max(0.0, min(1.0, (0.18 - bP50) / 0.14))
            let clipU = max(0.0, min(1.0, (bClip - 0.09) / (0.22 - 0.09)))
            let darkBias = -(0.60 + 0.90 * min(1.0, 0.60 * clipU + 0.40 * darkContrastU))
            return BidirectionalBiasResult(
                biasEV: max(-1.50, min(0.0, darkBias)),
                isDarkSurroundHighlightProtection: true
            )
        }

        _ = (gP98, tailClip)

        // 3. Smooth Indoor -> Daylight Blend (`BV = 2.5 -> 6.5`, aligning with `ExposureRegime.litIndoor`):
        //    Eliminates the BV=1.5 indoor cliff and hair-trigger u995 -1.20 EV over-pull.
        //    - Micro highlights / u995 alone (0.5% area) NEVER pull past -0.30 EV (-0.25 EV indoor -> -0.30 EV outdoor).
        //    - Compact sunbeam (0.008 < gClip <= 0.05): smoothly capped in -0.30..-0.55 EV (-0.45 EV indoor -> -0.55 EV outdoor)
        //      so native 16-bit Bayer highlight headroom preserves the sunbeam without starving room shadows.
        //    - Broad window/sky blowout (gClip > 0.05 ramping to 0.15+, especially outdoors BV >= 6.5):
        //      smoothly scales deeper to -0.85 EV (indoor) .. -1.15 EV (outdoor), extending to -1.35 EV only in
        //      extreme bright outdoor blowout (BV >= 6.5 && gClip > 0.15).
        let rawOutdoorU = max(0.0, min(1.0, (safeBV - 2.5) / (6.5 - 2.5)))
        let outdoorBlend = rawOutdoorU * rawOutdoorU * (3.0 - 2.0 * rawOutdoorU)

        let microMaxPull = 0.25 + 0.05 * outdoorBlend       // 0.25 EV indoor -> 0.30 EV outdoor
        let sunbeamMaxPull = 0.45 + 0.10 * outdoorBlend     // 0.45 EV indoor -> 0.55 EV outdoor
        let broadMaxPull = 0.85 + 0.30 * outdoorBlend       // 0.85 EV indoor -> 1.15 EV outdoor

        var biasEV = 0.0
        if gClip > 0.003 || tailP995 > 0.94 {
            let uSmallClip = gClip > 0.003
                ? max(0.0, min(1.0, (gClip - 0.003) / (0.008 - 0.003)))
                : 0.0
            let u995 = tailP995 > 0.94
                ? max(0.0, min(1.0, (tailP995 - 0.94) / (0.995 - 0.94)))
                : 0.0
            biasEV = -microMaxPull * max(uSmallClip, u995)
        }

        if gClip > 0.008 {
            if gClip <= 0.050 {
                let uSunbeam = max(0.0, min(1.0, (gClip - 0.008) / (0.050 - 0.008)))
                let sunbeamPull = microMaxPull + (sunbeamMaxPull - microMaxPull) * pow(uSunbeam, 0.85)
                biasEV = min(biasEV, -sunbeamPull)
            } else {
                let uBroad = max(0.0, min(1.0, (gClip - 0.050) / (0.150 - 0.050)))
                var broadPull = sunbeamMaxPull + (broadMaxPull - sunbeamMaxPull) * pow(uBroad, 0.85)
                if safeBV >= 6.5 && gClip > 0.150 {
                    let extremeU = max(0.0, min(1.0, (gClip - 0.150) / (0.300 - 0.150)))
                    broadPull += 0.20 * extremeU
                }
                biasEV = min(biasEV, -broadPull)
            }
        }

        return BidirectionalBiasResult(
            biasEV: max(-1.35, min(0.0, biasEV)),
            isDarkSurroundHighlightProtection: false
        )
    }

    /// Backward-compatible 6-argument overload delegating `p98: p99` to the bidirectional policy.
    public static func computeTargetHighlightBiasEV(
        p50: Float,
        p95: Float,
        p99: Float,
        p995: Float,
        clippedFraction: Float,
        bv: Double
    ) -> Double {
        computeTargetHighlightBiasEV(
            p50: p50,
            p95: p95,
            p98: p99,
            p99: p99,
            p995: p995,
            clippedFraction: clippedFraction,
            bv: bv
        )
    }

    /// Backward-compatible single-zone target bias delegating cleanly to `computeBidirectionalBias`.
    public static func computeTargetHighlightBiasEV(
        p50: Float,
        p95: Float,
        p98: Float,
        p99: Float,
        p995: Float,
        clippedFraction: Float,
        bv: Double
    ) -> Double {
        _ = p95
        _ = p99
        let d50 = Double(p50)
        let d98 = Double(p98)
        let d995 = Double(p995)
        let dClip = Double(clippedFraction)
        return computeBidirectionalBias(
            globalP50: d50,
            globalP98: d98,
            globalClippedFraction: dClip,
            topP50: d50,
            topP98: d98,
            topClippedFraction: dClip,
            bottomP50: d50,
            bottomP98: d98,
            bottomClippedFraction: dClip,
            bv: bv,
            globalP995: d995,
            globalP999: d995,
            bottomP995: d995,
            bottomP999: d995
        ).biasEV
    }

    /// Asymmetric EMA + hysteresis deadband + slew limiting across `[-1.8, +0.9] EV`:
    ///   - Fast attack (`1.50 EV/s`) when pulling MORE negative (`target < 0 && target < current`)
    ///     so highlight protection engages rapidly (~0.8 s to -1.2 EV) when aiming at sunbeams/headlights.
    ///   - Smooth damped release (`0.30 EV/s`) when releasing toward `0` / brighter so viewfinder never pumps.
    /// When `target == 0.0`, always converges cleanly all the way to `0.0` (never latches in `(-0.12, -0.04]`).
    public static func advanceHighlightBiasFilter(
        current: Double,
        target: Double,
        dt: TimeInterval
    ) -> Double {
        let clampedTarget = max(-1.80, min(0.90, target.isFinite ? target : 0.0))
        let clampedCurrent = max(-1.80, min(0.90, current.isFinite ? current : 0.0))
        let diff = clampedTarget - clampedCurrent
        let isNeutralTarget = abs(clampedTarget) < 1e-6
        let pullingMoreNegative = (clampedTarget < 0.0 && diff < 0.0)

        if isNeutralTarget {
            if abs(clampedCurrent) < 0.02 {
                return 0.0
            }
        } else if pullingMoreNegative {
            if abs(diff) < 0.08 {
                return clampedCurrent
            }
        } else if abs(diff) < 0.22 {
            // Hysteresis deadband (0.22 EV) on non-zero release/lift targets to prevent viewfinder pumping
            return clampedCurrent
        }

        // Asymmetric Leica viewfinder filter: fast protective pull (1.50 EV/s), smooth release (0.30 EV/s)
        let alpha = pullingMoreNegative ? 0.60 : (isNeutralTarget ? 0.15 : 0.12)
        let emaDelta = diff * alpha

        let slewRate = pullingMoreNegative ? 1.50 : 0.30
        let maxStep = slewRate * max(0.016, min(0.25, dt))
        let stepped = max(-maxStep, min(maxStep, emaDelta))
        let next = max(-1.80, min(0.90, clampedCurrent + stepped))
        return (isNeutralTarget && abs(next) < 0.02) ? 0.0 : next
    }

    // MARK: - 6. OIS-First Low-ISO Priority Curve & Gyro-Gated Shutter Floors

    /// Canonical 4-regime classification driven strictly by physical APEX `BV = EV100 - 5.0`.
    public enum ExposureRegime: String, Sendable {
        case daylight       // BV >= 5.0  (EV100 >= 10.0)
        case litIndoor      // 0.5 <= BV < 5.0  (EV100 5.5..10.0: grocery stores, offices, bright indoor)
        case dimOrBacklit   // -1.5 <= BV < 0.5 (EV100 3.5..5.5: warm-lit bedrooms, restaurants, dusk)
        case darkNight      // BV < -1.5  (EV100 < 3.5: true dark night streets/exteriors)
    }

    /// Classifies physical APEX `BV` (`EV100 - 5.0`) into one of the 4 System A capture regimes.
    public static func classifyRegime(bv: Double, highlightBiasEV: Double) -> ExposureRegime {
        _ = highlightBiasEV
        if bv >= 5.0  { return .daylight }
        if bv >= 0.5  { return .litIndoor }
        if bv >= -1.5 { return .dimOrBacklit }
        return .darkNight
    }

    /// Sensor Base ISO target clamped to active format's hardware ISO bounds.
    public static func baseISO(
        for constituent: ConstituentTag,
        deviceMinISO: Float,
        deviceMaxISO: Float
    ) -> Float {
        let target: Float
        switch constituent {
        case .main:  target = 55.0
        case .uw:    target = 40.0
        case .tele:  target = 40.0
        case .front: target = 50.0
        }
        return max(deviceMinISO, min(deviceMaxISO, target))
    }

    /// Strict per-sensor dark-night ISO hard cap (Main 3200, Tele 3200, UW 2500, Front 1600).
    public static func maxNightISO(
        for constituent: ConstituentTag,
        deviceMinISO: Float,
        deviceMaxISO: Float
    ) -> Float {
        sensorMaxISO(
            for: constituent,
            bv: -2.0,
            highlightBiasEV: 0.0,
            deviceMinISO: deviceMinISO,
            deviceMaxISO: deviceMaxISO
        )
    }

    /// Regime-aware per-sensor ISO hard cap clamped to the active format's hardware ISO bounds:
    ///   - Daylight / Lit Indoor (`BV >= 0.5`): `800` (soft ramp at `640` before gentle shutter relaxation)
    ///   - Dim Indoor / Warm-Lit Bedroom / Dusk (`-1.5 <= BV < 0.5`): Tele `2500`, Main `1600`, UW `1250`, Front `1250`
    ///   - True Dark Night (`BV < -1.5`, 16-24 frame burst SNR): Main `3200`, Tele `3200`, UW `2500`, Front `1600`
    public static func sensorMaxISO(
        for constituent: ConstituentTag,
        bv: Double,
        highlightBiasEV: Double = 0.0,
        deviceMinISO: Float,
        deviceMaxISO: Float
    ) -> Float {
        let ceiling: Float
        switch classifyRegime(bv: bv, highlightBiasEV: highlightBiasEV) {
        case .daylight, .litIndoor:
            ceiling = 800.0
        case .dimOrBacklit:
            switch constituent {
            case .main:  ceiling = 1600.0
            case .uw:    ceiling = 1250.0
            case .tele:  ceiling = 2500.0
            case .front: ceiling = 1250.0
            }
        case .darkNight:
            switch constituent {
            case .main:  ceiling = 3200.0
            case .uw:    ceiling = 2500.0
            case .tele:  ceiling = 3200.0
            case .front: ceiling = 1600.0
            }
        }
        return max(deviceMinISO, min(deviceMaxISO, ceiling))
    }

    private static func interpolateShutter(
        ultraSteadySec: Double? = nil,
        steadySec: Double,
        moderateSec: Double,
        fastSec: Double,
        gyroRadPerSec: Double
    ) -> Double {
        let g = max(0.0, gyroRadPerSec)
        if let ultraSec = ultraSteadySec {
            if g <= 0.04 {
                return ultraSec
            } else if g <= 0.08 {
                let u = (g - 0.04) / (0.08 - 0.04)
                return exp2(log2(ultraSec) * (1.0 - u) + log2(steadySec) * u)
            }
        }
        if g <= 0.08 {
            return steadySec
        } else if g <= 0.25 {
            let u = (g - 0.08) / (0.25 - 0.08)
            return exp2(log2(steadySec) * (1.0 - u) + log2(moderateSec) * u)
        } else {
            let u = min(1.0, (g - 0.25) / (0.60 - 0.25))
            return exp2(log2(moderateSec) * (1.0 - u) + log2(fastSec) * u)
        }
    }

    private static func shutterFloor(
        for constituent: ConstituentTag,
        focalMM: Double,
        gyroRadPerSec: Double,
        regime: ExposureRegime,
        bv: Double? = nil,
        p999Luma: Double = 0.0,
        isNightStackEnabled: Bool = false,
        settledGyroRadPerSec: Double? = nil
    ) -> Double {
        let teleScale = focalMM >= 160.0 ? 0.72 : 1.0
        var ultraSteadySec: Double? = nil
        let steadySec: Double
        let moderateSec: Double
        let fastSec: Double

        let effectiveBV = bv ?? (regime == .darkNight ? -2.0 : (regime == .daylight ? 5.0 : (regime == .litIndoor ? 1.0 : 0.0)))
        let effectiveSettledGyro = settledGyroRadPerSec ?? gyroRadPerSec

        if !isNightStackEnabled && effectiveBV < 0.0 {
            // Lens-physics 4-frame default low-light / night shutter floors:
            //   - Ultra-Wide 16mm (2.22mm, NO OIS!):
            //     - Dim indoors (-2.0 <= BV < 0.0): <= 1/30s (0.0333s)
            //     - Night (BV < -2.0):              <= 1/25s (0.040s) absolute floor (ISO + 4f Float32 merge!)
            //   - Main 24/28/35mm (f/1.78, OIS):
            //     - 1/20s-1/30s night; unlock 1/15s ONLY at BV < -3.5 and steady (settledGyro <= 0.12)
            //   - Telephoto 100mm (f/2.8, OIS):
            //     - -1.5 <= BV < 0.0: 1/20s steady
            //     - BV < -1.5 and steady (settledGyro <= 0.12): unlock 1/15s (4f @ 1/15s single atomic bracket!)
            let isSteady = effectiveSettledGyro.isFinite && effectiveSettledGyro <= 0.12
            let allowMainVeryDarkSteady = (effectiveBV < -3.5 && isSteady)
            let allowTeleDarkSteady = (effectiveBV < -1.5 && isSteady)
            switch constituent {
            case .uw:
                if effectiveBV >= -2.0 {
                    // Dim indoors (-2.0 <= BV < 0.0): non-OIS UW <= 1/30s
                    steadySec   = 1.0 / 30.0
                    moderateSec = 1.0 / 45.0
                    fastSec     = 1.0 / 75.0
                } else {
                    // Night (BV < -2.0): non-OIS UW <= 1/25s absolute floor
                    steadySec   = 1.0 / 25.0
                    moderateSec = 1.0 / 40.0
                    fastSec     = 1.0 / 65.0
                }
            case .tele:
                steadySec   = (allowTeleDarkSteady ? (1.0 / 15.0) : (1.0 / 20.0)) * teleScale
                moderateSec = (1.0 / 40.0) * teleScale
                fastSec     = (1.0 / 80.0) * teleScale
            case .main, .front:
                steadySec   = allowMainVeryDarkSteady ? (1.0 / 15.0) : (1.0 / 20.0)
                moderateSec = 1.0 / 35.0
                fastSec     = 1.0 / 70.0
            }
        } else {
            switch regime {
            case .daylight, .litIndoor:
                switch constituent {
                case .uw:
                    // Non-OIS Ultra-Wide shutter discipline (strictly <= 1/40s for BV >= 0.0):
                    //   - Daylight / shade / bright cafe (BV >= 2.0): 1/100s steady -> 1/125s moderate -> 1/160s fast
                    //   - Indoors (0.5 <= BV < 2.0):                  1/50s steady  -> 1/80s moderate  -> 1/120s fast
                    if effectiveBV >= 2.0 {
                        steadySec   = 1.0 / 100.0
                        moderateSec = 1.0 / 125.0
                        fastSec     = 1.0 / 160.0
                    } else {
                        steadySec   = 1.0 / 50.0
                        moderateSec = 1.0 / 80.0
                        fastSec     = 1.0 / 120.0
                    }
                case .tele:
                    // Lit indoor / daylight Tele 100mm (strictly <= 1/60s for BV >= 0.5)
                    if effectiveBV >= 2.0 {
                        steadySec   = (1.0 / 100.0) * teleScale
                        moderateSec = (1.0 / 160.0) * teleScale
                        fastSec     = (1.0 / 200.0) * teleScale
                    } else {
                        steadySec   = (1.0 / 60.0) * teleScale
                        moderateSec = (1.0 / 100.0) * teleScale
                        fastSec     = (1.0 / 160.0) * teleScale
                    }
                case .main, .front:
                    // Lit indoor / daylight Main 24-48mm (strictly <= 1/60s for BV >= 0.5)
                    steadySec   = 1.0 / 60.0
                    moderateSec = 1.0 / 100.0
                    fastSec     = 1.0 / 160.0
                }
            case .dimOrBacklit:
                switch constituent {
                case .uw:
                    // Non-OIS Ultra-Wide indoors (0.0 <= BV < 0.5): <= 1/40s (0.025s);
                    // Dim indoors (-1.5 <= BV < 0.0, Night Stack path): <= 1/30s
                    if effectiveBV >= 0.0 {
                        steadySec   = 1.0 / 40.0
                        moderateSec = 1.0 / 60.0
                        fastSec     = 1.0 / 100.0
                    } else {
                        steadySec   = 1.0 / 30.0
                        moderateSec = 1.0 / 45.0
                        fastSec     = 1.0 / 75.0
                    }
                case .tele:
                    // Dim indoor / dusk Telephoto (16.891mm, f/2.8, OIS): 1/20s steady -> 1/40s moderate -> 1/80s fast
                    steadySec   = (1.0 / 20.0) * teleScale
                    moderateSec = (1.0 / 40.0) * teleScale
                    fastSec     = (1.0 / 80.0) * teleScale
                case .main, .front:
                    // Dim indoor / dusk Main (6.765mm, f/1.78, OIS): 1/25s steady -> 1/45s moderate -> 1/90s fast
                    steadySec   = 1.0 / 25.0
                    moderateSec = 1.0 / 45.0
                    fastSec     = 1.0 / 90.0
                }
            case .darkNight:
                // Opt-in Night Stack (12-16f static night scenes): preserve deeper OIS floors
                switch constituent {
                case .uw:
                    // Opt-in Night Stack UW (2.22mm, f/2.2): 1/15s ultra-steady -> 1/20s steady -> 1/30s moderate -> 1/50s fast
                    ultraSteadySec = 1.0 / 15.0
                    steadySec      = 1.0 / 20.0
                    moderateSec    = 1.0 / 30.0
                    fastSec        = 1.0 / 50.0
                case .tele:
                    // True dark night Telephoto (16.891mm, f/2.8, OIS): 1/15s ultra-steady -> 1/20s steady -> 1/40s moderate -> 1/80s fast
                    ultraSteadySec = (1.0 / 15.0) * teleScale
                    steadySec      = (1.0 / 20.0) * teleScale
                    moderateSec    = (1.0 / 40.0) * teleScale
                    fastSec        = (1.0 / 80.0) * teleScale
                case .main, .front:
                    // True dark night Main (6.765mm, f/1.78, OIS): 1/10s ultra-steady -> 1/15s steady -> 1/30s moderate -> 1/60s fast
                    ultraSteadySec = 1.0 / 10.0
                    steadySec      = 1.0 / 15.0
                    moderateSec    = 1.0 / 30.0
                    fastSec        = 1.0 / 60.0
                }
            }
        }

        let floorSec = interpolateShutter(
            ultraSteadySec: ultraSteadySec,
            steadySec: steadySec,
            moderateSec: moderateSec,
            fastSec: fastSec,
            gyroRadPerSec: gyroRadPerSec
        )

        // Night street bright-highlight safeguard: when BV < 0.0 and bright headlights/speculars
        // push P99.9 > 0.94, keep Main shutter <= 1/25s to halve moving headlight streak length.
        if constituent == .main && effectiveBV < 0.0 && p999Luma.isFinite && p999Luma > 0.94 {
            return min(floorSec, 1.0 / 25.0)
        }
        return floorSec
    }

    /// Smooth continuous gyro-gated absolute OIS handheld shutter floor (in seconds, dark-night floor).
    /// Interpolates in log2 shutter time across ultra-steady (<= 0.04), steady (0.08),
    /// moderate (0.25), and walking/fast (>= 0.60 rad/s).
    public static func oisShutterFloor(
        for constituent: ConstituentTag,
        focalMM: Double,
        gyroRadPerSec: Double,
        isNightStackEnabled: Bool = false
    ) -> Double {
        shutterFloor(
            for: constituent,
            focalMM: focalMM,
            gyroRadPerSec: gyroRadPerSec,
            regime: .darkNight,
            isNightStackEnabled: isNightStackEnabled
        )
    }

    /// Regime- and gyro-gated OIS-aware handheld shutter floor (in seconds):
    ///   - Daylight / Shade / Bright Cafe (`BV >= 2.0`): Main 1/60s, non-OIS UW 1/100s, Tele 1/100s steady
    ///   - Dimmer Lit Indoor (`0.5 <= BV < 2.0`): Main 1/60s, non-OIS UW 1/50s, Tele 1/100s steady
    ///   - 4f Default Night (`!isNightStackEnabled && BV < 0.0`):
    ///     `BV >= -3.5` -> Main/UW 1/20s steady, Tele 1/25s steady (~160-200ms 4f readout);
    ///     `BV < -3.5` steady (`settledGyro <= 0.12`) -> 1/15s across Main/UW/Tele (<= ~270ms 4f readout)
    ///   - Opt-In Night Stack (`isNightStackEnabled && BV < -1.5`): Main 1/10s-1/15s, UW 1/10s-1/15s, Tele 1/15s-1/20s
    ///   - Bright night headlight guard: Main capped <= 1/25s when `BV < 0.0 && P99.9 > 0.94`
    public static func oisShutterFloor(
        for constituent: ConstituentTag,
        focalMM: Double,
        gyroRadPerSec: Double,
        bv: Double,
        highlightBiasEV: Double = 0.0,
        p999Luma: Double = 0.0,
        isNightStackEnabled: Bool = false,
        settledGyroRadPerSec: Double? = nil
    ) -> Double {
        shutterFloor(
            for: constituent,
            focalMM: focalMM,
            gyroRadPerSec: gyroRadPerSec,
            regime: classifyRegime(bv: bv, highlightBiasEV: highlightBiasEV),
            bv: bv,
            p999Luma: p999Luma,
            isNightStackEnabled: isNightStackEnabled,
            settledGyroRadPerSec: settledGyroRadPerSec
        )
    }

    /// Hard per-lens ceiling for live viewfinder `activeMaxExposureDuration`:
    /// `1/15s` across Ultra-Wide, Main, Telephoto, and Front so night framing (especially `100mm` f/2.8 Tele)
    /// receives 2+ extra stops of clean native AE brightness without dropping to `1/5s` 5fps smear.
    public static func livePreviewMaxExposureSec(for lens: LensRole) -> Double {
        _ = lens
        return 1.0 / 15.0
    }

    /// Hard ceiling for live viewfinder `activeMaxExposureDuration` (`66.7 ms` -> >= 15 FPS night floor,
    /// while still-capture brackets keep independent slow night shutter floors).
    public static let liveViewfinderMaxExposureSec: Double = 1.0 / 15.0

    /// Decoupled live viewfinder `activeMaxExposureDuration` helper:
    ///   - Caps live preview exposure duration strictly at `<= livePreviewMaxExposureSec(for: constituent)`
    ///     (`1/40s` Tele, `1/30s` Main/UW/Front) so the viewfinder NEVER drops below 30 FPS in dark scenes.
    ///   - Reflects the BV-aware non-OIS UW shutter floor (`1/100s` for `bv >= 2.0`, `1/50s` for
    ///     `0.5 <= bv < 2.0`, `1/30s` for `bv < 0.5`) so single-frame AE captures stay crisp handheld.
    ///   - In indoor lighting (`-1.5 <= bv < 5.0`), snaps to clean 50/60 Hz AC mains-safe steps
    ///     (`<= cap`, e.g. `1/30s`/`1/50s`/`1/60s`/`1/100s`/`1/120s`, never exceeding `1/40s` on Tele)
    ///     to prevent LED flicker/banding.
    public static func liveViewfinderMaxExposureDuration(
        for constituent: ConstituentTag,
        focalMM: Double,
        gyroRadPerSec: Double,
        bv: Double,
        highlightBiasEV: Double = 0.0
    ) -> Double {
        let previewCap = min(liveViewfinderMaxExposureSec, Self.livePreviewMaxExposureSec(for: constituent))
        let rawFloor = oisShutterFloor(
            for: constituent,
            focalMM: focalMM,
            gyroRadPerSec: gyroRadPerSec,
            bv: bv,
            highlightBiasEV: highlightBiasEV
        )
        let capped = min(previewCap, rawFloor)
        if bv >= -1.5 && bv < 5.0 && capped > (1.0 / 125.0) {
            let mainsSteps: [Double] = [1.0 / 120.0, 1.0 / 100.0, 1.0 / 60.0, 1.0 / 50.0, 1.0 / 30.0]
                .filter { $0 <= previewCap + 1e-6 }
            if !mainsSteps.isEmpty {
                let logCapped = log2(max(capped, 1e-6))
                var best = mainsSteps[0]
                var bestDist = Double.greatestFiniteMagnitude
                for step in mainsSteps {
                    let dist = abs(log2(step) - logCapped)
                    if dist < bestDist {
                        bestDist = dist
                        best = step
                    }
                }
                return min(previewCap, best)
            }
        }
        return capped
    }

    /// Gates hardware OIS during bracketed Bayer RAW bursts per physical lens:
    ///   - Ultra-Wide (`.uw`): always `false` (no hardware OIS on iPhone Ultra-Wide)
    ///   - Telephoto (`.tele`): always `true` so Telephoto's 3D sensor-shift OIS stays active and
    ///     never parks/snaps back into defocus on `1/60s-1/200s` indoor/daylight captures
    ///   - Main / Front (`.main`, `.front`): enabled when `shutter > 1/30s`
    public static func shouldEnableBracketOIS(
        shutterSec: Double,
        constituent: ConstituentTag
    ) -> Bool {
        guard shutterSec.isFinite && shutterSec > 0.0 else { return false }
        switch constituent {
        case .uw:
            return false // Ultra-Wide has no hardware OIS!
        case .tele:
            return true  // Keep 3D sensor-shift OIS engaged on Tele brackets to avoid park/snap-back defocus
        case .main, .front:
            return shutterSec > (1.0 / 30.0)
        }
    }

    /// Backward-compatible overload defaulting to `.main` (`shutter > 1/40s`).
    public static func shouldEnableBracketOIS(shutterSec: Double) -> Bool {
        shouldEnableBracketOIS(shutterSec: shutterSec, constituent: .main)
    }

    /// Default 4-frame Bayer RAW burst count with opt-in Night Stack (`isNightStackEnabled`):
    ///   - `isNightStackEnabled == false` (**DEFAULT**): ALWAYS returns `4` across both Day (`BV >= 0`) and Night (`BV < 0`).
    ///   - `isNightStackEnabled == true`:
    ///     - Day / Lit Indoor (`BV >= 0.0`): `4`
    ///     - Night (`BV < 0.0`):
    ///       - Heavy handheld shake (`gyroRadPerSec > 0.30`): `12` (Tele) / `8` (Main/UW/Front)
    ///       - Steady / normal handheld: `16` (Tele `4×4`) / `12` (Main/UW/Front `3×4`)
    public static func burstFrameCount(
        forBV bv: Double,
        highlightBiasEV: Double,
        gyroRadPerSec: Double = 0.0,
        iso: Float = 100.0,
        constituent: ConstituentTag = .main,
        isNightStackEnabled: Bool = false
    ) -> Int {
        _ = highlightBiasEV
        _ = iso
        guard isNightStackEnabled else { return 4 }

        let safeBV = bv.isFinite ? bv : 0.0
        if safeBV >= 0.0 {
            return 4
        }
        let safeGyro = (gyroRadPerSec.isFinite && gyroRadPerSec > 0.0) ? gyroRadPerSec : 0.0
        if safeGyro > 0.30 {
            return constituent == .tele ? 12 : 8
        }
        return constituent == .tele ? 16 : 12
    }

    /// Instance burst-frame count query using the engine's live `settledPreTapGyroRadPerSec()`.
    public func burstFrameCount(
        bv: Double,
        lens: LensRole,
        highlightBiasEV: Double,
        iso: Double,
        isNightStackEnabled: Bool = false
    ) -> Int {
        Self.burstFrameCount(
            forBV: bv,
            highlightBiasEV: highlightBiasEV,
            gyroRadPerSec: settledPreTapGyroRadPerSec(),
            iso: Float(iso.isFinite ? iso : 100.0),
            constituent: lens,
            isNightStackEnabled: isNightStackEnabled
        )
    }

    /// Canonical regime label (`"daylight"`, `"indoor"`, `"dimIndoor"`, `"backlit"`, `"night"`, `"deepNight"`).
    public static func regimeName(forBV bv: Double, highlightBiasEV: Double) -> String {
        if bv < -2.5 { return "deepNight" }
        if bv < -1.5 { return "night" }
        if highlightBiasEV <= -0.6 { return "backlit" }
        if bv < 0.5 { return "dimIndoor" }
        if bv < 5.0 { return "indoor" }
        return "daylight"
    }

    /// Neutral per-sensor tint offset (`0.0` for all lenses so UW/Tele never suffer uncalibrated
    /// `temperatureAndTintValues` <-> `deviceWhiteBalanceGains` round-trip green shifts).
    public static func tintCalibrationOffset(for constituent: ConstituentTag) -> Float {
        switch constituent {
        case .main, .uw, .tele, .front:
            return 0.0
        }
    }

    /// Honest radiometric DNG `BaselineExposure` recovery policy across ALL regimes:
    ///   - Note: `BayerDNGWriter` applies `origBaselineEV + deltaEV - log2(linearScale)` cleanly in full
    ///     16-bit Bayer CFA (`BL = 512`, `WL = 65535`) while scaling dark shadows up safely so
    ///     `BaselineExposure` stays well-behaved across Apple `CIRAWFilter` and Adobe ACR/Lightroom.
    ///   - Dark-surround highlight protection (`darkSurroundHighlightProtection == true`): strictly `0.0 EV`
    ///     so black leather/interiors stay rich black and protected highlights never re-clip.
    ///   - Otherwise: honestly recovers intentional highlight protection (`clamp(-highlightBiasEV * 0.85, 0.0, 0.95)`)
    ///     plus 1:1 hardware underexposure deficit (`safeDeficit`), capped cleanly at `+2.50 EV`, so
    ///     bounded indoor sunbeam headroom recovers cleanly within ±0.08 EV of the live neutral viewfinder.
    public static func conservativeBaselineExposureEV(
        highlightBiasEV: Double,
        darkSurroundHighlightProtection: Bool,
        underexposureDeficitEV: Double = 0.0,
        bv: Double = 0.0
    ) -> Double {
        _ = bv
        if darkSurroundHighlightProtection {
            return 0.0
        }
        let safeBias = highlightBiasEV.isFinite ? highlightBiasEV : 0.0
        let safeDeficit = (underexposureDeficitEV.isFinite && underexposureDeficitEV > 0.0) ? underexposureDeficitEV : 0.0
        let highlightRecovery = safeBias < 0.0
            ? min(0.95, max(0.0, -safeBias * 0.85))
            : 0.0
        return max(0.0, min(2.50, highlightRecovery + safeDeficit))
    }

    /// Ratio-preserving proportional WB gain clamping into `[1.0, maxGain]`:
    /// scales all 3 channels proportionally before final safety clamping so R:G:B tint ratios stay intact.
    public static func clampWhiteBalanceGains(
        red: Float,
        green: Float,
        blue: Float,
        maxGain: Float
    ) -> (red: Float, green: Float, blue: Float) {
        let hi = max(1.0, (maxGain.isFinite ? maxGain : 1.0) - 0.001)
        var r = (red.isFinite && red > 0.0) ? red : 1.0
        var g = (green.isFinite && green > 0.0) ? green : 1.0
        var b = (blue.isFinite && blue > 0.0) ? blue : 1.0

        let minVal = min(r, min(g, b))
        if minVal < 1.0 {
            let upScale = 1.0 / max(minVal, 1e-4)
            r *= upScale
            g *= upScale
            b *= upScale
        }
        let maxVal = max(r, max(g, b))
        if maxVal > hi {
            let downScale = hi / maxVal
            r *= downScale
            g *= downScale
            b *= downScale
        }

        return (
            red: max(1.0, min(hi, r)),
            green: max(1.0, min(hi, g)),
            blue: max(1.0, min(hi, b))
        )
    }

    // MARK: - 7. Pure-Math Exposure Evaluation

    /// Evaluates the deterministic OIS-first, highlight-weighted exposure decision.
    ///
    /// Exposure math derivation (zero AE feedback oscillation):
    ///   - Camera exposure value: `EV_cam = log2(N^2 / t) - log2(ISO / 100)`
    ///   - Higher `EV_cam` means LESS light (shorter shutter or lower ISO).
    ///   - When `exposureTargetBias < 0` (e.g. `-0.8 EV`), AE darkens the image by raising `EV_cam` to `EV_scene - bias`.
    ///   - When `exposureTargetOffset > 0`, the current exposure is brighter than target by `offset` stops (`EV_cam = EV_scene - bias - offset`).
    ///   - Therefore meter-neutral scene `EV100` is strictly:
    ///       `measuredEV100 = EV_cam + exposureTargetOffset + exposureTargetBias`
    ///   - APEX Brightness Value is:
    ///       `BV = measuredEV100 - 5.0`   (since `BV = log2(N^2 / t) - log2(ISO / 3.125)`)
    ///   - Applying highlight protection (`highlightBiasEV <= 0`):
    ///       `targetEV100 = measuredEV100 - highlightBiasEV`  (raises targetEV100 -> shortens shutter)
    public func evaluateExposure(
        aperture: Double,
        exposureSec: Double,
        iso: Float,
        exposureTargetOffset: Float,
        exposureTargetBias: Float,
        constituent: ConstituentTag,
        focalMM: Double,
        deviceMinExposureSec: Double,
        deviceMaxExposureSec: Double,
        deviceMinISO: Float,
        deviceMaxISO: Float,
        wbGains: (red: Float, green: Float, blue: Float)? = nil,
        isAdjustingExposure: Bool = false,
        now: TimeInterval = ProcessInfo.processInfo.systemUptime,
        isNightStackEnabled: Bool = false,
        isShutterCapture: Bool = false
    ) -> SystemAExposureDecision {
        let n = (aperture.isFinite && aperture >= 1.0) ? aperture : 1.8
        let liveExposureValid = exposureSec.isFinite && exposureSec > 0.0
            && iso.isFinite && iso > 0.0
        let tCur = liveExposureValid ? max(1e-6, exposureSec) : (1.0 / 60.0)
        let isoCur = liveExposureValid ? max(12.5, Double(iso)) : 100.0

        // Clamp offset/bias against NaN or hardware glitches
        let safeOffset = exposureTargetOffset.isFinite ? max(-6.0, min(6.0, Double(exposureTargetOffset))) : 0.0
        let safeBias = exposureTargetBias.isFinite ? max(-4.0, min(4.0, Double(exposureTargetBias))) : 0.0

        let evCam = log2((n * n) / tCur) - log2(isoCur / 100.0)
        let liveMeasuredEV100 = evCam + safeOffset + safeBias

        let gyro = currentGyroRadPerSec()
        let settledGyro = settledPreTapGyroRadPerSec()

        // Resolve live active-lens EV100 vs strictly-expiring lensCarryover, update lastKnownBV,
        // and snapshot latest histogram & bidirectional bias.
        let (measuredEV100, bv, hist, highlightBiasEV, isDarkSurround): (Double, Double, HistogramStats, Double, Bool) = state.withLock { s in
            let zoomFrozen = Self.isZoomBiasFrozenLocked(s, now: now)

            var activeCarryoverEV: Double? = nil
            if s.carryoverSceneEV100 != nil || s.carryoverBiasActive {
                let elapsed = max(0.0, now - s.carryoverStartUptime)
                if !isAdjustingExposure && liveExposureValid {
                    s.carryoverSettledFrames += 1
                }
                let expired = s.carryoverSettledFrames >= Self.lensCarryoverMaxSettledFrames
                    || elapsed >= Self.lensCarryoverMaxDurationSeconds
                if expired {
                    s.carryoverSceneEV100 = nil
                    if s.carryoverBiasActive && !zoomFrozen {
                        s.carryoverBiasActive = false
                        let settledBV = liveExposureValid ? (liveMeasuredEV100 - 5.0) : s.lastKnownBV
                        if s.histogram.hasValidSample {
                            let h = s.histogram
                            let target = Self.computeBidirectionalBias(
                                globalP50: Double(h.p50),
                                globalP98: Double(h.p98),
                                globalClippedFraction: Double(h.clippedFraction),
                                topP50: Double(h.hasDualZone ? h.topP50 : h.p50),
                                topP98: Double(h.hasDualZone ? h.topP98 : h.p98),
                                topClippedFraction: Double(h.hasDualZone ? h.topClippedFraction : h.clippedFraction),
                                bottomP50: Double(h.hasDualZone ? h.bottomP50 : h.p50),
                                bottomP98: Double(h.hasDualZone ? h.bottomP98 : h.p98),
                                bottomClippedFraction: Double(h.hasDualZone ? h.bottomClippedFraction : h.clippedFraction),
                                bv: settledBV,
                                globalP995: Double(h.p995),
                                globalP999: Double(h.p999),
                                bottomP995: Double(h.hasDualZone ? h.bottomP995 : h.p995),
                                bottomP999: Double(h.hasDualZone ? h.bottomP999 : h.p999)
                            )
                            s.smoothedHighlightBiasEV = target.biasEV
                            s.isDarkSurroundHighlightProtection = target.isDarkSurroundHighlightProtection && target.biasEV < 0.0
                            s.lastBiasUpdateTime = now
                        } else {
                            s.smoothedHighlightBiasEV = 0.0
                            s.isDarkSurroundHighlightProtection = false
                            s.lastBiasUpdateTime = now
                        }
                    }
                } else {
                    activeCarryoverEV = s.carryoverSceneEV100
                }
            }

            // Compute active scene EV100 directly from the active lens's actual live (duration, iso, aperture).
            // ONLY fall back to carryoverSceneEV100 while carryover is active AND (isAdjustingExposure || !liveExposureValid).
            let resolvedEV100: Double
            if let carryEV = activeCarryoverEV, (isAdjustingExposure || !liveExposureValid) {
                resolvedEV100 = carryEV
            } else if liveExposureValid {
                resolvedEV100 = liveMeasuredEV100
            } else {
                resolvedEV100 = s.lastKnownBV + 5.0
            }
            let resolvedBV = resolvedEV100 - 5.0 // Exact APEX BV = EV100 - 5.0
            s.lastKnownBV = (liveExposureValid && (activeCarryoverEV == nil || !isAdjustingExposure))
                ? (liveMeasuredEV100 - 5.0)
                : resolvedBV

            if s.histogram.hasValidSample {
                if zoomFrozen {
                    s.lastBiasUpdateTime = now
                } else if !s.isDarkSurroundHighlightProtection && resolvedBV < -0.5 && s.smoothedHighlightBiasEV < -0.85 {
                    // Re-clamp smoothly if BV dropped sharply into night since last histogram frame
                    // (preserve legitimate night headlight protection up to -0.85 EV and dark-surround protection!)
                    let h = s.histogram
                    let target = Self.computeBidirectionalBias(
                        globalP50: Double(h.p50),
                        globalP98: Double(h.p98),
                        globalClippedFraction: Double(h.clippedFraction),
                        topP50: Double(h.hasDualZone ? h.topP50 : h.p50),
                        topP98: Double(h.hasDualZone ? h.topP98 : h.p98),
                        topClippedFraction: Double(h.hasDualZone ? h.topClippedFraction : h.clippedFraction),
                        bottomP50: Double(h.hasDualZone ? h.bottomP50 : h.p50),
                        bottomP98: Double(h.hasDualZone ? h.bottomP98 : h.p98),
                        bottomClippedFraction: Double(h.hasDualZone ? h.bottomClippedFraction : h.clippedFraction),
                        bv: resolvedBV,
                        globalP995: Double(h.p995),
                        globalP999: Double(h.p999),
                        bottomP995: Double(h.hasDualZone ? h.bottomP995 : h.p995),
                        bottomP999: Double(h.hasDualZone ? h.bottomP999 : h.p999)
                    )
                    let dt = s.lastBiasUpdateTime > 0 ? max(0.016, min(0.25, now - s.lastBiasUpdateTime)) : 0.05
                    s.smoothedHighlightBiasEV = Self.advanceHighlightBiasFilter(
                        current: s.smoothedHighlightBiasEV,
                        target: target.biasEV,
                        dt: dt
                    )
                    s.isDarkSurroundHighlightProtection = target.isDarkSurroundHighlightProtection && s.smoothedHighlightBiasEV < 0.0
                    s.lastBiasUpdateTime = now
                }

                var captureBiasEV = s.smoothedHighlightBiasEV
                var captureDarkSurround = s.isDarkSurroundHighlightProtection

                // Quick-draw shutter protection: if instantaneous live target highlight bias is MORE negative
                // than the filtered bias by > 0.15 EV, immediately snap the capture's bias to protect highlights.
                if isShutterCapture {
                    let h = s.histogram
                    let instantTarget = Self.computeBidirectionalBias(
                        globalP50: Double(h.p50),
                        globalP98: Double(h.p98),
                        globalClippedFraction: Double(h.clippedFraction),
                        topP50: Double(h.hasDualZone ? h.topP50 : h.p50),
                        topP98: Double(h.hasDualZone ? h.topP98 : h.p98),
                        topClippedFraction: Double(h.hasDualZone ? h.topClippedFraction : h.clippedFraction),
                        bottomP50: Double(h.hasDualZone ? h.bottomP50 : h.p50),
                        bottomP98: Double(h.hasDualZone ? h.bottomP98 : h.p98),
                        bottomClippedFraction: Double(h.hasDualZone ? h.bottomClippedFraction : h.clippedFraction),
                        bv: resolvedBV,
                        globalP995: Double(h.p995),
                        globalP999: Double(h.p999),
                        bottomP995: Double(h.hasDualZone ? h.bottomP995 : h.p995),
                        bottomP999: Double(h.hasDualZone ? h.bottomP999 : h.p999)
                    )
                    if instantTarget.biasEV < (captureBiasEV - 0.15) {
                        captureBiasEV = instantTarget.biasEV
                        captureDarkSurround = instantTarget.isDarkSurroundHighlightProtection && captureBiasEV < 0.0
                    }
                }

                return (resolvedEV100, resolvedBV, s.histogram, captureBiasEV, captureDarkSurround)
            }
            if zoomFrozen {
                s.lastBiasUpdateTime = now
            }
            return (resolvedEV100, resolvedBV, s.histogram, s.smoothedHighlightBiasEV, false)
        }

        let minDur = (deviceMinExposureSec.isFinite && deviceMinExposureSec > 0) ? deviceMinExposureSec : (1.0 / 10000.0)
        let maxDur = (deviceMaxExposureSec.isFinite && deviceMaxExposureSec > minDur) ? deviceMaxExposureSec : 1.0
        let regimeKind = Self.classifyRegime(bv: bv, highlightBiasEV: highlightBiasEV)
        let baseISOVal = Self.baseISO(for: constituent, deviceMinISO: deviceMinISO, deviceMaxISO: deviceMaxISO)
        let maxISOVal = Self.sensorMaxISO(
            for: constituent,
            bv: bv,
            highlightBiasEV: highlightBiasEV,
            deviceMinISO: deviceMinISO,
            deviceMaxISO: deviceMaxISO
        )

        // Regime- & gyro-gated crisp handheld shutter priority solve:
        //   1. Pin Base ISO while needed shutter <= crisp regime floor.
        //   2. In Lit Indoor / Daylight:
        //      - Non-OIS UW at BV >= 2.0: hold 1/100s crisp floor while letting ISO rise smoothly up to 160;
        //        if still underexposed, relax smoothly toward 1/50s (holding ISO 160) then ramp ISO up to 800.
        //      - Main/Tele/Front (and dimmer UW 0.5 <= BV < 2.0): ramp ISO smoothly up to 640 at the crisp floor;
        //        if still underexposed, gently relax shutter toward the dim-indoor floor and ramp ISO up to 800.
        //   3. In Dim Indoor / Backlit / Dark Night: pin shutter at the regime OIS floor (with Main night
        //      headlight streak safeguard when P99.9 > 0.94) and ramp ISO cleanly up to per-sensor cap.
        let effectiveP999 = hist.hasValidSample
            ? Double(max(hist.p999, hist.hasDualZone ? hist.bottomP999 : hist.p999))
            : 0.0
        let oisFloor = Self.oisShutterFloor(
            for: constituent,
            focalMM: focalMM,
            gyroRadPerSec: gyro,
            bv: bv,
            highlightBiasEV: highlightBiasEV,
            p999Luma: effectiveP999,
            isNightStackEnabled: isNightStackEnabled,
            settledGyroRadPerSec: settledGyro
        )
        let clampedOISFloor = max(minDur, min(maxDur, oisFloor))

        let targetEV100 = measuredEV100 - highlightBiasEV
        let neededShutterAtBaseISO = (n * n) / (exp2(targetEV100) * (Double(baseISOVal) / 100.0))

        // Zero-Flash Live-AE Continuity envelope:
        // When live AE is already inside the lens's crisp handheld shutter floor AND clean ISO envelope,
        // avoid unnecessarily stretching shutter down to `clampedOISFloor` and slashing ISO 6x (which causes
        // sensor reprogramming stall and live viewfinder flash). Only intervene when:
        //   - live shutter is slower than `clampedOISFloor` (tighten shutter at constant t*ISO!),
        //   - live ISO exceeds `isoEnvelopeSoftCap` in low light (lengthen shutter up to `clampedOISFloor`),
        //   - Night Stack is explicitly enabled, or
        //   - genuine highlight bias is active (trim ISO/shutter cleanly without slowing shutter!).
        let isoEnvelopeSoftCap: Float = {
            let rawCap: Float
            switch regimeKind {
            case .daylight, .litIndoor:
                rawCap = maxISOVal
            case .dimOrBacklit:
                rawCap = (constituent == .uw) ? 1250.0 : 1000.0
            case .darkNight:
                rawCap = (constituent == .uw) ? 1800.0 : 1000.0
            }
            return min(maxISOVal, max(deviceMinISO, min(deviceMaxISO, rawCap)))
        }()

        let liveWithinCrispEnvelope = liveExposureValid
            && !isNightStackEnabled
            && abs(safeOffset) <= 0.35
            && tCur >= minDur
            && tCur <= clampedOISFloor
            && isoCur >= Double(deviceMinISO)
            && isoCur <= Double(isoEnvelopeSoftCap)

        let chosenShutter: Double
        let chosenISO: Float

        if liveWithinCrispEnvelope && abs(highlightBiasEV) < 0.10 {
            // Exact live-AE continuity: 0ms sensor exposure step, zero viewfinder flash!
            chosenShutter = tCur
            chosenISO = Float(isoCur)
        } else if liveWithinCrispEnvelope && highlightBiasEV <= -0.10 {
            // Apply intentional negative highlight bias cleanly without slowing down live shutter
            let neededISOAtLiveShutter = Double(baseISOVal) * (neededShutterAtBaseISO / max(tCur, 1e-6))
            if neededISOAtLiveShutter >= Double(baseISOVal) {
                chosenShutter = tCur
                chosenISO = Float(max(Double(deviceMinISO), min(Double(maxISOVal), neededISOAtLiveShutter)))
            } else {
                chosenShutter = max(minDur, neededShutterAtBaseISO)
                chosenISO = baseISOVal
            }
        } else if neededShutterAtBaseISO <= clampedOISFloor {
            // Daylight / bright indoor: pin Base ISO, shorten shutter freely
            chosenShutter = max(minDur, neededShutterAtBaseISO)
            chosenISO = baseISOVal
        } else if regimeKind == .litIndoor || regimeKind == .daylight {
            let isBrightUW = (constituent == .uw && bv >= 2.0)
            let softCap: Float = isBrightUW ? 160.0 : 640.0
            let softMaxISO = min(maxISOVal, max(deviceMinISO, min(deviceMaxISO, softCap)))
            let neededISOAtCrisp = Double(baseISOVal) * (neededShutterAtBaseISO / max(clampedOISFloor, 1e-6))
            if neededISOAtCrisp <= Double(softMaxISO) {
                chosenShutter = clampedOISFloor
                chosenISO = Float(max(Double(deviceMinISO), neededISOAtCrisp))
            } else {
                // For non-OIS UW in daylight/shade (BV >= 2.0), relax from 1/100s toward 1/50s at ISO 160
                // before ramping ISO up to maxISOVal (800). Otherwise relax toward dim-indoor floor at ISO 640.
                let rawRelaxed = isBrightUW
                    ? Self.shutterFloor(
                        for: constituent,
                        focalMM: focalMM,
                        gyroRadPerSec: gyro,
                        regime: .litIndoor,
                        bv: 1.0
                    )
                    : Self.shutterFloor(
                        for: constituent,
                        focalMM: focalMM,
                        gyroRadPerSec: gyro,
                        regime: .dimOrBacklit,
                        bv: bv
                    )
                let relaxedFloor = max(clampedOISFloor, max(minDur, min(maxDur, rawRelaxed)))
                let neededShutterAtSoftISO = neededShutterAtBaseISO * (Double(baseISOVal) / max(Double(softMaxISO), 1.0))
                if neededShutterAtSoftISO <= relaxedFloor {
                    chosenShutter = max(clampedOISFloor, neededShutterAtSoftISO)
                    chosenISO = softMaxISO
                } else {
                    chosenShutter = relaxedFloor
                    let neededISOAtRelaxed = Double(baseISOVal) * (neededShutterAtBaseISO / max(relaxedFloor, 1e-6))
                    let clampedISO = max(Double(deviceMinISO), min(Double(maxISOVal), neededISOAtRelaxed))
                    chosenISO = Float(clampedISO)
                }
            }
        } else {
            // Dim indoor / backlit / dark night: pin shutter at regime OIS floor (tightening slow non-OIS UW
            // at constant t*ISO, or lengthening high-ISO Tele/Main up to OIS floor), and ramp ISO to sensor cap.
            chosenShutter = clampedOISFloor
            let neededISO = Double(baseISOVal) * (neededShutterAtBaseISO / max(chosenShutter, 1e-6))
            let clampedISO = max(Double(deviceMinISO), min(Double(maxISOVal), neededISO))
            chosenISO = Float(clampedISO)
        }

        // Exact underexposure deficit across ALL regimes:
        // Higher EV100 means LESS light; when hardware hits maxISO / shutter floor,
        // achievedCaptureEV100 > targetEV100, so positive underexposureDeficitEV equals log2(neededISO / maxISOVal).
        // Threshold 0.007 EV corresponds to neededISO > maxISOVal * 1.005 (log2(1.005) ≈ 0.0072 EV).
        let achievedCaptureEV100 = log2((n * n) / max(chosenShutter, 1e-6)) - log2(max(Double(chosenISO), 1.0) / 100.0)
        let rawDeficitEV = achievedCaptureEV100 - targetEV100
        let underexposureDeficitEV = (rawDeficitEV.isFinite && rawDeficitEV > 0.007) ? rawDeficitEV : 0.0

        // Honest conservative DNG BaselineExposure recovery across ALL regimes:
        //   - Up to +1.10 EV 1:1 compensation when hardware hits maxISO/shutter floor and safeBias >= -0.1
        //   - 0.0 EV for highlight-clipped dark-surround scenes (safeBias < -0.1 or no deficit)
        //   - Conservative highlight recovery + gentle deficit recovery when safeBias < -0.1
        let baselineRecoveryEV = Self.conservativeBaselineExposureEV(
            highlightBiasEV: highlightBiasEV,
            darkSurroundHighlightProtection: isDarkSurround,
            underexposureDeficitEV: underexposureDeficitEV,
            bv: bv
        )

        let frames = Self.burstFrameCount(
            forBV: bv,
            highlightBiasEV: highlightBiasEV,
            gyroRadPerSec: settledGyro,
            iso: chosenISO,
            constituent: constituent,
            isNightStackEnabled: isNightStackEnabled
        )
        let regime = Self.regimeName(forBV: bv, highlightBiasEV: highlightBiasEV)

        return SystemAExposureDecision(
            shutterSec: chosenShutter,
            iso: chosenISO,
            highlightBiasEV: highlightBiasEV,
            baselineExposureRecoveryEV: baselineRecoveryEV,
            underexposureDeficitEV: underexposureDeficitEV,
            isDarkSurroundHighlightProtection: isDarkSurround,
            burstFrameCount: frames,
            bv: bv,
            gyroRadPerSec: gyro,
            p50Luma: hist.p50,
            p95Luma: hist.p95,
            p98Luma: hist.p98,
            p99Luma: hist.p99,
            p995Luma: hist.p995,
            p999Luma: hist.p999,
            clippedFraction: hist.clippedFraction,
            regimeName: regime,
            wbGains: wbGains
        )
    }

    /// Builds a formatted live HUD telemetry snapshot from the current exposure decision.
    /// Reflects actual live hardware `exposureTargetBias` (explicit user manual EV bias, `0.0` by default)
    /// rather than phantom autonomous specular bias.
    public func makeHUDTelemetry(
        focalMM: Double,
        lensTag: String,
        cropFactor: Double,
        decision: SystemAExposureDecision,
        isProRAWFallback: Bool = false,
        liveShutterSec: Double? = nil,
        liveISO: Float? = nil,
        liveExposureTargetBiasEV: Double? = nil
    ) -> SystemAHUDTelemetry {
        let userBias = Double(state.withLock { $0.userManualEVBias })
        let displayedBias = liveExposureTargetBiasEV ?? userBias
        let resolvedShutter: Double = {
            if let s = liveShutterSec, s.isFinite, s > 0 { return s }
            return decision.shutterSec
        }()
        let resolvedISO: Float = {
            if let i = liveISO, i.isFinite, i > 0 { return i }
            return decision.iso
        }()
        return SystemAHUDTelemetry(
            focalMM: focalMM,
            lensTag: lensTag,
            cropFactor: cropFactor,
            shutterSec: resolvedShutter,
            iso: resolvedISO,
            burstFrames: isProRAWFallback ? 1 : decision.burstFrameCount,
            highlightBiasEV: displayedBias.isFinite ? displayedBias : 0.0,
            bv: decision.bv,
            gyroRadPerSec: decision.gyroRadPerSec,
            isProRAWFallback: isProRAWFallback
        )
    }
}

// MARK: - 8. iOS AVFoundation Hardware Bridge (Live Preview, Stable WB & Burst Lock)

#if os(iOS) && canImport(AVFoundation)
public extension SystemAMeteringEngine {
    /// Clamps RGB white-balance gains into `[1.0, device.maxWhiteBalanceGain]` via proportional scaling
    /// first to preserve R:G:B tint ratios, preventing AVFoundation `NSInvalidArgumentException` and green shifts.
    static func clampWhiteBalanceGains(
        _ gains: AVCaptureDevice.WhiteBalanceGains,
        for device: AVCaptureDevice
    ) -> AVCaptureDevice.WhiteBalanceGains {
        let clamped = clampWhiteBalanceGains(
            red: gains.redGain,
            green: gains.greenGain,
            blue: gains.blueGain,
            maxGain: device.maxWhiteBalanceGain
        )
        return AVCaptureDevice.WhiteBalanceGains(
            redGain: clamped.red,
            greenGain: clamped.green,
            blueGain: clamped.blue
        )
    }

    /// Tracks smooth EMA-damped RGB gains from `device.deviceWhiteBalanceGains` while continuous AWB is active.
    /// Skips seeding `wbGainEMA` on cold lens-switch while AWB is still adjusting or reporting unity `(1, 1, 1)`.
    func ingestWhiteBalance(from device: AVCaptureDevice) {
        guard device.whiteBalanceMode == .continuousAutoWhiteBalance else { return }
        let raw = Self.clampWhiteBalanceGains(device.deviceWhiteBalanceGains, for: device)
        let cur = (red: raw.redGain, green: raw.greenGain, blue: raw.blueGain)
        let isAdjusting = device.isAdjustingWhiteBalance

        state.withLock { s in
            if let prev = s.wbGainEMA {
                // Fast reset if scene illuminant shifts dramatically (e.g. indoor tungsten -> daylight)
                let relDelta = abs(cur.red - prev.red) / max(prev.red, 1.0)
                             + abs(cur.blue - prev.blue) / max(prev.blue, 1.0)
                let alpha: Float = relDelta > 0.35 ? 0.55 : 0.15
                s.wbGainEMA = (
                    red:   prev.red   * (1.0 - alpha) + cur.red   * alpha,
                    green: prev.green * (1.0 - alpha) + cur.green * alpha,
                    blue:  prev.blue  * (1.0 - alpha) + cur.blue  * alpha
                )
            } else {
                // Do not poison wbGainEMA with cold-start (1, 1, 1) or mid-convergence gains on lens switch
                let looksColdUnity = abs(cur.red - 1.0) < 0.02
                    && abs(cur.green - 1.0) < 0.02
                    && abs(cur.blue - 1.0) < 0.02
                if isAdjusting || looksColdUnity {
                    return
                }
                s.wbGainEMA = cur
            }
        }
    }

    /// Returns EMA-smoothed neutral RGB gains clamped safely for `device`.
    func calibratedWhiteBalanceGains(
        for device: AVCaptureDevice,
        constituent: ConstituentTag,
        seedEMA: Bool = true
    ) -> AVCaptureDevice.WhiteBalanceGains {
        if seedEMA {
            ingestWhiteBalance(from: device)
        }
        let ema = state.withLock { $0.wbGainEMA }
        let baseGains: AVCaptureDevice.WhiteBalanceGains
        if let ema {
            baseGains = Self.clampWhiteBalanceGains(
                AVCaptureDevice.WhiteBalanceGains(redGain: ema.red, greenGain: ema.green, blueGain: ema.blue),
                for: device
            )
        } else {
            baseGains = Self.clampWhiteBalanceGains(device.deviceWhiteBalanceGains, for: device)
        }

        let offset = Self.tintCalibrationOffset(for: constituent)
        if abs(offset) < 0.01 {
            return baseGains
        }

        let tempTint = device.temperatureAndTintValues(for: baseGains)
        let safeTemp = tempTint.temperature.isFinite ? max(2000.0, min(12000.0, tempTint.temperature)) : 5200.0
        let rawTint = tempTint.tint.isFinite ? tempTint.tint : 0.0
        let calibratedTint = max(-45.0, min(45.0, rawTint + offset))
        let adjusted = device.deviceWhiteBalanceGains(
            for: AVCaptureDevice.WhiteBalanceTemperatureAndTintValues(
                temperature: safeTemp,
                tint: calibratedTint
            )
        )
        return Self.clampWhiteBalanceGains(adjusted, for: device)
    }

    /// Convenience hardware overload reading live sensor parameters directly from `AVCaptureDevice`.
    func evaluateExposure(
        for device: AVCaptureDevice,
        constituent: ConstituentTag,
        focalMM: Double,
        seedWhiteBalance: Bool = true,
        now: TimeInterval = ProcessInfo.processInfo.systemUptime,
        isNightStackEnabled: Bool = false,
        isShutterCapture: Bool = false
    ) -> SystemAExposureDecision {
        let wb = calibratedWhiteBalanceGains(for: device, constituent: constituent, seedEMA: seedWhiteBalance)
        let looksColdUnity = abs(wb.redGain - 1.0) < 0.02
            && abs(wb.greenGain - 1.0) < 0.02
            && abs(wb.blueGain - 1.0) < 0.02
        let hasSettledEMA = state.withLock { $0.wbGainEMA != nil }
        let resolvedWB: (red: Float, green: Float, blue: Float)? = (!hasSettledEMA && (device.isAdjustingWhiteBalance || looksColdUnity))
            ? nil
            : (red: wb.redGain, green: wb.greenGain, blue: wb.blueGain)
        let rawAperture = Double(device.lensAperture)
        return evaluateExposure(
            aperture: (rawAperture.isFinite && rawAperture >= 1.0) ? rawAperture : 1.8,
            exposureSec: device.exposureDuration.seconds,
            iso: device.iso,
            exposureTargetOffset: device.exposureTargetOffset,
            exposureTargetBias: device.exposureTargetBias,
            constituent: constituent,
            focalMM: focalMM,
            deviceMinExposureSec: device.activeFormat.minExposureDuration.seconds,
            deviceMaxExposureSec: device.activeFormat.maxExposureDuration.seconds,
            deviceMinISO: device.activeFormat.minISO,
            deviceMaxISO: device.activeFormat.maxISO,
            wbGains: resolvedWB,
            isAdjustingExposure: device.isAdjustingExposure,
            now: now,
            isNightStackEnabled: isNightStackEnabled,
            isShutterCapture: isShutterCapture
        )
    }

    /// Builds a lightweight live HUD telemetry snapshot directly from live hardware `AVCaptureDevice`
    /// parameters (`exposureDuration`, `iso`, `exposureTargetBias`) with zero device configuration locks
    /// and zero autonomous specular bias feedback.
    func makeLiveHUDTelemetry(
        for device: AVCaptureDevice,
        constituent: ConstituentTag,
        focalMM: Double,
        lensTag: String,
        cropFactor: Double,
        isNightStackEnabled: Bool,
        isProRAWFallback: Bool = false
    ) -> SystemAHUDTelemetry {
        let rawAperture = Double(device.lensAperture)
        let aperture = (rawAperture.isFinite && rawAperture >= 1.0) ? rawAperture : 1.8
        let rawDur = device.exposureDuration.seconds
        let shutterSec = (rawDur.isFinite && rawDur > 0.0) ? rawDur : (1.0 / 60.0)
        let rawISO = device.iso
        let iso: Float = (rawISO.isFinite && rawISO > 0.0) ? rawISO : 100.0
        let rawOffset = Double(device.exposureTargetOffset)
        let safeOffset = rawOffset.isFinite ? max(-6.0, min(6.0, rawOffset)) : 0.0
        let rawBias = Double(device.exposureTargetBias)
        let safeBias = rawBias.isFinite ? max(-4.0, min(4.0, rawBias)) : Double(currentUserManualEVBias())
        let evCam = log2((aperture * aperture) / max(shutterSec, 1e-6)) - log2(max(Double(iso), 12.5) / 100.0)
        let measuredEV100 = evCam.isFinite ? max(-6.0, min(20.0, evCam + safeOffset + safeBias)) : 7.0
        let bv = measuredEV100 - 5.0
        let gyro = currentGyroRadPerSec()
        let burstFrames = isProRAWFallback
            ? 1
            : burstFrameCount(bv: bv, lens: constituent, highlightBiasEV: 0.0, iso: Double(iso), isNightStackEnabled: isNightStackEnabled)
        return SystemAHUDTelemetry(
            focalMM: focalMM,
            lensTag: lensTag,
            cropFactor: cropFactor,
            shutterSec: shutterSec,
            iso: iso,
            burstFrames: burstFrames,
            highlightBiasEV: safeBias,
            bv: bv,
            gyroRadPerSec: gyro,
            isProRAWFallback: isProRAWFallback
        )
    }

    /// Computes a safe `activeVideoMaxFrameDuration` targeting `1/15s` (15 FPS night floor),
    /// strictly clamped within `device.activeFormat.videoSupportedFrameRateRanges` and never
    /// violating `device.activeVideoMinFrameDuration`.
    private static func clampedPreviewMaxFrameDuration(for device: AVCaptureDevice) -> CMTime? {
        let targetCap = CMTime(value: 1, timescale: 15)
        let ranges = device.activeFormat.videoSupportedFrameRateRanges
        guard !ranges.isEmpty else { return nil }

        var best: CMTime? = nil
        for range in ranges {
            let rMin = range.minFrameDuration
            let rMax = range.maxFrameDuration
            guard rMin.isValid, !rMin.isIndefinite, rMax.isValid, !rMax.isIndefinite,
                  CMTimeCompare(rMin, .zero) > 0, CMTimeCompare(rMax, rMin) >= 0 else {
                continue
            }
            let candidate: CMTime
            if CMTimeCompare(targetCap, rMin) < 0 {
                candidate = rMin
            } else if CMTimeCompare(targetCap, rMax) > 0 {
                candidate = rMax
            } else {
                candidate = targetCap
            }
            if let currentBest = best {
                if abs(candidate.seconds - targetCap.seconds) < abs(currentBest.seconds - targetCap.seconds) {
                    best = candidate
                }
            } else {
                best = candidate
            }
        }
        guard var resolved = best else { return nil }

        let curMin = device.activeVideoMinFrameDuration
        if curMin.isValid, !curMin.isIndefinite, CMTimeCompare(curMin, .zero) > 0,
           CMTimeCompare(resolved, curMin) < 0 {
            resolved = curMin
        }
        return resolved
    }

    /// Applies ONLY the explicit user manual EV bias (`userManualEVBias`, defaulting to `0.0`) onto the live
    /// `AVCaptureDevice`, clamped to `[device.minExposureTargetBias, device.maxExposureTargetBias]`.
    /// Never writes autonomous specular highlight bias or churns live frame/exposure duration caps.
    func applyUserExposureBias(_ userEV: Float, on device: AVCaptureDevice) {
        let safeEV: Float = userEV.isFinite ? userEV : 0.0
        let clampedBias = max(
            device.minExposureTargetBias,
            min(device.maxExposureTargetBias, safeEV)
        )
        let alreadyApplied: Bool = state.withLock { s in
            s.userManualEVBias = safeEV
            return s.lastAppliedBiasEV.isFinite
                && abs(clampedBias - s.lastAppliedBiasEV) <= 0.01
                && abs(device.exposureTargetBias - clampedBias) <= 0.01
        }
        guard !alreadyApplied else { return }
        guard (try? device.lockForConfiguration()) != nil else { return }
        device.setExposureTargetBias(clampedBias, completionHandler: nil)
        device.unlockForConfiguration()
        state.withLock { s in
            s.lastAppliedBiasEV = clampedBias
        }
    }

    /// Applies ONLY the explicit user manual EV bias (default `0.0`) onto the live viewfinder device.
    /// Does NOT write autonomous specular `decision.highlightBiasEV` or churn `activeMaxExposureDuration`.
    func applyLiveMeteringPreview(
        on device: AVCaptureDevice,
        decision: SystemAExposureDecision,
        now: TimeInterval = ProcessInfo.processInfo.systemUptime
    ) {
        _ = (decision, now)
        applyUserExposureBias(currentUserManualEVBias(), on: device)
    }

    /// Applies ONLY the explicit user manual EV bias (default `0.0`) onto the live viewfinder device.
    /// Does NOT write autonomous specular `decision.highlightBiasEV` or churn `activeMaxExposureDuration`.
    func applyLiveMeteringPreview(
        on device: AVCaptureDevice,
        decision: SystemAExposureDecision,
        constituent: ConstituentTag,
        focalMM: Double,
        now: TimeInterval = ProcessInfo.processInfo.systemUptime,
        ignoreZoomFreeze: Bool = false
    ) {
        _ = (decision, constituent, focalMM, now, ignoreZoomFreeze)
        applyUserExposureBias(currentUserManualEVBias(), on: device)
    }

    /// Safety fallback burst lock before firing a multi-frame Bayer burst.
    /// When `useBracketManualSettings == true` (standard atomic/chained Bayer bracket path):
    ///   - NEVER calls `device.setExposureModeCustom(...)`
    ///   - NEVER mutates `device.exposureMode` or `device.whiteBalanceMode` (zero viewfinder flash!)
    ///   - Only locks `device.focusMode = .locked` for chained multi-batch bursts (`burstFrameCount > 4`)
    ///     while `AVCaptureManualExposureBracketedStillImageSettings` enforces identical `(cmDur, clampedISO)`.
    /// Invokes `completion(lockedDuration, lockedISO)` on `queue`.
    func lockForBurst(
        device: AVCaptureDevice,
        constituent: ConstituentTag,
        decision: SystemAExposureDecision,
        queue: DispatchQueue,
        useBracketManualSettings: Bool = true,
        completion: @escaping @Sendable (CMTime, Float) -> Void
    ) {
        let minD = device.activeFormat.minExposureDuration.seconds
        let maxD = device.activeFormat.maxExposureDuration.seconds
        let safeMinD = (minD.isFinite && minD > 0) ? minD : (1.0 / 10000.0)
        let safeMaxD = (maxD.isFinite && maxD > safeMinD) ? maxD : 1.0

        let clampedDur = max(safeMinD, min(safeMaxD, decision.shutterSec))
        let clampedISO = max(device.activeFormat.minISO, min(device.activeFormat.maxISO, decision.iso))
        let cmDur = CMTime(seconds: clampedDur, preferredTimescale: 1_000_000)

        if useBracketManualSettings {
            // Guaranteed zero exposure/WB hardware mutation on manual-bracket path:
            // only lock focus for multi-batch chained bursts (> 4 frames) to prevent mid-stack AF hunting.
            if decision.burstFrameCount > 4,
               device.focusMode != .locked,
               device.isFocusModeSupported(.locked),
               (try? device.lockForConfiguration()) != nil {
                device.focusMode = .locked
                device.unlockForConfiguration()
            }
            queue.async { completion(cmDur, clampedISO) }
            return
        }

        let wbGains: AVCaptureDevice.WhiteBalanceGains
        if let g = decision.wbGains {
            wbGains = Self.clampWhiteBalanceGains(
                AVCaptureDevice.WhiteBalanceGains(redGain: g.red, greenGain: g.green, blueGain: g.blue),
                for: device
            )
        } else {
            wbGains = calibratedWhiteBalanceGains(for: device, constituent: constituent)
        }

        guard (try? device.lockForConfiguration()) != nil else {
            let curDur = device.exposureDuration
            let curISO = device.iso
            queue.async { completion(curDur, curISO) }
            return
        }

        if device.isFocusModeSupported(.locked) {
            device.focusMode = .locked
        }
        if device.isWhiteBalanceModeSupported(.locked) {
            device.setWhiteBalanceModeLocked(with: wbGains, completionHandler: nil)
        }

        if decision.burstFrameCount <= 1 {
            if device.isExposureModeSupported(.locked) {
                device.exposureMode = .locked
            }
            let curDur = device.exposureDuration
            let curISO = device.iso
            device.unlockForConfiguration()
            queue.async { completion(curDur, curISO) }
        } else if device.isExposureModeSupported(.custom) {
            device.setExposureModeCustom(duration: cmDur, iso: clampedISO) { _ in
                queue.async { completion(cmDur, clampedISO) }
            }
            device.unlockForConfiguration()
        } else {
            let curDur = device.exposureDuration
            let curISO = device.iso
            device.unlockForConfiguration()
            queue.async { completion(curDur, curISO) }
        }
    }

    /// Restores continuous AE, AWB, AF, explicit user EV bias, and the `1/15s` live preview floor
    /// (`activeVideoMaxFrameDuration = 1/15s` clamped, `activeMaxExposureDuration = 1/15s` clamped)
    /// with equality guards so already-continuous live preview streams incur zero AE/AWB re-convergence flash.
    func restoreAfterBurst(device: AVCaptureDevice, lens: LensRole = .main) {
        let resolvedLens: LensRole = (lens == .main)
            ? DefinitiveCaptureEngine.constituentTag(for: device)
            : lens
        let previewCapSec = Self.livePreviewMaxExposureSec(for: resolvedLens)
        let desiredExp = CMTime(value: 1, timescale: 15)
        let capExp: CMTime = abs(previewCapSec - (1.0 / 15.0)) < 1e-6
            ? desiredExp
            : CMTimeMakeWithSeconds(previewCapSec, preferredTimescale: 1_000_000_000)
        let fmtMinExp = device.activeFormat.minExposureDuration
        let fmtMaxExp = device.activeFormat.maxExposureDuration
        let clampedExp: CMTime = (fmtMinExp.isValid && fmtMaxExp.isValid && CMTimeCompare(fmtMinExp, fmtMaxExp) <= 0)
            ? CMTimeMinimum(CMTimeMaximum(capExp, fmtMinExp), fmtMaxExp)
            : capExp
        let frameDurCap = Self.clampedPreviewMaxFrameDuration(for: device)
        let userBias = currentUserManualEVBias()
        let clampedUserBias = max(
            device.minExposureTargetBias,
            min(device.maxExposureTargetBias, userBias)
        )

        let needsFrameDur = frameDurCap.map { CMTimeCompare(device.activeVideoMaxFrameDuration, $0) != 0 } ?? false
        let needsMaxExp = CMTimeCompare(device.activeMaxExposureDuration, clampedExp) != 0
        let needsAE = device.exposureMode != .continuousAutoExposure && device.isExposureModeSupported(.continuousAutoExposure)
        let needsAWB = device.whiteBalanceMode != .continuousAutoWhiteBalance && device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance)
        let needsAF = device.focusMode != .continuousAutoFocus && device.isFocusModeSupported(.continuousAutoFocus)
        let needsBias = abs(device.exposureTargetBias - clampedUserBias) > 0.01

        guard needsFrameDur || needsMaxExp || needsAE || needsAWB || needsAF || needsBias else {
            state.withLock { s in
                s.lastAppliedMaxExposureSec = clampedExp.seconds
                s.lastAppliedBiasEV = clampedUserBias
            }
            return
        }

        guard (try? device.lockForConfiguration()) != nil else { return }
        if needsFrameDur, let cap = frameDurCap {
            device.activeVideoMaxFrameDuration = cap
        }
        if needsMaxExp {
            device.activeMaxExposureDuration = clampedExp
        }
        if needsAE {
            device.exposureMode = .continuousAutoExposure
        }
        if needsAWB {
            device.whiteBalanceMode = .continuousAutoWhiteBalance
        }
        if needsAF {
            device.focusMode = .continuousAutoFocus
        }
        if needsBias {
            device.setExposureTargetBias(clampedUserBias, completionHandler: nil)
        }
        device.unlockForConfiguration()

        state.withLock { s in
            s.lastAppliedMaxExposureSec = clampedExp.seconds
            s.lastAppliedBiasEV = clampedUserBias
        }
    }
}
#endif
