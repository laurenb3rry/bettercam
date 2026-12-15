import AVFoundation
import CoreImage
import CoreMotion
import Metal
import os
import QuartzCore
import SwiftUI

// MARK: - Canonical Physical Lens & Single-Source-of-Truth Focal Buckets

enum PhysicalLens: Int, Equatable, Sendable {
    case uw = 0   // [16.0, 24.0)    -> ultraWideDevice, baseMM = 16.0, baseCrop = 1.20 (1.20x..1.799x)
    case main = 1 // [24.0, teleMM)  -> wideDevice,      baseMM = 24.0, baseCrop = 1.00 (1.00x..4.16x)
    case tele = 2 // [teleMM, 200.0] -> teleDevice,      baseMM = teleMM (100), baseCrop = 1.00 (1.00x..2.00x)

    var baseCrop: Double {
        switch self {
        case .uw:   return NativeZoomMapper.ultraWideBaseCrop // 1.20
        case .main: return 1.0
        case .tele: return 1.0
        }
    }

    var tag: String {
        switch self {
        case .uw:   return "UW"
        case .main: return "MAIN"
        case .tele: return "TELE"
        }
    }
}

enum FocalBuckets {
    static func lens(
        for focalMM: Double,
        teleMM: Double = 100.0,
        hasUW: Bool = true,
        hasTele: Bool = true,
        currentLens: PhysicalLens? = nil,
        useHysteresis: Bool = false
    ) -> PhysicalLens {
        let safeTele = max(teleMM, 50.0)
        if useHysteresis, let cur = currentLens {
            switch cur {
            case .uw:
                if focalMM >= Camera.wideNativeFocalMM {
                    return (hasTele && focalMM >= safeTele) ? .tele : .main
                }
                return hasUW ? .uw : .main
            case .main:
                if hasUW && focalMM < (Camera.wideNativeFocalMM - 0.2) { return .uw }
                if hasTele && focalMM >= safeTele { return .tele }
                return .main
            case .tele:
                if focalMM < (safeTele - 2.0) {
                    return (hasUW && focalMM < (Camera.wideNativeFocalMM - 0.2)) ? .uw : .main
                }
                return hasTele ? .tele : .main
            }
        }
        if hasUW && focalMM < Camera.wideNativeFocalMM { return .uw }
        if hasTele && focalMM >= safeTele { return .tele }
        return .main
    }

    static func intraLensCrop(
        for focalMM: Double,
        on lens: PhysicalLens,
        teleMM: Double = 100.0
    ) -> Double {
        switch lens {
        case .uw:
            return NativeZoomMapper.ultraWideCrop(forFocalMM: focalMM) // 16mm=1.20x, 19mm=1.425x, 23.9mm=1.7925x
        case .main:
            return max(1.0, focalMM / Camera.wideNativeFocalMM)        // 24mm=1.00x, 28mm=1.167x, 35mm=1.458x, 99.9mm=4.16x
        case .tele:
            return max(1.0, focalMM / max(teleMM, 1.0))                // 100mm=1.00x .. 200mm=2.00x
        }
    }

    /// Deterministic pill highlight bucket derived solely from `focalMM`:
    /// `< 21.0 -> 16`, `< 26.0 -> 24`, `< 31.5 -> 28`, `< 65.0 -> 35` (or `48` if exposed in stops & `>= 41.5`), `>= 65.0 -> 100`.
    static func pillIndex(for focalMM: Double, stops: [Double]) -> Int {
        guard !stops.isEmpty else { return 0 }
        let target: Double
        if focalMM < 21.0 {
            target = 16.0
        } else if focalMM < 26.0 {
            target = 24.0
        } else if focalMM < 31.5 {
            target = 28.0
        } else if focalMM < 65.0 {
            if stops.contains(where: { abs($0 - 48.0) < 1.0 }) && focalMM >= 41.5 {
                target = 48.0
            } else {
                target = 35.0
            }
        } else {
            target = stops.last ?? 100.0
        }
        return stops.indices.min(by: { abs(stops[$0] - target) < abs(stops[$1] - target) }) ?? 0
    }
}

// MARK: - Isolated Leaf Viewfinder Stores (Zero Root CameraView.body Invalidation)

@MainActor
final class ViewfinderZoomUIStore: ObservableObject {
    /// Single canonical UI source of truth for focal length across pill bar, barrel ruler, top spec badge, and telemetry pill.
    /// Updated synchronously from user gestures/presets and NEVER overwritten by async `captureOutput` or `use()` completion.
    @Published var focalMM: Double = 24.0
    @Published var isFrontActive: Bool = false
    @Published var teleMM: Double = 100.0

    var activeLensTag: String {
        if isFrontActive { return "FRONT" }
        return FocalBuckets.lens(for: focalMM, teleMM: teleMM).tag
    }

    var isDigitalCropZone: Bool {
        guard !isFrontActive else { return false }
        return (focalMM > 35.5 && focalMM < teleMM - 0.5) || focalMM > teleMM + 1.0
    }

    nonisolated init() {}
}

@MainActor
final class ViewfinderHUDStore: ObservableObject {
    @Published var formatLabel: String = ""
    var peakFrameTimeMs: Double = 0.0

    nonisolated init() {}
}

/// Lock-protected (`os_unfair_lock`, strictly leaf-level) 120Hz zero-blackout zoom & physical-switch bridge state
/// shared between MainActor gestures, `sessionQueue` lens switches, and `CADisplayLink` Metal rendering.
/// Invariants: `displayAlpha` is ALWAYS `1.0`, `crop` is ALWAYS `>= 1.0`, zero darkening/blackout ever.
struct ZoomRenderState {
    var targetFocalMM: Double = 24.0
    var renderedFocalMM: Double = 24.0
    var focalLogVelocity: Double = 0.0
    var isDragging: Bool = false
    var initialized: Bool = false
    var isFrontActive: Bool = false
    var usesVirtualRear: Bool = false
    var teleMM: Double = 100.0

    // Physical hardware ownership
    var desiredLens: PhysicalLens = .main
    var activeHardwareLens: PhysicalLens = .main
    var activeGeneration: Int = 0
    var isSwitchInFlight: Bool = false

    // Last rendered crop factor (always >= 1.0)
    var lastRenderedCrop: Double = 1.0

    static let tapSpringOmega: Double = 32.0
    static let settleEpsilonLog: Double = 0.0005

    struct StepResult {
        let crop: Double
        let renderedFocalMM: Double
        let isAnimating: Bool
    }

    /// Integrates `renderedFocalMM` toward `targetFocalMM` in log2 focal space (0ms direct tracking during active drag;
    /// smooth critically damped `omega = 32 rad/s` spring on discrete taps).
    private mutating func integrateRenderedFocal(dt: Double) -> Bool {
        let safeTarget = max(12.0, targetFocalMM)
        if !initialized || isDragging {
            renderedFocalMM = safeTarget
            focalLogVelocity = 0.0
            initialized = true
            return false
        }
        let curLog = log2(max(12.0, renderedFocalMM))
        let tgtLog = log2(safeTarget)
        let disp = curLog - tgtLog
        if abs(disp) > Self.settleEpsilonLog || abs(focalLogVelocity) > Self.settleEpsilonLog {
            let omega = Self.tapSpringOmega
            let expTerm = exp(-omega * dt)
            let c2 = focalLogVelocity + omega * disp
            let newDisp = (disp + c2 * dt) * expTerm
            let newVel = (focalLogVelocity - omega * c2 * dt) * expTerm
            renderedFocalMM = max(12.0, exp2(tgtLog + newDisp))
            focalLogVelocity = newVel
            if abs(newDisp) <= Self.settleEpsilonLog && abs(newVel) <= Self.settleEpsilonLog {
                renderedFocalMM = safeTarget
                focalLogVelocity = 0.0
                return false
            }
            return true
        }
        renderedFocalMM = safeTarget
        focalLogVelocity = 0.0
        return false
    }

    mutating func step(dt rawDt: Double, now: Double, sampleLens: PhysicalLens) -> StepResult {
        _ = now
        if isFrontActive || usesVirtualRear {
            lastRenderedCrop = 1.0
            return StepResult(
                crop: 1.0,
                renderedFocalMM: renderedFocalMM,
                isAnimating: false
            )
        }

        let dt = min(1.0 / 30.0, max(1.0 / 240.0, rawDt))
        let prevCrop = lastRenderedCrop
        let springMoving = integrateRenderedFocal(dt: dt)
        let crop = max(1.0, FocalBuckets.intraLensCrop(for: renderedFocalMM, on: sampleLens, teleMM: teleMM))
        lastRenderedCrop = crop
        let cropChanged = abs(crop - prevCrop) > 0.0002
        let focalPending = abs(renderedFocalMM - targetFocalMM) > 0.01
        return StepResult(
            crop: crop,
            renderedFocalMM: renderedFocalMM,
            isAnimating: springMoving || cropChanged || focalPending
        )
    }
}

/// Thread-safe per-shot millisecond latency telemetry carried from `Camera.capture`
/// -> `MultiBatchBayerBurst` -> `Library.finalizeProvisionalShot`.
final class CaptureLatencyTelemetry: @unchecked Sendable {
    private static let timingLog = Logger(subsystem: "bettercam", category: "timing")
    private let lock = NSLock()

    let tTap: TimeInterval
    private var tThumbPublished: TimeInterval?
    private var afMs: Double = 0
    private var tLockStart: TimeInterval?
    private var tLockEnd: TimeInterval?
    private var tCapturePhotoCalled: TimeInterval?
    private var tBracketEnd: TimeInterval?
    private var frameCount: Int = 0
    private var tFirstResumedFrame: TimeInterval?
    private var mergeMs: Double = 0
    private var diskGuideMs: Double = 0
    private var tFinalizePublished: TimeInterval?
    private var emitted = false

    init(tTap: TimeInterval) {
        self.tTap = tTap
    }

    func recordThumbPublished(at now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        lock.withLock {
            if tThumbPublished == nil { tThumbPublished = now }
        }
    }

    func recordAF(ms: Double) {
        lock.withLock { afMs = max(0, ms) }
    }

    func recordLockStart(at now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        lock.withLock {
            if tLockStart == nil { tLockStart = now }
        }
    }

    func recordLockEnd(at now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        lock.withLock {
            if tLockEnd == nil { tLockEnd = now }
        }
    }

    func recordCapturePhotoCalled(at now: TimeInterval = ProcessInfo.processInfo.systemUptime, frameCount: Int) {
        lock.withLock {
            if tCapturePhotoCalled == nil { tCapturePhotoCalled = now }
            self.frameCount = frameCount
        }
    }

    func recordBracketEnd(
        at now: TimeInterval = ProcessInfo.processInfo.systemUptime,
        frameCount: Int? = nil,
        onlyIfUnset: Bool = false
    ) {
        lock.withLock {
            if !onlyIfUnset || tBracketEnd == nil {
                tBracketEnd = now
            }
            if let frameCount { self.frameCount = frameCount }
        }
    }

    @discardableResult
    func recordVFResumed(
        at now: TimeInterval = ProcessInfo.processInfo.systemUptime,
        frameEnqueuedAt: TimeInterval? = nil
    ) -> Bool {
        lock.withLock {
            guard tFirstResumedFrame == nil else { return false }
            guard let tRef = tBracketEnd ?? tCapturePhotoCalled, now >= tRef else { return false }
            if let enq = frameEnqueuedAt, enq < tRef { return false }
            tFirstResumedFrame = now
            return true
        }
    }

    func recordMerge(ms: Double, frameCount: Int) {
        lock.withLock {
            mergeMs = max(0, ms)
            if frameCount > 0 { self.frameCount = frameCount }
        }
    }

    func recordDiskAndGuide(ms: Double) {
        lock.withLock { diskGuideMs = max(0, ms) }
    }

    func recordFinalizePublishedAndEmit(at now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        let line: String? = lock.withLock {
            guard !emitted else { return nil }
            emitted = true
            tFinalizePublished = now

            func fmtMs(_ v: Double?) -> String {
                guard let v, v.isFinite else { return "-" }
                return "\(Int(max(0, v).rounded()))"
            }

            let tapToThumb = tThumbPublished.map { ($0 - tTap) * 1000.0 }
            let lockDur = (tLockStart != nil && tLockEnd != nil) ? ((tLockEnd! - tLockStart!) * 1000.0) : nil
            let bracketDur = (tCapturePhotoCalled != nil && tBracketEnd != nil) ? ((tBracketEnd! - tCapturePhotoCalled!) * 1000.0) : nil
            let vfResume = tFirstResumedFrame.map { ($0 - tTap) * 1000.0 }
            let total = (now - tTap) * 1000.0

            let tapStr = fmtMs(tapToThumb)
            let afStr = "\(Int(afMs.rounded()))"
            let lockStr = fmtMs(lockDur)
            let bracketStr = fmtMs(bracketDur)
            let vfStr = fmtMs(vfResume)
            let mergeStr = "\(Int(mergeMs.rounded()))"
            let diskStr = "\(Int(diskGuideMs.rounded()))"
            let totalStr = "\(Int(max(0, total).rounded()))"

            return "[SystemA Timing] tap->thumb:\(tapStr)ms | af:\(afStr)ms | lock:\(lockStr)ms | bracket:\(bracketStr)ms (\(frameCount)f) | vfResume:\(vfStr)ms | merge:\(mergeStr)ms | disk+guide:\(diskStr)ms | total:\(totalStr)ms"
        }
        if let line {
            Self.timingLog.notice("\(line, privacy: .public)")
        }
    }
}

/// ProRAW by default, with Bayer and HEIC paths according to device capability.
/// The live viewfinder renders zero-copy on Metal (`MTKView`) directly from the V2 Look engine,
/// eliminating GPU-to-CPU readback so live preview stays 60fps and rapid multi-shot bursts stay lag-free.
final class Camera: NSObject, ObservableObject, @unchecked Sendable, AVCapturePhotoCaptureDelegate, AVCaptureVideoDataOutputSampleBufferDelegate, AVCaptureAudioDataOutputSampleBufferDelegate, AVCapturePhotoOutputReadinessCoordinatorDelegate {
    /// A 35mm-equivalent photographic focal-length stop (e.g. 28mm, 35mm, 50mm, 100mm).
    struct Stop: Identifiable, Equatable {
        let id: String
        let label: String
        let focalMM: Double
        let device: AVCaptureDevice
        let crop: Double
        var isFront: Bool { device.position == .front }
        static func == (a: Stop, b: Stop) -> Bool { a.id == b.id }
    }

    /// `exposure`: the viewfinder's exposure offset at the press (render-only, becomes the recipe's Exposure slider).
    /// `preview`: crisp 720px snapshot captured once at shutter press for instant corner pill & frame-0 gallery preview.
    struct Shot {
        let ext: String; let crop: Double; let filter: String; let exposure: Double
        let captureID: Int64
        let delivered: TimeInterval
        let preview: CGImage?
        var vfAnchor: [Double]? = nil
        var focusPoint: [Double]? = nil
        var sportMotion: SportEngine.MotionContext? = nil
        var diagnostic: Diagnostics.Capture? = nil
        var companionData: Data? = nil
        var companionExt: String? = nil
        var companionDimensions: String? = nil
        var frozenCapturePlan: FrozenCapturePlanV10? = nil
        var captureProvenanceV9: CaptureProvenanceV9? = nil
        /// Normalized `R16Float` Metal depth texture (`0.0 = near`, `1.0 = far`), upright-oriented to match the still.
        /// Populated from crash-safe `AVDepthData` when supported (non-burst, non-48MP); `nil` during `bayerBurst` or 48MP.
        var depthTexture: MTLTexture? = nil
        var padTone: Float = 0
        var padColor: Float = 0
        var latencyTelemetry: CaptureLatencyTelemetry? = nil
    }

    /// One viewfinder frame sample delivered to `PreviewView.LayerView`.
    /// When `v9Look != nil && pixelBuffer != nil`, `PreviewView` executes System C's two-tier async Metal
    /// viewfinder shader directly into `CAMetalDrawable.texture` with ZERO `waitUntilCompleted()`.
    struct PreviewSample {
        let image: CIImage?
        let pixelBuffer: CVPixelBuffer?
        let v9Look: DefinitiveLookID?
        let v9PTS: Double
        let v9EV100: Float
        let crop: Double
        let exposureEV: Double
        let v9CaptureBiasEV: Double
        let padTone: Float
        let padColor: Float
        let lens: PhysicalLens
        let generation: Int
        let enqueuedUptime: TimeInterval

        init(image: CIImage, lens: PhysicalLens = .main, generation: Int, enqueuedUptime: TimeInterval = ProcessInfo.processInfo.systemUptime) {
            self.image = image
            self.pixelBuffer = nil
            self.v9Look = nil
            self.v9PTS = 0
            self.v9EV100 = 8.0
            self.crop = 1.0
            self.exposureEV = 0.0
            self.v9CaptureBiasEV = 0.0
            self.padTone = 0.0
            self.padColor = 0.0
            self.lens = lens
            self.generation = generation
            self.enqueuedUptime = enqueuedUptime
        }

        init(v9PixelBuffer: CVPixelBuffer, pts: Double, look: DefinitiveLookID, crop: Double, exposureEV: Double, captureBiasEV: Double = 0.0, physicalEV100: Float, padTone: Float = 0.0, padColor: Float = 0.0, lens: PhysicalLens = .main, generation: Int, enqueuedUptime: TimeInterval = ProcessInfo.processInfo.systemUptime) {
            self.image = nil
            self.pixelBuffer = v9PixelBuffer
            self.v9Look = look
            self.v9PTS = pts
            self.v9EV100 = physicalEV100
            self.crop = crop
            self.exposureEV = exposureEV
            self.v9CaptureBiasEV = captureBiasEV
            self.padTone = padTone
            self.padColor = padColor
            self.lens = lens
            self.generation = generation
            self.enqueuedUptime = enqueuedUptime
        }
    }

    enum Mode: String, CaseIterable, Identifiable {
        case proRAW12 = "ProRAW 12MP", proRAW48 = "ProRAW 48MP", pureRAW = "Pure RAW (Burst)"
        var id: String { rawValue }
        var proRAW: Bool { self == .proRAW12 || self == .proRAW48 }
        var bayerBurst: Bool { self == .pureRAW }
        static var standard: Mode { DefinitiveEngine.isActive ? .pureRAW : .proRAW12 }
    }

    /// Default 35mm-equivalent focal length: 35mm eliminates iPhone's 24mm wide-angle distortion.
    static let defaultFocalMM: Double = 35.0
    static let wideNativeFocalMM: Double = 24.0
    /// Max crisp software-cropped Main focal length in 12MP-capped Bayer RAW (`35mm` -> `1.458x` -> crisp `5.7 MP`, `2760x2070`).
    static let bayerMainMaxFocalMM: Double = 35.0
    static let bayerMainMaxCrop: Double = bayerMainMaxFocalMM / wideNativeFocalMM

    /// Preferred autofocus range restriction per physical sensor.
    /// Ultra-Wide MUST stay `.none` so close/tabletop subjects (~25-40cm) focus crisply instead of locking out near focus.
    static func preferredAutoFocusRangeRestriction(
        for deviceType: AVCaptureDevice.DeviceType
    ) -> AVCaptureDevice.AutoFocusRangeRestriction {
        switch deviceType {
        case .builtInUltraWideCamera:
            return .none
        default:
            return .none
        }
    }

    let session = AVCaptureSession()
    @Published private(set) var stops: [Stop] = []          // Discrete Leica focal stops (16, 24, 28, 35, 100; 48 only if native >=12MP)
    /// Runtime capability probe: true ONLY if hardware/OS exposes native >=12MP 48mm non-ProRAW Bayer RAW.
    @Published private(set) var supports48mmNativeBayer: Bool = false
    /// Dynamic discrete Leica focal bar landmarks (`[16, 24, 28, 35, 100]` in 12MP-capped System A Bayer; includes `48` only when native 12MP 48mm is available).
    @Published private(set) var availableDiscreteFocalLandmarks: [Int] = [16, 24, 28, 35, 100]
    @Published private(set) var front: Stop?
    @Published private(set) var current: Stop?
    private(set) var selected: Stop?
    private(set) var focalMM: Double = DefinitiveEngine.isActive ? NativeZoomMapper.defaultFocalMM : Camera.defaultFocalMM
    private(set) var activeLensTag: String = "MAIN"
    private(set) var isDigitalCropZone: Bool = false
    @Published private(set) var minFocalMM: Double = DefinitiveEngine.isActive ? 16.0 : 14.0
    @Published private(set) var maxFocalMM: Double = 200.0
    @Published private(set) var teleFocalMM: Double = 100.0
    /// Isolated leaf observable stores so 60-120Hz zoom gestures, lens-switch bridges, and HUD/metering
    /// updates never force SwiftUI to re-evaluate the root `CameraView.body`.
    let zoomUIStore = ViewfinderZoomUIStore()
    let hudStore = ViewfinderHUDStore()
    /// Isolated leaf observable store for the live HUD telemetry pill so 4-5 Hz metering updates
    /// never force SwiftUI to re-evaluate the full `CameraView` body.
    let telemetryStore = SystemATelemetryStore(
        telemetry: SystemAHUDTelemetry(
            focalMM: 24,
            lensTag: "MAIN",
            cropFactor: 1.0,
            shutterSec: 1.0 / 60.0,
            iso: 55,
            burstFrames: 4,
            highlightBiasEV: 0.0,
            bv: 7.0,
            gyroRadPerSec: 0.0,
            isProRAWFallback: false
        )
    )
    var systemATelemetry: SystemAHUDTelemetry { telemetryStore.telemetry }
    private var lastHUDTelemetryPublishTime: TimeInterval = 0
    private let hudThrottleLock = OSAllocatedUnfairLock(initialState: HUDThrottleState())
    private struct HUDThrottleState {
        var lastPublishTime: TimeInterval = 0
        var pendingFormatLabel: String = ""
    }
    private struct PeakFrameTimeWindow {
        var samples: [(uptime: TimeInterval, ms: Double)] = []
        var rollingPeakMs: Double = 0.0
    }
    private let peakFrameTimeLock = OSAllocatedUnfairLock(initialState: PeakFrameTimeWindow())
    /// Thread-safe rolling 2-second peak viewfinder frame time in milliseconds (for capture diagnostics & HUD).
    var lastPeakViewfinderFrameMs: Double {
        peakFrameTimeLock.withLock { $0.rollingPeakMs }
    }
    /// Lock-free (`os_unfair_lock`, strictly leaf-level) 120Hz zero-blackout zoom & physical-switch bridge state.
    private let zoomBridgeLock = OSAllocatedUnfairLock(initialState: ZoomRenderState())
    /// Main-actor 45ms settle debounce timer used ONLY during active continuous scrubbing across physical boundaries.
    private var boundaryDebounceWorkItem: DispatchWorkItem?
    private var pendingDebounceTargetLens: PhysicalLens?

    private func runOnMainActor(_ work: @escaping @MainActor () -> Void) {
        if Thread.isMainThread {
            MainActor.assumeIsolated(work)
        } else {
            DispatchQueue.main.async {
                MainActor.assumeIsolated(work)
            }
        }
    }

    private func syncZoomUIStore(
        focalMM: Double? = nil,
        isFrontActive: Bool? = nil,
        teleMM: Double? = nil
    ) {
        runOnMainActor {
            if let f = focalMM, abs(self.zoomUIStore.focalMM - f) > 0.005 {
                self.zoomUIStore.focalMM = f
            }
            if let front = isFrontActive, self.zoomUIStore.isFrontActive != front {
                self.zoomUIStore.isFrontActive = front
            }
            if let t = teleMM, abs(self.zoomUIStore.teleMM - t) > 0.01 {
                self.zoomUIStore.teleMM = t
            }
        }
    }

    /// Throttles `hudStore.formatLabel` updates to <= 8 Hz (>= 0.125s interval), with immediate flush when `force == true`.
    private func syncHUDStore(
        formatLabel: String? = nil,
        force: Bool = false
    ) {
        let now = ProcessInfo.processInfo.systemUptime
        let snapshot: String? = hudThrottleLock.withLock { st in
            if let formatLabel { st.pendingFormatLabel = formatLabel }
            if !force && (now - st.lastPublishTime) < 0.125 {
                return nil
            }
            st.lastPublishTime = now
            return st.pendingFormatLabel
        }
        guard let snap = snapshot else { return }
        runOnMainActor {
            if self.hudStore.formatLabel != snap {
                self.hudStore.formatLabel = snap
            }
        }
    }

    func recordViewfinderFrameTime(_ ms: Double) {
        guard ms.isFinite && ms >= 0 else { return }
        let now = ProcessInfo.processInfo.systemUptime
        peakFrameTimeLock.withLock { win in
            win.samples.append((uptime: now, ms: ms))
            let cutoff = now - 2.0
            if let firstValid = win.samples.firstIndex(where: { $0.uptime >= cutoff }) {
                if firstValid > 0 {
                    win.samples.removeFirst(firstValid)
                }
            } else {
                win.samples.removeAll(keepingCapacity: true)
            }
            if win.samples.count > 256 {
                win.samples.removeFirst(win.samples.count - 256)
            }
            var mx = 0.0
            for s in win.samples where s.ms > mx { mx = s.ms }
            win.rollingPeakMs = mx
        }
    }

    func stepZoomBridge(dt: Double, now: TimeInterval, sampleLens: PhysicalLens) -> ZoomRenderState.StepResult {
        zoomBridgeLock.withLock { st in
            st.step(dt: dt, now: now, sampleLens: sampleLens)
        }
    }

    private func resetZoomTransitionPhase() {
        zoomBridgeLock.withLock { st in
            st.isSwitchInFlight = false
        }
    }

    private func publishSystemATelemetry(_ telemetry: SystemAHUDTelemetry, force: Bool = false) {
        let now = ProcessInfo.processInfo.systemUptime
        DispatchQueue.main.async {
            if telemetry.bv.isFinite {
                if !self.telemetryStore.isLowLight && telemetry.bv < -1.0 {
                    self.telemetryStore.isLowLight = true
                } else if self.telemetryStore.isLowLight && telemetry.bv > -0.4 {
                    self.telemetryStore.isLowLight = false
                }
            }
            let current = self.telemetryStore.telemetry
            let visuallyChanged = telemetry.formattedMeteringPill != current.formattedMeteringPill
                || telemetry.isProRAWFallback != current.isProRAWFallback
                || (telemetry.highlightBiasEV <= -0.1) != (current.highlightBiasEV <= -0.1)
            guard visuallyChanged else { return }
            if !force && (now - self.lastHUDTelemetryPublishTime) < 0.22 {
                return
            }
            self.lastHUDTelemetryPublishTime = now
            self.telemetryStore.telemetry = telemetry
        }
    }
    @Published private(set) var isFrontActive = false
    @Published private(set) var busy = true
    @Published private(set) var flashAvailable = false
    private(set) var format = ""
    @Published private(set) var shutterCount = 0
    @Published private(set) var burstCaptureProgress: Double = 0.0
    @Published private(set) var isNightStackEnabled: Bool = false
    @Published private(set) var isNightStackBurstActive: Bool = false
    @Published private(set) var isRecording = false
    @Published private(set) var recordingDuration: TimeInterval = 0
    @Published private(set) var sportMode = false
    @Published private(set) var sportCapturing = false
    /// Phase 1 continuous ambient trail window (360° shutter, smooth unbroken light ribbons).
    static let sportTrailDuration: TimeInterval = 0.40
    /// Total Sport shutter ring duration (0.40s trail window + ~0.14s fast-shutter AE settle & rear-curtain freeze).
    static let sportExposureDuration: TimeInterval = 0.54
    private static let sportFreezeBurstCount = 3
    private static let sportFreezeBurstSpacing: TimeInterval = 0.045
    @Published private(set) var permissionDenied = false
    @Published var error: String?
    var onProvisionalCapture: (@MainActor (String, CGImage, CGImage?, Shot) -> Void)?
    var onFinalizeProvisionalCapture: (@MainActor (String, Shot, Data) -> Void)?
    var onCancelProvisionalCapture: (@MainActor (String) -> Void)?
    var onCapture: ((Shot, Data) async -> Void)?
    var onVideoCapture: ((VideoRecorder.Result, String) async -> Void)?
    /// Lazy filtered CIImage frames delivered straight to the zero-copy Metal viewfinder.
    var onFrame: ((PreviewSample) -> Void)?
    /// Notifies `PreviewView.LayerView` on MainActor to pause/resume its `CADisplayLink` immediately when Gallery opens/closes.
    var onPauseChanged: (@MainActor (Bool) -> Void)?
    /// Notifies the Hasselblad barrel ruler at 120Hz on MainActor with the exact `renderedFocalMM` drawn by Metal.
    var onRenderedFocalTick: (@MainActor (Double) -> Void)?
    /// Synchronously cancels active barrel-ruler momentum/drag on discrete preset taps or external focal jumps.
    var onCancelUserScroll: (@MainActor () -> Void)?

    var filter: String {
        get { lock.withLock { _filter } }
        set {
            let resolved = Filter.migrated(newValue)
            let nextV9Look: DefinitiveLookID? = lock.withLock {
                let prevFilter = _filter
                _filter = resolved
                if prevFilter != resolved, let nextV9 = DefinitiveLookID.resolve(resolved) {
                    return nextV9
                }
                return nil
            }
            if let nextV9Look {
                DefinitiveGradingEngine.notifyLookChange(to: nextV9Look)
            }
        }
    }
    var exposure: Double {
        get { lock.withLock { _exposure } }
        set {
            let clamped = newValue.isFinite ? newValue : 0.0
            let shouldDispatch: Bool = lock.withLock {
                let changed = abs(_exposure - clamped) > 1e-4
                _exposure = clamped
                guard changed, !exposureBiasSyncScheduled else { return false }
                exposureBiasSyncScheduled = true
                return true
            }
            meteringEngine.setUserManualEVBias(Float(clamped))
            guard shouldDispatch else { return }
            queue.async { [weak self] in
                guard let self else { return }
                let (evToApply, isBursting): (Float, Bool) = self.lock.withLock {
                    self.exposureBiasSyncScheduled = false
                    return (Float(self._exposure), self.isCapturingMultiBatchBurst)
                }
                guard !isBursting, let device = self.input?.device else { return }
                self.meteringEngine.applyUserExposureBias(evToApply, on: device)
            }
        }
    }
    var padTone: Float {
        get { lock.withLock { _padTone } }
        set {
            let clamped = min(max(newValue, -1.0), 1.0)
            lock.withLock { _padTone = clamped }
        }
    }
    var padColor: Float {
        get { lock.withLock { _padColor } }
        set {
            let clamped = min(max(newValue, -1.0), 1.0)
            lock.withLock { _padColor = clamped }
        }
    }
    var paused: Bool {
        get { lock.withLock { _paused } }
        set {
            let changed: Bool = lock.withLock {
                let diff = (_paused != newValue)
                _paused = newValue
                return diff
            }
            if newValue {
                latestPreviewLock.withLock { $0 = nil }
                resetZoomTransitionPhase()
            }
            if changed {
                runOnMainActor { [weak self] in
                    self?.onPauseChanged?(newValue)
                }
            }
        }
    }
    var mode: Mode {
        get { lock.withLock { _mode } }
        set {
            queue.async {
                let supports48 = self.lock.withLock { () -> Bool in
                    self._mode = newValue
                    return self.lockSupports48mmNativeBayer
                }
                self.rebuildStopsAndLandmarks(for: newValue, supportsNativeBayer: supports48)
                guard let stop = self.active else { return }
                let resolved: Stop
                if !stop.isFront && DefinitiveEngine.isActive && self.wideDevice != nil {
                    let clampedMM = self.clampedFocalMM(stop.focalMM)
                    resolved = self.makePhysicalStop(forFocalMM: clampedMM)
                } else {
                    resolved = stop
                }
                self.use(resolved, formatChanged: true)
            }
        }
    }

    private let output = AVCapturePhotoOutput()
    private let queue = DispatchQueue(label: "camera", qos: .userInitiated)
    private lazy var readiness = AVCapturePhotoOutputReadinessCoordinator(photoOutput: output)
    private var writing: Set<Int64> = []
    private var sensorTimes: [Int64: TimeInterval] = [:]
    private var previewDrops = 0
    private var previewReport = ProcessInfo.processInfo.systemUptime
    private var inFlightPreviewCount = 0
    private static let maxInFlightPreviews = 2
    /// Zero-copy cached latest live viewfinder frame (single ARC-swapped CVPixelBuffer; cleared on pause or lens/format switch).
    /// Allows `capture()` to dispatch the 1440px provisional snapshot at t=0ms without waiting on `videoQueue`!
    private struct LatestPreviewFrame: @unchecked Sendable {
        let buffer: CVPixelBuffer
        let pts: Double
        let uptime: TimeInterval
        let generation: Int
        let liveEV100: Float
    }
    private let latestPreviewLock = OSAllocatedUnfairLock<LatestPreviewFrame?>(initialState: nil)
    /// Fallback on-demand shutter snapshot request used ONLY when `latestPreviewLock` is nil/stale or non-Definitive mode is active.
    /// Carries exact shutter-press crop factor `crop` (e.g. 1.38x at 18mm, 1.17x at 28mm).
    private var pendingSnapRequest: (id: Int64, orientation: OrientationMonitor.DeviceOrientation, crop: Double)?
    private var nextEarlySnapID: Int64 = -1
    private var afWaitInFlight = false
    /// Latest tap in portrait viewfinder coordinates, normalized from the top left.
    private var lastFocusTap: (point: CGPoint, time: TimeInterval, generation: Int)?
    private final class ProvisionalCaptureState {
        let shotID: String
        let filter: String
        let exposure: Double
        let padTone: Float
        let padColor: Float
        let crop: Double
        let rawExt: String
        let focusPoint: [Double]?
        let pressed: TimeInterval
        let telemetry: CaptureLatencyTelemetry?
        var snapshotDispatched: Bool = false
        var inserted: Bool = false
        var completed: Bool = false

        init(
            shotID: String,
            filter: String,
            exposure: Double,
            padTone: Float,
            padColor: Float,
            crop: Double,
            rawExt: String,
            focusPoint: [Double]?,
            pressed: TimeInterval,
            telemetry: CaptureLatencyTelemetry? = nil,
            snapshotDispatched: Bool = false
        ) {
            self.shotID = shotID
            self.filter = filter
            self.exposure = exposure
            self.padTone = padTone
            self.padColor = padColor
            self.crop = crop
            self.rawExt = rawExt
            self.focusPoint = focusPoint
            self.pressed = pressed
            self.telemetry = telemetry
            self.snapshotDispatched = snapshotDispatched
        }
    }
    private var provisionalStates: [Int64: ProvisionalCaptureState] = [:]
    /// Maps negative `earlySnapID` -> positive `settings.uniqueID` when `shoot()` re-keys a non-MultiBatch capture,
    /// eliminating the concurrent race when `previewSnapQueue` finishes after `shoot()` moves `provisionalStates[earlyID]`.
    private var earlySnapRedirect: [Int64: Int64] = [:]
    private var shutterPreviews: [Int64: CGImage] = [:]
    private static let snapContext = CIContext(options: [
        .workingColorSpace: Look.workingSpace,
        .cacheIntermediates: false,
        .priorityRequestLow: true,
    ])
    /// Fast non-low-priority CIContext used ONLY when rotating non-portrait 1440px viewfinder snapshots.
    private static let fastSnapContext = CIContext(options: [
        .workingColorSpace: Look.workingSpace,
        .cacheIntermediates: false,
    ])

    private static func orientSnapshotCGImage(_ cg: CGImage, orientation: OrientationMonitor.DeviceOrientation) -> CGImage {
        if orientation == .portrait {
            return cg
        }
        var oriented = CIImage(cgImage: cg)
        switch orientation {
        case .landscapeLeft:      oriented = oriented.oriented(.left)
        case .landscapeRight:     oriented = oriented.oriented(.right)
        case .portraitUpsideDown: oriented = oriented.oriented(.down)
        case .portrait:           return cg
        }
        oriented = oriented.transformed(by: CGAffineTransform(translationX: -oriented.extent.minX, y: -oriented.extent.minY))
        return fastSnapContext.createCGImage(oriented, from: oriented.extent, format: .RGBA8, colorSpace: Look.outputSpace) ?? cg
    }
    private static var cachedFreeSpace: (mb: Int, time: TimeInterval)?
    private static let freeSpaceLock = NSLock()
    private var diagnosticFrame: Diagnostics.Frame?
    private var diagnosticFrames: [Int64: Diagnostics.Frame] = [:]
    private var selection = 0
    private var wideDevice: AVCaptureDevice?
    private var ultraWideDevice: AVCaptureDevice?
    private var teleDevice: AVCaptureDevice?
    private var ultraWideFocalMM: Double = 14.0
    private var teleActualFocalMM: Double = 100.0
    private var virtualRear: AVCaptureDevice?
    private var virtualWideFactor: CGFloat = 2.0
    private var virtualTeleFactor: CGFloat?
    private var usesVirtualRear = false
    private var zoomStarted: TimeInterval?
    #if DEBUG
    private var saveReferenceFrame = ProcessInfo.processInfo.arguments.contains("-color-reference-frame")
    #endif
    private let video = AVCaptureVideoDataOutput()
    private let videoQueue = DispatchQueue(label: "camera.video", qos: .userInteractive)
    private let audioOutput = AVCaptureAudioDataOutput()
    private let audioQueue = DispatchQueue(label: "camera.audio", qos: .userInitiated)
    private let recorder = VideoRecorder()
    private var audioAttached = false
    private var recordingTimer: Timer?
    private var recordingStartedAt: TimeInterval = 0
    private let previewSnapQueue = DispatchQueue(label: "camera.shutterSnap", qos: .userInteractive)
    private let diagnosticSnapQueue = DispatchQueue(label: "camera.shutterDiag", qos: .background)
    /// Dedicated serial `.utility` queue for System A Bayer merge + finalization — yields cleanly
    /// to `.userInteractive` live 60fps viewfinder rendering (`renderQueue`/`videoQueue`) and `MainActor`.
    private let systemAFinalizeQueue = DispatchQueue(label: "bettercam.systemA.finalize", qos: .utility)
    private let sportBufferQueue = DispatchQueue(label: "camera.sportBuffer", qos: .utility)
    private let sportMotionManager = CMMotionManager()
    private let sportGyroQueue: OperationQueue = {
        let q = OperationQueue()
        q.name = "camera.sportGyro"
        q.maxConcurrentOperationCount = 1
        return q
    }()
    private let lock = NSLock()
    // lock-protected
    private var _filter = DefinitiveLookID.captureDefaultLook.rawValue
    private var _exposure = 0.0
    private var _padTone: Float = 0.0
    private var _padColor: Float = 0.0
    private var _paused = false
    private var _crop = 1.0
    private var _activeLensNativeMM = Camera.wideNativeFocalMM
    private var lockedHardwareLens: PhysicalLens = .main
    private var isCommittingSwitch: Bool = false
    private var commitEndUptime: TimeInterval = 0
    private var systemAStaticPhotoOutputConfigured: Bool = false
    private var lockedFrontActive = false
    private var lockedActiveDevice: AVCaptureDevice?
    private var _lastZoomActivity: TimeInterval = 0
    private var _usesVirtualRear = false
    private var _mode = Mode.standard
    private var lockSupports48mmNativeBayer = false
    private var _bias: Float = 0
    private var sportActive = false
    private var sportExposureOpen = false
    private var sportExposureFrames: [CGImage] = []
    private var sportExposureGyroSum = (x: 0.0, y: 0.0, z: 0.0)
    private var sportExposureGyroCount = 0
    private var sportBufferBusy = false
    private var sportGyroRate = (x: 0.0, y: 0.0, z: 0.0)
    private var sportFreezePending = false
    private var nextSportGroupID: Int64 = 1
    private var sportHeroGroups: [Int64: SportHeroGroup] = [:]
    private let captureEngineV9 = DefinitiveCaptureEngine()
    private let meteringEngine = SystemAMeteringEngine()
    private var v9PreviewTier: Int = 2
    private var lockedNightStackEnabled: Bool = false
    private var lockedProRAWActive: Bool = false
    private var captureReservationActive: Bool = false
    private var inFlightMergeCount: Int = 0
    private var abortedMultiBatchIDs: Set<Int64> = []
    private var lockedCaptureReadiness: AVCapturePhotoOutput.CaptureReadiness = .sessionNotRunning
    private var isCapturingMultiBatchBurst = false
    private var lastCaptureEndUptime: TimeInterval = -1e9
    private var exposureBiasSyncScheduled = false
    private var lastSystemABurstFrames: Int = 4
    private var nextMultiBatchBurstID: Int64 = 1_000_000
    private var activeMultiBatchBurst: MultiBatchBayerBurst?
    private var multiBatchIDMap: [Int64: MultiBatchBayerBurst] = [:]
    private var pendingVFResumeTelemetry: CaptureLatencyTelemetry?
    private struct V9PendingCaptureMeta {
        let plan: CaptureExecutionPlan
        let world: CaptureWorldState
        let afWaitMs: Double
        let afSettledAtShutter: Bool
    }
    private var v9PendingMeta: [Int64: V9PendingCaptureMeta] = [:]
    private var pairedBuffers: [Int64: PairedCaptureBuffer] = [:]
    private var bayerBurstGroups: [Int64: BayerBurstGroup] = [:]
    private var pulsedShutters: Set<Int64> = []
    private static let sportCaptureContext = CIContext(options: [
        .workingColorSpace: Look.workingSpace,
        .cacheIntermediates: false,
        .priorityRequestLow: true,
    ])
    private var recordingActive = false
    private var lockedFocalMM = DefinitiveEngine.isActive ? NativeZoomMapper.defaultFocalMM : Camera.defaultFocalMM
    private var pendingFocalMM: Double?
    private var pendingFocalImmediate = false
    private var focalDrainScheduled = false
    private var generation = 0
    private var pending: [Int64: Pending] = [:]
    // camera queue
    private var input: AVCaptureDeviceInput?
    private var cachedInputs: [String: AVCaptureDeviceInput] = [:]
    private var active: Stop?
    private var lensSwitchWorkItem: DispatchWorkItem?
    private var dims12: CMVideoDimensions?
    private var dims48: CMVideoDimensions?
    private var proRAWActive = false
    // video queue
    private var frameCount = 0
    private var lastLiveHUDTelemetryTime: TimeInterval = 0
    /// Allow rapid multi-shot bursts (up to 6 overlapping captures in flight without shutter stalls).
    private static let maxInFlight = 6

    private struct SportHeroGroup {
        let expectedCount: Int
        var finishedCount: Int = 0
        var reportedIDs: Set<Int64> = []
        var candidates: [Data] = []
        var firstShot: Shot?
        var motion: SportEngine.MotionContext
    }

    private struct BayerBurstGroup {
        let expectedCount: Int
        var receivedCount: Int = 0
        var frames: [BayerBurstEngine.RawFrame] = []
        var firstShot: Shot?
    }

    /// Logical coordinator for a System A multi-batch manual-exposure Bayer RAW burst (4f single-batch or 8f dark-night max).
    /// Chains sequential `AVCapturePhotoBracketSettings` batches (<= `maxBracketedCapturePhotoCount` per batch)
    /// under locked shutter, ISO, WB, and focus, with per-frame integrated gyro tagging and early-abort shake protection.
    private final class MultiBatchBayerBurst {
        let burstID: Int64
        let totalTargetFrames: Int
        var remainingFramesToFire: Int
        let maxPerBatch: Int
        let bayerFormat: OSType
        let lockedDuration: CMTime
        let lockedISO: Float
        let decision: SystemAExposureDecision
        let constituent: ConstituentTag
        let lensRole: LensRole
        let cropFactor: Double
        let focalMM: Double
        let lensTag: String
        let aperture: Float
        let lensPosition: Float
        let afWaitMs: Double
        let afSettled: Bool
        let world: CaptureWorldState
        let filter: String
        let exposure: Double
        let padTone: Float
        let padColor: Float
        let orientation: OrientationMonitor.DeviceOrientation
        let focusPoint: [Double]?
        let pressed: TimeInterval
        let generation: Int
        let previewTier: Int
        let device: AVCaptureDevice
        let earlySnapID: Int64?
        let telemetry: CaptureLatencyTelemetry
        let lockFocusOnly: Bool

        var activeBatchUniqueIDs: Set<Int64> = []
        var allBatchUniqueIDs: [Int64] = []
        var batchExpectedCounts: [Int64: Int] = [:]
        var batchReceivedCounts: [Int64: Int] = [:]
        var batchFrameStartTimes: [Int64: [TimeInterval]] = [:]
        var batchFrameEndTimes: [Int64: [TimeInterval]] = [:]
        var exposureStartTimes: [Int64: TimeInterval] = [:]
        var exposureEndTimes: [Int64: TimeInterval] = [:]
        var primaryUniqueID: Int64?
        var shutterPulsed = false
        var collectedFrames: [BayerBurstEngine.RawFrame] = []
        var referencePhoto: AVCapturePhoto?
        var referenceFrameIndex: Int?
        var referenceCalibrationData: AVCameraCalibrationData?
        var firstFrameDims: CMVideoDimensions?
        var firstFrameExif: [String: Any]?
        var preview: CGImage?
        var diagnosticFrame: Diagnostics.Frame?
        var abortedEarly = false
        var finalized = false
        var exposureRestored = false
        var firedBatches = 0

        init(
            burstID: Int64,
            totalTargetFrames: Int,
            maxPerBatch: Int,
            bayerFormat: OSType,
            lockedDuration: CMTime,
            lockedISO: Float,
            decision: SystemAExposureDecision,
            constituent: ConstituentTag,
            cropFactor: Double,
            focalMM: Double,
            lensTag: String,
            aperture: Float,
            lensPosition: Float,
            afWaitMs: Double,
            afSettled: Bool,
            world: CaptureWorldState,
            filter: String,
            exposure: Double,
            padTone: Float,
            padColor: Float,
            orientation: OrientationMonitor.DeviceOrientation,
            focusPoint: [Double]?,
            pressed: TimeInterval,
            generation: Int,
            previewTier: Int,
            device: AVCaptureDevice,
            earlySnapID: Int64? = nil,
            shutterPulsed: Bool = false,
            telemetry: CaptureLatencyTelemetry,
            lockFocusOnly: Bool = false
        ) {
            self.burstID = burstID
            self.totalTargetFrames = totalTargetFrames
            self.remainingFramesToFire = totalTargetFrames
            self.maxPerBatch = maxPerBatch
            self.bayerFormat = bayerFormat
            self.lockedDuration = lockedDuration
            self.lockedISO = lockedISO
            self.decision = decision
            self.constituent = constituent
            self.lensRole = DefinitiveCaptureEngine.lensRole(for: device)
            self.cropFactor = cropFactor
            self.focalMM = focalMM
            self.lensTag = lensTag
            self.aperture = aperture
            self.lensPosition = lensPosition
            self.afWaitMs = afWaitMs
            self.afSettled = afSettled
            self.world = world
            self.filter = filter
            self.exposure = exposure
            self.padTone = padTone
            self.padColor = padColor
            self.orientation = orientation
            self.focusPoint = focusPoint
            self.pressed = pressed
            self.generation = generation
            self.previewTier = previewTier
            self.device = device
            self.earlySnapID = earlySnapID
            self.shutterPulsed = shutterPulsed
            self.telemetry = telemetry
            self.lockFocusOnly = lockFocusOnly
        }
    }

    private struct PairedCaptureBuffer {
        var rawData: Data?
        var rawDims: CMVideoDimensions?
        var rawExif: [String: Any]?
        var rawDNG: [String: Any]?
        var rawOrientation: Any?
        var rawIsProRAW: Bool = false
        var rawPhotoPTS: Double = 0
        var rawFormatFourCC: String = "?"
        var rawDelivered: TimeInterval = 0
        var rawCallback: TimeInterval = 0
        var rawFlashEnabled: Bool = false
        var rawReceived: Bool = false

        var companionData: Data?
        var companionExt: String?
        var companionDims: CMVideoDimensions?
        var companionReceived: Bool = false

        var preview: CGImage?
        var frame: Diagnostics.Frame?
        var depthTexture: MTLTexture? = nil
        var deliveredToLibrary: Bool = false
    }

    private struct Pending {
        let crop: Double, filter: String, exposure: Double, padTone: Float, padColor: Float, mode: Mode, proRAW: Bool, size48: Bool, label: String
        let orientation: OrientationMonitor.DeviceOrientation
        let isSport: Bool
        let sportGroupID: Int64?
        let isSportGroupPrimary: Bool
        let bayerBurstCount: Int
        let expectsPairedCompanion: Bool
        let focusPoint: [Double]?
        let pressed: TimeInterval; let requested: TimeInterval
        let request: String
        let generation: Int
        let earlySnapID: Int64?
        var device: [String: Any] = [:]
    }

    func isCurrent(_ sample: PreviewSample) -> Bool {
        lock.withLock { sample.generation == generation }
    }

    func finishDisplay(presented: Bool = false, frameEnqueuedAt: TimeInterval? = nil) {
        let candidate: CaptureLatencyTelemetry? = lock.withLock {
            inFlightPreviewCount = max(0, inFlightPreviewCount - 1)
            guard presented, !isCapturingMultiBatchBurst else { return nil }
            return pendingVFResumeTelemetry
        }
        if let candidate, candidate.recordVFResumed(frameEnqueuedAt: frameEnqueuedAt) {
            lock.withLock {
                if pendingVFResumeTelemetry === candidate {
                    pendingVFResumeTelemetry = nil
                }
            }
        }
    }

    func recordViewfinderPresented(presented: Bool, frameEnqueuedAt: TimeInterval?) {
        guard presented else { return }
        let candidate: CaptureLatencyTelemetry? = lock.withLock {
            guard !isCapturingMultiBatchBurst else { return nil }
            return pendingVFResumeTelemetry
        }
        if let candidate, candidate.recordVFResumed(frameEnqueuedAt: frameEnqueuedAt) {
            lock.withLock {
                if pendingVFResumeTelemetry === candidate {
                    pendingVFResumeTelemetry = nil
                }
            }
        }
    }

    func start(preferred: String, mode: Mode) {
        lock.withLock {
            _mode = mode
            lockedCaptureReadiness = readiness.captureReadiness
        }
        readiness.delegate = self
        DispatchQueue.global(qos: .utility).async { Self.log.notice("\(Look.rendererDescription, privacy: .public)") }
        observeSession()
        AVCaptureDevice.requestAccess(for: .video) { ok in
            guard ok else {
                DispatchQueue.main.async { self.permissionDenied = true }
                return self.fail("Camera access is off. Turn it on in Settings › bettercam.")
            }
            self.queue.async { self.configure(preferred) }
        }
    }

    func resume() {
        queue.async { if self.input != nil, !self.session.isRunning { self.session.startRunning() } }
    }

    /// Select one of the discrete Leica focal-length preset stops (or front camera).
    func select(_ stop: Stop) {
        let now = ProcessInfo.processInfo.systemUptime
        boundaryDebounceWorkItem?.cancel()
        boundaryDebounceWorkItem = nil
        pendingDebounceTargetLens = nil
        // Immediately kill any active UIScrollView barrel momentum before starting the spring.
        runOnMainActor { self.onCancelUserScroll?() }

        let resolvedStop: Stop
        if !stop.isFront && wideDevice != nil {
            let clamped = clampedFocalMM(stop.focalMM)
            let lens = FocalBuckets.lens(
                for: clamped,
                teleMM: teleActualFocalMM,
                hasUW: ultraWideDevice != nil,
                hasTele: teleDevice != nil
            )
            resolvedStop = makePhysicalStop(forLens: lens, focalMM: clamped)
        } else {
            resolvedStop = stop
        }

        let prevFront = lock.withLock { lockedFrontActive }
        selected = resolvedStop
        let nextTag = resolvedStop.isFront ? "FRONT" : FocalBuckets.lens(
            for: resolvedStop.focalMM,
            teleMM: teleFocalMM,
            hasUW: ultraWideDevice != nil,
            hasTele: teleDevice != nil
        ).tag
        if !resolvedStop.isFront {
            focalMM = resolvedStop.focalMM
        }
        activeLensTag = nextTag

        // Synchronously update single source of truth on MainActor — NEVER overwritten by async use() or captureOutput!
        syncZoomUIStore(
            focalMM: resolvedStop.isFront ? nil : resolvedStop.focalMM,
            isFrontActive: resolvedStop.isFront
        )

        meteringEngine.setZoomActive(false, now: now)
        DefinitiveGradingEngine.setZoomActive(false, now: now)

        if resolvedStop.isFront {
            zoomBridgeLock.withLock { st in
                st.isDragging = false
                st.isFrontActive = true
            }
            let request = lock.withLock { () -> Int in
                selection += 1
                return selection
            }
            queue.async {
                guard self.lock.withLock({ self.selection == request }) else { return }
                self.use(resolvedStop, request: request, tap: now)
            }
            return
        }

        let targetLens = FocalBuckets.lens(
            for: resolvedStop.focalMM,
            teleMM: teleActualFocalMM,
            hasUW: ultraWideDevice != nil,
            hasTele: teleDevice != nil
        )
        let (needsPhysicalSwitch, usesVirtual): (Bool, Bool) = zoomBridgeLock.withLock { st in
            st.isDragging = false
            st.isFrontActive = false
            st.targetFocalMM = resolvedStop.focalMM
            st.desiredLens = targetLens
            if prevFront {
                st.renderedFocalMM = resolvedStop.focalMM
                st.focalLogVelocity = 0.0
                st.initialized = true
            }
            return (targetLens != st.activeHardwareLens, st.usesVirtualRear)
        }

        let request = lock.withLock { () -> Int in
            selection += 1
            lockedFocalMM = resolvedStop.focalMM
            if !needsPhysicalSwitch && !prevFront && !_usesVirtualRear {
                _crop = resolvedStop.crop
            }
            return selection
        }

        if prevFront || usesVirtual {
            queue.async {
                guard self.lock.withLock({ self.selection == request }) else { return }
                self.use(resolvedStop, request: request, tap: now)
            }
        } else if needsPhysicalSwitch {
            // Discrete pill tap across physical lens boundary: immediate 0ms coalesced hardware switch!
            dispatchCoalescedHardwareSwitch(isDiscreteTap: true)
        } else {
            // Same physical lens (e.g. 24 <-> 28 <-> 35): critically damped 120Hz spring in log2 space + zero session teardown!
            queue.async {
                guard self.lock.withLock({ self.selection == request }) else { return }
                self.active = resolvedStop
                self.lock.withLock { self._crop = resolvedStop.crop }
                let preset = self.stops.first { abs($0.focalMM - resolvedStop.focalMM) < 0.6 }
                DispatchQueue.main.async {
                    if self.current != preset { self.current = preset }
                }
            }
        }
    }

    /// Signals the start of an active pinch or barrel-ruler zoom gesture, enabling direct 0ms-latency GPU zoom
    /// and freezing live AE highlight bias / grading updates until release + cooldown.
    func beginFocalDrag() {
        let now = ProcessInfo.processInfo.systemUptime
        boundaryDebounceWorkItem?.cancel()
        boundaryDebounceWorkItem = nil
        pendingDebounceTargetLens = nil
        let hasUW = (ultraWideDevice != nil)
        let hasTele = (teleDevice != nil)
        let teleMM = teleActualFocalMM
        zoomBridgeLock.withLock { st in
            st.isDragging = true
            st.targetFocalMM = st.renderedFocalMM
            st.focalLogVelocity = 0.0
            st.desiredLens = FocalBuckets.lens(
                for: st.renderedFocalMM,
                teleMM: teleMM,
                hasUW: hasUW,
                hasTele: hasTele
            )
        }
        meteringEngine.setZoomActive(true, now: now)
        DefinitiveGradingEngine.setZoomActive(true, now: now)
    }

    /// Commits any debounced hardware lens handoff immediately when the user lifts their finger from the ruler or pinch.
    func finishFocalDrag() {
        let now = ProcessInfo.processInfo.systemUptime
        boundaryDebounceWorkItem?.cancel()
        boundaryDebounceWorkItem = nil
        pendingDebounceTargetLens = nil

        let needsSwitch: Bool = zoomBridgeLock.withLock { st in
            st.isDragging = false
            return !st.isFrontActive && !st.usesVirtualRear && st.desiredLens != st.activeHardwareLens
        }
        meteringEngine.setZoomActive(false, now: now)
        DefinitiveGradingEngine.setZoomActive(false, now: now)
        if needsSwitch {
            dispatchCoalescedHardwareSwitch(isDiscreteTap: false)
        } else {
            queue.async {
                self.commitPendingLensSwitchIfNeeded()
            }
        }
    }

    static func lensTag(forFocalMM mm: Double, teleMM: Double) -> String {
        if mm < wideNativeFocalMM { return "UW" }
        if mm >= teleMM { return "TELE" }
        return "MAIN"
    }

    private func physicalLens(for device: AVCaptureDevice?) -> PhysicalLens {
        guard let device else { return .main }
        if device == ultraWideDevice || device.deviceType == .builtInUltraWideCamera { return .uw }
        if device == teleDevice || device.deviceType == .builtInTelephotoCamera { return .tele }
        return .main
    }

    private func device(for lens: PhysicalLens) -> AVCaptureDevice? {
        switch lens {
        case .uw:   return ultraWideDevice ?? wideDevice
        case .main: return wideDevice
        case .tele: return teleDevice ?? wideDevice
        }
    }

    /// Runtime probe for native >=12MP 48mm non-ProRAW Bayer RAW capability on the physical wide sensor.
    private func probeSupportsNative12MP48mmBayer(wideDevice: AVCaptureDevice) -> Bool {
        DefinitiveCaptureEngine.supportsNative12MP48mmBayer(wideDevice: wideDevice, photoOutput: output)
    }

    /// True when the active capture mode runs direct physical Bayer RAW sessions (System A `.pureRAW`).
    private func prefersPhysicalBayerSession(for mode: Mode) -> Bool {
        DefinitiveEngine.isActive && mode == .pureRAW
    }

    /// True when `48mm` (2x Main) delivers native >=12MP optical/remosaiced readout in the active capture mode.
    /// False in System A `.pureRAW` on 12MP-capped Bayer hardware (where 2x software crop collapses to blurry 3.0 MP `2016x1512`).
    private func allows48mmOnMain(for mode: Mode, supportsNativeBayer: Bool) -> Bool {
        if prefersPhysicalBayerSession(for: mode) {
            return supportsNativeBayer
        }
        return true
    }

    private func mainMaxFocalMM(for mode: Mode, supportsNativeBayer: Bool) -> Double {
        allows48mmOnMain(for: mode, supportsNativeBayer: supportsNativeBayer)
            ? (Self.wideNativeFocalMM * 2.0)
            : Self.bayerMainMaxFocalMM
    }

    private func mainMaxCrop(for mode: Mode, supportsNativeBayer: Bool) -> Double {
        mainMaxFocalMM(for: mode, supportsNativeBayer: supportsNativeBayer) / Self.wideNativeFocalMM
    }

    /// Logarithmic visual midpoint between Main's maximum crisp focal stop and native Telephoto (`sqrt(35 * 100) ≈ 59.2mm` in 12MP Bayer; `~69.3mm` when 48mm native is available).
    private func teleSwitchThresholdMM(wideMax: Double) -> Double {
        sqrt(max(Self.wideNativeFocalMM, wideMax) * max(teleActualFocalMM, Self.wideNativeFocalMM * 2.0))
    }

    private func buildRearStops(for mode: Mode, supportsNativeBayer: Bool) -> [Stop] {
        guard let wide = wideDevice else { return [] }
        // Discrete Leica System A focal stops bound directly to the 3 physical sensors:
        // 16mm rectilinear (UW w/ GDC + 1.20x clean center crop -> 3360x2520 = 8.47 MP), 24 / 28 / 35mm (Main, crisp >= 5.7 MP),
        // 100mm (Tele). Only expose 48mm when native >=12MP 48mm is genuinely supported (never blurry 3.0 MP Bayer crop).
        let mainStops: [Double] = allows48mmOnMain(for: mode, supportsNativeBayer: supportsNativeBayer)
            ? [24.0, 28.0, 35.0, 48.0]
            : [24.0, 28.0, 35.0]
        var leicaStops: [Stop] = []
        if let uw = ultraWideDevice {
            let uwBaseCrop = NativeZoomMapper.ultraWideBaseCrop // 1.20x -> 3360x2520 = 8.47 MP
            leicaStops.append(Stop(id: "focal@16mm", label: "16", focalMM: 16.0, device: uw, crop: uwBaseCrop))
        }
        for mm in mainStops {
            leicaStops.append(Stop(
                id: "focal@\(Int(mm))mm",
                label: "\(Int(mm))",
                focalMM: mm,
                device: wide,
                crop: max(1.0, mm / Self.wideNativeFocalMM)
            ))
        }
        if let tele = teleDevice {
            leicaStops.append(Stop(
                id: "focal@\(Int(teleActualFocalMM.rounded()))mm",
                label: "\(Int(teleActualFocalMM.rounded()))",
                focalMM: teleActualFocalMM,
                device: tele,
                crop: 1.0
            ))
        }
        return leicaStops
    }

    private func rebuildStopsAndLandmarks(for mode: Mode, supportsNativeBayer: Bool) {
        guard wideDevice != nil else { return }
        let updatedStops = buildRearStops(for: mode, supportsNativeBayer: supportsNativeBayer)
        let updatedLandmarks = updatedStops.map { Int($0.focalMM.rounded()) }
        let updatedMaxF: Double = teleDevice != nil ? max(200.0, teleActualFocalMM * 2.0) : 96.0
        DispatchQueue.main.async {
            self.stops = updatedStops
            self.availableDiscreteFocalLandmarks = updatedLandmarks
            self.maxFocalMM = updatedMaxF
        }
    }

    /// Clamps requested focal length cleanly into the continuous physical range `[16.0, 200.0]` with ZERO dead zones:
    ///   - Ultra-Wide: `[16.0, 24.0)` (`1.20x..1.799x`)
    ///   - Main:       `[24.0, teleMM)` (`1.00x..4.16x`)
    ///   - Telephoto:  `[teleMM, 200.0]` (`1.00x..2.00x`)
    private func clampedFocalMM(_ requestedMM: Double) -> Double {
        let minF = ultraWideDevice != nil ? 16.0 : Self.wideNativeFocalMM
        let maxF = teleDevice != nil ? max(200.0, teleActualFocalMM * 2.0) : 96.0
        return min(max(requestedMM, minF), maxF)
    }

    /// Continuous 0ms-latency focal control driven at 120Hz by the Hasselblad barrel ruler or pinch gesture.
    /// Synchronously updates `zoomUIStore.focalMM` (single source of truth) and lock-free `zoomBridgeLock.targetFocalMM`,
    /// uses 45ms settle debounce ONLY when crossing into a new physical sensor zone during rapid scrubbing
    /// (skipping intermediate Main teardown on rapid `16 -> 100` sweeps), and runs a single coalesced hardware switch loop.
    func setFocal(_ requestedMM: Double, immediate: Bool = false) {
        guard !isFrontActive else { return }
        if immediate {
            runOnMainActor { self.onCancelUserScroll?() }
        }
        let clamped = clampedFocalMM(requestedMM)
        if !immediate && abs(focalMM - clamped) < 0.015 { return }

        focalMM = clamped
        let matchedPreset = stops.first { abs($0.focalMM - clamped) < 0.6 }
        if selected != matchedPreset { selected = matchedPreset }

        let hasUW = (ultraWideDevice != nil)
        let hasTele = (teleDevice != nil)
        let teleMM = teleActualFocalMM
        let now = ProcessInfo.processInfo.systemUptime

        // Update single UI source of truth synchronously on MainActor
        let tag = FocalBuckets.lens(for: clamped, teleMM: teleMM, hasUW: hasUW, hasTele: hasTele).tag
        if activeLensTag != tag { activeLensTag = tag }
        syncZoomUIStore(focalMM: clamped, isFrontActive: false)

        if !immediate {
            meteringEngine.noteZoomScrub(now: now)
            DefinitiveGradingEngine.noteZoomScrub(now: now)
        }

        // Leaf-level lock update (< 1us, never nested with `lock`)
        let bridgeInfo: (desiredLens: PhysicalLens, activeLens: PhysicalLens, needsSwitch: Bool, switchInFlight: Bool, usesVirtual: Bool) = zoomBridgeLock.withLock { st in
            let nextDesired = FocalBuckets.lens(
                for: clamped,
                teleMM: teleMM,
                hasUW: hasUW,
                hasTele: hasTele,
                currentLens: st.activeHardwareLens,
                useHysteresis: !immediate && st.isDragging
            )
            st.targetFocalMM = clamped
            if st.isDragging {
                st.renderedFocalMM = clamped
                st.focalLogVelocity = 0.0
            }
            st.desiredLens = nextDesired
            let needs = !st.isFrontActive && !st.usesVirtualRear && (nextDesired != st.activeHardwareLens)
            return (nextDesired, st.activeHardwareLens, needs, st.isSwitchInFlight, st.usesVirtualRear)
        }

        let liveCrop = bridgeInfo.usesVirtual
            ? 1.0
            : FocalBuckets.intraLensCrop(for: clamped, on: bridgeInfo.activeLens, teleMM: teleMM)

        let shouldDrainVirtual: Bool = lock.withLock {
            lockedFocalMM = clamped
            _lastZoomActivity = now
            if !_usesVirtualRear {
                _crop = liveCrop
            }
            guard _usesVirtualRear else { return false }
            pendingFocalMM = clamped
            pendingFocalImmediate = immediate
            if focalDrainScheduled { return false }
            focalDrainScheduled = true
            return true
        }

        if bridgeInfo.usesVirtual {
            if shouldDrainVirtual {
                drainVirtualZoomLoop()
            }
            return
        }

        if !bridgeInfo.needsSwitch {
            // Staying on active physical sensor: cancel any pending boundary switch, 0ms GPU zoom!
            boundaryDebounceWorkItem?.cancel()
            boundaryDebounceWorkItem = nil
            pendingDebounceTargetLens = nil
            return
        }

        if immediate {
            boundaryDebounceWorkItem?.cancel()
            boundaryDebounceWorkItem = nil
            pendingDebounceTargetLens = nil
            dispatchCoalescedHardwareSwitch(isDiscreteTap: true)
            return
        }

        if bridgeInfo.switchInFlight {
            // Hardware switch is already in flight on `queue`; `drainHardwareLensSwitchLoop` will pick up `st.desiredLens` automatically.
            boundaryDebounceWorkItem?.cancel()
            boundaryDebounceWorkItem = nil
            pendingDebounceTargetLens = nil
            return
        }

        // 45ms settle debounce ONLY when entering a DIFFERENT target physical sensor zone:
        //   - Rapid `16 -> 100` drag crosses Main -> Tele in <45ms: cancels `.main` timer & switches straight to `.tele`!
        //   - Slow `24 -> 16 -> 19 -> 23` drag stays in `.uw`: does NOT reset the `.uw` timer, so `.uw` fires cleanly at 45ms!
        if pendingDebounceTargetLens != bridgeInfo.desiredLens {
            boundaryDebounceWorkItem?.cancel()
            pendingDebounceTargetLens = bridgeInfo.desiredLens
            let work = DispatchWorkItem { [weak self] in
                guard let self else { return }
                self.boundaryDebounceWorkItem = nil
                self.pendingDebounceTargetLens = nil
                self.dispatchCoalescedHardwareSwitch(isDiscreteTap: false)
            }
            boundaryDebounceWorkItem = work
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.045, execute: work)
        }
    }

    private func drainVirtualZoomLoop() {
        queue.async {
            while true {
                let next: (mm: Double, immediate: Bool)? = self.lock.withLock {
                    if let mm = self.pendingFocalMM {
                        let imm = self.pendingFocalImmediate
                        self.pendingFocalMM = nil
                        self.pendingFocalImmediate = false
                        return (mm, imm)
                    }
                    self.focalDrainScheduled = false
                    return nil
                }
                guard let (mm, isImmediate) = next else { break }
                guard let active = self.active, !active.isFront, self.usesVirtualRear, let device = self.virtualRear else { continue }
                let physTarget = self.makePhysicalStop(forFocalMM: mm)
                if isImmediate && !self.wantsVirtualRear(for: physTarget) {
                    self.use(physTarget)
                    continue
                }
                let targetFactor = self.clampedVideoZoomFactor(self.virtualZoomFactor(forFocalMM: mm), for: device)
                if (try? device.lockForConfiguration()) != nil {
                    if isImmediate && abs(device.videoZoomFactor - targetFactor) > 0.02 {
                        device.ramp(toVideoZoomFactor: targetFactor, withRate: 4.5)
                    } else {
                        if device.isRampingVideoZoom { device.cancelVideoZoomRamp() }
                        device.videoZoomFactor = targetFactor
                    }
                    device.unlockForConfiguration()
                }
                let updated = self.makeVirtualStop(focalMM: mm, device: active.device)
                self.active = updated
                self.lock.withLock { self._crop = 1.0 }
                let preset = self.stops.first { abs($0.focalMM - mm) < 0.6 }
                DispatchQueue.main.async {
                    if self.current != preset { self.current = preset }
                }
            }
        }
    }

    /// Dispatches AT MOST ONE in-flight coalesced physical lens switch loop onto `queue`.
    private func dispatchCoalescedHardwareSwitch(isDiscreteTap: Bool) {
        _ = isDiscreteTap
        let shouldDispatch: Bool = zoomBridgeLock.withLock { st in
            guard !st.isFrontActive, !st.usesVirtualRear, st.desiredLens != st.activeHardwareLens else {
                return false
            }
            if st.isSwitchInFlight {
                return false
            }
            st.isSwitchInFlight = true
            return true
        }
        guard shouldDispatch else { return }
        queue.async { [weak self] in
            self?.drainHardwareLensSwitchLoop()
        }
    }

    /// Runs on serial `queue`: performs physical sensor switch(es), looping immediately if the user
    /// crossed another physical boundary while `session.commitConfiguration()` was running.
    private func drainHardwareLensSwitchLoop() {
        while true {
            let nextTarget: (lens: PhysicalLens, focalMM: Double)? = zoomBridgeLock.withLock { st in
                if st.isFrontActive || st.usesVirtualRear || st.desiredLens == st.activeHardwareLens {
                    st.isSwitchInFlight = false
                    return nil
                }
                return (st.desiredLens, st.targetFocalMM)
            }
            guard let (targetLens, targetMM) = nextTarget else { break }
            let targetStop = makePhysicalStop(forLens: targetLens, focalMM: targetMM)
            let beforeLens = zoomBridgeLock.withLock { $0.activeHardwareLens }
            use(targetStop, tap: ProcessInfo.processInfo.systemUptime)
            let afterLens = zoomBridgeLock.withLock { $0.activeHardwareLens }
            if afterLens == beforeLens && afterLens != targetLens {
                // Hardware switch failed or was skipped — clear in-flight cleanly to avoid spinning.
                zoomBridgeLock.withLock { st in
                    st.isSwitchInFlight = false
                }
                break
            }
        }
    }

    private func nativeFocalMM(for device: AVCaptureDevice) -> Double {
        if device == ultraWideDevice { return ultraWideFocalMM }
        if device == teleDevice { return teleActualFocalMM }
        return Self.wideNativeFocalMM
    }

    /// In BetterCam Definitive System A (`.pureRAW`, the 100% default), ALWAYS bind directly to the 3 physical
    /// rear sensors (`ultraWideDevice` 16mm rectilinear, `wideDevice` 24/28/35mm, `teleDevice` 100mm) regardless of crop
    /// factor or thermal state — NEVER silently falling back to virtual `builtInTripleCamera` or Apple ProRAW.
    /// ProRAW (`.proRAW12` / `.proRAW48`) is strictly an explicit manual user toggle.
    private func prefersPhysicalBayerSession(for stop: Stop) -> Bool {
        guard !stop.isFront else { return false }
        return prefersPhysicalBayerSession(for: mode)
    }

    private func wantsVirtualRear(for stop: Stop) -> Bool {
        guard !stop.isFront, mode == .proRAW12, virtualRear != nil else { return false }
        if prefersPhysicalBayerSession(for: stop) { return false }
        return true
    }

    @discardableResult
    private func commitPendingLensSwitchIfNeeded() -> Bool {
        lensSwitchWorkItem?.cancel()
        lensSwitchWorkItem = nil
        guard let active, !active.isFront else { return false }

        let (liveMM, desiredLens, activeLens, usesVirt): (Double, PhysicalLens, PhysicalLens, Bool) = zoomBridgeLock.withLock { st in
            (st.targetFocalMM, st.desiredLens, st.activeHardwareLens, st.usesVirtualRear)
        }
        let target = makePhysicalStop(forLens: desiredLens, focalMM: liveMM)
        let wantsVirt = wantsVirtualRear(for: target)
        if usesVirt || usesVirtualRear {
            if !wantsVirt {
                use(target)
                return true
            }
            return false
        }
        if desiredLens != activeLens || target.device != active.device || wantsVirt {
            zoomBridgeLock.withLock { st in
                if !st.isSwitchInFlight {
                    st.isSwitchInFlight = true
                }
            }
            drainHardwareLensSwitchLoop()
            return true
        } else {
            let syncedStop = makePhysicalStop(forLens: activeLens, focalMM: liveMM)
            self.active = syncedStop
            lock.withLock {
                _crop = syncedStop.crop
                lockedFocalMM = syncedStop.focalMM
            }
            return false
        }
    }

    /// Toggles opt-in Night Stack (`12f` Main/UW/Front, `16f` Tele in dark night vs default instant `4f` burst).
    func setNightStackEnabled(_ enabled: Bool) {
        let changed: Bool = lock.withLock {
            guard lockedNightStackEnabled != enabled else { return false }
            lockedNightStackEnabled = enabled
            return true
        }
        runOnMainActor {
            if self.isNightStackEnabled != enabled {
                self.isNightStackEnabled = enabled
            }
        }
        guard changed else { return }
        queue.async { [weak self] in
            guard let self, let device = self.input?.device, let stop = self.active else { return }
            let (focal, crop) = self.lock.withLock { (self.lockedFrontActive ? 24.0 : self.lockedFocalMM, self._crop) }
            let tag = DefinitiveCaptureEngine.constituentTag(for: device)
            let telemetry = self.meteringEngine.makeLiveHUDTelemetry(
                for: device,
                constituent: tag,
                focalMM: focal,
                lensTag: tag.rawValue,
                cropFactor: crop,
                isNightStackEnabled: enabled,
                isProRAWFallback: self.proRAWActive
            )
            self.lock.withLock {
                self._bias = 0.0
                self.lastSystemABurstFrames = telemetry.burstFrames
            }
            self.publishSystemATelemetry(telemetry, force: true)
            self.publishFormat(stop)
            self.updateBusy()
        }
    }

    /// Flip between the back camera (restoring 24mm Definitive / 35mm legacy default) and the front selfie camera.
    func flip() {
        if isFrontActive {
            let backMM = DefinitiveEngine.isActive ? NativeZoomMapper.defaultFocalMM : Self.defaultFocalMM
            let target = stops.first { abs($0.focalMM - backMM) < 1 } ?? stops.first
            if let target { select(target) }
        } else if let front {
            select(front)
        }
    }

    /// Toggle Sport Mode (two-phase 360°-shutter trail window + high-speed single-exposure action freeze; disables video).
    func setSportMode(_ enabled: Bool) {
        guard !lock.withLock({ recordingActive }) else { return }
        lock.withLock {
            sportActive = enabled
            if !enabled {
                sportExposureOpen = false
                sportFreezePending = false
                sportExposureFrames.removeAll(keepingCapacity: false)
                sportExposureGyroSum = (0, 0, 0)
                sportExposureGyroCount = 0
                sportGyroRate = (0, 0, 0)
            }
        }
        DispatchQueue.main.async {
            if self.sportMode != enabled { self.sportMode = enabled }
            if !enabled && self.sportCapturing { self.sportCapturing = false }
        }
        if enabled {
            startUnifiedGyroUpdatesIfNeeded(preferSportRate: true)
        } else {
            // System A metering & burst sharpness selection require uninterrupted 60 Hz gyro telemetry.
            queue.async {
                guard let d = self.input?.device else { return }
                self.resetSportExposureLimit(on: d)
            }
        }
    }

    /// Computes an adaptive fast freeze shutter cap (`1/400s .. 1/1000s`, or `1/500s` with Flash ON)
    /// directly from live metered EV so moving runners, limbs, and hair freeze razor-sharp without
    /// ever dropping into motion-blurring shutter speeds.
    private func sportFreezeTargetDuration(for device: AVCaptureDevice, flash: Bool) -> CMTime {
        let minD = device.activeFormat.minExposureDuration
        let maxD = device.activeFormat.maxExposureDuration
        let desiredSeconds: Double
        if flash {
            // iPhone TrueTone LED is a continuous pulse, not a 1/10,000s xenon strobe —
            // 1/500s freezes limbs/hair sharp while naturally darkening ambient background -2..-3 EV.
            desiredSeconds = 1.0 / 500.0
        } else {
            let curDur = max(device.exposureDuration.seconds, 1.0 / 8000.0)
            let curISO = Double(max(device.iso, 25.0))
            let maxISO = Double(max(device.activeFormat.maxISO, 1600.0))
            // Allow ISO up to min(maxISO, 3200) + 0.72 EV moody track headroom; clamp strictly [1/1000s, 1/400s].
            let isoBudget = min(maxISO, 3200.0) * 1.65
            let needed = curDur * (curISO / max(isoBudget, 100.0))
            desiredSeconds = min(1.0 / 400.0, max(1.0 / 1000.0, needed))
        }
        let desired = CMTime(seconds: desiredSeconds, preferredTimescale: 100_000)
        if minD.isNumeric && maxD.isNumeric && CMTimeCompare(minD, maxD) <= 0 {
            return CMTimeMinimum(CMTimeMaximum(desired, minD), maxD)
        }
        return desired
    }

    private func setSportFreezeExposureLimit(on device: AVCaptureDevice, target: CMTime) {
        let minD = device.activeFormat.minExposureDuration
        let maxD = device.activeFormat.maxExposureDuration
        guard minD.isNumeric, maxD.isNumeric, CMTimeCompare(minD, maxD) <= 0 else { return }
        let safeTarget = CMTimeMinimum(CMTimeMaximum(target, minD), maxD)
        guard (try? device.lockForConfiguration()) != nil else { return }
        defer { device.unlockForConfiguration() }
        device.activeMaxExposureDuration = safeTarget
    }

    private func resetSportExposureLimit(on device: AVCaptureDevice) {
        let (focal, crop, nightStack) = lock.withLock { (lockedFrontActive ? 24.0 : lockedFocalMM, _crop, lockedNightStackEnabled) }
        let tag = DefinitiveCaptureEngine.constituentTag(for: device)
        meteringEngine.resetForLensChange()
        meteringEngine.restoreAfterBurst(device: device, lens: tag)
        let telemetry = meteringEngine.makeLiveHUDTelemetry(
            for: device,
            constituent: tag,
            focalMM: focal,
            lensTag: tag.rawValue,
            cropFactor: crop,
            isNightStackEnabled: nightStack,
            isProRAWFallback: proRAWActive
        )
        lock.withLock {
            _bias = 0.0
            lastSystemABurstFrames = telemetry.burstFrames
        }
        publishSystemATelemetry(telemetry, force: true)
    }

    /// Runs a single unified 60 Hz CoreMotion gyro stream feeding `meteringEngine`, `captureEngineV9`, and Sport Mode.
    private func startUnifiedGyroUpdatesIfNeeded(preferSportRate: Bool) {
        let targetInterval: TimeInterval = 1.0 / 60.0
        guard sportMotionManager.isGyroAvailable else { return }
        if sportMotionManager.isGyroActive {
            if sportMotionManager.gyroUpdateInterval > targetInterval + 1e-4 {
                sportMotionManager.gyroUpdateInterval = targetInterval
            }
            return
        }
        sportMotionManager.gyroUpdateInterval = targetInterval
        sportMotionManager.startGyroUpdates(to: sportGyroQueue) { [weak self] data, _ in
            guard let self, let r = data?.rotationRate else { return }
            let now = ProcessInfo.processInfo.systemUptime
            self.meteringEngine.ingestGyro(rx: r.x, ry: r.y, rz: r.z, timestamp: now)
            self.captureEngineV9.ingestGyro(rx: r.x, ry: r.y, rz: r.z, now: now)
            self.lock.withLock {
                self.sportGyroRate = (r.x, r.y, r.z)
                if self.sportExposureOpen {
                    self.sportExposureGyroSum.x += r.x
                    self.sportExposureGyroSum.y += r.y
                    self.sportExposureGyroSum.z += r.z
                    self.sportExposureGyroCount += 1
                }
            }
        }
    }

    /// Start live-graded V2 video recording (HEVC Display P3 + AAC audio) with current Look, zoom, and orientation.
    func startRecording(orientation: OrientationMonitor.DeviceOrientation = .portrait) {
        guard !lock.withLock({ recordingActive || sportActive }) else { return }
        let beginOnQueue: (Bool) -> Void = { [weak self] micOK in
            guard let self else { return }
            self.queue.async {
                guard self.session.isRunning else { return }
                if micOK && !self.audioAttached {
                    self.attachAudioIfPossible()
                }
                do {
                    try self.recorder.start(orientation: orientation, includeAudio: self.audioAttached)
                    self.lock.withLock { self.recordingActive = true }
                    let started = ProcessInfo.processInfo.systemUptime
                    DispatchQueue.main.async {
                        self.recordingStartedAt = started
                        self.recordingDuration = 0
                        self.isRecording = true
                        self.recordingTimer?.invalidate()
                        self.recordingTimer = Timer.scheduledTimer(withTimeInterval: 0.2, repeats: true) { [weak self] _ in
                            guard let self, self.isRecording else { return }
                            self.recordingDuration = max(0, ProcessInfo.processInfo.systemUptime - self.recordingStartedAt)
                        }
                    }
                } catch {
                    self.fail("Couldn't start video recording: \(error.localizedDescription)")
                }
            }
        }
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            beginOnQueue(true)
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .audio) { granted in beginOnQueue(granted) }
        default:
            beginOnQueue(false)
        }
    }

    /// Stop live-graded video recording and persist the `.mov` + poster thumbnail into the gallery.
    func stopRecording() {
        guard lock.withLock({ recordingActive }) else { return }
        let activeFilter = lock.withLock {
            recordingActive = false
            return _filter
        }
        DispatchQueue.main.async {
            self.recordingTimer?.invalidate()
            self.recordingTimer = nil
            self.isRecording = false
            self.recordingDuration = 0
        }
        recorder.stop { [weak self] result in
            guard let self, let result, let onVideoCapture = self.onVideoCapture else { return }
            Task { await onVideoCapture(result, activeFilter) }
        }
    }

    private func attachAudioIfPossible() {
        guard !audioAttached,
              let mic = AVCaptureDevice.default(for: .audio),
              let audioIn = try? AVCaptureDeviceInput(device: mic) else { return }
        session.beginConfiguration()
        if session.canAddInput(audioIn), session.canAddOutput(audioOutput) {
            session.addInput(audioIn)
            audioOutput.setSampleBufferDelegate(self, queue: audioQueue)
            session.addOutput(audioOutput)
            audioAttached = true
        }
        session.commitConfiguration()
    }

    private func resolveSnapIDLocked(_ snapID: Int64) -> Int64 {
        earlySnapRedirect[snapID] ?? snapID
    }

    private func storeShutterPreview(snapID: Int64, image cg: CGImage) {
        lock.withLock {
            let resolvedID = resolveSnapIDLocked(snapID)
            if let burst = multiBatchIDMap[resolvedID] ?? multiBatchIDMap[snapID] {
                burst.preview = cg
            } else if pending[resolvedID] != nil || provisionalStates[resolvedID] != nil {
                shutterPreviews[resolvedID] = cg
            }
        }
    }

    private func storeDiagnosticFrame(snapID: Int64, frame diagnostic: Diagnostics.Frame) {
        lock.withLock {
            let resolvedID = resolveSnapIDLocked(snapID)
            if let burst = multiBatchIDMap[resolvedID] ?? multiBatchIDMap[snapID] {
                burst.diagnosticFrame = diagnostic
            } else if pending[resolvedID] != nil || provisionalStates[resolvedID] != nil {
                diagnosticFrames[resolvedID] = diagnostic
            }
        }
    }

    /// Fast `< 8 ms` lightweight CI thumbnail directly from the cached `CVPixelBuffer` (zero GPU viewfinder contention).
    private static func fastFallbackSnapshot(
        from pb: CVPixelBuffer,
        crop: Double,
        orientation: OrientationMonitor.DeviceOrientation,
        maxSide: Int = 1024
    ) -> CGImage? {
        var img = CIImage(cvPixelBuffer: pb)
        if img.extent.width > img.extent.height {
            img = img.oriented(.right)
            img = img.transformed(by: CGAffineTransform(translationX: -img.extent.minX, y: -img.extent.minY))
        }
        let snapCrop = max(1.0, crop)
        if snapCrop > 1.001 {
            let e = img.extent, w = e.width / snapCrop, h = e.height / snapCrop
            img = img.cropped(to: CGRect(x: e.midX - w / 2, y: e.midY - h / 2, width: w, height: h))
                .transformed(by: CGAffineTransform(translationX: -(e.midX - w / 2), y: -(e.midY - h / 2)))
        }
        switch orientation {
        case .landscapeLeft:      img = img.oriented(.left)
        case .landscapeRight:     img = img.oriented(.right)
        case .portraitUpsideDown: img = img.oriented(.down)
        case .portrait:           break
        }
        img = img.transformed(by: CGAffineTransform(translationX: -img.extent.minX, y: -img.extent.minY))
        let fitted = Look.fit(img, CGFloat(maxSide))
        return fastSnapContext.createCGImage(fitted, from: fitted.extent, format: .RGBA8, colorSpace: Look.outputSpace)
    }

    /// Instant non-blocking viewfinder snapshot at `t = 0 ms` directly from `cachedSnapshot.buffer`
    /// plus a `< 1 ms` CPU `<= 320px` square corner thumb (zero viewfinder ring buffer or GPU contention).
    private func captureInstantAndPublishDefinitiveSnapshot(
        snapID: Int64,
        expectedGeneration: Int,
        cachedSnapshot: LatestPreviewFrame?,
        orientation: OrientationMonitor.DeviceOrientation,
        crop: Double,
        filter: String,
        exposureEV: Double,
        bias: Double,
        padTone: Float,
        padColor: Float
    ) {
        let v9Look = DefinitiveLookID.resolve(filter) ?? .captureDefaultLook
        let snapCrop = max(1.0, crop)
        let snapEV = exposureEV - bias
        _ = (expectedGeneration, padTone, padColor)

        let finishWithCG: (CGImage) -> Void = { [weak self] cg in
            guard let self else { return }
            let cornerThumb = Library.makeCornerThumbCGImage(from: cg, side: 320)
            self.storeShutterPreview(snapID: snapID, image: cg)
            self.publishProvisionalSnapshotIfNeeded(snapID: snapID, image: cg, cornerThumb: cornerThumb)

            if Diagnostics.enabled, let cached = cachedSnapshot {
                self.dispatchDiagnosticSnapshot(
                    snapID: snapID,
                    pixelBuffer: cached.buffer,
                    gradedCG: cg,
                    pts: cached.pts,
                    uptime: cached.uptime,
                    generation: cached.generation,
                    liveEV100: cached.liveEV100,
                    look: v9Look,
                    snapCrop: snapCrop,
                    snapEV: snapEV
                )
            }
        }

        previewSnapQueue.async { [weak self] in
            guard let self else { return }
            if let cached = cachedSnapshot,
               let fastCG = Self.fastFallbackSnapshot(
                   from: cached.buffer,
                   crop: snapCrop,
                   orientation: orientation,
                   maxSide: 1024
               ) {
                finishWithCG(fastCG)
            } else {
                Self.log.warning("provisional snapshot missed cached CVPixelBuffer (snapID=\(snapID), hasCached=\(cachedSnapshot != nil))")
                self.lock.withLock {
                    let resolvedID = self.resolveSnapIDLocked(snapID)
                    if let st = self.provisionalStates[resolvedID] ?? self.provisionalStates[snapID],
                       !st.completed, !st.inserted {
                        st.snapshotDispatched = false
                        self.pendingSnapRequest = (resolvedID, orientation, snapCrop)
                    }
                }
            }
        }
    }

    private func dispatchDiagnosticSnapshot(
        snapID: Int64,
        pixelBuffer pb: CVPixelBuffer,
        gradedCG: CGImage,
        pts: Double,
        uptime: TimeInterval,
        generation: Int,
        liveEV100: Float,
        look v9Look: DefinitiveLookID,
        snapCrop: Double,
        snapEV: Double
    ) {
        diagnosticSnapQueue.async { [weak self] in
            guard let self else { return }
            var ungradedCI = CIImage(cvPixelBuffer: pb)
            if ungradedCI.extent.width > ungradedCI.extent.height {
                ungradedCI = ungradedCI.oriented(.right)
                ungradedCI = ungradedCI.transformed(by: CGAffineTransform(translationX: -ungradedCI.extent.minX, y: -ungradedCI.extent.minY))
            }
            if snapCrop > 1.001 {
                let e = ungradedCI.extent, w = e.width / snapCrop, h = e.height / snapCrop
                ungradedCI = ungradedCI.cropped(to: CGRect(x: e.midX - w / 2, y: e.midY - h / 2, width: w, height: h))
                    .transformed(by: CGAffineTransform(translationX: -(e.midX - w / 2), y: -(e.midY - h / 2)))
            }
            let snapSmall = Look.fit(ungradedCI, 1440)
            if let ungradedCG = Self.snapContext.createCGImage(snapSmall, from: snapSmall.extent, format: .RGBA8, colorSpace: Look.outputSpace) {
                let diagnostic = Diagnostics.Frame(
                    ungraded: ungradedCG, graded: gradedCG, buffer: pb, preLook: snapSmall,
                    pts: pts, uptime: uptime, generation: generation,
                    info: [
                        "engine": DefinitiveEngine.version,
                        "filter": v9Look.rawValue,
                        "renderEV": snapEV,
                        "physicalEV100": liveEV100,
                        "crop": snapCrop,
                        "input": VideoColorEncodingV9.provenance(pb),
                    ]
                )
                self.storeDiagnosticFrame(snapID: snapID, frame: diagnostic)
            }
        }
    }

    private func renderAndPublishDefinitiveSnapshot(
        snapID: Int64,
        pixelBuffer pb: CVPixelBuffer,
        pts: Double,
        uptime: TimeInterval,
        generation: Int,
        liveEV100: Float,
        orientation: OrientationMonitor.DeviceOrientation,
        crop: Double,
        filter: String,
        exposureEV: Double,
        bias: Double,
        padTone: Float,
        padColor: Float
    ) {
        let v9Look = DefinitiveLookID.resolve(filter) ?? .captureDefaultLook
        let snapCrop = max(1.0, crop)
        let snapEV = exposureEV - bias
        _ = (padTone, padColor)
        previewSnapQueue.async { [weak self] in
            guard let self else { return }
            guard let cg = Self.fastFallbackSnapshot(
                from: pb,
                crop: snapCrop,
                orientation: orientation,
                maxSide: 1024
            ) else {
                Self.log.warning("fallback fastFallbackSnapshot returned nil (snapID=\(snapID))")
                return
            }
            let cornerThumb = Library.makeCornerThumbCGImage(from: cg, side: 320)
            self.storeShutterPreview(snapID: snapID, image: cg)
            // Immediately insert provisional shot into Library (< 10ms) BEFORE optional diagnostics!
            self.publishProvisionalSnapshotIfNeeded(snapID: snapID, image: cg, cornerThumb: cornerThumb)

            if Diagnostics.enabled {
                self.dispatchDiagnosticSnapshot(
                    snapID: snapID,
                    pixelBuffer: pb,
                    gradedCG: cg,
                    pts: pts,
                    uptime: uptime,
                    generation: generation,
                    liveEV100: liveEV100,
                    look: v9Look,
                    snapCrop: snapCrop,
                    snapEV: snapEV
                )
            }
        }
    }

    private func publishProvisionalSnapshotIfNeeded(snapID: Int64, image: CGImage, cornerThumb: CGImage? = nil) {
        let payload: (shotID: String, shot: Shot, elapsedMs: Double, telemetry: CaptureLatencyTelemetry?)? = lock.withLock {
            let resolvedID = resolveSnapIDLocked(snapID)
            guard let state = provisionalStates[resolvedID] ?? provisionalStates[snapID],
                  !state.completed, !state.inserted else { return nil }
            state.inserted = true
            let now = ProcessInfo.processInfo.systemUptime
            let shot = Shot(
                ext: state.rawExt,
                crop: state.crop,
                filter: state.filter,
                exposure: state.exposure,
                captureID: resolvedID,
                delivered: now,
                preview: image,
                vfAnchor: nil,
                focusPoint: state.focusPoint,
                padTone: state.padTone,
                padColor: state.padColor,
                latencyTelemetry: state.telemetry
            )
            return (state.shotID, shot, (now - state.pressed) * 1000.0, state.telemetry)
        }
        guard let payload else { return }
        let resolvedCornerThumb = cornerThumb ?? Library.makeCornerThumbCGImage(from: image, side: 320)
        Self.log.info("provisional shot \(payload.shotID, privacy: .public) ready in \(String(format: "%.0f", payload.elapsedMs)) ms")
        DispatchQueue.main.async { [weak self] in
            MainActor.assumeIsolated {
                self?.onProvisionalCapture?(payload.shotID, image, resolvedCornerThumb, payload.shot)
                payload.telemetry?.recordThumbPublished()
            }
        }
    }

    private func consumeProvisionalForDelivery(primaryKey: Int64?, fallbackKey: Int64? = nil) -> String? {
        lock.withLock {
            var state: ProvisionalCaptureState? = nil
            if let k = primaryKey {
                let redirected = earlySnapRedirect.removeValue(forKey: k)
                if let s = provisionalStates.removeValue(forKey: k) {
                    state = s
                } else if let rk = redirected, let s = provisionalStates.removeValue(forKey: rk) {
                    state = s
                }
            }
            if let fk = fallbackKey, fk != primaryKey {
                let redirected = earlySnapRedirect.removeValue(forKey: fk)
                if let s = provisionalStates.removeValue(forKey: fk), state == nil {
                    state = s
                } else if let rk = redirected, let s = provisionalStates.removeValue(forKey: rk), state == nil {
                    state = s
                }
            }
            guard let state else { return nil }
            state.completed = true
            return state.inserted ? state.shotID : nil
        }
    }

    private func cancelProvisional(forKey key: Int64?, fallbackKey: Int64? = nil) {
        let cancelShotID: String? = lock.withLock {
            var state: ProvisionalCaptureState? = nil
            for candidate in [key, fallbackKey].compactMap({ $0 }) {
                if pendingSnapRequest?.id == candidate { pendingSnapRequest = nil }
                shutterPreviews.removeValue(forKey: candidate)
                diagnosticFrames.removeValue(forKey: candidate)
                if let s = provisionalStates.removeValue(forKey: candidate), state == nil {
                    state = s
                }
                if let redirected = earlySnapRedirect.removeValue(forKey: candidate) {
                    if pendingSnapRequest?.id == redirected { pendingSnapRequest = nil }
                    shutterPreviews.removeValue(forKey: redirected)
                    diagnosticFrames.removeValue(forKey: redirected)
                    if let s = provisionalStates.removeValue(forKey: redirected), state == nil {
                        state = s
                    }
                }
            }
            guard let state else { return nil }
            state.completed = true
            return state.inserted ? state.shotID : nil
        }
        if let cancelShotID {
            DispatchQueue.main.async { [weak self] in
                MainActor.assumeIsolated {
                    self?.onCancelProvisionalCapture?(cancelShotID)
                }
            }
        }
    }

    /// Capture a still photo, tagging hardware rotation from physical device orientation so landscape photos save horizontally.
    func capture(flash: Bool = false, orientation: OrientationMonitor.DeviceOrientation = .portrait) {
        let pressed = ProcessInfo.processInfo.systemUptime
        let telemetry = CaptureLatencyTelemetry(tTap: pressed)
        let cachedFrame = DefinitiveEngine.isActive ? latestPreviewLock.withLock { $0 } : nil
        let zoomSnap: (renderedCrop: Double, targetFocalMM: Double, desiredLens: PhysicalLens, switchPending: Bool) = zoomBridgeLock.withLock { st in
            let pending = !st.isFrontActive && !st.usesVirtualRear
                && (st.desiredLens != st.activeHardwareLens || st.isSwitchInFlight)
            return (max(1.0, st.lastRenderedCrop), st.targetFocalMM, st.desiredLens, pending)
        }
        let switchPending = zoomSnap.switchPending
        let liveRenderedCrop: Double = switchPending
            ? max(1.0, FocalBuckets.intraLensCrop(for: zoomSnap.targetFocalMM, on: zoomSnap.desiredLens, teleMM: teleActualFocalMM))
            : zoomSnap.renderedCrop
        let currentReadiness = readiness.captureReadiness
        struct CapturePreArm {
            let filter: String
            let exposure: Double
            let bias: Double
            let padTone: Float
            let padColor: Float
            let isSport: Bool
            let preArmedSnapID: Int64?
            let preArmedCrop: Double
            let shutterPrePulsed: Bool
            let generation: Int
            let cachedSnapshot: LatestPreviewFrame?
        }
        let preArm: CapturePreArm = lock.withLock {
            lockedCaptureReadiness = currentReadiness
            let f = _filter
            let e = _exposure
            let b = Double(_bias)
            let pt = _padTone
            let pc = _padColor
            let sp = sportActive
            let gen = generation
            guard !sp, currentReadiness == .ready, !captureBusy(), !sportExposureOpen, !sportFreezePending, session.isRunning else {
                return CapturePreArm(
                    filter: f, exposure: e, bias: b, padTone: pt, padColor: pc,
                    isSport: sp, preArmedSnapID: nil, preArmedCrop: 1.0,
                    shutterPrePulsed: false, generation: gen, cachedSnapshot: nil
                )
            }
            // Atomically reserve the capture pipeline so rapid back-to-back taps never race past captureBusy()
            // and trigger AVFoundation's "The photo couldn't be captured" rejection.
            captureReservationActive = true
            let snapCrop = _usesVirtualRear ? 1.0 : max(1.0, liveRenderedCrop)
            let isSystemABayer = DefinitiveEngine.isActive && !flash && !lockedFrontActive && _mode == .pureRAW && !_usesVirtualRear
            let provCrop = isSystemABayer ? 1.0 : snapCrop
            let focusPt: [Double]? = {
                guard let tap = lastFocusTap, tap.generation == gen, pressed - tap.time < 12 else { return nil }
                let x = Double(tap.point.x), y = Double(tap.point.y)
                switch orientation {
                case .portrait:           return [x, y]
                case .portraitUpsideDown: return [1 - x, 1 - y]
                case .landscapeLeft:      return [y, 1 - x]
                case .landscapeRight:     return [1 - y, x]
                }
            }()
            let token = nextEarlySnapID
            nextEarlySnapID -= 1
            let validCached: LatestPreviewFrame? = {
                guard DefinitiveEngine.isActive,
                      let c = cachedFrame,
                      c.generation == gen,
                      (pressed - c.uptime) < 1.5 else { return nil }
                return c
            }()
            let dispatchInstantNow = DefinitiveEngine.isActive && !switchPending
            let state = ProvisionalCaptureState(
                shotID: Library.makeProvisionalID(),
                filter: f,
                exposure: e,
                padTone: pt,
                padColor: pc,
                crop: provCrop,
                rawExt: "dng",
                focusPoint: focusPt,
                pressed: pressed,
                telemetry: telemetry,
                snapshotDispatched: dispatchInstantNow
            )
            provisionalStates[token] = state
            if !dispatchInstantNow && !switchPending {
                // Non-Definitive fallback: wait for next live viewfinder frame.
                pendingSnapRequest = (token, orientation, snapCrop)
            }
            return CapturePreArm(
                filter: f, exposure: e, bias: b, padTone: pt, padColor: pc,
                isSport: sp, preArmedSnapID: token, preArmedCrop: snapCrop,
                shutterPrePulsed: true, generation: gen, cachedSnapshot: validCached
            )
        }
        // Gracefully ignore/coalesce rapid taps arriving while sensor/readiness is busy — zero error alert.
        if !preArm.isSport && preArm.preArmedSnapID == nil {
            return
        }
        // Instant 40ms Leica shutter-blink at t=0ms for accepted non-sport presses (willCapturePhotoFor skips double-blink).
        if preArm.shutterPrePulsed {
            if Thread.isMainThread {
                self.shutterCount += 1
            } else {
                DispatchQueue.main.async { self.shutterCount += 1 }
            }
            updateBusy()
        }
        // Hot path at t=0ms (BEFORE session queue / AF / lockForBurst):
        // 1-pass <2ms GPU downsample + UV rotation straight from the already-graded viewfinder ring buffer
        // (skipped when a physical lens switch is pending so we never snapshot the outgoing sensor!).
        if DefinitiveEngine.isActive && !switchPending, let snapID = preArm.preArmedSnapID {
            captureInstantAndPublishDefinitiveSnapshot(
                snapID: snapID,
                expectedGeneration: preArm.generation,
                cachedSnapshot: preArm.cachedSnapshot,
                orientation: orientation,
                crop: preArm.preArmedCrop,
                filter: preArm.filter,
                exposureEV: preArm.exposure,
                bias: preArm.bias,
                padTone: preArm.padTone,
                padColor: preArm.padColor
            )
        }
        let filter = preArm.filter
        let exposure = preArm.exposure
        let padTone = preArm.padTone
        let padColor = preArm.padColor
        let isSport = preArm.isSport
        let preArmedSnapID = preArm.preArmedSnapID
        let preArmedCrop = preArm.preArmedCrop
        let shutterPrePulsed = preArm.shutterPrePulsed
        queue.async {
            let switchedDevice = self.commitPendingLensSwitchIfNeeded()
            if !isSport, switchPending, let preArmed = preArmedSnapID, let postStop = self.active {
                let postSwitchCrop = self.usesVirtualRear ? 1.0 : postStop.crop
                self.lock.withLock {
                    if let st = self.provisionalStates[preArmed], !st.completed, !st.snapshotDispatched, !st.inserted {
                        self.pendingSnapRequest = (preArmed, orientation, postSwitchCrop)
                    }
                }
            }
            let executeCaptureOnQueue: () -> Void = {
                guard let stop = self.active, self.session.isRunning else {
                    if !isSport { self.releaseCaptureReservation() }
                    self.cancelProvisional(forKey: preArmedSnapID)
                    return
                }
                let readyNow = self.readiness.captureReadiness
                let isBusyNow: Bool = self.lock.withLock {
                    self.lockedCaptureReadiness = readyNow
                    return self.captureBusy(ignoringReservation: !isSport) || self.sportExposureOpen || self.sportFreezePending
                }
                guard (isSport || readyNow == .ready),
                      !isBusyNow,
                      !self.wants48(stop) || self.lock.withLock({ self.pending.isEmpty && self.writing.isEmpty }) else {
                    if !isSport { self.releaseCaptureReservation() }
                    self.cancelProvisional(forKey: preArmedSnapID)
                    return
                }
                if let free = Self.freeSpaceMB(), free < 300 {
                    if !isSport { self.releaseCaptureReservation() }
                    self.cancelProvisional(forKey: preArmedSnapID)
                    return self.fail("Storage is almost full (\(free) MB free). Free some space to keep shooting.")
                }
                if isSport {
                    self.cancelProvisional(forKey: preArmedSnapID)
                    self.startSportExposure(stop, flash: flash, orientation: orientation, pressed: pressed, filter: filter, exposure: exposure, padTone: padTone, padColor: padColor)
                } else {
                    let snapCrop = self.usesVirtualRear ? 1.0 : stop.crop
                    let earlySnapID: Int64?
                    if let preArmed = preArmedSnapID {
                        if switchPending || abs(snapCrop - preArmedCrop) > 0.02 {
                            self.lock.withLock {
                                if let st = self.provisionalStates[preArmed], !st.completed, !st.snapshotDispatched, !st.inserted {
                                    self.pendingSnapRequest = (preArmed, orientation, snapCrop)
                                }
                            }
                        }
                        earlySnapID = preArmed
                    } else {
                        earlySnapID = self.lock.withLock {
                            let token = self.nextEarlySnapID
                            self.nextEarlySnapID -= 1
                            let isSystemABayer = DefinitiveEngine.isActive && !flash && !stop.isFront && self._mode == .pureRAW && !self.usesVirtualRear
                            let state = ProvisionalCaptureState(
                                shotID: Library.makeProvisionalID(),
                                filter: filter,
                                exposure: exposure,
                                padTone: padTone,
                                padColor: padColor,
                                crop: isSystemABayer ? 1.0 : snapCrop,
                                rawExt: "dng",
                                focusPoint: nil,
                                pressed: pressed,
                                telemetry: telemetry
                            )
                            self.provisionalStates[token] = state
                            self.pendingSnapRequest = (token, orientation, snapCrop)
                            return token
                        }
                    }

                    if let dev = self.input?.device, dev.isAdjustingFocus {
                        // Ultra-Wide (220ms) and Telephoto 100mm (180ms) need extra AF settle time to prevent mid-sweep blur;
                        // Main/Front stay crisp at <= 80ms.
                        let afBudgetSec: TimeInterval
                        switch dev.deviceType {
                        case .builtInUltraWideCamera:
                            afBudgetSec = 0.220
                        case .builtInTelephotoCamera:
                            afBudgetSec = 0.180
                        default:
                            afBudgetSec = 0.080
                        }
                        self.lock.withLock { self.afWaitInFlight = true }
                        self.waitForAFStabilization(device: dev, deadline: pressed + afBudgetSec, pollInterval: 0.010) { afWaitMs in
                            self.lock.withLock { self.afWaitInFlight = false }
                            telemetry.recordAF(ms: afWaitMs)
                            guard self.session.isRunning else {
                                self.releaseCaptureReservation()
                                self.cancelProvisional(forKey: earlySnapID)
                                return
                            }
                            let settledStop = (self.active?.device === dev) ? (self.active ?? stop) : stop
                            if afWaitMs > 30.0, let earlyID = earlySnapID {
                                let refreshedCrop = self.usesVirtualRear ? 1.0 : settledStop.crop
                                self.lock.withLock {
                                    if let st = self.provisionalStates[earlyID], !st.completed, !st.snapshotDispatched, !st.inserted {
                                        self.pendingSnapRequest = (earlyID, orientation, refreshedCrop)
                                    }
                                }
                            }
                            self.shoot(settledStop, flash: flash, orientation: orientation, pressed: pressed, filter: filter, exposure: exposure,
                                       padTone: padTone, padColor: padColor,
                                       isAdjustingFocusAtPress: true, afWaitMs: afWaitMs, earlySnapID: earlySnapID,
                                       shutterPrePulsed: shutterPrePulsed, telemetry: telemetry)
                        }
                    } else {
                        telemetry.recordAF(ms: 0.0)
                        self.shoot(stop, flash: flash, orientation: orientation, pressed: pressed, filter: filter, exposure: exposure,
                                   padTone: padTone, padColor: padColor,
                                   isAdjustingFocusAtPress: false, afWaitMs: 0.0, earlySnapID: earlySnapID,
                                   shutterPrePulsed: shutterPrePulsed, telemetry: telemetry)
                    }
                }
            }

            if switchedDevice && !isSport {
                // Never fire capturePhoto at 0ms on a just-switched cold sensor: wait up to 120ms for readiness == .ready.
                self.waitForCaptureReadiness(deadline: ProcessInfo.processInfo.systemUptime + 0.120, completion: executeCaptureOnQueue)
            } else {
                executeCaptureOnQueue()
            }
        }
    }

    private func waitForCaptureReadiness(deadline: TimeInterval, pollInterval: TimeInterval = 0.015, completion: @escaping () -> Void) {
        if readiness.captureReadiness == .ready || ProcessInfo.processInfo.systemUptime >= deadline || !session.isRunning {
            completion()
            return
        }
        queue.asyncAfter(deadline: .now() + pollInterval) { [weak self] in
            guard let self else { return }
            self.waitForCaptureReadiness(deadline: deadline, pollInterval: pollInterval, completion: completion)
        }
    }

    private func releaseCaptureReservation() {
        lock.withLock { captureReservationActive = false }
        updateBusy()
    }

    /// Two-Phase Real Optical Sport Capture:
    ///   Phase 1 (`0.00s → 0.40s`): Full 360°-shutter continuous exposure window (Flash OFF) recording 12–22
    ///           real sequential frames with ZERO blind gaps so stadium lights draw smooth continuous ribbons.
    ///   Phase 2 (`t = 0.40s`): Snaps `activeMaxExposureDuration` to an adaptive fast action-freeze shutter
    ///           (`1/400s–1/1000s`, or `1/500s` with Flash ON), waits cleanly for hardware AE convergence +
    ///           ZSL buffer flush, then fires a single-exposure `.speed` 12MP rear-curtain freeze burst
    ///           (3 rapid frames when Flash OFF for lucky-frame sharpest-subject selection; 1 crisp flash frame
    ///           when Flash ON) before immediately restoring normal viewfinder exposure!
    private func startSportExposure(_ stop: Stop, flash: Bool, orientation: OrientationMonitor.DeviceOrientation,
                                    pressed: TimeInterval, filter: String, exposure: Double,
                                    padTone: Float = 0, padColor: Float = 0) {
        let opened: Bool = lock.withLock {
            guard sportActive, !sportExposureOpen, !sportFreezePending else { return false }
            sportExposureOpen = true
            sportExposureFrames.removeAll(keepingCapacity: true)
            sportExposureGyroSum = (0, 0, 0)
            sportExposureGyroCount = 0
            return true
        }
        guard opened else { return }
        DispatchQueue.main.async { self.sportCapturing = true }

        queue.asyncAfter(deadline: .now() + Self.sportTrailDuration) { [weak self] in
            guard let self else { return }
            let captured: (frames: [CGImage], avgGyro: (x: Double, y: Double, z: Double))? = self.lock.withLock {
                guard self.sportExposureOpen else { return nil }
                self.sportExposureOpen = false
                self.sportFreezePending = true
                let frames = self.sportExposureFrames
                self.sportExposureFrames.removeAll(keepingCapacity: false)
                let cnt = Double(max(1, self.sportExposureGyroCount))
                let avg = self.sportExposureGyroCount > 0
                    ? (self.sportExposureGyroSum.x / cnt, self.sportExposureGyroSum.y / cnt, self.sportExposureGyroSum.z / cnt)
                    : self.sportGyroRate
                self.sportExposureGyroSum = (0, 0, 0)
                self.sportExposureGyroCount = 0
                return (frames, avg)
            }
            guard let captured, self.session.isRunning, let device = self.input?.device else {
                self.lock.withLock { self.sportFreezePending = false }
                DispatchQueue.main.async { self.sportCapturing = false }
                return
            }
            let targetShutter = self.sportFreezeTargetDuration(for: device, flash: flash)
            self.setSportFreezeExposureLimit(on: device, target: targetShutter)
            let settleDeadline = ProcessInfo.processInfo.systemUptime + 0.16
            self.waitForSportFreezeShutter(
                device: device,
                targetSeconds: targetShutter.seconds,
                deadline: settleDeadline,
                captured: captured,
                flash: flash,
                orientation: orientation,
                pressed: pressed,
                filter: filter,
                exposure: exposure,
                padTone: padTone,
                padColor: padColor
            )
        }
    }

    private func waitForSportFreezeShutter(
        device: AVCaptureDevice,
        targetSeconds: Double,
        deadline: TimeInterval,
        captured: (frames: [CGImage], avgGyro: (x: Double, y: Double, z: Double)),
        flash: Bool,
        orientation: OrientationMonitor.DeviceOrientation,
        pressed: TimeInterval,
        filter: String,
        exposure: Double,
        padTone: Float = 0,
        padColor: Float = 0
    ) {
        guard lock.withLock({ sportFreezePending }), session.isRunning else {
            resetSportExposureLimit(on: device)
            lock.withLock { sportFreezePending = false }
            DispatchQueue.main.async { self.sportCapturing = false }
            return
        }
        let now = ProcessInfo.processInfo.systemUptime
        let curDur = device.exposureDuration.seconds
        if curDur <= targetSeconds * 1.18 || now >= deadline {
            // Wait 1 extra ~40ms sensor frame so the hardware readout & ZSL ring buffer flush with the fast shutter.
            queue.asyncAfter(deadline: .now() + 0.040) { [weak self] in
                guard let self else { return }
                let stillPending = self.lock.withLock { () -> Bool in
                    let ok = self.sportFreezePending
                    self.sportFreezePending = false
                    return ok
                }
                DispatchQueue.main.async { self.sportCapturing = false }
                guard stillPending, self.session.isRunning, let currentStop = self.active else {
                    self.resetSportExposureLimit(on: device)
                    return
                }
                Self.log.info("sport freeze shutter settled: target=1/\(Int((1.0 / max(targetSeconds, 1e-5)).rounded()))s actual=1/\(Int((1.0 / max(device.exposureDuration.seconds, 1e-5)).rounded()))s ISO=\(Int(device.iso.rounded())) flash=\(flash)")
                let payload = self.makeSportMotionContext(
                    rawPortraitFrames: captured.frames,
                    avgRate: captured.avgGyro,
                    orientation: orientation,
                    flashUsed: flash
                )
                self.shootSportFreezeBurst(
                    currentStop,
                    device: device,
                    flash: flash,
                    orientation: orientation,
                    pressed: pressed,
                    filter: filter,
                    exposure: exposure,
                    padTone: padTone,
                    padColor: padColor,
                    payload: payload
                )
            }
        } else {
            queue.asyncAfter(deadline: .now() + 0.015) { [weak self] in
                self?.waitForSportFreezeShutter(
                    device: device,
                    targetSeconds: targetSeconds,
                    deadline: deadline,
                    captured: captured,
                    flash: flash,
                    orientation: orientation,
                    pressed: pressed,
                    filter: filter,
                    exposure: exposure,
                    padTone: padTone,
                    padColor: padColor
                )
            }
        }
    }

    private func shootSportFreezeBurst(
        _ stop: Stop,
        device: AVCaptureDevice,
        flash: Bool,
        orientation: OrientationMonitor.DeviceOrientation,
        pressed: TimeInterval,
        filter: String,
        exposure: Double,
        padTone: Float = 0,
        padColor: Float = 0,
        payload: SportEngine.MotionContext
    ) {
        let burstCount = flash ? 1 : Self.sportFreezeBurstCount
        let groupID: Int64 = lock.withLock {
            let gid = nextSportGroupID
            nextSportGroupID += 1
            sportHeroGroups[gid] = SportHeroGroup(expectedCount: burstCount, motion: payload)
            return gid
        }
        for idx in 0..<burstCount {
            let fire = { [weak self] in
                guard let self else { return }
                guard self.session.isRunning else {
                    self.finishSportGroupMember(groupID: groupID, photoID: -Int64(idx + 1), data: nil, shot: nil)
                    return
                }
                self.shoot(
                    stop,
                    flash: flash,
                    orientation: orientation,
                    pressed: pressed,
                    filter: filter,
                    exposure: exposure,
                    padTone: padTone,
                    padColor: padColor,
                    sportGroupID: groupID,
                    isSportPrimary: idx == 0
                )
                if idx == burstCount - 1 {
                    // Restore normal viewfinder exposure limit shortly after the final freeze frame triggers.
                    self.queue.asyncAfter(deadline: .now() + 0.08) { [weak self] in
                        guard let self, !self.lock.withLock({ self.sportFreezePending }) else { return }
                        self.resetSportExposureLimit(on: device)
                    }
                }
            }
            if idx == 0 {
                fire()
            } else {
                queue.asyncAfter(deadline: .now() + Self.sportFreezeBurstSpacing * Double(idx), execute: fire)
            }
        }
    }

    func focus(at point: CGPoint) {
        let now = ProcessInfo.processInfo.systemUptime
        queue.async {
            // Never interrupt locked exposure/focus while a multi-batch Bayer RAW burst is actively capturing.
            guard !self.lock.withLock({ self.isCapturingMultiBatchBurst }) else { return }
            guard let d = self.input?.device, (try? d.lockForConfiguration()) != nil else { return }
            let isFront = d.position == .front
            // Convert landscape sensor coordinates back to upright portrait top-left [x, y] for optical focus tracking.
            let nx = min(max(Double(isFront ? point.y : (1.0 - point.y)), 0.0), 1.0)
            let ny = min(max(Double(point.x), 0.0), 1.0)
            let liveCrop = self.zoomBridgeLock.withLock { max(1.0, $0.lastRenderedCrop) }
            let k = self.lock.withLock {
                self.lastFocusTap = (CGPoint(x: nx, y: ny), now, self.generation)
                return max(1.0, liveCrop)
            }
            if DefinitiveEngine.isActive {
                self.captureEngineV9.recordFocusTap(now: now)
            }
            let rawX = 0.5 + (point.x - 0.5) / k
            let rawY = 0.5 + (point.y - 0.5) / k
            let point = CGPoint(
                x: rawX.isFinite ? min(max(rawX, 0.0), 1.0) : 0.5,
                y: rawY.isFinite ? min(max(rawY, 0.0), 1.0) : 0.5
            )
            if d.isSmoothAutoFocusSupported {
                let wantSmoothAF = (d.deviceType == .builtInTelephotoCamera)
                if d.isSmoothAutoFocusEnabled != wantSmoothAF {
                    d.isSmoothAutoFocusEnabled = wantSmoothAF
                }
            }
            if !d.isSubjectAreaChangeMonitoringEnabled {
                d.isSubjectAreaChangeMonitoringEnabled = true
            }
            if d.deviceType == .builtInUltraWideCamera && d.isAutoFocusRangeRestrictionSupported {
                d.autoFocusRangeRestriction = Self.preferredAutoFocusRangeRestriction(for: d.deviceType)
            }
            if d.isFocusPointOfInterestSupported {
                d.focusPointOfInterest = point
                if d.isFocusModeSupported(.continuousAutoFocus) {
                    d.focusMode = .continuousAutoFocus
                } else if d.isFocusModeSupported(.autoFocus) {
                    d.focusMode = .autoFocus
                }
            }
            if d.isExposurePointOfInterestSupported {
                d.exposurePointOfInterest = point
                if d.isExposureModeSupported(.continuousAutoExposure) {
                    d.exposureMode = .continuousAutoExposure
                }
            }
            d.unlockForConfiguration()
        }
    }

    // MARK: - Private (camera queue)

    /// Clamps a requested `videoZoomFactor` strictly within the device's currently available zoom bounds
    /// (prevents `NSRangeException` on Center Stage front cameras or restricted virtual zoom windows).
    private func clampedVideoZoomFactor(_ desired: CGFloat, for device: AVCaptureDevice) -> CGFloat {
        let minZ = max(1.0, device.minAvailableVideoZoomFactor)
        let maxZ = max(minZ, min(device.maxAvailableVideoZoomFactor, device.activeFormat.videoMaxZoomFactor))
        let finite = desired.isFinite ? desired : minZ
        return min(max(finite, minZ), maxZ)
    }

    /// Safely applies `maxPhotoDimensions` onto `AVCapturePhotoSettings` ONLY if supported by the active format
    /// and within `output.maxPhotoDimensions` (prevents `NSInvalidArgumentException`).
    private func applySafeMaxPhotoDimensions(_ desired: CMVideoDimensions?, to settings: AVCapturePhotoSettings, device: AVCaptureDevice) {
        guard let d = desired else { return }
        let outMax = output.maxPhotoDimensions
        guard d.width > 0, d.height > 0,
              d.width <= outMax.width, d.height <= outMax.height,
              device.activeFormat.supportedMaxPhotoDimensions.contains(where: { $0.width == d.width && $0.height == d.height }) else {
            return
        }
        settings.maxPhotoDimensions = d
    }

    private func makeProcessedPhotoSettings() -> AVCapturePhotoSettings {
        if output.availablePhotoCodecTypes.contains(.hevc) {
            return AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.hevc])
        }
        return AVCapturePhotoSettings()
    }

    /// Strictly smooth, monotonic focal-to-zoom mapping across UltraWide -> Wide (24/28/35/48mm) -> Telephoto.
    /// Enforces exact hardware optical switchover floors (+0.006 epsilon) at 24mm (Main) and 100mm (Tele) so
    /// 24mm NEVER silently stays on the 13mm Ultra-Wide sensor and 100mm ALWAYS engages the 48MP Telephoto!
    private func virtualZoomFactor(forFocalMM mm: Double) -> CGFloat {
        guard let virtualRear else { return 1.0 }
        let cal = DefinitiveCaptureEngine.readCalibration(
            device: virtualRear,
            ultraWideFocalMM: ultraWideFocalMM,
            wideNativeFocalMM: Self.wideNativeFocalMM,
            teleNativeFocalMM: teleActualFocalMM,
            virtualWideFactor: virtualWideFactor,
            virtualTeleFactor: virtualTeleFactor
        )
        return CGFloat(NativeZoomMapper.videoZoomFactor(forFocalMM: mm, cal: cal))
    }

    private func makeVirtualStop(focalMM: Double, device: AVCaptureDevice) -> Stop {
        Stop(id: "focal@\(Int(focalMM.rounded()))mm", label: "\(Int(focalMM.rounded()))", focalMM: focalMM, device: device, crop: 1)
    }

    private func makePhysicalStop(forLens lens: PhysicalLens, focalMM rawMM: Double) -> Stop {
        let mm = clampedFocalMM(rawMM)
        let dev = device(for: lens) ?? wideDevice!
        let resolvedLens = physicalLens(for: dev)
        let crop = FocalBuckets.intraLensCrop(for: mm, on: resolvedLens, teleMM: teleActualFocalMM)
        return Stop(
            id: "focal@\(Int(mm.rounded()))mm",
            label: "\(Int(mm.rounded()))",
            focalMM: mm,
            device: dev,
            crop: crop
        )
    }

    private func makePhysicalStop(forFocalMM rawMM: Double) -> Stop {
        let mm = clampedFocalMM(rawMM)
        let lens = FocalBuckets.lens(
            for: mm,
            teleMM: teleActualFocalMM,
            hasUW: ultraWideDevice != nil,
            hasTele: teleDevice != nil
        )
        return makePhysicalStop(forLens: lens, focalMM: mm)
    }

    private func waitForAFStabilization(
        device: AVCaptureDevice,
        deadline: TimeInterval,
        pollInterval: TimeInterval = 0.010,
        completion: @escaping (Double) -> Void
    ) {
        let start = ProcessInfo.processInfo.systemUptime
        func poll() {
            let now = ProcessInfo.processInfo.systemUptime
            if !device.isAdjustingFocus || now >= deadline {
                completion((now - start) * 1000.0)
                return
            }
            let remaining = max(0.001, deadline - now)
            queue.asyncAfter(deadline: .now() + min(pollInterval, remaining)) { poll() }
        }
        poll()
    }

    private func shoot(_ stop: Stop, flash: Bool, orientation: OrientationMonitor.DeviceOrientation,
                       pressed: TimeInterval, filter: String, exposure: Double,
                       padTone: Float = 0, padColor: Float = 0,
                       sportGroupID: Int64? = nil, isSportPrimary: Bool = true,
                       isAdjustingFocusAtPress: Bool = false, afWaitMs: Double = 0.0,
                       earlySnapID: Int64? = nil, shutterPrePulsed: Bool = false,
                       telemetry: CaptureLatencyTelemetry? = nil) {
        if usesVirtualRear, let v = virtualRear, v.isRampingVideoZoom, (try? v.lockForConfiguration()) != nil {
            v.cancelVideoZoomRamp()
            v.videoZoomFactor = clampedVideoZoomFactor(virtualZoomFactor(forFocalMM: stop.focalMM), for: v)
            v.unlockForConfiguration()
        }
        let isSport = sportGroupID != nil
        let activeDev = input?.device ?? stop.device
        let swCrop = usesVirtualRear ? 1.0 : stop.crop

        // System A (BetterCam Definitive) Multi-Batch Manual-Exposure Bayer RAW Burst (4f single-batch or 8f dark-night max):
        // Runs on ALL 3 physical rear sensors (18mm rectilinear UW, 24/28/35/48mm Main, 100mm Tele) with videoZoomFactor == 1.0,
        // locked identical manual shutter/ISO/WB/focus across sequential batches, and DNG DefaultCropOrigin/Size crop.
        if DefinitiveEngine.isActive, !isSport, !flash, !stop.isFront, mode == .pureRAW, !usesVirtualRear,
           let bayerFmt = output.availableRawPhotoPixelFormatTypes.first(where: {
               !AVCapturePhotoOutput.isAppleProRAWPixelFormat($0) && AVCapturePhotoOutput.isBayerRAWPixelFormat($0)
           }) {
            startMultiBatchBayerBurst(
                stop: stop,
                device: activeDev,
                bayerFormat: bayerFmt,
                cropFactor: swCrop,
                orientation: orientation,
                pressed: pressed,
                filter: filter,
                exposure: exposure,
                padTone: padTone,
                padColor: padColor,
                afWaitMs: afWaitMs,
                earlySnapID: earlySnapID,
                shutterPrePulsed: shutterPrePulsed,
                telemetry: telemetry ?? CaptureLatencyTelemetry(tTap: pressed)
            )
            return
        }

        let size48: Bool
        var v9CaptureMeta: V9PendingCaptureMeta? = nil
        let settings: AVCapturePhotoSettings
        if !isSport {
            let cal = DefinitiveCaptureEngine.readCalibration(
                device: activeDev,
                ultraWideFocalMM: ultraWideFocalMM,
                wideNativeFocalMM: Self.wideNativeFocalMM,
                teleNativeFocalMM: teleActualFocalMM,
                virtualWideFactor: usesVirtualRear ? virtualWideFactor : 1.0,
                virtualTeleFactor: usesVirtualRear ? virtualTeleFactor : nil
            )
            let constituent = DefinitiveCaptureEngine.constituentTag(for: activeDev)
            let userIntent: UserCaptureIntent = (mode == .pureRAW) ? .pureBayerBurst : (mode == .proRAW48 ? .highRes48MP : .standardHandheld)
            let world = captureEngineV9.evaluateWorldState(
                requestedFocalMM: stop.focalMM,
                actualConstituent: constituent,
                videoZoomFactor: Double(activeDev.videoZoomFactor),
                softwareCrop: swCrop,
                is48MPReadout: dims48 != nil && mode == .proRAW48,
                calibration: cal,
                aperture: max(1.4, Double(activeDev.lensAperture)),
                exposureSec: max(1e-5, activeDev.exposureDuration.seconds),
                iso: max(25.0, activeDev.iso),
                focusModeRaw: activeDev.focusMode.rawValue,
                isAdjustingFocus: activeDev.isAdjustingFocus,
                lensPosition: activeDev.lensPosition,
                userIntent: userIntent
            )
            let rawFormats = output.availableRawPhotoPixelFormatTypes
            let hasProRAW = proRAWActive && rawFormats.contains(where: AVCapturePhotoOutput.isAppleProRAWPixelFormat)
            let hasBayer = rawFormats.contains(where: AVCapturePhotoOutput.isBayerRAWPixelFormat)
            let minD = activeDev.activeFormat.minExposureDuration.seconds
            let maxD = activeDev.activeFormat.maxExposureDuration.seconds
            let plan = CapturePolicyPlanner.planCapture(
                world: world,
                userIntent: userIntent,
                proRAWAvailable: hasProRAW,
                bayerRAWAvailable: hasBayer,
                has48MPDimensions: dims48 != nil,
                supportsCustomExposureOnDevice: activeDev.isExposureModeSupported(.custom),
                deviceMinExposureSec: (minD.isFinite && minD > 0) ? minD : 1.0 / 10000.0,
                deviceMaxExposureSec: (maxD.isFinite && maxD > 0) ? maxD : 1.0,
                deviceMinISO: activeDev.activeFormat.minISO,
                deviceMaxISO: activeDev.activeFormat.maxISO,
                currentDeviceISO: max(25.0, activeDev.iso),
                currentDeviceExposureSec: max(1e-5, activeDev.exposureDuration.seconds),
                thermal: ThermalCondition.current(),
                memoryFootprintMB: Look.footprintMB(),
                diagnosticsEnabled: Diagnostics.enabled
            )
            size48 = plan.use48MP
            settings = makeDefinitiveSettings(stop, plan: plan, flash: flash)
            // No SDR-to-RAW viewfinder freeze: clean linear RAWs are graded directly by System C (Pure-Metal v18 Grading Engine).
            v9CaptureMeta = V9PendingCaptureMeta(
                plan: plan, world: world, afWaitMs: afWaitMs,
                afSettledAtShutter: !activeDev.isAdjustingFocus
            )
            let modeLabel = plan.executionMode.rawValue
            Task { @MainActor in DefinitiveEngineStatus.shared.updateCaptureMode(modeLabel) }
        } else {
            size48 = false
            settings = makeSportSettings(stop)
        }
        let bayerBurstCount = (settings as? AVCapturePhotoBracketSettings)?.bracketedSettings.count ?? 1
        let expectsPaired = (!isSport && bayerBurstCount <= 1 && settings.rawPhotoPixelFormatType != 0 && settings.processedFileType != nil)
        if flash, bayerBurstCount <= 1, output.supportedFlashModes.contains(.on) { settings.flashMode = .on }

        if let conn = output.connection(with: .video) {
            let angle = orientation.captureRotationAngle(isFront: stop.isFront)
            if conn.isVideoRotationAngleSupported(angle) { conn.videoRotationAngle = angle }
            if conn.isVideoMirroringSupported { conn.automaticallyAdjustsVideoMirroring = false; conn.isVideoMirrored = stop.isFront }
        }
        let dimensions = settings.maxPhotoDimensions
        let request = "mode=\(isSport ? "SportSpeed12" : mode.rawValue) paired=\(expectsPaired) burst=\(bayerBurstCount) focal=\(Int(stop.focalMM.rounded()))mm requestedMax=\(dimensions.width)x\(dimensions.height) requestedFourCC=\(Self.fourCC(settings.rawPhotoPixelFormatType)) camera=\(stop.device.deviceType.rawValue)"
        let requested = ProcessInfo.processInfo.systemUptime
        let (curGen, focusPt): (Int, [Double]?) = lock.withLock {
            let g = generation
            guard !isSport, let tap = lastFocusTap, tap.generation == g, requested - tap.time < 12 else {
                return (g, nil)
            }
            // Match the rotation applied to the portrait viewfinder when saving the still.
            let x = Double(tap.point.x), y = Double(tap.point.y)
            switch orientation {
            case .portrait:           return (g, [x, y])
            case .portraitUpsideDown: return (g, [1 - x, 1 - y])
            case .landscapeLeft:      return (g, [y, 1 - x])
            case .landscapeRight:     return (g, [1 - y, x])
            }
        }
        let p = Pending(crop: swCrop, filter: filter, exposure: exposure, padTone: padTone, padColor: padColor, mode: mode, proRAW: settingsAreProRAW(settings),
                        size48: size48, label: "\(Int(stop.focalMM.rounded()))mm", orientation: orientation,
                        isSport: isSport, sportGroupID: sportGroupID, isSportGroupPrimary: isSportPrimary,
                        bayerBurstCount: bayerBurstCount, expectsPairedCompanion: expectsPaired,
                        focusPoint: focusPt, pressed: pressed, requested: requested, request: request, generation: curGen,
                        earlySnapID: earlySnapID)
        var request0 = p
        if Diagnostics.enabled, let d = input?.device {
            let wb = d.deviceWhiteBalanceGains
            let tt = d.temperatureAndTintValues(for: wb)
            let secNativeFactors = d.activeFormat.secondaryNativeResolutionZoomFactors.map { Double($0) }
            request0.device = ["exposureDuration": d.exposureDuration.seconds, "iso": d.iso, "targetBias": d.exposureTargetBias,
                               "targetOffset": d.exposureTargetOffset, "wbGains": [wb.redGain, wb.greenGain, wb.blueGain],
                               "wbTemperature": tt.temperature, "wbTint": tt.tint,
                               "lensPositionNormalized0to1": d.lensPosition,
                               "focusDistanceStatus": "unavailable_avfoundation_lensPosition_is_normalized_actuator_only",
                               "isAdjustingFocusAtPress": isAdjustingFocusAtPress,
                               "isAdjustingFocus": d.isAdjustingFocus,
                               "afWaitMs": afWaitMs,
                               "focusMode": d.focusMode.rawValue, "exposureMode": d.exposureMode.rawValue,
                               "activeMaxExposureDuration": d.activeMaxExposureDuration.isValid ? d.activeMaxExposureDuration.seconds : -1,
                               "liveGyroRadPerSec": meteringEngine.currentGyroRadPerSec(),
                               "secondaryNativeResolutionZoomFactors": secNativeFactors,
                               "activeEngine": DefinitiveEngine.version,
                               "device": d.deviceType.rawValue, "format": "\(d.activeFormat.formatDescription.dimensions)",
                               "primaryConstituent": Diagnostics.plain(d.activePrimaryConstituent?.deviceType.rawValue ?? d.deviceType.rawValue),
                               "activeColorSpace": d.activeColorSpace.rawValue,
                               "supportedColorSpaces": d.activeFormat.supportedColorSpaces.map(\.rawValue),
                               "requestUptime": requested]
        }
        let readyForShot = readiness.captureReadiness
        guard isSport || readyForShot == .ready else {
            if !isSport { releaseCaptureReservation() }
            cancelProvisional(forKey: earlySnapID)
            return
        }
        lock.withLock {
            if !isSport { captureReservationActive = false }
            lockedCaptureReadiness = readyForShot
            pending[settings.uniqueID] = request0
            if shutterPrePulsed {
                pulsedShutters.insert(settings.uniqueID)
            }
            if let v9CaptureMeta {
                v9PendingMeta[settings.uniqueID] = v9CaptureMeta
            }
            if expectsPaired {
                pairedBuffers[settings.uniqueID] = PairedCaptureBuffer()
            }
            if bayerBurstCount > 1 {
                bayerBurstGroups[settings.uniqueID] = BayerBurstGroup(expectedCount: bayerBurstCount)
            }
            if !isSport || isSportPrimary {
                if let earlyID = earlySnapID {
                    earlySnapRedirect[earlyID] = settings.uniqueID
                    if let provState = provisionalStates.removeValue(forKey: earlyID) {
                        provisionalStates[settings.uniqueID] = provState
                    }
                    if let readyPreview = shutterPreviews.removeValue(forKey: earlyID) {
                        shutterPreviews[settings.uniqueID] = readyPreview
                    }
                    if let readyDiag = diagnosticFrames.removeValue(forKey: earlyID) {
                        diagnosticFrames[settings.uniqueID] = readyDiag
                    }
                    if pendingSnapRequest?.id == earlyID {
                        pendingSnapRequest = (settings.uniqueID, orientation, swCrop)
                    }
                } else {
                    pendingSnapRequest = (settings.uniqueID, orientation, swCrop)
                }
            }
        }
        readiness.startTrackingCaptureRequest(using: settings)
        Self.log.info("capture \(settings.uniqueID) tap to request \((requested - pressed) * 1000) ms sport=\(isSport) paired=\(expectsPaired)")
        if let v9Meta = v9CaptureMeta {
            captureEngineV9.prepareExposureAndFire(device: activeDev, plan: v9Meta.plan, queue: queue) { [weak self] in
                guard let self else { return }
                self.output.capturePhoto(with: settings, delegate: self)
            }
        } else {
            output.capturePhoto(with: settings, delegate: self)
        }
        updateBusy()
    }

    /// Bracket OIS policy per iOS 26.5 SDK (`AVCaptureStillImageOutput.h:312`):
    ///   - Ultra-Wide: always `false` (no hardware OIS)
    ///   - Telephoto: always `true` (eliminates 100mm post-capture OIS recoil / defocus)
    ///   - Main / Front: `shutter > 1/30s` (avoids OIS centering stall on fast handheld shots)
    private static func shouldEnableBracketOISForCapture(
        shutterSec: Double,
        constituent: ConstituentTag
    ) -> Bool {
        guard shutterSec.isFinite && shutterSec > 0.0 else { return false }
        switch constituent {
        case .uw:
            return false
        case .tele:
            return true
        case .main, .front:
            return shutterSec > (1.0 / 30.0)
        }
    }

    /// Builds System A RAW-only capture settings (paired companion requested ONLY when Diagnostics.enabled).
    /// Promotes 6-frame `bayerBurst` at 1x static/handheld, falls back cleanly to stripped 12MP ProRAW,
    /// and enforces crash-safe `AVDepthData` delivery rules (NEVER enabled on `bayerBurst` or 48MP).
    private func makeDefinitiveSettings(_ stop: Stop, plan: CaptureExecutionPlan, flash: Bool) -> AVCapturePhotoSettings {
        let formats = output.availableRawPhotoPixelFormatTypes
        let bayer = formats.first { !AVCapturePhotoOutput.isAppleProRAWPixelFormat($0) && AVCapturePhotoOutput.isBayerRAWPixelFormat($0) }
        let proRAW = formats.first(where: AVCapturePhotoOutput.isAppleProRAWPixelFormat)

        let activeDev = input?.device ?? stop.device
        let videoConnScale = output.connection(with: .video)?.videoScaleAndCropFactor ?? 1.0
        // Apple AVFoundation Bayer RAW rule: device videoZoomFactor and connection videoScaleAndCropFactor must both be 1.0.
        let bayerZoomSafe = abs(activeDev.videoZoomFactor - 1.0) < 0.001 && abs(videoConnScale - 1.0) < 0.001
        let bracketSafe = bayerZoomSafe
            && !output.isZeroShutterLagEnabled
            && !output.isResponsiveCaptureEnabled
            && !output.isDepthDataDeliveryEnabled
            && output.maxBracketedCapturePhotoCount >= 2

        if plan.executionMode == .bayerBurst, !flash, let bayer, bracketSafe {
            let burstCount = min(max(2, plan.bayerBurstFrameCount), output.maxBracketedCapturePhotoCount)
            let bracket = (0..<burstCount).map { _ in
                AVCaptureAutoExposureBracketedStillImageSettings.autoExposureSettings(
                    exposureTargetBias: AVCaptureDevice.currentExposureTargetBias
                )
            }
            let s = AVCapturePhotoBracketSettings(rawPixelFormatType: bayer, processedFormat: nil, bracketedSettings: bracket)
            s.photoQualityPrioritization = .speed
            if output.isLensStabilizationDuringBracketedCaptureSupported {
                s.isLensStabilizationEnabled = Self.shouldEnableBracketOISForCapture(
                    shutterSec: activeDev.exposureDuration.seconds,
                    constituent: DefinitiveCaptureEngine.constituentTag(for: activeDev)
                )
            }
            applySafeMaxPhotoDimensions(dims12, to: s, device: activeDev)
            // Never enable isDepthDataDeliveryEnabled on bracketed Bayer RAW bursts (crashes AVFoundation).
            Self.log.info("v9 request mode=bayerBurst(\(burstCount)x) fmt=\(Self.fourCC(bayer), privacy: .public) max=\(s.maxPhotoDimensions.width)x\(s.maxPhotoDimensions.height) depth=false")
            return s
        }

        // Crash-safe depth gate: ONLY enable when output supports & enabled depth, executionMode != .bayerBurst, and !use48MP.
        let enableDepth = CapturePolicyPlanner.shouldEnableDepthDataDelivery(
            outputSupportsDepth: output.isDepthDataDeliverySupported,
            outputDepthEnabled: output.isDepthDataDeliveryEnabled,
            executionMode: plan.executionMode,
            is48MP: plan.use48MP,
            isBracketedCapture: false
        )

        let canUseSingleBayer = (bayer != nil) && bayerZoomSafe
        let chosenRaw: OSType? = ((plan.formatPreference == .bayerRAW || mode == .pureRAW) && canUseSingleBayer)
            ? bayer
            : (proRAW ?? (canUseSingleBayer ? bayer : nil))
        guard let raw = chosenRaw else {
            let s = makeProcessedPhotoSettings()
            s.photoQualityPrioritization = DefinitiveCaptureEngine.avPrioritization(plan.prioritization, maxAllowed: output.maxPhotoQualityPrioritization)
            applySafeMaxPhotoDimensions(dims12, to: s, device: activeDev)
            if enableDepth {
                s.isDepthDataDeliveryEnabled = true
                s.isDepthDataFiltered = true
                s.embedsDepthDataInPhoto = true
            }
            return s
        }

        let isBayerSingle = AVCapturePhotoOutput.isBayerRAWPixelFormat(raw)
        let s: AVCapturePhotoSettings
        if plan.requestPairedCompanion, output.availablePhotoCodecTypes.contains(.hevc) {
            s = AVCapturePhotoSettings(rawPixelFormatType: raw, processedFormat: [AVVideoCodecKey: AVVideoCodecType.hevc])
        } else {
            s = AVCapturePhotoSettings(rawPixelFormatType: raw)
        }
        // Apple AVFoundation Bayer RAW rule: single-frame Bayer RAW requires .speed prioritization.
        s.photoQualityPrioritization = isBayerSingle
            ? .speed
            : DefinitiveCaptureEngine.avPrioritization(plan.prioritization, maxAllowed: output.maxPhotoQualityPrioritization)
        applySafeMaxPhotoDimensions(plan.use48MP ? dims48 : dims12, to: s, device: activeDev)
        if enableDepth && !isBayerSingle {
            s.isDepthDataDeliveryEnabled = true
            s.isDepthDataFiltered = true
            s.embedsDepthDataInPhoto = (s.processedFileType != nil)
        }
        Self.log.info("v9 request mode=\(plan.executionMode.rawValue, privacy: .public) fmt=\(Self.fourCC(raw), privacy: .public) paired=\(s.processedFileType != nil) max=\(s.maxPhotoDimensions.width)x\(s.maxPhotoDimensions.height) prio=\(s.photoQualityPrioritization.rawValue) customLock=\(plan.useCustomLockedExposure) depth=\(s.isDepthDataDeliveryEnabled)")
        return s
    }

    /// True single-exposure `.speed` 12MP HEVC photo settings for Sport Mode:
    /// bypasses Apple ProRAW's 50–150ms Deep Fusion multi-frame fusion (zero subject ghosting / watercolor smear),
    /// strictly honors our `1/400s–1/1000s` fast shutter cap, preserves full 12MP at 48mm (2× quad-pixel crop),
    /// and delivers rapid 3-frame freeze bursts in ~90ms!
    private func makeSportSettings(_ stop: Stop) -> AVCapturePhotoSettings {
        let s = makeProcessedPhotoSettings()
        s.photoQualityPrioritization = .speed
        applySafeMaxPhotoDimensions(dims12, to: s, device: input?.device ?? stop.device)
        Self.log.info("request SportSpeed12 \(stop.label, privacy: .public) max=\(s.maxPhotoDimensions.width)x\(s.maxPhotoDimensions.height) prio=speed")
        return s
    }

    func readinessCoordinator(_ coordinator: AVCapturePhotoOutputReadinessCoordinator,
                              captureReadinessDidChange captureReadiness: AVCapturePhotoOutput.CaptureReadiness) {
        lock.withLock { lockedCaptureReadiness = captureReadiness }
        updateBusy()
    }

    private func updateBusy() {
        DispatchQueue.main.async {
            let state = self.readiness.captureReadiness
            let busy = state != .ready
                || self.lock.withLock {
                    self.lockedCaptureReadiness = state
                    return self.captureBusy()
                }
            if self.busy != busy { self.busy = busy }
        }
    }

    private func captureBusy(ignoringReservation: Bool = false) -> Bool {
        if (!ignoringReservation && captureReservationActive)
            || afWaitInFlight
            || isCapturingMultiBatchBurst
            || activeMultiBatchBurst != nil {
            return true
        }
        if lockedCaptureReadiness != .ready { return true }
        let maxInFlightMerges = lockedNightStackEnabled ? 1 : 2
        if inFlightMergeCount >= maxInFlightMerges { return true }
        return Set(pending.keys).union(writing).count >= Self.maxInFlight || pending.values.contains(where: \.size48)
            || (writing.count > 0 && _mode == .proRAW48)
    }

    private func settingsAreProRAW(_ s: AVCapturePhotoSettings) -> Bool { AVCapturePhotoOutput.isAppleProRAWPixelFormat(s.rawPhotoPixelFormatType) }

    /// ProRAW at 48 MP: when explicitly requested, or for physical-lens crop stops.
    private func wants48(_ stop: Stop) -> Bool { proRAWActive && dims48 != nil && (!usesVirtualRear && (mode == .proRAW48 || stop.crop > 1.05)) }

    private func makeSettings(_ stop: Stop, size48: Bool, flash: Bool = false) -> AVCapturePhotoSettings {
        let formats = output.availableRawPhotoPixelFormatTypes
        let bayer = formats.first(where: AVCapturePhotoOutput.isBayerRAWPixelFormat)
        let proRAW = formats.first(where: AVCapturePhotoOutput.isAppleProRAWPixelFormat)

        let activeDev = input?.device ?? stop.device
        if !proRAWActive, mode.bayerBurst, !flash,
           let bayer,
           !output.isZeroShutterLagEnabled,
           !output.isResponsiveCaptureEnabled,
           !output.isDepthDataDeliveryEnabled,
           output.maxBracketedCapturePhotoCount >= 2 {
            let burstCount = min(6, output.maxBracketedCapturePhotoCount)
            let bracket = (0..<burstCount).map { _ in
                AVCaptureAutoExposureBracketedStillImageSettings.autoExposureSettings(
                    exposureTargetBias: AVCaptureDevice.currentExposureTargetBias
                )
            }
            let settings = AVCapturePhotoBracketSettings(
                rawPixelFormatType: bayer,
                processedFormat: nil,
                bracketedSettings: bracket
            )
            settings.photoQualityPrioritization = .speed
            if output.isLensStabilizationDuringBracketedCaptureSupported {
                settings.isLensStabilizationEnabled = Self.shouldEnableBracketOISForCapture(
                    shutterSec: activeDev.exposureDuration.seconds,
                    constituent: DefinitiveCaptureEngine.constituentTag(for: activeDev)
                )
            }
            applySafeMaxPhotoDimensions(dims12, to: settings, device: activeDev)
            applyOptionalCalibrationDelivery(to: settings)
            Self.log.info("request PureRAWBurst(\(burstCount)x) \(stop.label, privacy: .public) fmt=\(Self.fourCC(bayer), privacy: .public) max=\(settings.maxPhotoDimensions.width)x\(settings.maxPhotoDimensions.height) bias=\(activeDev.exposureTargetBias)")
            return settings
        }

        guard let raw = proRAWActive ? (proRAW ?? bayer) : (bayer ?? proRAW) else {
            let s = makeProcessedPhotoSettings()
            s.photoQualityPrioritization = DefinitiveCaptureEngine.avPrioritization(.balanced, maxAllowed: output.maxPhotoQualityPrioritization)
            applySafeMaxPhotoDimensions(dims12, to: s, device: activeDev)
            return s
        }
        let settings = AVCapturePhotoSettings(rawPixelFormatType: raw)
        if AVCapturePhotoOutput.isAppleProRAWPixelFormat(raw) {
            settings.photoQualityPrioritization = output.maxPhotoQualityPrioritization
        } else {
            settings.photoQualityPrioritization = .speed
        }
        applySafeMaxPhotoDimensions(size48 ? dims48 : dims12, to: settings, device: activeDev)
        applyOptionalCalibrationDelivery(to: settings)
        Self.log.info("request \(self.mode.rawValue, privacy: .public) \(stop.label, privacy: .public) fmt=\(Self.fourCC(raw), privacy: .public) paired=\(settings.processedFileType != nil) max=\(settings.maxPhotoDimensions.width)x\(settings.maxPhotoDimensions.height) prio=\(settings.photoQualityPrioritization.rawValue) bias=\(stop.device.exposureTargetBias)")
        return settings
    }

    private func configure(_ preferred: String) {
        let back = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInUltraWideCamera, .builtInWideAngleCamera, .builtInTelephotoCamera],
            mediaType: .video, position: .back
        ).devices
        guard let wide = back.first(where: { $0.deviceType == .builtInWideAngleCamera }) else { return fail("No camera found.") }
        self.wideDevice = wide
        self.ultraWideDevice = back.first { $0.deviceType == .builtInUltraWideCamera }
        self.teleDevice = back.first { $0.deviceType == .builtInTelephotoCamera }

        // Detect exact virtual triple/dual camera switchover zoom factors
        virtualRear = AVCaptureDevice.default(.builtInTripleCamera, for: .video, position: .back)
            ?? AVCaptureDevice.default(.builtInDualWideCamera, for: .video, position: .back)
            ?? AVCaptureDevice.default(.builtInDualCamera, for: .video, position: .back)

        var uwMM = DefinitiveEngine.isActive ? 13.0 : 14.0
        var teleMM = 100.0
        if let virtualRear {
            let factors: [CGFloat] = [1.0] + virtualRear.virtualDeviceSwitchOverVideoZoomFactors.map { CGFloat($0.doubleValue) }
            let constituents = virtualRear.constituentDevices
            if let wIdx = constituents.firstIndex(where: { $0.uniqueID == wide.uniqueID }), wIdx < factors.count {
                virtualWideFactor = factors[wIdx]
            } else {
                virtualWideFactor = 1.0
            }
            if let uw = ultraWideDevice, let uwIdx = constituents.firstIndex(where: { $0.uniqueID == uw.uniqueID }), uwIdx < factors.count {
                let rawUW = Self.wideNativeFocalMM * Double(factors[uwIdx] / virtualWideFactor)
                if DefinitiveEngine.isActive && (11.5...14.5).contains(rawUW) {
                    uwMM = 13.0
                } else {
                    uwMM = max(12.0, rawUW.rounded())
                }
            }
            if let tele = teleDevice, let tIdx = constituents.firstIndex(where: { $0.uniqueID == tele.uniqueID }), tIdx < factors.count {
                virtualTeleFactor = factors[tIdx]
                let rawTele = Self.wideNativeFocalMM * Double(factors[tIdx] / virtualWideFactor)
                // Clean classic photographic focal-length rounding (96 -> 100, 120 -> 120, 72..78 -> 77)
                if (93...106).contains(rawTele) { teleMM = 100 }
                else if (114...126).contains(rawTele) { teleMM = 120 }
                else if (72...80).contains(rawTele) { teleMM = 77 }
                else { teleMM = rawTele.rounded() }
            }
        } else if let tele = teleDevice {
            let rawTele = Self.wideNativeFocalMM * Self.zoom(tele, relativeTo: wide)
            teleMM = (93...106).contains(rawTele) ? 100 : rawTele.rounded()
        } else {
            teleMM = 85.0
        }

        self.ultraWideFocalMM = uwMM
        self.teleActualFocalMM = teleMM

        let native48Bayer = probeSupportsNative12MP48mmBayer(wideDevice: wide)
        let activeMode = lock.withLock { () -> Mode in
            lockSupports48mmNativeBayer = native48Bayer
            return _mode
        }
        let stops = buildRearStops(for: activeMode, supportsNativeBayer: native48Bayer)
        let discreteLandmarks = stops.map { Int($0.focalMM.rounded()) }

        let frontDevice = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front)
        let front = frontDevice.map { Stop(id: $0.uniqueID, label: "24", focalMM: 24, device: $0, crop: 1) }

        // Continuous physical focal bounds: 16mm UW .. 200mm Tele (zero [21, 24) or (35, 100) snap dead zones).
        let minF = ultraWideDevice != nil ? 16.0 : Self.wideNativeFocalMM
        let maxF = teleDevice != nil ? max(200.0, teleActualFocalMM * 2.0) : 96.0

        // Pre-create & cache AVCaptureDeviceInput for all physical sensors once at startup (avoids HAL open on switch).
        let allPhysicalDevices = [ultraWideDevice, wideDevice, teleDevice, frontDevice].compactMap { $0 }
        for dev in allPhysicalDevices {
            if cachedInputs[dev.uniqueID] == nil, let created = try? AVCaptureDeviceInput(device: dev) {
                created.unifiedAutoExposureDefaultsEnabled = true
                cachedInputs[dev.uniqueID] = created
            }
        }
        session.beginConfiguration()
        // Prevent AVFoundation from mutating activeFormat/activeColorSpace on input swap (AVCaptureSession.h:597).
        session.automaticallyConfiguresCaptureDeviceForWideColor = false
        if session.canSetSessionPreset(.inputPriority) {
            session.sessionPreset = .inputPriority
        }
        if session.canAddOutput(output) { session.addOutput(output) }
        if DefinitiveEngine.isActive && activeMode == .pureRAW {
            // Configure System A static photo output flags ONCE at startup (never mutated on rear lens switches).
            if output.isAppleProRAWEnabled { output.isAppleProRAWEnabled = false }
            if output.isFastCapturePrioritizationEnabled { output.isFastCapturePrioritizationEnabled = false }
            if output.isResponsiveCaptureEnabled { output.isResponsiveCaptureEnabled = false }
            if output.isZeroShutterLagEnabled { output.isZeroShutterLagEnabled = false }
            if output.isDepthDataDeliveryEnabled { output.isDepthDataDeliveryEnabled = false }
            if output.maxPhotoQualityPrioritization != .speed { output.maxPhotoQualityPrioritization = .speed }
        }
        video.alwaysDiscardsLateVideoFrames = true
        // Deliver crisp full-resolution 4:3 frames from the unbinned activeFormat (fixes 16mm/35mm preview blur!).
        video.automaticallyConfiguresOutputBufferDimensions = false
        video.deliversPreviewSizedOutputBuffers = false
        video.setSampleBufferDelegate(self, queue: videoQueue)
        if session.canAddOutput(video) { session.addOutput(video) }
        if #available(iOS 26.0, *) {
            if video.isDeferredStartEnabled {
                video.isDeferredStartEnabled = false
            }
            if output.isDeferredStartSupported && !output.isDeferredStartEnabled {
                output.isDeferredStartEnabled = true
            }
        }
        session.commitConfiguration()

        // Pre-compute, Bayer-RAW-verify, unify, cache, and pre-configure optimal unbinned 60fps 4:3 formats
        // across UW/Main/Tele ONCE while the session is stopped and photoOutput is attached!
        captureEngineV9.prewarmPreviewFormats(
            session: session,
            inputs: cachedInputs,
            devices: allPhysicalDevices,
            photoOutput: output,
            preferHighLatitudeHLG: true,
            requireProRAW: activeMode.proRAW
        )

        // Default to 24mm (1x native Main for Definitive Bayer Burst) or 35mm (legacy), or restore user's previous preset.
        let launchMM = DefinitiveEngine.isActive ? NativeZoomMapper.defaultFocalMM : Self.defaultFocalMM
        let defaultStop = stops.first { abs($0.focalMM - launchMM) < 1 } ?? stops[0]
        let initial = (stops + [front].compactMap { $0 }).first { $0.id == preferred } ?? defaultStop
        let initialLens = initial.isFront ? PhysicalLens.main : physicalLens(for: initial.device)
        let initialFocal = initial.isFront ? 24.0 : clampedFocalMM(initial.focalMM)
        let resolvedTeleMM = teleMM

        zoomBridgeLock.withLock { st in
            st.teleMM = resolvedTeleMM
            st.isFrontActive = initial.isFront
            st.targetFocalMM = initialFocal
            st.renderedFocalMM = initialFocal
            st.focalLogVelocity = 0.0
            st.initialized = true
            st.desiredLens = initialLens
            st.activeHardwareLens = initialLens
            st.lastRenderedCrop = initial.isFront ? 1.0 : FocalBuckets.intraLensCrop(for: initialFocal, on: initialLens, teleMM: resolvedTeleMM)
        }

        DispatchQueue.main.async {
            self.supports48mmNativeBayer = native48Bayer
            self.availableDiscreteFocalLandmarks = discreteLandmarks
            self.stops = stops
            self.front = front
            self.minFocalMM = minF
            self.maxFocalMM = maxF
            self.teleFocalMM = resolvedTeleMM
            if !initial.isFront {
                self.focalMM = initialFocal
            }
            self.zoomUIStore.teleMM = resolvedTeleMM
            self.zoomUIStore.isFrontActive = initial.isFront
            if !initial.isFront {
                self.zoomUIStore.focalMM = initialFocal
            }
        }

        use(initial, isInitialSetup: true)
        session.startRunning()
        startUnifiedGyroUpdatesIfNeeded(preferSportRate: false)
    }

    private func use(_ stop: Stop, formatChanged: Bool = false, request: Int? = nil, tap: TimeInterval? = nil, isInitialSetup: Bool = false) {
        let wantsVirtual = wantsVirtualRear(for: stop)
        let device = wantsVirtual ? virtualRear! : stop.device
        let switchingDevice = input?.device != device
        let sameStop = active == stop && !formatChanged && !switchingDevice
        if sameStop {
            if wantsVirtual, (try? device.lockForConfiguration()) != nil {
                let targetFactor = clampedVideoZoomFactor(virtualZoomFactor(forFocalMM: stop.focalMM), for: device)
                if abs(device.videoZoomFactor - targetFactor) > 0.02 {
                    device.ramp(toVideoZoomFactor: targetFactor, withRate: 4.5)
                }
                device.unlockForConfiguration()
            }
            return
        }

        defer {
            DispatchQueue.main.async {
                if let request {
                    guard self.lock.withLock({ self.selection == request }) else { return }
                } else if self.selected != nil {
                    return
                }
                self.selected = self.current
            }
        }

        let switchedLens: PhysicalLens = stop.isFront ? .main : physicalLens(for: stop.device)
        let nativeMM = stop.isFront ? 24.0 : nativeFocalMM(for: stop.device)
        var committedGen: Int? = nil

        if switchingDevice || formatChanged {
            latestPreviewLock.withLock { $0 = nil }
            if let inFlight = lock.withLock({ activeMultiBatchBurst }) {
                abortActiveMultiBatchBurst(inFlight, reason: "lens_or_format_switch")
            }
            let new: AVCaptureDeviceInput?
            if switchingDevice {
                if let cached = cachedInputs[device.uniqueID] {
                    new = cached
                } else if let created = try? AVCaptureDeviceInput(device: device) {
                    created.unifiedAutoExposureDefaultsEnabled = true
                    cachedInputs[device.uniqueID] = created
                    new = created
                } else {
                    new = nil
                }
            } else {
                new = input
            }
            guard var resolvedInput = new else { return fail("Couldn't open that camera.") }

            let wasFront = lock.withLock { lockedFrontActive }
            let isRearSystemABareMetal = DefinitiveEngine.isActive
                && !stop.isFront
                && !wantsVirtual
                && mode == .pureRAW
                && !isInitialSetup
                && !formatChanged
                && systemAStaticPhotoOutputConfigured
                && !wasFront
            let userManualEV = Float(lock.withLock { _exposure })

            let applyDeviceState: (AVCaptureDevice) -> Void = { dev in
                // Single atomic lockForConfiguration() with equality-guarded writes: crisp AF/AE/AWB & zero redundant rebuilds!
                if dev.isSmoothAutoFocusSupported {
                    let wantSmoothAF = (dev.deviceType == .builtInTelephotoCamera)
                    if dev.isSmoothAutoFocusEnabled != wantSmoothAF {
                        dev.isSmoothAutoFocusEnabled = wantSmoothAF
                    }
                }
                if dev.isAutoFocusRangeRestrictionSupported {
                    let range = Self.preferredAutoFocusRangeRestriction(for: dev.deviceType)
                    if dev.autoFocusRangeRestriction != range {
                        dev.autoFocusRangeRestriction = range
                    }
                }
                if dev.isSubjectAreaChangeMonitoringEnabled {
                    dev.isSubjectAreaChangeMonitoringEnabled = false
                }
                if switchingDevice {
                    let center = CGPoint(x: 0.5, y: 0.5)
                    if dev.isFocusPointOfInterestSupported {
                        dev.focusPointOfInterest = center
                    }
                    if dev.isExposurePointOfInterestSupported {
                        dev.exposurePointOfInterest = center
                    }
                }
                if dev.isFocusModeSupported(.continuousAutoFocus) && dev.focusMode != .continuousAutoFocus {
                    dev.focusMode = .continuousAutoFocus
                }
                if dev.isExposureModeSupported(.continuousAutoExposure) && dev.exposureMode != .continuousAutoExposure {
                    dev.exposureMode = .continuousAutoExposure
                }
                if dev.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) && dev.whiteBalanceMode != .continuousAutoWhiteBalance {
                    dev.whiteBalanceMode = .continuousAutoWhiteBalance
                }
                if dev.minExposureTargetBias <= dev.maxExposureTargetBias {
                    let clampedUserEV = max(dev.minExposureTargetBias, min(dev.maxExposureTargetBias, userManualEV.isFinite ? userManualEV : 0.0))
                    if abs(dev.exposureTargetBias - clampedUserEV) > 0.001 {
                        dev.setExposureTargetBias(clampedUserEV, completionHandler: nil)
                    }
                }
                if wantsVirtual {
                    if dev.isVirtualDevice && dev.primaryConstituentDeviceSwitchingBehavior != .unsupported {
                        dev.setPrimaryConstituentDeviceSwitchingBehavior(.restricted, restrictedSwitchingBehaviorConditions: [.videoZoomChanged])
                    }
                    let targetFactor = self.clampedVideoZoomFactor(self.virtualZoomFactor(forFocalMM: stop.focalMM), for: dev)
                    if dev.isRampingVideoZoom { dev.cancelVideoZoomRamp() }
                    if abs(dev.videoZoomFactor - targetFactor) > 0.001 {
                        dev.videoZoomFactor = targetFactor
                    }
                } else {
                    // CRITICAL System A rule: physical sensor ALWAYS captures at videoZoomFactor == 1.0 (or minAvailableVideoZoomFactor if Center Stage restricts it)
                    // so 14-bit Bayer RAW stays intact for 16mm / 28mm / 35mm / 100mm (crop framed in live Metal viewfinder & DNG DefaultCrop).
                    let targetZoom = self.clampedVideoZoomFactor(1.0, for: dev)
                    if dev.isRampingVideoZoom { dev.cancelVideoZoomRamp() }
                    if abs(dev.videoZoomFactor - targetZoom) > 0.001 {
                        dev.videoZoomFactor = targetZoom
                    }
                }
            }

            // Drop frames arriving while beginConfiguration..commitConfiguration executes;
            // do NOT bump generation or lockedHardwareLens until AFTER commitConfiguration() returns!
            lock.withLock { isCommittingSwitch = true }

            session.beginConfiguration()
            if switchingDevice {
                if let input { session.removeInput(input) }
                if !session.canAddInput(resolvedInput), let fresh = try? AVCaptureDeviceInput(device: device) {
                    fresh.unifiedAutoExposureDefaultsEnabled = true
                    cachedInputs[device.uniqueID] = fresh
                    resolvedInput = fresh
                }
                guard session.canAddInput(resolvedInput) else {
                    if let input, session.canAddInput(input) { session.addInput(input) }
                    session.commitConfiguration()
                    lock.withLock { isCommittingSwitch = false }
                    return fail("Couldn't open that camera.")
                }
                session.addInput(resolvedInput)
                input = resolvedInput
            }

            var usedBareMetalFastPath = false
            if isRearSystemABareMetal,
               let fast = captureEngineV9.applyPreCachedFormatIfNeeded(
                   input: resolvedInput,
                   preferHighLatitudeHLG: true,
                   requireProRAW: false,
                   additionalLockedConfiguration: applyDeviceState
               ) {
                let hasBayerOnCached = output.availableRawPhotoPixelFormatTypes.contains {
                    !AVCapturePhotoOutput.isAppleProRAWPixelFormat($0) && AVCapturePhotoOutput.isBayerRAWPixelFormat($0)
                }
                if hasBayerOnCached {
                    // Bare-metal <200ms path: ZERO device.formats probe, ZERO configureRaw, ZERO videoSettings mutation!
                    // Only update output.maxPhotoDimensions if dimensions actually differ (UW/Main/Tele are all 4032x3024).
                    if let d12 = fast.dims12 {
                        dims12 = d12
                        if output.maxPhotoDimensions.width != d12.width || output.maxPhotoDimensions.height != d12.height {
                            output.maxPhotoDimensions = d12
                        }
                    }
                    lock.withLock { v9PreviewTier = fast.selection.tier }
                    usedBareMetalFastPath = true
                } else {
                    Self.log.error("Bare-metal cached format on \(device.deviceType.rawValue, privacy: .public) lacked Bayer RAW; falling back to verified discovery")
                    captureEngineV9.invalidateCachedPreviewFormat(deviceID: device.uniqueID, preferHighLatitudeHLG: true, requireProRAW: false)
                }
            }
            if !usedBareMetalFastPath {
                let sel = captureEngineV9.configureSessionPreviewAndGDC(
                    session: session,
                    input: resolvedInput,
                    photoOutput: output,
                    videoOutput: video,
                    preferHighLatitudeHLG: true,
                    requireProRAW: mode.proRAW,
                    mutateVideoSettings: isInitialSetup || formatChanged || stop.isFront || wasFront,
                    additionalLockedConfiguration: applyDeviceState
                )
                lock.withLock { v9PreviewTier = sel.tier }
                Task { @MainActor in DefinitiveEngineStatus.shared.updatePreviewTier(sel.tier) }
                configureRaw(device, virtual: wantsVirtual)
                systemAStaticPhotoOutputConfigured = DefinitiveEngine.isActive
                    && !stop.isFront
                    && !wantsVirtual
                    && mode == .pureRAW
            }

            // Rear sensors deliver native landscape buffers rotated at 0ms GPU cost in vfNeutralPassthrough (no VTP stage!).
            // Front camera retains hardware mirroring + 90deg portrait rotation.
            if let c = video.connection(with: .video) {
                if stop.isFront {
                    if c.isVideoMirroringSupported {
                        if c.automaticallyAdjustsVideoMirroring { c.automaticallyAdjustsVideoMirroring = false }
                        if !c.isVideoMirrored { c.isVideoMirrored = true }
                    }
                    if c.isVideoRotationAngleSupported(90) && c.videoRotationAngle != 90 {
                        c.videoRotationAngle = 90
                    }
                } else {
                    if c.isVideoMirroringSupported && c.isVideoMirrored {
                        if c.automaticallyAdjustsVideoMirroring { c.automaticallyAdjustsVideoMirroring = false }
                        c.isVideoMirrored = false
                    }
                    if c.isVideoRotationAngleSupported(0) && c.videoRotationAngle != 0 {
                        c.videoRotationAngle = 0
                    }
                }
            }

            session.commitConfiguration()

            // Stamp commitEndUptime & advance generation/lockedHardwareLens strictly AFTER commitConfiguration() finishes
            // so trailing outgoing-sensor frames can NEVER be stamped with the incoming sensor's lens/generation!
            let commitEnd = CACurrentMediaTime()
            let postCommitTargetMM = zoomBridgeLock.withLock { $0.targetFocalMM }
            let postCommitMM: Double = stop.isFront
                ? 24.0
                : clampedFocalMM(isInitialSetup ? stop.focalMM : postCommitTargetMM)
            let postCommitCrop: Double = (wantsVirtual || stop.isFront)
                ? 1.0
                : FocalBuckets.intraLensCrop(for: postCommitMM, on: switchedLens, teleMM: teleActualFocalMM)
            let newCommittedGen: Int = lock.withLock {
                isCommittingSwitch = false
                commitEndUptime = commitEnd
                generation += 1
                _crop = postCommitCrop
                _activeLensNativeMM = nativeMM
                lockedHardwareLens = switchedLens
                lockedFrontActive = stop.isFront
                lockedActiveDevice = device
                _usesVirtualRear = wantsVirtual
                if !stop.isFront { lockedFocalMM = postCommitMM }
                zoomStarted = tap
                pendingSnapRequest = nil
                lastFocusTap = nil
                captureEngineV9.resetForLensOrSessionChange()
                meteringEngine.resetForLensChange()
                return generation
            }
            committedGen = newCommittedGen

            if wantsVirtual, !proRAWActive {
                // Fall back to physical device for this switch without permanently destroying virtualRear!
                return use(Stop(id: stop.id, label: stop.label, focalMM: stop.focalMM, device: stop.device, crop: max(1.0, stop.focalMM / max(nativeFocalMM(for: stop.device), 1.0))),
                           formatChanged: true, request: request, tap: tap)
            }
        } else if wantsVirtual, (try? device.lockForConfiguration()) != nil {
            let targetFactor = clampedVideoZoomFactor(virtualZoomFactor(forFocalMM: stop.focalMM), for: device)
            if abs(device.videoZoomFactor - targetFactor) > 0.02 {
                device.ramp(toVideoZoomFactor: targetFactor, withRate: 4.5)
            }
            device.unlockForConfiguration()
        } else if !wantsVirtual, (try? device.lockForConfiguration()) != nil {
            if device.deviceType == .builtInUltraWideCamera && device.isGeometricDistortionCorrectionSupported
                && !device.isGeometricDistortionCorrectionEnabled {
                device.isGeometricDistortionCorrectionEnabled = true
            }
            let targetZoom = clampedVideoZoomFactor(1.0, for: device)
            if device.isRampingVideoZoom { device.cancelVideoZoomRamp() }
            if abs(device.videoZoomFactor - targetZoom) > 0.001 {
                device.videoZoomFactor = targetZoom
            }
            device.unlockForConfiguration()
        }

        // Always read the LIVE targetFocalMM (never clobbering user drags made during commitConfiguration!).
        let liveTargetMM = zoomBridgeLock.withLock { $0.targetFocalMM }
        let currentMM: Double = stop.isFront
            ? 24.0
            : clampedFocalMM(isInitialSetup ? stop.focalMM : liveTargetMM)
        let resolvedCrop: Double = (wantsVirtual || stop.isFront)
            ? 1.0
            : FocalBuckets.intraLensCrop(for: currentMM, on: switchedLens, teleMM: teleActualFocalMM)
        let resolvedStop = stop.isFront ? stop : Stop(
            id: stop.id, label: "\(Int(currentMM.rounded()))", focalMM: currentMM, device: stop.device, crop: resolvedCrop
        )

        active = resolvedStop
        usesVirtualRear = wantsVirtual
        let newGen: Int = lock.withLock {
            _crop = resolvedCrop
            _activeLensNativeMM = nativeMM
            lockedHardwareLens = switchedLens
            lockedFrontActive = stop.isFront
            lockedActiveDevice = device
            _usesVirtualRear = wantsVirtual
            if !stop.isFront { lockedFocalMM = currentMM }
            if committedGen == nil {
                zoomStarted = tap
            }
            return committedGen ?? generation
        }

        // Update ZoomRenderState hardware ownership & active generation WITHOUT ever clobbering targetFocalMM!
        zoomBridgeLock.withLock { st in
            let lensChanged = (st.activeHardwareLens != switchedLens)
            st.isFrontActive = stop.isFront
            st.usesVirtualRear = wantsVirtual
            st.activeHardwareLens = switchedLens
            st.activeGeneration = newGen
            if lensChanged {
                st.lastRenderedCrop = resolvedCrop
            }
            if isInitialSetup && !stop.isFront {
                st.targetFocalMM = currentMM
                st.renderedFocalMM = currentMM
                st.desiredLens = switchedLens
                st.initialized = true
            }
        }

        // Clean center AF re-acquisition on Ultra-Wide re-entry so UW never stays parked at a stale macro lensPosition!
        if switchingDevice && !stop.isFront && device.deviceType == .builtInUltraWideCamera,
           device.isFocusPointOfInterestSupported,
           device.isFocusModeSupported(.autoFocus),
           device.isFocusModeSupported(.continuousAutoFocus) {
            if (try? device.lockForConfiguration()) != nil {
                device.focusPointOfInterest = CGPoint(x: 0.5, y: 0.5)
                device.focusMode = .autoFocus
                device.unlockForConfiguration()
            }
            queue.asyncAfter(deadline: .now() + 0.050) { [weak self, weak device] in
                guard let self, let device, self.session.isRunning else { return }
                let stillActive = self.lock.withLock {
                    self.generation == newGen && !self.isCapturingMultiBatchBurst && self.lockedActiveDevice === device
                }
                guard stillActive else { return }
                if device.focusMode != .continuousAutoFocus, (try? device.lockForConfiguration()) != nil {
                    device.focusMode = .continuousAutoFocus
                    device.unlockForConfiguration()
                }
            }
        }

        let matchedPreset = stops.first { abs($0.focalMM - resolvedStop.focalMM) < 0.6 }
        DispatchQueue.main.async {
            self.current = stop.isFront ? stop : matchedPreset
            self.isFrontActive = stop.isFront
        }
        // Only update front/rear flag (and initial launch focal); NEVER asynchronously overwrite rear `zoomUIStore.focalMM`!
        syncZoomUIStore(
            focalMM: (isInitialSetup && !stop.isFront) ? resolvedStop.focalMM : nil,
            isFrontActive: stop.isFront
        )

        // Defer prepareSettings, publishFormat, telemetry, and flash probe asynchronously AFTER commitConfiguration() settles!
        let settleWork: () -> Void = { [weak self, weak device] in
            guard let self, let device else { return }
            guard self.lock.withLock({ self.generation == newGen }) else { return }
            let tag = DefinitiveCaptureEngine.constituentTag(for: device)
            let nightStack = self.lock.withLock { self.lockedNightStackEnabled }
            let telemetry = self.meteringEngine.makeLiveHUDTelemetry(
                for: device,
                constituent: tag,
                focalMM: resolvedStop.focalMM,
                lensTag: tag.rawValue,
                cropFactor: resolvedCrop,
                isNightStackEnabled: nightStack,
                isProRAWFallback: self.proRAWActive
            )
            self.lock.withLock {
                self._bias = 0.0
                self.lastSystemABurstFrames = telemetry.burstFrames
            }
            self.publishSystemATelemetry(telemetry, force: true)
            self.publishFormat(resolvedStop)
            let flash = self.output.supportedFlashModes.contains(.on)
            DispatchQueue.main.async {
                self.flashAvailable = flash
            }
        }
        if isInitialSetup {
            queue.async(execute: settleWork)
        } else {
            queue.asyncAfter(deadline: .now() + 0.05, execute: settleWork)
        }

        if switchingDevice || formatChanged {
            latestPreviewLock.withLock { $0 = nil }
            let prepareDelay: TimeInterval = isInitialSetup ? 0.15 : 0.25
            queue.asyncAfter(deadline: .now() + prepareDelay) { [weak self] in
                guard let self, self.session.isRunning else { return }
                let isDragging = self.zoomBridgeLock.withLock { $0.isDragging }
                let canPrepare = self.lock.withLock { self.generation == newGen && !self.isCapturingMultiBatchBurst }
                guard canPrepare && !isDragging else { return }
                self.prepareSettings(resolvedStop)
            }
        }
    }

    /// Safely opts into `AVCameraCalibrationData` delivery ONLY when supported by `output` AND
    /// constituent photo delivery is enabled on `settings` (never crashes on single physical devices).
    private func applyOptionalCalibrationDelivery(to settings: AVCapturePhotoSettings) {
        if output.isCameraCalibrationDataDeliverySupported
            && !settings.virtualDeviceConstituentPhotoDeliveryEnabledDevices.isEmpty {
            settings.isCameraCalibrationDataDeliveryEnabled = true
        }
    }

    private func prepareSettings(_ stop: Stop) {
        // Per iOS 26.5 SDK AVCapturePhotoOutput.h:131-150, pre-warm BOTH isLensStabilizationEnabled = false and true
        // on OIS-capable sensors so crossing the shutter OIS threshold never incurs a prepared-settings miss or JIT stall!
        if DefinitiveEngine.isActive, !stop.isFront, mode == .pureRAW, !usesVirtualRear,
           let bayerFmt = output.availableRawPhotoPixelFormatTypes.first(where: {
               !AVCapturePhotoOutput.isAppleProRAWPixelFormat($0) && AVCapturePhotoOutput.isBayerRAWPixelFormat($0)
           }) {
            let maxPerBatch = output.maxBracketedCapturePhotoCount
            let bracketAllowed = maxPerBatch >= 2
                && !output.isZeroShutterLagEnabled
                && !output.isResponsiveCaptureEnabled
                && !output.isDepthDataDeliveryEnabled
            let dev = input?.device ?? stop.device
            let singleSettings = AVCapturePhotoSettings(rawPixelFormatType: bayerFmt)
            singleSettings.photoQualityPrioritization = .speed
            applySafeMaxPhotoDimensions(dims12, to: singleSettings, device: dev)
            singleSettings.isDepthDataDeliveryEnabled = false
            applyOptionalCalibrationDelivery(to: singleSettings)

            var preparedList: [AVCapturePhotoSettings] = [singleSettings]
            if bracketAllowed {
                let batchCount = min(4, maxPerBatch)
                let minD = dev.activeFormat.minExposureDuration
                let maxD = dev.activeFormat.maxExposureDuration
                if minD.isNumeric && maxD.isNumeric && CMTimeCompare(minD, maxD) <= 0
                    && dev.activeFormat.minISO <= dev.activeFormat.maxISO {
                    let rawDur = CMTime(seconds: 1.0 / 250.0, preferredTimescale: 1_000_000)
                    let safeDur = CMTimeMinimum(CMTimeMaximum(rawDur, minD), maxD)
                    let rawISO = (dev.iso.isFinite && dev.iso > 0) ? dev.iso : 100.0
                    let safeISO = max(dev.activeFormat.minISO, min(dev.activeFormat.maxISO, rawISO))

                    func makePreparedBracket(enableOIS: Bool) -> AVCapturePhotoBracketSettings {
                        let bracketSettings: [AVCaptureBracketedStillImageSettings] = (0..<batchCount).map { _ in
                            AVCaptureManualExposureBracketedStillImageSettings.manualExposureSettings(
                                exposureDuration: safeDur,
                                iso: safeISO
                            )
                        }
                        let s = AVCapturePhotoBracketSettings(
                            rawPixelFormatType: bayerFmt,
                            processedFormat: nil,
                            bracketedSettings: bracketSettings
                        )
                        s.photoQualityPrioritization = .speed
                        if output.isLensStabilizationDuringBracketedCaptureSupported {
                            s.isLensStabilizationEnabled = enableOIS
                        }
                        applySafeMaxPhotoDimensions(dims12, to: s, device: dev)
                        s.isDepthDataDeliveryEnabled = false
                        applyOptionalCalibrationDelivery(to: s)
                        return s
                    }

                    // Always pre-warm OIS-OFF fast bracket; also pre-warm OIS-ON bracket on OIS-capable sensors (Main/Tele).
                    preparedList.append(makePreparedBracket(enableOIS: false))
                    if output.isLensStabilizationDuringBracketedCaptureSupported {
                        preparedList.append(makePreparedBracket(enableOIS: true))
                    }
                }
            }
            output.setPreparedPhotoSettingsArray(preparedList) { ok, err in
                if ok {
                    Self.log.info("prepareSettings[SystemA-Bayer] ready (count=\(preparedList.count), bracket=\(bracketAllowed), fmt=\(Self.fourCC(bayerFmt), privacy: .public))")
                } else {
                    Self.log.error("prepareSettings[SystemA-Bayer] failed: \(err?.localizedDescription ?? "?", privacy: .public)")
                }
            }
            return
        }

        let s = makeSettings(stop, size48: wants48(stop), flash: false)
        output.setPreparedPhotoSettingsArray([s]) { ok, err in
            if !ok { Self.log.error("prepare failed: \(err?.localizedDescription ?? "?", privacy: .public)") }
        }
    }

    private func publishFormat(_ stop: Stop) {
        let label = formatLabel(stop)
        DispatchQueue.main.async { self.format = label }
        syncHUDStore(formatLabel: label, force: true)
    }

    private func formatLabel(_ stop: Stop) -> String {
        let burstFrames = lock.withLock { lastSystemABurstFrames }
        return formatLabel(isFront: stop.isFront, burstFrames: burstFrames)
    }

    private func formatLabel(isFront: Bool, burstFrames: Int) -> String {
        let hasBayer = output.availableRawPhotoPixelFormatTypes.contains {
            !AVCapturePhotoOutput.isAppleProRAWPixelFormat($0) && AVCapturePhotoOutput.isBayerRAWPixelFormat($0)
        }
        let name: String
        if DefinitiveEngine.isActive && !isFront && !usesVirtualRear && hasBayer && mode == .pureRAW {
            name = "BAYER \(max(1, burstFrames))×"
        } else if proRAWActive {
            name = (mode == .proRAW48 && dims48 != nil) ? "ProRAW 48" : "ProRAW"
        } else if hasBayer {
            name = mode.bayerBurst ? "PURE RAW" : "RAW"
        } else {
            name = "HEIC"
        }
        var label = name
        if mode == .proRAW48, proRAWActive, dims48 == nil { label += " · no 48" }
        if mode.proRAW, !proRAWActive { label += " · no ProRAW" }
        return label
    }

    private func configureRaw(_ d: AVCaptureDevice, virtual: Bool) {
        let mode = self.mode
        let dims = d.activeFormat.supportedMaxPhotoDimensions
        func mp(_ x: CMVideoDimensions) -> Int { Int(x.width) * Int(x.height) }
        dims12 = dims.filter { mp($0) <= 14_000_000 }.max { mp($0) < mp($1) }
            ?? dims.min { mp($0) < mp($1) }

        // System A default (BetterCam Definitive): strict 12MP quad-binned 14-bit Bayer CFA RAW on physical rear sensors.
        // Keep isAppleProRAWEnabled = false so AVFoundation NEVER silently offers or falls back to Apple ProRAW!
        if DefinitiveEngine.isActive && !virtual && mode == .pureRAW && d.position != .front {
            if output.isAppleProRAWEnabled { output.isAppleProRAWEnabled = false }
            proRAWActive = false
            lock.withLock { lockedProRAWActive = false }
            let nonProRAWBayer = output.availableRawPhotoPixelFormatTypes.filter {
                !AVCapturePhotoOutput.isAppleProRAWPixelFormat($0) && AVCapturePhotoOutput.isBayerRAWPixelFormat($0)
            }
            dims48 = nil
            if let d12 = dims12, (output.maxPhotoDimensions.width != d12.width || output.maxPhotoDimensions.height != d12.height) {
                output.maxPhotoDimensions = d12
            }
            // Disable ZSL/Responsive/FastCapture in reverse dependency order before setting maxPhotoQualityPrioritization = .speed.
            if output.isFastCapturePrioritizationEnabled {
                output.isFastCapturePrioritizationEnabled = false
            }
            if output.isResponsiveCaptureEnabled {
                output.isResponsiveCaptureEnabled = false
            }
            if output.isZeroShutterLagEnabled {
                output.isZeroShutterLagEnabled = false
            }
            if output.isDepthDataDeliveryEnabled {
                output.isDepthDataDeliveryEnabled = false
            }
            if output.maxPhotoQualityPrioritization != .speed {
                output.maxPhotoQualityPrioritization = .speed
            }
            Self.log.info("configureRaw[SystemA-Bayer] dev=\(d.deviceType.rawValue, privacy: .public) bayer=\(!nonProRAWBayer.isEmpty) fmts=\(nonProRAWBayer.map(Self.fourCC).joined(separator: ","), privacy: .public) maxBracket=\(self.output.maxBracketedCapturePhotoCount) dims12=\(self.dims12.map { "\($0.width)x\($0.height)" } ?? "nil", privacy: .public)")
            return
        }

        let hasBayerInitial = output.availableRawPhotoPixelFormatTypes.contains {
            !AVCapturePhotoOutput.isAppleProRAWPixelFormat($0) && AVCapturePhotoOutput.isBayerRAWPixelFormat($0)
        }
        let enableProRAW = output.isAppleProRAWSupported && (mode.proRAW || !hasBayerInitial)
        if output.isAppleProRAWEnabled != enableProRAW { output.isAppleProRAWEnabled = enableProRAW }
        let rawTypes = output.availableRawPhotoPixelFormatTypes
        let hasBayer = rawTypes.contains {
            !AVCapturePhotoOutput.isAppleProRAWPixelFormat($0) && AVCapturePhotoOutput.isBayerRAWPixelFormat($0)
        }
        proRAWActive = output.isAppleProRAWEnabled
            && rawTypes.contains(where: AVCapturePhotoOutput.isAppleProRAWPixelFormat)
        lock.withLock { lockedProRAWActive = proRAWActive }
        let isExplicitBayerBurst = !proRAWActive && hasBayer && mode.bayerBurst
        let isDefinitiveBayerCapable = DefinitiveEngine.isActive && !virtual && hasBayer
            && output.maxBracketedCapturePhotoCount >= 2 && mode == .pureRAW
        let bayerBurstConfigured = isExplicitBayerBurst || isDefinitiveBayerCapable
        let allow48MPDims = proRAWActive && !virtual && (!DefinitiveEngine.isActive || mode == .proRAW48)
        dims48 = allow48MPDims ? dims.filter { mp($0) >= 40_000_000 }.max { mp($0) < mp($1) } : nil
        if let maximum = dims48 ?? dims12, (output.maxPhotoDimensions.width != maximum.width || output.maxPhotoDimensions.height != maximum.height) {
            output.maxPhotoDimensions = maximum
        }
        // Never allow Fast Capture Prioritization to degrade Deep Fusion / Photonic Engine optical texture!
        if output.isFastCapturePrioritizationEnabled {
            output.isFastCapturePrioritizationEnabled = false
        }
        // CRITICAL iOS rule: isDepthDataDeliveryEnabled MUST stay disabled for Bayer RAW bursts and 48MP formats!
        let is48MPConfigured = (dims48 != nil) && (mode == .proRAW48 || !DefinitiveEngine.isActive)
        let wantsDepth = DefinitiveEngine.isActive && CapturePolicyPlanner.shouldEnablePhotoOutputDepthDelivery(
            outputSupportsDepth: output.isDepthDataDeliverySupported,
            bayerBurstConfigured: bayerBurstConfigured,
            is48MPConfigured: is48MPConfigured
        )
        if output.isDepthDataDeliveryEnabled != wantsDepth {
            if !wantsDepth || output.isDepthDataDeliverySupported {
                output.isDepthDataDeliveryEnabled = wantsDepth
            }
        }
        // CRITICAL iOS rule: AVCapturePhotoBracketSettings requires ZSL & Responsive Capture disabled!
        if bayerBurstConfigured {
            if output.isResponsiveCaptureEnabled { output.isResponsiveCaptureEnabled = false }
            if output.isZeroShutterLagEnabled { output.isZeroShutterLagEnabled = false }
        } else {
            if output.isZeroShutterLagSupported && !output.isZeroShutterLagEnabled {
                output.isZeroShutterLagEnabled = true
            }
            if output.isResponsiveCaptureSupported && !output.isResponsiveCaptureEnabled {
                output.isResponsiveCaptureEnabled = true
            }
        }
        let priority: AVCapturePhotoOutput.QualityPrioritization = (isExplicitBayerBurst && !proRAWActive) ? .speed : .quality
        if output.maxPhotoQualityPrioritization != priority { output.maxPhotoQualityPrioritization = priority }
        Self.log.info("configureRaw dev=\(d.deviceType.rawValue, privacy: .public) virtual=\(virtual) bayer=\(hasBayer) proRAW=\(self.proRAWActive) maxBracket=\(self.output.maxBracketedCapturePhotoCount) bayerBurstCfg=\(bayerBurstConfigured) depthSupported=\(self.output.isDepthDataDeliverySupported) depthEnabled=\(self.output.isDepthDataDeliveryEnabled)")
        if mode.proRAW, !proRAWActive {
            Self.log.error("fallback: no ProRAW on \(d.localizedName, privacy: .public), shooting \(hasBayer ? "Bayer RAW" : "HEIC", privacy: .public)")
        }
    }

    // MARK: - Session health

    private var observers: [NSObjectProtocol] = []
    private func observeSession() {
        guard observers.isEmpty else { return }
        let nc = NotificationCenter.default
        observers.append(nc.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: nil) { [weak self] n in
            let err = n.userInfo?[AVCaptureSessionErrorKey] as? AVError
            Self.log.error("session runtime error \(err?.localizedDescription ?? "?", privacy: .public)")
            self?.latestPreviewLock.withLock { $0 = nil }
            self?.resetZoomTransitionPhase()
            self?.queue.async {
                if let self, let inFlight = self.lock.withLock({ self.activeMultiBatchBurst }) {
                    self.abortActiveMultiBatchBurst(inFlight, reason: "session_runtime_error")
                }
            }
            self?.queue.asyncAfter(deadline: .now() + 0.5) { self?.session.startRunning() }
        })
        observers.append(nc.addObserver(forName: AVCaptureSession.interruptionEndedNotification, object: session, queue: nil) { [weak self] _ in
            self?.resume()
        })
        // Re-center AF/AE to (0.5, 0.5) ONLY when the user pans after an explicit focus tap (never during/right after
        // capture — 2.0s cooldown absorbs manual-bracket AE settling & post-tap recoil on 100mm telephoto!).
        observers.append(nc.addObserver(forName: AVCaptureDevice.subjectAreaDidChangeNotification, object: nil, queue: nil) { [weak self] note in
            guard let self else { return }
            let notifiedDevice = note.object as? AVCaptureDevice
            self.queue.async { [weak self] in
                guard let self, self.session.isRunning else { return }
                let now = ProcessInfo.processInfo.systemUptime
                let shouldReset: Bool = self.lock.withLock {
                    guard !self.isCapturingMultiBatchBurst else { return false }
                    guard (now - self.lastCaptureEndUptime) >= 2.0 else { return false }
                    guard self.lastFocusTap != nil else { return false }
                    return true
                }
                guard shouldReset else { return }
                guard let dev = self.input?.device else { return }
                if let notifiedDevice, notifiedDevice !== dev { return }
                guard (try? dev.lockForConfiguration()) != nil else { return }
                let center = CGPoint(x: 0.5, y: 0.5)
                if dev.isFocusPointOfInterestSupported {
                    let poi = dev.focusPointOfInterest
                    let needsFocusReset = abs(poi.x - 0.5) > 0.01 || abs(poi.y - 0.5) > 0.01
                        || (dev.isFocusModeSupported(.continuousAutoFocus) && dev.focusMode != .continuousAutoFocus)
                    if needsFocusReset {
                        dev.focusPointOfInterest = center
                        if dev.isFocusModeSupported(.continuousAutoFocus) {
                            dev.focusMode = .continuousAutoFocus
                        }
                    }
                } else if dev.isFocusModeSupported(.continuousAutoFocus) && dev.focusMode != .continuousAutoFocus {
                    dev.focusMode = .continuousAutoFocus
                }
                if dev.isExposurePointOfInterestSupported {
                    let poi = dev.exposurePointOfInterest
                    let needsExpReset = abs(poi.x - 0.5) > 0.01 || abs(poi.y - 0.5) > 0.01
                        || (dev.isExposureModeSupported(.continuousAutoExposure) && dev.exposureMode != .continuousAutoExposure)
                    if needsExpReset {
                        dev.exposurePointOfInterest = center
                        if dev.isExposureModeSupported(.continuousAutoExposure) {
                            dev.exposureMode = .continuousAutoExposure
                        }
                    }
                } else if dev.isExposureModeSupported(.continuousAutoExposure) && dev.exposureMode != .continuousAutoExposure {
                    dev.exposureMode = .continuousAutoExposure
                }
                if dev.isSubjectAreaChangeMonitoringEnabled {
                    dev.isSubjectAreaChangeMonitoringEnabled = false
                }
                dev.unlockForConfiguration()
                self.lock.withLock { self.lastFocusTap = nil }
            }
        })
    }

    private static func freeSpaceMB() -> Int? {
        let now = ProcessInfo.processInfo.systemUptime
        if let hit = freeSpaceLock.withLock({ cachedFreeSpace }), now - hit.time < 30.0 {
            return hit.mb
        }
        let v = try? URL.documentsDirectory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        guard let mb = v?.volumeAvailableCapacityForImportantUsage.map({ Int($0 / 1_048_576) }) else { return nil }
        freeSpaceLock.withLock { cachedFreeSpace = (mb, now) }
        return mb
    }

    private static func fourCC(_ t: OSType) -> String {
        String(bytes: [24, 16, 8, 0].map { UInt8(truncatingIfNeeded: t >> $0) }, encoding: .ascii) ?? "\(t)"
    }

    private func fail(_ message: String) {
        resetZoomTransitionPhase()
        DispatchQueue.main.async { self.error = message }
    }

    fileprivate static let log = Logger(subsystem: "bettercam", category: "capture")

    private static func zoom(_ d: AVCaptureDevice, relativeTo wide: AVCaptureDevice) -> Double {
        func halfTan(_ x: AVCaptureDevice) -> Double { tan(Double(x.activeFormat.videoFieldOfView) * .pi / 360) }
        return halfTan(wide) / halfTan(d)
    }

    // MARK: - System A Multi-Batch Manual-Exposure Bayer Burst (4f Instant Default / Opt-In Night Stack)

    private func setBurstCaptureState(active: Bool, progress: Double) {
        let clampedProgress = active ? max(0.0, min(1.0, progress)) : 0.0
        DispatchQueue.main.async {
            if self.isNightStackBurstActive != active {
                self.isNightStackBurstActive = active
            }
            if self.burstCaptureProgress != clampedProgress {
                self.burstCaptureProgress = clampedProgress
            }
        }
    }

    private func startMultiBatchBayerBurst(
        stop: Stop,
        device: AVCaptureDevice,
        bayerFormat: OSType,
        cropFactor: Double,
        orientation: OrientationMonitor.DeviceOrientation,
        pressed: TimeInterval,
        filter: String,
        exposure: Double,
        padTone: Float,
        padColor: Float,
        afWaitMs: Double,
        earlySnapID: Int64? = nil,
        shutterPrePulsed: Bool = false,
        telemetry: CaptureLatencyTelemetry
    ) {
        let (claimed, nightStack): (Bool, Bool) = lock.withLock {
            guard !isCapturingMultiBatchBurst, activeMultiBatchBurst == nil else {
                captureReservationActive = false
                return (false, lockedNightStackEnabled)
            }
            captureReservationActive = false
            isCapturingMultiBatchBurst = true
            return (true, lockedNightStackEnabled)
        }
        guard claimed else {
            cancelProvisional(forKey: earlySnapID)
            updateBusy()
            return
        }
        updateBusy()

        // Ensure physical sensor stays at videoZoomFactor == 1.0 (required by Apple AVFoundation for Bayer RAW).
        let safeZoom = clampedVideoZoomFactor(1.0, for: device)
        if abs(device.videoZoomFactor - safeZoom) > 0.001, (try? device.lockForConfiguration()) != nil {
            if device.isRampingVideoZoom { device.cancelVideoZoomRamp() }
            device.videoZoomFactor = safeZoom
            device.unlockForConfiguration()
        }

        let constituent = DefinitiveCaptureEngine.constituentTag(for: device)
        let decision = meteringEngine.evaluateExposure(
            for: device,
            constituent: constituent,
            focalMM: stop.focalMM,
            isNightStackEnabled: nightStack,
            isShutterCapture: true
        )

        let cal = DefinitiveCaptureEngine.readCalibration(
            device: device,
            ultraWideFocalMM: ultraWideFocalMM,
            wideNativeFocalMM: Self.wideNativeFocalMM,
            teleNativeFocalMM: teleActualFocalMM,
            virtualWideFactor: 1.0,
            virtualTeleFactor: nil
        )
        let world = captureEngineV9.evaluateWorldState(
            requestedFocalMM: stop.focalMM,
            actualConstituent: constituent,
            videoZoomFactor: 1.0,
            softwareCrop: cropFactor,
            is48MPReadout: false,
            calibration: cal,
            aperture: max(1.4, Double(device.lensAperture)),
            exposureSec: max(1e-5, decision.shutterSec),
            iso: max(25.0, decision.iso),
            focusModeRaw: device.focusMode.rawValue,
            isAdjustingFocus: device.isAdjustingFocus,
            lensPosition: device.lensPosition,
            userIntent: .pureBayerBurst
        )

        let requested = ProcessInfo.processInfo.systemUptime
        let (curGen, focusPt, previewTier): (Int, [Double]?, Int) = lock.withLock {
            let g = generation
            let tier = v9PreviewTier
            guard let tap = lastFocusTap, tap.generation == g, requested - tap.time < 12 else {
                return (g, nil, tier)
            }
            let x = Double(tap.point.x), y = Double(tap.point.y)
            switch orientation {
            case .portrait:           return (g, [x, y], tier)
            case .portraitUpsideDown: return (g, [1 - x, 1 - y], tier)
            case .landscapeLeft:      return (g, [y, 1 - x], tier)
            case .landscapeRight:     return (g, [1 - y, x], tier)
            }
        }

        let aperture = max(1.4, device.lensAperture)
        let lensPos = device.lensPosition
        let afSettled = !device.isAdjustingFocus
        let targetFrames = max(1, decision.burstFrameCount)
        let maxPerBatch = max(1, output.maxBracketedCapturePhotoCount)
        let willUseManualBracket = targetFrames >= 2
            && maxPerBatch >= 2
            && !output.isZeroShutterLagEnabled
            && !output.isResponsiveCaptureEnabled
            && !output.isDepthDataDeliveryEnabled

        // Default 4f captures stay instant (isNightStackBurstActive = false, progress = 0.0);
        // opt-in >4f Night Stack bursts drive the smooth amber progress ring.
        if targetFrames > 4 {
            setBurstCaptureState(active: true, progress: 0.08)
        } else {
            setBurstCaptureState(active: false, progress: 0.0)
        }

        let hudTelemetry = meteringEngine.makeHUDTelemetry(
            focalMM: stop.focalMM,
            lensTag: constituent.rawValue,
            cropFactor: cropFactor,
            decision: decision,
            isProRAWFallback: false
        )
        lock.withLock { lastSystemABurstFrames = targetFrames }
        publishSystemATelemetry(hudTelemetry, force: true)
        Task { @MainActor in DefinitiveEngineStatus.shared.updateCaptureMode("bayerBurst") }

        Self.log.info("SystemA BayerBurst start lens=\(constituent.rawValue, privacy: .public) focal=\(Int(stop.focalMM.rounded()))mm crop=\(String(format: "%.2f", cropFactor))x target=\(targetFrames)f maxBatch=\(maxPerBatch) shutter=1/\(Int((1.0 / max(decision.shutterSec, 1e-5)).rounded()))s ISO=\(Int(decision.iso.rounded())) hiBias=\(String(format: "%+.2f", decision.highlightBiasEV))EV BV=\(String(format: "%.2f", decision.bv)) regime=\(decision.regimeName, privacy: .public)")

        // ATOMIC ZERO-FLASH CAPTURE (iOS 26.5 SDK verified):
        //   - Default single-batch 4f (`targetFrames <= maxPerBatch`): NEVER call `meteringEngine.lockForBurst`,
        //     `device.setExposureModeCustom`, `device.exposureMode = .locked`, or `setWhiteBalanceModeLocked`!
        //     Snapshot clamped `(duration, ISO)` and fire the single atomic 4f manual bracket directly on `queue` (0ms lock!).
        //   - Opt-in `NIGHT STACK` (`targetFrames > maxPerBatch`, 12–16f): NEVER touch `exposureMode` or `whiteBalanceMode`!
        //     Lock ONLY `device.focusMode = .locked` before Batch 1 and restore ONLY `focusMode = .continuousAutoFocus` on finish.
        telemetry.recordLockStart()
        let fmtMinDur = device.activeFormat.minExposureDuration
        let fmtMaxDur = device.activeFormat.maxExposureDuration
        var clampedDur = CMTimeMakeWithSeconds(max(1e-5, decision.shutterSec), preferredTimescale: 1_000_000)
        if fmtMinDur.isNumeric && fmtMaxDur.isNumeric && CMTimeCompare(fmtMinDur, fmtMaxDur) <= 0 {
            clampedDur = CMTimeMinimum(CMTimeMaximum(clampedDur, fmtMinDur), fmtMaxDur)
        }
        let clampedISO = max(device.activeFormat.minISO, min(device.activeFormat.maxISO, decision.iso))
        // Always lock current lens position on Telephoto (even 4f brackets!) and multi-batch Night Stack bursts
        // so OIS/AE transients during capture never trigger post-capture Telephoto defocus!
        let lockFocusOnly = (constituent == .tele) || (willUseManualBracket && (targetFrames > maxPerBatch))

        if lockFocusOnly,
           device.isFocusModeSupported(.locked),
           (try? device.lockForConfiguration()) != nil {
            if device.isLockingFocusWithCustomLensPositionSupported {
                device.setFocusModeLocked(lensPosition: AVCaptureDevice.currentLensPosition, completionHandler: nil)
            } else if device.focusMode != .locked {
                device.focusMode = .locked
            }
            device.unlockForConfiguration()
        }
        telemetry.recordLockEnd()

        guard self.session.isRunning, self.input?.device === device else {
            if lockFocusOnly, self.input?.device === device,
               device.isFocusModeSupported(.continuousAutoFocus),
               device.focusMode != .continuousAutoFocus,
               (try? device.lockForConfiguration()) != nil {
                device.focusMode = .continuousAutoFocus
                device.unlockForConfiguration()
            }
            self.lock.withLock {
                self.isCapturingMultiBatchBurst = false
                self.activeMultiBatchBurst = nil
            }
            self.cancelProvisional(forKey: earlySnapID)
            self.setBurstCaptureState(active: false, progress: 0.0)
            self.updateBusy()
            return
        }

        let burstID: Int64 = self.lock.withLock {
            let id = self.nextMultiBatchBurstID
            self.nextMultiBatchBurstID += 1
            return id
        }
        let burst = MultiBatchBayerBurst(
            burstID: burstID,
            totalTargetFrames: targetFrames,
            maxPerBatch: maxPerBatch,
            bayerFormat: bayerFormat,
            lockedDuration: clampedDur,
            lockedISO: clampedISO,
            decision: decision,
            constituent: constituent,
            cropFactor: cropFactor,
            focalMM: stop.focalMM,
            lensTag: constituent.rawValue,
            aperture: aperture,
            lensPosition: lensPos,
            afWaitMs: afWaitMs,
            afSettled: afSettled,
            world: world,
            filter: filter,
            exposure: exposure,
            padTone: padTone,
            padColor: padColor,
            orientation: orientation,
            focusPoint: focusPt,
            pressed: pressed,
            generation: curGen,
            previewTier: previewTier,
            device: device,
            earlySnapID: earlySnapID,
            shutterPulsed: shutterPrePulsed,
            telemetry: telemetry,
            lockFocusOnly: lockFocusOnly
        )
        self.lock.withLock {
            self.activeMultiBatchBurst = burst
            if let earlyID = earlySnapID {
                if let readyPreview = self.shutterPreviews.removeValue(forKey: earlyID) {
                    burst.preview = readyPreview
                }
                if let readyDiag = self.diagnosticFrames.removeValue(forKey: earlyID) {
                    burst.diagnosticFrame = readyDiag
                }
                if burst.preview == nil || (Diagnostics.enabled && burst.diagnosticFrame == nil) {
                    self.multiBatchIDMap[earlyID] = burst
                }
            }
        }
        self.fireNextBayerBatch(burst)
    }

    private func fireNextBayerBatch(_ burst: MultiBatchBayerBurst) {
        let shouldFire: Int = lock.withLock {
            guard !burst.finalized, !burst.abortedEarly, burst.remainingFramesToFire > 0 else { return 0 }
            return min(burst.remainingFramesToFire, burst.maxPerBatch)
        }
        guard shouldFire > 0, session.isRunning else {
            finishMultiBatchBayerBurst(burst)
            return
        }

        // For chained >4f Night Stack bursts ONLY, keep focus locked across chained brackets without touching AE/AWB.
        if burst.lockFocusOnly,
           burst.device.isFocusModeSupported(.locked),
           burst.device.focusMode != .locked,
           (try? burst.device.lockForConfiguration()) != nil {
            if burst.device.isLockingFocusWithCustomLensPositionSupported {
                burst.device.setFocusModeLocked(lensPosition: AVCaptureDevice.currentLensPosition, completionHandler: nil)
            } else {
                burst.device.focusMode = .locked
            }
            burst.device.unlockForConfiguration()
        }

        if let conn = output.connection(with: .video) {
            let angle = burst.orientation.captureRotationAngle(isFront: false)
            if conn.isVideoRotationAngleSupported(angle) { conn.videoRotationAngle = angle }
            if conn.isVideoMirroringSupported { conn.automaticallyAdjustsVideoMirroring = false; conn.isVideoMirrored = false }
        }

        let bracketAllowed = shouldFire >= 2
            && output.maxBracketedCapturePhotoCount >= 2
            && !output.isZeroShutterLagEnabled
            && !output.isResponsiveCaptureEnabled
            && !output.isDepthDataDeliveryEnabled

        let settings: AVCapturePhotoSettings
        let actualBatchCount: Int
        if bracketAllowed {
            actualBatchCount = min(shouldFire, output.maxBracketedCapturePhotoCount)
            let bracketSettings: [AVCaptureBracketedStillImageSettings] = (0..<actualBatchCount).map { _ in
                AVCaptureManualExposureBracketedStillImageSettings.manualExposureSettings(
                    exposureDuration: burst.lockedDuration,
                    iso: burst.lockedISO
                )
            }
            let s = AVCapturePhotoBracketSettings(
                rawPixelFormatType: burst.bayerFormat,
                processedFormat: nil,
                bracketedSettings: bracketSettings
            )
            s.photoQualityPrioritization = .speed
            if output.isLensStabilizationDuringBracketedCaptureSupported {
                s.isLensStabilizationEnabled = Self.shouldEnableBracketOISForCapture(
                    shutterSec: burst.lockedDuration.seconds,
                    constituent: burst.constituent
                )
            }
            applySafeMaxPhotoDimensions(dims12, to: s, device: burst.device)
            s.isDepthDataDeliveryEnabled = false
            applyOptionalCalibrationDelivery(to: s)
            settings = s
        } else {
            actualBatchCount = 1
            let s = AVCapturePhotoSettings(rawPixelFormatType: burst.bayerFormat)
            s.photoQualityPrioritization = .speed
            applySafeMaxPhotoDimensions(dims12, to: s, device: burst.device)
            s.isDepthDataDeliveryEnabled = false
            applyOptionalCalibrationDelivery(to: s)
            settings = s
        }

        let uid = settings.uniqueID
        let (batchNum, remainingAfter) = lock.withLock { () -> (Int, Int) in
            burst.remainingFramesToFire = max(0, burst.remainingFramesToFire - actualBatchCount)
            burst.firedBatches += 1
            burst.activeBatchUniqueIDs.insert(uid)
            burst.allBatchUniqueIDs.append(uid)
            burst.batchExpectedCounts[uid] = actualBatchCount
            burst.batchReceivedCounts[uid] = 0
            multiBatchIDMap[uid] = burst
            if burst.primaryUniqueID == nil {
                burst.primaryUniqueID = uid
                if burst.earlySnapID == nil && burst.preview == nil {
                    pendingSnapRequest = (uid, burst.orientation, burst.cropFactor)
                }
            }
            return (burst.firedBatches, burst.remainingFramesToFire)
        }

        readiness.startTrackingCaptureRequest(using: settings)
        Self.log.info("SystemA BayerBurst batch#\(batchNum) uid=\(uid) count=\(actualBatchCount) remaining=\(remainingAfter) fmt=\(Self.fourCC(burst.bayerFormat), privacy: .public) shutter=\(String(format: "%.5f", burst.lockedDuration.seconds))s ISO=\(Int(burst.lockedISO.rounded()))")
        burst.telemetry.recordCapturePhotoCalled(frameCount: burst.totalTargetFrames)
        lock.withLock {
            pendingVFResumeTelemetry = burst.telemetry
        }
        output.capturePhoto(with: settings, delegate: self)
    }

    private func handleMultiBatchBayerFrame(
        id: Int64,
        burst: MultiBatchBayerBurst,
        photo: AVCapturePhoto,
        error: Error?,
        callback: TimeInterval
    ) {
        let dur = max(1e-4, burst.lockedDuration.seconds)
        let photoPTSRaw = photo.timestamp.seconds
        let hasExactPTS = photo.timestamp.isValid && photoPTSRaw.isFinite && photoPTSRaw > 0 && abs(photoPTSRaw - callback) < 5.0

        let (frameIdxInBatch, needsReferencePhoto, tStart, tEnd): (Int, Bool, TimeInterval, TimeInterval) = lock.withLock {
            let idx = burst.batchReceivedCounts[id] ?? 0
            let needsRef = (burst.referencePhoto == nil)
            if hasExactPTS {
                return (idx, needsRef, photoPTSRaw - dur, photoPTSRaw)
            }
            let starts = burst.batchFrameStartTimes[id]
            let ends = burst.batchFrameEndTimes[id]
            let endT: TimeInterval = (ends != nil && idx < ends!.count)
                ? ends![idx]
                : (burst.exposureEndTimes[id] ?? callback)
            var startT: TimeInterval = (starts != nil && idx < starts!.count)
                ? starts![idx]
                : (burst.exposureStartTimes[id] ?? (endT - dur))
            if startT > endT || (endT - startT) > max(0.5, dur * 4.0) {
                startT = endT - dur
            }
            return (idx, needsRef, startT, endT)
        }

        let frameGyro = meteringEngine.integratedGyroRate(from: tStart, to: tEnd)
        let photoCalibration = photo.cameraCalibrationData

        let progressUpdate: Double?
        if error == nil, let pb = photo.pixelBuffer {
            // Defer ~20MB photo.fileDataRepresentation() OFF AVFoundation's photo delegate queue so frame 0
            // NEVER stalls frames 1, 2, 3! Retain the immutable AVCapturePhoto and flatten on systemAFinalizeQueue.
            let dims: CMVideoDimensions? = needsReferencePhoto ? photo.resolvedSettings.rawPhotoDimensions : nil
            let exif: [String: Any]? = needsReferencePhoto ? (photo.metadata[kCGImagePropertyExifDictionary as String] as? [String: Any]) : nil
            let rawFrame = BayerBurstEngine.RawFrame(
                pixelBuffer: pb,
                dngData: nil,
                gyroRadPerSec: frameGyro,
                exposureDurationSec: burst.lockedDuration.seconds,
                iso: burst.lockedISO,
                timestamp: tEnd
            )
            progressUpdate = lock.withLock {
                burst.batchReceivedCounts[id, default: 0] += 1
                if burst.referencePhoto == nil {
                    burst.referencePhoto = photo
                    burst.referenceFrameIndex = burst.collectedFrames.count
                }
                if burst.referenceCalibrationData == nil, let photoCalibration {
                    burst.referenceCalibrationData = photoCalibration
                }
                burst.collectedFrames.append(rawFrame)
                if burst.firstFrameDims == nil, let dims { burst.firstFrameDims = dims }
                if burst.firstFrameExif == nil, let exif { burst.firstFrameExif = exif }

                // Keep `isCapturingMultiBatchBurst` armed until `didFinishCaptureFor` of the final batch!
                if burst.totalTargetFrames > 4 && !burst.finalized && !burst.abortedEarly {
                    return max(0.08, min(1.0, Double(burst.collectedFrames.count) / Double(max(1, burst.totalTargetFrames))))
                }
                return nil
            }
        } else {
            Self.log.error("SystemA BayerBurst frame error uid=\(id) idx=\(frameIdxInBatch): \(error?.localizedDescription ?? "nil pixelBuffer", privacy: .public)")
            lock.withLock {
                burst.batchReceivedCounts[id, default: 0] += 1
            }
            progressUpdate = nil
        }
        if let progressUpdate {
            setBurstCaptureState(active: true, progress: progressUpdate)
        }
    }

    private func abortActiveMultiBatchBurst(_ burst: MultiBatchBayerBurst, reason: String) {
        let shouldFinish = lock.withLock { () -> Bool in
            // Record all in-flight batch uniqueIDs so late AVFoundation `didFinishCaptureFor(..., error:)`
            // callbacks after abort NEVER fall through and pop a spurious "couldn't be captured" alert.
            for uid in burst.allBatchUniqueIDs {
                abortedMultiBatchIDs.insert(uid)
            }
            for uid in burst.activeBatchUniqueIDs {
                abortedMultiBatchIDs.insert(uid)
            }
            guard !burst.finalized else { return false }
            burst.abortedEarly = true
            burst.remainingFramesToFire = 0
            return true
        }
        guard shouldFinish else { return }
        Self.log.notice("SystemA BayerBurst aborted (\(reason, privacy: .public))")
        finishMultiBatchBayerBurst(burst)
    }

    private func finishMultiBatchBayerBurst(_ burst: MultiBatchBayerBurst) {
        let snapshot: (
            frames: [BayerBurstEngine.RawFrame],
            referencePhoto: AVCapturePhoto?,
            referenceFrameIndex: Int,
            referenceCalibration: AVCameraCalibrationData?,
            preview: CGImage?,
            diagFrame: Diagnostics.Frame?,
            logicalID: Int64,
            firstDims: CMVideoDimensions?,
            firstExif: [String: Any]?,
            shouldRestoreExposure: Bool,
            wasAbortedEarly: Bool
        )? = lock.withLock {
            guard !burst.finalized else { return nil }
            burst.finalized = true
            let needRestore = !burst.exposureRestored
            burst.exposureRestored = true
            isCapturingMultiBatchBurst = false
            lastCaptureEndUptime = ProcessInfo.processInfo.systemUptime
            if activeMultiBatchBurst === burst { activeMultiBatchBurst = nil }
            for uid in burst.allBatchUniqueIDs {
                multiBatchIDMap.removeValue(forKey: uid)
            }
            if let earlyID = burst.earlySnapID {
                multiBatchIDMap.removeValue(forKey: earlyID)
            }
            let logicalID = burst.primaryUniqueID ?? burst.burstID
            let prev = burst.preview
                ?? burst.earlySnapID.flatMap { shutterPreviews.removeValue(forKey: $0) }
                ?? burst.primaryUniqueID.flatMap { shutterPreviews.removeValue(forKey: $0) }
            let diag = burst.diagnosticFrame
                ?? burst.earlySnapID.flatMap { diagnosticFrames.removeValue(forKey: $0) }
                ?? burst.primaryUniqueID.flatMap { diagnosticFrames.removeValue(forKey: $0) }
            let refPhoto = burst.referencePhoto
            let refIdx = burst.referenceFrameIndex ?? 0
            let refCal = burst.referenceCalibrationData ?? refPhoto?.cameraCalibrationData
            let collected = burst.collectedFrames
            let wasAborted = burst.abortedEarly
            burst.collectedFrames.removeAll(keepingCapacity: false)
            burst.referencePhoto = nil
            burst.referenceCalibrationData = nil
            return (collected, refPhoto, refIdx, refCal, prev, diag, logicalID, burst.firstFrameDims, burst.firstFrameExif, needRestore, wasAborted)
        }
        guard let snapshot else { return }

        // Hold focus .locked for 220ms after Telephoto / multi-batch burst finishes so live AE & OIS transients
        // settle cleanly before restoring .continuousAutoFocus (eliminates 100mm post-capture defocus!).
        if burst.lockFocusOnly && snapshot.shouldRestoreExposure {
            let targetDevice = burst.device
            let burstGen = burst.generation
            queue.asyncAfter(deadline: .now() + 0.22) { [weak self, weak targetDevice] in
                guard let self, let targetDevice, self.session.isRunning, self.input?.device === targetDevice else { return }
                let canRestore = self.lock.withLock {
                    self.generation == burstGen && !self.isCapturingMultiBatchBurst
                }
                guard canRestore else { return }
                if targetDevice.isFocusModeSupported(.continuousAutoFocus),
                   targetDevice.focusMode != .continuousAutoFocus,
                   (try? targetDevice.lockForConfiguration()) != nil {
                    targetDevice.focusMode = .continuousAutoFocus
                    targetDevice.unlockForConfiguration()
                }
            }
        }
        setBurstCaptureState(active: false, progress: 0.0)

        guard !snapshot.frames.isEmpty, snapshot.referencePhoto != nil else {
            cancelProvisional(forKey: burst.earlySnapID, fallbackKey: burst.primaryUniqueID)
            if !snapshot.wasAbortedEarly {
                fail("The photo couldn't be captured. Try again.")
            }
            updateBusy()
            return
        }
        guard onCapture != nil || onFinalizeProvisionalCapture != nil else {
            cancelProvisional(forKey: burst.earlySnapID, fallbackKey: burst.primaryUniqueID)
            updateBusy()
            return
        }

        var mergeFramesStorage: [BayerBurstEngine.RawFrame]? = snapshot.frames
        var refPhotoBox: AVCapturePhoto? = snapshot.referencePhoto
        let refIdx = snapshot.referenceFrameIndex
        let logicalID = snapshot.logicalID
        let calDistortionTable = snapshot.referenceCalibration?.lensDistortionLookupTable
        let calDistortionCenter = snapshot.referenceCalibration?.lensDistortionCenter
        let calRefDims = snapshot.referenceCalibration?.intrinsicMatrixReferenceDimensions
        let mergeMeta = BayerBurstEngine.MergeMetadata(
            effectiveFocalMM: burst.focalMM,
            lensTag: burst.lensTag,
            cropFactor: burst.cropFactor,
            highlightBiasEV: burst.decision.highlightBiasEV,
            baselineExposureEV: burst.decision.baselineExposureRecoveryEV,
            iso: burst.lockedISO,
            exposureDurationSec: burst.lockedDuration.seconds,
            isDarkSurroundHighlightProtection: burst.decision.isDarkSurroundHighlightProtection,
            wbGains: burst.decision.wbGains,
            bv: burst.decision.bv,
            lensDistortionLookupTable: calDistortionTable,
            lensDistortionCenter: calDistortionCenter,
            calibrationReferenceDimensions: calRefDims
        )

        // Increment bounded background merge counter and IMMEDIATELY re-arm shutter (when inFlightMergeCount < maxInFlightMerges)!
        lock.withLock {
            inFlightMergeCount += 1
            _ = writing.insert(logicalID)
        }
        updateBusy()

        // Run deferred DNG serialization + patch/mergeV2 + finalization on dedicated serial `.utility` queue
        // completely detached from AVFoundation's photo delegate queue, sessionQueue (`queue`), and MainActor!
        systemAFinalizeQueue.async { [weak self] in
            guard let self else { return }
            defer {
                self.lock.withLock {
                    self.inFlightMergeCount = max(0, self.inFlightMergeCount - 1)
                    _ = self.writing.remove(logicalID)
                }
                self.updateBusy()
            }

            let mergeStart = ProcessInfo.processInfo.systemUptime
            let mergeOutcome: (result: BayerBurstEngine.MergeResult?, missingRef: Bool) = autoreleasepool {
                let refDNG = refPhotoBox?.fileDataRepresentation()
                refPhotoBox = nil
                guard let refDNG, var frames = mergeFramesStorage, refIdx >= 0, refIdx < frames.count else {
                    mergeFramesStorage = nil
                    return (nil, true)
                }
                let res: BayerBurstEngine.MergeResult?
                if frames.count == 1 {
                    res = BayerBurstEngine.patchDNGMetadataOnly(
                        referenceDNG: refDNG,
                        metadata: mergeMeta,
                        referenceGyroRadPerSec: max(0.0, frames[0].gyroRadPerSec),
                        pixelBuffer: frames[0].pixelBuffer
                    )
                } else {
                    let f0 = frames[refIdx]
                    frames[refIdx] = BayerBurstEngine.RawFrame(
                        pixelBuffer: f0.pixelBuffer,
                        dngData: refDNG,
                        gyroRadPerSec: f0.gyroRadPerSec,
                        exposureDurationSec: f0.exposureDurationSec,
                        iso: f0.iso,
                        timestamp: f0.timestamp
                    )
                    res = BayerBurstEngine.mergeV2(frames: frames, metadata: mergeMeta)
                }
                // Immediately release all RAW CVPixelBuffer / IOSurface handles right after mergeV2!
                frames.removeAll(keepingCapacity: false)
                mergeFramesStorage = nil
                return (res, false)
            }
            let mergeMs = (ProcessInfo.processInfo.systemUptime - mergeStart) * 1000.0

            if mergeOutcome.missingRef {
                self.cancelProvisional(forKey: burst.earlySnapID, fallbackKey: burst.primaryUniqueID)
                self.fail("The photo couldn't be captured. Try again.")
                return
            }
            guard let result = mergeOutcome.result else {
                self.cancelProvisional(forKey: burst.earlySnapID, fallbackKey: burst.primaryUniqueID)
                self.fail("The photo couldn't be merged. Try again.")
                return
            }
            burst.telemetry.recordMerge(ms: mergeMs, frameCount: result.framesCaptured)

            let deliveredAt = ProcessInfo.processInfo.systemUptime
            let exifExpT = (snapshot.firstExif?[kCGImagePropertyExifExposureTime as String] as? NSNumber)?.doubleValue
            let exifISOArr = snapshot.firstExif?[kCGImagePropertyExifISOSpeedRatings as String] as? [Any]
            let exifISO = (exifISOArr?.first as? NSNumber)?.floatValue
            let exifFNum = (snapshot.firstExif?[kCGImagePropertyExifFNumber as String] as? NSNumber)?.floatValue

            let actualShutter = (exifExpT != nil && exifExpT! > 0) ? exifExpT! : burst.lockedDuration.seconds
            let actualISO = (exifISO != nil && exifISO! > 0) ? exifISO! : burst.lockedISO
            let actualAperture = (exifFNum != nil && exifFNum! > 0) ? exifFNum! : burst.aperture
            let actualEV100 = IlluminationEstimate.computeEV100(
                aperture: Double(actualAperture),
                exposureSec: actualShutter,
                iso: Double(actualISO)
            )
            let dimsStr = snapshot.firstDims.map { "\($0.width)x\($0.height)" } ?? "4032x3024"
            let shutterHonored = actualShutter <= max(burst.lockedDuration.seconds, 1e-5) * 1.15
            let overrideDetected = abs(log2(max(actualShutter, 1e-6) / max(burst.lockedDuration.seconds, 1e-6))) > 0.35

            let provenance = CaptureProvenanceV9(
                schemaVersion: 2,
                executionMode: "bayerBurst",
                usedCustomLockedExposure: true,
                requestedFocalMM: burst.focalMM,
                effectiveRawFocalMM: burst.world.focalLength.effectiveRawFocalMM,
                effectiveNativeMegapixels: burst.world.crop.effectiveNativeMegapixels,
                actualConstituent: burst.constituent.rawValue,
                constituentMismatch: burst.world.crop.constituentMismatch,
                effectiveCropRatio: burst.cropFactor,
                isSensorNative: burst.cropFactor <= 1.01,
                captureFormat: result.outputFormat == "Linear16" ? "linear16" : "bayerBurst",
                requestedPrioritization: "speed",
                requestedMaxShutterSec: burst.lockedDuration.seconds,
                actualShutterSec: actualShutter,
                shutterHonored: shutterHonored,
                exposureOverrideDetected: overrideDetected,
                actualISO: actualISO,
                actualAperture: actualAperture,
                physicalEV100: actualEV100,
                cameraMotionRadPerSec: result.referenceGyroRadPerSec,
                subjectMotionScore: burst.world.subjectMotion.peakBlockFlowPxPerSec,
                subjectMotionClass: burst.world.subjectMotion.subjectClass.rawValue,
                personDetected: burst.world.subjectMotion.personDetected,
                animalDetected: burst.world.subjectMotion.animalDetected,
                afSettled: burst.afSettled,
                afWaitMs: burst.afWaitMs,
                lensPositionNormalized: burst.lensPosition,
                deliveredDimensions: (result.outputWidth > 0 && result.outputHeight > 0) ? "\(result.outputWidth)x\(result.outputHeight)" : dimsStr,
                previewTier: burst.previewTier,
                rawDelivered: true,
                captureHealth: burst.afSettled ? "ok" : "afWarn",
                fallbackReason: nil,
                burstFramesCaptured: result.framesCaptured,
                burstFramesMerged: result.framesMerged,
                referenceFrameIndex: result.referenceIndex,
                highlightBiasEV: burst.decision.highlightBiasEV,
                baselineExposureEV: result.baselineExposureEV,
                softwareTag: result.softwareTag
            )

            // CRITICAL ANTI-DOUBLE-CROP RULE:
            // BayerBurstEngine.mergeV2 already writes exact centered DefaultCropOrigin & DefaultCropSize
            // into the DNG for cropFactor > 1.01 so CIRAWFilter crops ONCE.
            // Shot.crop MUST be 1.0 while provenance records effectiveCropRatio = burst.cropFactor!
            var shot = Shot(
                ext: "dng",
                crop: 1.0,
                filter: burst.filter,
                exposure: burst.exposure,
                captureID: logicalID,
                delivered: deliveredAt,
                preview: snapshot.preview,
                vfAnchor: nil,
                focusPoint: burst.focusPoint,
                captureProvenanceV9: provenance,
                padTone: burst.padTone,
                padColor: burst.padColor,
                latencyTelemetry: burst.telemetry
            )
            if Diagnostics.enabled {
                var info: [String: Any] = [
                    "captureID": logicalID,
                    "mode": Mode.pureRAW.rawValue,
                    "executionMode": "bayerBurst",
                    "lens": burst.lensTag,
                    "focalMM": burst.focalMM,
                    "cropFactor": burst.cropFactor,
                    "shotCrop": 1.0,
                    "targetFrames": burst.totalTargetFrames,
                    "framesCaptured": result.framesCaptured,
                    "framesMerged": result.framesMerged,
                    "framesRejected": result.framesRejected,
                    "outputFormat": result.outputFormat,
                    "outputDimensions": "\(result.outputWidth)x\(result.outputHeight)",
                    "gainMapApplied": result.gainMapApplied,
                    "shadingMinGain": result.shadingMinGain,
                    "shadingMaxGain": result.shadingMaxGain,
                    "dewarpApplied": result.dewarpApplied,
                    "dewarpSource": result.dewarpSource,
                    "blackLevel": result.blackLevel,
                    "bakedGainEV": result.bakedGainEV,
                    "peakViewfinderFrameMs": self.lastPeakViewfinderFrameMs,
                    "referenceIndex": result.referenceIndex,
                    "referenceGyro": result.referenceGyroRadPerSec,
                    "referenceSharpness": result.referenceSharpness,
                    "lockedShutterSec": burst.lockedDuration.seconds,
                    "lockedISO": burst.lockedISO,
                    "highlightBiasEV": burst.decision.highlightBiasEV,
                    "baselineExposureEV": result.baselineExposureEV,
                    "bv": burst.decision.bv,
                    "regime": burst.decision.regimeName,
                    "abortedEarly": burst.abortedEarly,
                    "mergeElapsedMs": result.elapsedMs,
                    "softwareTag": result.softwareTag,
                    "imageDescription": result.imageDescription,
                    "delivered": dimsStr,
                    "latencySec": deliveredAt - burst.pressed,
                ]
                if let diagFrame = snapshot.diagFrame {
                    info["preview"] = Diagnostics.plain(diagFrame.info)
                    info["previewPTS"] = diagFrame.pts
                }
                shot.diagnostic = Diagnostics.Capture(frame: snapshot.diagFrame, info: info)
            }
            let vfPeakMs = self.lastPeakViewfinderFrameMs
            let gainMapFlag = result.gainMapApplied ? "Y" : "N"
            let dewarpFlag = result.dewarpApplied ? "Y" : "N"
            let pipelineDiag = "[SystemA v3 Capture] lens=\(Int(burst.focalMM.rounded()))mm | out=\(result.outputFormat) \(result.outputWidth)x\(result.outputHeight) | GainMap=\(gainMapFlag) (\(String(format: "%.2f", result.shadingMinGain))..\(String(format: "%.2f", result.shadingMaxGain))x) | Dewarp=\(dewarpFlag) (\(result.dewarpSource)) | frames=\(result.framesCaptured)cap/\(result.framesMerged)mrg/\(result.framesRejected)rej (tgt=\(burst.totalTargetFrames)) | BL=\(String(format: "%.1f", result.blackLevel)) | bakedGain=\(String(format: "%+.2f", result.bakedGainEV))EV | BaselineEV=\(String(format: "%+.2f", result.baselineExposureEV))EV | merge=\(String(format: "%.1f", result.elapsedMs))ms | vfPeak=\(String(format: "%.1f", vfPeakMs))ms"
            Self.log.notice("\(pipelineDiag, privacy: .public)")
            #if DEBUG
            print(pipelineDiag)
            #endif

            let provisionalID = self.consumeProvisionalForDelivery(primaryKey: burst.earlySnapID, fallbackKey: burst.primaryUniqueID)
            let finalShot = shot
            let dngData = result.dngData
            if let provisionalID, let onFinalize = self.onFinalizeProvisionalCapture {
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        onFinalize(provisionalID, finalShot, dngData)
                    }
                }
            } else if let onCapture = self.onCapture {
                Task {
                    await onCapture(finalShot, dngData)
                }
            }
        }
    }

    // MARK: - AVCapturePhotoCaptureDelegate

    func photoOutput(_ output: AVCapturePhotoOutput, willCapturePhotoFor resolvedSettings: AVCaptureResolvedPhotoSettings) {
        let now = ProcessInfo.processInfo.systemUptime
        let id = resolvedSettings.uniqueID
        let (isMultiBatch, shouldPulseShutter): (Bool, Bool) = lock.withLock {
            if let burst = multiBatchIDMap[id] {
                burst.exposureStartTimes[id] = now
                burst.batchFrameStartTimes[id, default: []].append(now)
                if Diagnostics.enabled,
                   burst.diagnosticFrame == nil,
                   let frame = diagnosticFrame,
                   frame.generation == burst.generation,
                   now - frame.uptime < 1.25 {
                    burst.diagnosticFrame = frame
                }
                if !burst.shutterPulsed {
                    burst.shutterPulsed = true
                    return (true, true)
                }
                return (true, false)
            }
            guard let request = pending[id] else { return (false, true) }
            if Diagnostics.enabled,
               diagnosticFrames[id] == nil,
               let frame = diagnosticFrame,
               frame.generation == request.generation,
               now - frame.uptime < 1.25 {
                diagnosticFrames[id] = frame
            }
            // Fire shutter flash/haptic strictly ONCE per capture request (even on multi-frame Bayer bursts!)
            guard pulsedShutters.insert(id).inserted else { return (false, false) }
            return (false, !request.isSport || request.isSportGroupPrimary)
        }
        _ = isMultiBatch
        if shouldPulseShutter {
            DispatchQueue.main.async { self.shutterCount += 1 }
        }
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didCapturePhotoFor resolvedSettings: AVCaptureResolvedPhotoSettings) {
        let now = ProcessInfo.processInfo.systemUptime
        let id = resolvedSettings.uniqueID
        let isMultiBatch: Bool = lock.withLock {
            guard let burst = multiBatchIDMap[id] else {
                return abortedMultiBatchIDs.contains(id)
            }
            burst.exposureEndTimes[id] = now
            burst.batchFrameEndTimes[id, default: []].append(now)
            if burst.remainingFramesToFire == 0 {
                burst.telemetry.recordBracketEnd(at: now, frameCount: burst.totalTargetFrames)
            }
            // Keep `isCapturingMultiBatchBurst = true` until `didFinishCaptureFor` of the final batch so
            // back-to-back taps, focus(at:), prepareSettings, and live metering NEVER collide with AVFoundation.
            return true
        }
        if isMultiBatch {
            return
        }
        if let request = lock.withLock({ sensorTimes[id] = now; return pending[id] }) {
            Self.log.info("capture \(id) request to sensor callback \((now - request.requested) * 1000) ms")
        }
        if DefinitiveEngine.isActive {
            queue.async { [weak self] in
                guard let self, let dev = self.input?.device else { return }
                guard !self.lock.withLock({ self.isCapturingMultiBatchBurst }) else { return }
                self.captureEngineV9.restoreContinuousAutoExposure(on: dev)
            }
        }
    }

    private func buildV9Provenance(
        meta: V9PendingCaptureMeta,
        exif: [String: Any]?,
        dims: CMVideoDimensions,
        rawDelivered: Bool
    ) -> CaptureProvenanceV9 {
        let expT = (exif?[kCGImagePropertyExifExposureTime as String] as? NSNumber)?.doubleValue
        let isoArr = exif?[kCGImagePropertyExifISOSpeedRatings as String] as? [Any]
        let isoVal = (isoArr?.first as? NSNumber)?.floatValue
        let fNum = (exif?[kCGImagePropertyExifFNumber as String] as? NSNumber)?.floatValue
        let dz = (exif?[kCGImagePropertyExifDigitalZoomRatio as String] as? NSNumber)?.doubleValue
        let tier = lock.withLock { v9PreviewTier }
        let delivered = DeliveredPhotoMetadata(
            rawDelivered: rawDelivered,
            deliveredWidth: Int(dims.width),
            deliveredHeight: Int(dims.height),
            exifExposureTimeSec: expT,
            exifISO: isoVal,
            exifFNumber: fNum,
            exifDigitalZoomRatio: dz
        )
        return CaptureProvenanceBuilder.build(
            plan: meta.plan,
            world: meta.world,
            afWaitMs: meta.afWaitMs,
            afSettledAtShutter: meta.afSettledAtShutter,
            previewTier: tier,
            delivered: delivered
        )
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        let id = photo.resolvedSettings.uniqueID
        let callback = ProcessInfo.processInfo.systemUptime
        if let burst = lock.withLock({ multiBatchIDMap[id] }) {
            handleMultiBatchBayerFrame(id: id, burst: burst, photo: photo, error: error, callback: callback)
            return
        }
        if lock.withLock({ abortedMultiBatchIDs.contains(id) }) {
            return
        }
        let (request, sensor) = lock.withLock { (pending[id], sensorTimes[id]) }
        guard let p = request else { return }

        // Multi-frame Bayer RAW Burst (Option A): collect all N raw pixelBuffers cleanly, serialize DNG only for frame 0,
        // then align & merge linearly on Metal GPU for zero Deep Fusion crunch + 2x cleaner shadows!
        if p.bayerBurstCount > 1 {
            handleBayerBurstFrame(id: id, p: p, photo: photo, error: error, callback: callback)
            return
        }

        // Paired RAW + same-moment Apple processed companion capture (V5 Final):
        // Collect BOTH callbacks for the same uniqueID cleanly before delivering to Library/QualityGate!
        if p.expectsPairedCompanion {
            handlePairedPhotoCallback(id: id, p: p, sensor: sensor, photo: photo, error: error, callback: callback)
            return
        }

        let (preview, frame, v9Meta) = lock.withLock {
            (shutterPreviews.removeValue(forKey: id) ?? p.earlySnapID.flatMap { shutterPreviews.removeValue(forKey: $0) },
             diagnosticFrames.removeValue(forKey: id) ?? p.earlySnapID.flatMap { diagnosticFrames.removeValue(forKey: $0) },
             v9PendingMeta.removeValue(forKey: id))
        }
        guard error == nil, let data = photo.fileDataRepresentation() else {
            cancelProvisional(forKey: id, fallbackKey: p.earlySnapID)
            if let gid = p.sportGroupID {
                finishSportGroupMember(groupID: gid, photoID: id, data: nil, shot: nil)
                return
            }
            return fail("The photo couldn't be captured: \(error?.localizedDescription ?? "no image data"). Try again.")
        }
        let delivered = ProcessInfo.processInfo.systemUptime
        if let sensor {
            Self.log.info("capture \(id) sensor callback to processing callback \((callback - sensor) * 1000) ms, DNG serialization \((delivered - callback) * 1000) ms")
        }
        let exif = photo.metadata[kCGImagePropertyExifDictionary as String] as? [String: Any]
        let dng = photo.metadata[kCGImagePropertyDNGDictionary as String] as? [String: Any]
        let dims = photo.isRawPhoto ? photo.resolvedSettings.rawPhotoDimensions : photo.resolvedSettings.photoDimensions
        let mp = Double(dims.width) * Double(dims.height) / 1e6
        let format = photo.pixelBuffer.map(CVPixelBufferGetPixelFormatType)
        let isProRAW = photo.isRawPhoto && (format.map(AVCapturePhotoOutput.isAppleProRAWPixelFormat)
            ?? (dng.map { $0["CFAPlaneColor"] == nil } ?? p.proRAW))
        let rawOri = (photo.metadata[kCGImagePropertyOrientation as String] as? NSNumber)?.uint32Value
        let depthTexture: MTLTexture? = photo.depthData.flatMap { depthData in
            DepthTextureConverter.makeNormalizedDepthTexture(from: depthData, exifOrientation: rawOri)
        }
        func s(_ v: Any?) -> String { v.map { String(describing: $0).filter { !$0.isWhitespace } } ?? "?" }
        let line = [
            "capture", p.request, p.label, "lens=" + s(exif?[kCGImagePropertyExifLensModel as String]),
            "raw=\(photo.isRawPhoto)", "proRAW=\(isProRAW)", "fourCC=\(format.map(Self.fourCC) ?? "?")",
            "resolved=\(dims.width)x\(dims.height)", "crop=\(p.crop)", "photoPTS=\(photo.timestamp.seconds)",
            String(format: "%.1fMP", mp / (p.crop * p.crop)),
            "ISO=" + s(exif?[kCGImagePropertyExifISOSpeedRatings as String]), "t=" + s(exif?[kCGImagePropertyExifExposureTime as String]),
            "bias=" + s(exif?[kCGImagePropertyExifExposureBiasValue as String]), "baseline=" + s(dng?["BaselineExposure"]),
            "orientation=" + s(photo.metadata[kCGImagePropertyOrientation as String]),
            "depth=" + (depthTexture.map { "\($0.width)x\($0.height)" } ?? "none"),
            "bytes=\(data.count)", String(format: "latency=%.2fs", (delivered - p.pressed)),
            String(format: "mem=%.0fMB", Look.footprintMB()), "flash=\(photo.resolvedSettings.isFlashEnabled)",
        ].joined(separator: " ")
        Self.log.info("\(line, privacy: .public)")

        var mismatch: String?
        if p.proRAW, !isProRAW { mismatch = "ProRAW was requested but the camera delivered \(photo.isRawPhoto ? "Bayer RAW" : "HEIC")" }
        else if p.proRAW, p.size48, mp < 40 { mismatch = "48 MP ProRAW was requested but the camera delivered \(String(format: "%.0f", mp)) MP" }
        else if p.proRAW, !p.size48, mp > 14 { mismatch = "12 MP ProRAW was requested but the camera delivered \(String(format: "%.0f", mp)) MP" }
        if let mismatch {
            Self.log.error("MISMATCH \(mismatch, privacy: .public)")
            fail("\(mismatch). The photo was saved as delivered.")
        }
        guard let onCapture else { return }
        var shot = Shot(ext: photo.isRawPhoto ? "dng" : "heic", crop: p.crop, filter: p.filter,
                        exposure: p.exposure, captureID: id, delivered: delivered, preview: preview,
                        focusPoint: p.focusPoint,
                        depthTexture: depthTexture, padTone: p.padTone, padColor: p.padColor)
        if let v9Meta {
            shot.captureProvenanceV9 = buildV9Provenance(meta: v9Meta, exif: exif, dims: dims, rawDelivered: photo.isRawPhoto)
        }
        if Diagnostics.enabled {
            var info: [String: Any] = ["captureID": id, "request": p.request, "stop": p.label, "crop": p.crop,
                "mode": p.mode.rawValue, "filter": p.filter, "userEV": p.exposure, "proRAWRequested": p.proRAW,
                "size48Requested": p.size48, "deliveredProRAW": isProRAW, "delivered": "\(dims.width)x\(dims.height)",
                "photoPTS": photo.timestamp.seconds, "orientation": Diagnostics.plain(photo.metadata[kCGImagePropertyOrientation as String]),
                "stillExif": Diagnostics.plain(exif), "stillDNG": Diagnostics.plain(dng?.filter { !["ProfileHueSatMapData1", "ProfileHueSatMapData2", "ProfileLookTableData", "ProfileToneCurve", "DNGPrivateData"].contains($0.key) }),
                "deviceAtRequest": Diagnostics.plain(p.device),
                "timings": ["pressed": p.pressed, "requested": p.requested, "sensor": sensor ?? -1, "processed": callback, "delivered": delivered]]
            if let frame {
                info["preview"] = Diagnostics.plain(frame.info)
                info["previewPTS"] = frame.pts
                info["previewAgeSeconds"] = photo.timestamp.seconds - frame.pts
            }
            shot.diagnostic = Diagnostics.Capture(frame: frame, info: info)
        }
        if let gid = p.sportGroupID {
            finishSportGroupMember(groupID: gid, photoID: id, data: data, shot: shot)
            return
        }
        lock.withLock { _ = writing.insert(id) }
        let provisionalID = consumeProvisionalForDelivery(primaryKey: id, fallbackKey: p.earlySnapID)
        let finalShot = shot
        Task {
            if let provisionalID, let onFinalize = self.onFinalizeProvisionalCapture {
                await MainActor.run { onFinalize(provisionalID, finalShot, data) }
            } else {
                await onCapture(finalShot, data)
            }
            lock.withLock { _ = writing.remove(id) }
            updateBusy()
        }
    }

    private func finishSportGroupMember(groupID: Int64, photoID: Int64, data: Data?, shot: Shot?) {
        let finalized: (shot: Shot, primaryData: Data)? = lock.withLock {
            guard var group = sportHeroGroups[groupID] else { return nil }
            guard group.reportedIDs.insert(photoID).inserted else { return nil }
            group.finishedCount += 1
            if let data {
                group.candidates.append(data)
            }
            if group.firstShot == nil, let shot {
                group.firstShot = shot
            } else if var existing = group.firstShot, existing.preview == nil, let preview = shot?.preview {
                existing = Shot(
                    ext: existing.ext, crop: existing.crop, filter: existing.filter, exposure: existing.exposure,
                    captureID: existing.captureID, delivered: existing.delivered, preview: preview,
                    vfAnchor: existing.vfAnchor, sportMotion: existing.sportMotion, diagnostic: existing.diagnostic,
                    padTone: existing.padTone, padColor: existing.padColor
                )
                group.firstShot = existing
            }
            if group.finishedCount < group.expectedCount {
                sportHeroGroups[groupID] = group
                return nil
            }
            sportHeroGroups.removeValue(forKey: groupID)
            guard var primaryShot = group.firstShot, let primaryData = group.candidates.first else {
                return nil
            }
            var motion = group.motion
            motion.heroCandidates = group.candidates
            primaryShot.sportMotion = motion
            return (primaryShot, primaryData)
        }
        guard let finalized, let onCapture else { return }
        let cid = finalized.shot.captureID
        lock.withLock { _ = writing.insert(cid) }
        Task {
            await onCapture(finalized.shot, finalized.primaryData)
            lock.withLock { _ = writing.remove(cid) }
            updateBusy()
        }
    }

    private func handleBayerBurstFrame(id: Int64, p: Pending, photo: AVCapturePhoto, error: Error?, callback: TimeInterval) {
        let isFirstFrame: Bool = lock.withLock {
            bayerBurstGroups[id]?.frames.isEmpty ?? true
        }
        var rawFrame: BayerBurstEngine.RawFrame? = nil
        var firstShot: Shot? = nil
        if error == nil, let pb = photo.pixelBuffer {
            let dngData = isFirstFrame ? photo.fileDataRepresentation() : nil
            if !isFirstFrame || dngData != nil {
                rawFrame = BayerBurstEngine.RawFrame(pixelBuffer: pb, dngData: dngData)
                if isFirstFrame {
                    let (preview, v9Meta) = lock.withLock {
                        (shutterPreviews.removeValue(forKey: id) ?? p.earlySnapID.flatMap { shutterPreviews.removeValue(forKey: $0) },
                         v9PendingMeta.removeValue(forKey: id))
                    }
                    var s = Shot(
                        ext: "dng", crop: p.crop, filter: p.filter, exposure: p.exposure,
                        captureID: id, delivered: ProcessInfo.processInfo.systemUptime,
                        preview: preview, focusPoint: p.focusPoint,
                        padTone: p.padTone, padColor: p.padColor
                    )
                    if let v9Meta {
                        let exif = photo.metadata[kCGImagePropertyExifDictionary as String] as? [String: Any]
                        let dims = photo.resolvedSettings.rawPhotoDimensions
                        s.captureProvenanceV9 = buildV9Provenance(meta: v9Meta, exif: exif, dims: dims, rawDelivered: photo.isRawPhoto)
                    }
                    firstShot = s
                }
            }
        }
        let completed: BayerBurstGroup? = lock.withLock {
            guard var group = bayerBurstGroups[id] else { return nil }
            group.receivedCount += 1
            if let rawFrame { group.frames.append(rawFrame) }
            if group.firstShot == nil, let firstShot { group.firstShot = firstShot }
            if group.receivedCount < group.expectedCount {
                bayerBurstGroups[id] = group
                return nil
            }
            bayerBurstGroups.removeValue(forKey: id)
            return group
        }
        if let completed {
            finalizeBayerBurst(id: id, group: completed)
        }
    }

    private func finalizeBayerBurst(id: Int64, group: BayerBurstGroup) {
        guard let shot = group.firstShot, !group.frames.isEmpty, (onCapture != nil || onFinalizeProvisionalCapture != nil) else {
            cancelProvisional(forKey: id)
            fail("The photo couldn't be captured. Try again.")
            return
        }
        let frames = group.frames
        let burstISO = shot.captureProvenanceV9?.actualISO
        lock.withLock { _ = writing.insert(id) }
        systemAFinalizeQueue.async { [weak self] in
            guard let self else { return }
            let mergedData: Data? = autoreleasepool {
                BayerBurstEngine.merge(frames: frames, iso: burstISO)
            }
            defer {
                self.lock.withLock { _ = self.writing.remove(id) }
                self.updateBusy()
            }
            if let mergedData {
                let provisionalID = self.consumeProvisionalForDelivery(primaryKey: id)
                if let provisionalID, let onFinalize = self.onFinalizeProvisionalCapture {
                    DispatchQueue.main.async {
                        MainActor.assumeIsolated {
                            onFinalize(provisionalID, shot, mergedData)
                        }
                    }
                } else if let onCapture = self.onCapture {
                    Task { await onCapture(shot, mergedData) }
                }
            } else {
                self.cancelProvisional(forKey: id)
                self.fail("The photo couldn't be merged. Try again.")
            }
        }
    }

    private func handlePairedPhotoCallback(
        id: Int64, p: Pending, sensor: TimeInterval?, photo: AVCapturePhoto, error: Error?, callback: TimeInterval
    ) {
        let delivered = ProcessInfo.processInfo.systemUptime
        let fileData = (error == nil) ? photo.fileDataRepresentation() : nil
        let dims = photo.isRawPhoto ? photo.resolvedSettings.rawPhotoDimensions : photo.resolvedSettings.photoDimensions
        let rawOri = (photo.metadata[kCGImagePropertyOrientation as String] as? NSNumber)?.uint32Value
        let extractedDepth: MTLTexture? = (error == nil) ? photo.depthData.flatMap { depthData in
            DepthTextureConverter.makeNormalizedDepthTexture(from: depthData, exifOrientation: rawOri)
        } : nil

        let readyToFinalize: PairedCaptureBuffer? = lock.withLock {
            var buf = pairedBuffers[id] ?? PairedCaptureBuffer()
            if buf.preview == nil, let pr = shutterPreviews.removeValue(forKey: id) ?? p.earlySnapID.flatMap({ shutterPreviews.removeValue(forKey: $0) }) { buf.preview = pr }
            if buf.frame == nil, let fr = diagnosticFrames.removeValue(forKey: id) ?? p.earlySnapID.flatMap({ diagnosticFrames.removeValue(forKey: $0) }) { buf.frame = fr }
            if buf.depthTexture == nil, let dt = extractedDepth { buf.depthTexture = dt }

            if photo.isRawPhoto {
                buf.rawReceived = true
                if let fileData {
                    let exif = photo.metadata[kCGImagePropertyExifDictionary as String] as? [String: Any]
                    let dng = photo.metadata[kCGImagePropertyDNGDictionary as String] as? [String: Any]
                    let format = photo.pixelBuffer.map(CVPixelBufferGetPixelFormatType)
                    buf.rawData = fileData
                    buf.rawDims = dims
                    buf.rawExif = exif
                    buf.rawDNG = dng
                    buf.rawOrientation = photo.metadata[kCGImagePropertyOrientation as String]
                    buf.rawIsProRAW = format.map(AVCapturePhotoOutput.isAppleProRAWPixelFormat)
                        ?? (dng.map { $0["CFAPlaneColor"] == nil } ?? p.proRAW)
                    buf.rawPhotoPTS = photo.timestamp.seconds
                    buf.rawFormatFourCC = format.map(Self.fourCC) ?? "?"
                    buf.rawDelivered = delivered
                    buf.rawCallback = callback
                    buf.rawFlashEnabled = photo.resolvedSettings.isFlashEnabled
                }
            } else {
                buf.companionReceived = true
                if let fileData {
                    buf.companionData = fileData
                    buf.companionDims = dims
                    // Inspect magic bytes to distinguish HEIC (`ftyp`) from JPEG (`FF D8`) reliably
                    let isJPEG = fileData.count >= 2 && fileData[0] == 0xFF && fileData[1] == 0xD8
                    buf.companionExt = isJPEG ? "jpg" : "heic"
                }
            }

            if buf.rawReceived && buf.companionReceived && !buf.deliveredToLibrary {
                buf.deliveredToLibrary = true
                pairedBuffers[id] = buf
                return buf
            }
            pairedBuffers[id] = buf
            return nil
        }

        if let finalized = readyToFinalize {
            deliverPairedCapture(id: id, p: p, sensor: sensor, buf: finalized)
        }
    }

    private func deliverPairedCapture(id: Int64, p: Pending, sensor: TimeInterval?, buf: PairedCaptureBuffer) {
        guard let onCapture else { return }
        let primaryData: Data
        let primaryExt: String
        let deliveredDims: CMVideoDimensions
        if let rawData = buf.rawData {
            primaryData = rawData
            primaryExt = "dng"
            deliveredDims = buf.rawDims ?? CMVideoDimensions(width: 0, height: 0)
        } else if let compData = buf.companionData {
            primaryData = compData
            primaryExt = buf.companionExt ?? "heic"
            deliveredDims = buf.companionDims ?? CMVideoDimensions(width: 0, height: 0)
        } else {
            cancelProvisional(forKey: id, fallbackKey: p.earlySnapID)
            fail("The photo couldn't be captured (neither RAW nor processed companion delivered). Try again.")
            return
        }

        let compDimsStr = buf.companionDims.map { "\($0.width)x\($0.height)" }
        let deliveredAt = buf.rawDelivered > 0 ? buf.rawDelivered : ProcessInfo.processInfo.systemUptime
        Self.log.info("paired capture \(id) raw=\(buf.rawData != nil) (\(deliveredDims.width)x\(deliveredDims.height)) proRAW=\(buf.rawIsProRAW) companion=\(buf.companionData != nil) (\(compDimsStr ?? "none", privacy: .public)) latency=\(String(format: "%.2fs", deliveredAt - p.pressed))")

        var shot = Shot(
            ext: primaryExt, crop: p.crop, filter: p.filter, exposure: p.exposure,
            captureID: id, delivered: deliveredAt, preview: buf.preview,
            focusPoint: p.focusPoint,
            companionData: buf.companionData,
            companionExt: buf.companionExt,
            companionDimensions: compDimsStr,
            depthTexture: buf.depthTexture,
            padTone: p.padTone,
            padColor: p.padColor
        )
        if let v9Meta = lock.withLock({ v9PendingMeta.removeValue(forKey: id) }) {
            shot.captureProvenanceV9 = buildV9Provenance(meta: v9Meta, exif: buf.rawExif, dims: deliveredDims, rawDelivered: buf.rawData != nil)
        }
        if Diagnostics.enabled {
            var info: [String: Any] = [
                "captureID": id, "request": p.request, "stop": p.label, "crop": p.crop,
                "mode": p.mode.rawValue, "filter": p.filter, "userEV": p.exposure,
                "proRAWRequested": p.proRAW, "size48Requested": p.size48,
                "deliveredProRAW": buf.rawIsProRAW,
                "delivered": "\(deliveredDims.width)x\(deliveredDims.height)",
                "deliveredRawDimensions": buf.rawDims.map { "\($0.width)x\($0.height)" } ?? "none",
                "deliveredCompanionDimensions": compDimsStr ?? "none",
                "deliveredCompanionExt": buf.companionExt ?? "none",
                "pairedCaptureDelivered": (buf.rawData != nil && buf.companionData != nil),
                "photoPTS": buf.rawPhotoPTS,
                "orientation": Diagnostics.plain(buf.rawOrientation),
                "stillExif": Diagnostics.plain(buf.rawExif),
                "stillDNG": Diagnostics.plain(buf.rawDNG?.filter { !["ProfileHueSatMapData1", "ProfileHueSatMapData2", "ProfileLookTableData", "ProfileToneCurve", "DNGPrivateData"].contains($0.key) }),
                "deviceAtRequest": Diagnostics.plain(p.device),
                "timings": ["pressed": p.pressed, "requested": p.requested, "sensor": sensor ?? -1, "processed": buf.rawCallback, "delivered": deliveredAt],
            ]
            if let frame = buf.frame {
                info["preview"] = Diagnostics.plain(frame.info)
                info["previewPTS"] = frame.pts
                info["previewAgeSeconds"] = buf.rawPhotoPTS - frame.pts
            }
            shot.diagnostic = Diagnostics.Capture(frame: buf.frame, info: info)
        }

        lock.withLock { _ = writing.insert(id) }
        let provisionalID = consumeProvisionalForDelivery(primaryKey: id, fallbackKey: p.earlySnapID)
        let finalShot = shot
        Task {
            if let provisionalID, let onFinalize = self.onFinalizeProvisionalCapture {
                await MainActor.run { onFinalize(provisionalID, finalShot, primaryData) }
            } else {
                await onCapture(finalShot, primaryData)
            }
            lock.withLock { _ = writing.remove(id) }
            updateBusy()
        }
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings, error: Error?) {
        let id = resolvedSettings.uniqueID
        if let burst = lock.withLock({ () -> MultiBatchBayerBurst? in
            guard let b = multiBatchIDMap[id] else { return nil }
            b.activeBatchUniqueIDs.remove(id)
            return b
        }) {
            if let error {
                Self.log.error("SystemA BayerBurst batch uid=\(id) finished with error: \(error.localizedDescription, privacy: .public)")
            }
            queue.async { [weak self] in
                guard let self else { return }
                let liveGyro = self.meteringEngine.currentGyroRadPerSec()
                let sessionRunning = self.session.isRunning
                let (remaining, collectedCount, shouldAbort, alreadyFinalized) = self.lock.withLock { () -> (Int, Int, Bool, Bool) in
                    if burst.finalized { return (0, burst.collectedFrames.count, false, true) }
                    if burst.remainingFramesToFire > 0 && liveGyro > 0.65 && burst.collectedFrames.count >= 2 {
                        burst.abortedEarly = true
                        burst.remainingFramesToFire = 0
                        return (0, burst.collectedFrames.count, true, false)
                    }
                    if error != nil {
                        // Cleanly finalize whatever frames were already captured instead of hanging or dropping frames.
                        burst.abortedEarly = true
                        burst.remainingFramesToFire = 0
                        return (0, burst.collectedFrames.count, true, false)
                    }
                    return (burst.remainingFramesToFire, burst.collectedFrames.count, false, false)
                }
                guard !alreadyFinalized else { return }
                if shouldAbort {
                    burst.telemetry.recordBracketEnd(at: burst.exposureEndTimes[id] ?? ProcessInfo.processInfo.systemUptime, frameCount: collectedCount, onlyIfUnset: true)
                    Self.log.notice("SystemA BayerBurst early-abort (gyro=\(String(format: "%.2f", liveGyro)) rad/s, collected=\(collectedCount)/\(burst.totalTargetFrames))")
                    self.finishMultiBatchBayerBurst(burst)
                } else if remaining > 0 && sessionRunning {
                    self.fireNextBayerBatch(burst)
                } else {
                    burst.telemetry.recordBracketEnd(at: burst.exposureEndTimes[id] ?? ProcessInfo.processInfo.systemUptime, frameCount: collectedCount, onlyIfUnset: true)
                    self.finishMultiBatchBayerBurst(burst)
                }
            }
            return
        }
        // Consume any late AVFoundation completion callback from an already-aborted multi-batch burst
        // (e.g., lens switch mid-capture) without falling through to the generic error alert!
        if lock.withLock({
            let removed = abortedMultiBatchIDs.remove(id) != nil
            if removed { lastCaptureEndUptime = ProcessInfo.processInfo.systemUptime }
            return removed
        }) {
            Self.log.debug("SystemA BayerBurst consumed late didFinishCaptureFor callback for aborted uid=\(id)")
            updateBusy()
            return
        }
        let (pendingReq, sensor, unfinishedBurst, unfinishedPaired) = lock.withLock { () -> (Pending?, TimeInterval?, BayerBurstGroup?, PairedCaptureBuffer?) in
            lastCaptureEndUptime = ProcessInfo.processInfo.systemUptime
            let req = pending[id]
            let sens = sensorTimes[id]
            pending[id] = nil
            sensorTimes[id] = nil
            shutterPreviews[id] = nil
            v9PendingMeta[id] = nil
            diagnosticFrames[id] = nil
            if let earlyID = req?.earlySnapID {
                shutterPreviews[earlyID] = nil
                diagnosticFrames[earlyID] = nil
                earlySnapRedirect.removeValue(forKey: earlyID)
            }
            pulsedShutters.remove(id)
            let burst = bayerBurstGroups.removeValue(forKey: id)
            let paired = pairedBuffers.removeValue(forKey: id)
            return (req, sens, burst, paired)
        }
        if let paired = unfinishedPaired, !paired.deliveredToLibrary, let p = pendingReq {
            if paired.rawData != nil || paired.companionData != nil {
                deliverPairedCapture(id: id, p: p, sensor: sensor, buf: paired)
            } else if let error {
                cancelProvisional(forKey: id, fallbackKey: p.earlySnapID)
                fail("The photo couldn't be captured: \(error.localizedDescription). Try again.")
            }
        } else if let unfinishedBurst {
            if !unfinishedBurst.frames.isEmpty {
                finalizeBayerBurst(id: id, group: unfinishedBurst)
            } else if let error {
                cancelProvisional(forKey: id, fallbackKey: pendingReq?.earlySnapID)
                fail("The photo couldn't be captured: \(error.localizedDescription). Try again.")
            }
        } else if let gid = pendingReq?.sportGroupID {
            finishSportGroupMember(groupID: gid, photoID: id, data: nil, shot: nil)
            if let error {
                let allFailed: Bool = lock.withLock {
                    guard let g = sportHeroGroups[gid] else { return false }
                    return g.candidates.isEmpty && g.finishedCount >= g.expectedCount
                }
                if allFailed { fail("The photo couldn't be captured: \(error.localizedDescription). Try again.") }
            }
        } else if let error {
            cancelProvisional(forKey: id, fallbackKey: pendingReq?.earlySnapID)
            fail("The photo couldn't be captured: \(error.localizedDescription). Try again.")
        }
        updateBusy()
    }

    func captureOutput(_ output: AVCaptureOutput, didDrop sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        if !paused { previewDrops += 1 }
    }

    // MARK: - Zero-Copy Live Filtered Viewfinder (Metal GPU)

    func captureOutput(_ output: AVCaptureOutput, didOutput sb: CMSampleBuffer, from connection: AVCaptureConnection) {
        if output === audioOutput {
            if lock.withLock({ recordingActive }) { recorder.appendAudio(sb) }
            return
        }
        guard !paused, let onFrame, let pb = CMSampleBufferGetImageBuffer(sb) else { return }
        let arrivalNow = CACurrentMediaTime()
        let now = ProcessInfo.processInfo.systemUptime
        let framePTSRaw = CMSampleBufferGetPresentationTimeStamp(sb).seconds
        if now - previewReport >= 5 {
            Self.log.debug("preview drops \(self.previewDrops) in \(now - self.previewReport) s, footprint \(Look.footprintMB()) MB")
            previewReport = now
            previewDrops = 0
        }
        let (isRec, isSportExposing, canDisplayLegacy) = lock.withLock {
            (recordingActive, sportExposureOpen, inFlightPreviewCount < Self.maxInFlightPreviews)
        }
        // Live Definitive Metal viewfinder decouples presentation via PreviewView's lock-protected
        // latest-sample mailbox + 120Hz CADisplayLink, so videoQueue NEVER stalls or drops frames
        // waiting on Metal draw completion. Legacy CIImage path still checks canDisplayLegacy below.
        if (isRec || isSportExposing) == false && !DefinitiveEngine.isActive && !canDisplayLegacy {
            previewDrops += 1
            return
        }

        let (isCommitting, commitEnd, k, ev, filter, padTone, padColor, sampleLens, generation, lastZoom, frontActive, liveFocalMM, activeDev, isVirtualRear, burstInFlight, isPaused, activeMode, nightStack, proRAWFlag) = lock.withLock {
            (isCommittingSwitch, commitEndUptime, _crop, _exposure, _filter, _padTone, _padColor, lockedHardwareLens, self.generation, _lastZoomActivity,
             lockedFrontActive, lockedFrontActive ? 24.0 : lockedFocalMM, lockedActiveDevice, _usesVirtualRear, isCapturingMultiBatchBurst, _paused, _mode, lockedNightStackEnabled, lockedProRAWActive)
        }
        // Drop frames arriving while beginConfiguration..commitConfiguration runs or exposed before commitEndUptime
        // so trailing outgoing-sensor frames can NEVER be stamped with the incoming sensor's lens/generation!
        if isCommitting || arrivalNow < commitEnd
            || (framePTSRaw.isFinite && abs(framePTSRaw - arrivalNow) < 10.0 && framePTSRaw < commitEnd) {
            return
        }
        let framePTS = framePTSRaw.isFinite ? framePTSRaw : now
        let liveEV100: Float = activeDev.map { d in
            IlluminationEstimate.computeEV100(
                aperture: max(1.4, Double(d.lensAperture)),
                exposureSec: max(1e-5, d.exposureDuration.seconds),
                iso: max(25.0, Double(d.iso))
            )
        } ?? 8.0
        // Continuously swap latest live CVPixelBuffer (zero-copy ARC swap, ~0ms) so Camera.capture() can render
        // the 1440px provisional snapshot immediately at t=0ms without waiting for videoQueue!
        if !isPaused && !isSportExposing && !burstInFlight {
            let latest = LatestPreviewFrame(
                buffer: pb,
                pts: framePTS,
                uptime: now,
                generation: generation,
                liveEV100: liveEV100
            )
            latestPreviewLock.withLock { $0 = latest }
        }
        frameCount += 1
        // System A (Definitive): GPU luminance histogram (~20 Hz) for capture-time burst metering;
        // never mutates live preview AE/AWB hardware exposureTargetBias or exposure duration.
        let isPureBayerSystemA = (activeMode == .pureRAW && !isVirtualRear && !frontActive)
        if !isSportExposing {
            if !burstInFlight {
                meteringEngine.ingestPreviewPixelBuffer(
                    pb,
                    cropFactor: k,
                    isPortraitOrientation: true,
                    isUltraWide: !frontActive && sampleLens == .uw,
                    now: now
                )
            }
            if !isPureBayerSystemA {
                captureEngineV9.ingestPreviewBuffer(
                    pb,
                    effectivePixelsPerRadian: 112.0 * max(13.0, liveFocalMM),
                    isZooming: (now - lastZoom) < 0.35,
                    now: now
                )
            }
        }
        // Lightweight <= 6 Hz live HUD telemetry & read-only WB EMA update directly from live hardware
        // AVCaptureDevice (zero queue.async contention, zero lockForConfiguration, zero activeLensTag overwrites!).
        if (now - lastLiveHUDTelemetryTime) >= 0.18, !isSportExposing, !burstInFlight, let dev = activeDev {
            lastLiveHUDTelemetryTime = now
            meteringEngine.ingestWhiteBalance(from: dev)
            let tag = DefinitiveCaptureEngine.constituentTag(for: dev)
            let telemetry = meteringEngine.makeLiveHUDTelemetry(
                for: dev,
                constituent: tag,
                focalMM: liveFocalMM,
                lensTag: tag.rawValue,
                cropFactor: k,
                isNightStackEnabled: nightStack,
                isProRAWFallback: proRAWFlag
            )
            let burstChanged: Bool = lock.withLock {
                let diff = (lastSystemABurstFrames != telemetry.burstFrames)
                lastSystemABurstFrames = telemetry.burstFrames
                return diff
            }
            publishSystemATelemetry(telemetry, force: false)
            if burstChanged && isPureBayerSystemA {
                syncHUDStore(formatLabel: "BAYER \(max(1, telemetry.burstFrames))×", force: false)
            }
        }

        // FAST ZERO-COPY ASYNC DEFINITIVE (V9 PRO) LIVE VIEWFINDER PATH (120Hz CADisplayLink Mailbox)
        if !isRec, !isSportExposing {
            let v9Look = DefinitiveLookID.resolve(filter) ?? .captureDefaultLook
            let effPadColor: Float = v9Look.isMono ? 0.0 : padColor
            if let snap = lock.withLock({ () -> (id: Int64, orientation: OrientationMonitor.DeviceOrientation, crop: Double)? in
                guard self.generation == generation, let req = pendingSnapRequest else { return nil }
                pendingSnapRequest = nil
                return req
            }) {
                renderAndPublishDefinitiveSnapshot(
                    snapID: snap.id,
                    pixelBuffer: pb,
                    pts: framePTS,
                    uptime: now,
                    generation: generation,
                    liveEV100: liveEV100,
                    orientation: snap.orientation,
                    crop: snap.crop,
                    filter: filter,
                    exposureEV: ev,
                    bias: 0.0,
                    padTone: padTone,
                    padColor: padColor
                )
            }
            // Keep live viewfinder frames flowing smoothly through Metal during 4f capture (never software-freeze preview!).
            let shouldDisplay: Bool = lock.withLock {
                guard self.generation == generation else { return false }
                if let tap = zoomStarted {
                    Self.log.notice("zoom tap to first V9 frame \(Int((ProcessInfo.processInfo.systemUptime - tap) * 1000)) ms")
                    zoomStarted = nil
                }
                return true
            }
            guard shouldDisplay else { return }

            onFrame(PreviewSample(
                v9PixelBuffer: pb, pts: framePTS, look: v9Look,
                crop: k, exposureEV: 0.0, captureBiasEV: 0.0, physicalEV100: liveEV100,
                padTone: padTone, padColor: effPadColor, lens: sampleLens, generation: generation,
                enqueuedUptime: now
            ))
            return
        }

        // Video Recording / Sport Mode CIImage preview path
        var img = CIImage(cvPixelBuffer: pb)
        if img.extent.width > img.extent.height {
            img = img.oriented(.right)
            img = img.transformed(by: CGAffineTransform(translationX: -img.extent.minX, y: -img.extent.minY))
        }
        if k > 1.001 {
            let e = img.extent, w = e.width / k, h = e.height / k
            img = img.cropped(to: CGRect(x: e.midX - w / 2, y: e.midY - h / 2, width: w, height: h))
                .transformed(by: CGAffineTransform(translationX: -(e.midX - w / 2), y: -(e.midY - h / 2)))
        }
        let maxSide = max(img.extent.width, img.extent.height)
        if maxSide > 1440 {
            let s = 1440 / maxSide
            img = img.transformed(by: CGAffineTransform(scaleX: s, y: s))
        }
        if isSportExposing {
            captureSportExposureFrame(img)
        }
        var recipe = Recipe(filter: filter)
        recipe.exposure = 0.0
        recipe.padTone = padTone
        recipe.padColor = (recipe.v9Look?.isMono == true) ? 0.0 : padColor
        guard let out = Look.applyPreview(recipe, to: img, focalMM: liveFocalMM) else { return }

        // Feed live-graded CIImage straight to GPU video encoder without dropping frames!
        if isRec {
            recorder.appendVideo(image: out, pts: CMSampleBufferGetPresentationTimeStamp(sb))
        }

        // On-demand crisp 720px shutter snapshot — runs ONLY on the single frame after shutter tap,
        // NEVER pinning a CVPixelBuffer during normal 60fps preview!
        if let snap = lock.withLock({ () -> (id: Int64, orientation: OrientationMonitor.DeviceOrientation, crop: Double)? in
            guard self.generation == generation, let req = pendingSnapRequest else { return nil }
            pendingSnapRequest = nil
            return req
        }) {
            previewSnapQueue.async { [weak self] in
                guard let self else { return }
                var oriented = out
                switch snap.orientation {
                case .landscapeLeft:      oriented = out.oriented(.left)
                case .landscapeRight:     oriented = out.oriented(.right)
                case .portraitUpsideDown: oriented = out.oriented(.down)
                case .portrait:           break
                }
                oriented = oriented.transformed(by: CGAffineTransform(translationX: -oriented.extent.minX, y: -oriented.extent.minY))
                let small = Look.fit(oriented, 720)
                if let cg = Self.fastSnapContext.createCGImage(small, from: small.extent, format: .RGBA8, colorSpace: Look.outputSpace) {
                    self.storeShutterPreview(snapID: snap.id, image: cg)
                    self.publishProvisionalSnapshotIfNeeded(snapID: snap.id, image: cg)
                }
            }
        }

        guard canDisplayLegacy else { return }
        let legacyDisplay: Bool = lock.withLock {
            guard self.generation == generation else { return false }
            if let tap = zoomStarted {
                Self.log.notice("zoom tap to first filtered frame \(Int((ProcessInfo.processInfo.systemUptime - tap) * 1000)) ms")
                zoomStarted = nil
            }
            guard self.inFlightPreviewCount < Self.maxInFlightPreviews else { return false }
            self.inFlightPreviewCount += 1
            return true
        }
        guard legacyDisplay else { return }

        if Diagnostics.enabled, frameCount % 2 == 0,
           let ungraded = Look.previewContext.createCGImage(img, from: img.extent, format: .RGBA8, colorSpace: Look.outputSpace),
           let graded = Look.previewContext.createCGImage(out, from: out.extent, format: .RGBA8, colorSpace: Look.outputSpace) {
            let attachments = CMCopyDictionaryOfAttachments(allocator: nil, target: sb, attachmentMode: kCMAttachmentMode_ShouldPropagate) as? [String: Any]
            let frame = Diagnostics.Frame(ungraded: ungraded, graded: graded, buffer: pb, preLook: img,
                pts: CMSampleBufferGetPresentationTimeStamp(sb).seconds, uptime: now, generation: generation,
                info: ["exif": Diagnostics.plain(attachments?[kCGImagePropertyExifDictionary as String]), "filter": filter,
                       "renderEV": 0.0, "userEV": ev, "targetBias": Double(activeDev?.exposureTargetBias ?? 0), "crop": k, "size": "\(Int(img.extent.width))x\(Int(img.extent.height))",
                       "pixelFormat": Self.fourCC(CVPixelBufferGetPixelFormatType(pb)), "domain": "ISP video, display-referred",
                       "lookVersion": Look.version, "gradeRevision": 6])
            lock.withLock { diagnosticFrame = frame }
        }
        onFrame(PreviewSample(image: out, generation: generation))
    }

    private func captureSportExposureFrame(_ ungradedPortrait: CIImage) {
        let canCapture: Bool = lock.withLock {
            guard sportExposureOpen, !sportBufferBusy, sportExposureFrames.count < 22 else { return false }
            sportBufferBusy = true
            return true
        }
        guard canCapture else { return }
        sportBufferQueue.async { [weak self] in
            guard let self else { return }
            defer { self.lock.withLock { self.sportBufferBusy = false } }
            let sized = Look.fit(ungradedPortrait, 1024)
            guard let cg = Self.sportCaptureContext.createCGImage(sized, from: sized.extent.integral, format: .RGBA8, colorSpace: Look.outputSpace) else { return }
            self.lock.withLock {
                guard self.sportExposureOpen, self.sportExposureFrames.count < 22 else { return }
                self.sportExposureFrames.append(cg)
            }
        }
    }

    private func makeSportMotionContext(
        rawPortraitFrames: [CGImage],
        avgRate: (x: Double, y: Double, z: Double),
        orientation: OrientationMonitor.DeviceOrientation,
        flashUsed: Bool
    ) -> SportEngine.MotionContext {
        let orientedFrames: [CGImage]
        if orientation == .portrait {
            orientedFrames = rawPortraitFrames
        } else {
            orientedFrames = rawPortraitFrames.compactMap { cg in
                var ci = CIImage(cgImage: cg)
                switch orientation {
                case .landscapeLeft:      ci = ci.oriented(.left)
                case .landscapeRight:     ci = ci.oriented(.right)
                case .portraitUpsideDown: ci = ci.oriented(.down)
                case .portrait:           break
                }
                ci = ci.transformed(by: CGAffineTransform(translationX: -ci.extent.minX, y: -ci.extent.minY))
                return Self.sportCaptureContext.createCGImage(ci, from: ci.extent.integral, format: .RGBA8, colorSpace: Look.outputSpace)
            }
        }
        let gyroVec: CGVector
        switch orientation {
        case .portrait:           gyroVec = CGVector(dx: -avgRate.y, dy: -avgRate.x)
        case .portraitUpsideDown: gyroVec = CGVector(dx:  avgRate.y, dy:  avgRate.x)
        case .landscapeLeft:      gyroVec = CGVector(dx: -avgRate.x, dy:  avgRate.y)
        case .landscapeRight:     gyroVec = CGVector(dx:  avgRate.x, dy: -avgRate.y)
        }
        return SportEngine.MotionContext(burstFrames: orientedFrames, gyroPan: gyroVec, flashUsed: flashUsed)
    }
}

extension Camera.Shot {
    var provisionalRecipe: Recipe {
        let resolvedFilter = Filter.migrated(filter)
        var r = Recipe(filter: resolvedFilter, crop: crop)
        r.frozenCapturePlan = frozenCapturePlan
        r.captureProvenanceV9 = captureProvenanceV9
        r.exposure = min(max(exposure, Recipe.exposureRange.lowerBound), Recipe.exposureRange.upperBound)
        r.padTone = min(max(padTone, -1.0), 1.0)
        r.padColor = (r.v9Look?.isMono == true) ? 0.0 : min(max(padColor, -1.0), 1.0)
        if sportMotion != nil {
            r.isSport = true
        } else {
            r.opticsAperture = 0
            r.focusPoint = focusPoint
        }
        if ext == "dng" {
            r.pendingCaptureExposure = true
            r.vfAnchor = vfAnchor
        }
        return r
    }
}

/// Zero-copy 120Hz stateless Metal (`CAMetalLayer` + `CADisplayLink`) viewfinder.
/// Decouples display presentation from `AVCaptureVideoDataOutput` frame pushes via an `os_unfair_lock`
/// latest-sample mailbox, stepping critically damped spring zoom at up to 120Hz completely off the
/// main thread (zero `CATransition`, zero `nextDrawable()` UI blocking, zero crossfade/ring state).
struct PreviewView: UIViewRepresentable {
    let camera: Camera
    var onTap: (CGPoint) -> Void

    func makeUIView(context: Context) -> LayerView {
        let v = LayerView()
        v.attachCamera(camera)
        v.setPaused(camera.paused)
        camera.onPauseChanged = { [weak v] paused in
            v?.setPaused(paused)
        }
        camera.onFrame = { [weak v, weak camera] sample in
            guard let v, let camera else { return }
            v.enqueue(sample, camera: camera)
        }
        return v
    }

    func updateUIView(_ v: LayerView, context: Context) {
        v.attachCamera(camera)
        v.setPaused(camera.paused)
        v.onTap = onTap
        v.isFront = camera.isFrontActive
    }

    final class LayerView: UIView {
        private final class DisplayLinkProxy: NSObject {
            weak var owner: LayerView?
            init(owner: LayerView) { self.owner = owner }
            @objc func tick(_ link: CADisplayLink) {
                owner?.displayLinkTick(link)
            }
        }

        private struct SampleMailbox {
            var sample: Camera.PreviewSample? = nil
            var sequence: UInt64 = 0
            var lastRenderedSequence: UInt64 = 0
            weak var camera: Camera? = nil
        }

        private struct PendingRenderJob: @unchecked Sendable {
            let camera: Camera
            let sample: Camera.PreviewSample
            let pixelBuffer: CVPixelBuffer
            let look: DefinitiveLookID
            let layer: CAMetalLayer
            let effectiveCrop: Float
            let enqueuedAt: TimeInterval
            let isNewCameraFrame: Bool
            let tDispatch: TimeInterval
        }

        private struct RenderCoalesceState: @unchecked Sendable {
            var isRunning: Bool = false
            var pending: PendingRenderJob? = nil
        }

        override class var layerClass: AnyClass { CAMetalLayer.self }
        private var metalLayer: CAMetalLayer { layer as! CAMetalLayer }
        private var cachedMetalLayer: CAMetalLayer!
        private let renderQueue = DispatchQueue(label: "bettercam.metal.render", qos: .userInteractive)
        private let commandQueue: MTLCommandQueue?
        private let ciContext: CIContext?
        private let sizeLock = NSLock()
        private var cachedDrawableSize: CGSize = .zero
        private var lastImageSize: CGSize = .zero
        private let mailboxLock = OSAllocatedUnfairLock(initialState: SampleMailbox())
        private let renderPendingLock = OSAllocatedUnfairLock(initialState: RenderCoalesceState())
        private var displayLink: CADisplayLink?
        private var isPausedByCamera: Bool = false
        private var lastTickUptime: TimeInterval = 0
        private var lastNotifiedFocalMM: Double = -1
        var onTap: ((CGPoint) -> Void)?
        var isFront: Bool = false

        override init(frame: CGRect) {
            let device = MTLCreateSystemDefaultDevice()
            commandQueue = device?.makeCommandQueue()
            if let device {
                ciContext = CIContext(mtlDevice: device, options: [
                    .workingColorSpace: Look.workingSpace,
                    .cacheIntermediates: false,
                ])
            } else {
                ciContext = nil
            }
            super.init(frame: frame)
            cachedMetalLayer = metalLayer
            isOpaque = true
            backgroundColor = .black
            cachedMetalLayer.device = device
            cachedMetalLayer.pixelFormat = DefinitiveEngine.isActive ? .bgr10a2Unorm : .bgra8Unorm
            cachedMetalLayer.maximumDrawableCount = 3
            cachedMetalLayer.framebufferOnly = false
            cachedMetalLayer.colorspace = Look.outputSpace
            cachedMetalLayer.presentsWithTransaction = false
            cachedMetalLayer.contentsGravity = .resizeAspectFill
            addGestureRecognizer(UITapGestureRecognizer(target: self, action: #selector(tapped)))
        }
        required init?(coder: NSCoder) { fatalError() }

        deinit {
            displayLink?.invalidate()
            displayLink = nil
        }

        func attachCamera(_ camera: Camera) {
            mailboxLock.withLock { box in
                box.camera = camera
            }
        }

        func setPaused(_ paused: Bool) {
            isPausedByCamera = paused
            if paused {
                lastTickUptime = 0
                renderPendingLock.withLock { $0.pending = nil }
            }
            if let link = displayLink, link.isPaused != paused {
                link.isPaused = paused
            }
        }

        override func didMoveToWindow() {
            super.didMoveToWindow()
            if window != nil {
                startDisplayLinkIfNeeded()
            } else {
                stopDisplayLink()
            }
        }

        private func startDisplayLinkIfNeeded() {
            guard displayLink == nil else { return }
            lastTickUptime = 0
            let proxy = DisplayLinkProxy(owner: self)
            let link = CADisplayLink(target: proxy, selector: #selector(DisplayLinkProxy.tick(_:)))
            link.preferredFrameRateRange = CAFrameRateRange(minimum: 60, maximum: 120, preferred: 120)
            link.isPaused = isPausedByCamera || (mailboxLock.withLock { $0.camera?.paused ?? false })
            link.add(to: .main, forMode: .common)
            displayLink = link
        }

        private func stopDisplayLink() {
            displayLink?.invalidate()
            displayLink = nil
            lastTickUptime = 0
            renderPendingLock.withLock { $0.pending = nil }
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            // Render live viewfinder at full native Retina scale (3x on iPhone Pro) for razor-crisp EVF detail.
            let scale = window?.screen.scale ?? 3.0
            let size = CGSize(width: max(1, (bounds.width * scale).rounded()),
                              height: max(1, (bounds.height * scale).rounded()))
            cachedMetalLayer.contentsScale = scale
            cachedMetalLayer.drawableSize = size
            sizeLock.withLock { cachedDrawableSize = size }
        }

        /// Lock-protected (`os_unfair_lock`) mailbox write from `videoQueue` (< 1 us, zero Metal stall).
        func enqueue(_ sample: Camera.PreviewSample, camera: Camera) {
            if sample.pixelBuffer != nil && sample.v9Look != nil {
                mailboxLock.withLock { box in
                    box.camera = camera
                    box.sample = sample
                    box.sequence &+= 1
                }
                return
            }
            // Legacy Video Recording / Sport CIImage path renders directly on renderQueue.
            renderQueue.async { [weak self, weak camera] in
                guard let camera else { return }
                guard let self, camera.isCurrent(sample), let img = sample.image else {
                    camera.finishDisplay()
                    return
                }
                let enqueuedAt = sample.enqueuedUptime
                self.renderOnMetalQueue(img, onComplete: { [weak camera] presented in
                    camera?.finishDisplay(presented: presented, frameEnqueuedAt: enqueuedAt)
                })
            }
        }

        /// Dedicated 120Hz `CADisplayLink` tick: steps stateless `ZoomRenderState` with real elapsed `dt`
        /// (0ms drag tracking, critically damped `omega = 32` spring on taps), drives the Hasselblad barrel
        /// ruler in 120Hz lockstep, and submits via single-slot coalesced `renderQueue` dispatch with zero backlog.
        private func displayLinkTick(_ link: CADisplayLink) {
            let now = ProcessInfo.processInfo.systemUptime
            let dt = lastTickUptime > 0
                ? min(max(now - lastTickUptime, 1.0 / 240.0), 1.0 / 30.0)
                : (1.0 / 120.0)
            lastTickUptime = now

            let snap: (camera: Camera?, sample: Camera.PreviewSample?, seq: UInt64, hasNewFrame: Bool) = mailboxLock.withLock { box in
                let isNew = (box.sample != nil) && (box.sequence != box.lastRenderedSequence)
                return (box.camera, box.sample, box.sequence, isNew)
            }
            guard let camera = snap.camera, let layer = cachedMetalLayer else { return }
            if camera.paused {
                lastTickUptime = 0
                link.isPaused = true
                return
            }
            guard let sample = snap.sample, let pb = sample.pixelBuffer, let v9Look = sample.v9Look else { return }

            let step = camera.stepZoomBridge(dt: dt, now: now, sampleLens: sample.lens)

            if !isFront && !camera.isFrontActive
                && (step.isAnimating || abs(step.renderedFocalMM - lastNotifiedFocalMM) > 0.005) {
                lastNotifiedFocalMM = step.renderedFocalMM
                camera.onRenderedFocalTick?(step.renderedFocalMM)
            }

            // Battery-saving idle gate: skip redundant GPU re-render ONLY when NO new camera frame arrived
            // AND zoom spring is settled.
            guard snap.hasNewFrame || step.isAnimating else { return }

            mailboxLock.withLock { box in
                if box.sequence == snap.seq {
                    box.lastRenderedSequence = snap.seq
                }
            }

            let job = PendingRenderJob(
                camera: camera,
                sample: sample,
                pixelBuffer: pb,
                look: v9Look,
                layer: layer,
                effectiveCrop: Float(max(1.0, step.crop)),
                enqueuedAt: sample.enqueuedUptime,
                isNewCameraFrame: snap.hasNewFrame,
                tDispatch: now
            )
            submitCoalescedRender(job)
        }

        private func submitCoalescedRender(_ job: PendingRenderJob) {
            let shouldDispatch: Bool = renderPendingLock.withLock { st in
                if st.isRunning {
                    if let existing = st.pending, existing.isNewCameraFrame && !job.isNewCameraFrame {
                        st.pending = PendingRenderJob(
                            camera: job.camera,
                            sample: job.sample,
                            pixelBuffer: job.pixelBuffer,
                            look: job.look,
                            layer: job.layer,
                            effectiveCrop: job.effectiveCrop,
                            enqueuedAt: existing.enqueuedAt,
                            isNewCameraFrame: true,
                            tDispatch: job.tDispatch
                        )
                    } else {
                        st.pending = job
                    }
                    return false
                }
                st.isRunning = true
                return true
            }
            guard shouldDispatch else { return }
            renderQueue.async { [weak self] in
                self?.drainCoalescedRenderLoop(initialJob: job)
            }
        }

        private func drainCoalescedRenderLoop(initialJob: PendingRenderJob) {
            var current: PendingRenderJob? = initialJob
            while let job = current {
                executeRenderJob(job)
                current = renderPendingLock.withLock { st in
                    if let next = st.pending {
                        st.pending = nil
                        return next
                    }
                    st.isRunning = false
                    return nil
                }
            }
        }

        private func executeRenderJob(_ job: PendingRenderJob) {
            // Stateless 1-pass 120Hz render: NEVER drop valid mailbox frames or leave a stale drawable frozen!
            let srcW = CVPixelBufferGetWidth(job.pixelBuffer), srcH = CVPixelBufferGetHeight(job.pixelBuffer)
            let upright = srcW > srcH ? CGSize(width: srcH, height: srcW) : CGSize(width: srcW, height: srcH)
            sizeLock.withLock { lastImageSize = upright }
            let encoding = VideoColorEncodingV9(pixelBuffer: job.pixelBuffer)
            let tDispatch = job.tDispatch
            let isNewCameraFrame = job.isNewCameraFrame
            let enqueuedAt = job.enqueuedAt
            let weakCamera = job.camera
            DefinitiveGradingEngine.renderViewfinderAsync(
                pixelBuffer: job.pixelBuffer,
                into: job.layer,
                look: job.look,
                encoding: encoding,
                exposureEV: Float(job.sample.exposureEV),
                captureBiasEV: Float(job.sample.v9CaptureBiasEV),
                padTone: job.sample.padTone,
                padColor: job.sample.padColor,
                cropFactor: job.effectiveCrop,
                displayAlpha: 1.0,
                onComplete: { [weak weakCamera] in
                    let ms = (ProcessInfo.processInfo.systemUptime - tDispatch) * 1000.0
                    if ms > 0 {
                        weakCamera?.recordViewfinderFrameTime(ms)
                    }
                    if isNewCameraFrame {
                        weakCamera?.recordViewfinderPresented(presented: true, frameEnqueuedAt: enqueuedAt)
                    }
                }
            )
        }

        private func renderOnMetalQueue(_ img: CIImage, onComplete: @escaping (Bool) -> Void) {
            let dSize = sizeLock.withLock { cachedDrawableSize }
            guard dSize.width > 0, dSize.height > 0,
                  img.extent.width > 0, img.extent.height > 0,
                  let ciContext,
                  let commandQueue,
                  let layer = cachedMetalLayer,
                  let drawable = layer.nextDrawable(),
                  let cb = commandQueue.makeCommandBuffer() else {
                onComplete(false)
                return
            }

            sizeLock.withLock { lastImageSize = img.extent.size }

            // Aspect-fill the CIImage cleanly into the Metal drawable texture with zero CPU readback.
            let scale = max(dSize.width / img.extent.width, dSize.height / img.extent.height)
            let scaledW = img.extent.width * scale
            let scaledH = img.extent.height * scale
            let tx = (dSize.width - scaledW) * 0.5 - img.extent.minX * scale
            let ty = (dSize.height - scaledH) * 0.5 - img.extent.minY * scale
            let fitted = img.transformed(by: CGAffineTransform(a: scale, b: 0, c: 0, d: scale, tx: tx, ty: ty))

            let dest = CIRenderDestination(
                width: Int(dSize.width),
                height: Int(dSize.height),
                pixelFormat: layer.pixelFormat,
                commandBuffer: cb,
                mtlTextureProvider: { drawable.texture }
            )
            dest.colorSpace = Look.outputSpace
            _ = try? ciContext.startTask(toRender: fitted, from: CGRect(origin: .zero, size: dSize), to: dest, at: .zero)
            cb.addCompletedHandler { completedCB in onComplete(completedCB.status == .completed) }
            cb.present(drawable)
            cb.commit()
        }

        @objc private func tapped(_ g: UITapGestureRecognizer) {
            let pt = g.location(in: self)
            guard bounds.width > 0, bounds.height > 0 else { return }
            let imgSize = sizeLock.withLock { lastImageSize }
            let nx: CGFloat
            let ny: CGFloat
            if imgSize.width > 0, imgSize.height > 0 {
                // Inverse of aspect-fill transform so tap-to-focus lands on the exact pixel tapped.
                let scale = max(bounds.width / imgSize.width, bounds.height / imgSize.height)
                let scaledW = imgSize.width * scale
                let scaledH = imgSize.height * scale
                let ox = (bounds.width - scaledW) * 0.5
                let oy = (bounds.height - scaledH) * 0.5
                nx = min(max((pt.x - ox) / scaledW, 0), 1)
                ny = min(max((pt.y - oy) / scaledH, 0), 1)
            } else {
                nx = min(max(pt.x / bounds.width, 0), 1)
                ny = min(max(pt.y / bounds.height, 0), 1)
            }
            // Convert portrait view coordinates to 90°-rotated landscape camera sensor coordinates.
            let sensor = CGPoint(x: ny, y: isFront ? nx : (1.0 - nx))
            onTap?(sensor)
        }
    }
}
