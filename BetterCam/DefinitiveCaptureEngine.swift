import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import ImageIO
import Metal
import os
#if canImport(AVFoundation)
import AVFoundation
#endif
#if canImport(CoreMotion)
import CoreMotion
#endif
#if canImport(Vision)
import Vision
#endif

// =============================================================================
// System A: Definitive Capture Engine (BetterCam Definitive / iPhone 17 Pro)
// =============================================================================
//
// Self-contained, protected acquisition subsystem owning:
//   1. Eight orthogonal real-time estimators (camera shake, gyro-compensated
//      16x12 P95 subject flow + throttled Vision person/animal prior, scene
//      motion, AF confidence, physical EV100 illumination, GDC-aware effective
//      focal length, crop magnification, and physics shot+read noise risk).
//   2. Sharpness-preserving shutter & 4-mode execution policy balancing Apple
//      ProRAW fusion (.quality / .balanced) against guaranteed motion-freezing
//      .speed + custom/locked exposure (AVCaptureDevice.h rule).
//   3. Runtime secondaryNativeResolutionZoomFactors + Main/Tele GDC-off zoom
//      mapping (eliminates the 44 mm / 1.839x silent digital crop bug) and
//      low-light Ultra-Wide hysteresis protection.
//   4. 12MP Quad-Bayer binned priority vs strict 6-gate 48MP daylight policy
//      and honest per-sensor ISO ceilings (no ISO 12,500 mush or fake detail).
//   5. Two-tier live preview format probe (Tier 1: runtime-probed 4:3 10-bit
//      HLG_BT2020 if ProRAW-compatible; Tier 2: guaranteed 8-bit 420f P3_D65).
//   6. Post-capture EXIF override verification & honest CaptureProvenanceV9
//      (schema v2) with ZERO Laplacian-vs-Apple-HEIC false fallback swapping.

// MARK: - 1. Locked Cross-System Contracts (1:1 with INTEGRATION_ARCHITECTURE.md §6.1)

/// Real-time telemetry sampled synchronously at shutter press for FrozenCapturePlanV10.
public struct LiveCaptureTelemetryV9: Codable, Equatable, Sendable {
    public var physicalEV100: Float               // log2(N^2 / t) - log2(ISO / 100)
    public var asShotCCT: Float                   // From device.temperatureAndTintValues(for: deviceWhiteBalanceGains)
    public var asShotTint: Float
    public var noiseRisk0to1: Float               // Physics-based shot+read noise risk [0, 1]
    public var pointEmitterFlareRisk: Float       // [0, 1] bright emitter flare risk for halation/bloom gating

    public init(
        physicalEV100: Float,
        asShotCCT: Float,
        asShotTint: Float,
        noiseRisk0to1: Float,
        pointEmitterFlareRisk: Float
    ) {
        self.physicalEV100 = physicalEV100
        self.asShotCCT = asShotCCT
        self.asShotTint = asShotTint
        self.noiseRisk0to1 = noiseRisk0to1
        self.pointEmitterFlareRisk = pointEmitterFlareRisk
    }
}

/// System A -> App/System B immutable capture provenance recorded at shutter time (schema v2).
public struct CaptureProvenanceV9: Codable, Equatable, Sendable {
    public var schemaVersion: Int = 2
    public var executionMode: String              // "proRAWQuality" | "proRAWBalanced" | "speedCustomLocked" | "bayerBurst"
    public var usedCustomLockedExposure: Bool     // True when setExposureModeCustom + .speed was used to freeze motion
    public var requestedFocalMM: Double
    public var effectiveRawFocalMM: Double        // GDC-corrected true RAW focal length
    public var effectiveNativeMegapixels: Double  // Honest native sensor pixels before any digital crop
    public var actualConstituent: String          // "UW" | "MAIN" | "TELE" | "FRONT"
    public var constituentMismatch: Bool
    public var effectiveCropRatio: Double
    public var isSensorNative: Bool               // Verified against runtime secondaryNativeResolutionZoomFactors
    public var captureFormat: String              // "proRAW12" | "proRAW48" | "bayerRAW" | "bayerBurst" | "heic"
    public var requestedPrioritization: String    // "speed" | "balanced" | "quality"
    public var requestedMaxShutterSec: Double
    public var actualShutterSec: Double           // Verified post-capture from delivered EXIF
    public var shutterHonored: Bool               // actualShutterSec <= requestedMaxShutterSec * 1.15
    public var exposureOverrideDetected: Bool     // Flags AVFoundation overriding custom/max exposure
    public var actualISO: Float
    public var actualAperture: Float
    public var physicalEV100: Float
    public var cameraMotionRadPerSec: Double      // Gyro shake estimator (orthogonal to subject)
    public var subjectMotionScore: Double         // Gyro-compensated 16x12 P95 local block flow (px/s @ 4032w)
    public var subjectMotionClass: String         // "static" | "slow" | "walking" | "fast"
    public var personDetected: Bool
    public var animalDetected: Bool
    public var afSettled: Bool
    public var afWaitMs: Double
    public var lensPositionNormalized: Float      // Strictly [0, 1] actuator position, never meters
    public var deliveredDimensions: String        // e.g. "4032x3024"
    public var previewTier: Int                   // 1 = 10-bit 4:3 HLG (if ProRAW-compatible), 2 = 8-bit 420f P3_D65
    public var rawDelivered: Bool
    public var captureHealth: String              // "ok" | "motionWarn" | "afWarn" | "rawFallback"
    public var fallbackReason: String?            // Strictly nil unless RAW delivery/decode hard-failed
    public var burstFramesCaptured: Int? = nil
    public var burstFramesMerged: Int? = nil
    public var referenceFrameIndex: Int? = nil
    public var highlightBiasEV: Double? = nil
    public var baselineExposureEV: Double? = nil
    public var softwareTag: String? = nil

    public init(
        schemaVersion: Int = 2,
        executionMode: String,
        usedCustomLockedExposure: Bool,
        requestedFocalMM: Double,
        effectiveRawFocalMM: Double,
        effectiveNativeMegapixels: Double,
        actualConstituent: String,
        constituentMismatch: Bool,
        effectiveCropRatio: Double,
        isSensorNative: Bool,
        captureFormat: String,
        requestedPrioritization: String,
        requestedMaxShutterSec: Double,
        actualShutterSec: Double,
        shutterHonored: Bool,
        exposureOverrideDetected: Bool,
        actualISO: Float,
        actualAperture: Float,
        physicalEV100: Float,
        cameraMotionRadPerSec: Double,
        subjectMotionScore: Double,
        subjectMotionClass: String,
        personDetected: Bool,
        animalDetected: Bool,
        afSettled: Bool,
        afWaitMs: Double,
        lensPositionNormalized: Float,
        deliveredDimensions: String,
        previewTier: Int,
        rawDelivered: Bool,
        captureHealth: String,
        fallbackReason: String?,
        burstFramesCaptured: Int? = nil,
        burstFramesMerged: Int? = nil,
        referenceFrameIndex: Int? = nil,
        highlightBiasEV: Double? = nil,
        baselineExposureEV: Double? = nil,
        softwareTag: String? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.executionMode = executionMode
        self.usedCustomLockedExposure = usedCustomLockedExposure
        self.requestedFocalMM = requestedFocalMM
        self.effectiveRawFocalMM = effectiveRawFocalMM
        self.effectiveNativeMegapixels = effectiveNativeMegapixels
        self.actualConstituent = actualConstituent
        self.constituentMismatch = constituentMismatch
        self.effectiveCropRatio = effectiveCropRatio
        self.isSensorNative = isSensorNative
        self.captureFormat = captureFormat
        self.requestedPrioritization = requestedPrioritization
        self.requestedMaxShutterSec = requestedMaxShutterSec
        self.actualShutterSec = actualShutterSec
        self.shutterHonored = shutterHonored
        self.exposureOverrideDetected = exposureOverrideDetected
        self.actualISO = actualISO
        self.actualAperture = actualAperture
        self.physicalEV100 = physicalEV100
        self.cameraMotionRadPerSec = cameraMotionRadPerSec
        self.subjectMotionScore = subjectMotionScore
        self.subjectMotionClass = subjectMotionClass
        self.personDetected = personDetected
        self.animalDetected = animalDetected
        self.afSettled = afSettled
        self.afWaitMs = afWaitMs
        self.lensPositionNormalized = lensPositionNormalized
        self.deliveredDimensions = deliveredDimensions
        self.previewTier = previewTier
        self.rawDelivered = rawDelivered
        self.captureHealth = captureHealth
        self.fallbackReason = fallbackReason
        self.burstFramesCaptured = burstFramesCaptured
        self.burstFramesMerged = burstFramesMerged
        self.referenceFrameIndex = referenceFrameIndex
        self.highlightBiasEV = highlightBiasEV
        self.baselineExposureEV = baselineExposureEV
        self.softwareTag = softwareTag
    }
}

// MARK: - 2. Eight Orthogonal Real-Time Estimators & Core Enums

public enum ConstituentTag: String, Codable, Sendable {
    case uw = "UW"
    case main = "MAIN"
    case tele = "TELE"
    case front = "FRONT"

    /// Strict Leica-grade soft/hard night ISO ceilings per iPhone 17 Pro sensor module (no ISO 12,500 mush).
    public var softISOCeiling: Float {
        switch self {
        case .main:  return 1250
        case .tele:  return 800
        case .uw:    return 640
        case .front: return 800
        }
    }

    public var hardISOCeiling: Float {
        switch self {
        case .main:  return 1600
        case .tele:  return 1000
        case .uw:    return 800
        case .front: return 1000
        }
    }

    /// Relative photon-gathering efficiency factor (Main 1/1.28" f/1.78 = 1.0 baseline).
    public var relativeSensorEfficiency: Double {
        switch self {
        case .main:  return 1.00
        case .tele:  return 0.28 // ~1/2.55" class + f/2.8 (-1.31 EV aperture + smaller area)
        case .uw:    return 0.24 // ~1/2.55" class + f/2.2, no OIS
        case .front: return 0.30
        }
    }

    public var hasOpticalStabilization: Bool {
        self == .main || self == .tele
    }
}

public enum SubjectMotionClass: String, Codable, Sendable, Comparable {
    case `static` = "static"
    case slow = "slow"
    case walking = "walking"
    case fast = "fast"

    private var rank: Int {
        switch self {
        case .static:  return 0
        case .slow:    return 1
        case .walking: return 2
        case .fast:    return 3
        }
    }

    public static func < (lhs: SubjectMotionClass, rhs: SubjectMotionClass) -> Bool {
        lhs.rank < rhs.rank
    }
}

public enum LightRegime: String, Codable, Sendable {
    case brightDaylight   // EV100 >= 10.5
    case daylightShade    // EV100 in [7.0, 10.5)
    case indoorModerate   // EV100 in [4.0, 7.0)
    case dimNight         // EV100 in [0.5, 4.0)
    case veryDarkNight    // EV100 < 0.5
}

public enum CaptureExecutionMode: String, Codable, Sendable {
    case proRAWQuality     = "proRAWQuality"
    case proRAWBalanced    = "proRAWBalanced"
    case speedCustomLocked = "speedCustomLocked"
    case bayerBurst        = "bayerBurst"
}

public enum CapturePrioritizationLevel: String, Codable, Sendable {
    case speed    = "speed"
    case balanced = "balanced"
    case quality  = "quality"
}

public enum CaptureFormatPreference: String, Codable, Sendable {
    case proRAW12   = "proRAW12"
    case proRAW48   = "proRAW48"
    case bayerRAW   = "bayerRAW"
    case bayerBurst = "bayerBurst"
    case heic       = "heic"
}

public enum CaptureHealthStatus: String, Codable, Sendable {
    case ok          = "ok"
    case motionWarn  = "motionWarn"
    case afWarn      = "afWarn"
    case rawFallback = "rawFallback"
}

public enum UserCaptureIntent: String, Codable, Sendable {
    case standardHandheld   // Default: 6-frame Bayer RAW burst at 1x static/handheld, stripped 12MP ProRAW fallback for zoom/fast/thermal
    case highRes48MP        // User requested 48MP (gated strictly to bright static native 1x)
    case pureBayerBurst     // Explicit multi-frame Bayer RAW Hasinoff Hanning Wiener burst
    case explicitSlowShutter // Explicit tripod / creative slow-shutter mode (ONLY mode permitting 1/15..1/4s handheld)
}

public enum ThermalCondition: String, Codable, Sendable {
    case nominal, fair, serious, critical

    public static func current() -> ThermalCondition {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal:  return .nominal
        case .fair:     return .fair
        case .serious:  return .serious
        case .critical: return .critical
        @unknown default: return .nominal
        }
    }
}

// Estimator 1: Camera Motion (60 Hz Gyro)
public struct CameraMotionEstimate: Codable, Equatable, Sendable {
    public let gyroRMSRadPerSec: Double
    public let gyroPeakRadPerSec: Double
    public let yawPitchRadPerSec: Double
    public let rollRadPerSec: Double
    public let isTripodStationary: Bool      // gyroRMS < 0.015 rad/s sustained >= 0.8 s
    public let isHandSteady: Bool            // gyroRMS < 0.065 rad/s && gyroPeak < 0.11 rad/s
    public let predictedOISResidualPxAt1_30: Double
}

// Estimator 2: Subject Motion (Gyro-Compensated 16x12 P95 Local Block Flow + Vision Prior)
public struct SubjectMotionEstimate: Codable, Equatable, Sendable {
    public let peakBlockFlowPxPerSec: Double     // P95 residual block flow scaled to 4032px width
    public let centralBlockFlowPxPerSec: Double  // P95 flow in central 60% ROI
    public let activeSubjectFraction: Double     // Fraction of 16x12 blocks exceeding noise floor
    public let personDetected: Bool
    public let animalDetected: Bool
    public let subjectClass: SubjectMotionClass
}

// Estimator 3: Scene Motion (Global Environmental Motion)
public struct SceneMotionEstimate: Codable, Equatable, Sendable {
    public let globalResidualFlowPxPerSec: Double
    public let movingAreaFraction: Double
    public let isSceneStatic: Bool
}

// Estimator 4: AF Confidence
public struct AFConfidenceEstimate: Codable, Equatable, Sendable {
    public let focusModeRaw: Int
    public let isAdjustingFocus: Bool
    public let lensPositionNormalized: Float     // Strictly [0, 1] actuator value, NEVER meters!
    public let lensVelocityPerSec: Float
    public let stableDurationSec: Double
    public let afConfidenceScore: Float          // [0, 1]
    public let tapFocusAgeSec: Double?
}

// Estimator 5: Illumination & Flare
public struct IlluminationEstimate: Codable, Equatable, Sendable {
    public let physicalEV100: Float
    public let brightnessValueBV: Float
    public let highlightClipRisk: Float
    public let pointEmitterFlareRisk: Float
    public let lightRegime: LightRegime

    /// Computes physical EV100 = log2(N^2 / t) - log2(ISO / 100), invariant to shutter/ISO trade-off.
    public static func computeEV100(aperture fNumber: Double, exposureSec: Double, iso: Double) -> Float {
        let n = max(1.0, fNumber)
        let t = max(1e-6, exposureSec)
        let s = max(12.5, iso)
        return Float(log2((n * n) / t) - log2(s / 100.0))
    }

    public static func computeBV(aperture fNumber: Double, exposureSec: Double, iso: Double) -> Float {
        let n = max(1.0, fNumber)
        let t = max(1e-6, exposureSec)
        let s = max(12.5, iso)
        return Float(log2((n * n) / t) - log2(s / 3.125))
    }

    public static func classifyRegime(ev100: Float) -> LightRegime {
        if ev100 >= 10.5 { return .brightDaylight }
        if ev100 >= 7.0  { return .daylightShade }
        if ev100 >= 4.0  { return .indoorModerate }
        if ev100 >= 0.5  { return .dimNight }
        return .veryDarkNight
    }
}

// Estimator 6: Effective Focal Length (GDC-Corrected)
public struct EffectiveFocalLengthEstimate: Codable, Equatable, Sendable {
    public let requestedFocalMM: Double
    public let actualConstituent: ConstituentTag
    public let constituentNativeFocalMM: Double
    public let gdcFOVScaleRatio: Double
    public let effectiveRawFocalMM: Double
    public let effectivePixelsPerRadian: Double
}

// Estimator 7: Crop Magnification
public struct CropMagnificationEstimate: Codable, Equatable, Sendable {
    public let linearCropRatio: Double
    public let totalCropFrom1xOptical: Double
    public let effectiveNativeMegapixels: Double
    public let isSensorNative: Bool
    public let isDestructiveCrop: Bool
    public let constituentMismatch: Bool
    public let matchedSecondaryNativeFactor: Double?
}

// Estimator 8: Physics Shot + Read Noise Risk
public struct NoiseRiskEstimate: Codable, Equatable, Sendable {
    public let predictedSingleFrameISO: Float
    public let predictedSingleFrameSNRdB: Float
    public let predictedUnderexposureEV: Float   // <= 0.0 when ISO hits honest ceiling
    public let noiseRisk0to1: Float              // [0, 1]
    public let exceedsUsableSensorCeiling: Bool
}

/// Complete immutable snapshot of all 8 estimators at evaluation time.
public struct CaptureWorldState: Codable, Equatable, Sendable {
    public let cameraMotion: CameraMotionEstimate
    public let subjectMotion: SubjectMotionEstimate
    public let sceneMotion: SceneMotionEstimate
    public let afConfidence: AFConfidenceEstimate
    public let illumination: IlluminationEstimate
    public let focalLength: EffectiveFocalLengthEstimate
    public let crop: CropMagnificationEstimate
    public let noise: NoiseRiskEstimate
}

// MARK: - 3. Estimator Implementations (Cross-Platform Pure Math + Real-Time Buffers)

/// Estimator 1: 60 Hz Gyro Shake & Tripod-Stationary Detector.
public final class CameraMotionTracker {
    private struct Sample {
        let time: TimeInterval
        let rx: Double
        let ry: Double
        let rz: Double
    }

    private var samples: [Sample] = []
    private var gyroPeak: Double = 0.0
    private var tripodStableSince: TimeInterval?
    private let windowSec: TimeInterval = 0.25

    public init() {}

    public func reset() {
        samples.removeAll(keepingCapacity: true)
        gyroPeak = 0.0
        tripodStableSince = nil
    }

    public func ingest(rx: Double, ry: Double, rz: Double, timestamp: TimeInterval) {
        let mag = sqrt(rx * rx + ry * ry + rz * rz)
        samples.append(Sample(time: timestamp, rx: rx, ry: ry, rz: rz))
        let cutoff = timestamp - windowSec
        if samples.count > 64 || (samples.first.map { $0.time < cutoff } ?? false) {
            samples.removeAll { $0.time < cutoff }
        }
        // Exponential peak decay (~250 ms time constant at 60 Hz)
        gyroPeak = max(mag, gyroPeak * 0.93)

        let rms = currentRMS()
        if rms < 0.015 && mag < 0.025 {
            if tripodStableSince == nil { tripodStableSince = timestamp }
        } else {
            tripodStableSince = nil
        }
    }

    /// Integrates yaw/pitch rotation over `[t0, t1]` for gyro-compensated optical flow.
    public func integratedRotation(from t0: TimeInterval, to t1: TimeInterval) -> (dxRad: Double, dyRad: Double) {
        guard t1 > t0, !samples.isEmpty else { return (0, 0) }
        var sumX = 0.0, sumY = 0.0, count = 0
        for s in samples where s.time >= t0 && s.time <= t1 {
            sumX += s.rx
            sumY += s.ry
            count += 1
        }
        if count == 0, let last = samples.last {
            sumX = last.rx; sumY = last.ry; count = 1
        }
        let dt = min(0.25, t1 - t0)
        return ((sumX / Double(count)) * dt, (sumY / Double(count)) * dt)
    }

    public func estimate(now: TimeInterval, effectivePixelsPerRadian fPx: Double, hasOIS: Bool) -> CameraMotionEstimate {
        let rms = currentRMS()
        var ypSumSq = 0.0, rSumSq = 0.0
        for s in samples {
            ypSumSq += s.rx * s.rx + s.ry * s.ry
            rSumSq += s.rz * s.rz
        }
        let n = Double(max(1, samples.count))
        let ypRMS = sqrt(ypSumSq / n)
        let rRMS = sqrt(rSumSq / n)
        let tripod = tripodStableSince.map { (now - $0) >= 0.80 } ?? false
        let steady = (rms < 0.065) && (gyroPeak < 0.11)
        // Sensor-shift OIS rejects ~82% of low-amplitude handshake (< 0.12 rad/s), saturating above ~0.25 rad/s.
        let oisReject = hasOIS ? max(0.25, 0.82 - max(0.0, ypRMS - 0.10) * 2.5) : 0.0
        let residualRadPerSec = ypRMS * (1.0 - oisReject)
        let predPx = fPx * residualRadPerSec * (1.0 / 30.0)
        return CameraMotionEstimate(
            gyroRMSRadPerSec: rms,
            gyroPeakRadPerSec: gyroPeak,
            yawPitchRadPerSec: ypRMS,
            rollRadPerSec: rRMS,
            isTripodStationary: tripod,
            isHandSteady: steady,
            predictedOISResidualPxAt1_30: predPx
        )
    }

    private func currentRMS() -> Double {
        guard !samples.isEmpty else { return 0.0 }
        var sumSq = 0.0
        for s in samples {
            sumSq += s.rx * s.rx + s.ry * s.ry + s.rz * s.rz
        }
        return sqrt(sumSq / Double(samples.count))
    }
}

/// Estimators 2 & 3: Gyro-Compensated 16x12 P95 Local Block Optical Flow + Semantic Person/Animal Prior.
/// Fixes CaptureQualityController's dark-night blind spot (whole-frame 32x24 8-bit MAD):
///   - Operates on contrast/mean-normalized 64x48 Float32 luma (full sensitivity in dark night scenes).
///   - Subtracts gyro-predicted global shift before searching +-3 px per 4x4 block (separates subject from pan).
///   - Uses P95 block velocity (top ~5% of frame) so a single walking person or dog triggers immediately.
public final class SubjectAndSceneMotionTracker {
    public static let lumaW = 64
    public static let lumaH = 48
    public static let blockSize = 4
    public static let gridW = lumaW / blockSize   // 16
    public static let gridH = lumaH / blockSize   // 12
    public static let searchRadius = 3

    private var prevNormLuma: [Float] = []
    private var prevTimestamp: TimeInterval = 0
    private var peakFlowEMA: Double = 0
    private var peakFlowDecayedMax: Double = 0
    private var centralFlowEMA: Double = 0
    private var globalFlowEMA: Double = 0
    private var activeFracEMA: Double = 0
    private var personDetectedUntil: TimeInterval = -1
    private var animalDetectedUntil: TimeInterval = -1
    private var lastHighlightClipRisk: Float = 0
    private var lastFlareRisk: Float = 0

    public init() {}

    public func reset() {
        prevNormLuma.removeAll(keepingCapacity: true)
        prevTimestamp = 0
        peakFlowEMA = 0
        peakFlowDecayedMax = 0
        centralFlowEMA = 0
        globalFlowEMA = 0
        activeFracEMA = 0
        personDetectedUntil = -1
        animalDetectedUntil = -1
    }

    public func updateSemanticPresence(person: Bool, animal: Bool, now: TimeInterval) {
        // Hold presence briefly (0.65 s) so a person pausing mid-stride doesn't drop shutter to 1/30 s!
        if person { personDetectedUntil = now + 0.65 }
        if animal { animalDetectedUntil = now + 0.80 }
    }

    public var latestFlareAndClipRisks: (clipRisk: Float, flareRisk: Float) {
        (lastHighlightClipRisk, lastFlareRisk)
    }

    /// Ingests a 64x48 [0, 1] luma plane (extracted from CVPixelBuffer Y-plane or test fixture).
    /// Returns updated `(SubjectMotionEstimate, SceneMotionEstimate)`.
    @discardableResult
    public func ingestLuma64x48(
        _ rawLuma: [Float],
        timestamp: TimeInterval,
        gyroDeltaRad: (dxRad: Double, dyRad: Double),
        effectivePixelsPerRadianFull4032 fPxFull: Double
    ) -> (SubjectMotionEstimate, SceneMotionEstimate) {
        let count = Self.lumaW * Self.lumaH
        guard rawLuma.count == count else {
            return currentEstimates(now: timestamp)
        }

        // 1. Compute frame luminance statistics + highlight/flare risks for IlluminationEstimator
        var sum = 0.0
        var sumSq = 0.0
        var brightCount = 0
        var intenseCompact = 0
        for v in rawLuma {
            let dv = Double(v)
            sum += dv
            sumSq += dv * dv
            if v >= 0.965 { brightCount += 1 }
            if v >= 0.92 { intenseCompact += 1 }
        }
        let mean = sum / Double(count)
        let variance = max(0.0, sumSq / Double(count) - mean * mean)
        let std = sqrt(variance)
        lastHighlightClipRisk = Float(Double(brightCount) / Double(count))
        // Flare risk: dark frame (mean < 0.25) with compact bright emitters (0.1%..8% area)
        let compactFrac = Double(intenseCompact) / Double(count)
        if mean < 0.28 && compactFrac > 0.001 && compactFrac < 0.10 {
            lastFlareRisk = Float(min(1.0, (0.28 - mean) / 0.20 * min(1.0, compactFrac / 0.015)))
        } else {
            lastFlareRisk = 0.0
        }

        // 2. Exposure- and contrast-normalized luma (keeps dark-night subjects visible!)
        let invScale = Float(1.0 / max(std, 0.035))
        let meanF = Float(mean)
        var norm = [Float](repeating: 0, count: count)
        for i in 0..<count {
            norm[i] = max(-3.0, min(3.0, (rawLuma[i] - meanF) * invScale))
        }

        defer {
            prevNormLuma = norm
            prevTimestamp = timestamp
        }

        let dt = timestamp - prevTimestamp
        guard prevNormLuma.count == count, dt > 0.015, dt < 0.50 else {
            return currentEstimates(now: timestamp)
        }

        // 3. Convert 60 Hz gyro angular delta into sub-pixel global shift on 64x48 grid.
        //    Using continuous bilinear sampling eliminates +-0.5 small-pixel (+-31.5 full-px) rounding jitter!
        let scaleSmallToFull = 4032.0 / Double(Self.lumaW) // 63.0 px per small pixel
        let fPxSmall = fPxFull / scaleSmallToFull
        let gyroShiftXf = -fPxSmall * gyroDeltaRad.dyRad
        let gyroShiftYf =  fPxSmall * gyroDeltaRad.dxRad

        let w = Self.lumaW
        let h = Self.lumaH
        let bs = Self.blockSize
        let r = Self.searchRadius
        let gridSpan = 2 * r + 1

        @inline(__always)
        func samplePrevBilinear(_ fx: Double, _ fy: Double) -> Float {
            let cx = max(0.0, min(Double(w - 1), fx))
            let cy = max(0.0, min(Double(h - 1), fy))
            let x0 = Int(floor(cx))
            let y0 = Int(floor(cy))
            let x1 = min(w - 1, x0 + 1)
            let y1 = min(h - 1, y0 + 1)
            let tx = Float(cx - Double(x0))
            let ty = Float(cy - Double(y0))
            let row0 = y0 * w
            let row1 = y1 * w
            let v00 = prevNormLuma[row0 + x0]
            let v10 = prevNormLuma[row0 + x1]
            let v01 = prevNormLuma[row1 + x0]
            let v11 = prevNormLuma[row1 + x1]
            let top = v00 + (v10 - v00) * tx
            let bot = v01 + (v11 - v01) * tx
            return top + (bot - top) * ty
        }

        @inline(__always)
        func blockSAD(x0: Int, y0: Int, offsetX: Double, offsetY: Double) -> Float {
            var sad: Float = 0
            for dy in 0..<bs {
                let cRow = (y0 + dy) * w + x0
                let py = Double(y0 + dy) - offsetY
                for dx in 0..<bs {
                    let px = Double(x0 + dx) - offsetX
                    sad += abs(norm[cRow + dx] - samplePrevBilinear(px, py))
                }
            }
            return sad
        }

        // 4. 16x12 local 4x4 block matching around sub-pixel gyro-predicted shift with parabolic
        //    sub-pixel refinement + quantization noise gate (eliminates 63 px / 0.08 s = 787 px/s explosion!).
        var blockFlowsFull: [Double] = []
        var centralFlowsFull: [Double] = []
        blockFlowsFull.reserveCapacity(Self.gridW * Self.gridH)
        var activeBlocks = 0
        var totalEvaluated = 0
        var sadGrid = [Float](repeating: Float.greatestFiniteMagnitude, count: gridSpan * gridSpan)

        for by in 1..<(Self.gridH - 1) {
            for bx in 1..<(Self.gridW - 1) {
                let x0 = bx * bs
                let y0 = by * bs

                // Skip featureless dark sky/wall noise blocks
                var bMin: Float = 1e9, bMax: Float = -1e9
                for dy in 0..<bs {
                    let row = (y0 + dy) * w + x0
                    for dx in 0..<bs {
                        let val = norm[row + dx]
                        if val < bMin { bMin = val }
                        if val > bMax { bMax = val }
                    }
                }
                if (bMax - bMin) < 0.28 {
                    blockFlowsFull.append(0.0)
                    totalEvaluated += 1
                    continue
                }

                // Baseline SAD at exact sub-pixel gyro prediction (zero residual subject motion)
                let zeroSAD = blockSAD(x0: x0, y0: y0, offsetX: gyroShiftXf, offsetY: gyroShiftYf)
                let meanZeroDiff = zeroSAD / Float(bs * bs)

                var bestRawSAD = zeroSAD
                var bestPenSAD = zeroSAD
                var bestDx = 0
                var bestDy = 0

                if meanZeroDiff > 0.22 {
                    for i in 0..<sadGrid.count { sadGrid[i] = Float.greatestFiniteMagnitude }
                    for sy in -r...r {
                        let pyMin = Double(y0) - gyroShiftYf - Double(sy)
                        let pyMax = pyMin + Double(bs - 1)
                        if pyMin < 0.0 || pyMax > Double(h - 1) { continue }
                        for sx in -r...r {
                            let pxMin = Double(x0) - gyroShiftXf - Double(sx)
                            let pxMax = pxMin + Double(bs - 1)
                            if pxMin < 0.0 || pxMax > Double(w - 1) { continue }
                            let sad = (sx == 0 && sy == 0)
                                ? zeroSAD
                                : blockSAD(x0: x0, y0: y0, offsetX: gyroShiftXf + Double(sx), offsetY: gyroShiftYf + Double(sy))
                            sadGrid[(sy + r) * gridSpan + (sx + r)] = sad
                            // Regularization penalty favors zero/small shifts on ambiguous edges
                            let pen = sad + Float(abs(sx) + abs(sy)) * 0.12 * Float(bs * bs)
                            if pen < bestPenSAD {
                                bestPenSAD = pen
                                bestRawSAD = sad
                                bestDx = sx
                                bestDy = sy
                            }
                        }
                    }
                }

                // Noise gate: accept a non-zero shift ONLY when SAD drops significantly over zero-shift,
                // and refine to sub-pixel precision via 1D parabolic interpolation so 1-grid-pixel edge
                // noise cannot explode to 63 px / 0.08 s = 787 px/s!
                var dispSmall = 0.0
                let meanGain = (zeroSAD - bestRawSAD) / Float(bs * bs)
                let isSingleGridStep = (abs(bestDx) <= 1 && abs(bestDy) <= 1)
                let requiredRatio: Float = isSingleGridStep ? 0.62 : 0.72
                if (bestDx != 0 || bestDy != 0)
                    && bestRawSAD < zeroSAD * requiredRatio
                    && meanGain > 0.14 {
                    var subDx = Double(bestDx)
                    var subDy = Double(bestDy)
                    let gx = bestDx + r
                    let gy = bestDy + r
                    let cVal = Double(sadGrid[gy * gridSpan + gx])
                    if bestDx > -r && bestDx < r {
                        let lVal = Double(sadGrid[gy * gridSpan + (gx - 1)])
                        let rVal = Double(sadGrid[gy * gridSpan + (gx + 1)])
                        let denom = lVal - 2.0 * cVal + rVal
                        if lVal.isFinite && rVal.isFinite && denom > 1e-4 {
                            subDx += max(-0.5, min(0.5, 0.5 * (lVal - rVal) / denom))
                        }
                    }
                    if bestDy > -r && bestDy < r {
                        let uVal = Double(sadGrid[(gy - 1) * gridSpan + gx])
                        let dVal = Double(sadGrid[(gy + 1) * gridSpan + gx])
                        let denom = uVal - 2.0 * cVal + dVal
                        if uVal.isFinite && dVal.isFinite && denom > 1e-4 {
                            subDy += max(-0.5, min(0.5, 0.5 * (uVal - dVal) / denom))
                        }
                    }
                    // Subtract 0.45 small-pixel quantization deadzone floor
                    let rawMag = sqrt(subDx * subDx + subDy * subDy)
                    dispSmall = max(0.0, rawMag - 0.45)
                } else {
                    // Genuine large appearance change only (high threshold ignores AE/noise flicker)
                    let residualMean = bestRawSAD / Float(bs * bs)
                    if meanZeroDiff > 0.78 && residualMean > 0.68 {
                        dispSmall = min(Double(r), Double(meanZeroDiff - 0.60) * 1.5)
                    }
                }

                let velFull = (dispSmall * scaleSmallToFull) / dt
                blockFlowsFull.append(velFull)
                if bx >= 3 && bx <= 12 && by >= 2 && by <= 9 {
                    centralFlowsFull.append(velFull)
                }
                if velFull >= 30.0 { activeBlocks += 1 }
                totalEvaluated += 1
            }
        }

        blockFlowsFull.sort()
        centralFlowsFull.sort()
        let p95Idx = max(0, min(blockFlowsFull.count - 1, Int(Double(blockFlowsFull.count - 1) * 0.95)))
        let medIdx = max(0, blockFlowsFull.count / 2)
        let c95Idx = max(0, min(centralFlowsFull.count - 1, Int(Double(centralFlowsFull.count - 1) * 0.95)))

        let p95Flow = blockFlowsFull.isEmpty ? 0.0 : blockFlowsFull[p95Idx]
        let medFlow = blockFlowsFull.isEmpty ? 0.0 : blockFlowsFull[medIdx]
        let c95Flow = centralFlowsFull.isEmpty ? p95Flow : centralFlowsFull[c95Idx]
        let activeFrac = Double(activeBlocks) / Double(max(1, totalEvaluated))

        peakFlowEMA = 0.60 * peakFlowEMA + 0.40 * p95Flow
        peakFlowDecayedMax = max(p95Flow, peakFlowDecayedMax * 0.80)
        centralFlowEMA = 0.60 * centralFlowEMA + 0.40 * c95Flow
        globalFlowEMA = 0.70 * globalFlowEMA + 0.30 * medFlow
        activeFracEMA = 0.65 * activeFracEMA + 0.35 * activeFrac

        return currentEstimates(now: timestamp)
    }

    public func currentEstimates(now: TimeInterval) -> (SubjectMotionEstimate, SceneMotionEstimate) {
        let person = now <= personDetectedUntil
        let animal = now <= animalDetectedUntil
        let effectivePeak = max(peakFlowEMA, peakFlowDecayedMax * 0.75)

        // Require spatial block coherence (activeFracEMA) so 1-2 noisy blocks never trigger .walking/.fast
        let cls: SubjectMotionClass
        if (effectivePeak >= 160.0 && activeFracEMA >= 0.04) || (animal && effectivePeak >= 45.0) {
            cls = .fast
        } else if (effectivePeak >= 55.0 && activeFracEMA >= 0.03) || (person && effectivePeak >= 32.0 && activeFracEMA >= 0.02) || animal {
            cls = .walking
        } else if (effectivePeak >= 20.0 && activeFracEMA >= 0.02) || person {
            cls = .slow
        } else {
            cls = .static
        }

        let subj = SubjectMotionEstimate(
            peakBlockFlowPxPerSec: effectivePeak,
            centralBlockFlowPxPerSec: centralFlowEMA,
            activeSubjectFraction: activeFracEMA,
            personDetected: person,
            animalDetected: animal,
            subjectClass: cls
        )
        let scene = SceneMotionEstimate(
            globalResidualFlowPxPerSec: globalFlowEMA,
            movingAreaFraction: activeFracEMA,
            isSceneStatic: globalFlowEMA < 14.0 && activeFracEMA < 0.05
        )
        return (subj, scene)
    }

    /// Downsamples a Y-plane (420f/420v/x420/xf20) or 32BGRA `CVPixelBuffer` directly to 64x48 Float32 luma (<0.12 ms).
    public static func extractLuma64x48(from pb: CVPixelBuffer) -> [Float]? {
        let flags = CVPixelBufferLockFlags.readOnly
        guard CVPixelBufferLockBaseAddress(pb, flags) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(pb, flags) }

        let fmt = CVPixelBufferGetPixelFormatType(pb)
        let planeCount = CVPixelBufferGetPlaneCount(pb)
        let w = planeCount > 0 ? CVPixelBufferGetWidthOfPlane(pb, 0) : CVPixelBufferGetWidth(pb)
        let h = planeCount > 0 ? CVPixelBufferGetHeightOfPlane(pb, 0) : CVPixelBufferGetHeight(pb)
        let stride = planeCount > 0 ? CVPixelBufferGetBytesPerRowOfPlane(pb, 0) : CVPixelBufferGetBytesPerRow(pb)
        guard w >= lumaW, h >= lumaH,
              let base = (planeCount > 0 ? CVPixelBufferGetBaseAddressOfPlane(pb, 0) : CVPixelBufferGetBaseAddress(pb)) else {
            return nil
        }

        let is10Bit = (fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
                    || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange)
        let isVideoRange = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
                         || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange)

        var out = [Float](repeating: 0, count: lumaW * lumaH)
        if planeCount == 0 {
            let bytes = base.assumingMemoryBound(to: UInt8.self)
            for gy in 0..<lumaH {
                let sy = (gy * h) / lumaH
                let row = sy * stride
                for gx in 0..<lumaW {
                    let sx = (gx * w) / lumaW
                    let off = row + sx * 4
                    let b = Float(bytes[off]), g = Float(bytes[off + 1]), r = Float(bytes[off + 2])
                    out[gy * lumaW + gx] = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
                }
            }
        } else if is10Bit {
            // CoreVideo 10-bit bi-planar Y plane stores 10-bit code values in the MSB of UInt16 (<< 6).
            let rawBytes = base.assumingMemoryBound(to: UInt8.self)
            for gy in 0..<lumaH {
                let sy = (gy * h) / lumaH
                let rowPtr = (rawBytes + sy * stride).withMemoryRebound(to: UInt16.self, capacity: w) { $0 }
                for gx in 0..<lumaW {
                    let sx = (gx * w) / lumaW
                    let code10 = Float(rowPtr[sx] >> 6)
                    let norm = isVideoRange ? (code10 - 64.0) / 876.0 : code10 / 1023.0
                    out[gy * lumaW + gx] = max(0.0, min(1.0, norm))
                }
            }
        } else {
            let bytes = base.assumingMemoryBound(to: UInt8.self)
            for gy in 0..<lumaH {
                let sy = (gy * h) / lumaH
                let row = sy * stride
                for gx in 0..<lumaW {
                    let sx = (gx * w) / lumaW
                    let code8 = Float(bytes[row + sx])
                    let norm = isVideoRange ? (code8 - 16.0) / 219.0 : code8 / 255.0
                    out[gy * lumaW + gx] = max(0.0, min(1.0, norm))
                }
            }
        }
        return out
    }
}

/// Estimator 4: AF Confidence Tracker (monitors isAdjustingFocus + lensPosition actuator velocity).
public final class AFConfidenceTracker {
    private var lastLensPos: Float = 0.5
    private var lastSampleTime: TimeInterval = 0
    private var lensVelEMA: Float = 0
    private var stableSince: TimeInterval?
    private var lastTapTime: TimeInterval?

    public init() {}

    public func recordFocusTap(at timestamp: TimeInterval) {
        lastTapTime = timestamp
        stableSince = nil
    }

    public func update(focusModeRaw: Int, isAdjustingFocus: Bool, lensPosition: Float, now: TimeInterval) -> AFConfidenceEstimate {
        if lastSampleTime > 0 && now > lastSampleTime {
            let dt = Float(max(1e-3, now - lastSampleTime))
            let vel = abs(lensPosition - lastLensPos) / dt
            lensVelEMA = 0.5 * lensVelEMA + 0.5 * vel
        }
        lastLensPos = lensPosition
        lastSampleTime = now

        let isLocked = (focusModeRaw == 0) // AVCaptureDevice.FocusMode.locked == 0
        if isLocked || (!isAdjustingFocus && lensVelEMA < 0.08) {
            if stableSince == nil { stableSince = now }
        } else {
            stableSince = nil
        }

        let stableDur = stableSince.map { max(0.0, now - $0) } ?? 0.0
        let confidence: Float
        if isLocked {
            confidence = 1.0
        } else if isAdjustingFocus {
            confidence = max(0.10, 0.35 - min(0.25, lensVelEMA * 0.4))
        } else {
            let timeRamp = Float(min(1.0, stableDur / 0.15))
            let velPenalty = min(0.4, lensVelEMA * 2.0)
            confidence = max(0.35, min(1.0, 0.65 + 0.35 * timeRamp - velPenalty))
        }

        return AFConfidenceEstimate(
            focusModeRaw: focusModeRaw,
            isAdjustingFocus: isAdjustingFocus,
            lensPositionNormalized: max(0.0, min(1.0, lensPosition)),
            lensVelocityPerSec: lensVelEMA,
            stableDurationSec: stableDur,
            afConfidenceScore: confidence,
            tapFocusAgeSec: lastTapTime.map { max(0.0, now - $0) }
        )
    }
}

// MARK: - 4. Runtime Native Zoom & GDC Mapper (Fixes 44 mm / 1.839x Crop & Low-Light UW Trap)

public struct VirtualCameraCalibration: Codable, Equatable, Sendable {
    public let ultraWideFocalMM: Double            // e.g. 13.0
    public let wideNativeFocalMM: Double           // e.g. 24.0
    public let teleNativeFocalMM: Double           // e.g. 100.0
    public let virtualWideSwitchFactor: Double     // e.g. 2.0
    public let virtualTeleSwitchFactor: Double?    // e.g. 8.0
    public let secondaryNativeZoomFactors: [Double] // e.g. [4.0, 16.0] from activeFormat.secondaryNativeResolutionZoomFactors
    public let minAvailableZoomFactor: Double
    public let maxAvailableZoomFactor: Double
    public let gdcFOVScaleRatio: Double            // 1.0 when GDC disabled on Main/Tele!

    public init(
        ultraWideFocalMM: Double = 13.0,
        wideNativeFocalMM: Double = 24.0,
        teleNativeFocalMM: Double = 100.0,
        virtualWideSwitchFactor: Double = 2.0,
        virtualTeleSwitchFactor: Double? = 8.0,
        secondaryNativeZoomFactors: [Double] = [4.0, 16.0],
        minAvailableZoomFactor: Double = 1.0,
        maxAvailableZoomFactor: Double = 30.0,
        gdcFOVScaleRatio: Double = 1.0
    ) {
        self.ultraWideFocalMM = ultraWideFocalMM
        self.wideNativeFocalMM = wideNativeFocalMM
        self.teleNativeFocalMM = teleNativeFocalMM
        self.virtualWideSwitchFactor = virtualWideSwitchFactor
        self.virtualTeleSwitchFactor = virtualTeleSwitchFactor
        self.secondaryNativeZoomFactors = secondaryNativeZoomFactors
        self.minAvailableZoomFactor = minAvailableZoomFactor
        self.maxAvailableZoomFactor = maxAvailableZoomFactor
        self.gdcFOVScaleRatio = gdcFOVScaleRatio
    }
}

public enum NativeZoomMapper {
    /// Default launch focal length: true 24 mm (1x optical Main, 100% sensor area — zero forced 35 mm crop!).
    public static let defaultFocalMM: Double = 24.0
    /// Rectilinear Ultra-Wide base focal stop (`16 mm`, `1.20x` clean center crop -> `3360x2520 = 8.47 MP`).
    public static let ultraWideBaseFocalMM: Double = 16.0
    public static let ultraWideBaseCrop: Double = 1.20

    /// Smooth rectilinear Ultra-Wide crop curve across `16.0...23.99 mm` (`1.20x` at `16 mm` -> `1.799x` at `23.99 mm`)
    /// with zero `[21, 24)` hard-snap dead zone.
    public static func ultraWideCrop(forFocalMM focalMM: Double) -> Double {
        let clamped = max(focalMM, ultraWideBaseFocalMM)
        return ultraWideBaseCrop * (clamped / ultraWideBaseFocalMM)
    }

    /// Sensor-native GDC policy (AVCaptureDevice.h:2267):
    /// RAW never receives GDC; disabling GDC on Main/Tele guarantees 1:1 preview-to-RAW FOV AND exact
    /// secondaryNativeResolutionZoomFactors alignment (fixes 44 mm / 1.839x silent crop!).
    /// Keep GDC enabled ONLY on Ultra-Wide (rectilinear 16 mm Leica stop via 1.20x center crop + DNG WarpRectilinear)
    /// where barrel distortion is optically significant so verticals stay straight with zero fisheye bend.
    public static func shouldEnableGDC(for constituent: ConstituentTag) -> Bool {
        constituent == .uw
    }

    /// Low-light Ultra-Wide hysteresis guard: prevents accidental 16.5..23.8 mm dial slip onto f/2.2 UW
    /// (which caused a -28.8 dB SNR collapse in 12.7morn bad1.HEIC!). User can still enter UW deliberately
    /// by dialing <= 16 mm or tapping the explicit 16 mm preset.
    public static func applyLowLightFocalGuard(
        requestedFocalMM: Double,
        explicitPresetTap: Bool,
        ev100: Float,
        wideNativeFocalMM: Double = 24.0
    ) -> Double {
        guard !explicitPresetTap, ev100 < 3.5 else { return requestedFocalMM }
        if requestedFocalMM > ultraWideBaseFocalMM && requestedFocalMM < wideNativeFocalMM {
            return wideNativeFocalMM
        }
        return requestedFocalMM
    }

    /// Computes exact `videoZoomFactor` anchored to runtime `secondaryNativeResolutionZoomFactors`
    /// and switchover factors, compensating for GDC scale if GDC is active on a virtual device.
    public static func videoZoomFactor(forFocalMM mm: Double, cal: VirtualCameraCalibration) -> Double {
        let wideF = max(1.0, cal.virtualWideSwitchFactor)
        let switchEps = 0.006
        let gdc = max(1.0, cal.gdcFOVScaleRatio)

        // Identify exact runtime 2x Main secondary native zoom factor (around 2.0 * wideF)
        let wide2xTarget = wideF * 2.0
        let main2xNativeFactor = cal.secondaryNativeZoomFactors.first {
            abs($0 - wide2xTarget) / max(wide2xTarget, 1.0) < 0.12
        }

        // Identify exact runtime 8x Tele secondary native zoom factor (around 2.0 * teleF)
        let tele2xNativeFactor: Double? = cal.virtualTeleSwitchFactor.flatMap { teleF in
            let target = teleF * 2.0
            return cal.secondaryNativeZoomFactors.first {
                abs($0 - target) / max(target, 1.0) < 0.12
            }
        }

        let rawFactor: Double
        if mm < cal.wideNativeFocalMM - 0.15, cal.ultraWideFocalMM < cal.wideNativeFocalMM - 0.5, wideF > 1.01 {
            // Ultra-Wide range [13 mm .. 23.8 mm)
            let ratio = max(1.0, mm / max(cal.ultraWideFocalMM, 1.0))
            rawFactor = min(wideF - 0.002, ratio)
        } else if let teleF = cal.virtualTeleSwitchFactor, mm >= cal.teleNativeFocalMM - 0.5 {
            // Telephoto range [100 mm .. 200+ mm]
            let twoXTeleMM = cal.teleNativeFocalMM * 2.0
            if abs(mm - twoXTeleMM) <= 2.5, let native8x = tele2xNativeFactor {
                // Exact snap to Tele 8x secondaryNativeResolutionZoomFactor (+ tiny epsilon so RAW crosses threshold!)
                rawFactor = max(native8x, native8x * gdc) + 0.004
            } else {
                let ratio = max(1.0, mm / cal.teleNativeFocalMM)
                rawFactor = max(teleF + switchEps, teleF * ratio * gdc)
            }
        } else if abs(mm - cal.wideNativeFocalMM * 2.0) <= 1.5, let native2x = main2xNativeFactor {
            // Exact snap to Main 48 mm (2x) secondaryNativeResolutionZoomFactor (+ GDC compensation if active)
            rawFactor = max(native2x, native2x * gdc) + 0.004
        } else {
            // Main range [24 mm .. tele)
            let ratio = max(1.0, mm / cal.wideNativeFocalMM)
            let candidate = max(wideF + switchEps, wideF * ratio * gdc)
            if let teleF = cal.virtualTeleSwitchFactor {
                rawFactor = min(teleF - 0.002, candidate)
            } else {
                rawFactor = candidate
            }
        }

        return min(max(rawFactor, cal.minAvailableZoomFactor), cal.maxAvailableZoomFactor)
    }

    /// Evaluates Estimators 6 & 7 (Effective RAW Focal Length + Honest Crop Magnification).
    public static func assessFocalAndCrop(
        requestedFocalMM: Double,
        actualConstituent: ConstituentTag,
        videoZoomFactor: Double,
        softwareCrop: Double,
        is48MPReadout: Bool,
        cal: VirtualCameraCalibration
    ) -> (EffectiveFocalLengthEstimate, CropMagnificationEstimate) {
        let nativeMM: Double
        switch actualConstituent {
        case .uw:    nativeMM = cal.ultraWideFocalMM
        case .main:  nativeMM = cal.wideNativeFocalMM
        case .tele:  nativeMM = cal.teleNativeFocalMM
        case .front: nativeMM = 24.0
        }

        let expected: ConstituentTag
        if actualConstituent == .front {
            expected = .front
        } else if requestedFocalMM < cal.wideNativeFocalMM - 0.5 {
            expected = .uw
        } else if (cal.virtualTeleSwitchFactor != nil || actualConstituent == .tele) && requestedFocalMM >= cal.teleNativeFocalMM - 1.5 {
            expected = .tele
        } else {
            expected = .main
        }
        let mismatch = (actualConstituent != .front && expected != actualConstituent)

        // Effective RAW focal length accounts for GDC NOT being applied to RAW (AVCaptureDevice.h:2267)
        let gdc = max(1.0, cal.gdcFOVScaleRatio)
        let constituentBaseFactor: Double
        switch actualConstituent {
        case .uw:    constituentBaseFactor = 1.0
        case .main:  constituentBaseFactor = cal.virtualWideSwitchFactor
        case .tele:  constituentBaseFactor = cal.virtualTeleSwitchFactor ?? cal.virtualWideSwitchFactor
        case .front: constituentBaseFactor = 1.0
        }
        let hwZoomOnConstituent = max(1.0, (videoZoomFactor / max(constituentBaseFactor, 1.0)) / gdc)
        let totalCrop = max(hwZoomOnConstituent, max(1.0, softwareCrop))
        let effRawFocal = nativeMM * totalCrop

        // Check if current zoom sits at or above a runtime secondaryNativeResolutionZoomFactor on the active lens
        let matchedSec = cal.secondaryNativeZoomFactors.first { f in
            // Must be within [-1%, +10%] of the secondary native factor on the active constituent
            let relToBase = f / max(constituentBaseFactor, 1.0)
            guard relToBase >= 1.85 && relToBase <= 2.25 else { return false }
            let rawZoomRatio = videoZoomFactor / gdc
            return rawZoomRatio >= f * 0.995 && rawZoomRatio <= f * 1.06
        }

        let linearCrop: Double
        let isNative: Bool
        if let secF = matchedSec, softwareCrop <= 1.02 {
            let overSec = max(1.0, (videoZoomFactor / gdc) / secF)
            linearCrop = overSec
            isNative = (overSec <= 1.04) && !mismatch
        } else if let secF = cal.secondaryNativeZoomFactors.first(where: {
            let r = $0 / max(constituentBaseFactor, 1.0)
            return r >= 1.85 && r <= 2.25 && (videoZoomFactor / gdc) >= $0 * 0.995
        }) {
            // Above 2x secondary native readout (e.g., 63 mm on 2x Main -> linear crop relative to 48 mm)
            linearCrop = max(1.0, ((videoZoomFactor / gdc) / secF) * max(1.0, softwareCrop))
            isNative = false
        } else {
            linearCrop = totalCrop
            let isUltraWideBaseStop = (actualConstituent == .uw && totalCrop <= ultraWideBaseCrop + 0.02)
            isNative = (totalCrop <= 1.05 || isUltraWideBaseStop) && !mismatch
        }

        let baseMP = is48MPReadout ? 48.0 : 12.192768 // 4032x3024 native readout (8.47 MP at 1.20x 16mm UW)
        let effMP = baseMP / (linearCrop * linearCrop)
        // 35mm on 12MP Main Bayer (1.46x -> 5.73 MP, 2760x2070) and 16mm rectilinear UW (1.20x -> 8.47 MP, 3360x2520)
        // are crisp intentional Leica stops; only flag destructive crop below 5.0 MP (> 1.56x on 12MP) or on lens mismatch.
        let destructive = (actualConstituent != .front) && (!isNative) && (effMP < 5.0 || mismatch)

        // Horizontal 35mm sensor width = 36 mm => hFOV = 2 * atan(18 / f35) => f_px = (4032/2) / (18/f35) = 112 * f35
        let fPx = 112.0 * max(12.0, effRawFocal)

        let focalEst = EffectiveFocalLengthEstimate(
            requestedFocalMM: requestedFocalMM,
            actualConstituent: actualConstituent,
            constituentNativeFocalMM: nativeMM,
            gdcFOVScaleRatio: gdc,
            effectiveRawFocalMM: effRawFocal,
            effectivePixelsPerRadian: fPx
        )
        let cropEst = CropMagnificationEstimate(
            linearCropRatio: linearCrop,
            totalCropFrom1xOptical: totalCrop,
            effectiveNativeMegapixels: effMP,
            isSensorNative: isNative,
            isDestructiveCrop: destructive,
            constituentMismatch: mismatch,
            matchedSecondaryNativeFactor: matchedSec
        )
        return (focalEst, cropEst)
    }
}

// MARK: - 5. Estimator 8: Physics Shot + Read Noise Model & Bayer Burst Calibrator

public enum NoiseModel {
    /// Predicts single-frame SNR (dB), required ISO for a target shutter, underexposure EV, and normalized noiseRisk [0,1].
    public static func estimateNoiseRisk(
        ev100: Float,
        aperture: Double,
        targetShutterSec: Double,
        constituent: ConstituentTag,
        crop: CropMagnificationEstimate
    ) -> NoiseRiskEstimate {
        // Required ISO to reach meter-neutral exposure at targetShutterSec:
        // EV100 = log2(N^2 / t) - log2(ISO / 100) => ISO = 100 * (N^2 / t) / 2^EV100
        let n = max(1.4, aperture)
        let t = max(1e-5, targetShutterSec)
        let neededISO = Float(100.0 * ((n * n) / t) / exp2(Double(ev100)))
        let hardMax = constituent.hardISOCeiling
        let clampedISO = max(25.0, min(hardMax, neededISO))
        let underExpEV: Float = neededISO > hardMax ? -Float(log2(Double(neededISO / hardMax))) : 0.0

        // Calibrated against empirical 12.7morn Apple MakerNotes SNR:
        // Main 1x ISO 100 (~54 dB), ISO 1600 (~35 dB), ISO 8000 (~18 dB), UW 1.65x ISO 3200 (~-10..0 dB).
        let cropAreaPenaltyDB = 10.0 * log10(1.0 / max(1.0, crop.linearCropRatio * crop.linearCropRatio))
        let modulePenaltyDB = 10.0 * log10(max(0.05, constituent.relativeSensorEfficiency))
        let isoPenaltyDB = 10.0 * log10(100.0 / Double(max(25.0, clampedISO)))
        let underExpPenaltyDB = Double(underExpEV) * 3.0 // Each EV underexposure loses ~3 dB photon shot SNR
        let snrDB = Float(54.0 + isoPenaltyDB + modulePenaltyDB + cropAreaPenaltyDB + underExpPenaltyDB)

        // Smooth noiseRisk [0, 1]: 0.0 at SNR >= 40 dB (clean daylight), 1.0 at SNR <= 16 dB (high-ISO night)
        let risk = max(0.0, min(1.0, (40.0 - snrDB) / 24.0))
        let exceedsCeiling = (neededISO > hardMax * 1.15) || (snrDB < 15.0)

        return NoiseRiskEstimate(
            predictedSingleFrameISO: clampedISO,
            predictedSingleFrameSNRdB: snrDB,
            predictedUnderexposureEV: underExpEV,
            noiseRisk0to1: risk,
            exceedsUsableSensorCeiling: exceedsCeiling
        )
    }

    /// Physical ISO-calibrated shot + read noise variance parameters for BayerBurstEngine Wiener ghost rejection.
    /// Fixes BayerBurstEngine.swift:223-225's hardcoded ISO-invariant constants!
    public static func bayerBurstWienerNoise(
        iso: Float,
        dnSpan: Float,
        dngNoiseProfileS: Float? = nil,
        dngNoiseProfileO: Float? = nil
    ) -> (noiseShot: Float, noiseRead: Float) {
        if let s = dngNoiseProfileS, let o = dngNoiseProfileO, s > 0, o >= 0 {
            return (max(1e-6, s * dnSpan), max(1e-6, sqrt(o) * dnSpan))
        }
        let isoScale = max(0.5, iso / 100.0)
        // Shot variance scales linearly with ISO gain; read noise floor scales sub-linearly on DCG sensors
        let shot = Float(0.00028) * isoScale * dnSpan
        let read = Float(0.0012) * sqrt(isoScale) * dnSpan
        return (shot, read)
    }
}

// MARK: - 6. Sharpness-Preserving Shutter & 4-Mode Capture Policy Planner

public struct CaptureExecutionPlan: Codable, Equatable, Sendable {
    public let executionMode: CaptureExecutionMode
    public let formatPreference: CaptureFormatPreference
    public let prioritization: CapturePrioritizationLevel
    public let targetShutterCeilingSec: Double
    public let useCustomLockedExposure: Bool
    public let customExposureDurationSec: Double?
    public let customISO: Float?
    public let use48MP: Bool
    public let resolutionReason: String
    public let maxAFWaitMs: Double
    public let requestPairedCompanion: Bool      // FALSE in production; TRUE only when Diagnostics enabled
    public let bayerBurstFrameCount: Int         // 1 unless bayerBurst mode
    public let policyReason: String
}

public enum CapturePolicyPlanner {
    /// Canonical 6-frame Hasinoff SIGGRAPH 2016 Hanning tile-blended Bayer RAW burst count.
    public static let defaultBayerBurstFrameCount: Int = 6

    /// Crash-safe gate for `AVCapturePhotoOutput.isDepthDataDeliveryEnabled` during session configuration.
    /// CRITICAL iOS constraint: `isDepthDataDeliveryEnabled = true` crashes or throws on `AVCapturePhotoOutput`
    /// when combined with multi-frame Bayer RAW bursts (`AVCapturePhotoBracketSettings`) or unsupported 48MP formats.
    public static func shouldEnablePhotoOutputDepthDelivery(
        outputSupportsDepth: Bool,
        bayerBurstConfigured: Bool,
        is48MPConfigured: Bool
    ) -> Bool {
        outputSupportsDepth && !bayerBurstConfigured && !is48MPConfigured
    }

    /// Crash-safe gate for `AVCapturePhotoSettings.isDepthDataDeliveryEnabled` at capture time.
    /// Returns `true` ONLY when `outputSupportsDepth`, `outputDepthEnabled`, `executionMode != .bayerBurst`,
    /// `!is48MP`, and `!isBracketedCapture` ALL hold.
    public static func shouldEnableDepthDataDelivery(
        outputSupportsDepth: Bool,
        outputDepthEnabled: Bool,
        executionMode: CaptureExecutionMode,
        is48MP: Bool,
        isBracketedCapture: Bool = false
    ) -> Bool {
        outputSupportsDepth
            && outputDepthEnabled
            && executionMode != .bayerBurst
            && !is48MP
            && !isBracketedCapture
    }

    /// Snappy Leica indoor/cafe/night BV- and ISO-driven Bayer RAW burst frame count:
    ///   - `BV >= 3.0` (Daylight & Lit Indoor / Cafe / Shade): ALWAYS `4` frames (single bracket)
    ///   - `1.0 <= BV < 3.0` (Dim Indoor / Dusk): `4` frames, upgrading to `8` frames ONLY when `iso >= 640 && isSteady`
    ///   - `BV < 1.0` (True Dark Night): `12` frames (`3x4`) when steady (`gyro < 0.08 rad/s`), else `8` frames (`2x4`)
    public static func leicaBurstFrameCount(
        forBV bv: Double,
        isSteady: Bool,
        iso: Float = 100.0
    ) -> Int {
        if bv >= 3.0 { return 4 }
        if bv >= 1.0 { return (iso >= 640.0 && isSteady) ? 8 : 4 }
        return isSteady ? 12 : 8
    }

    /// Tightened Leica indoor/cafe/night BV-driven shutter ceiling (steady handheld):
    ///   - `BV >= 3` (`3 <= BV < 7` & Daylight): `1/60s` Main, `1/40s` UW, `1/100s` Tele
    ///   - `1 <= BV < 3` (Dim Indoor / Dusk):    `1/40s` Main, `1/25s` UW, `1/80s` Tele
    ///   - `BV < 1` (Night):                     `1/20s` Main, `1/15s` UW, `1/50s` Tele
    public static func leicaBVShutterCeiling(for constituent: ConstituentTag, bv: Double) -> Double {
        if bv >= 3.0 {
            switch constituent {
            case .main:  return 1.0 / 60.0
            case .uw:    return 1.0 / 40.0
            case .tele:  return 1.0 / 100.0
            case .front: return 1.0 / 60.0
            }
        } else if bv >= 1.0 {
            switch constituent {
            case .main:  return 1.0 / 40.0
            case .uw:    return 1.0 / 25.0
            case .tele:  return 1.0 / 80.0
            case .front: return 1.0 / 40.0
            }
        } else {
            switch constituent {
            case .main:  return 1.0 / 20.0
            case .uw:    return 1.0 / 15.0
            case .tele:  return 1.0 / 50.0
            case .front: return 1.0 / 25.0
            }
        }
    }

    /// Computes tightened Leica BV + gyro-gated OIS shutter ceiling from the 8 estimators:
    ///   - `BV >= 3` (Daylight / Indoor / Cafe): `1/60s` Main, `1/40s` UW, `1/100s` Tele
    ///   - `1 <= BV < 3` (Dim Indoor / Dusk):    `1/40s` Main, `1/30s` UW, `1/80s` Tele
    ///   - `BV < 1` (Night):                     `1/20s` Main, `1/15s` UW, `1/50s` Tele
    /// Tightens smoothly with gyro velocity via `SystemAMeteringEngine.oisShutterFloor`.
    public static func computeShutterCeiling(
        world: CaptureWorldState,
        userIntent: UserCaptureIntent
    ) -> (ceilingSec: Double, regime: String) {
        let constituent = world.focalLength.actualConstituent
        let fEff = max(13.0, world.focalLength.effectiveRawFocalMM)
        let ev100 = world.illumination.physicalEV100
        let bv = Double(world.illumination.brightnessValueBV)
        let cam = world.cameraMotion
        let subj = world.subjectMotion
        let scene = world.sceneMotion

        let focalTier: Int
        if fEff >= 156.0      { focalTier = 3 } // 200mm class
        else if fEff >= 85.0  { focalTier = 2 } // 100mm class
        else if fEff >= 42.0  { focalTier = 1 } // 48mm class
        else                  { focalTier = 0 } // 18..41mm (Main/UW)

        // 1. Explicit Slow Shutter Mode OR Verified Tripod Stationary (>= 0.8 s, zero moving subjects)
        let noLivingSubjects = !subj.personDetected && !subj.animalDetected && subj.subjectClass == .static
        if userIntent == .explicitSlowShutter && noLivingSubjects && scene.isSceneStatic {
            let slowCaps = [1.0 / 4.0, 1.0 / 10.0, 1.0 / 20.0, 1.0 / 40.0]
            return (slowCaps[focalTier], "explicit_slow_shutter")
        }
        if cam.isTripodStationary && noLivingSubjects && scene.isSceneStatic && ev100 < 4.0 {
            let tripodCaps = [1.0 / 10.0, 1.0 / 15.0, 1.0 / 30.0, 1.0 / 60.0]
            return (tripodCaps[focalTier], "verified_tripod_static")
        }

        // 2. Tightened Leica BV Shutter Table intersected with continuous gyro-gated OIS floor:
        //    Guarantees crisp indoor/cafe/night shutters while tightening further when camera moves.
        let effectiveGyro = 0.75 * cam.gyroRMSRadPerSec + 0.25 * cam.gyroPeakRadPerSec
        let bvCeiling = leicaBVShutterCeiling(for: constituent, bv: bv)
        let oisFloor = SystemAMeteringEngine.oisShutterFloor(
            for: constituent,
            focalMM: fEff,
            gyroRadPerSec: effectiveGyro
        )
        let combinedCeiling = min(bvCeiling, oisFloor)

        // In bright daylight (EV100 >= 7.0) with confirmed moving subject, allow gentle motion tightening
        // within the gyro-fast envelope (never forcing 1/250s-1/640s in dim/night scenes!).
        if ev100 >= 7.0 && subj.subjectClass >= .walking {
            let fastEnvelope = SystemAMeteringEngine.oisShutterFloor(
                for: constituent,
                focalMM: fEff,
                gyroRadPerSec: subj.subjectClass == .fast ? 0.60 : 0.35
            )
            return (min(combinedCeiling, fastEnvelope), subj.subjectClass == .fast ? "leica_daylight_fast" : "leica_daylight_walking")
        }

        let regime: String
        if effectiveGyro > 0.25 {
            regime = "leica_gyro_active"
        } else if bv >= 7.0 {
            regime = "leica_daylight"
        } else if bv >= 3.0 {
            regime = "leica_indoor_cafe"
        } else if bv >= 1.0 {
            regime = "leica_dim_indoor"
        } else {
            regime = "leica_night"
        }
        return (combinedCeiling, regime)
    }

    /// Evaluates strict 6-condition gate for 48MP ProRAW vs 12MP Quad-Bayer binned baseline.
    public static func decideResolution(
        userRequested48MP: Bool,
        proRAWAvailable: Bool,
        has48MPDimensions: Bool,
        world: CaptureWorldState,
        currentISO: Float,
        thermal: ThermalCondition,
        memoryFootprintMB: Double
    ) -> (use48MP: Bool, reason: String) {
        guard proRAWAvailable, has48MPDimensions else {
            return (false, "12mp_no_48mp_readout")
        }
        guard userRequested48MP else {
            return (false, "12mp_binned_default")
        }
        guard world.crop.isSensorNative && world.crop.totalCropFrom1xOptical <= 1.05 else {
            return (false, "12mp_stepdown_crop_or_mismatch")
        }
        guard world.illumination.physicalEV100 >= 8.5 && currentISO <= 160.0 else {
            return (false, String(format: "12mp_stepdown_light(EV100=%.1f,ISO=%.0f)", world.illumination.physicalEV100, currentISO))
        }
        guard world.cameraMotion.isHandSteady && world.subjectMotion.subjectClass == .static else {
            return (false, "12mp_stepdown_motion")
        }
        guard thermal == .nominal || thermal == .fair else {
            return (false, "12mp_stepdown_thermal_\(thermal.rawValue)")
        }
        guard memoryFootprintMB < 750.0 else {
            return (false, String(format: "12mp_stepdown_memory_%.0fMB", memoryFootprintMB))
        }
        return (true, "48mp_verified_bright_static_native")
    }

    /// Master Capture Policy Planner:
    /// Defaults 100% to multi-frame Bayer RAW burst across ALL 3 physical rear lenses (Main 24/28/35/48mm,
    /// rectilinear UW 18mm at 1.38x crop, Tele 100mm) and ALL lighting regimes whenever `bayerRAWAvailable`
    /// and `userIntent != .highRes48MP`.
    /// Falls back to `.proRAW12`/`.proRAW48` ONLY when explicitly requested or when Bayer RAW is unsupported (e.g., front camera).
    public static func planCapture(
        world: CaptureWorldState,
        userIntent: UserCaptureIntent,
        proRAWAvailable: Bool,
        bayerRAWAvailable: Bool,
        has48MPDimensions: Bool,
        supportsCustomExposureOnDevice: Bool,
        deviceMinExposureSec: Double,
        deviceMaxExposureSec: Double,
        deviceMinISO: Float,
        deviceMaxISO: Float,
        currentDeviceISO: Float,
        currentDeviceExposureSec: Double,
        thermal: ThermalCondition,
        memoryFootprintMB: Double,
        diagnosticsEnabled: Bool,
        preferBayerForNightSpeedFreeze: Bool = false
    ) -> CaptureExecutionPlan {
        let (rawCeiling, shutterRegime) = computeShutterCeiling(world: world, userIntent: userIntent)
        let clampedCeiling = max(deviceMinExposureSec, min(deviceMaxExposureSec, rawCeiling))

        let res = decideResolution(
            userRequested48MP: userIntent == .highRes48MP,
            proRAWAvailable: proRAWAvailable,
            has48MPDimensions: has48MPDimensions,
            world: world,
            currentISO: currentDeviceISO,
            thermal: thermal,
            memoryFootprintMB: memoryFootprintMB
        )

        // Bounded AF wait scales inversely with subject urgency so fast subjects aren't missed
        // while static scenes settle cleanly (up to 220 ms) before firing multi-frame brackets.
        let maxAFWaitMs: Double
        switch world.subjectMotion.subjectClass {
        case .fast:    maxAFWaitMs = 0.0
        case .walking: maxAFWaitMs = 80.0
        case .slow:    maxAFWaitMs = 150.0
        case .static:  maxAFWaitMs = 220.0
        }

        // 1. Explicit 48MP ProRAW: honor only when explicitly requested AND all 6 gates pass
        if userIntent == .highRes48MP && res.use48MP && proRAWAvailable {
            return CaptureExecutionPlan(
                executionMode: .proRAWQuality,
                formatPreference: .proRAW48,
                prioritization: .quality,
                targetShutterCeilingSec: clampedCeiling,
                useCustomLockedExposure: false,
                customExposureDurationSec: nil,
                customISO: nil,
                use48MP: true,
                resolutionReason: res.reason,
                maxAFWaitMs: maxAFWaitMs,
                requestPairedCompanion: diagnosticsEnabled,
                bayerBurstFrameCount: 1,
                policyReason: "explicit_48mp_proraw_quality(\(shutterRegime))"
            )
        }

        // 2. SYSTEM A DEFAULT (100% Universal Bayer RAW Burst):
        //    Active across ALL 3 physical lenses (Main 24/28/35/48mm, rectilinear UW 18mm @ 1.38x crop, Tele 100mm)
        //    and ALL lighting regimes with tightened Leica BV-scaled burst counts (4 / 8 / 12).
        //    NEVER blocks 18mm (1.38x UW crop) or any lens crop from .bayerBurst.
        if bayerRAWAvailable {
            let bv = Double(world.illumination.brightnessValueBV)
            let effectiveGyro = 0.75 * world.cameraMotion.gyroRMSRadPerSec + 0.25 * world.cameraMotion.gyroPeakRadPerSec
            let isSteady = effectiveGyro < 0.08
            let burstCount = leicaBurstFrameCount(
                forBV: bv,
                isSteady: isSteady,
                iso: world.noise.predictedSingleFrameISO
            )
            return CaptureExecutionPlan(
                executionMode: .bayerBurst,
                formatPreference: .bayerBurst,
                prioritization: .speed,
                targetShutterCeilingSec: clampedCeiling,
                useCustomLockedExposure: false,
                customExposureDurationSec: nil,
                customISO: nil,
                use48MP: false,
                resolutionReason: "12mp_systemA_bayer_burst",
                maxAFWaitMs: maxAFWaitMs,
                requestPairedCompanion: false,
                bayerBurstFrameCount: burstCount,
                policyReason: "systemA_bayer_burst(\(burstCount)f,\(world.focalLength.actualConstituent.rawValue),\(shutterRegime),BV=\(String(format: "%.1f", bv)))"
            )
        }

        // 3. Hardware Fallback (Bayer RAW genuinely unsupported on active device, e.g., front camera)
        let fallbackTag = "no_bayer_raw_\(world.focalLength.actualConstituent.rawValue.lowercased())"
        let fmt: CaptureFormatPreference = proRAWAvailable ? .proRAW12 : .heic
        let prio: CapturePrioritizationLevel = proRAWAvailable ? (thermal == .critical ? .speed : .balanced) : .speed
        return CaptureExecutionPlan(
            executionMode: .proRAWBalanced,
            formatPreference: fmt,
            prioritization: prio,
            targetShutterCeilingSec: clampedCeiling,
            useCustomLockedExposure: false,
            customExposureDurationSec: nil,
            customISO: nil,
            use48MP: false,
            resolutionReason: res.reason,
            maxAFWaitMs: maxAFWaitMs,
            requestPairedCompanion: diagnosticsEnabled && proRAWAvailable,
            bayerBurstFrameCount: 1,
            policyReason: "proraw_or_heic_fallback(\(fallbackTag),\(shutterRegime))"
        )
    }
}

// MARK: - 7. Two-Tier Live Preview Format Probe (Tier 1 HLG 4:3 vs Tier 2 420f P3_D65)

public struct PreviewFormatCandidate: Equatable, Sendable {
    public let index: Int
    public let videoWidth: Int
    public let videoHeight: Int
    public let mediaSubType: OSType
    public let supportsHLGBT2020: Bool
    public let supportsP3D65: Bool
    public let supportsAppleLog: Bool
    public let maxPhotoWidth: Int
    public let maxPhotoHeight: Int
    public let isVideoHDRSupported: Bool
    public let proRAWConfirmedInSession: Bool
    public let isVideoBinned: Bool
    public let isHighestPhotoQualitySupported: Bool
    public let hasPhaseDetectionAF: Bool
    public let maxStandardFPS: Double
    public let minStandardFPS: Double

    public init(
        index: Int,
        videoWidth: Int,
        videoHeight: Int,
        mediaSubType: OSType,
        supportsHLGBT2020: Bool,
        supportsP3D65: Bool,
        supportsAppleLog: Bool,
        maxPhotoWidth: Int,
        maxPhotoHeight: Int,
        isVideoHDRSupported: Bool,
        proRAWConfirmedInSession: Bool,
        isVideoBinned: Bool = false,
        isHighestPhotoQualitySupported: Bool = false,
        hasPhaseDetectionAF: Bool = true,
        maxStandardFPS: Double = 30.0,
        minStandardFPS: Double = 30.0
    ) {
        self.index = index
        self.videoWidth = videoWidth
        self.videoHeight = videoHeight
        self.mediaSubType = mediaSubType
        self.supportsHLGBT2020 = supportsHLGBT2020
        self.supportsP3D65 = supportsP3D65
        self.supportsAppleLog = supportsAppleLog
        self.maxPhotoWidth = maxPhotoWidth
        self.maxPhotoHeight = maxPhotoHeight
        self.isVideoHDRSupported = isVideoHDRSupported
        self.proRAWConfirmedInSession = proRAWConfirmedInSession
        self.isVideoBinned = isVideoBinned
        self.isHighestPhotoQualitySupported = isHighestPhotoQualitySupported
        self.hasPhaseDetectionAF = hasPhaseDetectionAF
        self.maxStandardFPS = maxStandardFPS
        self.minStandardFPS = minStandardFPS
    }
}

public struct PreviewFormatSelection: Equatable, Sendable {
    public let tier: Int                         // 1 = 10-bit 4:3 HLG_BT2020, 2 = 8-bit 420f P3_D65
    public let selectedCandidateIndex: Int?      // nil => fallback preset
    public let colorSpaceName: String            // "HLG_BT2020" | "P3_D65" | "sRGB"
    public let enableVideoHDR: Bool              // false for deterministic Tier 2 SDR
    public let enableGlobalToneMapping: Bool     // ALWAYS false (AVCaptureDevice.h:1609)
    public let reason: String
}

public enum PreviewFormatProbe {
    /// Priority tier for 60fps-first unbinned 4:3 live preview selection:
    ///   - Tier 0 (best): `maxStandardFPS >= 59.5 && videoWidth >= 2048` (e.g. 3072x2304 / 2880x2160 / 2048x1536 @ 60fps)
    ///   - Tier 1:        `maxStandardFPS >= 59.5 && videoWidth >= 1920` (e.g. 1920x1440 @ 60fps)
    ///   - Tier 2:        `maxStandardFPS >= 29.5` (fallback 4032x3024 @ 30fps)
    ///   - Tier 3:        other lower-rate fallback
    private static func priorityTier(for c: PreviewFormatCandidate) -> Int {
        if c.maxStandardFPS >= 59.5 && c.videoWidth >= 2048 { return 0 }
        if c.maxStandardFPS >= 59.5 && c.videoWidth >= 1920 { return 1 }
        if c.maxStandardFPS >= 29.5 { return 2 }
        return 3
    }

    /// Deterministic strict ordering: prioritizes 60fps 4:3 formats (Tier 0 >=2048px -> Tier 1 >=1920px -> Tier 2 30fps),
    /// preferring unbinned (`!isVideoBinned`) first, then highest video pixel count, highest photo quality, PDAF, and max photo dims.
    public static func ranksHigher(_ a: PreviewFormatCandidate, than b: PreviewFormatCandidate) -> Bool {
        let aTier = priorityTier(for: a)
        let bTier = priorityTier(for: b)
        if aTier != bTier { return aTier < bTier }
        if a.isVideoBinned != b.isVideoBinned { return !a.isVideoBinned }
        let aVideo = a.videoWidth * a.videoHeight
        let bVideo = b.videoWidth * b.videoHeight
        if aVideo != bVideo { return aVideo > bVideo }
        if a.isHighestPhotoQualitySupported != b.isHighestPhotoQualitySupported {
            return a.isHighestPhotoQualitySupported
        }
        if a.hasPhaseDetectionAF != b.hasPhaseDetectionAF {
            return a.hasPhaseDetectionAF
        }
        let aPhoto = a.maxPhotoWidth * a.maxPhotoHeight
        let bPhoto = b.maxPhotoWidth * b.maxPhotoHeight
        if aPhoto != bPhoto { return aPhoto > bPhoto }
        return a.index < b.index
    }

    /// Returns valid Tier 1 (4:3 10-bit HLG_BT2020) candidates sorted best-first.
    public static func rankedTier1Candidates(from candidates: [PreviewFormatCandidate]) -> [PreviewFormatCandidate] {
        candidates.filter { c in
            let aspect = Double(c.videoWidth) / Double(max(1, c.videoHeight))
            let is4x3 = abs(aspect - (4.0 / 3.0)) < 0.03
            let is10Bit = (c.mediaSubType == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
                        || c.mediaSubType == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange)
            let has12MP4x3 = (c.maxPhotoWidth >= 4000 && c.maxPhotoHeight >= 3000)
            return is4x3 && is10Bit && c.supportsHLGBT2020 && has12MP4x3 && c.proRAWConfirmedInSession
        }.sorted(by: ranksHigher)
    }

    /// Selects Tier 1 (4:3 10-bit HLG_BT2020) ONLY when a format preserves 4:3 >= 12MP photo dimensions
    /// AND confirmed Bayer/ProRAW support; otherwise selects guaranteed Tier 2 (8-bit 420f P3_D65).
    /// NEVER selects AppleLog/AppleLog2 (deactivates AVCapturePhotoOutput per AVCaptureDevice.h:2175-2178).
    public static func selectBestFormat(
        candidates: [PreviewFormatCandidate],
        preferHighLatitudeHLG: Bool = true
    ) -> PreviewFormatSelection {
        if preferHighLatitudeHLG {
            if let best = rankedTier1Candidates(from: candidates).first {
                return PreviewFormatSelection(
                    tier: 1,
                    selectedCandidateIndex: best.index,
                    colorSpaceName: "HLG_BT2020",
                    enableVideoHDR: false, // Ignored in HLG_BT2020 (always-on HDR)
                    enableGlobalToneMapping: false,
                    reason: "tier1_4x3_10bit_hlg_unbinned(\(best.videoWidth)x\(best.videoHeight),binned=\(best.isVideoBinned ? 1 : 0))"
                )
            }
        }
        return PreviewFormatSelection(
            tier: 2,
            selectedCandidateIndex: nil,
            colorSpaceName: "P3_D65",
            enableVideoHDR: false,
            enableGlobalToneMapping: false,
            reason: "tier2_4x3_8bit_420f_p3_deterministic"
        )
    }
}

// MARK: - 8. Post-Capture EXIF Verification & Honest CaptureProvenanceV9 Builder

public struct DeliveredPhotoMetadata: Equatable, Sendable {
    public let rawDelivered: Bool
    public let deliveredWidth: Int
    public let deliveredHeight: Int
    public let exifExposureTimeSec: Double?
    public let exifISO: Float?
    public let exifFNumber: Float?
    public let exifDigitalZoomRatio: Double?
    public let rawDecodeSucceeded: Bool
    public let hardFailureReason: String?

    public init(
        rawDelivered: Bool,
        deliveredWidth: Int,
        deliveredHeight: Int,
        exifExposureTimeSec: Double?,
        exifISO: Float?,
        exifFNumber: Float?,
        exifDigitalZoomRatio: Double? = nil,
        rawDecodeSucceeded: Bool = true,
        hardFailureReason: String? = nil
    ) {
        self.rawDelivered = rawDelivered
        self.deliveredWidth = deliveredWidth
        self.deliveredHeight = deliveredHeight
        self.exifExposureTimeSec = exifExposureTimeSec
        self.exifISO = exifISO
        self.exifFNumber = exifFNumber
        self.exifDigitalZoomRatio = exifDigitalZoomRatio
        self.rawDecodeSucceeded = rawDecodeSucceeded
        self.hardFailureReason = hardFailureReason
    }
}

public enum CaptureProvenanceBuilder {
    /// Builds immutable `CaptureProvenanceV9` (schema v2) verifying actual EXIF against requested policy.
    /// ZERO Laplacian-vs-Apple-HEIC swapping: `.rawFallback` is set ONLY on hard RAW delivery/decode failure!
    public static func build(
        plan: CaptureExecutionPlan,
        world: CaptureWorldState,
        afWaitMs: Double,
        afSettledAtShutter: Bool,
        previewTier: Int,
        delivered: DeliveredPhotoMetadata
    ) -> CaptureProvenanceV9 {
        let actualT = delivered.exifExposureTimeSec ?? plan.targetShutterCeilingSec
        let actualISO = delivered.exifISO ?? world.noise.predictedSingleFrameISO
        let actualN = delivered.exifFNumber ?? Float(world.focalLength.actualConstituent == .tele ? 2.8 : (world.focalLength.actualConstituent == .uw ? 2.2 : 1.78))
        let actualEV100 = IlluminationEstimate.computeEV100(aperture: Double(actualN), exposureSec: actualT, iso: Double(actualISO))

        // Detect silent AVFoundation exposure/ISO overrides (e.g., if .quality/.balanced ignored ceiling!)
        let shutterHonored = actualT <= plan.targetShutterCeilingSec * 1.15
        let customISOMismatch: Bool = {
            guard plan.useCustomLockedExposure, let reqISO = plan.customISO, reqISO > 0 else { return false }
            return abs(log2(Double(actualISO) / Double(reqISO))) > 0.35
        }()
        let overrideDetected = (!shutterHonored) || customISOMismatch

        // Honest CaptureHealthStatus — NEVER swaps a valid RAW to an Apple processed HEIC!
        let health: CaptureHealthStatus
        let fallbackReason: String?
        if !delivered.rawDelivered || !delivered.rawDecodeSucceeded {
            health = .rawFallback
            fallbackReason = delivered.hardFailureReason ?? (!delivered.rawDelivered ? "raw_not_delivered" : "raw_decode_failed")
        } else if !afSettledAtShutter || world.afConfidence.afConfidenceScore < 0.45 {
            health = .afWarn
            fallbackReason = nil
        } else if overrideDetected || (world.subjectMotion.subjectClass >= .walking && actualT > 1.0 / 100.0) {
            health = .motionWarn
            fallbackReason = nil
        } else {
            health = .ok
            fallbackReason = nil
        }

        // If EXIF reported DigitalZoomRatio, refine effective crop honestly
        let finalCrop = max(world.crop.linearCropRatio, delivered.exifDigitalZoomRatio ?? 1.0)
        let baseMP = plan.use48MP ? 48.0 : 12.0
        let finalEffMP = baseMP / (finalCrop * finalCrop)

        return CaptureProvenanceV9(
            schemaVersion: 2,
            executionMode: plan.executionMode.rawValue,
            usedCustomLockedExposure: plan.useCustomLockedExposure,
            requestedFocalMM: world.focalLength.requestedFocalMM,
            effectiveRawFocalMM: world.focalLength.effectiveRawFocalMM,
            effectiveNativeMegapixels: finalEffMP,
            actualConstituent: world.focalLength.actualConstituent.rawValue,
            constituentMismatch: world.crop.constituentMismatch,
            effectiveCropRatio: finalCrop,
            isSensorNative: world.crop.isSensorNative && (delivered.exifDigitalZoomRatio ?? 1.0) <= 1.05,
            captureFormat: plan.formatPreference.rawValue,
            requestedPrioritization: plan.prioritization.rawValue,
            requestedMaxShutterSec: plan.targetShutterCeilingSec,
            actualShutterSec: actualT,
            shutterHonored: shutterHonored,
            exposureOverrideDetected: overrideDetected,
            actualISO: actualISO,
            actualAperture: actualN,
            physicalEV100: actualEV100,
            cameraMotionRadPerSec: world.cameraMotion.gyroRMSRadPerSec,
            subjectMotionScore: world.subjectMotion.peakBlockFlowPxPerSec,
            subjectMotionClass: world.subjectMotion.subjectClass.rawValue,
            personDetected: world.subjectMotion.personDetected,
            animalDetected: world.subjectMotion.animalDetected,
            afSettled: afSettledAtShutter,
            afWaitMs: afWaitMs,
            lensPositionNormalized: world.afConfidence.lensPositionNormalized,
            deliveredDimensions: "\(delivered.deliveredWidth)x\(delivered.deliveredHeight)",
            previewTier: previewTier,
            rawDelivered: delivered.rawDelivered,
            captureHealth: health.rawValue,
            fallbackReason: fallbackReason
        )
    }
}

// MARK: - 9. Thread-Safe Live System A Engine Facade (Ready for Phase 2 Camera.swift Wiring)

public final class DefinitiveCaptureEngine {
    private static let log = Logger(subsystem: "bettercam", category: "systemA.capture")

    private let lock = NSLock()
    private let cameraMotion = CameraMotionTracker()
    private let subjectMotion = SubjectAndSceneMotionTracker()
    private let afTracker = AFConfidenceTracker()

    private var lastLumaIngestTime: TimeInterval = 0
    private var lastVisionTime: TimeInterval = 0
    private var visionBusy = false
    private let visionQueue = DispatchQueue(label: "bettercam.systemA.vision", qos: .utility)

    private var latestWorld: CaptureWorldState?
    private var lastAppliedShutterCap: Double = -1.0
    private var activePreviewTier: Int = 2
    #if os(iOS)
    private struct CachedPreviewFormat {
        let format: AVCaptureDevice.Format?
        let colorSpace: AVCaptureColorSpace
        let enableGDC: Bool
        let dims12: CMVideoDimensions?
        let selection: PreviewFormatSelection
    }
    private var cachedPreviewFormats: [String: CachedPreviewFormat] = [:]
    private var unifiedRearVideoPixelFormat: OSType? = nil
    #endif

    public init() {}

    public func resetForLensOrSessionChange() {
        lock.withLock {
            subjectMotion.reset()
            lastAppliedShutterCap = -1.0
        }
    }

    public func recordFocusTap(now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        lock.withLock { afTracker.recordFocusTap(at: now) }
    }

    public func ingestGyro(rx: Double, ry: Double, rz: Double, now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        lock.withLock { cameraMotion.ingest(rx: rx, ry: ry, rz: rz, timestamp: now) }
    }

    /// Ingests live viewfinder CVPixelBuffer at ~12 Hz (<0.15 ms) + throttled ~3.5 Hz Vision person/animal prior.
    public func ingestPreviewBuffer(
        _ pixelBuffer: CVPixelBuffer,
        effectivePixelsPerRadian: Double,
        isZooming: Bool = false,
        now: TimeInterval = ProcessInfo.processInfo.systemUptime
    ) {
        let shouldLuma: (run: Bool, prevTime: TimeInterval) = lock.withLock {
            guard now - lastLumaIngestTime >= 0.080 else { return (false, lastLumaIngestTime) }
            let prev = lastLumaIngestTime
            lastLumaIngestTime = now
            return (true, prev)
        }
        if shouldLuma.run, let luma = SubjectAndSceneMotionTracker.extractLuma64x48(from: pixelBuffer) {
            lock.withLock {
                let dGyro = cameraMotion.integratedRotation(from: shouldLuma.prevTime, to: now)
                _ = subjectMotion.ingestLuma64x48(
                    luma,
                    timestamp: now,
                    gyroDeltaRad: dGyro,
                    effectivePixelsPerRadianFull4032: effectivePixelsPerRadian
                )
            }
        }

        #if canImport(Vision)
        if !isZooming {
            let shouldVision: Bool = lock.withLock {
                guard !visionBusy, now - lastVisionTime >= 0.28 else { return false }
                visionBusy = true
                lastVisionTime = now
                return true
            }
            if shouldVision {
                let pb = pixelBuffer
                visionQueue.async { [weak self] in
                    guard let self else { return }
                    defer { self.lock.withLock { self.visionBusy = false } }
                    let humanReq = VNDetectHumanRectanglesRequest()
                    humanReq.upperBodyOnly = true
                    let animalReq = VNRecognizeAnimalsRequest()
                    let handler = VNImageRequestHandler(cvPixelBuffer: pb, orientation: .right, options: [:])
                    try? handler.perform([humanReq, animalReq])
                    let hasPerson = (humanReq.results?.contains { $0.confidence >= 0.55 } ?? false)
                    let hasAnimal = (animalReq.results?.contains { $0.confidence >= 0.55 } ?? false)
                    let ts = ProcessInfo.processInfo.systemUptime
                    self.lock.withLock {
                        self.subjectMotion.updateSemanticPresence(person: hasPerson, animal: hasAnimal, now: ts)
                    }
                }
            }
        }
        #endif
    }

    /// Evaluates all 8 orthogonal estimators from current hardware/sensor state.
    public func evaluateWorldState(
        requestedFocalMM: Double,
        actualConstituent: ConstituentTag,
        videoZoomFactor: Double,
        softwareCrop: Double,
        is48MPReadout: Bool,
        calibration: VirtualCameraCalibration,
        aperture: Double,
        exposureSec: Double,
        iso: Float,
        focusModeRaw: Int,
        isAdjustingFocus: Bool,
        lensPosition: Float,
        userIntent: UserCaptureIntent = .standardHandheld,
        now: TimeInterval = ProcessInfo.processInfo.systemUptime
    ) -> CaptureWorldState {
        let (focalEst, cropEst) = NativeZoomMapper.assessFocalAndCrop(
            requestedFocalMM: requestedFocalMM,
            actualConstituent: actualConstituent,
            videoZoomFactor: videoZoomFactor,
            softwareCrop: softwareCrop,
            is48MPReadout: is48MPReadout,
            cal: calibration
        )
        let ev100 = IlluminationEstimate.computeEV100(aperture: aperture, exposureSec: exposureSec, iso: Double(iso))
        let bv = IlluminationEstimate.computeBV(aperture: aperture, exposureSec: exposureSec, iso: Double(iso))

        let (camEst, subjEst, sceneEst, afEst, risks) = lock.withLock {
            let c = cameraMotion.estimate(now: now, effectivePixelsPerRadian: focalEst.effectivePixelsPerRadian, hasOIS: actualConstituent.hasOpticalStabilization)
            let (s, sc) = subjectMotion.currentEstimates(now: now)
            let af = afTracker.update(focusModeRaw: focusModeRaw, isAdjustingFocus: isAdjustingFocus, lensPosition: lensPosition, now: now)
            let r = subjectMotion.latestFlareAndClipRisks
            return (c, s, sc, af, r)
        }

        let illumEst = IlluminationEstimate(
            physicalEV100: ev100,
            brightnessValueBV: bv,
            highlightClipRisk: risks.clipRisk,
            pointEmitterFlareRisk: risks.flareRisk,
            lightRegime: IlluminationEstimate.classifyRegime(ev100: ev100)
        )

        // Preliminary noise estimate at current shutter, then refined at policy target shutter
        let tmpNoise = NoiseModel.estimateNoiseRisk(
            ev100: ev100, aperture: aperture, targetShutterSec: exposureSec,
            constituent: actualConstituent, crop: cropEst
        )
        let prelimWorld = CaptureWorldState(
            cameraMotion: camEst, subjectMotion: subjEst, sceneMotion: sceneEst,
            afConfidence: afEst, illumination: illumEst, focalLength: focalEst,
            crop: cropEst, noise: tmpNoise
        )
        let (targetCap, _) = CapturePolicyPlanner.computeShutterCeiling(world: prelimWorld, userIntent: userIntent)
        let finalNoise = NoiseModel.estimateNoiseRisk(
            ev100: ev100, aperture: aperture, targetShutterSec: min(exposureSec, targetCap),
            constituent: actualConstituent, crop: cropEst
        )
        let world = CaptureWorldState(
            cameraMotion: camEst, subjectMotion: subjEst, sceneMotion: sceneEst,
            afConfidence: afEst, illumination: illumEst, focalLength: focalEst,
            crop: cropEst, noise: finalNoise
        )
        lock.withLock { latestWorld = world }
        return world
    }

    /// Synchronous shutter-press handoff for `@adaptive`'s `FrozenCapturePlanV10`.
    public func snapshotLiveTelemetry(asShotCCT: Float, asShotTint: Float) -> LiveCaptureTelemetryV9 {
        lock.withLock {
            guard let w = latestWorld else {
                return LiveCaptureTelemetryV9(physicalEV100: 7.0, asShotCCT: asShotCCT, asShotTint: asShotTint, noiseRisk0to1: 0.1, pointEmitterFlareRisk: 0.0)
            }
            return LiveCaptureTelemetryV9(
                physicalEV100: w.illumination.physicalEV100,
                asShotCCT: asShotCCT,
                asShotTint: asShotTint,
                noiseRisk0to1: w.noise.noiseRisk0to1,
                pointEmitterFlareRisk: w.illumination.pointEmitterFlareRisk
            )
        }
    }
}

// MARK: - 10. iOS AVFoundation / CoreMotion Hardware Bridge (Verified against iPhoneOS 26.5 SDK)

#if os(iOS)
public extension DefinitiveCaptureEngine {
    /// Extracts live `VirtualCameraCalibration` directly from AVFoundation runtime format metadata.
    static func readCalibration(
        device: AVCaptureDevice,
        ultraWideFocalMM: Double,
        wideNativeFocalMM: Double,
        teleNativeFocalMM: Double,
        virtualWideFactor: CGFloat,
        virtualTeleFactor: CGFloat?
    ) -> VirtualCameraCalibration {
        let secNative = device.activeFormat.secondaryNativeResolutionZoomFactors.map { Double($0) }
        let rawFOV = Double(device.activeFormat.videoFieldOfView)
        let gdcFOV = Double(device.activeFormat.geometricDistortionCorrectedVideoFieldOfView)
        let gdcRatio: Double = (device.isGeometricDistortionCorrectionEnabled && gdcFOV > 1.0 && rawFOV > gdcFOV)
            ? (tan(rawFOV * .pi / 360.0) / tan(gdcFOV * .pi / 360.0))
            : 1.0
        return VirtualCameraCalibration(
            ultraWideFocalMM: ultraWideFocalMM,
            wideNativeFocalMM: wideNativeFocalMM,
            teleNativeFocalMM: teleNativeFocalMM,
            virtualWideSwitchFactor: Double(virtualWideFactor),
            virtualTeleSwitchFactor: virtualTeleFactor.map { Double($0) },
            secondaryNativeZoomFactors: secNative,
            minAvailableZoomFactor: Double(device.minAvailableVideoZoomFactor),
            maxAvailableZoomFactor: Double(device.maxAvailableVideoZoomFactor),
            gdcFOVScaleRatio: gdcRatio
        )
    }

    /// Probes whether the physical wide-angle camera supports true native >=12MP 48mm (2x) non-ProRAW Bayer RAW.
    ///
    /// Verified iPhoneOS 26.5 SDK / hardware constraint (`AVCapturePhotoOutput.h:84-86`):
    ///   1. Non-ProRAW Bayer RAW (`AVCapturePhotoOutput.isBayerRAWPixelFormat`) requires BOTH `device.videoZoomFactor`
    ///      and `connection.videoScaleAndCropFactor` to be `1.0` (setting `videoZoomFactor = 2.0` to engage
    ///      `secondaryNativeResolutionZoomFactors` throws `NSInvalidArgumentException`).
    ///   2. Apple restricts non-ProRAW Bayer RAW readout on current iPhone Pro hardware to 12MP quad-binned
    ///      (`4032x3024`) even when `activeFormat.supportedMaxPhotoDimensions` includes `8064x6048` (ProRAW/HEIF-only).
    /// Therefore, a 2x software crop of 12MP Bayer RAW collapses to 3.0 MP (`2016x1512`). This probe returns `false`
    /// on current 12MP-capped Bayer hardware so System A `.pureRAW` caps Main at crisp 35mm (`5.7 MP`), and will only
    /// enable 48mm Bayer if a future OS/sensor exposes true >=40MP remosaiced non-ProRAW Bayer or zoom-capable 2x Bayer.
    static func supportsNative12MP48mmBayer(
        wideDevice: AVCaptureDevice?,
        photoOutput: AVCapturePhotoOutput? = nil
    ) -> Bool {
        guard let wide = wideDevice else { return false }
        let format = wide.activeFormat
        let has2xSecondaryZoom = format.secondaryNativeResolutionZoomFactors.contains { abs(Double($0) - 2.0) <= 0.08 }
        let has48MPPhotoDims = format.supportedMaxPhotoDimensions.contains { Int($0.width) * Int($0.height) >= 40_000_000 }
        let hasNonProRAWBayer = photoOutput?.availableRawPhotoPixelFormatTypes.contains {
            !AVCapturePhotoOutput.isAppleProRAWPixelFormat($0) && AVCapturePhotoOutput.isBayerRAWPixelFormat($0)
        } ?? false
        _ = (has2xSecondaryZoom, has48MPPhotoDims, hasNonProRAWBayer)
        // Current iOS SDK rule: `secondaryNativeResolutionZoomFactors` cannot be used with `isBayerRAWPixelFormat`
        // (videoZoomFactor != 1.0 throws NSInvalidArgumentException), and 48MP `supportedMaxPhotoDimensions` is
        // ProRAW/HEIF-only (non-ProRAW Bayer RAW stays 12MP binned).
        return false
    }

    static func constituentTag(for device: AVCaptureDevice) -> ConstituentTag {
        if device.position == .front { return .front }
        let active = device.activePrimaryConstituent ?? device
        switch active.deviceType {
        case .builtInUltraWideCamera: return .uw
        case .builtInTelephotoCamera: return .tele
        default:                      return .main
        }
    }

    /// Ranks Tier 1 (10-bit 4:3 HLG_BT2020) candidates for a single physical device without mutating hardware state.
    private static func rankTier1Formats(for device: AVCaptureDevice) -> [PreviewFormatCandidate] {
        let candidates: [PreviewFormatCandidate] = device.formats.enumerated().compactMap { idx, fmt in
            let dims = CMVideoFormatDescriptionGetDimensions(fmt.formatDescription)
            let aspect = Double(dims.width) / Double(max(1, dims.height))
            guard abs(aspect - 4.0 / 3.0) < 0.03 else { return nil }
            let fourCC = CMFormatDescriptionGetMediaSubType(fmt.formatDescription)
            guard fourCC == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
               || fourCC == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange else { return nil }
            guard fmt.supportedColorSpaces.contains(.HLG_BT2020) else { return nil }
            let maxP = fmt.supportedMaxPhotoDimensions.max { Int($0.width) * Int($0.height) < Int($1.width) * Int($1.height) }
            guard let maxP, maxP.width >= 4000, maxP.height >= 3000 else { return nil }

            // Reject 120/240fps high-speed formats that clamp activeMaxExposureDuration!
            let standardRanges = fmt.videoSupportedFrameRateRanges.filter {
                $0.minFrameRate <= 30.0 && $0.maxFrameRate <= 60.5
            }
            guard !standardRanges.isEmpty else { return nil }
            let maxStdFPS = standardRanges.map(\.maxFrameRate).max() ?? 30.0
            let minStdFPS = standardRanges.map(\.minFrameRate).min() ?? 30.0
            let maxExpSec = fmt.maxExposureDuration.seconds
            if maxExpSec.isFinite && maxExpSec > 0 && maxExpSec < 0.08 {
                return nil
            }

            return PreviewFormatCandidate(
                index: idx,
                videoWidth: Int(dims.width), videoHeight: Int(dims.height),
                mediaSubType: fourCC,
                supportsHLGBT2020: true,
                supportsP3D65: fmt.supportedColorSpaces.contains(.P3_D65),
                supportsAppleLog: fmt.supportedColorSpaces.contains(.appleLog),
                maxPhotoWidth: Int(maxP.width), maxPhotoHeight: Int(maxP.height),
                isVideoHDRSupported: fmt.isVideoHDRSupported,
                proRAWConfirmedInSession: true,
                isVideoBinned: fmt.isVideoBinned,
                isHighestPhotoQualitySupported: fmt.isHighestPhotoQualitySupported,
                hasPhaseDetectionAF: fmt.autoFocusSystem == .phaseDetection,
                maxStandardFPS: maxStdFPS,
                minStandardFPS: minStdFPS
            )
        }
        let oisReady = candidates.filter { cand in
            let fmt = device.formats[cand.index]
            let maxExp = fmt.maxExposureDuration.seconds
            return cand.minStandardFPS <= 15.0 && (!maxExp.isFinite || maxExp >= 0.10)
        }
        return PreviewFormatProbe.rankedTier1Candidates(from: oisReady.isEmpty ? candidates : oisReady)
    }

    /// Ranks Tier 2 (8-bit 4:3 P3_D65) candidates for a single physical device without mutating hardware state.
    private static func rankTier2Formats(for device: AVCaptureDevice) -> [PreviewFormatCandidate] {
        let candidates: [PreviewFormatCandidate] = device.formats.enumerated().compactMap { idx, fmt in
            let dims = CMVideoFormatDescriptionGetDimensions(fmt.formatDescription)
            let aspect = Double(dims.width) / Double(max(1, dims.height))
            guard abs(aspect - 4.0 / 3.0) < 0.03 else { return nil }
            let fourCC = CMFormatDescriptionGetMediaSubType(fmt.formatDescription)
            guard fourCC == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
               || fourCC == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange else { return nil }
            let maxP = fmt.supportedMaxPhotoDimensions.max { Int($0.width) * Int($0.height) < Int($1.width) * Int($1.height) }
            guard let maxP, maxP.width >= 4000, maxP.height >= 3000 else { return nil }
            let standardRanges = fmt.videoSupportedFrameRateRanges.filter {
                $0.minFrameRate <= 30.0 && $0.maxFrameRate <= 60.5
            }
            guard !standardRanges.isEmpty else { return nil }
            let maxStdFPS = standardRanges.map(\.maxFrameRate).max() ?? 30.0
            let minStdFPS = standardRanges.map(\.minFrameRate).min() ?? 30.0
            let maxExpSec = fmt.maxExposureDuration.seconds
            if maxExpSec.isFinite && maxExpSec > 0 && maxExpSec < 0.08 {
                return nil
            }
            return PreviewFormatCandidate(
                index: idx,
                videoWidth: Int(dims.width), videoHeight: Int(dims.height),
                mediaSubType: fourCC,
                supportsHLGBT2020: false,
                supportsP3D65: fmt.supportedColorSpaces.contains(.P3_D65),
                supportsAppleLog: false,
                maxPhotoWidth: Int(maxP.width), maxPhotoHeight: Int(maxP.height),
                isVideoHDRSupported: fmt.isVideoHDRSupported,
                proRAWConfirmedInSession: false,
                isVideoBinned: fmt.isVideoBinned,
                isHighestPhotoQualitySupported: fmt.isHighestPhotoQualitySupported,
                hasPhaseDetectionAF: fmt.autoFocusSystem == .phaseDetection,
                maxStandardFPS: maxStdFPS,
                minStandardFPS: minStdFPS
            )
        }
        let oisReady = candidates.filter { cand in
            let fmt = device.formats[cand.index]
            let maxExp = fmt.maxExposureDuration.seconds
            return cand.minStandardFPS <= 15.0 && (!maxExp.isFinite || maxExp >= 0.10)
        }
        return (oisReady.isEmpty ? candidates : oisReady).sorted(by: PreviewFormatProbe.ranksHigher)
    }

    private static func best12MPPhotoDims(for format: AVCaptureDevice.Format) -> CMVideoDimensions? {
        let dims = format.supportedMaxPhotoDimensions
        func mp(_ x: CMVideoDimensions) -> Int { Int(x.width) * Int(x.height) }
        return dims.filter { mp($0) <= 14_000_000 }.max { mp($0) < mp($1) }
            ?? dims.min { mp($0) < mp($1) }
    }

    private static func formatCacheKey(deviceID: String, preferHLG: Bool, requireProRAW: Bool) -> String {
        "\(deviceID)|hlg=\(preferHLG ? 1 : 0)|pro=\(requireProRAW ? 1 : 0)"
    }

    /// Pre-computes, Bayer-RAW-verifies, unifies, caches, and pre-applies the optimal unbinned 60fps 4:3
    /// `AVCaptureDevice.Format`, `activeColorSpace`, `1/60s..1/15s` frame duration, and GDC across UW, Main,
    /// Tele (and Front) ONCE at session startup (while `session` is stopped, after outputs are attached).
    ///
    /// CRITICAL iPhone 17 Pro invariant: EVERY rear sensor format MUST be verified against
    /// `photoOutput.availableRawPhotoPixelFormatTypes` (non-ProRAW Bayer RAW) while attached to the session —
    /// NEVER blindly cache a 10-bit HLG Tier 1 format that lacks Bayer RAW support (which silently forces HEIC!).
    @discardableResult
    func prewarmPreviewFormats(
        session: AVCaptureSession,
        inputs: [String: AVCaptureDeviceInput],
        devices: [AVCaptureDevice],
        photoOutput: AVCapturePhotoOutput,
        preferHighLatitudeHLG: Bool = true,
        requireProRAW: Bool = false
    ) -> OSType {
        let supportsNonProRAWBayer: () -> Bool = {
            photoOutput.availableRawPhotoPixelFormatTypes.contains {
                !AVCapturePhotoOutput.isAppleProRAWPixelFormat($0) && AVCapturePhotoOutput.isBayerRAWPixelFormat($0)
            }
        }

        var rearVerifiedTiers: [Int] = []

        for dev in devices {
            guard let devInput = inputs[dev.uniqueID] else { continue }
            let tag = Self.constituentTag(for: dev)
            let isRear = (dev.position == .back)
            let enableGDC = (dev.deviceType == .builtInUltraWideCamera) || NativeZoomMapper.shouldEnableGDC(for: tag)

            // Attach input briefly to the stopped session so `photoOutput.availableRawPhotoPixelFormatTypes`
            // reports the exact real Bayer RAW / ProRAW capability of each candidate format on this sensor.
            var addedTemporarily = false
            if !session.inputs.contains(devInput) {
                session.beginConfiguration()
                if session.canAddInput(devInput) {
                    session.addInput(devInput)
                    addedTemporarily = true
                }
                session.commitConfiguration()
            }
            guard addedTemporarily || session.inputs.contains(devInput) else { continue }
            defer {
                if addedTemporarily {
                    session.beginConfiguration()
                    session.removeInput(devInput)
                    session.commitConfiguration()
                }
            }

            let rankedTier1 = preferHighLatitudeHLG ? Self.rankTier1Formats(for: dev) : []
            let rankedTier2 = Self.rankTier2Formats(for: dev)

            var chosenFmt: AVCaptureDevice.Format? = nil
            var chosenCS: AVCaptureColorSpace = .P3_D65
            var selection = PreviewFormatSelection(
                tier: 2,
                selectedCandidateIndex: nil,
                colorSpaceName: "P3_D65",
                enableVideoHDR: false,
                enableGlobalToneMapping: false,
                reason: "prewarm_tier2_default_fallback"
            )
            var verifiedBayer = (tag == .front)

            if (try? dev.lockForConfiguration()) != nil {
                // 1) Try Tier 1 (10-bit 4:3 HLG_BT2020) ONLY if verified to support Bayer RAW (and ProRAW if requested).
                for cand in rankedTier1 where cand.index < dev.formats.count {
                    let fmt = dev.formats[cand.index]
                    if dev.activeFormat != fmt { dev.activeFormat = fmt }
                    if dev.activeFormat.supportedColorSpaces.contains(.HLG_BT2020), dev.activeColorSpace != .HLG_BT2020 {
                        dev.activeColorSpace = .HLG_BT2020
                    }
                    let bayerOK = (tag == .front) || supportsNonProRAWBayer()
                    let proRAWOK = (tag == .front) || !requireProRAW || photoOutput.isAppleProRAWSupported
                    if bayerOK && proRAWOK {
                        chosenFmt = fmt
                        chosenCS = .HLG_BT2020
                        verifiedBayer = true
                        selection = PreviewFormatSelection(
                            tier: 1,
                            selectedCandidateIndex: cand.index,
                            colorSpaceName: "HLG_BT2020",
                            enableVideoHDR: false,
                            enableGlobalToneMapping: false,
                            reason: "prewarm_tier1_4x3_10bit_hlg(\(cand.videoWidth)x\(cand.videoHeight),binned=\(cand.isVideoBinned ? 1 : 0),maxFPS=\(Int(cand.maxStandardFPS.rounded())))"
                        )
                        break
                    }
                }

                // 2) Fallback to Tier 2 (unbinned 60fps 4:3 8-bit P3_D65) verified to support Bayer RAW!
                if chosenFmt == nil {
                    for cand in rankedTier2 where cand.index < dev.formats.count {
                        let fmt = dev.formats[cand.index]
                        if dev.activeFormat != fmt { dev.activeFormat = fmt }
                        let targetCS: AVCaptureColorSpace = fmt.supportedColorSpaces.contains(.P3_D65) ? .P3_D65 : .sRGB
                        if dev.activeFormat.supportedColorSpaces.contains(targetCS), dev.activeColorSpace != targetCS {
                            dev.activeColorSpace = targetCS
                        }
                        let bayerOK = (tag == .front) || supportsNonProRAWBayer()
                        let proRAWOK = (tag == .front) || !requireProRAW || photoOutput.isAppleProRAWSupported
                        if bayerOK && proRAWOK {
                            chosenFmt = fmt
                            chosenCS = targetCS
                            verifiedBayer = true
                            selection = PreviewFormatSelection(
                                tier: 2,
                                selectedCandidateIndex: cand.index,
                                colorSpaceName: targetCS == .P3_D65 ? "P3_D65" : "sRGB",
                                enableVideoHDR: false,
                                enableGlobalToneMapping: false,
                                reason: "prewarm_tier2_4x3_8bit(\(cand.videoWidth)x\(cand.videoHeight),binned=\(cand.isVideoBinned ? 1 : 0),maxFPS=\(Int(cand.maxStandardFPS.rounded())))"
                            )
                            break
                        }
                    }
                }

                if selection.tier == 2 && dev.activeFormat.isVideoHDRSupported {
                    if dev.automaticallyAdjustsVideoHDREnabled { dev.automaticallyAdjustsVideoHDREnabled = false }
                    if dev.isVideoHDREnabled { dev.isVideoHDREnabled = false }
                }
                Self.applyLockedPreviewFrameDurationAndExposureCap(on: dev)
                if dev.activeFormat.isGlobalToneMappingSupported && dev.isGlobalToneMappingEnabled {
                    dev.isGlobalToneMappingEnabled = false
                }
                if dev.isGeometricDistortionCorrectionSupported && dev.isGeometricDistortionCorrectionEnabled != enableGDC {
                    dev.isGeometricDistortionCorrectionEnabled = enableGDC
                }
                if dev.isSmoothAutoFocusSupported {
                    let wantSmooth = (dev.deviceType == .builtInTelephotoCamera)
                    if dev.isSmoothAutoFocusEnabled != wantSmooth {
                        dev.isSmoothAutoFocusEnabled = wantSmooth
                    }
                }
                dev.unlockForConfiguration()
            }

            if isRear { rearVerifiedTiers.append(selection.tier) }
            let dims12 = chosenFmt.flatMap { Self.best12MPPhotoDims(for: $0) }
                ?? Self.best12MPPhotoDims(for: dev.activeFormat)

            if verifiedBayer {
                let cacheKey = Self.formatCacheKey(deviceID: dev.uniqueID, preferHLG: preferHighLatitudeHLG, requireProRAW: requireProRAW)
                lock.withLock {
                    cachedPreviewFormats[cacheKey] = CachedPreviewFormat(
                        format: chosenFmt,
                        colorSpace: chosenCS,
                        enableGDC: enableGDC,
                        dims12: dims12,
                        selection: selection
                    )
                }
            }
            Self.log.notice("SystemA prewarm[\(tag.rawValue, privacy: .public)]: \(selection.reason, privacy: .public) bayerOK=\(verifiedBayer) GDC=\(enableGDC) dims12=\(dims12.map { "\($0.width)x\($0.height)" } ?? "nil", privacy: .public)")
        }

        let allRearTier1 = !rearVerifiedTiers.isEmpty && rearVerifiedTiers.allSatisfy { $0 == 1 }
        let unifiedRearPixFmt: OSType = allRearTier1
            ? kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
            : kCVPixelFormatType_420YpCbCr8BiPlanarFullRange

        lock.withLock {
            unifiedRearVideoPixelFormat = unifiedRearPixFmt
            activePreviewTier = allRearTier1 ? 1 : 2
        }
        return unifiedRearPixFmt
    }

    /// Invalidates a cached preview format entry (safety belt if a cached format ever fails Bayer verification).
    func invalidateCachedPreviewFormat(deviceID: String, preferHighLatitudeHLG: Bool = true, requireProRAW: Bool = false) {
        let cacheKey = Self.formatCacheKey(deviceID: deviceID, preferHLG: preferHighLatitudeHLG, requireProRAW: requireProRAW)
        lock.withLock {
            _ = cachedPreviewFormats.removeValue(forKey: cacheKey)
        }
    }

    /// Applies the unified pixel format to `videoOutput.videoSettings` ONCE (equality-guarded, validated against
    /// `availableVideoPixelFormatTypes`). Never mutates `videoSettings` across rear UW/Main/Tele switches!
    func applyUnifiedVideoSettingsIfNeeded(
        to videoOutput: AVCaptureVideoDataOutput,
        isRear: Bool,
        tier: Int,
        device: AVCaptureDevice
    ) {
        let available = videoOutput.availableVideoPixelFormatTypes
        guard !available.isEmpty else { return }
        let preferred: [OSType]
        if isRear, let unified = lock.withLock({ unifiedRearVideoPixelFormat }) {
            if unified == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange {
                preferred = [
                    kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                    kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
                    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                ]
            } else {
                preferred = [
                    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                    kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                    kCVPixelFormatType_32BGRA,
                ]
            }
        } else if tier == 1 {
            let nativeSub = CMFormatDescriptionGetMediaSubType(device.activeFormat.formatDescription)
            preferred = [
                nativeSub,
                kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
            ]
        } else {
            preferred = [
                kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                kCVPixelFormatType_32BGRA,
            ]
        }
        let chosen = preferred.first(where: { available.contains($0) }) ?? available[0]
        let currentPixFmt = (videoOutput.videoSettings?[kCVPixelBufferPixelFormatTypeKey as String] as? NSNumber)?.uint32Value
        if currentPixFmt != chosen {
            videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: chosen]
        }
    }

    /// Bare-metal `<200ms` lens-switch fast path: applies the pre-cached format/colorSpace/frameDuration/GDC
    /// with ZERO `device.formats` scan, ZERO `photoOutput` queries, and ZERO `videoOutput.videoSettings` mutation!
    func applyPreCachedFormatIfNeeded(
        input: AVCaptureDeviceInput,
        preferHighLatitudeHLG: Bool = true,
        requireProRAW: Bool = false,
        additionalLockedConfiguration: ((AVCaptureDevice) -> Void)? = nil
    ) -> (selection: PreviewFormatSelection, dims12: CMVideoDimensions?)? {
        let device = input.device
        let cacheKey = Self.formatCacheKey(deviceID: device.uniqueID, preferHLG: preferHighLatitudeHLG, requireProRAW: requireProRAW)
        guard let cached = lock.withLock({ cachedPreviewFormats[cacheKey] }) else {
            return nil
        }
        if !input.unifiedAutoExposureDefaultsEnabled {
            input.unifiedAutoExposureDefaultsEnabled = true
        }
        if (try? device.lockForConfiguration()) != nil {
            if let fmt = cached.format, device.activeFormat != fmt {
                device.activeFormat = fmt
            }
            if device.activeFormat.supportedColorSpaces.contains(cached.colorSpace),
               device.activeColorSpace != cached.colorSpace {
                device.activeColorSpace = cached.colorSpace
            }
            if cached.selection.tier == 2 && device.activeFormat.isVideoHDRSupported {
                if device.automaticallyAdjustsVideoHDREnabled { device.automaticallyAdjustsVideoHDREnabled = false }
                if device.isVideoHDREnabled { device.isVideoHDREnabled = false }
            }
            Self.applyLockedPreviewFrameDurationAndExposureCap(on: device)
            if device.activeFormat.isGlobalToneMappingSupported && device.isGlobalToneMappingEnabled {
                device.isGlobalToneMappingEnabled = false
            }
            if device.isGeometricDistortionCorrectionSupported
                && device.isGeometricDistortionCorrectionEnabled != cached.enableGDC {
                device.isGeometricDistortionCorrectionEnabled = cached.enableGDC
            }
            additionalLockedConfiguration?(device)
            device.unlockForConfiguration()
        }
        lock.withLock { activePreviewTier = cached.selection.tier }
        return (cached.selection, cached.dims12)
    }

    /// Configures device color space, GDC (Main/Tele OFF, UW ON), preview format tier, `1/60s..1/15s`
    /// frame duration & `1/15s` exposure floor, and optional caller device settings inside a SINGLE atomic
    /// `device.lockForConfiguration()` (caching the chosen `AVCaptureDevice.Format` per `device.uniqueID`).
    /// MUST be called inside `session.beginConfiguration() ... commitConfiguration()`.
    func configureSessionPreviewAndGDC(
        session: AVCaptureSession,
        input: AVCaptureDeviceInput,
        photoOutput: AVCapturePhotoOutput,
        videoOutput: AVCaptureVideoDataOutput,
        preferHighLatitudeHLG: Bool = true,
        requireProRAW: Bool = false,
        mutateVideoSettings: Bool = true,
        additionalLockedConfiguration: ((AVCaptureDevice) -> Void)? = nil
    ) -> PreviewFormatSelection {
        let device = input.device
        let tag = Self.constituentTag(for: device)
        let isRear = (device.position == .back)
        let cacheKey = Self.formatCacheKey(deviceID: device.uniqueID, preferHLG: preferHighLatitudeHLG, requireProRAW: requireProRAW)

        let tier2Default = PreviewFormatSelection(
            tier: 2, selectedCandidateIndex: nil, colorSpaceName: "P3_D65",
            enableVideoHDR: false, enableGlobalToneMapping: false,
            reason: "tier2_photo_preset_8bit_420f_p3_deterministic"
        )

        let supportsNonProRAWBayer: () -> Bool = {
            photoOutput.availableRawPhotoPixelFormatTypes.contains {
                !AVCapturePhotoOutput.isAppleProRAWPixelFormat($0) && AVCapturePhotoOutput.isBayerRAWPixelFormat($0)
            }
        }

        let applyCommonLockedProperties: (AVCaptureDevice, Int) -> Void = { dev, tier in
            if tier == 2 {
                if dev.activeFormat.supportedColorSpaces.contains(.P3_D65), dev.activeColorSpace != .P3_D65 {
                    dev.activeColorSpace = .P3_D65
                }
                if dev.activeFormat.isVideoHDRSupported {
                    if dev.automaticallyAdjustsVideoHDREnabled {
                        dev.automaticallyAdjustsVideoHDREnabled = false
                    }
                    if dev.isVideoHDREnabled {
                        dev.isVideoHDREnabled = false
                    }
                }
            }
            Self.applyLockedPreviewFrameDurationAndExposureCap(on: dev)
            if dev.activeFormat.isGlobalToneMappingSupported && dev.isGlobalToneMappingEnabled {
                dev.isGlobalToneMappingEnabled = false
            }
            if dev.isGeometricDistortionCorrectionSupported {
                let enableGDC = (dev.deviceType == .builtInUltraWideCamera) || NativeZoomMapper.shouldEnableGDC(for: tag)
                if dev.isGeometricDistortionCorrectionEnabled != enableGDC {
                    dev.isGeometricDistortionCorrectionEnabled = enableGDC
                }
            }
            additionalLockedConfiguration?(dev)
        }

        // Uniform AE defaults across sessionPreset vs activeFormat (AVCaptureDevice.h:1457)
        if !input.unifiedAutoExposureDefaultsEnabled {
            input.unifiedAutoExposureDefaultsEnabled = true
        }

        // Fast path: cached format per device.uniqueID -> zero device.formats scan, zero sessionPreset ping-pong,
        // single atomic lockForConfiguration() with equality-guarded writes (plus Bayer RAW safety belt!).
        if let cached = lock.withLock({ cachedPreviewFormats[cacheKey] }) {
            if cached.selection.tier == 2, cached.format == nil,
               session.sessionPreset != .photo, session.canSetSessionPreset(.photo) {
                session.sessionPreset = .photo
            }
            if (try? device.lockForConfiguration()) != nil {
                if let fmt = cached.format, device.activeFormat != fmt {
                    device.activeFormat = fmt
                }
                if device.activeFormat.supportedColorSpaces.contains(cached.colorSpace),
                   device.activeColorSpace != cached.colorSpace {
                    device.activeColorSpace = cached.colorSpace
                }
                applyCommonLockedProperties(device, cached.selection.tier)
                device.unlockForConfiguration()
            }
            let bayerVerified = (tag == .front) || supportsNonProRAWBayer()
            let proRAWVerified = (tag == .front) || !requireProRAW || photoOutput.isAppleProRAWSupported
            if bayerVerified && proRAWVerified {
                if mutateVideoSettings {
                    applyUnifiedVideoSettingsIfNeeded(
                        to: videoOutput,
                        isRear: isRear,
                        tier: cached.selection.tier,
                        device: device
                    )
                }
                lock.withLock { activePreviewTier = cached.selection.tier }
                return cached.selection
            } else {
                Self.log.error("Cached format for \(tag.rawValue, privacy: .public) failed Bayer/ProRAW verification; re-probing")
                lock.withLock { _ = cachedPreviewFormats.removeValue(forKey: cacheKey) }
            }
        }

        // First-visit discovery path: scan device.formats once and cache result for all subsequent switches.
        let rankedTier1: [PreviewFormatCandidate] = preferHighLatitudeHLG ? Self.rankTier1Formats(for: device) : []

        var selection = tier2Default
        var cachedFormat: AVCaptureDevice.Format? = nil
        var cachedColorSpace: AVCaptureColorSpace = .P3_D65
        var needsTier2Apply = true

        if !rankedTier1.isEmpty {
            if (try? device.lockForConfiguration()) != nil {
                // Try best unbinned high-res 4:3 HLG format first; fall down ranked list if a candidate lacks Bayer RAW
                for cand in rankedTier1 where cand.index < device.formats.count {
                    let fmt = device.formats[cand.index]
                    if device.activeFormat != fmt {
                        device.activeFormat = fmt
                    }
                    if device.activeFormat.supportedColorSpaces.contains(.HLG_BT2020),
                       device.activeColorSpace != .HLG_BT2020 {
                        device.activeColorSpace = .HLG_BT2020
                    }
                    let bayerOK = (tag == .front) || supportsNonProRAWBayer()
                    // Do NOT require photoOutput.isAppleProRAWSupported in System A .pureRAW Bayer mode!
                    let proRAWOK = (tag == .front) || !requireProRAW || photoOutput.isAppleProRAWSupported
                    if bayerOK && proRAWOK {
                        selection = PreviewFormatSelection(
                            tier: 1,
                            selectedCandidateIndex: cand.index,
                            colorSpaceName: "HLG_BT2020",
                            enableVideoHDR: false,
                            enableGlobalToneMapping: false,
                            reason: "tier1_4x3_10bit_hlg(\(cand.videoWidth)x\(cand.videoHeight),binned=\(cand.isVideoBinned ? 1 : 0),maxFPS=\(Int(cand.maxStandardFPS.rounded())))"
                        )
                        cachedFormat = fmt
                        cachedColorSpace = .HLG_BT2020
                        needsTier2Apply = false
                        applyCommonLockedProperties(device, 1)
                        break
                    }
                }
                device.unlockForConfiguration()
            }
            if !needsTier2Apply && mutateVideoSettings {
                applyUnifiedVideoSettingsIfNeeded(to: videoOutput, isRear: isRear, tier: 1, device: device)
            }
        }

        if needsTier2Apply {
            let tier2Candidates = Self.rankTier2Formats(for: device)

            // CRITICAL AVFoundation ordering: ALWAYS switch device.activeFormat (or sessionPreset = .photo)
            // back to an 8-bit format FIRST before configuring videoOutput.videoSettings!
            var matchedTier2 = false
            if !tier2Candidates.isEmpty, (try? device.lockForConfiguration()) != nil {
                for cand in tier2Candidates where cand.index < device.formats.count {
                    let fmt = device.formats[cand.index]
                    if device.activeFormat != fmt { device.activeFormat = fmt }
                    let bayerOK = (tag == .front) || supportsNonProRAWBayer()
                    if bayerOK {
                        applyCommonLockedProperties(device, 2)
                        cachedFormat = fmt
                        cachedColorSpace = .P3_D65
                        selection = PreviewFormatSelection(
                            tier: 2, selectedCandidateIndex: cand.index, colorSpaceName: "P3_D65",
                            enableVideoHDR: false, enableGlobalToneMapping: false,
                            reason: "tier2_4x3_8bit_inputPriority(\(cand.videoWidth)x\(cand.videoHeight),binned=\(cand.isVideoBinned ? 1 : 0),maxFPS=\(Int(cand.maxStandardFPS.rounded())))"
                        )
                        matchedTier2 = true
                        break
                    }
                }
                device.unlockForConfiguration()
            }
            if !matchedTier2 {
                if session.sessionPreset != .photo, session.canSetSessionPreset(.photo) { session.sessionPreset = .photo }
                if (try? device.lockForConfiguration()) != nil {
                    applyCommonLockedProperties(device, 2)
                    device.unlockForConfiguration()
                }
            }
            if mutateVideoSettings {
                applyUnifiedVideoSettingsIfNeeded(to: videoOutput, isRear: isRear, tier: 2, device: device)
            }
        }

        let enableGDC = (device.deviceType == .builtInUltraWideCamera) || NativeZoomMapper.shouldEnableGDC(for: tag)
        let dims12 = cachedFormat.flatMap { Self.best12MPPhotoDims(for: $0) }
            ?? Self.best12MPPhotoDims(for: device.activeFormat)
        lock.withLock {
            activePreviewTier = selection.tier
            cachedPreviewFormats[cacheKey] = CachedPreviewFormat(
                format: cachedFormat,
                colorSpace: cachedColorSpace,
                enableGDC: enableGDC,
                dims12: dims12,
                selection: selection
            )
        }
        let activeFmt = device.activeFormat
        let activeDims = CMVideoFormatDescriptionGetDimensions(activeFmt.formatDescription)
        let activeMaxP = activeFmt.supportedMaxPhotoDimensions.max { Int($0.width) * Int($0.height) < Int($1.width) * Int($1.height) }
        let activeStdMaxFPS = activeFmt.videoSupportedFrameRateRanges
            .filter { $0.minFrameRate <= 30.0 && $0.maxFrameRate <= 60.5 }
            .map(\.maxFrameRate).max() ?? (activeFmt.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 0.0)
        let minDurSec = device.activeVideoMinFrameDuration.isNumeric ? device.activeVideoMinFrameDuration.seconds : 0.0
        let maxDurSec = device.activeVideoMaxFrameDuration.isNumeric ? device.activeVideoMaxFrameDuration.seconds : 0.0
        let minDurLabel = minDurSec > 0 ? String(format: "%.4fs(%.1ffps)", minDurSec, 1.0 / minDurSec) : "default"
        let maxDurLabel = maxDurSec > 0 ? String(format: "%.4fs(%.1ffps)", maxDurSec, 1.0 / maxDurSec) : "default"
        let photoDimsLabel = activeMaxP.map { "\($0.width)x\($0.height)" } ?? "unknown"
        let gdcActive = (device.deviceType == .builtInUltraWideCamera) || NativeZoomMapper.shouldEnableGDC(for: tag)
        Self.log.notice("SystemA preview configured: \(selection.reason, privacy: .public) video=\(activeDims.width)x\(activeDims.height) binned=\(activeFmt.isVideoBinned) maxFPS=\(String(format: "%.1f", activeStdMaxFPS), privacy: .public) activeVideoMinFrameDuration=\(minDurLabel, privacy: .public) activeVideoMaxFrameDuration=\(maxDurLabel, privacy: .public) maxPhotoDims=\(photoDimsLabel, privacy: .public) GDC=\(gdcActive) bayerRAW=\(supportsNonProRAWBayer())")
        return selection
    }

    /// Maps an `AVCaptureDevice` cleanly to `LensRole` (`ConstituentTag`: `.uw`, `.main`, `.tele`, `.front`).
    static func lensRole(for device: AVCaptureDevice) -> LensRole {
        constituentTag(for: device)
    }

    /// Locks live preview frame duration to `1/60s` min (or `1/30s` if 60fps unsupported) and `1/15s` max
    /// (clamped to supported range), and caps `activeMaxExposureDuration` at `1/15s` (clamped to format range)
    /// across Ultra-Wide, Main, Telephoto, and Front while `device` is already locked for configuration.
    static func applyLockedPreviewFrameDurationAndExposureCap(on device: AVCaptureDevice) {
        // AVFoundation throws NSInvalidArgumentException if activeVideoMin/MaxFrameDuration is set while
        // isAutoVideoFrameRateEnabled is true (AVCaptureDevice.h:346, 371) or outside Center Stage / Portrait Effect bounds.
        if #available(iOS 18.0, *), device.isAutoVideoFrameRateEnabled {
            device.isAutoVideoFrameRateEnabled = false
        }
        let canSetFrameDuration: Bool
        if #available(iOS 26.0, *) {
            canSetFrameDuration = !device.isVideoFrameDurationLocked && !device.isFollowingExternalSyncDevice
        } else {
            canSetFrameDuration = true
        }
        if canSetFrameDuration {
            var effectiveRanges = device.activeFormat.videoSupportedFrameRateRanges
            if device.isCenterStageActive, let csRange = device.activeFormat.videoFrameRateRangeForCenterStage {
                effectiveRanges = [csRange]
            } else if device.isPortraitEffectActive, let peRange = device.activeFormat.videoFrameRateRangeForPortraitEffect {
                effectiveRanges = [peRange]
            }
            let targetMax = CMTime(value: 1, timescale: 15)
            let targetMin = CMTime(value: 1, timescale: 60)
            let containing15 = effectiveRanges.filter {
                CMTimeCompare($0.minFrameDuration, targetMax) <= 0 && CMTimeCompare($0.maxFrameDuration, targetMax) >= 0
            }
            let containing15At60 = containing15.filter { $0.maxFrameRate >= 59.5 }
            let standard60 = effectiveRanges.filter { $0.minFrameRate <= 30.0 && $0.maxFrameRate >= 59.5 }
            if let bestRange = containing15At60.max(by: { $0.maxFrameRate < $1.maxFrameRate })
                ?? standard60.max(by: { $0.maxFrameRate < $1.maxFrameRate })
                ?? containing15.max(by: { $0.maxFrameRate < $1.maxFrameRate })
                ?? effectiveRanges.max(by: { $0.maxFrameRate < $1.maxFrameRate }) {
                let chosenMax = CMTimeMinimum(CMTimeMaximum(targetMax, bestRange.minFrameDuration), bestRange.maxFrameDuration)
                let chosenMin = CMTimeMinimum(CMTimeMaximum(targetMin, bestRange.minFrameDuration), chosenMax)
                let curMin = device.activeVideoMinFrameDuration
                let curMax = device.activeVideoMaxFrameDuration
                if curMin.isNumeric && CMTimeCompare(curMin, chosenMax) > 0 {
                    if CMTimeCompare(curMin, chosenMin) != 0 { device.activeVideoMinFrameDuration = chosenMin }
                    if CMTimeCompare(curMax, chosenMax) != 0 { device.activeVideoMaxFrameDuration = chosenMax }
                } else {
                    if CMTimeCompare(curMax, chosenMax) != 0 { device.activeVideoMaxFrameDuration = chosenMax }
                    if CMTimeCompare(curMin, chosenMin) != 0 { device.activeVideoMinFrameDuration = chosenMin }
                }
            }
        }

        let role = lensRole(for: device)
        let previewCapSec = SystemAMeteringEngine.livePreviewMaxExposureSec(for: role)
        let desiredCap = abs(previewCapSec - (1.0 / 15.0)) < 1e-6
            ? CMTime(value: 1, timescale: 15)
            : CMTimeMakeWithSeconds(previewCapSec, preferredTimescale: 1_000_000_000)
        let fmtMinExp = device.activeFormat.minExposureDuration
        let fmtMaxExp = device.activeFormat.maxExposureDuration
        if fmtMinExp.isNumeric && fmtMaxExp.isNumeric && CMTimeCompare(fmtMinExp, fmtMaxExp) <= 0 {
            let targetCap = CMTimeMinimum(CMTimeMaximum(desiredCap, fmtMinExp), fmtMaxExp)
            if CMTimeCompare(device.activeMaxExposureDuration, targetCap) != 0 {
                device.activeMaxExposureDuration = targetCap
            }
        }
    }

    /// Applies the blur-limiting shutter ceiling onto `device.activeMaxExposureDuration`.
    func applyShutterCeiling(on device: AVCaptureDevice, ceilingSeconds: Double, force: Bool = false) {
        let fmtMin = device.activeFormat.minExposureDuration
        let fmtMax = device.activeFormat.maxExposureDuration
        guard fmtMin.isNumeric, fmtMax.isNumeric, CMTimeCompare(fmtMin, fmtMax) <= 0 else { return }
        let minD = fmtMin.seconds
        let maxD = fmtMax.seconds
        let clamped = max(
            (minD.isFinite && minD > 0) ? minD : 1.0 / 10000.0,
            min((maxD.isFinite && maxD > 0) ? maxD : 1.0, ceilingSeconds)
        )
        let prev = lock.withLock { lastAppliedShutterCap }
        guard force || prev <= 0 || abs(clamped - prev) / max(prev, 1e-4) > 0.08 else { return }
        let rawCM = CMTime(seconds: clamped, preferredTimescale: 1_000_000)
        let safeCM = CMTimeMinimum(CMTimeMaximum(rawCM, fmtMin), fmtMax)
        if (try? device.lockForConfiguration()) != nil {
            device.activeMaxExposureDuration = safeCM
            device.unlockForConfiguration()
            lock.withLock { lastAppliedShutterCap = safeCM.seconds }
        }
    }

    /// Converts System A's `CapturePrioritizationLevel` to AVFoundation's enum clamped to `output.maxPhotoQualityPrioritization`.
    static func avPrioritization(
        _ level: CapturePrioritizationLevel,
        maxAllowed: AVCapturePhotoOutput.QualityPrioritization
    ) -> AVCapturePhotoOutput.QualityPrioritization {
        let requested: AVCapturePhotoOutput.QualityPrioritization
        switch level {
        case .speed:    requested = .speed
        case .balanced: requested = .balanced
        case .quality:  requested = .quality
        }
        return (requested.rawValue <= maxAllowed.rawValue) ? requested : maxAllowed
    }

    /// Executes custom locked exposure + `.speed` when `plan.useCustomLockedExposure == true`,
    /// guaranteeing AVFoundation honors exact shutter duration & ISO (AVCaptureDevice.h),
    /// then triggers `fireCapture` cleanly on completion. Caller must restore `.continuousAutoExposure`
    /// in `photoOutput(_:didCapturePhotoFor:)`.
    func prepareExposureAndFire(
        device: AVCaptureDevice,
        plan: CaptureExecutionPlan,
        queue: DispatchQueue,
        fireCapture: @escaping () -> Void
    ) {
        guard plan.useCustomLockedExposure,
              let dur = plan.customExposureDurationSec,
              let iso = plan.customISO,
              device.isExposureModeSupported(.custom) else {
            applyShutterCeiling(on: device, ceilingSeconds: plan.targetShutterCeilingSec, force: true)
            fireCapture()
            return
        }

        let fmtMin = device.activeFormat.minExposureDuration
        let fmtMax = device.activeFormat.maxExposureDuration
        guard fmtMin.isNumeric, fmtMax.isNumeric, CMTimeCompare(fmtMin, fmtMax) <= 0,
              device.activeFormat.minISO <= device.activeFormat.maxISO else {
            applyShutterCeiling(on: device, ceilingSeconds: plan.targetShutterCeilingSec, force: true)
            fireCapture()
            return
        }
        let rawCM = CMTime(seconds: max(1e-5, dur), preferredTimescale: 1_000_000)
        let cmDur = CMTimeMinimum(CMTimeMaximum(rawCM, fmtMin), fmtMax)
        let clampedISO = max(device.activeFormat.minISO, min(device.activeFormat.maxISO, iso))

        guard (try? device.lockForConfiguration()) != nil else {
            fireCapture()
            return
        }
        device.setExposureModeCustom(duration: cmDur, iso: clampedISO) { _ in
            queue.async { fireCapture() }
        }
        device.unlockForConfiguration()
    }

    /// Restores `.continuousAutoExposure` immediately after sensor readout completes.
    func restoreContinuousAutoExposure(on device: AVCaptureDevice) {
        guard device.exposureMode == .custom,
              device.isExposureModeSupported(.continuousAutoExposure),
              (try? device.lockForConfiguration()) != nil else { return }
        device.exposureMode = .continuousAutoExposure
        device.unlockForConfiguration()
    }
}
#endif

// MARK: - 11. Crash-Safe Normalized Depth Map -> R16Float MTLTexture Converter (0.0 = Near, 1.0 = Far)

/// Converts AVFoundation `AVDepthData` (metric depth in meters OR inverse-depth disparity in 1/meters)
/// into a normalized `R16Float` (`Float16`) `MTLTexture` with `0.0 = near`, `1.0 = far`,
/// guarding against NaN, Inf, zero, and degenerate flat maps.
public enum DepthTextureConverter {
    private static let sharedMetalDevice: MTLDevice? = MTLCreateSystemDefaultDevice()

    /// Portable IEEE-754 binary16 -> Float32 conversion (safe across arm64 and x86_64).
    @inline(__always)
    public static func float16BitsToFloat32(_ bits: UInt16) -> Float {
        let sign = UInt32(bits & 0x8000) << 16
        let exp = UInt32((bits >> 10) & 0x1F)
        let frac = UInt32(bits & 0x03FF)
        if exp == 0 {
            if frac == 0 { return Float(bitPattern: sign) }
            var f = frac
            var e: Int32 = -14
            while (f & 0x0400) == 0 {
                f <<= 1
                e -= 1
            }
            f &= 0x03FF
            let fExp = UInt32(e + 127) << 23
            return Float(bitPattern: sign | fExp | (f << 13))
        } else if exp == 31 {
            return Float(bitPattern: sign | 0x7F800000 | (frac << 13))
        } else {
            let fExp = (exp + 112) << 23
            return Float(bitPattern: sign | fExp | (frac << 13))
        }
    }

    /// Portable IEEE-754 Float32 -> binary16 conversion (round-to-nearest).
    @inline(__always)
    public static func float32ToFloat16Bits(_ value: Float) -> UInt16 {
        guard value.isFinite else {
            return value.isNaN ? 0x7E00 : (value.sign == .minus ? 0xFC00 : 0x7C00)
        }
        let bits = value.bitPattern
        let sign = UInt16((bits >> 16) & 0x8000)
        let exp = Int((bits >> 23) & 0xFF) - 127
        let frac = bits & 0x007FFFFF
        if exp > 15 { return sign | 0x7C00 }
        if exp < -14 {
            if exp < -24 { return sign }
            let mant = (0x00800000 | frac) >> UInt32(-14 - exp + 13)
            return sign | UInt16(mant)
        }
        let hExp = UInt16(exp + 15) << 10
        let hFrac = UInt16((frac + 0x00001000) >> 13)
        if hFrac == 0x0400 {
            return sign | (UInt16(exp + 16) << 10)
        }
        return sign | hExp | hFrac
    }

    /// Pure-math normalization of raw depth (meters) or disparity (1/meters) samples into `[0.0 = near, 1.0 = far]`.
    /// - Guards against `NaN`, `Inf`, negative, and zero values.
    /// - Uses robust P2..P98 percentile bounds (subsampled to <= 4096 points for <0.2 ms CPU time) so single-pixel
    ///   outliers never crush foreground/background separation, and minimum span clamps prevent amplifying flat-wall noise.
    /// - Returns `nil` if fewer than 5% of pixels are valid or if the valid range is degenerate.
    public static func normalizeDepthSamples(_ samples: [Float], isDisparity: Bool) -> [Float]? {
        let count = samples.count
        guard count > 0 else { return nil }

        let minValid: Float = isDisparity ? 1e-5 : 1e-4
        let step = max(1, count / 4096)
        var validSub: [Float] = []
        validSub.reserveCapacity(min(count, 4096))
        var sampledTotal = 0
        for i in stride(from: 0, to: count, by: step) {
            sampledTotal += 1
            let v = samples[i]
            if v.isFinite && v > minValid {
                validSub.append(v)
            }
        }
        guard sampledTotal > 0, Double(validSub.count) / Double(sampledTotal) >= 0.05 else {
            return nil
        }

        validSub.sort()
        let n = validSub.count
        let p2 = validSub[min(n - 1, Int(Double(n - 1) * 0.02))]
        let p98 = validSub[min(n - 1, Int(Double(n - 1) * 0.98))]

        var out = [Float](repeating: 0.0, count: count)
        if isDisparity {
            // Disparity (1/m): larger = near (0.0), smaller = far (1.0).
            let farDisp = p2
            let nearDisp = p98
            guard nearDisp.isFinite && nearDisp > 1e-5 else { return nil }
            let span = max(nearDisp - farDisp, max(nearDisp * 0.05, 1e-4))
            let invSpan = 1.0 / span
            for i in 0..<count {
                let v = samples[i]
                if v.isFinite && v > minValid {
                    let t = min(1.0, max(0.0, (v - farDisp) * invSpan))
                    out[i] = 1.0 - t
                } else {
                    out[i] = 0.0 // Safe zero-haze fallback for invalid/missing holes
                }
            }
        } else {
            // Depth (meters): smaller = near (0.0), larger = far (1.0).
            let nearM = p2
            let farM = p98
            guard farM.isFinite && farM > 1e-4 else { return nil }
            let span = max(farM - nearM, 0.25)
            let invSpan = 1.0 / span
            for i in 0..<count {
                let v = samples[i]
                if v.isFinite && v > minValid {
                    out[i] = min(1.0, max(0.0, (v - nearM) * invSpan))
                } else {
                    out[i] = 0.0 // Safe zero-haze fallback for invalid/missing holes
                }
            }
        }
        return out
    }

    /// Converts a CoreVideo depth/disparity `CVPixelBuffer` (`DepthFloat16/32` or `DisparityFloat16/32`)
    /// into a normalized `R16Float` `MTLTexture` (`0.0 = near`, `1.0 = far`).
    public static func makeNormalizedDepthTexture(
        from pixelBuffer: CVPixelBuffer,
        isDisparity: Bool,
        device: MTLDevice? = nil
    ) -> MTLTexture? {
        guard let mtlDevice = device ?? sharedMetalDevice else { return nil }
        let fmt = CVPixelBufferGetPixelFormatType(pixelBuffer)
        let isFloat16 = (fmt == kCVPixelFormatType_DisparityFloat16 || fmt == kCVPixelFormatType_DepthFloat16)
        let isFloat32 = (fmt == kCVPixelFormatType_DisparityFloat32 || fmt == kCVPixelFormatType_DepthFloat32)
        guard isFloat16 || isFloat32 else { return nil }

        guard CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard w > 0, h > 0, let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }

        let count = w * h
        var rawSamples = [Float](repeating: 0.0, count: count)
        if isFloat16 {
            guard bytesPerRow >= w * MemoryLayout<UInt16>.size else { return nil }
            for y in 0..<h {
                let rowPtr = base.advanced(by: y * bytesPerRow).assumingMemoryBound(to: UInt16.self)
                let dstRow = y * w
                for x in 0..<w {
                    rawSamples[dstRow + x] = float16BitsToFloat32(rowPtr[x])
                }
            }
        } else {
            guard bytesPerRow >= w * MemoryLayout<Float>.size else { return nil }
            for y in 0..<h {
                let rowPtr = base.advanced(by: y * bytesPerRow).assumingMemoryBound(to: Float.self)
                let dstRow = y * w
                for x in 0..<w {
                    rawSamples[dstRow + x] = rowPtr[x]
                }
            }
        }

        guard let normalized = normalizeDepthSamples(rawSamples, isDisparity: isDisparity) else {
            return nil
        }

        var halfBits = [UInt16](repeating: 0, count: count)
        for i in 0..<count {
            halfBits[i] = float32ToFloat16Bits(normalized[i])
        }

        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float,
            width: w,
            height: h,
            mipmapped: false
        )
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        guard let texture = mtlDevice.makeTexture(descriptor: desc) else { return nil }
        halfBits.withUnsafeBytes { ptr in
            guard let ptrBase = ptr.baseAddress else { return }
            texture.replace(
                region: MTLRegionMake2D(0, 0, w, h),
                mipmapLevel: 0,
                withBytes: ptrBase,
                bytesPerRow: w * MemoryLayout<UInt16>.size
            )
        }
        return texture
    }

    #if os(iOS)
    /// Converts `AVDepthData` (disparity or depth) into an upright normalized `R16Float` `MTLTexture`
    /// (`0.0 = near`, `1.0 = far`), matching the EXIF orientation of the accompanying still capture.
    public static func makeNormalizedDepthTexture(
        from depthData: AVDepthData,
        exifOrientation: UInt32? = nil,
        device: MTLDevice? = nil
    ) -> MTLTexture? {
        var working = depthData
        if let rawOri = exifOrientation, rawOri > 1, rawOri <= 8,
           let cgOri = CGImagePropertyOrientation(rawValue: rawOri) {
            working = working.applyingExifOrientation(cgOri)
        }
        let rawType = working.depthDataType
        let isStandardFloat = rawType == kCVPixelFormatType_DisparityFloat16
            || rawType == kCVPixelFormatType_DisparityFloat32
            || rawType == kCVPixelFormatType_DepthFloat16
            || rawType == kCVPixelFormatType_DepthFloat32
        if !isStandardFloat {
            working = working.converting(toDepthDataType: kCVPixelFormatType_DepthFloat32)
        }
        let finalType = working.depthDataType
        let isDisparity = (finalType == kCVPixelFormatType_DisparityFloat16
                        || finalType == kCVPixelFormatType_DisparityFloat32)
        return makeNormalizedDepthTexture(
            from: working.depthDataMap,
            isDisparity: isDisparity,
            device: device
        )
    }
    #endif
}
