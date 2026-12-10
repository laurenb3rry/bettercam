import AVFoundation
import CoreMotion
import CoreVideo
import Foundation
import os

/// Production Capture Quality Controller for BetterCam V5 Final.
///
/// Treats sharpness as a capture problem first using public AVFoundation + CoreMotion APIs only:
///   1. Combines CMMotionManager gyro shake magnitude AND a cheap low-resolution preview-frame
///      luma motion estimate (from live 420f/BGRA viewfinder frames) for subject/scene motion.
///   2. Computes a deterministic blur-limiting shutter ceiling (`activeMaxExposureDuration`)
///      aware of focal length, camera shake, preview motion, and scene brightness (BV),
///      accepting higher ISO before accepting avoidable motion blur.
///   3. Enforces lens & crop discipline from actual runtime `activeFormat`,
///      `activePrimaryConstituent`, `secondaryNativeResolutionZoomFactors`, and switchover factors,
///      explicitly distinguishing sensor-native quality islands from digital `CROP` states.
///   4. Enforces quality-oriented resolution selection (12MP ProRAW dependable baseline;
///      48MP high-res permitted only when static, bright, cool, and low-memory).
///   5. Records complete focus, motion, lens, exposure, and thermal capture state — treating
///      `lensPosition` strictly as a normalized [0, 1] actuator value (NEVER metric distance!).
final class CaptureQualityController {
    private static let log = Logger(subsystem: "bettercam", category: "captureQuality")

    // MARK: - Data Types

    struct LensCropAssessment {
        let requestedFocalMM: Double
        let actualConstituentType: String
        let actualConstituentTag: String     // "UW", "MAIN", "TELE", "FRONT"
        let sourceNativeFocalMM: Double
        let effectiveCropRatio: Double       // >= 1.0 relative to actual sensor native readout
        let isSensorNative: Bool             // true on native 1x optical or secondaryNativeResolutionZoomFactor
        let isIntentionalHighQualityCrop: Bool // e.g. 35mm on 48MP-capable Main sensor
        let isDestructiveCrop: Bool          // true when digital crop degrades real resolution
        let constituentMismatch: Bool        // e.g. requested Tele fell back to Main inside MFD
        let secondaryNativeZoomFactors: [Double]
        let videoZoomFactor: Double
    }

    struct ShutterPolicyDecision {
        let ceilingSeconds: Double
        let regime: String                   // e.g. "main_static", "motion_guard", "tele_100mm", "crop_200mm", "lowlight_1stop_relax"
        let relaxedOneStop: Bool
        let gyroRadPerSec: Double
        let previewMotionScore: Double
        let brightnessValue: Double
    }

    struct ResolutionDecision {
        let use48MP: Bool
        let modeTag: String                  // "12MP_baseline", "48MP_bright_static", "12MP_stepdown_motion", ...
        let reason: String
        let requestedDimensions: CMVideoDimensions?
    }

    struct CaptureSnapshot {
        let requestedFocalMM: Double
        let zoomFactor: Double
        let deviceType: String
        let activePrimaryConstituent: String
        let activeFormatDescription: String
        let secondaryNativeZoomFactors: [Double]
        let requestedMaxDimensions: String
        let iso: Float
        let exposureDurationSeconds: Double
        let exposureTargetBias: Float
        let exposureTargetOffset: Float
        let activeMaxExposureDurationSeconds: Double
        let shutterPolicy: ShutterPolicyDecision
        let focusMode: Int
        let isAdjustingFocusAtPress: Bool
        let isAdjustingFocusAtShutter: Bool
        let afWaitMs: Double
        let afSettled: Bool
        let focusUncertainty: String         // "settled", "settled_after_wait", "unsettled_timeout", "locked"
        let lensPositionNormalized0to1: Float
        let gyroMotionRadPerSec: Double
        let previewMotionScore: Double
        let captureType: String              // "proRAW+processed", "proRAW", "bayerRAW+processed", "bayerBurst", "heic"
        let qualityPrioritization: String
        let lensAssessment: LensCropAssessment
        let resolutionDecision: ResolutionDecision
        let thermalState: String
        let memoryFootprintMB: Double

        var diagnosticDict: [String: Any] {
            [
                "requestedFocalMM": requestedFocalMM,
                "zoomFactor": zoomFactor,
                "deviceType": deviceType,
                "activePrimaryConstituent": activePrimaryConstituent,
                "activeFormat": activeFormatDescription,
                "secondaryNativeResolutionZoomFactors": secondaryNativeZoomFactors,
                "requestedMaxDimensions": requestedMaxDimensions,
                "iso": iso,
                "exposureDurationSeconds": exposureDurationSeconds,
                "exposureTargetBias": exposureTargetBias,
                "exposureTargetOffset": exposureTargetOffset,
                "activeMaxExposureDurationSeconds": activeMaxExposureDurationSeconds,
                "shutterPolicyCeilingSeconds": shutterPolicy.ceilingSeconds,
                "shutterPolicyRegime": shutterPolicy.regime,
                "shutterPolicyRelaxedOneStop": shutterPolicy.relaxedOneStop,
                "sceneBrightnessValueBV": shutterPolicy.brightnessValue,
                "focusMode": focusMode,
                "isAdjustingFocusAtPress": isAdjustingFocusAtPress,
                "isAdjustingFocusAtShutter": isAdjustingFocusAtShutter,
                "afWaitMs": afWaitMs,
                "afSettled": afSettled,
                "focusUncertainty": focusUncertainty,
                "lensPositionNormalized0to1": lensPositionNormalized0to1,
                "lensPositionUnit": "normalized_actuator_0_to_1_not_metric_distance",
                "gyroMotionRadPerSec": gyroMotionRadPerSec,
                "previewMotionScore": previewMotionScore,
                "captureType": captureType,
                "qualityPrioritization": qualityPrioritization,
                "actualConstituentTag": lensAssessment.actualConstituentTag,
                "sourceNativeFocalMM": lensAssessment.sourceNativeFocalMM,
                "effectiveCropRatio": lensAssessment.effectiveCropRatio,
                "isSensorNative": lensAssessment.isSensorNative,
                "isIntentionalHighQualityCrop": lensAssessment.isIntentionalHighQualityCrop,
                "isDestructiveCrop": lensAssessment.isDestructiveCrop,
                "constituentMismatch": lensAssessment.constituentMismatch,
                "resolutionMode": resolutionDecision.modeTag,
                "resolutionReason": resolutionDecision.reason,
                "thermalState": thermalState,
                "memoryFootprintMB": memoryFootprintMB,
            ]
        }
    }

    // MARK: - Live Motion State (Lock-Protected)

    private let lock = NSLock()
    private var gyroEMA: Double = 0.0
    private var gyroPeakRecent: Double = 0.0
    private var previewMotionEMA: Double = 0.0
    private var previewMotionPeakRecent: Double = 0.0
    private var prevLumaGrid: [UInt8] = []
    private var lastLumaSampleTime: TimeInterval = 0
    private var lastAppliedShutterCap: Double = -1.0
    private var lastShutterDecision = ShutterPolicyDecision(
        ceilingSeconds: 1.0 / 60.0,
        regime: "initial_baseline",
        relaxedOneStop: false,
        gyroRadPerSec: 0.0,
        previewMotionScore: 0.0,
        brightnessValue: 3.0
    )

    // Cheap 32x24 low-resolution luma grid sampled directly from Y plane (768 bytes, <0.05 ms!)
    private static let gridW = 32
    private static let gridH = 24

    // MARK: - Gyro & Preview Motion Ingestion

    func ingestGyro(rotationRate r: CMRotationRate) {
        let mag = sqrt(r.x * r.x + r.y * r.y + r.z * r.z)
        lock.withLock {
            gyroEMA = 0.65 * gyroEMA + 0.35 * mag
            gyroPeakRecent = max(mag, gyroPeakRecent * 0.88)
        }
    }

    /// Cheap low-resolution luma motion estimate directly from live viewfinder `CVPixelBuffer`.
    /// Runs at ~10 Hz (throttled by timestamp) using 32x24 nearest-stride reads on plane 0 (<0.05 ms, zero GPU wait).
    func ingestPreviewPixelBuffer(_ pb: CVPixelBuffer, now: TimeInterval) {
        let shouldSample: Bool = lock.withLock {
            guard now - lastLumaSampleTime >= 0.09 else { return false }
            lastLumaSampleTime = now
            return true
        }
        guard shouldSample else { return }

        let flags = CVPixelBufferLockFlags.readOnly
        guard CVPixelBufferLockBaseAddress(pb, flags) == kCVReturnSuccess else { return }
        defer { CVPixelBufferUnlockBaseAddress(pb, flags) }

        let planeCount = CVPixelBufferGetPlaneCount(pb)
        let w = planeCount > 0 ? CVPixelBufferGetWidthOfPlane(pb, 0) : CVPixelBufferGetWidth(pb)
        let h = planeCount > 0 ? CVPixelBufferGetHeightOfPlane(pb, 0) : CVPixelBufferGetHeight(pb)
        let stride = planeCount > 0 ? CVPixelBufferGetBytesPerRowOfPlane(pb, 0) : CVPixelBufferGetBytesPerRow(pb)
        guard w >= Self.gridW, h >= Self.gridH,
              let basePtr = (planeCount > 0 ? CVPixelBufferGetBaseAddressOfPlane(pb, 0) : CVPixelBufferGetBaseAddress(pb)) else {
            return
        }
        let bytes = basePtr.assumingMemoryBound(to: UInt8.self)
        let isBGRA = (planeCount == 0)

        let count = Self.gridW * Self.gridH
        var grid = [UInt8](repeating: 0, count: count)
        var meanCur = 0.0
        for gy in 0..<Self.gridH {
            let sy = (gy * h) / Self.gridH
            let row = sy * stride
            for gx in 0..<Self.gridW {
                let sx = (gx * w) / Self.gridW
                let yVal: UInt8
                if isBGRA {
                    let off = row + sx * 4
                    // Rec.709 fast integer luma from BGRA
                    let b = Int(bytes[off]), g = Int(bytes[off + 1]), r = Int(bytes[off + 2])
                    yVal = UInt8(min(255, (54 * r + 183 * g + 18 * b) >> 8))
                } else {
                    yVal = bytes[row + sx]
                }
                grid[gy * Self.gridW + gx] = yVal
                meanCur += Double(yVal)
            }
        }
        meanCur /= Double(count)

        lock.withLock {
            defer { prevLumaGrid = grid }
            guard prevLumaGrid.count == count else { return }
            // Exposure-drift-compensated mean absolute difference on central & full frame
            var meanPrev = 0.0
            for v in prevLumaGrid { meanPrev += Double(v) }
            meanPrev /= Double(count)
            let meanDiff = meanCur - meanPrev

            var sumAbs = 0.0
            var activeCells = 0
            for i in 0..<count {
                let d = abs((Double(grid[i]) - Double(prevLumaGrid[i])) - meanDiff) / 255.0
                sumAbs += d
                if d > 0.035 { activeCells += 1 }
            }
            let mad = sumAbs / Double(count)
            let activeFrac = Double(activeCells) / Double(count)
            // Combined subject/scene motion score in [0, ~1]: sensitive to both localized moving person and camera pan
            let score = min(1.0, mad * 2.2 + activeFrac * 0.25)
            previewMotionEMA = 0.60 * previewMotionEMA + 0.40 * score
            previewMotionPeakRecent = max(score, previewMotionPeakRecent * 0.85)
        }
    }

    func resetMotionHistory() {
        lock.withLock {
            prevLumaGrid.removeAll(keepingCapacity: false)
            previewMotionEMA = 0.0
            previewMotionPeakRecent = 0.0
            lastAppliedShutterCap = -1.0
        }
    }

    var currentMotionScores: (gyro: Double, preview: Double) {
        lock.withLock { (max(gyroEMA, gyroPeakRecent * 0.75), max(previewMotionEMA, previewMotionPeakRecent * 0.75)) }
    }

    // MARK: - Deterministic Motion-Aware Shutter Policy

    /// Evaluates the conservative blur-limiting shutter ceiling from focal length, gyro shake,
    /// preview-frame subject motion, and estimated scene Brightness Value (BV).
    ///
    /// Policy limits (starting engineering bounds):
    ///   - Static ordinary Main camera (<= 55mm):     <= 1/60 s
    ///   - Detected subject/preview or gyro motion:   <= 1/100 s .. 1/125 s
    ///   - 100mm-class capture (85..155mm):           <= 1/125 s (<= 1/200..1/250 s with motion)
    ///   - 200mm-class crop (>= 156mm):               <= 1/250 s (<= 1/400 s with motion)
    ///   - One-stop relaxation allowed ONLY when BOTH gyro < 0.06 rad/s AND previewMotion < 0.015
    ///     AND scene genuinely needs light (BV < 0.0).
    static func computeShutterPolicy(
        effectiveFocalMM f35: Double,
        gyroRadPerSec: Double,
        previewMotionScore: Double,
        brightnessValue bv: Double,
        isNightLook: Bool = false
    ) -> ShutterPolicyDecision {
        let fEff = max(13.0, f35)
        let highMotion = (gyroRadPerSec > 0.22) || (previewMotionScore > 0.060)
        let modMotion  = (gyroRadPerSec > 0.11) || (previewMotionScore > 0.028)
        let verySteady = (gyroRadPerSec < 0.06) && (previewMotionScore < 0.015)
        let nightSteady = (gyroRadPerSec < 0.09) && (previewMotionScore < 0.022)
        let nightRockSteady = (gyroRadPerSec < 0.045) && (previewMotionScore < 0.012)

        var baseMaxSec: Double
        var regime: String

        if fEff >= 156.0 {
            // 200mm-class telephoto crop
            if highMotion {
                baseMaxSec = 1.0 / 400.0
                regime = "crop_200mm_high_motion"
            } else if modMotion {
                baseMaxSec = 1.0 / 320.0
                regime = "crop_200mm_motion"
            } else {
                baseMaxSec = 1.0 / 250.0
                regime = "crop_200mm_static"
            }
        } else if fEff >= 85.0 {
            // 100mm-class optical telephoto
            if highMotion {
                baseMaxSec = 1.0 / 250.0
                regime = "tele_100mm_high_motion"
            } else if modMotion {
                baseMaxSec = 1.0 / 200.0
                regime = "tele_100mm_motion"
            } else {
                baseMaxSec = 1.0 / 125.0
                regime = "tele_100mm_static"
            }
        } else if fEff >= 42.0 {
            // 48mm 2x sensor-native / intermediate
            if highMotion {
                baseMaxSec = 1.0 / 160.0
                regime = "mid_48mm_high_motion"
            } else if modMotion {
                baseMaxSec = 1.0 / 125.0
                regime = "mid_48mm_motion"
            } else {
                baseMaxSec = 1.0 / 80.0
                regime = "mid_48mm_static"
            }
        } else {
            // Main (24/28/35mm) & Ultra-Wide (13mm)
            if highMotion {
                baseMaxSec = 1.0 / 125.0
                regime = "main_high_motion"
            } else if modMotion {
                baseMaxSec = 1.0 / 100.0
                regime = "main_subject_motion"
            } else {
                baseMaxSec = 1.0 / 60.0
                regime = "main_static"
            }
        }

        // Dedicated night looks (AFTER HOURS / BLUE HOUR) with OIS-stabilized Main/UW lenses (< 42mm):
        // when the camera & scene are demonstrably steady, relax handheld shutter smoothly to gather
        // 1-2.5x more photons before climbing to ISO 3200-6400; immediately hold fast shutter on motion!
        var relaxed = false
        if isNightLook && fEff < 42.0 && !highMotion && !modMotion {
            if nightRockSteady && bv < -1.5 {
                baseMaxSec = 1.0 / 10.0
                relaxed = true
                regime = "night_ois_steady_1_10s"
            } else if nightSteady && bv < 0.5 {
                baseMaxSec = 1.0 / 15.0
                relaxed = true
                regime = "night_ois_steady_1_15s"
            }
        }
        // Standard one-stop relaxation when BOTH gyro and preview motion are demonstrably low AND BV < 0.0
        if !relaxed && verySteady && bv < 0.0 {
            baseMaxSec *= 2.0
            let floorSec: Double = fEff >= 156.0 ? (1.0 / 125.0) : (fEff >= 85.0 ? (1.0 / 60.0) : (1.0 / 30.0))
            baseMaxSec = min(baseMaxSec, floorSec)
            relaxed = true
            regime += "_1stop_relax"
        }

        return ShutterPolicyDecision(
            ceilingSeconds: baseMaxSec,
            regime: regime,
            relaxedOneStop: relaxed,
            gyroRadPerSec: gyroRadPerSec,
            previewMotionScore: previewMotionScore,
            brightnessValue: bv
        )
    }

    /// Applies the motion-aware shutter ceiling onto `device.activeMaxExposureDuration`.
    @discardableResult
    func applyShutterPolicy(
        on device: AVCaptureDevice,
        effectiveFocalMM f35: Double,
        isNightLook: Bool = false,
        force: Bool = false
    ) -> ShutterPolicyDecision {
        let (gyro, prevMot) = currentMotionScores
        let expSec = max(1e-5, device.exposureDuration.seconds)
        let iso = max(25.0, Double(device.iso))
        let fNum = max(1.4, Double(device.lensAperture))
        let bv = log2((fNum * fNum) / expSec) - log2(iso / 3.125)

        let decision = Self.computeShutterPolicy(
            effectiveFocalMM: f35,
            gyroRadPerSec: gyro,
            previewMotionScore: prevMot,
            brightnessValue: bv,
            isNightLook: isNightLook
        )

        let minD = device.activeFormat.minExposureDuration.seconds
        let maxD = device.activeFormat.maxExposureDuration.seconds
        let clamped = max(
            (minD.isFinite && minD > 0) ? minD : 1.0 / 10000.0,
            min((maxD.isFinite && maxD > 0) ? maxD : 1.0, decision.ceilingSeconds)
        )

        let prev = lock.withLock { lastAppliedShutterCap }
        if force || prev <= 0 || abs(clamped - prev) / max(prev, 1e-4) > 0.10 {
            if (try? device.lockForConfiguration()) != nil {
                device.activeMaxExposureDuration = CMTime(seconds: clamped, preferredTimescale: 1_000_000)
                device.unlockForConfiguration()
                lock.withLock {
                    lastAppliedShutterCap = clamped
                    lastShutterDecision = decision
                }
            }
        } else {
            lock.withLock { lastShutterDecision = decision }
        }
        return decision
    }

    // MARK: - Runtime Lens & Crop Discipline

    /// Evaluates actual physical constituent, runtime `secondaryNativeResolutionZoomFactors`,
    /// effective crop ratio, and whether the requested framing is sensor-native or digital CROP.
    static func assessLensAndCrop(
        device: AVCaptureDevice,
        requestedFocalMM: Double,
        softwareCrop: Double,
        ultraWideFocalMM: Double,
        wideNativeFocalMM: Double,
        teleActualFocalMM: Double,
        virtualWideFactor: CGFloat,
        virtualTeleFactor: CGFloat?
    ) -> LensCropAssessment {
        let isFront = device.position == .front
        let constituent = device.activePrimaryConstituent ?? device
        let cType = constituent.deviceType
        let tag: String
        let nativeMM: Double
        if isFront {
            tag = "FRONT"
            nativeMM = 24.0
        } else {
            switch cType {
            case .builtInUltraWideCamera:
                tag = "UW"
                nativeMM = ultraWideFocalMM
            case .builtInTelephotoCamera:
                tag = "TELE"
                nativeMM = teleActualFocalMM
            default:
                tag = "MAIN"
                nativeMM = wideNativeFocalMM
            }
        }

        let secNative = device.activeFormat.secondaryNativeResolutionZoomFactors.map { Double($0) }
        let zFactor = Double(device.videoZoomFactor)

        // Expected physical constituent for requested focal length
        let expectedTag: String
        if isFront {
            expectedTag = "FRONT"
        } else if requestedFocalMM < wideNativeFocalMM - 0.5 {
            expectedTag = "UW"
        } else if requestedFocalMM >= teleActualFocalMM - 1.5, virtualTeleFactor != nil {
            expectedTag = "TELE"
        } else {
            expectedTag = "MAIN"
        }
        let constituentMismatch = (!isFront && expectedTag != tag)

        // Effective crop ratio relative to the ACTUAL active physical constituent's native focal length
        let hwCrop = max(1.0, requestedFocalMM / max(nativeMM, 1.0))
        let effCrop = max(hwCrop, max(1.0, softwareCrop))

        // Check whether current zoom matches a true optical 1x or a runtime-reported secondaryNativeResolutionZoomFactor
        let matchesSecondaryNative = secNative.contains { abs(zFactor - $0) / max($0, 1.0) < 0.04 }
        let isOptical1x = abs(effCrop - 1.0) < 0.05 && !constituentMismatch
        let isSensorNative = isOptical1x || (matchesSecondaryNative && softwareCrop <= 1.02)

        // 35mm is an intentional high-quality crop (~1.46x) from a 48MP-capable Main sensor
        let supports48MP = device.activeFormat.supportedMaxPhotoDimensions.contains { Int($0.width) * Int($0.height) >= 40_000_000 }
        let isIntentional35 = (tag == "MAIN" && !constituentMismatch && (32.0...38.0).contains(requestedFocalMM) && supports48MP)

        // Destructive digital crop: anything NOT sensor-native and NOT intentional high-res 35mm
        // (e.g. UW macro fallback > 15.5mm, Main fallback when Tele was requested, Main > 52mm dead zone, Tele > 2.05x)
        let isDestructiveCrop = !isFront && !isSensorNative && !isIntentional35 && (effCrop > 1.08 || constituentMismatch)

        return LensCropAssessment(
            requestedFocalMM: requestedFocalMM,
            actualConstituentType: cType.rawValue,
            actualConstituentTag: tag,
            sourceNativeFocalMM: nativeMM,
            effectiveCropRatio: effCrop,
            isSensorNative: isSensorNative,
            isIntentionalHighQualityCrop: isIntentional35,
            isDestructiveCrop: isDestructiveCrop,
            constituentMismatch: constituentMismatch,
            secondaryNativeZoomFactors: secNative,
            videoZoomFactor: zFactor
        )
    }

    // MARK: - Quality-Oriented Resolution Strategy

    /// Chooses 12MP vs 48MP based on actual capture conditions (never forces 48MP in dark/moving/cropped scenes!).
    func decideResolution(
        userRequested48MP: Bool,
        proRAWActive: Bool,
        dims12: CMVideoDimensions?,
        dims48: CMVideoDimensions?,
        lensAssessment: LensCropAssessment,
        device: AVCaptureDevice,
        isNightLook: Bool = false
    ) -> ResolutionDecision {
        guard proRAWActive, let d48 = dims48 else {
            return ResolutionDecision(
                use48MP: false,
                modeTag: "12MP_baseline",
                reason: proRAWActive ? "format_no_48mp_readout" : "non_proraw_mode",
                requestedDimensions: dims12
            )
        }
        guard userRequested48MP else {
            return ResolutionDecision(
                use48MP: false,
                modeTag: "12MP_baseline",
                reason: "dependable_12mp_handheld_default",
                requestedDimensions: dims12
            )
        }
        // Never upscale low-resolution or mismatched digital crop into a fake "48MP" output!
        if lensAssessment.isDestructiveCrop || lensAssessment.constituentMismatch {
            return ResolutionDecision(
                use48MP: false,
                modeTag: "12MP_stepdown_crop",
                reason: "prevent_upscale_on_digital_crop_or_fallback",
                requestedDimensions: dims12
            )
        }
        let (gyro, prevMot) = currentMotionScores
        if gyro > 0.14 || prevMot > 0.035 {
            return ResolutionDecision(
                use48MP: false,
                modeTag: "12MP_stepdown_motion",
                reason: String(format: "motion_too_high_for_48mp(gyro=%.2f,prev=%.3f)", gyro, prevMot),
                requestedDimensions: dims12
            )
        }
        let expSec = max(1e-5, device.exposureDuration.seconds)
        let iso = max(25.0, Double(device.iso))
        let fNum = max(1.4, Double(device.lensAperture))
        let bv = log2((fNum * fNum) / expSec) - log2(iso / 3.125)
        if isNightLook && bv < 1.5 {
            return ResolutionDecision(
                use48MP: false,
                modeTag: "12MP_stepdown_night_quadpixel",
                reason: String(format: "night_look_quadpixel_snr_priority(BV=%.2f,ISO=%.0f)", bv, iso),
                requestedDimensions: dims12
            )
        }
        if bv < 2.0 || iso > 320.0 {
            return ResolutionDecision(
                use48MP: false,
                modeTag: "12MP_stepdown_lowlight",
                reason: String(format: "insufficient_light_for_48mp(BV=%.2f,ISO=%.0f)", bv, iso),
                requestedDimensions: dims12
            )
        }
        let thermal = ProcessInfo.processInfo.thermalState
        if thermal == .serious || thermal == .critical {
            return ResolutionDecision(
                use48MP: false,
                modeTag: "12MP_stepdown_thermal",
                reason: "thermal_state_\(Self.thermalName(thermal))",
                requestedDimensions: dims12
            )
        }
        let memMB = Look.footprintMB()
        if memMB > 900.0 {
            return ResolutionDecision(
                use48MP: false,
                modeTag: "12MP_stepdown_memory",
                reason: String(format: "high_memory_footprint_%.0fMB", memMB),
                requestedDimensions: dims12
            )
        }
        return ResolutionDecision(
            use48MP: true,
            modeTag: "48MP_bright_static",
            reason: String(format: "verified_bright_static_native(BV=%.2f,ISO=%.0f,gyro=%.2f)", bv, iso, gyro),
            requestedDimensions: d48
        )
    }

    // MARK: - Complete Pre-Shutter Snapshot

    func buildSnapshot(
        device: AVCaptureDevice,
        requestedFocalMM: Double,
        softwareCrop: Double,
        ultraWideFocalMM: Double,
        wideNativeFocalMM: Double,
        teleActualFocalMM: Double,
        virtualWideFactor: CGFloat,
        virtualTeleFactor: CGFloat?,
        requestedDims: CMVideoDimensions,
        captureType: String,
        qualityPrioritization: AVCapturePhotoOutput.QualityPrioritization,
        resolutionDecision: ResolutionDecision,
        isAdjustingFocusAtPress: Bool,
        afWaitMs: Double
    ) -> CaptureSnapshot {
        let lens = Self.assessLensAndCrop(
            device: device,
            requestedFocalMM: requestedFocalMM,
            softwareCrop: softwareCrop,
            ultraWideFocalMM: ultraWideFocalMM,
            wideNativeFocalMM: wideNativeFocalMM,
            teleActualFocalMM: teleActualFocalMM,
            virtualWideFactor: virtualWideFactor,
            virtualTeleFactor: virtualTeleFactor
        )
        let (gyro, prevMot) = currentMotionScores
        let policy = lock.withLock { lastShutterDecision }
        let adjustingNow = device.isAdjustingFocus
        let settled = !adjustingNow
        let focusUncertainty: String
        if device.focusMode == .locked {
            focusUncertainty = "locked"
        } else if !isAdjustingFocusAtPress && settled {
            focusUncertainty = "settled"
        } else if isAdjustingFocusAtPress && settled {
            focusUncertainty = "settled_after_wait"
        } else {
            focusUncertainty = "unsettled_timeout"
        }

        let prioStr: String
        switch qualityPrioritization {
        case .speed:    prioStr = "speed"
        case .balanced: prioStr = "balanced"
        case .quality:  prioStr = "quality"
        @unknown default: prioStr = "unknown(\(qualityPrioritization.rawValue))"
        }

        let fmtDims = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
        return CaptureSnapshot(
            requestedFocalMM: requestedFocalMM,
            zoomFactor: Double(device.videoZoomFactor),
            deviceType: device.deviceType.rawValue,
            activePrimaryConstituent: device.activePrimaryConstituent?.deviceType.rawValue ?? device.deviceType.rawValue,
            activeFormatDescription: "\(fmtDims.width)x\(fmtDims.height)",
            secondaryNativeZoomFactors: lens.secondaryNativeZoomFactors,
            requestedMaxDimensions: "\(requestedDims.width)x\(requestedDims.height)",
            iso: device.iso,
            exposureDurationSeconds: device.exposureDuration.seconds,
            exposureTargetBias: device.exposureTargetBias,
            exposureTargetOffset: device.exposureTargetOffset,
            activeMaxExposureDurationSeconds: device.activeMaxExposureDuration.isValid ? device.activeMaxExposureDuration.seconds : -1.0,
            shutterPolicy: policy,
            focusMode: device.focusMode.rawValue,
            isAdjustingFocusAtPress: isAdjustingFocusAtPress,
            isAdjustingFocusAtShutter: adjustingNow,
            afWaitMs: afWaitMs,
            afSettled: settled,
            focusUncertainty: focusUncertainty,
            lensPositionNormalized0to1: device.lensPosition,
            gyroMotionRadPerSec: gyro,
            previewMotionScore: prevMot,
            captureType: captureType,
            qualityPrioritization: prioStr,
            lensAssessment: lens,
            resolutionDecision: resolutionDecision,
            thermalState: Self.thermalName(ProcessInfo.processInfo.thermalState),
            memoryFootprintMB: Look.footprintMB()
        )
    }

    static func thermalName(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal:  return "nominal"
        case .fair:     return "fair"
        case .serious:  return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }
}
