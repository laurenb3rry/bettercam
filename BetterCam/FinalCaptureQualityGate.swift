import CoreGraphics
import CoreImage
import Foundation
import ImageIO

/// Objective same-shutter Capture Quality Gate comparing BetterCam RAW render against
/// the same-moment Apple processed companion.
///
/// Design rules:
///   - BetterCam RAW (`source=bettercamRaw`) is ALWAYS the default.
///   - Never decides from a single sharpness scalar; combines multi-crop focus/edge acutance,
///     noise-compensated high-frequency energy, edge overshoot/undershoot halo check,
///     multi-scale blur ratio, clipping, flat-patch noise, dimensions/resampling ratio,
///     constituent mismatch, shutter speed, and AF uncertainty.
///   - Permits `source=appleProcessedFallback` ONLY when the RAW result is objectively
///     capture-degraded AND the companion retains genuinely cleaner high-frequency scene structure.
///   - If BOTH sources failed optically (missed AF / severe motion blur), logs `captureQuality=failed`
///     and preserves both originals without inventing detail.
enum FinalCaptureQualityGate {

    enum OutputSource: String, Codable {
        case bettercamRaw = "bettercamRaw"
        case appleProcessedFallback = "appleProcessedFallback"
        case processedCapture = "processedCapture"
    }

    enum CaptureQualityStatus: String, Codable {
        case ok = "ok"
        case fallback = "fallback"
        case failed = "failed"
    }

    struct ImageQualityMetrics {
        let width: Int
        let height: Int
        let edgeAcutance: Double          // P90 Sobel edge gradient on non-flat pixels
        let hfEnergyRaw: Double           // Mean squared Laplacian energy in textured regions
        let hfEnergyNet: Double           // Noise-compensated HF energy (max(0, hfEnergyRaw - 4 * flatVar))
        let overshootScore: Double        // Halo ringing overshoot/undershoot fraction near strong edges
        let blurScore: Double             // Coarse-to-fine edge gradient ratio (higher = softer/blurrier)
        let highlightClipPct: Double      // Fraction of pixels >= 0.992
        let shadowClipPct: Double         // Fraction of pixels <= 0.004
        let flatPatchNoiseStd: Double     // Median local std across smoothest 20% of 16x16 blocks

        var diagnosticDict: [String: Any] {
            [
                "width": width,
                "height": height,
                "edgeAcutance": round4(edgeAcutance),
                "hfEnergyRaw": round6(hfEnergyRaw),
                "hfEnergyNet": round6(hfEnergyNet),
                "overshootScore": round4(overshootScore),
                "blurScore": round4(blurScore),
                "highlightClipPct": round4(highlightClipPct * 100.0),
                "shadowClipPct": round4(shadowClipPct * 100.0),
                "flatPatchNoiseStd": round5(flatPatchNoiseStd),
            ]
        }
    }

    struct CaptureContext {
        let shutterSeconds: Double
        let shutterCeilingSeconds: Double
        let afSettled: Bool
        let focusUncertainty: String
        let effectiveCropRatio: Double
        let constituentMismatch: Bool
        let actualConstituent: String
        let rawNativeWidth: Int
        let rawNativeHeight: Int

        static let neutral = CaptureContext(
            shutterSeconds: 1.0 / 120.0,
            shutterCeilingSeconds: 1.0 / 60.0,
            afSettled: true,
            focusUncertainty: "settled",
            effectiveCropRatio: 1.0,
            constituentMismatch: false,
            actualConstituent: "MAIN",
            rawNativeWidth: 0,
            rawNativeHeight: 0
        )
    }

    struct GateDecision {
        let outputSource: OutputSource
        let captureQuality: CaptureQualityStatus
        let fallbackReason: String?
        let rawMetrics: ImageQualityMetrics?
        let companionMetrics: ImageQualityMetrics?
        let resamplingRatio: Double
        let hfRatioCompanionToRaw: Double
        let acutanceRatioCompanionToRaw: Double
        let blurRatioRawToCompanion: Double

        var diagnosticDict: [String: Any] {
            var d: [String: Any] = [
                "outputSource": outputSource.rawValue,
                "captureQuality": captureQuality.rawValue,
                "fallbackReason": fallbackReason ?? NSNull(),
                "resamplingRatio": round4(resamplingRatio),
                "hfRatioCompanionToRaw": round4(hfRatioCompanionToRaw),
                "acutanceRatioCompanionToRaw": round4(acutanceRatioCompanionToRaw),
                "blurRatioRawToCompanion": round4(blurRatioRawToCompanion),
            ]
            if let r = rawMetrics { d["rawMetrics"] = r.diagnosticDict }
            if let c = companionMetrics { d["companionMetrics"] = c.diagnosticDict }
            return d
        }
    }

    // MARK: - Evaluation Entry Points

    /// Evaluates matched full-resolution crops of the BetterCam RAW render vs the same-shot
    /// Apple processed companion and decides provenance & quality status.
    static func evaluate(
        rawImage: CGImage?,
        companionImage: CGImage?,
        context: CaptureContext = .neutral,
        preserveRenderedRaw: Bool = false
    ) -> GateDecision {
        guard let rawImg = rawImage else {
            if let compImg = companionImage {
                let cm = measureMatchedCrops(compImg)
                return GateDecision(
                    outputSource: .appleProcessedFallback,
                    captureQuality: .fallback,
                    fallbackReason: "raw_decode_or_render_failed",
                    rawMetrics: nil,
                    companionMetrics: cm,
                    resamplingRatio: 0.0,
                    hfRatioCompanionToRaw: 0.0,
                    acutanceRatioCompanionToRaw: 0.0,
                    blurRatioRawToCompanion: 0.0
                )
            }
            return GateDecision(
                outputSource: .bettercamRaw,
                captureQuality: .failed,
                fallbackReason: "both_sources_unavailable",
                rawMetrics: nil,
                companionMetrics: nil,
                resamplingRatio: 0.0,
                hfRatioCompanionToRaw: 0.0,
                acutanceRatioCompanionToRaw: 0.0,
                blurRatioRawToCompanion: 0.0
            )
        }

        let rm = measureMatchedCrops(rawImg)
        guard let compImg = companionImage else {
            // Single-source RAW capture: still flag optically failed shots honestly without inventing detail
            let opticallyFailed = (rm.edgeAcutance < 0.014 && rm.blurScore > 1.85 && (!context.afSettled || context.shutterSeconds > context.shutterCeilingSeconds * 1.4))
            return GateDecision(
                outputSource: .bettercamRaw,
                captureQuality: opticallyFailed ? .failed : .ok,
                fallbackReason: opticallyFailed ? "capture_blur_or_missed_af_no_companion" : nil,
                rawMetrics: rm,
                companionMetrics: nil,
                resamplingRatio: 1.0,
                hfRatioCompanionToRaw: 1.0,
                acutanceRatioCompanionToRaw: 1.0,
                blurRatioRawToCompanion: 1.0
            )
        }

        let cm = measureMatchedCrops(compImg)
        let rawPx = Double(rm.width * rm.height)
        let compPx = Double(max(1, cm.width * cm.height))
        let resamplingRatio = sqrt(rawPx / compPx)

        let hfRatio = (cm.hfEnergyNet + 1e-6) / (rm.hfEnergyNet + 1e-6)
        let acutRatio = (cm.edgeAcutance + 1e-5) / (rm.edgeAcutance + 1e-5)
        let blurRatio = (rm.blurScore + 1e-4) / (cm.blurScore + 1e-4)

        // 1. Check if BOTH sources are genuinely unsharp (original exposure/focus failed -> NEVER fake sharpness!)
        let slowShutter = context.shutterSeconds > max(context.shutterCeilingSeconds * 1.35, 1.0 / 35.0)
        let captureRisk = (!context.afSettled) || slowShutter
        let rawVeryBlurry = rm.edgeAcutance < 0.016 && rm.blurScore > 1.75
        let compVeryBlurry = cm.edgeAcutance < 0.016 && cm.blurScore > 1.75
        if rawVeryBlurry && compVeryBlurry && captureRisk {
            return GateDecision(
                outputSource: .bettercamRaw,
                captureQuality: .failed,
                fallbackReason: "both_sources_optically_blurred(\(context.focusUncertainty),t=\(String(format: "%.4fs", context.shutterSeconds)))",
                rawMetrics: rm,
                companionMetrics: cm,
                resamplingRatio: resamplingRatio,
                hfRatioCompanionToRaw: hfRatio,
                acutanceRatioCompanionToRaw: acutRatio,
                blurRatioRawToCompanion: blurRatio
            )
        }

        // 2. Check objective RAW degradation triggers (multi-criteria, NOT a single scalar!)
        var reasons: [String] = []

        // Trigger A: Destructive resolution loss / low-res RAW vs full-res companion
        if rawPx < compPx * 0.45 && cm.edgeAcutance > rm.edgeAcutance * 1.10 {
            reasons.append(String(format: "raw_resolution_deficit(%.2fx)", resamplingRatio))
        }

        // Trigger B: Substantially less real (noise-compensated) high-frequency structure + softer edges
        // Guard 1: reject companion if companion's "sharpness" is merely severe halo ringing (overshootScore >= 0.16)
        // Guard 2 (12.7morn field audit fix): require objective optical softness in the RAW render itself
        // (blurScore > 1.42 or edgeAcutance < 0.040) so razor-sharp natural-acutance ProRAW captures never
        // falsely fall back to Apple's heavily oversharpened Smart-HDR HEIC companion!
        let companionClean = cm.overshootScore < 0.16 && cm.highlightClipPct < 0.18
        let rawActuallySoft = rm.blurScore > 1.42 || rm.edgeAcutance < 0.040
        let severeStructureGap = (rawActuallySoft && hfRatio >= 2.25 && acutRatio >= 1.38 && blurRatio >= 1.24)
        let riskCorroboratedGap = ((captureRisk || context.constituentMismatch || context.effectiveCropRatio > 1.6)
            && rawActuallySoft && hfRatio >= 1.65 && acutRatio >= 1.24 && blurRatio >= 1.15)
        if companionClean && (severeStructureGap || riskCorroboratedGap) {
            reasons.append(String(format: "raw_structure_degraded(hf=%.2fx,acut=%.2fx,blur=%.2fx,rawBlur=%.2f)", hfRatio, acutRatio, blurRatio, rm.blurScore))
        }

        // Trigger C: Severe RAW clipping / exposure collapse where companion preserved highlights cleanly
        if rm.highlightClipPct > 0.25 && cm.highlightClipPct < 0.05 && acutRatio >= 1.15 {
            reasons.append(String(format: "raw_highlight_collapse(rawClip=%.1f%%,compClip=%.1f%%)", rm.highlightClipPct * 100, cm.highlightClipPct * 100))
        }

        if !reasons.isEmpty {
            return GateDecision(
                outputSource: preserveRenderedRaw ? .bettercamRaw : .appleProcessedFallback,
                captureQuality: preserveRenderedRaw ? .failed : .fallback,
                fallbackReason: reasons.joined(separator: "; "),
                rawMetrics: rm,
                companionMetrics: cm,
                resamplingRatio: resamplingRatio,
                hfRatioCompanionToRaw: hfRatio,
                acutanceRatioCompanionToRaw: acutRatio,
                blurRatioRawToCompanion: blurRatio
            )
        }

        return GateDecision(
            outputSource: .bettercamRaw,
            captureQuality: .ok,
            fallbackReason: nil,
            rawMetrics: rm,
            companionMetrics: cm,
            resamplingRatio: resamplingRatio,
            hfRatioCompanionToRaw: hfRatio,
            acutanceRatioCompanionToRaw: acutRatio,
            blurRatioRawToCompanion: blurRatio
        )
    }

    // MARK: - Matched Full-Resolution Crop Measurement

    /// Measures all objective quality metrics on 5 matched 256x256 full-resolution crops
    /// (center + 4 rule-of-thirds points) in normalized Display P3 luminance [0, 1].
    static func measureMatchedCrops(_ cgImage: CGImage) -> ImageQualityMetrics {
        let w = cgImage.width
        let h = cgImage.height
        let cropSize = min(256, min(w, h))
        guard cropSize >= 32 else {
            return ImageQualityMetrics(
                width: w, height: h, edgeAcutance: 0, hfEnergyRaw: 0, hfEnergyNet: 0,
                overshootScore: 0, blurScore: 2.0, highlightClipPct: 0, shadowClipPct: 0, flatPatchNoiseStd: 0
            )
        }

        let centers: [(Double, Double)] = (w >= 512 && h >= 512)
            ? [(0.50, 0.50), (0.33, 0.33), (0.67, 0.33), (0.33, 0.67), (0.67, 0.67)]
            : [(0.50, 0.50)]

        var allGrads: [Double] = []
        var allCoarseGrads: [Double] = []
        var noiseSamples: [(grad: Double, absN: Double)] = []
        var hfSum = 0.0
        var hfCount = 0
        var overshootSum = 0.0
        var overshootCount = 0
        var hiClip = 0
        var shClip = 0
        var totalPx = 0

        let p3 = CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpaceCreateDeviceRGB()

        for (cxF, cyF) in centers {
            let x0 = max(0, min(w - cropSize, Int((Double(w) * cxF).rounded()) - cropSize / 2))
            let y0 = max(0, min(h - cropSize, Int((Double(h) * cyF).rounded()) - cropSize / 2))
            let rect = CGRect(x: x0, y: y0, width: cropSize, height: cropSize)
            guard let cropped = cgImage.cropping(to: rect) else { continue }

            var rgba = [UInt8](repeating: 0, count: cropSize * cropSize * 4)
            let ok = rgba.withUnsafeMutableBytes { ptr -> Bool in
                guard let ctx = CGContext(
                    data: ptr.baseAddress, width: cropSize, height: cropSize,
                    bitsPerComponent: 8, bytesPerRow: cropSize * 4,
                    space: p3, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                ) else { return false }
                ctx.draw(cropped, in: CGRect(x: 0, y: 0, width: cropSize, height: cropSize))
                return true
            }
            guard ok else { continue }

            let n = cropSize * cropSize
            var yBuf = [Double](repeating: 0, count: n)
            for i in 0..<n {
                let r = Double(rgba[i * 4]) / 255.0
                let g = Double(rgba[i * 4 + 1]) / 255.0
                let b = Double(rgba[i * 4 + 2]) / 255.0
                let y = 0.22897 * r + 0.69174 * g + 0.07929 * b
                yBuf[i] = y
                if y >= 0.992 { hiClip += 1 }
                if y <= 0.004 { shClip += 1 }
            }
            totalPx += n

            // Coarse blurred buffer (5x5 separable box, approximating sigma ~ 1.8) for multi-scale blur ratio
            let yCoarse = boxBlur5(yBuf, w: cropSize, h: cropSize)

            // Per-pixel Sobel fine gradient, coarse gradient, Immerkaer 3x3 noise estimator,
            // Laplacian HF energy, and isolated-step edge overshoot detector
            for y in 3..<(cropSize - 3) {
                let rM = (y - 1) * cropSize
                let r0 = y * cropSize
                let rP = (y + 1) * cropSize
                for x in 3..<(cropSize - 3) {
                    let gx = (yBuf[rM + x + 1] + 2 * yBuf[r0 + x + 1] + yBuf[rP + x + 1])
                           - (yBuf[rM + x - 1] + 2 * yBuf[r0 + x - 1] + yBuf[rP + x - 1])
                    let gy = (yBuf[rP + x - 1] + 2 * yBuf[rP + x] + yBuf[rP + x + 1])
                           - (yBuf[rM + x - 1] + 2 * yBuf[rM + x] + yBuf[rM + x + 1])
                    let gMag = sqrt(gx * gx + gy * gy) * 0.25
                    allGrads.append(gMag)

                    let cgx = (yCoarse[rM + x + 1] + 2 * yCoarse[r0 + x + 1] + yCoarse[rP + x + 1])
                            - (yCoarse[rM + x - 1] + 2 * yCoarse[r0 + x - 1] + yCoarse[rP + x - 1])
                    let cgy = (yCoarse[rP + x - 1] + 2 * yCoarse[rP + x] + yCoarse[rP + x + 1])
                            - (yCoarse[rM + x - 1] + 2 * yCoarse[rM + x] + yCoarse[rM + x + 1])
                    let cgMag = sqrt(cgx * cgx + cgy * cgy) * 0.25
                    allCoarseGrads.append(cgMag)

                    // Immerkaer (1996) 3x3 zero-mean linear-ramp-invariant noise mask: [1,-2,1; -2,4,-2; 1,-2,1]
                    if ((x + y) & 1) == 0 {
                        let imm = (yBuf[rM + x - 1] - 2 * yBuf[rM + x] + yBuf[rM + x + 1])
                                - 2 * (yBuf[r0 + x - 1] - 2 * yBuf[r0 + x] + yBuf[r0 + x + 1])
                                + (yBuf[rP + x - 1] - 2 * yBuf[rP + x] + yBuf[rP + x + 1])
                        noiseSamples.append((gMag, abs(imm)))
                    }

                    // 4-neighbor Laplacian
                    let lap = 4.0 * yBuf[r0 + x] - yBuf[r0 + x - 1] - yBuf[r0 + x + 1] - yBuf[rM + x] - yBuf[rP + x]
                    hfSum += lap * lap
                    hfCount += 1

                    // Edge overshoot / undershoot ringing detector on isolated monotonic step edges
                    // (requires flat plateaus 2..3px outside the edge so fine textures/stripes don't false-trigger!)
                    if gMag > 0.08 {
                        if abs(gx) >= abs(gy) {
                            let yL3 = yBuf[r0 + x - 3], yL2 = yBuf[r0 + x - 2], yL1 = yBuf[r0 + x - 1]
                            let yR1 = yBuf[r0 + x + 1], yR2 = yBuf[r0 + x + 2], yR3 = yBuf[r0 + x + 3]
                            let step = abs(yR3 - yL3)
                            if step > 0.14 && abs(yL2 - yL3) < 0.035 && abs(yR2 - yR3) < 0.035 {
                                let lo = min(yL3, yR3), hi = max(yL3, yR3)
                                let over = max(0.0, max(yL1, yR1) - hi) + max(0.0, lo - min(yL1, yR1))
                                overshootSum += over / step
                                overshootCount += 1
                            }
                        } else {
                            let yU3 = yBuf[(y - 3) * cropSize + x], yU2 = yBuf[(y - 2) * cropSize + x], yU1 = yBuf[rM + x]
                            let yD1 = yBuf[rP + x], yD2 = yBuf[(y + 2) * cropSize + x], yD3 = yBuf[(y + 3) * cropSize + x]
                            let step = abs(yD3 - yU3)
                            if step > 0.14 && abs(yU2 - yU3) < 0.035 && abs(yD2 - yD3) < 0.035 {
                                let lo = min(yU3, yD3), hi = max(yU3, yD3)
                                let over = max(0.0, max(yU1, yD1) - hi) + max(0.0, lo - min(yU1, yD1))
                                overshootSum += over / step
                                overshootCount += 1
                            }
                        }
                    }
                }
            }
        }

        // Compute flat-patch noise std via Immerkaer estimator on smoothest 15% of pixels
        // Scale factor for Gaussian white noise: E[|N|] = 6 * sigma * sqrt(2/pi) => sigma = median(|N|) / (6 * 0.6745)
        noiseSamples.sort { $0.grad < $1.grad }
        let flatCount = max(1, (noiseSamples.count * 15) / 100)
        var flatAbsN = noiseSamples.prefix(flatCount).map { $0.absN }
        flatAbsN.sort()
        let flatNoiseStd = flatAbsN.isEmpty ? 0.0 : (flatAbsN[flatAbsN.count / 2] / 4.047)

        // Edge acutance = P90 gradient magnitude across pixels
        let sortedG = allGrads.sorted()
        let p90Idx = min(max(0, Int(Double(sortedG.count - 1) * 0.90)), max(0, sortedG.count - 1))
        let edgeAcutance = sortedG.isEmpty ? 0.0 : sortedG[p90Idx]

        // Multi-scale blur score: ratio of coarse gradient to fine gradient on the strongest 10% of edges
        // Sharp 1-pixel edge: coarse/fine ~ 0.45-0.65; blurred edge: coarse/fine approaches 0.90-1.0 -> invert/scale so higher=blurrier
        var sumFineTop = 0.0, sumCoarseTop = 0.0
        let thresh = max(0.02, edgeAcutance * 0.75)
        for i in 0..<allGrads.count where allGrads[i] >= thresh {
            sumFineTop += allGrads[i]
            sumCoarseTop += allCoarseGrads[i]
        }
        // Normalize blurScore around ~1.0 for crisp optical edges, >1.5 for visibly blurred edges
        let coarseToFine = sumFineTop > 1e-6 ? (sumCoarseTop / sumFineTop) : 1.0
        let blurScore = coarseToFine * 2.0

        let hfRaw = hfCount > 0 ? (hfSum / Double(hfCount)) : 0.0
        // Subtract isotropic Gaussian white noise contribution to 4-neighbor Laplacian (Var(4*x - sum4) = 20 * sigma^2)
        let noiseLapVar = 20.0 * flatNoiseStd * flatNoiseStd
        let hfNet = max(0.0, hfRaw - noiseLapVar)

        let overshoot = overshootCount > 16 ? (overshootSum / Double(overshootCount)) : 0.0
        let invTotal = 1.0 / Double(max(1, totalPx))

        return ImageQualityMetrics(
            width: w,
            height: h,
            edgeAcutance: edgeAcutance,
            hfEnergyRaw: hfRaw,
            hfEnergyNet: hfNet,
            overshootScore: overshoot,
            blurScore: blurScore,
            highlightClipPct: Double(hiClip) * invTotal,
            shadowClipPct: Double(shClip) * invTotal,
            flatPatchNoiseStd: flatNoiseStd
        )
    }

    private static func boxBlur5(_ src: [Double], w: Int, h: Int) -> [Double] {
        var tmp = [Double](repeating: 0, count: w * h)
        for y in 0..<h {
            let row = y * w
            for x in 0..<w {
                var acc = 0.0
                for dx in -2...2 {
                    acc += src[row + max(0, min(w - 1, x + dx))]
                }
                tmp[row + x] = acc * 0.2
            }
        }
        var out = [Double](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                var acc = 0.0
                for dy in -2...2 {
                    acc += tmp[max(0, min(h - 1, y + dy)) * w + x]
                }
                out[y * w + x] = acc * 0.2
            }
        }
        return out
    }

    private static func round4(_ v: Double) -> Double { (v * 10_000).rounded() / 10_000 }
    private static func round5(_ v: Double) -> Double { (v * 100_000).rounded() / 100_000 }
    private static func round6(_ v: Double) -> Double { (v * 1_000_000).rounded() / 1_000_000 }
}
