import CoreImage
import CoreImage.CIFilterBuiltins
import Foundation
import ImageIO
import os
import UniformTypeIdentifiers
import Vision

/// Galilean Subject-Locked Real Optical Long-Exposure, Panning & Rear-Curtain Flash Engine for BetterCam Sport Mode.
///
/// Combines real physical camera optics with Galilean subject-locked frame registration — ZERO fake blur on static
/// scenes and ZERO blurred subjects during motion:
///
///  1. **Fast-shutter 12MP Rear-Curtain Hero Still (`<= 1/160s`, + real Flash when enabled)**:
///     Freezes moving dogs, runners, cyclists, and people razor-sharp at full 12MP resolution.
///  2. **Real 0.36s Sequential Frame Capture + Backward Subject Tracking (`VNTrackObjectRequest`)**:
///     Tracks the moving subject's exact real trajectory `(cx_k, cy_k)` across all `10–18` real burst frames.
///  3. **Galilean Subject-Locked Multi-Frame Integration**:
///     Shifts each real burst frame `I_k` by `Δs_k = p_subject(N-1) - p_subject(k)` to lock onto the moving subject:
///       - **Camera held still while dog/runner moves**: locking onto the moving subject naturally streaks the REAL
///         background across all 15 frames by the exact real distance the subject moved (identical to a pro camera
///         perfectly panning at the subject's exact speed!).
///       - **User panning with runners/dog (Flash OFF or ON)**: stabilizes hand-pan jitter on the subject while
///         bridging each real inter-frame step so lights & backgrounds form smooth continuous optical ribbons.
///       - **Stationary friend + moving subway/crowd**: subject didn't move (`Δs_k ≈ 0`), camera didn't pan →
///         friend stays 100% crisp 12MP and ONLY the rushing subway/crowd gets real optical long-exposure blur.
///       - **Completely static scene**: `Δs_k ≈ 0`, `pan ≈ 0`, temporal motion ≈ 0 → 100% crisp 12MP photo, zero blur.
///  4. **Crisp 12MP Subject Freeze on Real Optical Motion-Blurred Background**:
///     Anchors the fast-shutter 12MP subject cleanly onto the real multi-frame integrated background (preserving
///     real rear-curtain stadium light ribbons & subtle trailing limb motion from the real burst frames).
enum SportEngine {
    struct MotionContext {
        /// Real ungraded upright frames captured sequentially across the 0.36s shutter window (earliest -> rear curtain).
        let burstFrames: [CGImage]
        /// Average gyroscope angular pan velocity during the exposure window (x: right, y: up).
        let gyroPan: CGVector
        /// Whether the rear-curtain 12MP still fired with hardware Flash ON (true Rear-Curtain Slow-Sync Flash).
        let flashUsed: Bool
    }

    private static let log = Logger(subsystem: "bettercam", category: "sport")
    private static let context = CIContext(options: [
        .workingColorSpace: Look.workingSpace,
        .cacheIntermediates: false,
        .priorityRequestLow: true,
    ])
    private static let lock = NSLock()

    // MARK: - Pure Physical Linear-Light Optical Integration GPU Kernels

    /// Bridges the 33ms gap between consecutive real burst frames along their EXACT real measured relative
    /// displacement `(dx, dy)` in linear light. Identity pass when `|(dx, dy)| < 0.75px` (zero fake blur!).
    private static let bridgeStepKernel = CIKernel(source: """
    kernel vec4 sportBridgeStep(sampler cur, float dx, float dy, float steps) {
        vec2 dc = destCoord();
        float dist = length(vec2(dx, dy));
        if (dist < 0.75) {
            return sample(cur, samplerTransform(cur, dc));
        }
        vec2 stepVec = vec2(dx, dy);
        vec3 sum = vec3(0.0);
        vec3 peak = vec3(0.0);
        int n = int(clamp(steps, 1.0, 9.0));
        float invN = 1.0 / float(n);
        for (int i = 0; i < 9; i++) {
            if (i >= n) break;
            float t = (float(i) + 0.5) * invN - 0.5;
            vec2 p = dc + stepVec * t;
            vec3 c = max(sample(cur, samplerTransform(cur, p)).rgb, vec3(0.0));
            sum += c;
            peak = max(peak, c);
        }
        vec3 avg = sum * invN;
        float peakY = dot(peak, vec3(0.2126, 0.7152, 0.0722));
        float hiW = clamp((peakY - 0.45) / 0.55, 0.0, 0.72);
        return vec4(mix(avg, peak, hiW), 1.0);
    }
    """)

    private static let accumFrameKernel = CIColorKernel(source: """
    kernel vec4 sportAccum(__sample prev, __sample frame, float weight) {
        vec3 c = max(frame.rgb, vec3(0.0));
        return vec4(prev.rgb + c * weight, 1.0);
    }
    """)

    private static let accumPeakKernel = CIColorKernel(source: """
    kernel vec4 sportAccumPeak(__sample prevPeak, __sample frame, float decay) {
        vec3 c = max(frame.rgb, vec3(0.0)) * decay;
        return vec4(max(prevPeak.rgb, c), 1.0);
    }
    """)

    private static let accumDiffKernel = CIColorKernel(source: """
    kernel vec4 sportAccumDiff(__sample prevDiff, __sample frame, __sample refFrame, float invN) {
        vec3 a = max(frame.rgb, vec3(0.0));
        vec3 b = max(refFrame.rgb, vec3(0.0));
        vec3 denom = max(a, b) + vec3(0.045);
        vec3 rel = abs(a - b) / denom;
        float d = max(rel.r, max(rel.g, rel.b));
        return vec4(prevDiff.r + d * invN, 0.0, 0.0, 1.0);
    }
    """)

    private static let colorMatchKernel = CIColorKernel(source: """
    kernel vec4 sportColorMatch(__sample px, float sr, float sg, float sb) {
        vec3 c = max(px.rgb, vec3(0.0)) * vec3(sr, sg, sb);
        return vec4(c, 1.0);
    }
    """)

    private static let unionMaskKernel = CIColorKernel(source: """
    kernel vec4 sportUnionMask(__sample a, __sample b) {
        float v = max(a.r, b.r);
        return vec4(v, v, v, 1.0);
    }
    """)

    /// **Galilean Subject-Locked Pan Composite**:
    /// Background is 100% real multi-frame optically integrated motion blur (`temporalAvg` + bright ribbons `temporalPeak`);
    /// the moving subject (`subjectMask`, softly feathered) is frozen razor-sharp from the crisp 12MP fast-shutter `hero`!
    private static let subjectLockedPanKernel = CIColorKernel(source: """
    kernel vec4 sportSubjectLockedPan(__sample hero, __sample temporalAvg, __sample temporalPeak,
                                      __sample subjectMask, float hasMask) {
        vec3 f = max(hero.rgb, vec3(0.0));
        vec3 a = max(temporalAvg.rgb, vec3(0.0));
        vec3 pk = max(temporalPeak.rgb, vec3(0.0));

        // Preserve luminous moving light ribbons (stadium lights, headlights, bright reflections) in the background
        float yPk = dot(pk, vec3(0.2126, 0.7152, 0.0722));
        float hiGate = smoothstep(0.50, 1.05, yPk);
        vec3 bg = a + max(pk - a, vec3(0.0)) * (0.45 * hiGate);

        float alpha = hasMask > 0.5 ? clamp(subjectMask.r, 0.0, 1.0) : 0.0;
        vec3 outRGB = mix(bg, f, alpha);
        return vec4(outRGB, 1.0);
    }
    """)

    /// **True Rear-Curtain Slow-Sync Flash Composite** (Night Track Runners — Flash ON):
    /// Freezes the flash-illuminated subject razor-sharp from the 12MP Rear-Curtain Flash still (`hero`),
    /// adds the real continuous pre-flash stadium light ribbons (`ambientPeak`), and blends real pre-flash
    /// ambient panning drag & trailing runner wisps strictly in the non-subject / dark regions!
    private static let rearCurtainFlashKernel = CIColorKernel(source: """
    kernel vec4 sportRearCurtainFlash(__sample hero, __sample ambientAvg, __sample ambientPeak,
                                      __sample subjectMask, float hasMask, float trailBoost) {
        vec3 f = max(hero.rgb, vec3(0.0));
        vec3 a = max(ambientAvg.rgb, vec3(0.0));
        vec3 pk = max(ambientPeak.rgb, vec3(0.0));

        float yF = dot(f, vec3(0.2126, 0.7152, 0.0722));
        float yA = dot(a, vec3(0.2126, 0.7152, 0.0722));
        float yPk = dot(pk, vec3(0.2126, 0.7152, 0.0722));

        float subj = hasMask > 0.5 ? clamp(subjectMask.r, 0.0, 1.0) : 0.0;

        // 1. Bright continuous ambient light ribbons (stadium lights, headlights) in the sky/background
        float streakGate = smoothstep(0.22, 0.58, yPk) * (1.0 - subj * 0.85);
        vec3 lightRibbon = max(pk - f * 0.75, vec3(0.0)) * streakGate * trailBoost;

        // 2. Ambient panning background + real rear-curtain trailing wisps outside the crisp frozen subject
        float flashDom = max(subj, smoothstep(0.10, 0.36, yF - yA * 0.65));
        float bgMix = (1.0 - flashDom) * 0.65;
        vec3 base = mix(f, max(f * 0.72, a * 0.90 + f * 0.35), bgMix);
        vec3 ghostExcess = max(a - f, vec3(0.0)) * (1.0 - flashDom) * 0.60;

        return vec4(base + lightRibbon + ghostExcess, 1.0);
    }
    """)

    /// **Held-Still Long Exposure Composite** (Stationary friend + moving subway/crowd, OR static scene):
    /// Static regions AND the crisp subject stay at 100% full 12MP `hero` resolution;
    /// moving background regions (`motionMap > threshold`) seamlessly reveal the real temporal long-exposure blur!
    private static let heldLongExposureKernel = CIColorKernel(source: """
    kernel vec4 sportHeldLongExp(__sample hero, __sample temporalAvg, __sample temporalPeak,
                                 __sample motionMap, __sample subjectMask, float hasMask) {
        vec3 f = max(hero.rgb, vec3(0.0));
        vec3 a = max(temporalAvg.rgb, vec3(0.0));
        vec3 pk = max(temporalPeak.rgb, vec3(0.0));
        float m = motionMap.r;
        float subj = hasMask > 0.5 ? clamp(subjectMask.r, 0.0, 1.0) : 0.0;

        // Moving background blurs organically; crisp subject & static architecture stay tack-sharp 12MP!
        float wMove = smoothstep(0.055, 0.22, m) * (1.0 - subj);
        vec3 blended = mix(f, a, wMove);

        float yPk = dot(pk, vec3(0.2126, 0.7152, 0.0722));
        float hiGate = smoothstep(0.55, 1.10, yPk) * wMove;
        vec3 trail = max(pk - blended, vec3(0.0)) * (0.35 * hiGate);

        return vec4(blended + trail, 1.0);
    }
    """)

    // MARK: - Public Synthesis Entry Point

    static func synthesize(sourceURL: URL, crop: Double, baseExposure: Double, motion: MotionContext) -> Data? {
        lock.withLock {
            autoreleasepool {
                let start = ProcessInfo.processInfo.systemUptime
                guard let hero = decodeHero(sourceURL, crop: crop, exposure: baseExposure) else {
                    log.error("sport: failed to decode hero still")
                    return nil
                }
                let extent = hero.extent.integral
                guard extent.width > 64, extent.height > 64 else { return nil }
                let shortEdge = min(extent.width, extent.height)

                let frames = motion.burstFrames
                guard frames.count >= 3 else {
                    log.notice("sport: only \(frames.count) burst frames; keeping crisp 12MP still")
                    return encodeHEIC(hero, sourceURL: sourceURL)
                }

                let frameW = CGFloat(frames[0].width)
                let frameH = CGFloat(frames[0].height)
                let frameShort = max(1.0, min(frameW, frameH))
                let workExtent = CGRect(x: 0, y: 0, width: frameW, height: frameH)
                let n = frames.count

                // 1. Extract crisp foreground subject matte from the 12MP Rear-Curtain Hero still (dogs, runners, people)
                let analysisScale = min(1.0, 640.0 / max(extent.width, extent.height))
                let analysisCI = hero.transformed(by: CGAffineTransform(scaleX: analysisScale, y: analysisScale))
                let analysisCG = context.createCGImage(
                    analysisCI,
                    from: analysisCI.extent.integral,
                    format: .RGBA8,
                    colorSpace: Look.outputSpace
                )
                let rawSubjectMask = analysisCG.flatMap { extractSubjectMask(from: $0) }
                let subjectBoxNorm = rawSubjectMask.flatMap { computeMaskBoundingBox($0) }

                // 2. Measure REAL inter-frame camera pan via Vision rigid registration
                var panDeltas = [CGVector](repeating: .zero, count: n - 1)
                var totalCamPan: CGFloat = 0
                for i in 0..<(n - 1) {
                    let d = measureTranslation(from: frames[i], to: frames[i + 1])
                    panDeltas[i] = d
                    totalCamPan += hypot(d.dx, d.dy)
                }

                // 3. Track the REAL moving subject backward across frames[N-1 -> 0] (Galilean Subject-Lock!)
                var lockShifts = [CGVector](repeating: .zero, count: n)
                var totalSubjectTravel: CGFloat = 0
                if let box = subjectBoxNorm {
                    let centers = trackSubjectBackward(frames: frames, initialBoxNorm: box)
                    let endPt = centers[n - 1]
                    let maxShift = frameShort * 0.35
                    for i in 0..<(n - 1) {
                        var dx = (endPt.x - centers[i].x) * frameW
                        var dy = (endPt.y - centers[i].y) * frameH
                        let mag = hypot(dx, dy)
                        if mag > maxShift && mag > 0.001 {
                            let s = maxShift / mag
                            dx *= s; dy *= s
                        }
                        lockShifts[i] = CGVector(dx: dx, dy: dy)
                    }
                    for i in 0..<(n - 1) {
                        let stepDx = (centers[i + 1].x - centers[i].x) * frameW
                        let stepDy = (centers[i + 1].y - centers[i].y) * frameH
                        totalSubjectTravel += hypot(stepDx, stepDy)
                    }
                }

                // Net real relative background motion in the locked subject's reference frame:
                //   - Camera panning with subject -> panDeltas large, lockShifts small (stabilizes hand wobble)
                //   - Camera held still while dog/runner moves -> panDeltas ~ 0, lockShifts sweeps real background!
                var bgSteps = [CGVector](repeating: .zero, count: n - 1)
                var totalRelTravel: CGFloat = 0
                for i in 0..<(n - 1) {
                    let shiftDiffX = lockShifts[i + 1].dx - lockShifts[i].dx
                    let shiftDiffY = lockShifts[i + 1].dy - lockShifts[i].dy
                    let vx = panDeltas[i].dx + shiftDiffX
                    let vy = panDeltas[i].dy + shiftDiffY
                    bgSteps[i] = CGVector(dx: vx, dy: vy)
                    totalRelTravel += hypot(vx, vy)
                }

                let gyroMag = hypot(motion.gyroPan.dx, motion.gyroPan.dy)
                let camPanFrac = totalCamPan / frameShort
                let subjTravelFrac = totalSubjectTravel / frameShort
                let relTravelFrac = totalRelTravel / frameShort
                let isPanningOrTracking = relTravelFrac > 0.014 || camPanFrac > 0.015 || subjTravelFrac > 0.012 || gyroMag > 0.22

                // 4. Build the REAL linear-light temporal stack (subject-locked when tracking/panning!)
                let ciFrames: [CIImage] = frames.map { cg in
                    let ci = CIImage(cgImage: cg)
                    let e = ci.extent
                    if abs(e.width - frameW) > 0.5 || abs(e.height - frameH) > 0.5 || e.minX != 0 || e.minY != 0 {
                        return ci
                            .transformed(by: CGAffineTransform(translationX: -e.minX, y: -e.minY))
                            .transformed(by: CGAffineTransform(scaleX: frameW / max(e.width, 1), y: frameH / max(e.height, 1)))
                    }
                    return ci
                }
                let refFrame = ciFrames[n - 1]

                // When held still with stationary subject (subway/crowd), undo tiny camera micro-jitter only
                var heldJitterCorr = [CGVector](repeating: .zero, count: n)
                if !isPanningOrTracking && !motion.flashUsed {
                    var cx: CGFloat = 0, cy: CGFloat = 0
                    let maxJitter = frameShort * 0.020
                    for i in stride(from: n - 2, through: 0, by: -1) {
                        cx += panDeltas[i].dx
                        cy += panDeltas[i].dy
                        let mag = hypot(cx, cy)
                        if mag > maxJitter && mag > 0.001 {
                            let s = maxJitter / mag
                            heldJitterCorr[i] = CGVector(dx: cx * s, dy: cy * s)
                        } else {
                            heldJitterCorr[i] = CGVector(dx: cx, dy: cy)
                        }
                    }
                }

                // Rear-curtain temporal weights (tapers naturally from trail tail to crisp rear curtain)
                let rawWeights: [Double] = (0..<n).map { i in
                    let u = Double(i) / Double(max(1, n - 1))
                    return (isPanningOrTracking || motion.flashUsed) ? (0.45 + 0.55 * pow(u, 1.25)) : 1.0
                }
                let weightSum = rawWeights.reduce(0, +)
                let normWeights = rawWeights.map { $0 / max(weightSum, 1e-6) }

                let zeroImg = CIImage(color: CIColor(red: 0, green: 0, blue: 0, alpha: 1)).cropped(to: workExtent)
                var accumSum = zeroImg
                var accumPeak = zeroImg
                var accumDiff = zeroImg

                for i in 0..<n {
                    var frame = ciFrames[i]
                    if isPanningOrTracking || motion.flashUsed {
                        // Galilean shift: lock the moving subject across all real burst frames!
                        let s = lockShifts[i]
                        if abs(s.dx) > 0.25 || abs(s.dy) > 0.25 {
                            frame = frame
                                .clampedToExtent()
                                .transformed(by: CGAffineTransform(translationX: s.dx, y: s.dy))
                                .cropped(to: workExtent)
                        }
                        // Bridge ONLY along the REAL measured relative background step (zero fake blur when still!)
                        let stepVec = i < bgSteps.count ? bgSteps[i] : (bgSteps.last ?? .zero)
                        let stepMag = hypot(stepVec.dx, stepVec.dy)
                        if stepMag >= 0.75 {
                            let subSteps = min(9.0, max(3.0, ceil(Double(stepMag) / 2.2)))
                            let pad = stepMag * 0.6 + 2.0
                            if let bridged = bridgeStepKernel?.apply(
                                extent: workExtent,
                                roiCallback: { _, rect in
                                    rect.insetBy(dx: -pad, dy: -pad).intersection(workExtent)
                                },
                                arguments: [frame.clampedToExtent(), Float(stepVec.dx), Float(stepVec.dy), Float(subSteps)]
                            )?.cropped(to: workExtent) {
                                frame = bridged
                            }
                        }
                    } else {
                        let d = heldJitterCorr[i]
                        if abs(d.dx) > 0.05 || abs(d.dy) > 0.05 {
                            frame = frame
                                .clampedToExtent()
                                .transformed(by: CGAffineTransform(translationX: d.dx, y: d.dy))
                                .cropped(to: workExtent)
                        }
                    }

                    if let nextSum = accumFrameKernel?.apply(extent: workExtent, arguments: [
                        accumSum, frame, Float(normWeights[i]),
                    ]) {
                        accumSum = nextSum
                    }

                    let u = Double(i) / Double(max(1, n - 1))
                    let peakDecay = Float(0.72 + 0.28 * u)
                    if let nextPeak = accumPeakKernel?.apply(extent: workExtent, arguments: [
                        accumPeak, frame, peakDecay,
                    ]) {
                        accumPeak = nextPeak
                    }

                    if i < n - 1, let nextDiff = accumDiffKernel?.apply(extent: workExtent, arguments: [
                        accumDiff, frame, refFrame, Float(1.0 / Double(max(1, n - 1))),
                    ]) {
                        accumDiff = nextDiff
                    }
                }

                // 5. Match temporal burst linear exposure & WB seamlessly to the crisp 12MP Hero still (for non-flash shots)
                if !motion.flashUsed {
                    let matchScale = computeLinearColorMatch(from: refFrame, to: hero)
                    if let matchedSum = colorMatchKernel?.apply(extent: workExtent, arguments: [
                        accumSum, Float(matchScale.x), Float(matchScale.y), Float(matchScale.z),
                    ]) {
                        accumSum = matchedSum
                    }
                    if let matchedPeak = colorMatchKernel?.apply(extent: workExtent, arguments: [
                        accumPeak, Float(matchScale.x), Float(matchScale.y), Float(matchScale.z),
                    ]) {
                        accumPeak = matchedPeak
                    }
                }

                let smoothRadius = max(2.0, frameShort * 0.006)
                let smoothMotion = accumDiff
                    .clampedToExtent()
                    .applyingFilter("CIGaussianBlur", parameters: ["inputRadius": smoothRadius])
                    .cropped(to: workExtent)

                // Upscale temporal maps cleanly to the full 12MP Hero extent
                let sx = extent.width / max(workExtent.width, 1)
                let sy = extent.height / max(workExtent.height, 1)
                let toHero = CGAffineTransform(scaleX: sx, y: sy)
                let fullAvg = accumSum.clampedToExtent().transformed(by: toHero).cropped(to: extent)
                let fullPeak = accumPeak.clampedToExtent().transformed(by: toHero).cropped(to: extent)
                let fullMotion = smoothMotion.clampedToExtent().transformed(by: toHero).cropped(to: extent)

                // Softly feathered full-res subject matte (keeps subject razor-sharp 12MP with organic edges!)
                let fullMask: CIImage
                let hasMask: Float
                if let rawSubjectMask {
                    let msx = extent.width / max(rawSubjectMask.extent.width, 1)
                    let msy = extent.height / max(rawSubjectMask.extent.height, 1)
                    let feather = max(1.5, shortEdge * 0.0016)
                    fullMask = rawSubjectMask
                        .transformed(by: CGAffineTransform(translationX: -rawSubjectMask.extent.minX, y: -rawSubjectMask.extent.minY))
                        .transformed(by: CGAffineTransform(scaleX: msx, y: msy))
                        .clampedToExtent()
                        .applyingFilter("CIGaussianBlur", parameters: ["inputRadius": feather])
                        .cropped(to: extent)
                    hasMask = 1.0
                } else {
                    fullMask = CIImage(color: CIColor(red: 0, green: 0, blue: 0, alpha: 1)).cropped(to: extent)
                    hasMask = 0.0
                }

                // 6. Final Physical Linear-Light Composite
                let composited: CIImage?
                let modeTag: String
                if motion.flashUsed {
                    modeTag = "rear-curtain-flash"
                    let trailBoost: Float = isPanningOrTracking ? 1.18 : 0.95
                    composited = rearCurtainFlashKernel?.apply(extent: extent, arguments: [
                        hero, fullAvg, fullPeak, fullMask, hasMask, trailBoost,
                    ])
                } else if isPanningOrTracking {
                    modeTag = "galilean-pan"
                    composited = subjectLockedPanKernel?.apply(extent: extent, arguments: [
                        hero, fullAvg, fullPeak, fullMask, hasMask,
                    ])
                } else {
                    modeTag = "held-long-exposure"
                    composited = heldLongExposureKernel?.apply(extent: extent, arguments: [
                        hero, fullAvg, fullPeak, fullMotion, fullMask, hasMask,
                    ])
                }

                defer { context.clearCaches() }
                let finalImg = composited?.cropped(to: extent) ?? hero
                let heic = encodeHEIC(finalImg, sourceURL: sourceURL)
                let ms = (ProcessInfo.processInfo.systemUptime - start) * 1000
                log.info("sport[\(modeTag, privacy: .public)] \(n) frames camPan=\(Int(camPanFrac * 1000))‰ subjMove=\(Int(subjTravelFrac * 1000))‰ rel=\(Int(relTravelFrac * 1000))‰ mask=\(Int(hasMask)) in \(Int(ms))ms")
                return heic
            }
        }
    }

    // MARK: - Salient Subject Matting & Real Backward Vision Object Tracking

    private static func extractSubjectMask(from cgImage: CGImage) -> CIImage? {
        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        var fgMask: CIImage?
        var personMask: CIImage?

        let fgReq = VNGenerateForegroundInstanceMaskRequest()
        if (try? handler.perform([fgReq])) != nil,
           let obs = fgReq.results?.first,
           !obs.allInstances.isEmpty,
           let pb = try? obs.generateScaledMaskForImage(forInstances: obs.allInstances, from: handler) {
            fgMask = CIImage(cvPixelBuffer: pb)
        }

        let personReq = VNGeneratePersonSegmentationRequest()
        personReq.qualityLevel = .accurate
        personReq.outputPixelFormat = kCVPixelFormatType_OneComponent8
        if (try? handler.perform([personReq])) != nil,
           let pb = personReq.results?.first?.pixelBuffer {
            personMask = CIImage(cvPixelBuffer: pb)
        }

        let targetExtent = CGRect(x: 0, y: 0, width: cgImage.width, height: cgImage.height)
        func normalize(_ mask: CIImage) -> CIImage {
            let sx = targetExtent.width / max(mask.extent.width, 1)
            let sy = targetExtent.height / max(mask.extent.height, 1)
            return mask
                .transformed(by: CGAffineTransform(translationX: -mask.extent.minX, y: -mask.extent.minY))
                .transformed(by: CGAffineTransform(scaleX: sx, y: sy))
                .cropped(to: targetExtent)
        }

        if let fg = fgMask.map(normalize), let person = personMask.map(normalize) {
            return unionMaskKernel?.apply(extent: targetExtent, arguments: [fg, person]) ?? fg
        }
        return fgMask.map(normalize) ?? personMask.map(normalize)
    }

    /// Computes normalized Vision bounding box [0, 1] (origin bottom-left) of the salient subject mask.
    private static func computeMaskBoundingBox(_ mask: CIImage) -> CGRect? {
        let small = Look.fit(mask, 96)
        let b = small.extent.integral
        let w = Int(b.width), h = Int(b.height)
        guard w > 4, h > 4 else { return nil }
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        context.render(small, toBitmap: &rgba, rowBytes: w * 4, bounds: b,
                       format: .RGBA8, colorSpace: Look.outputSpace)
        var minX = w, maxX = -1, minY = h, maxY = -1
        var count = 0
        for row in 0..<h {
            for col in 0..<w {
                if rgba[(row * w + col) * 4] > 96 {
                    if col < minX { minX = col }
                    if col > maxX { maxX = col }
                    if row < minY { minY = row }
                    if row > maxY { maxY = row }
                    count += 1
                }
            }
        }
        guard count > 16, maxX > minX, maxY > minY else { return nil }
        // CIContext.render bitmap row 0 is top of image; Vision normalized coordinates have y=0 at bottom!
        let nx = Double(minX) / Double(w)
        let nw = Double(maxX - minX + 1) / Double(w)
        let nyBottom = 1.0 - Double(maxY + 1) / Double(h)
        let nh = Double(maxY - minY + 1) / Double(h)
        guard nw > 0.03, nh > 0.03, nw < 0.94 || nh < 0.94 else { return nil }
        return CGRect(x: nx, y: nyBottom, width: nw, height: nh)
    }

    /// Tracks the subject backward from `frames[N-1]` down to `frames[0]` using Vision's real `VNTrackObjectRequest`,
    /// returning normalized `(cx, cy)` centers in Core Image coordinates (origin bottom-left).
    private static func trackSubjectBackward(frames: [CGImage], initialBoxNorm: CGRect) -> [CGPoint] {
        let n = frames.count
        let startCenter = CGPoint(x: initialBoxNorm.midX, y: initialBoxNorm.midY)
        var centers = [CGPoint](repeating: startCenter, count: n)
        guard n >= 2 else { return centers }

        let seqHandler = VNSequenceRequestHandler()
        var currentObs = VNDetectedObjectObservation(boundingBox: initialBoxNorm)
        for i in stride(from: n - 2, through: 0, by: -1) {
            let req = VNTrackObjectRequest(detectedObjectObservation: currentObs)
            req.trackingLevel = .accurate
            if (try? seqHandler.perform([req], on: frames[i])) != nil,
               let next = req.results?.first as? VNDetectedObjectObservation,
               next.confidence > 0.25 {
                currentObs = next
                centers[i] = CGPoint(x: next.boundingBox.midX, y: next.boundingBox.midY)
            } else {
                // Smoothly carry last valid position if subject momentarily leaves view
                centers[i] = centers[i + 1]
            }
        }
        return centers
    }

    // MARK: - Real Optical Measurements (Inter-Frame Registration & Linear WB Match)

    private static func measureTranslation(from a: CGImage, to b: CGImage) -> CGVector {
        let req = VNTranslationalImageRegistrationRequest(targetedCGImage: b, options: [:])
        let handler = VNImageRequestHandler(cgImage: a, options: [:])
        guard (try? handler.perform([req])) != nil,
              let obs = req.results?.first as? VNImageTranslationAlignmentObservation else {
            return .zero
        }
        return CGVector(dx: obs.alignmentTransform.tx, dy: obs.alignmentTransform.ty)
    }

    private static func computeLinearColorMatch(from videoRef: CIImage, to hero: CIImage) -> SIMD3<Double> {
        func meanRGB(_ img: CIImage) -> SIMD3<Double> {
            let small = Look.fit(img, 64)
            let b = small.extent.integral
            let w = Int(b.width), h = Int(b.height)
            guard w > 0, h > 0 else { return SIMD3(0.18, 0.18, 0.18) }
            var rgba = [Float](repeating: 0, count: w * h * 4)
            context.render(small, toBitmap: &rgba, rowBytes: w * 16, bounds: b,
                           format: .RGBAf, colorSpace: Look.workingSpace)
            var sr = 0.0, sg = 0.0, sb = 0.0
            let n = Double(w * h)
            for i in 0..<(w * h) {
                sr += max(0.0, Double(rgba[i * 4]))
                sg += max(0.0, Double(rgba[i * 4 + 1]))
                sb += max(0.0, Double(rgba[i * 4 + 2]))
            }
            return SIMD3(max(sr / n, 1e-4), max(sg / n, 1e-4), max(sb / n, 1e-4))
        }
        let mV = meanRGB(videoRef)
        let mH = meanRGB(hero)
        return SIMD3(
            min(2.2, max(0.45, mH.x / mV.x)),
            min(2.2, max(0.45, mH.y / mV.y)),
            min(2.2, max(0.45, mH.z / mV.z))
        )
    }

    // MARK: - Optically Clean Hero Decode (Preserves Crisp Action Without Smartphone Over-Sharpening)

    private static func decodeHero(_ url: URL, crop: Double, exposure: Double) -> CIImage? {
        let type = UTType(filenameExtension: url.pathExtension)
        guard url.pathExtension.lowercased() == "raw" || type?.conforms(to: .rawImage) == true else {
            return Look.developBase(url, crop: crop, exposure: exposure, maxSide: nil)
        }
        guard crop.isFinite, crop >= 1, exposure.isFinite, abs(exposure) < 8,
              let raw = CIRAWFilter(imageURL: url) else { return nil }
        raw.extendedDynamicRangeAmount = 0
        raw.exposure = Float(exposure)
        if raw.isSharpnessSupported { raw.sharpnessAmount = 0.20 }
        if raw.isDetailSupported { raw.detailAmount = 0.15 }
        guard let img = raw.outputImage else { return nil }
        guard crop > 1.001 else { return img }
        let e = img.extent
        let w = (e.width / crop).rounded(), h = (e.height / crop).rounded()
        let x = (e.midX - w / 2).rounded(), y = (e.midY - h / 2).rounded()
        return img.cropped(to: CGRect(x: x, y: y, width: w, height: h))
            .transformed(by: CGAffineTransform(translationX: -x, y: -y))
    }

    // MARK: - Lossless-Quality Display P3 HEIC Encoding (Preserves EXIF & GPS)

    private static func encodeHEIC(_ image: CIImage, sourceURL: URL) -> Data? {
        var props: [String: Any] = [:]
        if let src = CGImageSourceCreateWithURL(sourceURL as CFURL, nil),
           let orig = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any] {
            if var exif = orig[kCGImagePropertyExifDictionary as String] as? [String: Any] {
                exif[kCGImagePropertyExifPixelXDimension as String] = nil
                exif[kCGImagePropertyExifPixelYDimension as String] = nil
                exif[kCGImagePropertyExifColorSpace as String] = nil
                props[kCGImagePropertyExifDictionary as String] = exif
            }
            if let tiff = orig[kCGImagePropertyTIFFDictionary as String] as? [String: Any] {
                var cleanTiff: [String: Any] = [:]
                for k in [kCGImagePropertyTIFFMake, kCGImagePropertyTIFFModel, kCGImagePropertyTIFFDateTime] {
                    cleanTiff[k as String] = tiff[k as String]
                }
                props[kCGImagePropertyTIFFDictionary as String] = cleanTiff
            }
            if let gps = orig[kCGImagePropertyGPSDictionary as String] {
                props[kCGImagePropertyGPSDictionary as String] = gps
            }
        }
        let tagged = image.settingProperties(props)
        let qualityKey = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)
        return context.heifRepresentation(
            of: tagged,
            format: .RGBA8,
            colorSpace: Look.outputSpace,
            options: [qualityKey: 0.96]
        )
    }
}
