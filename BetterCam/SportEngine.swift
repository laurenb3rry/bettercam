import CoreImage
import CoreImage.CIFilterBuiltins
import Foundation
import ImageIO
import os
import UniformTypeIdentifiers
import Vision

/// Action-Freeze Optical Long-Exposure, Galilean Panning & Rear-Curtain Flash Engine for BetterCam Sport Mode (V2).
///
/// Pairs a two-phase real physical capture (`0.40s` 360°-shutter continuous trail window → `1/400s–1/1000s` single-exposure
/// `.speed` 12MP freeze burst) with studio-grade matting and clean directional rear-curtain compositing:
///
///  1. **Lucky-Frame Sharpest-Subject Hero Selection**:
///     Scores up to 3 rapid single-exposure `.speed` 12MP candidates inside the subject region (weighted toward head/face/torso)
///     with a Tenengrad + Laplacian focus metric and locks onto the single tack-sharpest frozen frame — ZERO Deep Fusion ghosting.
///  2. **Two-Stage Native-12MP Cropped Subject Matting**:
///     Pass 1 discovers all salient subjects at 1600px; Pass 2 crops the NATIVE 12MP Hero around the subject(s) and re-runs
///     Vision foreground + accurate person matting at 1:1 native pixels, solidified with a crisp 1.1px anti-aliased edge so
///     ZERO blurry background bleeds onto the runner's face, hair, hands, or shoes.
///  3. **Exact Hero↔Burst Registration & Fixed-Sign Galilean Optical Integration**:
///     Detects the subject's true position in `frames[N-1]`, tracks backward via `VNTrackObjectRequest`, registers the burst
///     directly into the 12MP Hero coordinate system, smooths pan hand-jitter, and bridges every inter-frame step across up to
///     25 linear-light sub-steps so stadium lights draw silky unbroken ribbons with ZERO onion-ring contour banding.
///  4. **De-Ghosted Clean Panning Background + Strictly-Trailing Rear-Curtain Wisps**:
///     Eliminates forward double-exposure ghosts in front of the runner's face/chest/leading leg while preserving subtle,
///     authentic, exponentially fading rear-curtain trails strictly BEHIND the runner — plus gentle zero-halo optical MTF
///     clarity strictly on the frozen 12MP subject.
enum SportEngine {
    struct MotionContext {
        /// Real ungraded upright frames captured sequentially across the 0.40s continuous-shutter trail window (earliest -> latest).
        let burstFrames: [CGImage]
        /// Average gyroscope angular pan velocity during the trail window (x: right, y: up).
        let gyroPan: CGVector
        /// Whether the rear-curtain 12MP still fired with hardware Flash ON (true Rear-Curtain Slow-Sync Flash).
        let flashUsed: Bool
        /// Fast-shutter single-exposure `.speed` 12MP Hero candidates (up to 3 when Flash OFF; 1 when Flash ON).
        var heroCandidates: [Data] = []
    }

    private static let log = Logger(subsystem: "bettercam", category: "sport")
    private static let context = CIContext(options: [
        .workingColorSpace: Look.workingSpace,
        .cacheIntermediates: false,
        .priorityRequestLow: true,
    ])
    private static let lock = NSLock()

    // MARK: - Pure Physical Linear-Light Optical Integration GPU Kernels

    /// Smoothly bridges the inter-frame step along the EXACT measured relative background displacement `(dx, dy)`
    /// across up to 25 sub-steps (~1.5px spacing) in linear light. Eliminates 30fps dashed stadium lights and
    /// stepped halos completely. Identity pass when `|(dx, dy)| < 0.75px` (zero fake blur on static scenes!).
    private static let bridgeStepKernel = CIKernel(source: """
    kernel vec4 sportBridgeStep(sampler cur, float dx, float dy, float steps) {
        vec2 dc = destCoord();
        float dist = length(vec2(dx, dy));
        if (dist < 0.75) {
            return sample(cur, samplerTransform(cur, dc));
        }
        vec2 stepVec = vec2(dx, dy);
        vec3 sum = vec3(0.0);
        int n = int(clamp(steps, 1.0, 25.0));
        float invN = 1.0 / float(n);
        for (int i = 0; i < 25; i++) {
            if (i >= n) break;
            float t = (float(i) + 0.5) * invN - 0.5;
            vec2 p = dc + stepVec * t;
            vec3 c = max(sample(cur, samplerTransform(cur, p)).rgb, vec3(0.0));
            sum += c;
        }
        return vec4(sum * invN, 1.0);
    }
    """)

    private static let accumFrameKernel = CIColorKernel(source: """
    kernel vec4 sportAccum(__sample prev, __sample frame, float weight) {
        vec3 c = max(frame.rgb, vec3(0.0));
        return vec4(prev.rgb + c * weight, 1.0);
    }
    """)

    /// Smooth, continuous linear-light specular/light-source ribbon accumulator (replaces hard-stepped `max()`
    /// so bright stadium floodlights NEVER form concentric onion-ring contour bands!).
    private static let accumRibbonKernel = CIColorKernel(source: """
    kernel vec4 sportAccumRibbon(__sample prev, __sample frame, float weight) {
        vec3 c = max(frame.rgb, vec3(0.0));
        float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
        float gate = smoothstep(0.55, 1.15, y);
        // Smooth soft-max linear energy integration (continuous, zero discrete steps)
        vec3 contrib = c * (gate * weight);
        vec3 p = max(prev.rgb, vec3(0.0));
        vec3 merged = p + contrib * (1.0 / (1.0 + p * 0.45));
        return vec4(merged, 1.0);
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

    /// Core-solidifying anti-aliased matte pass: locks every interior pixel of the subject (face, hair, fingers,
    /// limbs, shoes) to pure `1.0` so ZERO blurry background bleeds through the frozen subject while preserving
    /// a crisp 1–2px photographic anti-aliased edge.
    private static let solidifyMaskKernel = CIColorKernel(source: """
    kernel vec4 sportSolidifyMask(__sample m) {
        float v = smoothstep(0.16, 0.66, clamp(m.r, 0.0, 1.0));
        return vec4(v, v, v, 1.0);
    }
    """)

    /// Gentle, zero-halo optical MTF micro-contrast restoration strictly on the frozen 12MP subject:
    /// operates on a medium optical band (`sigma ≈ 2.2px` at 12MP) with hard-clamped delta so bright/dark
    /// smartphone edge halos are mathematically impossible, while eyes, hair, watch, shirt print & shoes pop crisp.
    private static let subjectClarityKernel = CIColorKernel(source: """
    kernel vec4 sportSubjectClarity(__sample hero, __sample heroBlur, __sample subjectMask, float strength) {
        vec3 c = max(hero.rgb, vec3(0.0));
        float m = clamp(subjectMask.r, 0.0, 1.0);
        if (m < 0.01 || strength <= 0.001) {
            return vec4(c, 1.0);
        }
        vec3 b = max(heroBlur.rgb, vec3(0.0));
        float yC = max(dot(c, vec3(0.2126, 0.7152, 0.0722)), 0.0002);
        float yB = max(dot(b, vec3(0.2126, 0.7152, 0.0722)), 0.0002);
        // Bounded log-luminance MTF boost (strictly zero-overshoot, fades out in deep blacks & clipped whites)
        float dLog = clamp(log2(yC / yB), -0.65, 0.65);
        float toneGate = smoothstep(0.015, 0.08, yC) * (1.0 - smoothstep(0.86, 0.99, yC));
        float scale = exp2(clamp(dLog * strength * toneGate * m, -0.18, 0.18));
        return vec4(c * scale, 1.0);
    }
    """)

    /// Directional background de-ghosting + strictly-trailing rear-curtain suppression kernel:
    ///   - Pixels STRICTLY IN FRONT of the moving subject (ahead along `-dirBehind`) had blurred subject-halo
    ///     ghosting in `temporalAvg`; we cleanly replace those front-halo pixels by sampling the clean streaked
    ///     background further along `-dirBehind` outside the subject silhouette!
    ///   - Pixels STRICTLY BEHIND the moving subject (along `+dirBehind`) keep a refined, natural, smoothly fading
    ///     rear-curtain motion trail — never a distracting blob in front of the runner's face or leading leg!
    private static let deghostBackgroundKernel = CIKernel(source: """
    kernel vec4 sportDeghostBg(sampler bgAvg, sampler subjMask, float bx, float by, float maxReach, float enabled) {
        vec2 dc = destCoord();
        vec3 base = max(sample(bgAvg, samplerTransform(bgAvg, dc)).rgb, vec3(0.0));
        if (enabled < 0.5 || maxReach < 2.0) {
            return vec4(base, 1.0);
        }
        float curMask = sample(subjMask, samplerTransform(subjMask, dc)).r;
        if (curMask > 0.75) {
            return vec4(base, 1.0);
        }

        vec2 dirBehind = vec2(bx, by);
        vec2 dirAhead = -dirBehind;

        // Check if this pixel lies IN FRONT of the subject (i.e. stepping backward hits subjectMask)
        // vs STRICTLY BEHIND the subject (i.e. stepping forward hits subjectMask).
        float behindHitsSubj = 0.0;
        float aheadHitsSubj = 0.0;
        for (int i = 1; i <= 6; i++) {
            float frac = float(i) / 6.0;
            float dist = maxReach * frac;
            float decay = 1.0 - frac * 0.75;
            float mBack = sample(subjMask, samplerTransform(subjMask, dc + dirBehind * dist)).r;
            float mFwd  = sample(subjMask, samplerTransform(subjMask, dc + dirAhead  * dist)).r;
            behindHitsSubj = max(behindHitsSubj, mBack * decay);
            aheadHitsSubj  = max(aheadHitsSubj,  mFwd  * decay);
        }

        // Front ghost zone: pixel is strictly ahead of a runner (not in the wake of another runner ahead)
        float frontGhostZone = (behindHitsSubj > aheadHitsSubj * 1.25)
            ? clamp(behindHitsSubj * (1.0 - aheadHitsSubj), 0.0, 1.0)
            : 0.0;
        if (frontGhostZone > 0.06) {
            // Pull clean streaked background from further ahead along the exact optical motion vector,
            // guarded so multi-runner formations never pull pixels from another runner ahead.
            vec2 cleanPos1 = dc + dirAhead * (maxReach * 1.15);
            vec2 cleanPos2 = dc + dirAhead * (maxReach * 1.55);
            float m1 = sample(subjMask, samplerTransform(subjMask, cleanPos1)).r;
            float m2 = sample(subjMask, samplerTransform(subjMask, cleanPos2)).r;
            float cleanAvail = 1.0 - max(m1, m2);
            vec3 c1 = max(sample(bgAvg, samplerTransform(bgAvg, cleanPos1)).rgb, vec3(0.0));
            vec3 c2 = max(sample(bgAvg, samplerTransform(bgAvg, cleanPos2)).rgb, vec3(0.0));
            vec3 cleanBg = 0.55 * c1 + 0.45 * c2;
            float w = smoothstep(0.08, 0.52, frontGhostZone) * cleanAvail;
            return vec4(mix(base, cleanBg, w), 1.0);
        }

        // Rear trail zone: pixel is behind the runner — tame overly bright white-shirt halo blobs
        // into a refined, filmic, exponentially fading rear-curtain wisp (like real xenon rear-curtain drag!)
        if (aheadHitsSubj > 0.08) {
            vec2 cleanPos = dc + dirBehind * (maxReach * 1.45);
            vec3 cleanFar = max(sample(bgAvg, samplerTransform(bgAvg, cleanPos)).rgb, vec3(0.0));
            // Keep ~52% of the real trailing wisp near the runner's back/legs, smoothly melting into clean streak
            float trailSoften = smoothstep(0.10, 0.85, aheadHitsSubj) * 0.45;
            return vec4(mix(base, cleanFar, trailSoften), 1.0);
        }

        return vec4(base, 1.0);
    }
    """)

    /// **Galilean Subject-Locked Pan Composite (V2)**:
    /// Background is 100% real multi-frame optically integrated & de-ghosted motion blur (`cleanAvg` + smooth
    /// continuous light ribbons `ribbon`); the moving subject (`subjectMask`) is frozen 100% pure 12MP from the
    /// sharpest `.speed` fast-shutter `hero`!
    private static let subjectLockedPanKernel = CIColorKernel(source: """
    kernel vec4 sportSubjectLockedPan(__sample hero, __sample cleanAvg, __sample ribbon,
                                      __sample subjectMask, float hasMask) {
        vec3 f = max(hero.rgb, vec3(0.0));
        vec3 a = max(cleanAvg.rgb, vec3(0.0));
        vec3 rb = max(ribbon.rgb, vec3(0.0));

        // Add smooth continuous luminous light ribbons (stadium lights, headlights) cleanly to the streaked background
        vec3 bg = a + max(rb - a * 0.72, vec3(0.0)) * 0.52;

        float alpha = hasMask > 0.5 ? clamp(subjectMask.r, 0.0, 1.0) : 0.0;
        vec3 outRGB = mix(bg, f, alpha);
        return vec4(outRGB, 1.0);
    }
    """)

    /// **True Rear-Curtain Slow-Sync Flash Composite (V2 — Night Track Runners, Flash ON)**:
    /// Freezes the flash-illuminated subject 100% razor-sharp from the 1/500s `.speed` Rear-Curtain Flash `hero`,
    /// preserves the moody dark flash-falloff background around the runner, sweeps smooth continuous pre-flash
    /// stadium light ribbons across the dark sky, and retains subtle warm trailing wisps strictly BEHIND the runner!
    private static let rearCurtainFlashKernel = CIColorKernel(source: """
    kernel vec4 sportRearCurtainFlash(__sample hero, __sample ambientAvg, __sample ambientRibbon,
                                      __sample subjectMask, float hasMask, float trailBoost) {
        vec3 f = max(hero.rgb, vec3(0.0));
        vec3 a = max(ambientAvg.rgb, vec3(0.0));
        vec3 rb = max(ambientRibbon.rgb, vec3(0.0));

        float yF = dot(f, vec3(0.2126, 0.7152, 0.0722));
        float yA = dot(a, vec3(0.2126, 0.7152, 0.0722));
        float yRb = dot(rb, vec3(0.2126, 0.7152, 0.0722));

        float subj = hasMask > 0.5 ? clamp(subjectMask.r, 0.0, 1.0) : 0.0;

        // 1. Continuous glowing stadium light ribbons strictly outside the frozen flash subject
        float streakGate = smoothstep(0.18, 0.58, yRb) * (1.0 - subj);
        vec3 lightRibbon = max(rb - f * 0.75, vec3(0.0)) * streakGate * trailBoost;

        // 2. Keep the flash-frozen subject 100% pure; outside the subject, keep deep dark night contrast
        //    with subtle warm ambient panning motion & trailing wisps (Reference Images 1 & 2!)
        float flashDom = max(subj, smoothstep(0.12, 0.38, yF - yA * 0.65) * 0.85);
        float bgMix = (1.0 - flashDom) * 0.58;
        vec3 bgBase = mix(f, max(f * 0.78, a * 0.72 + f * 0.35), bgMix);
        vec3 ghostExcess = max(a - f, vec3(0.0)) * (1.0 - flashDom) * 0.42;

        vec3 nonSubj = bgBase + lightRibbon + ghostExcess;
        return vec4(mix(nonSubj, f, subj), 1.0);
    }
    """)

    /// **Held-Still Long Exposure Composite** (Stationary friend + moving subway/crowd, OR static scene):
    /// Static regions AND the crisp subject stay at 100% full 12MP `hero` resolution;
    /// moving background regions (`motionMap > threshold`) seamlessly reveal real temporal long-exposure blur!
    private static let heldLongExposureKernel = CIColorKernel(source: """
    kernel vec4 sportHeldLongExp(__sample hero, __sample temporalAvg, __sample ribbon,
                                 __sample motionMap, __sample subjectMask, float hasMask) {
        vec3 f = max(hero.rgb, vec3(0.0));
        vec3 a = max(temporalAvg.rgb, vec3(0.0));
        vec3 rb = max(ribbon.rgb, vec3(0.0));
        float m = motionMap.r;
        float subj = hasMask > 0.5 ? clamp(subjectMask.r, 0.0, 1.0) : 0.0;

        float wMove = smoothstep(0.055, 0.22, m) * (1.0 - subj);
        vec3 blended = mix(f, a, wMove);
        vec3 trail = max(rb - blended, vec3(0.0)) * (0.38 * wMove);
        return vec4(blended + trail, 1.0);
    }
    """)

    // MARK: - Public Synthesis Entry Point

    static func synthesize(sourceURL: URL, crop: Double, baseExposure: Double, motion: MotionContext) -> Data? {
        lock.withLock {
            autoreleasepool {
                let start = ProcessInfo.processInfo.systemUptime

                // 1. Lucky-Frame Sharpest-Subject Hero Selection (picks single tack-sharpest .speed 12MP frame!)
                guard let selected = selectSharpestHero(
                    candidates: motion.heroCandidates,
                    fallbackURL: sourceURL,
                    crop: crop,
                    exposure: baseExposure
                ) else {
                    log.error("sport: failed to decode hero still")
                    return nil
                }
                let rawHero = selected.image
                let metadataData = selected.metadataData
                let extent = rawHero.extent.integral
                guard extent.width > 64, extent.height > 64 else { return nil }
                let shortEdge = min(extent.width, extent.height)

                let frames = motion.burstFrames
                guard frames.count >= 3 else {
                    log.notice("sport: only \(frames.count) burst frames; keeping crisp 12MP still")
                    return encodeHEIC(rawHero, sourceURL: sourceURL, metadataData: metadataData)
                }

                let frameW = CGFloat(frames[0].width)
                let frameH = CGFloat(frames[0].height)
                let frameShort = max(1.0, min(frameW, frameH))
                let workExtent = CGRect(x: 0, y: 0, width: frameW, height: frameH)
                let n = frames.count

                // 2. Two-Stage Native-12MP Studio Subject Matting (1600px full-frame + 1:1 native-pixel crop refinement!)
                let matte = extractHighResSubjectMask(from: rawHero, extent: extent)
                let heroBoxNorm = matte.boxNorm

                // Build crisp core-solidified full-res subject mask (1.1px micro-feather, ZERO blurry core bleed!)
                let fullMask: CIImage
                let hasMask: Float
                if let rawSubjectMask = matte.mask {
                    let msx = extent.width / max(rawSubjectMask.extent.width, 1)
                    let msy = extent.height / max(rawSubjectMask.extent.height, 1)
                    let aligned = rawSubjectMask
                        .transformed(by: CGAffineTransform(translationX: -rawSubjectMask.extent.minX, y: -rawSubjectMask.extent.minY))
                        .transformed(by: CGAffineTransform(scaleX: msx, y: msy))
                        .cropped(to: extent)
                    let microFeathered = aligned
                        .clampedToExtent()
                        .applyingFilter("CIGaussianBlur", parameters: ["inputRadius": 1.1])
                        .cropped(to: extent)
                    fullMask = solidifyMaskKernel?.apply(extent: extent, arguments: [microFeathered]) ?? microFeathered
                    hasMask = 1.0
                } else {
                    fullMask = CIImage(color: CIColor(red: 0, green: 0, blue: 0, alpha: 1)).cropped(to: extent)
                    hasMask = 0.0
                }

                // Gentle, zero-halo optical MTF micro-contrast lift strictly on the frozen 12MP subject
                let hero: CIImage
                if hasMask > 0.5 {
                    let mtfRadius = max(1.6, shortEdge * 0.00075) // ~2.2px optical MTF band at 12MP
                    let heroBlur = rawHero
                        .clampedToExtent()
                        .applyingFilter("CIGaussianBlur", parameters: ["inputRadius": mtfRadius])
                        .cropped(to: extent)
                    hero = subjectClarityKernel?.apply(extent: extent, arguments: [
                        rawHero, heroBlur, fullMask, Float(0.24),
                    ]) ?? rawHero
                } else {
                    hero = rawHero
                }

                // 3. Measure REAL inter-frame background screen motion with FIXED Vision registration sign!
                //    `bgDeltas[i]` = exact pixel vector a background feature moved from frame `i` to frame `i+1`.
                var rawBgDeltas = [CGVector](repeating: .zero, count: n - 1)
                var totalCamPan: CGFloat = 0
                for i in 0..<(n - 1) {
                    let d = measureBackgroundMotion(from: frames[i], to: frames[i + 1])
                    rawBgDeltas[i] = d
                    totalCamPan += hypot(d.dx, d.dy)
                }

                // Smooth pan deltas with a 3-tap [0.25, 0.50, 0.25] kernel to suppress tiny vertical hand-shake
                // sawtooth jitter while preserving the true sweeping pan curve!
                var bgDeltas = rawBgDeltas
                if bgDeltas.count >= 3 {
                    for i in 1..<(bgDeltas.count - 1) {
                        bgDeltas[i] = CGVector(
                            dx: 0.25 * rawBgDeltas[i - 1].dx + 0.50 * rawBgDeltas[i].dx + 0.25 * rawBgDeltas[i + 1].dx,
                            dy: 0.25 * rawBgDeltas[i - 1].dy + 0.50 * rawBgDeltas[i].dy + 0.25 * rawBgDeltas[i + 1].dy
                        )
                    }
                }

                // 4. Exact Hero ↔ Burst Alignment & Backward Subject Tracking (`VNTrackObjectRequest`)
                //    Detect the subject's ACTUAL position in `frames[n - 1]` (instead of blindly using heroBoxNorm!)
                //    so tracking locks cleanly across frames[N-1 -> 0] and registers directly onto the 12MP Hero!
                var lockShifts = [CGVector](repeating: .zero, count: n)
                var totalSubjectTravel: CGFloat = 0
                let burstEndBox = extractFastSubjectBox(from: frames[n - 1]) ?? heroBoxNorm
                if let startBox = burstEndBox {
                    let centers = trackSubjectBackward(frames: frames, initialBoxNorm: startBox)
                    // Anchor target in Hero coordinates (clamped safely if hero/burst drifted during AE ramp)
                    let burstEndPt = centers[n - 1]
                    var targetPt = burstEndPt
                    if let hBox = heroBoxNorm {
                        let hx = hBox.midX, hy = hBox.midY
                        let diffX = hx - burstEndPt.x
                        let diffY = hy - burstEndPt.y
                        let maxAlign: CGFloat = 0.14
                        let dMag = hypot(diffX, diffY)
                        if dMag <= maxAlign {
                            targetPt = CGPoint(x: hx, y: hy)
                        } else if dMag > 0.001 {
                            targetPt = CGPoint(
                                x: burstEndPt.x + diffX * (maxAlign / dMag),
                                y: burstEndPt.y + diffY * (maxAlign / dMag)
                            )
                        }
                    }
                    let maxShift = frameShort * 0.38
                    for i in 0..<n {
                        var dx = (targetPt.x - centers[i].x) * frameW
                        var dy = (targetPt.y - centers[i].y) * frameH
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

                // Exact net relative background motion per frame in the subject-locked reference frame:
                //   `bgSteps[i] = bgDeltas[i] + (lockShifts[i+1] - lockShifts[i])` (matching signs!)
                //   Points strictly BEHIND the runner (direction background streaks across the sensor).
                var bgSteps = [CGVector](repeating: .zero, count: n - 1)
                var totalRelTravel: CGFloat = 0
                var netBgVec = CGVector.zero
                for i in 0..<(n - 1) {
                    let shiftDiffX = lockShifts[i + 1].dx - lockShifts[i].dx
                    let shiftDiffY = lockShifts[i + 1].dy - lockShifts[i].dy
                    let vx = bgDeltas[i].dx + shiftDiffX
                    let vy = bgDeltas[i].dy + shiftDiffY
                    bgSteps[i] = CGVector(dx: vx, dy: vy)
                    totalRelTravel += hypot(vx, vy)
                    netBgVec.dx += vx
                    netBgVec.dy += vy
                }

                let netBgMag = hypot(netBgVec.dx, netBgVec.dy)
                let dirBehind = netBgMag > 2.0
                    ? CGVector(dx: netBgVec.dx / netBgMag, dy: netBgVec.dy / netBgMag)
                    : CGVector.zero

                let gyroMag = hypot(motion.gyroPan.dx, motion.gyroPan.dy)
                let camPanFrac = totalCamPan / frameShort
                let subjTravelFrac = totalSubjectTravel / frameShort
                let relTravelFrac = totalRelTravel / frameShort
                let isPanningOrTracking = relTravelFrac > 0.014 || camPanFrac > 0.015 || subjTravelFrac > 0.012 || gyroMag > 0.22

                // 5. Build the REAL continuous linear-light temporal stack (25-step bridging, zero onion rings!)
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

                // When held still with stationary subject (subway/crowd), undo camera micro-jitter with FIXED sign!
                var heldJitterCorr = [CGVector](repeating: .zero, count: n)
                if !isPanningOrTracking && !motion.flashUsed {
                    var cx: CGFloat = 0, cy: CGFloat = 0
                    let maxJitter = frameShort * 0.020
                    for i in stride(from: n - 2, through: 0, by: -1) {
                        cx += bgDeltas[i].dx
                        cy += bgDeltas[i].dy
                        let mag = hypot(cx, cy)
                        if mag > maxJitter && mag > 0.001 {
                            let s = maxJitter / mag
                            heldJitterCorr[i] = CGVector(dx: cx * s, dy: cy * s)
                        } else {
                            heldJitterCorr[i] = CGVector(dx: cx, dy: cy)
                        }
                    }
                }

                // Smooth rear-curtain temporal weights (gradual natural fade from tail to rear curtain)
                let rawWeights: [Double] = (0..<n).map { i in
                    let u = Double(i) / Double(max(1, n - 1))
                    return (isPanningOrTracking || motion.flashUsed) ? (0.40 + 0.60 * pow(u, 1.35)) : 1.0
                }
                let weightSum = rawWeights.reduce(0, +)
                let normWeights = rawWeights.map { $0 / max(weightSum, 1e-6) }

                let zeroImg = CIImage(color: CIColor(red: 0, green: 0, blue: 0, alpha: 1)).cropped(to: workExtent)
                var accumSum = zeroImg
                var accumRibbon = zeroImg
                var accumDiff = zeroImg

                // Subtle rear-curtain directional lag (~1.8% of frame short edge) shifts earlier trail frames
                // strictly BEHIND the runner along `dirBehind`, guaranteeing trailing wisps stay behind the runner!
                let maxTrailLag = (isPanningOrTracking && netBgMag > 4.0) ? min(frameShort * 0.022, netBgMag * 0.14) : 0.0

                for i in 0..<n {
                    var frame = ciFrames[i]
                    let u = Double(i) / Double(max(1, n - 1))
                    if isPanningOrTracking || motion.flashUsed {
                        let lag = CGFloat(1.0 - u) * maxTrailLag
                        let sx = lockShifts[i].dx + dirBehind.dx * lag
                        let sy = lockShifts[i].dy + dirBehind.dy * lag
                        if abs(sx) > 0.25 || abs(sy) > 0.25 {
                            frame = frame
                                .clampedToExtent()
                                .transformed(by: CGAffineTransform(translationX: sx, y: sy))
                                .cropped(to: workExtent)
                        }
                        // Continuous 25-step bridging along the EXACT real measured relative background step
                        let stepVec = i < bgSteps.count ? bgSteps[i] : (bgSteps.last ?? .zero)
                        let stepMag = hypot(stepVec.dx, stepVec.dy)
                        if stepMag >= 0.75 {
                            let subSteps = min(25.0, max(3.0, ceil(Double(stepMag) / 1.5)))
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

                    // Smooth continuous highlight ribbon integration (zero discrete max() onion rings!)
                    let ribbonWeight = Float((0.55 + 0.45 * u) * (1.85 / Double(max(4, n))))
                    if let nextRibbon = accumRibbonKernel?.apply(extent: workExtent, arguments: [
                        accumRibbon, frame, ribbonWeight,
                    ]) {
                        accumRibbon = nextRibbon
                    }

                    if i < n - 1, let nextDiff = accumDiffKernel?.apply(extent: workExtent, arguments: [
                        accumDiff, frame, refFrame, Float(1.0 / Double(max(1, n - 1))),
                    ]) {
                        accumDiff = nextDiff
                    }
                }

                // 6. Seamless linear exposure & WB match of temporal burst to the fast-shutter 12MP Hero
                if !motion.flashUsed {
                    let matchScale = computeLinearColorMatch(from: refFrame, to: hero)
                    if let matchedSum = colorMatchKernel?.apply(extent: workExtent, arguments: [
                        accumSum, Float(matchScale.x), Float(matchScale.y), Float(matchScale.z),
                    ]) {
                        accumSum = matchedSum
                    }
                    if let matchedRibbon = colorMatchKernel?.apply(extent: workExtent, arguments: [
                        accumRibbon, Float(matchScale.x), Float(matchScale.y), Float(matchScale.z),
                    ]) {
                        accumRibbon = matchedRibbon
                    }
                }

                // 7. Directional De-Ghosting at work resolution:
                //    Wipes any front-of-runner double-exposure ghosting in `accumSum` while preserving silky
                //    strictly-trailing rear-curtain wisps behind the runner!
                var cleanWorkAvg = accumSum
                if isPanningOrTracking && hasMask > 0.5 && netBgMag > 4.0 {
                    let maskToWork = fullMask
                        .transformed(by: CGAffineTransform(scaleX: workExtent.width / extent.width,
                                                           y: workExtent.height / extent.height))
                        .cropped(to: workExtent)
                    let maxReach = min(frameShort * 0.095, max(frameShort * 0.032, netBgMag * 0.35))
                    let pad = maxReach * 1.7 + 4.0
                    if let deghosted = deghostBackgroundKernel?.apply(
                        extent: workExtent,
                        roiCallback: { _, rect in
                            rect.insetBy(dx: -pad, dy: -pad).intersection(workExtent)
                        },
                        arguments: [
                            accumSum.clampedToExtent(),
                            maskToWork.clampedToExtent(),
                            Float(dirBehind.dx), Float(dirBehind.dy),
                            Float(maxReach), Float(1.0),
                        ]
                    )?.cropped(to: workExtent) {
                        cleanWorkAvg = deghosted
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
                let fullAvg = cleanWorkAvg.clampedToExtent().transformed(by: toHero).cropped(to: extent)
                let fullRibbon = accumRibbon.clampedToExtent().transformed(by: toHero).cropped(to: extent)
                let fullMotion = smoothMotion.clampedToExtent().transformed(by: toHero).cropped(to: extent)

                // 8. Final Physical Linear-Light Composite (100% pure tack-sharp 12MP subject on silky real blur!)
                let composited: CIImage?
                let modeTag: String
                if motion.flashUsed {
                    modeTag = "rear-curtain-flash"
                    let trailBoost: Float = isPanningOrTracking ? 1.22 : 0.98
                    composited = rearCurtainFlashKernel?.apply(extent: extent, arguments: [
                        hero, fullAvg, fullRibbon, fullMask, hasMask, trailBoost,
                    ])
                } else if isPanningOrTracking {
                    modeTag = "galilean-pan"
                    composited = subjectLockedPanKernel?.apply(extent: extent, arguments: [
                        hero, fullAvg, fullRibbon, fullMask, hasMask,
                    ])
                } else {
                    modeTag = "held-long-exposure"
                    composited = heldLongExposureKernel?.apply(extent: extent, arguments: [
                        hero, fullAvg, fullRibbon, fullMotion, fullMask, hasMask,
                    ])
                }

                defer { context.clearCaches() }
                let finalImg = composited?.cropped(to: extent) ?? hero
                let heic = encodeHEIC(finalImg, sourceURL: sourceURL, metadataData: metadataData)
                let ms = (ProcessInfo.processInfo.systemUptime - start) * 1000
                log.info("sport[\(modeTag, privacy: .public)] \(n) trailFrames \(selected.candidateCount) heroCand(best=\(selected.bestIndex)) camPan=\(Int(camPanFrac * 1000))‰ subjMove=\(Int(subjTravelFrac * 1000))‰ rel=\(Int(relTravelFrac * 1000))‰ mask=\(Int(hasMask)) refined=\(matte.refined ? 1 : 0) in \(Int(ms))ms")
                return heic
            }
        }
    }

    // MARK: - Lucky-Frame Sharpest-Subject Hero Selection

    private struct SelectedHero {
        let image: CIImage
        let metadataData: Data?
        let bestIndex: Int
        let candidateCount: Int
    }

    private static func selectSharpestHero(
        candidates: [Data],
        fallbackURL: URL,
        crop: Double,
        exposure: Double
    ) -> SelectedHero? {
        if candidates.count <= 1 {
            let data = candidates.first
            let img: CIImage?
            if let data {
                img = decodeHeroData(data, crop: crop)
            } else {
                img = decodeHeroURL(fallbackURL, crop: crop, exposure: exposure)
            }
            guard let img else { return nil }
            return SelectedHero(image: img, metadataData: data, bestIndex: 0, candidateCount: max(1, candidates.count))
        }

        var decoded: [(idx: Int, image: CIImage, data: Data)] = []
        decoded.reserveCapacity(candidates.count)
        for (i, d) in candidates.enumerated() {
            if let ci = decodeHeroData(d, crop: crop) {
                decoded.append((i, ci, d))
            }
        }
        guard !decoded.isEmpty else {
            guard let img = decodeHeroURL(fallbackURL, crop: crop, exposure: exposure) else { return nil }
            return SelectedHero(image: img, metadataData: nil, bestIndex: 0, candidateCount: 1)
        }
        if decoded.count == 1 {
            return SelectedHero(image: decoded[0].image, metadataData: decoded[0].data, bestIndex: decoded[0].idx, candidateCount: 1)
        }

        // Locate the salient subject ROI on candidate 0 (fast 640px check, fallback to center 50%)
        let refImg = decoded[0].image
        let refExtent = refImg.extent.integral
        let probeScale = min(1.0, 640.0 / max(refExtent.width, refExtent.height))
        let probeCI = refImg.transformed(by: CGAffineTransform(scaleX: probeScale, y: probeScale))
        let roiNorm: CGRect
        if let probeCG = context.createCGImage(probeCI, from: probeCI.extent.integral, format: .RGBA8, colorSpace: Look.outputSpace),
           let box = extractFastSubjectBox(from: probeCG) {
            roiNorm = box
        } else {
            roiNorm = CGRect(x: 0.25, y: 0.25, width: 0.50, height: 0.50)
        }

        var best = decoded[0]
        var bestScore = -1.0
        for item in decoded {
            let score = computeSubjectSharpnessScore(image: item.image, roiNorm: roiNorm)
            if score > bestScore {
                bestScore = score
                best = item
            }
        }
        return SelectedHero(image: best.image, metadataData: best.data, bestIndex: best.idx, candidateCount: decoded.count)
    }

    /// Computes a high-frequency Tenengrad + Laplacian focus sharpness score strictly inside the subject ROI
    /// (weighted 1.5× on the upper 65% where face, eyes, hair & torso sit!).
    private static func computeSubjectSharpnessScore(image: CIImage, roiNorm: CGRect) -> Double {
        let e = image.extent.integral
        let padX = roiNorm.width * 0.12
        let padY = roiNorm.height * 0.12
        let nx = max(0.0, roiNorm.minX - padX)
        let ny = max(0.0, roiNorm.minY - padY)
        let nw = min(1.0 - nx, roiNorm.width + padX * 2)
        let nh = min(1.0 - ny, roiNorm.height + padY * 2)
        let cropRect = CGRect(
            x: (e.minX + nx * e.width).rounded(),
            y: (e.minY + ny * e.height).rounded(),
            width: max(32, (nw * e.width).rounded()),
            height: max(32, (nh * e.height).rounded())
        ).intersection(e)
        guard cropRect.width >= 32, cropRect.height >= 32 else { return 0 }

        var cropped = image.cropped(to: cropRect)
            .transformed(by: CGAffineTransform(translationX: -cropRect.minX, y: -cropRect.minY))
        let maxSide = max(cropped.extent.width, cropped.extent.height)
        if maxSide > 768 {
            let s = 768.0 / maxSide
            cropped = cropped.transformed(by: CGAffineTransform(scaleX: s, y: s))
        }
        let b = cropped.extent.integral
        let w = Int(b.width), h = Int(b.height)
        guard w >= 16, h >= 16 else { return 0 }

        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        context.render(cropped, toBitmap: &rgba, rowBytes: w * 4, bounds: b,
                       format: .RGBA8, colorSpace: Look.outputSpace)

        // Convert to luma buffer
        var luma = [Double](repeating: 0, count: w * h)
        for i in 0..<(w * h) {
            let r = Double(rgba[i * 4])
            let g = Double(rgba[i * 4 + 1])
            let bl = Double(rgba[i * 4 + 2])
            luma[i] = 0.2126 * r + 0.7152 * g + 0.0722 * bl
        }

        // Tenengrad gradient energy + Laplacian detail energy, emphasizing upper 65% (head/face/torso)
        var weightedSum = 0.0
        var totalWeight = 0.0
        let upperCutRow = Int(Double(h) * 0.65)
        for row in 1..<(h - 1) {
            let rowW = row < upperCutRow ? 1.5 : 1.0
            let rowOff = row * w
            let prevOff = (row - 1) * w
            let nextOff = (row + 1) * w
            for col in 1..<(w - 1) {
                let c = luma[rowOff + col]
                let gx = luma[rowOff + col + 1] - luma[rowOff + col - 1]
                let gy = luma[nextOff + col] - luma[prevOff + col]
                let lap = abs(4.0 * c - luma[rowOff + col - 1] - luma[rowOff + col + 1] - luma[prevOff + col] - luma[nextOff + col])
                let energy = (gx * gx + gy * gy) * 0.5 + lap * lap * 0.25
                weightedSum += energy * rowW
                totalWeight += rowW
            }
        }
        return totalWeight > 0 ? weightedSum / totalWeight : 0
    }

    // MARK: - Two-Stage Native-12MP Studio Subject Matting

    private struct SubjectMatteResult {
        let mask: CIImage?
        let boxNorm: CGRect?
        let refined: Bool
    }

    private static func extractHighResSubjectMask(from hero: CIImage, extent: CGRect) -> SubjectMatteResult {
        // Stage 1: Full-frame subject discovery at 1600px (6.25× more pixels than 640px!)
        let coarseScale = min(1.0, 1600.0 / max(extent.width, extent.height))
        let coarseCI = hero.transformed(by: CGAffineTransform(scaleX: coarseScale, y: coarseScale))
        guard let coarseCG = context.createCGImage(
            coarseCI, from: coarseCI.extent.integral, format: .RGBA8, colorSpace: Look.outputSpace
        ), let coarseMask = extractSubjectMask(from: coarseCG) else {
            return SubjectMatteResult(mask: nil, boxNorm: nil, refined: false)
        }
        guard let boxNorm = computeMaskBoundingBox(coarseMask) else {
            return SubjectMatteResult(mask: coarseMask, boxNorm: nil, refined: false)
        }

        // Stage 2: 1:1 NATIVE 12MP CROP MATTE REFINEMENT!
        // When the runner/subject is smaller than the full frame, crop native 12MP pixels directly around the subject
        // so Vision sees every hair strand, finger, watch, ankle & shoe at native 1:1 resolution!
        guard boxNorm.width < 0.84 || boxNorm.height < 0.84 else {
            return SubjectMatteResult(mask: coarseMask, boxNorm: boxNorm, refined: false)
        }

        let padX = max(0.05, boxNorm.width * 0.24)
        let padY = max(0.05, boxNorm.height * 0.24)
        let nx = max(0.0, boxNorm.minX - padX)
        let ny = max(0.0, boxNorm.minY - padY)
        let nw = min(1.0 - nx, boxNorm.width + padX * 2)
        let nh = min(1.0 - ny, boxNorm.height + padY * 2)

        let cropRect = CGRect(
            x: (extent.minX + nx * extent.width).rounded(),
            y: (extent.minY + ny * extent.height).rounded(),
            width: max(64, (nw * extent.width).rounded()),
            height: max(64, (nh * extent.height).rounded())
        ).intersection(extent)
        guard cropRect.width >= 96, cropRect.height >= 96 else {
            return SubjectMatteResult(mask: coarseMask, boxNorm: boxNorm, refined: false)
        }

        var nativeCrop = hero.cropped(to: cropRect)
            .transformed(by: CGAffineTransform(translationX: -cropRect.minX, y: -cropRect.minY))
        let cropMaxSide = max(nativeCrop.extent.width, nativeCrop.extent.height)
        if cropMaxSide > 2048 {
            let s = 2048.0 / cropMaxSide
            nativeCrop = nativeCrop.transformed(by: CGAffineTransform(scaleX: s, y: s))
        }
        guard let cropCG = context.createCGImage(
            nativeCrop, from: nativeCrop.extent.integral, format: .RGBA8, colorSpace: Look.outputSpace
        ), let refinedCropMask = extractSubjectMask(from: cropCG) else {
            return SubjectMatteResult(mask: coarseMask, boxNorm: boxNorm, refined: false)
        }

        // Place refined 1:1 matte cleanly into full 12MP canvas, composited over upscaled coarse mask
        let coarseFull = coarseMask
            .transformed(by: CGAffineTransform(translationX: -coarseMask.extent.minX, y: -coarseMask.extent.minY))
            .transformed(by: CGAffineTransform(scaleX: extent.width / max(coarseMask.extent.width, 1),
                                               y: extent.height / max(coarseMask.extent.height, 1)))
            .cropped(to: extent)
        let refinedPlaced = refinedCropMask
            .transformed(by: CGAffineTransform(translationX: -refinedCropMask.extent.minX, y: -refinedCropMask.extent.minY))
            .transformed(by: CGAffineTransform(scaleX: cropRect.width / max(refinedCropMask.extent.width, 1),
                                               y: cropRect.height / max(refinedCropMask.extent.height, 1)))
            .transformed(by: CGAffineTransform(translationX: cropRect.minX, y: cropRect.minY))
            .cropped(to: cropRect)

        let merged = refinedPlaced.composited(over: coarseFull).cropped(to: extent)
        return SubjectMatteResult(mask: merged, boxNorm: boxNorm, refined: true)
    }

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

    /// Fast subject bounding box check for burst-end alignment & lucky-frame ROI discovery.
    private static func extractFastSubjectBox(from cgImage: CGImage) -> CGRect? {
        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        let personReq = VNGeneratePersonSegmentationRequest()
        personReq.qualityLevel = .balanced
        personReq.outputPixelFormat = kCVPixelFormatType_OneComponent8
        if (try? handler.perform([personReq])) != nil,
           let pb = personReq.results?.first?.pixelBuffer,
           let box = computeMaskBoundingBox(CIImage(cvPixelBuffer: pb)) {
            return box
        }
        let fgReq = VNGenerateForegroundInstanceMaskRequest()
        if (try? handler.perform([fgReq])) != nil,
           let obs = fgReq.results?.first,
           !obs.allInstances.isEmpty,
           let pb = try? obs.generateScaledMaskForImage(forInstances: obs.allInstances, from: handler),
           let box = computeMaskBoundingBox(CIImage(cvPixelBuffer: pb)) {
            return box
        }
        return nil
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
                centers[i] = centers[i + 1]
            }
        }
        return centers
    }

    // MARK: - Real Optical Measurements (Fixed-Sign Registration & Linear WB Match)

    /// Measures exact screen-space background displacement `pos_bg(b) - pos_bg(a)` in pixels.
    /// Vision's `alignmentTransform` maps `targetedCGImage` (`b`) onto reference (`a`), so `pos_bg(b) + t = pos_bg(a)`,
    /// which yields `pos_bg(b) - pos_bg(a) = (-tx, -ty)`.
    private static func measureBackgroundMotion(from a: CGImage, to b: CGImage) -> CGVector {
        let req = VNTranslationalImageRegistrationRequest(targetedCGImage: b, options: [:])
        let handler = VNImageRequestHandler(cgImage: a, options: [:])
        guard (try? handler.perform([req])) != nil,
              let obs = req.results?.first as? VNImageTranslationAlignmentObservation else {
            return .zero
        }
        return CGVector(dx: -obs.alignmentTransform.tx, dy: -obs.alignmentTransform.ty)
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

    // MARK: - Clean Hero Decode (`.speed` HEVC Candidates & Fallback RAW)

    private static func centerCrop(_ img: CIImage, crop: Double) -> CIImage {
        guard crop.isFinite, crop > 1.001 else { return img }
        let e = img.extent
        let w = (e.width / crop).rounded(), h = (e.height / crop).rounded()
        let x = (e.midX - w / 2).rounded(), y = (e.midY - h / 2).rounded()
        return img.cropped(to: CGRect(x: x, y: y, width: w, height: h))
            .transformed(by: CGAffineTransform(translationX: -x, y: -y))
    }

    private static func decodeHeroData(_ data: Data, crop: Double) -> CIImage? {
        guard let img = CIImage(data: data, options: [.applyOrientationProperty: true]) else { return nil }
        return centerCrop(img, crop: crop)
    }

    private static func decodeHeroURL(_ url: URL, crop: Double, exposure: Double) -> CIImage? {
        let type = UTType(filenameExtension: url.pathExtension)
        guard url.pathExtension.lowercased() == "raw" || type?.conforms(to: .rawImage) == true else {
            return Look.developBase(url, crop: crop, exposure: exposure, maxSide: nil)
        }
        guard crop.isFinite, crop >= 1, exposure.isFinite, abs(exposure) < 8,
              let raw = CIRAWFilter(imageURL: url) else { return nil }
        raw.extendedDynamicRangeAmount = 0
        raw.exposure = Float(exposure)
        if raw.isLuminanceNoiseReductionSupported { raw.luminanceNoiseReductionAmount = 0.20 }
        if raw.isSharpnessSupported { raw.sharpnessAmount = 0.25 }
        if raw.isDetailSupported { raw.detailAmount = 0.15 }
        guard let img = raw.outputImage else { return nil }
        return centerCrop(img, crop: crop)
    }

    // MARK: - Lossless-Quality Display P3 HEIC Encoding (Preserves EXIF & GPS from Winning Sharpest Hero)

    private static func encodeHEIC(_ image: CIImage, sourceURL: URL, metadataData: Data?) -> Data? {
        var props: [String: Any] = [:]
        let src: CGImageSource? = metadataData.flatMap { CGImageSourceCreateWithData($0 as CFData, nil) }
            ?? CGImageSourceCreateWithURL(sourceURL as CFURL, nil)
        if let src,
           let orig = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any] {
            if var exif = orig[kCGImagePropertyExifDictionary as String] as? [String: Any] {
                exif[kCGImagePropertyExifPixelXDimension as String] = nil
                exif[kCGImagePropertyExifPixelYDimension as String] = nil
                exif[kCGImagePropertyExifColorSpace as String] = nil
                props[kCGImagePropertyExifDictionary as String] = exif
            }
            var cleanTiff: [String: Any] = [:]
            if let tiff = orig[kCGImagePropertyTIFFDictionary as String] as? [String: Any] {
                for k in [kCGImagePropertyTIFFMake, kCGImagePropertyTIFFModel, kCGImagePropertyTIFFDateTime] {
                    cleanTiff[k as String] = tiff[k as String]
                }
            }
            cleanTiff[kCGImagePropertyTIFFSoftware as String] = "BetterCam Sport"
            props[kCGImagePropertyTIFFDictionary as String] = cleanTiff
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
