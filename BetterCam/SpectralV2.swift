import CoreImage
import Foundation
import ImageIO
import simd

/// BetterCam V3 Clean-Sheet Photographic Color Science Engine (`V2.version = 30`):
/// - True Scene-Linear RAW Acquisition (`localToneMapAmount = 0.0` on normal/overcast/night scenes;
///   `sharpness = 0`, `detail = 0`, `boost = 0`, `contrast = 0`, `isGamutMappingEnabled = false`;
///   adaptive semantic gain map engaged ONLY on extreme >8.6 EV / p95/p50 > 16 facing-the-sun backlights).
/// - EXIF `EV100`-Aware Zone-System Photometric Exposure Placement (never copies Apple Smart HDR flattening).
/// - Two-Anchor 12-Stop Luminous Filmic S-Curve + Hybrid Photochemical / OpenDRT Contrast Coupling.
/// - Continuous 12-Node Periodic OKLCh Perceptual Color Volume (Hasselblad HNCS hue linearity,
///   exact foliage yellow-olive -> emerald separation, magenta-purged cyans/blues, ARRI REVEAL skin/red
///   decoupling, true Fujifilm Color Chrome subtractive density active across real-world chroma, clean whites).
/// - 6 Authored Photographic Profiles: HNCS, Chrome, Velvia, 800T, Koda, Mono.
enum V2 {
    static let version = 30

    enum Profile: String, CaseIterable {
        case hncs   = "v3.hncs"
        case chrome = "v3.chrome"
        case velvia = "v3.velvia"
        case c800t  = "v3.800t"
        case koda   = "v3.koda"
        case mono   = "v3.mono"

        var id: String { rawValue }
        var name: String {
            switch self {
            case .hncs:   return "HNCS"
            case .chrome: return "Chrome"
            case .velvia: return "Velvia"
            case .c800t:  return "800T"
            case .koda:   return "Koda"
            case .mono:   return "Mono"
            }
        }
        var isMono: Bool { self == .mono }

        /// Backward-compatible alias for code referring to the flagship default look.
        static var editorial: Profile { .hncs }
        static var noir: Profile { .mono }

        init?(id: String) {
            let lower = id.lowercased()
            // Never hijack historical V1 recipes (`v1r5.*`, `v1r6.*`) or native V5 recipes (`v5.*`) into V3!
            if lower.hasPrefix("v1r") || lower.hasPrefix("v5.") {
                return nil
            }
            if let exact = Self(rawValue: id) {
                self = exact
                return
            }
            if lower.hasSuffix("mono") || lower.hasSuffix("noir") || lower.hasSuffix("silver") {
                self = .mono
                return
            }
            if lower.hasSuffix("800t") || lower.hasSuffix("neon") || lower.hasSuffix("500t") || lower.hasSuffix("nocturne") {
                self = .c800t
                return
            }
            if lower.hasSuffix("chrome") || lower.hasSuffix("cinema") || lower.hasSuffix("slate") {
                self = .chrome
                return
            }
            if lower.hasSuffix("velvia") || lower.hasSuffix("riviera") || lower.hasSuffix("ekta") || lower.hasSuffix("jewel") {
                self = .velvia
                return
            }
            if lower.hasSuffix("koda") || lower.hasSuffix("sol") || lower.hasSuffix("lumiere") || lower.hasSuffix("gold") || lower.hasSuffix("portra") || lower.hasSuffix("warm") {
                self = .koda
                return
            }
            if lower.hasPrefix("v3.") || lower.hasPrefix("v2.") || lower.hasPrefix("v2neon.") {
                self = .hncs
                return
            }
            return nil
        }
    }

    // MARK: - Calibrated Live Viewfinder-to-Still Parity Parameters
    // Inverts Apple's display-referred ISP video curve cleanly to scene-linear Rec.2020
    // anchored to V3's photographic midtone key (~0.175 linear, NOT Apple Smart HDR's bright lift!).
    static let previewNValue: Double = 1.26
    static let previewMValue: Double = 1.14
    static let previewTValue: Double = 0.006
    static let previewGreyValue: Double = 0.215
    static let previewDesatValue: Double = 0.90
    static let previewS0Value: Double = {
        let fMid = 0.5 * (previewGreyValue + sqrt(previewGreyValue * previewGreyValue + 4.0 * previewGreyValue * previewTValue))
        return 0.18 / pow(fMid / previewMValue, 1.0 / previewNValue) - 0.18
    }()

    // MARK: - Authored V3 Photographic Profile Specification

    struct Spec {
        // Stage 4: Two-Anchor Hybrid Photochemical / OpenDRT 12-Stop Tonescale
        let midGreyTarget: Double       // Display linear target for 0.18 scene grey
        let contrastPower: Double       // S-curve slope
        let whitePointEV: Double        // Scene EV above 0.18 reaching 0.78 display linear (OKLab L = 0.92!)
        let blackToeDepth: Double       // Shadow toe depth
        let perChannelMix: Double       // Photochemical per-channel contrast blend (0.28..0.46)
        let insetStrength: Double       // Pre-tonescale AgX primary inset
        let pathToWhiteStart: Double    // Scene linear luminance where highlight desaturation starts
        let pathToWhite: Double         // Highlight desaturation strength at +5 EV

        // Stage 5: Continuous 12-Node Periodic OKLCh Splines (0°..330° in 30° steps)
        // 0° Pink · 30° Red · 60° Orange/Skin · 90° Yellow · 120° Olive/Foliage · 150° Emerald ·
        // 180° Mint/Teal · 210° Turquoise · 240° Cobalt · 270° Indigo · 300° Violet · 330° Magenta
        let hueShift: [Double]
        let chromaGain: [Double]
        let densityByHue: [Double]      // True Fujifilm Color Chrome subtractive density
        let lumaLiftByHue: [Double]
        let globalChroma: Double
        let globalDensity: Double
        let densityKnee: Double
        let neutralProtect: (Double, Double)
        let whiteClean: Double
        let shadowTintAB: SIMD2<Double>
        let highlightTintAB: SIMD2<Double>
        let shadowTintPeakL: Double
        let tungstenShift: Double

        // Stage 2: Spatial Light Shaping
        let exposureBiasEV: Double
        let skyRecoveryEV: Double
        let skyCoolTint: SIMD3<Float>
        let macroContrastBoost: Float
        let vignetteEV: Float

        // Stage 3 & 6: Optical Physics & Materiality
        let halationStrength: Float
        let halationThresh: Float
        let halationColor: SIMD3<Float>
        let bloomStrength: Float
        let microClarity: Float
        let grainAmount: Float
        let isMono: Bool

        static func forProfile(_ profile: Profile) -> Spec {
            switch profile {
            case .hncs:
                // 1. HNCS — Hasselblad X2D Natural Colour Solution + Color Chrome Density
                //    Crystalline medium-format clarity, gleaming clean whites, weighty shadows, clean mineral neutrals,
                //    deep emerald/botanical greens, sapphire/cobalt & luminous turquoise separation, zero grain.
                return Spec(
                    midGreyTarget: 0.175, contrastPower: 1.38, whitePointEV: 2.55, blackToeDepth: 0.024,
                    perChannelMix: 0.34, insetStrength: 0.04, pathToWhiteStart: 1.25, pathToWhite: 0.36,
                    //            0°     30°    60°    90°   120°   150°   180°   210°   240°   270°   300°   330°
                    hueShift:    [-2.0,  -3.5,  -1.5,  -4.0, +28.0, +12.0,  +2.0,  -4.0,  -8.0,  -8.0,  -2.0,   0.0],
                    chromaGain:  [1.18,  1.28,  1.00,  0.96,  1.12,  1.30,  1.34,  1.38,  1.34,  1.18,  1.06,  1.12],
                    densityByHue:[0.07,  0.10,  0.00,  0.03,  0.11,  0.11,  0.08,  0.09,  0.11,  0.09,  0.06,  0.06],
                    lumaLiftByHue:[0.0,   0.0, +0.016,  0.0, -0.018,-0.012,  0.0,   0.0, -0.016,-0.016,  0.0,   0.0],
                    globalChroma: 1.18, globalDensity: 0.055, densityKnee: 0.048,
                    neutralProtect: (0.009, 0.032), whiteClean: 0.45,
                    shadowTintAB: SIMD2(-0.004, -0.004), highlightTintAB: SIMD2(0.000, +0.001),
                    shadowTintPeakL: 0.24, tungstenShift: 0.0,
                    exposureBiasEV: +0.06, skyRecoveryEV: 0.42, skyCoolTint: SIMD3(0.96, 0.99, 1.03),
                    macroContrastBoost: 0.26, vignetteEV: -0.22,
                    halationStrength: 0.0, halationThresh: 2.2, halationColor: SIMD3(1.0, 0.35, 0.12),
                    bloomStrength: 0.032, microClarity: 0.24, grainAmount: 0.0, isMono: false
                )

            case .chrome:
                // 2. CHROME — Fujifilm Classic Chrome Documentary Slate
                //    Heavy sculpted shadows, cool mineral concrete & steely cyan-slate overcast skies
                //    (magenta purged from blues/cyans), restrained dark mineral greens, selective crimson/vermilion pop.
                return Spec(
                    midGreyTarget: 0.156, contrastPower: 1.50, whitePointEV: 2.45, blackToeDepth: 0.038,
                    perChannelMix: 0.28, insetStrength: 0.06, pathToWhiteStart: 1.15, pathToWhite: 0.46,
                    //            0°     30°    60°    90°   120°   150°   180°   210°   240°   270°   300°   330°
                    hueShift:    [-5.0,  -5.0,  +2.0,  -6.0, +30.0, +16.0,  +5.0, -10.0, -16.0, -16.0,  -8.0,  -5.0],
                    chromaGain:  [1.26,  1.38,  0.90,  0.76,  0.78,  0.92,  1.22,  1.32,  1.24,  0.88,  0.80,  0.92],
                    densityByHue:[0.10,  0.13,  0.02,  0.04,  0.14,  0.14,  0.11,  0.12,  0.14,  0.10,  0.08,  0.08],
                    lumaLiftByHue:[0.0, -0.012,+0.012,  0.0, -0.028,-0.024,-0.010,-0.010,-0.024,-0.022,  0.0,   0.0],
                    globalChroma: 0.96, globalDensity: 0.072, densityKnee: 0.046,
                    neutralProtect: (0.010, 0.034), whiteClean: 0.42,
                    shadowTintAB: SIMD2(-0.010, -0.008), highlightTintAB: SIMD2(-0.001, +0.002),
                    shadowTintPeakL: 0.28, tungstenShift: 0.0,
                    exposureBiasEV: -0.06, skyRecoveryEV: 0.62, skyCoolTint: SIMD3(0.92, 0.99, 1.05),
                    macroContrastBoost: 0.34, vignetteEV: -0.34,
                    halationStrength: 0.0, halationThresh: 2.2, halationColor: SIMD3(1.0, 0.30, 0.10),
                    bloomStrength: 0.025, microClarity: 0.30, grainAmount: 0.005, isMono: false
                )

            case .velvia:
                // 3. VELVIA — Fujifilm Velvia + Strong Color Chrome Jewel Density
                //    Intense jewel-like emerald, luminous turquoise, deep royal cobalt, lacquered crimson & marigold —
                //    deepened by strong subtractive Color Chrome density (enamel/stained glass, never flat neon!).
                return Spec(
                    midGreyTarget: 0.172, contrastPower: 1.48, whitePointEV: 2.40, blackToeDepth: 0.032,
                    perChannelMix: 0.46, insetStrength: 0.03, pathToWhiteStart: 1.40, pathToWhite: 0.30,
                    //            0°     30°    60°    90°   120°   150°   180°   210°   240°   270°   300°   330°
                    hueShift:    [-2.0,  -3.0,  -2.0,  -4.0, +30.0, +14.0,  +2.0,  -4.0,  -6.0,  -4.0,  +2.0,   0.0],
                    chromaGain:  [1.44,  1.52,  1.06,  1.18,  1.34,  1.56,  1.62,  1.66,  1.58,  1.38,  1.26,  1.34],
                    densityByHue:[0.11,  0.14,  0.01,  0.04,  0.14,  0.15,  0.12,  0.13,  0.15,  0.12,  0.09,  0.09],
                    lumaLiftByHue:[0.0, -0.012,+0.016,  0.0, -0.020,-0.016,+0.008,+0.008,-0.026,-0.022,  0.0,   0.0],
                    globalChroma: 1.32, globalDensity: 0.088, densityKnee: 0.042,
                    neutralProtect: (0.010, 0.035), whiteClean: 0.52,
                    shadowTintAB: SIMD2(-0.006, -0.009), highlightTintAB: SIMD2(0.000, +0.001),
                    shadowTintPeakL: 0.22, tungstenShift: 0.0,
                    exposureBiasEV: +0.02, skyRecoveryEV: 0.58, skyCoolTint: SIMD3(0.90, 0.98, 1.07),
                    macroContrastBoost: 0.32, vignetteEV: -0.28,
                    halationStrength: 0.0, halationThresh: 2.0, halationColor: SIMD3(1.0, 0.28, 0.08),
                    bloomStrength: 0.032, microClarity: 0.28, grainAmount: 0.004, isMono: false
                )

            case .c800t:
                // 4. 800T — CineStill 800T Tungsten Nocturne & Physical Red-Layer Halation
                //    Deep navy/cyan tungsten shadows & wet pavement, independently vibrant neon pinks/reds/greens/ambers,
                //    radiance-gated dual-scale spectral red-layer halation + glass bloom, organic 800-speed grain.
                return Spec(
                    midGreyTarget: 0.164, contrastPower: 1.40, whitePointEV: 2.65, blackToeDepth: 0.026,
                    perChannelMix: 0.40, insetStrength: 0.03, pathToWhiteStart: 1.65, pathToWhite: 0.22,
                    //            0°     30°    60°    90°   120°   150°   180°   210°   240°   270°   300°   330°
                    hueShift:    [+4.0,  +2.0,  -3.0,  -6.0, +28.0, +16.0,  +4.0,  -6.0, -10.0, -10.0,  +4.0,  +6.0],
                    chromaGain:  [1.44,  1.42,  1.06,  1.04,  1.08,  1.32,  1.46,  1.50,  1.44,  1.22,  1.28,  1.44],
                    densityByHue:[0.07,  0.10,  0.01,  0.03,  0.11,  0.11,  0.08,  0.10,  0.12,  0.10,  0.06,  0.06],
                    lumaLiftByHue:[+0.01, 0.0, +0.012,  0.0, -0.015,-0.010,  0.0, -0.005,-0.018,-0.015,+0.012,+0.012],
                    globalChroma: 1.22, globalDensity: 0.065, densityKnee: 0.046,
                    neutralProtect: (0.009, 0.032), whiteClean: 0.16,
                    shadowTintAB: SIMD2(-0.017, -0.019), highlightTintAB: SIMD2(+0.003, +0.002),
                    shadowTintPeakL: 0.30, tungstenShift: 0.15,
                    exposureBiasEV: +0.00, skyRecoveryEV: 0.52, skyCoolTint: SIMD3(0.86, 0.98, 1.08),
                    macroContrastBoost: 0.26, vignetteEV: -0.32,
                    halationStrength: 0.44, halationThresh: 1.12, halationColor: SIMD3(1.00, 0.15, 0.015),
                    bloomStrength: 0.088, microClarity: 0.18, grainAmount: 0.016, isMono: false
                )

            case .koda:
                // 5. KODA — Sculptural Daylight Cinema Print (Vision3 250D / Teal-Ivory Print)
                //    Luminous warm-ivory sunlit highlights paired with deep teal-cyan shadows & skies (clean neutrals!),
                //    rich terracotta/amber/crimson midtones, emerald foliage, subtle warm optical halation, fine grain.
                return Spec(
                    midGreyTarget: 0.174, contrastPower: 1.44, whitePointEV: 2.50, blackToeDepth: 0.028,
                    perChannelMix: 0.38, insetStrength: 0.05, pathToWhiteStart: 1.25, pathToWhite: 0.36,
                    //            0°     30°    60°    90°   120°   150°   180°   210°   240°   270°   300°   330°
                    hueShift:    [-2.0,  -2.0,  +2.0,  -4.0, +24.0, +12.0,  -2.0, -12.0, -18.0, -12.0,  -4.0,  -2.0],
                    chromaGain:  [1.24,  1.40,  1.12,  1.14,  1.12,  1.28,  1.46,  1.52,  1.44,  1.14,  1.02,  1.10],
                    densityByHue:[0.08,  0.12,  0.01,  0.03,  0.12,  0.12,  0.10,  0.12,  0.14,  0.10,  0.07,  0.07],
                    lumaLiftByHue:[0.0, -0.012,+0.020,+0.010,-0.018,-0.014,  0.0, -0.008,-0.024,-0.018,  0.0,   0.0],
                    globalChroma: 1.24, globalDensity: 0.072, densityKnee: 0.046,
                    neutralProtect: (0.010, 0.034), whiteClean: 0.34,
                    shadowTintAB: SIMD2(-0.012, -0.006), highlightTintAB: SIMD2(+0.004, +0.006),
                    shadowTintPeakL: 0.26, tungstenShift: 0.0,
                    exposureBiasEV: +0.06, skyRecoveryEV: 0.54, skyCoolTint: SIMD3(0.94, 0.99, 1.04),
                    macroContrastBoost: 0.28, vignetteEV: -0.26,
                    halationStrength: 0.13, halationThresh: 1.72, halationColor: SIMD3(1.00, 0.25, 0.04),
                    bloomStrength: 0.044, microClarity: 0.24, grainAmount: 0.010, isMono: false
                )

            case .mono:
                // 6. MONO — Silver Gelatin Baryta Print (Leica Monochrom / Ilford HP5)
                //    Obsidian shadows, gleaming platinum-baryta whites, dramatic panchromatic sky darkening,
                //    luminous skin modeling, crisp architectural micro-clarity, organic fine silver grain.
                return Spec(
                    midGreyTarget: 0.162, contrastPower: 1.54, whitePointEV: 2.35, blackToeDepth: 0.040,
                    perChannelMix: 0.0, insetStrength: 0.0, pathToWhiteStart: 2.0, pathToWhite: 0.0,
                    hueShift: [Double](repeating: 0, count: 12),
                    chromaGain: [Double](repeating: 1, count: 12),
                    densityByHue: [Double](repeating: 0, count: 12),
                    lumaLiftByHue: [0.01, 0.01, 0.048, 0.038, 0.015, 0.005, -0.02, -0.055, -0.09, -0.095, -0.03, 0.0],
                    globalChroma: 0.0, globalDensity: 0.0, densityKnee: 0.05,
                    neutralProtect: (0.010, 0.035), whiteClean: 0.0,
                    shadowTintAB: .zero, highlightTintAB: .zero,
                    shadowTintPeakL: 0.25, tungstenShift: 0.0,
                    exposureBiasEV: +0.00, skyRecoveryEV: 0.65, skyCoolTint: SIMD3(1, 1, 1),
                    macroContrastBoost: 0.38, vignetteEV: -0.34,
                    halationStrength: 0.0, halationThresh: 2.0, halationColor: SIMD3(1, 1, 1),
                    bloomStrength: 0.030, microClarity: 0.36, grainAmount: 0.014, isMono: true
                )
            }
        }
    }

    static func spec(for profile: Profile) -> Spec { Spec.forProfile(profile) }

    // MARK: - Stage 4 & Stage 5 Core Color Science (Baked into Exact 65³ Log-Shaped Display P3 LUT)

    private static let r20Luma = SIMD3<Double>(0.2627002, 0.6779981, 0.0593017)
    private static let p3Luma  = SIMD3<Double>(0.2289746, 0.6917385, 0.0792869)

    @inline(__always)
    private static func r20ToP3(_ c: SIMD3<Double>) -> SIMD3<Double> {
        SIMD3(
             1.34357825 * c.x - 0.28217967 * c.y - 0.06139858 * c.z,
            -0.06529745 * c.x + 1.07578792 * c.y - 0.01049046 * c.z,
             0.00282179 * c.x - 0.01959849 * c.y + 1.01677671 * c.z
        )
    }

    @inline(__always)
    private static func p3ToOKLab(_ p: SIMD3<Double>) -> SIMD3<Double> {
        let r = max(0.0, p.x), g = max(0.0, p.y), b = max(0.0, p.z)
        let l = cbrt(0.48137985 * r + 0.46211837 * g + 0.05650178 * b)
        let m = cbrt(0.22883194 * r + 0.65321682 * g + 0.11795124 * b)
        let s = cbrt(0.08394575 * r + 0.22416527 * g + 0.69188898 * b)
        return SIMD3(
            0.21045426 * l + 0.79361779 * m - 0.00407205 * s,
            1.97799850 * l - 2.42859220 * m + 0.45059370 * s,
            0.02590404 * l + 0.78277177 * m - 0.80867581 * s
        )
    }

    @inline(__always)
    private static func okLabToP3(_ q: SIMD3<Double>) -> SIMD3<Double> {
        let l = q.x + 0.39633778 * q.y + 0.21580376 * q.z
        let m = q.x - 0.10556135 * q.y - 0.06385417 * q.z
        let s = q.x - 0.08948418 * q.y - 1.29148555 * q.z
        let L = l * l * l, M = m * m * m, S = s * s * s
        return SIMD3(
             3.12776899 * L - 2.25713580 * M + 0.12936681 * S,
            -1.09100902 * L + 2.41333176 * M - 0.32232274 * S,
            -0.02601080 * L - 0.50804133 * M + 1.53405213 * S
        )
    }

    @inline(__always)
    private static func smooth(_ a: Double, _ b: Double, _ x: Double) -> Double {
        let t = min(1.0, max(0.0, (x - a) / max(b - a, 1e-9)))
        return t * t * (3.0 - 2.0 * t)
    }

    /// Periodic Catmull-Rom spline through 12 OKLab hue nodes (spaced 30° apart).
    @inline(__always)
    private static func periodic(_ v: [Double], _ hDeg: Double) -> Double {
        let x = ((hDeg.truncatingRemainder(dividingBy: 360.0)) + 360.0).truncatingRemainder(dividingBy: 360.0) / 30.0
        let i = Int(floor(x))
        let t = x - floor(x)
        func at(_ k: Int) -> Double { v[((k % 12) + 12) % 12] }
        let p0 = at(i - 1), p1 = at(i), p2 = at(i + 1), p3 = at(i + 2)
        let c1 = p2 - p0
        let c2 = 2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3
        let c3 = 3.0 * (p1 - p2) + p3 - p0
        return p1 + 0.5 * t * (c1 + t * (c2 + t * c3))
    }

    /// Constant-lightness, constant-hue soft-knee gamut compression into [0, 1] linear Display P3.
    private static func gamutMapP3(_ lab: SIMD3<Double>) -> SIMD3<Double> {
        let L = min(1.0, max(0.0, lab.x))
        let C = hypot(lab.y, lab.z)
        guard C > 1e-8 else {
            let v = L * L * L
            return SIMD3(v, v, v)
        }
        let dir = SIMD2(lab.y, lab.z) / C
        func inside(_ c: Double) -> Bool {
            let p = okLabToP3(SIMD3(L, c * dir.x, c * dir.y))
            return p.min() >= -1e-6 && p.max() <= 1.0 + 1e-6
        }
        if inside(C) {
            let p = okLabToP3(SIMD3(L, lab.y, lab.z))
            return SIMD3(min(1, max(0, p.x)), min(1, max(0, p.y)), min(1, max(0, p.z)))
        }
        var lo = 0.0, hi = min(C, 0.55)
        for _ in 0..<20 {
            let mid = 0.5 * (lo + hi)
            if inside(mid) { lo = mid } else { hi = mid }
        }
        let knee = lo * 0.88
        let w = max(lo - knee, 1e-7)
        let mapped = C <= knee ? C : knee + w * (1.0 - exp(-(C - knee) / w))
        let p = okLabToP3(SIMD3(L, mapped * dir.x, mapped * dir.y))
        return SIMD3(min(1, max(0, p.x)), min(1, max(0, p.y)), min(1, max(0, p.z)))
    }

    /// Two-Anchor Luminous 12-Stop Filmic S-Curve:
    /// Anchors 0.18 scene grey to `spec.midGreyTarget` and `0.18 * 2^whitePointEV` to luminous `0.78` linear
    /// (OKLab L = 0.92), with a quadratic shadow toe and silky C-infinity hyperbolic highlight rolloff.
    private struct TonescaleConstants {
        let p: Double, toe: Double, sp: Double, m: Double
        init(_ spec: Spec) {
            self.p = spec.contrastPower
            self.toe = spec.blackToeDepth
            let yGrey = spec.midGreyTarget
            let xWhite = 0.18 * exp2(spec.whitePointEV)
            let yWhite = 0.78
            let fG = 0.5 * (yGrey  + sqrt(yGrey  * yGrey  + 4.0 * yGrey  * toe))
            let fW = 0.5 * (yWhite + sqrt(yWhite * yWhite + 4.0 * yWhite * toe))
            let xpG = pow(0.18, p)
            let xpW = pow(xWhite, p)
            self.sp = (xpG * xpW * (fW - fG)) / max(fG * xpW - fW * xpG, 1e-9)
            self.m = fG * (xpG + sp) / xpG
        }
        @inline(__always)
        func eval(_ x: Double) -> Double {
            if x <= 0 { return 0 }
            let xp = pow(x, p)
            let f = m * xp / (xp + sp)
            let yRaw = (f * f) / (f + toe)
            let ySoft = yRaw <= 0.84 ? yRaw : 0.84 + 0.16 * tanh((yRaw - 0.84) / 0.22)
            return min(1.0, max(0.0, ySoft))
        }
    }

    /// Pure oracle function: Rec.2020 scene-linear -> Display P3 linear (Stages 4 + 5).
    static func evalOracleRec2020ToP3Linear(_ rgbIn: SIMD3<Double>, profile: Profile = .hncs) -> SIMD3<Double> {
        let s = Spec.forProfile(profile)
        return evalSceneRec2020ToP3Linear(rgbIn, spec: s, ts: TonescaleConstants(s))
    }

    private static func evalSceneRec2020ToP3Linear(_ rgbIn: SIMD3<Double>, spec: Spec, ts: TonescaleConstants) -> SIMD3<Double> {
        let rgb0 = SIMD3(max(0.0, rgbIn.x), max(0.0, rgbIn.y), max(0.0, rgbIn.z))
        var rgb = rgb0 * exp2(spec.exposureBiasEV)

        // Tungsten ambient balance for 800T (cools ambient light while preserving warm bright sources)
        if spec.tungstenShift > 1e-5 {
            let y0 = max(simd_dot(rgb, r20Luma), 1e-7)
            let ambW = 1.0 - smooth(0.45, 2.2, y0)
            let k = spec.tungstenShift * ambW
            rgb *= SIMD3(1.0 - 0.72 * k, 1.0 + 0.06 * k, 1.0 + 0.92 * k)
        }

        if spec.isMono {
            let yPan = max(1e-7, 0.44 * rgb.x + 0.48 * rgb.y + 0.08 * rgb.z)
            let p3Raw = r20ToP3(rgb)
            let norm = max(p3Raw.x, max(p3Raw.y, max(p3Raw.z, 1e-6)))
            let lab = p3ToOKLab(p3Raw / norm)
            let C = hypot(lab.y, lab.z)
            var hDeg = atan2(lab.z, lab.y) * 180.0 / .pi
            if hDeg < 0 { hDeg += 360.0 }
            let cW = smooth(spec.neutralProtect.0, spec.neutralProtect.1, C)
            let hueEV = cW * periodic(spec.lumaLiftByHue, hDeg) * 8.0
            let yOut = ts.eval(yPan * exp2(hueEV))
            return SIMD3(yOut, yOut, yOut)
        }

        // 1. Subtle Pre-Tonescale AgX Chromaticity Inset
        if spec.insetStrength > 1e-5 {
            let k = spec.insetStrength
            let m0 = SIMD3(1.0 - 0.85 * k, 0.58 * k, 0.27 * k)
            let m1 = SIMD3(0.22 * k, 1.0 - 0.58 * k, 0.36 * k)
            let m2 = SIMD3(0.15 * k, 0.35 * k, 1.0 - 0.50 * k)
            rgb = SIMD3(max(0, simd_dot(m0, rgb)), max(0, simd_dot(m1, rgb)), max(0, simd_dot(m2, rgb)))
        }

        // 2. Hybrid Photochemical / OpenDRT Weighted-Norm Tonescale
        let yCur = max(simd_dot(rgb, r20Luma), 1e-7)
        let normIn = 0.84 * yCur + 0.16 * max(rgb.x, max(rgb.y, rgb.z))
        let normOut = ts.eval(normIn)
        let mappedAchrom = rgb * (normOut / max(normIn, 1e-7))
        let mappedPerCh = SIMD3(ts.eval(rgb.x), ts.eval(rgb.y), ts.eval(rgb.z))
        let mixW = spec.perChannelMix * (1.0 - 0.65 * smooth(0.85, 3.2, normIn))
        var mapped2020 = mappedAchrom * (1.0 - mixW) + mappedPerCh * mixW

        // 3. Smooth Path-to-White Highlight Purity Attenuation (strictly above pathToWhiteStart)
        let hiFactor = smooth(spec.pathToWhiteStart, spec.pathToWhiteStart + 4.5, normIn)
        let yMapped = max(simd_dot(mapped2020, r20Luma), 1e-7)
        mapped2020 = SIMD3(repeating: yMapped) + (1.0 - spec.pathToWhite * hiFactor) * (mapped2020 - SIMD3(repeating: yMapped))

        // Rec.2020 -> Display P3 linear with luminance-preserving soft negative containment
        var p3 = r20ToP3(mapped2020)
        let yP3 = max(simd_dot(p3, p3Luma), 1e-7)
        let mnP3 = min(p3.x, min(p3.y, p3.z))
        if mnP3 < 0.0 {
            let t = yP3 / max(yP3 - mnP3, 1e-6)
            p3 = SIMD3(repeating: yP3) + t * (p3 - SIMD3(repeating: yP3))
        }
        p3 = SIMD3(min(1.0, max(0.0, p3.x)), min(1.0, max(0.0, p3.y)), min(1.0, max(0.0, p3.z)))

        // 4. Stage 5: Authored Continuous Perceptual Color Volume in OKLab
        let lab = p3ToOKLab(p3)
        var L = lab.x
        let a = lab.y, b = lab.z
        var C = hypot(a, b)
        var hDeg = atan2(b, a) * 180.0 / .pi
        if hDeg < 0 { hDeg += 360.0 }

        let cGate = smooth(spec.neutralProtect.0, spec.neutralProtect.1, C) * smooth(0.03, 0.13, L)
        let hiRestrain = 1.0 - 0.45 * smooth(0.16, 0.28, C)

        if cGate > 1e-6 {
            let dH = periodic(spec.hueShift, hDeg)
            hDeg = (hDeg + cGate * dH + 360.0).truncatingRemainder(dividingBy: 360.0)

            let hGain = periodic(spec.chromaGain, hDeg) * spec.globalChroma
            let deltaG = hGain - 1.0
            let effG = 1.0 + cGate * deltaG * (deltaG > 0 ? hiRestrain : 1.0)
            C *= max(0.0, effG)

            // True Fujifilm Color Chrome Subtractive Density (active across real-world chroma!)
            let phiC = C / (C + spec.densityKnee)
            let densEnv = smooth(0.10, 0.26, L) * (1.0 - smooth(0.78, 0.96, L))
            let hueDens = periodic(spec.densityByHue, hDeg)
            L -= (spec.globalDensity + hueDens) * cGate * phiC * densEnv

            let liftH = periodic(spec.lumaLiftByHue, hDeg)
            L += cGate * phiC * liftH * (1.0 - smooth(0.86, 0.98, L))
        }

        // Bright-White Neutral Cleaning
        if spec.whiteClean > 1e-4 && L > 0.68 && C < 0.045 {
            let wClean = smooth(0.68, 0.85, L) * (1.0 - smooth(0.014, 0.045, C))
            C *= (1.0 - spec.whiteClean * wClean)
        }

        let hRad = hDeg * .pi / 180.0
        var aOut = C * cos(hRad)
        var bOut = C * sin(hRad)

        // Mineral Shadow & Subtle Highlight Tonal Balance (skin-protected)
        let shEnv = exp(-pow((L - spec.shadowTintPeakL) / 0.18, 2.0)) * smooth(0.04, 0.13, L) * (1.0 - smooth(0.46, 0.68, L))
        let isSkin = smooth(0.32, 0.48, L) * (1.0 - smooth(0.80, 0.92, L))
                   * smooth(0.025, 0.055, C) * (1.0 - smooth(0.11, 0.17, C))
                   * exp(-pow(min(abs(hDeg - 54.0), 360.0 - abs(hDeg - 54.0)) / 18.0, 2.0))
        let shW = shEnv * (1.0 - 0.82 * isSkin)
        aOut += spec.shadowTintAB.x * shW
        bOut += spec.shadowTintAB.y * shW

        let hiEnv = smooth(0.56, 0.84, L) * (1.0 - smooth(0.92, 0.995, L))
        aOut += spec.highlightTintAB.x * hiEnv
        bOut += spec.highlightTintAB.y * hiEnv

        return gamutMapP3(SIMD3(min(1.0, max(0.0, L)), aOut, bOut))
    }

    // MARK: - Per-Look 65³ Log-Shaped 3D LUT Cache (Rec.2020 Linear -> Display P3 sRGB [0, 1])

    static let shaperMin = -10.0
    static let shaperRange = 17.0
    static let dimension = 65
    static let previewDimension = 33

    private struct CubeKey: Hashable {
        let profile: Profile
        let dimension: Int
    }

    private static var cachedCubes: [CubeKey: NSData] = [:]
    private static let cubeLock = NSLock()
    private static let diskWriteQueue = DispatchQueue(label: "bettercam.v3.lutdisk", qos: .utility)

    private static let lutCacheDir: URL? = {
        guard let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first else { return nil }
        let dir = base.appending(path: "BetterCamLUTs", directoryHint: .isDirectory)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }()

    private static func lutCacheURL(for profile: Profile, dimension n: Int) -> URL? {
        lutCacheDir?.appending(path: "v\(version)-\(profile.rawValue)-\(n).lut")
    }

    static func unshape(_ s: Double) -> Double {
        s <= 0 ? 0 : 0.18 * exp2(s * shaperRange + shaperMin)
    }

    static func spectralCube(for profile: Profile = .hncs) -> Data {
        spectralCubeNSData(for: profile, dimension: dimension) as Data
    }

    static func spectralCubeNSData(for profile: Profile = .hncs, dimension n: Int = dimension) -> NSData {
        let key = CubeKey(profile: profile, dimension: n)
        if let hit = cubeLock.withLock({ cachedCubes[key] }) { return hit }

        let expectedBytes = n * n * n * 4 * MemoryLayout<Float>.size
        if let url = lutCacheURL(for: profile, dimension: n),
           let mapped = try? NSData(contentsOf: url, options: .mappedIfSafe),
           mapped.length == expectedBytes {
            cubeLock.withLock { cachedCubes[key] = mapped }
            return mapped
        }

        let s = Spec.forProfile(profile)
        let ts = TonescaleConstants(s)
        var values = [Float](repeating: 1, count: n * n * n * 4)
        let step = 1.0 / Double(n - 1)

        values.withUnsafeMutableBufferPointer { out in
            DispatchQueue.concurrentPerform(iterations: n) { bi in
                let bv = unshape(Double(bi) * step)
                for gi in 0..<n {
                    let gv = unshape(Double(gi) * step)
                    for ri in 0..<n {
                        let rv = unshape(Double(ri) * step)
                        let p3Lin = evalSceneRec2020ToP3Linear(SIMD3(rv, gv, bv), spec: s, ts: ts)
                        let i = ((bi * n + gi) * n + ri) * 4
                        out[i]     = Float(Grade.encode(p3Lin.x))
                        out[i + 1] = Float(Grade.encode(p3Lin.y))
                        out[i + 2] = Float(Grade.encode(p3Lin.z))
                    }
                }
            }
        }

        let nsData = values.withUnsafeBufferPointer { Data(buffer: $0) } as NSData
        cubeLock.withLock { cachedCubes[key] = nsData }
        if let url = lutCacheURL(for: profile, dimension: n) {
            diskWriteQueue.async {
                try? (nsData as Data).write(to: url, options: .atomic)
            }
        }
        return nsData
    }

    static func warm() {
        let saved = UserDefaults.standard.string(forKey: "cameraFilter") ?? Profile.hncs.id
        let active = Profile(id: saved) ?? .hncs
        DispatchQueue.global(qos: .userInitiated).async {
            _ = spectralCubeNSData(for: active, dimension: previewDimension)
            DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 0.30) {
                for p in Profile.allCases where p != active {
                    _ = spectralCubeNSData(for: p, dimension: previewDimension)
                }
            }
        }
    }

    // MARK: - Scene-Linear RAW Acquisition & Photometric Analysis

    struct ShotAnalysis {
        let exposureEV: Double
        let adaptiveLTM: Float
        let prep: CinemaEngine.ScenePrep
        static let identity = ShotAnalysis(exposureEV: 0, adaptiveLTM: 0, prep: .identity)
    }

    private static let prepPropertyKey = "BetterCamV3PrepKey"
    private static var prepByKey: [String: CinemaEngine.ScenePrep] = [:]
    private static let prepLock = NSLock()

    static func storePrep(_ prep: CinemaEngine.ScenePrep, forKey key: String) {
        prepLock.withLock {
            if prepByKey.count >= 128 { prepByKey.removeAll(keepingCapacity: true) }
            prepByKey[key] = prep
        }
    }

    static func lookupPrep(for image: CIImage) -> CinemaEngine.ScenePrep? {
        guard let key = image.properties[prepPropertyKey] as? String else { return nil }
        return prepLock.withLock { prepByKey[key] }
    }

    private static let rec2020Space = CGColorSpace(name: CGColorSpace.extendedLinearITUR_2020)!
    private static let p3LinearSpace = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)!
    private static let analysisContext = CIContext(options: [
        .workingColorSpace: rec2020Space,
        .cacheIntermediates: false,
        .priorityRequestLow: true,
    ])
    private static var analysisCache: [String: ShotAnalysis] = [:]
    private static let analysisLock = NSLock()

    @inline(__always)
    private static func viewfinderDisplayToScene(_ yDisp: Double) -> Double {
        let yc = min(max(yDisp, 1e-6), 0.992)
        let f = min(0.5 * (yc + sqrt(yc * yc + 4.0 * yc * previewTValue)), previewMValue * 0.9995)
        let q = pow(f / previewMValue, 1.0 / previewNValue)
        return previewS0Value * q / max(1.0 - q, 1e-5)
    }

    /// Trimmed viewfinder anchor recorded at shutter press for diagnostics & subtle parity stabilization.
    static func measureViewfinderAnchor(from ungradedFrame: CIImage) -> [Double]? {
        let small = Look.fit(ungradedFrame, 48)
        let b = small.extent.integral
        let w = Int(b.width), h = Int(b.height)
        guard w > 4, h > 4 else { return nil }
        let n = w * h
        var p3RGBA = [Float](repeating: 0, count: n * 4)
        analysisContext.render(small, toBitmap: &p3RGBA, rowBytes: w * 16, bounds: b,
                               format: .RGBAf, colorSpace: p3LinearSpace)

        var samples: [(y: Double, r: Double, g: Double, b: Double)] = []
        samples.reserveCapacity(n)
        for i in 0..<n {
            let pr = max(0.0, Double(p3RGBA[i * 4]))
            let pg = max(0.0, Double(p3RGBA[i * 4 + 1]))
            let pb = max(0.0, Double(p3RGBA[i * 4 + 2]))
            let yDisp = max(0.2289746 * pr + 0.6917385 * pg + 0.0792869 * pb, 1e-6)
            let yScene = viewfinderDisplayToScene(yDisp)
            let sc = yScene / yDisp
            let psR = pr * sc, psG = pg * sc, psB = pb * sc
            let pdR = yScene + previewDesatValue * (psR - yScene)
            let pdG = yScene + previewDesatValue * (psG - yScene)
            let pdB = yScene + previewDesatValue * (psB - yScene)
            let r20R = max(0.0,  0.7538330 * pdR + 0.1985974 * pdG + 0.0475696 * pdB)
            let r20G = max(0.0,  0.0457438 * pdR + 0.9417772 * pdG + 0.0124789 * pdB)
            let r20B = max(0.0, -0.0012103 * pdR + 0.0176017 * pdG + 0.9836086 * pdB)
            let y20 = 0.2627002 * r20R + 0.6779981 * r20G + 0.0593017 * r20B
            samples.append((y20.isFinite ? max(y20, 1e-6) : 1e-6,
                            r20R.isFinite ? r20R : 1e-6,
                            r20G.isFinite ? r20G : 1e-6,
                            r20B.isFinite ? r20B : 1e-6))
        }
        guard samples.count >= 32 else { return nil }
        samples.sort { $0.y < $1.y }
        let lo = Int(0.15 * Double(samples.count - 1))
        let hi = max(lo + 1, Int(0.80 * Double(samples.count - 1)))
        var logR = 0.0, logG = 0.0, logB = 0.0
        for k in lo...hi {
            logR += log(max(samples[k].r, 1e-5))
            logG += log(max(samples[k].g, 1e-5))
            logB += log(max(samples[k].b, 1e-5))
        }
        let cnt = Double(hi - lo + 1)
        let mr = exp(logR / cnt), mg = exp(logG / cnt), mb = exp(logB / cnt)
        guard mr.isFinite && mg.isFinite && mb.isFinite && mr > 1e-5 && mg > 1e-5 && mb > 1e-5 else { return nil }
        return [mr, mg, mb]
    }

    /// Pure scene-linear RAW decoder: ZERO Apple sharpening, detail, contrast, boost, or gamut clipping!
    /// Defaults to `localToneMapAmount = 0.0` (strictly un-flattened linear light!).
    static func makeDecoder(_ url: URL, captureBias: Double = 0, localToneMap: Float = 0.0) -> CIRAWFilter? {
        guard let raw = CIRAWFilter(imageURL: url) else { return nil }
        let savedBaseline = raw.baselineExposure
        raw.isDraftModeEnabled = false
        raw.boostAmount = 0
        raw.boostShadowAmount = 0
        if raw.isLocalToneMapSupported { raw.localToneMapAmount = localToneMap }
        raw.shadowBias = 0
        if raw.isContrastSupported { raw.contrastAmount = 0 }
        if raw.isDetailSupported { raw.detailAmount = 0 }
        if raw.isSharpnessSupported { raw.sharpnessAmount = 0 }
        if raw.isLuminanceNoiseReductionSupported { raw.luminanceNoiseReductionAmount = 0 }
        if raw.isColorNoiseReductionSupported { raw.colorNoiseReductionAmount = 0.25 }
        raw.isGamutMappingEnabled = false
        raw.extendedDynamicRangeAmount = 2
        raw.baselineExposure = 0
        raw.exposure = savedBaseline + Float(captureBias)
        return raw
    }

    private static func readMetadata(_ url: URL, crop: Double) -> (focal35mm: Float, ev100: Double?) {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any],
              let exif = props[kCGImagePropertyExifDictionary as String] as? [String: Any] else {
            return (Float(35.0 * max(1.0, crop)), nil)
        }
        let f35: Float
        if let f = exif[kCGImagePropertyExifFocalLenIn35mmFilm as String] as? Double, f > 5 {
            f35 = Float(f * max(1.0, crop))
        } else {
            f35 = Float(35.0 * max(1.0, crop))
        }
        var ev100: Double? = nil
        if let bv = exif[kCGImagePropertyExifBrightnessValue as String] as? Double {
            ev100 = bv + 3.3
        } else if let fn = exif[kCGImagePropertyExifFNumber as String] as? Double,
                  let t = exif[kCGImagePropertyExifExposureTime as String] as? Double,
                  let isos = exif[kCGImagePropertyExifISOSpeedRatings as String] as? [Double],
                  let iso = isos.first, fn > 0, t > 0, iso > 0 {
            ev100 = log2((fn * fn) / t) - log2(iso / 100.0)
        }
        return (f35, ev100)
    }

    /// True Photometric Scene-Linear Analysis (EXIF EV100-Aware; Zero Apple Smart HDR Copying!).
    static func analyze(_ url: URL, captureBias: Double = 0, crop: Double = 1, vfAnchor: [Double]? = nil) -> ShotAnalysis {
        guard crop.isFinite, crop >= 1, captureBias.isFinite else { return .identity }
        let key = "v\(version)#\(url.path)#\(captureBias)#\(crop)"
        if let hit = analysisLock.withLock({ analysisCache[key] }) { return hit }

        let meta = readMetadata(url, crop: crop)
        guard let probe0 = makeDecoder(url, captureBias: captureBias, localToneMap: 0.0) else { return .identity }
        let probeScale = Float(min(1, 192 * crop / max(probe0.nativeSize.width, probe0.nativeSize.height, 1)))
        probe0.scaleFactor = probeScale
        guard let probeImg0 = probe0.outputImage else { return .identity }
        let cropped0 = centerCrop(probeImg0, crop)

        let prep0 = CinemaEngine.analyzeSceneLinear(cropped0, ev100: meta.ev100, isMono: false)
        // Keep LTM strictly 0.0 on normal, overcast, indoor, and night scenes!
        // Engage gentle ProRAW semantic exposure balancing (0.52) ONLY on genuinely extreme
        // facing-the-sun backlights (> 8.6 EV or p95/p50 > 16 on daylight ProRAW).
        let isPro = Look.isProRAW(url)
        let adaptiveLTM: Float = (isPro && prep0.isExtremeBacklit && !prep0.isNight) ? 0.52 : 0.0

        var finalPrep = prep0
        if adaptiveLTM > 0.01, let probe1 = makeDecoder(url, captureBias: captureBias, localToneMap: adaptiveLTM) {
            probe1.scaleFactor = probeScale
            if let img1 = probe1.outputImage {
                finalPrep = CinemaEngine.analyzeSceneLinear(centerCrop(img1, crop), ev100: meta.ev100, isMono: false)
                finalPrep.isExtremeBacklit = true
            }
        }
        finalPrep.focal35mm = meta.focal35mm
        let result = ShotAnalysis(exposureEV: finalPrep.exposureEV, adaptiveLTM: adaptiveLTM, prep: finalPrep)
        analysisLock.withLock {
            if analysisCache.count >= 64 { analysisCache.removeAll(keepingCapacity: true) }
            analysisCache[key] = result
        }
        return result
    }

    static func develop(_ url: URL, crop: Double, exposure: Double, maxSide: CGFloat?, vfAnchor: [Double]? = nil) -> CIImage? {
        guard crop.isFinite, crop >= 1, exposure.isFinite else { return nil }
        let ext = url.pathExtension.lowercased()
        guard (ext == "dng" || ext == "raw") else {
            guard let img = CIImage(contentsOf: url, options: [.applyOrientationProperty: true]) else { return nil }
            let cropped = centerCrop(img, crop)
            let sized = maxSide.map { Look.fit(cropped, $0) } ?? cropped
            let adapted = diagnosticAdaptedVideo(sized) ?? sized
            var prep = CinemaEngine.analyzeSceneLinear(adapted, ev100: nil, isMono: false)
            prep.exposureEV = 0
            let pKey = "heic#\(url.path)#\(crop)"
            storePrep(prep, forKey: pKey)
            var props = adapted.properties
            props[prepPropertyKey] = pKey
            return adapted.settingProperties(props)
        }

        let analysis = analyze(url, captureBias: exposure, crop: crop, vfAnchor: vfAnchor)
        guard let raw = makeDecoder(url, captureBias: exposure, localToneMap: analysis.adaptiveLTM) else { return nil }
        if let maxSide {
            raw.scaleFactor = Float(min(1, maxSide * crop / max(raw.nativeSize.width, raw.nativeSize.height, 1)))
        }
        guard let image = raw.outputImage else { return nil }
        let cropped = centerCrop(image, crop)
        let pKey = "raw#\(url.path)#\(exposure)#\(crop)"
        storePrep(analysis.prep, forKey: pKey)
        var props = cropped.properties
        props[prepPropertyKey] = pKey
        return cropped.settingProperties(props)
    }

    private static func centerCrop(_ img: CIImage, _ crop: Double) -> CIImage {
        guard crop > 1.001 else { return img }
        let e = img.extent
        let w = (e.width / crop).rounded(), h = (e.height / crop).rounded()
        let x = (e.midX - w / 2).rounded(), y = (e.midY - h / 2).rounded()
        return img.cropped(to: CGRect(x: x, y: y, width: w, height: h))
            .transformed(by: CGAffineTransform(translationX: -x, y: -y))
    }

    private static let adaptVideoToSRGBKernel = CIColorKernel(source: """
    kernel vec4 v3AdaptVideo(__sample px, float vn, float vm, float vt, float vs0, float vdesat) {
        vec3 s = px.rgb;
        vec3 p = max(vec3(dot(s, vec3(0.8224621, 0.1775380, 0.0)),
                          dot(s, vec3(0.0331941, 0.9668058, 0.0)),
                          dot(s, vec3(0.0170827, 0.0723974, 0.9105199))), vec3(0.0));
        float yDisp = max(dot(p, vec3(0.2289746, 0.6917385, 0.0792869)), 0.000001);
        float yc = min(yDisp, 0.992);
        float f = min(0.5 * (yc + sqrt(yc * yc + 4.0 * yc * vt)), vm * 0.9995);
        float q = pow(f / vm, 1.0 / vn);
        float yScene = vs0 * q / max(1.0 - q, 0.00001);
        vec3 pScene = p * (yScene / yDisp);
        vec3 pDesat = vec3(yScene) + vdesat * (pScene - vec3(yScene));
        vec3 outS = vec3(dot(pDesat, vec3( 1.2249402, -0.2249402,  0.0000000)),
                         dot(pDesat, vec3(-0.0420570,  1.0420570,  0.0000000)),
                         dot(pDesat, vec3(-0.0196376, -0.0786360,  1.0982736)));
        return vec4(outS, px.a);
    }
    """)

    static func diagnosticAdaptedVideo(_ frame: CIImage) -> CIImage? {
        adaptVideoToSRGBKernel?.apply(extent: frame.extent, arguments: [
            frame, Float(previewNValue), Float(previewMValue), Float(previewTValue), Float(previewS0Value), Float(previewDesatValue),
        ])
    }

    private static let prepareAndShapeFallbackKernel = CIColorKernel(source: """
    kernel vec4 v3PrepFallback(__sample px, float gain, float warmth, float saturation, float contrast,
                               float video, float vn, float vm, float vt, float vs0, float vdesat) {
        vec3 s = px.rgb;
        vec3 r20;
        if (video > 0.5) {
            vec3 p = max(vec3(dot(s, vec3(0.8224621, 0.1775380, 0.0)),
                              dot(s, vec3(0.0331941, 0.9668058, 0.0)),
                              dot(s, vec3(0.0170827, 0.0723974, 0.9105199))), vec3(0.0));
            float yDisp = max(dot(p, vec3(0.2289746, 0.6917385, 0.0792869)), 0.000001);
            float yc = min(yDisp, 0.992);
            float f = min(0.5 * (yc + sqrt(yc * yc + 4.0 * yc * vt)), vm * 0.9995);
            float q = pow(f / vm, 1.0 / vn);
            float yScene = vs0 * q / max(1.0 - q, 0.00001);
            vec3 pScene = p * (yScene / yDisp);
            vec3 pDesat = vec3(yScene) + vdesat * (pScene - vec3(yScene));
            r20 = vec3(dot(pDesat, vec3( 0.7538330, 0.1985974, 0.0475696)),
                       dot(pDesat, vec3( 0.0457438, 0.9417772, 0.0124789)),
                       dot(pDesat, vec3(-0.0012103, 0.0176017, 0.9836086)));
        } else {
            r20 = vec3(dot(s, vec3(0.6274039, 0.3292830, 0.0433131)),
                       dot(s, vec3(0.0690973, 0.9195404, 0.0113623)),
                       dot(s, vec3(0.0163914, 0.0880133, 0.8955953)));
        }
        r20 *= gain * vec3(exp2(0.3 * warmth), 1.0, exp2(-0.3 * warmth));
        float y = max(0.0, dot(r20, vec3(0.2627002, 0.6779981, 0.0593017)));
        r20 = vec3(y) + saturation * (r20 - vec3(y));
        if (contrast != 0.0 && y > 0.000001) {
            r20 *= pow(y / 0.18, 2.2 * contrast);
        }
        vec3 sh = (log2(max(r20, vec3(0.0000001)) / 0.18) + 10.0) / 17.0;
        return vec4(clamp(sh, 0.0, 1.0), px.a);
    }
    """)

    private static let finishFastFallbackKernel = CIColorKernel(source: """
    kernel vec4 v3FinishFast(__sample px) {
        vec3 e = clamp(px.rgb, 0.0, 1.0);
        vec3 p = mix(e / 12.92, pow((e + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), e));
        return vec4(dot(p, vec3( 1.2249402, -0.2249402,  0.0000000)),
                    dot(p, vec3(-0.0420570,  1.0420570,  0.0000000)),
                    dot(p, vec3(-0.0196376, -0.0786360,  1.0982736)), px.a);
    }
    """)

    /// Unified V3 Rendering Entry Point (Stills, Darkroom Editor, 60fps Live Viewfinder & Video).
    static func render(
        _ profile: Profile,
        _ image: CIImage,
        exposure: Double,
        warmth: Double,
        saturation: Double,
        contrast: Double,
        skyLight: Double = 0.0,
        subjectLight: Double = 0.0,
        groundLight: Double = 0.0,
        focusPoint: [Double]? = nil,
        subjectMask: CIImage? = nil,
        grainSeed: UInt32? = nil,
        video: Bool = false,
        fast: Bool = false,
        focalMM: Double? = nil
    ) -> CIImage? {
        guard exposure.isFinite, warmth.isFinite, saturation.isFinite, contrast.isFinite, abs(exposure) < 8 else { return nil }

        var prep: CinemaEngine.ScenePrep
        if video {
            prep = CinemaEngine.currentViewfinderPrep(isMono: profile.isMono)
            if let focalMM { prep.focal35mm = Float(focalMM) }
        } else if let stored = lookupPrep(for: image) {
            prep = stored
            prep.isMono = profile.isMono
            if let focalMM { prep.focal35mm = Float(focalMM) }
        } else {
            prep = .identity
            prep.isMono = profile.isMono
            if let focalMM { prep.focal35mm = Float(focalMM) }
        }

        let masks = CinemaEngine.LightMasks(
            skyEV: Float(skyLight),
            subjectEV: Float(subjectLight),
            groundEV: Float(groundLight),
            focusX: Float(focusPoint?.first ?? 0.5),
            focusY: Float((focusPoint?.count ?? 0) >= 2 ? focusPoint![1] : 0.46),
            subjectMaskImage: subjectMask
        )

        if let rendered = CinemaEngine.render(
            profile: profile,
            image: image,
            prep: prep,
            masks: masks,
            exposure: exposure,
            warmth: warmth,
            saturation: saturation,
            contrast: contrast,
            grainSeed: grainSeed ?? 20261205,
            video: video,
            fast: fast
        ) {
            return rendered
        }

        // Safe Core Image fallback if Metal is unavailable
        let w = profile.isMono ? 0.0 : warmth
        let s = profile.isMono ? 1.0 : saturation
        guard let shaped = prepareAndShapeFallbackKernel?.apply(extent: image.extent, arguments: [
            image, Float(exp2((video ? 0.0 : prep.exposureEV) + exposure)), Float(w), Float(s), Float(contrast),
            video ? 1.0 : 0.0,
            Float(previewNValue), Float(previewMValue), Float(previewTValue), Float(previewS0Value), Float(previewDesatValue),
        ]) else { return nil }
        let dim = (video || fast) ? previewDimension : dimension
        let graded = shaped.applyingFilter("CIColorCube", parameters: [
            "inputCubeDimension": dim,
            "inputCubeData": spectralCubeNSData(for: profile, dimension: dim),
        ])
        return finishFastFallbackKernel?.apply(extent: graded.extent, arguments: [graded])
    }
}
