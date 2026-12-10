import Accelerate
import Combine
import CoreImage
@preconcurrency import CoreVideo
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers
import Vision
import os
#if canImport(QuartzCore)
import QuartzCore
#endif

// =============================================================================
// BetterCam V6 — Professional Adaptive Photographic Color Grading Engine
// =============================================================================
// Architecture:
//   Stage 0: Clean unclipped Extended Linear Rec.2020 RAW decode (via CIRAWFilter, LTM=0)
//   Stage 1: On-device 512px Scene Understanding + Apple Vision (faces + saliency) +
//            Spatial Sky / Neutral / Illumination analysis -> persistent `V6GradePlan`
//   Stage 2: Image-Aware Primary Grade (highlight-safe exposure + localized shade cast cleanup)
//   Stage 3: 7-Zone Edge-Aware Guided-Filter Tone Equalizer + Spatial Sky/Subject Exposure
//   Stage 4: Unified Scene-to-Display Photographic Print DRT (AgX Inset -> Michaelis-Menten ->
//            Delayed Outset -> Display P3 -> OKLab; or panchromatic Silver monochrome)
//   Stage 5: Cullen Kelly Scene-Adaptive Contrast + 6-Family Selective OKLab Color Separation +
//            Spatial Sky/Skin/Neutral Context + Daylight-Adapted Atmospheric Crossover
//   Stage 6: Tile-Invariant Guided OKLab Midtone Micro-Contrast + PCG Grain + Exact ACES-2 P3
//            Soft-Knee Gamut Containment + Native-Resolution Tiled Metal Export (JPEG & 10-bit HEIF)
//   Preview: Color-Managed Zero-Copy Async Adaptive Viewfinder (dynamic YCbCr matrix/range,
//            ~5 Hz temporally-smoothed live GradePlan, de-duplicated Display P3 look intent)
// =============================================================================

@MainActor
final class PhotoEngineV6Status: ObservableObject {
    static let shared = PhotoEngineV6Status()
    @Published private(set) var lastError: String? = nil
    @Published private(set) var lastRenderSummary: String = ""

    func reportError(_ message: String) { lastError = message }
    func clearError() { if lastError != nil { lastError = nil } }
    func recordRender(_ summary: String) { lastRenderSummary = summary }
}

/// Canonical, persistent, inspectable image-specific grading decision plan.
/// Persisted inside `Recipe.gradePlan` so preview, still, gallery, and export share one intent.
struct V6GradePlan: Codable, Equatable {
    var version: Int = 6
    var creativeLookID: String
    var sceneRegime: String
    var globalExposureEV: Float
    var shadeCoolCleanup: Float
    var shadeCastA: Float
    var shadeCastB: Float
    var contrastRatio: Float
    var tonalPivot: Float
    var blackAnchorDepth: Float
    var highlightShoulderW: Float
    var zoneEV: [Float]                  // 7 smooth Gaussian tonal zones at [-4,-2.6,-1.3,0,+1.3,+2.6,+4] EV
    var pivotLog2: Float
    var skyExposureEV: Float
    var skyChromaScale: Float
    var skyTargetHueDeg: Float
    var skyConfidence: Float
    var skyThresholdY: Float
    var isTwilightSky: Bool
    var subjectExposureEV: Float
    var subjectContrastBoost: Float
    var subjectConfidence: Float
    var neutralProtectionStrength: Float
    var daylightLookAdaptation: Float
    var microContrastGain: Float
    var daylightConfidence: Float
    var harshSunShadeConfidence: Float
    var overcastFlatConfidence: Float
    var twilightConfidence: Float
    var nightConfidence: Float
    var drStops: Float
    var sunShadeSpreadEV: Float
    var noiseRisk: Float
    var iso: Float
    var baselineExposure: Float
    var decoderVersion: String?
    var sourceKind: String?
    var asShotTemperature: Float?
    var asShotTint: Float?
}

enum PhotoEngineV6 {
    static let version = "6.0-adaptive"
    static let recipeEngineID = 7
    private static let log = Logger(subsystem: "bettercam", category: "v6")

    // MARK: - Build Configuration & Runtime Activation

    /// Active when compiled with the `BetterCam V6 Adaptive` build configuration (`BETTERCAM_V6_ADAPTIVE`).
    static var compiledAdaptiveBuild: Bool {
        #if BETTERCAM_V6_ADAPTIVE
        return true
        #else
        return false
        #endif
    }

    static var isActive: Bool {
        if PhotographicPrint.isActive { return true }
        if compiledAdaptiveBuild {
            return !UserDefaults.standard.bool(forKey: "v6-force-off")
        }
        return UserDefaults.standard.string(forKey: "render-engine")?.lowercased() == "v6"
    }

    static var hudBadge: String {
        if PhotographicPrint.isActive { return "STUDIO" }
        return compiledAdaptiveBuild ? "V6 ADAPTIVE" : "V6"
    }

    // MARK: - Seven Rebuilt V6 Creative Looks

    enum LookID: String, CaseIterable, Identifiable {
        case azure      = "v6.azure"
        case chrome     = "v6.chrome"
        case riviera    = "v6.riviera"
        case chroma     = "v6.chroma"
        case afterHours = "v6.afterhours"
        case blueHour   = "v6.bluehour"
        case silver     = "v6.silver"

        static var catalogCases: [LookID] {
            [.azure, .chrome, .riviera, .chroma, .afterHours, .blueHour, .silver]
        }

        case printAzure      = "v7.azure"
        case printChrome     = "v7.chrome"
        case printRiviera    = "v7.riviera"
        case printChroma     = "v7.chroma"
        case printAfterHours = "v7.afterhours"
        case printBlueHour   = "v7.bluehour"
        case printSilver     = "v7.silver"

        static let printCatalog: [Self] = [
            .printAzure, .printChrome, .printRiviera, .printChroma, .printAfterHours, .printBlueHour, .printSilver
        ]
        var printIndex: Int32 { Self.printCatalog.firstIndex(of: self).map { Int32($0 + 1) } ?? 0 }
        var isPrint: Bool { printIndex != 0 }
        private var legacy: Self {
            Self(rawValue: rawValue.replacingOccurrences(of: "v7.", with: "v6.")) ?? self
        }
        var recipeEngine: Int { isPrint ? PhotographicPrint.engineID : PhotoEngineV6.recipeEngineID }

        static func cameraLook(_ id: String) -> LookID {
            let legacy = (resolve(id) ?? .azure).legacy
            guard PhotographicPrint.isActive else { return legacy }
            return LookID(rawValue: legacy.rawValue.replacingOccurrences(of: "v6.", with: "v7.")) ?? .printAzure
        }

        static var defaultLook: LookID { .azure }
        var id: String { rawValue }
        var isMono: Bool { legacy == .silver }
        var isNightLook: Bool { legacy == .afterHours || legacy == .blueHour }
        var enablesHalation: Bool { legacy == .afterHours }

        var name: String {
            switch self {
            case .printAzure, .printChrome, .printRiviera, .printChroma, .printAfterHours, .printBlueHour, .printSilver:
                return legacy.name
            case .azure:      return "Azure"
            case .chrome:     return "Chrome"
            case .riviera:    return "Riviera"
            case .chroma:     return "Chroma"
            case .afterHours: return "After Hours"
            case .blueHour:   return "Blue Hour"
            case .silver:     return "Silver"
            }
        }

        var fullName: String {
            switch self {
            case .printAzure, .printChrome, .printRiviera, .printChroma, .printAfterHours, .printBlueHour, .printSilver:
                return legacy.fullName
            case .azure:      return "Azure Adaptive"
            case .chrome:     return "Mineral Chrome"
            case .riviera:    return "Riviera Editorial"
            case .chroma:     return "Chroma Jewel"
            case .afterHours: return "After Hours Cinema"
            case .blueHour:   return "Blue Hour Twilight"
            case .silver:     return "Silver Monochrome"
            }
        }

        var intent: LookIntent {
            switch self {
            case .printAzure, .printChrome, .printRiviera, .printChroma, .printAfterHours, .printBlueHour, .printSilver:
                return legacy.intent
            case .azure:
                // Refs 2, 10, 14, 18 — Premium cool cinematic editorial (Default)
                return LookIntent(
                    isMono: false, exposureBiasEV: 0.06, contrastMul: 1.10, blackToeAdd: 0.032, shadowMidLift: 0.0,
                    highlightCoolA: -0.0014, highlightCoolB: -0.0038,
                    skyDensityEV: -0.34, skyTargetHueDeg: 248, skyHuePullStrength: 0.36, skyChromaMul: 1.20,
                    neutralGuardFloor: 0.88,
                    hueShiftDeg: (-4, -2, -3, 8, 4, 3),
                    chromaMul:   (1.18, 1.06, 0.98, 1.10, 1.22, 1.24),
                    lumShift:    (0.014, 0.014, 0.010, -0.020, 0.008, -0.018),
                    sunLeafWarmShift: 0.0,
                    shadowTintA: -0.0022, shadowTintB: -0.0050, midTintA: -0.0008, midTintB: -0.0022,
                    isNightLook: false, enablesHalation: false, grainAmount: 0.0, microContrastMul: 1.12,
                    monoSkyDarken: 0, monoSkinLift: 0, monoWarmBoost: 0
                )
            case .chrome:
                // Refs 15, 16, 17, 18, 19 — Mineral editorial documentary
                return LookIntent(
                    isMono: false, exposureBiasEV: -0.02, contrastMul: 1.18, blackToeAdd: 0.055, shadowMidLift: -0.004,
                    highlightCoolA: -0.0026, highlightCoolB: 0.0026,
                    skyDensityEV: -0.36, skyTargetHueDeg: 224, skyHuePullStrength: 0.45, skyChromaMul: 0.80,
                    neutralGuardFloor: 0.84,
                    hueShiftDeg: (-5, -5, -8, 16, -5, -12),
                    chromaMul:   (1.22, 0.86, 0.72, 0.86, 0.98, 0.82),
                    lumShift:    (0.010, -0.004, -0.010, -0.028, -0.012, -0.024),
                    sunLeafWarmShift: 0.0,
                    shadowTintA: -0.0048, shadowTintB: -0.0014, midTintA: -0.0022, midTintB: 0.0008,
                    isNightLook: false, enablesHalation: false, grainAmount: 0.0, microContrastMul: 1.24,
                    monoSkyDarken: 0, monoSkinLift: 0, monoWarmBoost: 0
                )
            case .riviera:
                // Refs 1, 3, 7, 10, 13 — Sunlit Mediterranean editorial (zero electric cyan sky, luminous ivory!)
                return LookIntent(
                    isMono: false, exposureBiasEV: 0.10, contrastMul: 1.12, blackToeAdd: 0.036, shadowMidLift: 0.004,
                    highlightCoolA: 0.0024, highlightCoolB: 0.0112,
                    skyDensityEV: -0.45, skyTargetHueDeg: 232, skyHuePullStrength: 0.36, skyChromaMul: 1.14,
                    neutralGuardFloor: 0.80,
                    hueShiftDeg: (5, 3, -4, 12, -7, -10),
                    chromaMul:   (1.24, 1.18, 1.10, 1.10, 1.24, 1.14),
                    lumShift:    (0.020, 0.022, 0.018, 0.006, 0.014, -0.016),
                    sunLeafWarmShift: 0.55,
                    shadowTintA: -0.0026, shadowTintB: -0.0010, midTintA: 0.0018, midTintB: 0.0062,
                    isNightLook: false, enablesHalation: false, grainAmount: 0.0, microContrastMul: 1.10,
                    monoSkyDarken: 0, monoSkinLift: 0, monoWarmBoost: 0
                )
            case .chroma:
                // Refs 4, 7, 9, 11, 16 — Expressive luminous jewel-tone color + two-tier foliage
                return LookIntent(
                    isMono: false, exposureBiasEV: 0.08, contrastMul: 1.14, blackToeAdd: 0.035, shadowMidLift: 0.002,
                    highlightCoolA: -0.0004, highlightCoolB: 0.0022,
                    skyDensityEV: -0.42, skyTargetHueDeg: 244, skyHuePullStrength: 0.28, skyChromaMul: 1.24,
                    neutralGuardFloor: 0.88,
                    hueShiftDeg: (-2, 2, -2, 5, -5, 2),
                    chromaMul:   (1.32, 1.28, 1.24, 1.26, 1.30, 1.28),
                    lumShift:    (0.024, 0.024, 0.022, -0.014, 0.008, -0.020),
                    sunLeafWarmShift: 1.00,
                    shadowTintA: -0.0020, shadowTintB: -0.0028, midTintA: 0.0, midTintB: 0.0012,
                    isNightLook: false, enablesHalation: false, grainAmount: 0.0, microContrastMul: 1.16,
                    monoSkyDarken: 0, monoSkinLift: 0, monoWarmBoost: 0
                )
            case .afterHours:
                // Refs 5, 6, 8, 12 — Dedicated cinematic night photography (daylight-adapted + neutral concrete protected!)
                return LookIntent(
                    isMono: false, exposureBiasEV: 0.02, contrastMul: 1.15, blackToeAdd: 0.048, shadowMidLift: 0.004,
                    highlightCoolA: 0.0028, highlightCoolB: 0.0060,
                    skyDensityEV: -0.45, skyTargetHueDeg: 222, skyHuePullStrength: 0.42, skyChromaMul: 1.08,
                    neutralGuardFloor: 0.90,
                    hueShiftDeg: (4, 3, -4, 16, -8, -16),
                    chromaMul:   (1.30, 1.24, 1.14, 0.96, 1.26, 1.14),
                    lumShift:    (0.030, 0.026, 0.024, -0.020, 0.008, -0.020),
                    sunLeafWarmShift: 0.0,
                    shadowTintA: -0.0200, shadowTintB: -0.0150, midTintA: -0.0095, midTintB: -0.0070,
                    isNightLook: true, enablesHalation: true, grainAmount: 0.006, microContrastMul: 1.08,
                    monoSkyDarken: 0, monoSkinLift: 0, monoWarmBoost: 0
                )
            case .blueHour:
                // Refs 14, 20 — Atmospheric cobalt twilight (pure cobalt/cerulean + golden reflections, distinct from After Hours!)
                return LookIntent(
                    isMono: false, exposureBiasEV: -0.08, contrastMul: 1.10, blackToeAdd: 0.034, shadowMidLift: 0.005,
                    highlightCoolA: 0.0014, highlightCoolB: 0.0065,
                    skyDensityEV: -0.38, skyTargetHueDeg: 254, skyHuePullStrength: 0.55, skyChromaMul: 1.32,
                    neutralGuardFloor: 0.86,
                    hueShiftDeg: (3, 4, -2, 10, 12, 6),
                    chromaMul:   (1.16, 1.24, 1.28, 0.90, 1.10, 1.38),
                    lumShift:    (0.020, 0.028, 0.034, -0.016, -0.008, -0.018),
                    sunLeafWarmShift: 0.0,
                    shadowTintA: -0.0010, shadowTintB: -0.0270, midTintA: -0.0012, midTintB: -0.0185,
                    isNightLook: true, enablesHalation: false, grainAmount: 0.003, microContrastMul: 1.06,
                    monoSkyDarken: 0, monoSkinLift: 0, monoWarmBoost: 0
                )
            case .silver:
                // Luxury editorial monochrome (panchromatic warm-filter + pixel-exact spatial sky darkening + silver-gelatin contrast)
                return LookIntent(
                    isMono: true, exposureBiasEV: 0.06, contrastMul: 1.20, blackToeAdd: 0.055, shadowMidLift: 0.0,
                    highlightCoolA: 0, highlightCoolB: 0,
                    skyDensityEV: -0.72, skyTargetHueDeg: 245, skyHuePullStrength: 0, skyChromaMul: 0,
                    neutralGuardFloor: 1.0,
                    hueShiftDeg: (0, 0, 0, 0, 0, 0),
                    chromaMul:   (0, 0, 0, 0, 0, 0),
                    lumShift:    (0, 0, 0, 0, 0, 0),
                    sunLeafWarmShift: 0.0,
                    shadowTintA: 0, shadowTintB: 0, midTintA: 0, midTintB: 0,
                    isNightLook: false, enablesHalation: false, grainAmount: 0.007, microContrastMul: 1.34,
                    monoSkyDarken: 0.44, monoSkinLift: 0.20, monoWarmBoost: 0.16
                )
            }
        }

        static func resolve(_ id: String, strict: Bool = false) -> LookID? {
            if let exact = LookID(rawValue: id) { return exact }
            if strict { return nil }
            let low = id.lowercased()
            if low.hasSuffix("silver") || low.hasSuffix("mono") || low.hasSuffix("noir") { return .silver }
            if low.hasSuffix("bluehour") || low.hasSuffix("twilight") { return .blueHour }
            if low.hasSuffix("afterhours") || low.hasSuffix("800t") || low.hasSuffix("neon") { return .afterHours }
            if low.hasSuffix("chroma") || low.hasSuffix("velvia") || low.hasSuffix("jewel") { return .chroma }
            if low.hasSuffix("riviera") || low.hasSuffix("koda") { return .riviera }
            if low.hasSuffix("chrome") || low.hasSuffix("slate") { return .chrome }
            return .azure
        }
    }

    struct LookIntent {
        let isMono: Bool
        let exposureBiasEV: Float
        let contrastMul: Float
        let blackToeAdd: Float
        let shadowMidLift: Float
        let highlightCoolA: Float
        let highlightCoolB: Float
        let skyDensityEV: Float
        let skyTargetHueDeg: Float
        let skyHuePullStrength: Float
        let skyChromaMul: Float
        let neutralGuardFloor: Float
        let hueShiftDeg: (Float, Float, Float, Float, Float, Float)
        let chromaMul:   (Float, Float, Float, Float, Float, Float)
        let lumShift:    (Float, Float, Float, Float, Float, Float)
        let sunLeafWarmShift: Float
        let shadowTintA: Float
        let shadowTintB: Float
        let midTintA: Float
        let midTintB: Float
        let isNightLook: Bool
        let enablesHalation: Bool
        let grainAmount: Float
        let microContrastMul: Float
        let monoSkyDarken: Float
        let monoSkinLift: Float
        let monoWarmBoost: Float
    }

    // MARK: - Telemetry & Prepared Scene State

    struct PreparedScene {
        let plan: V6GradePlan
        let pw: Int
        let ph: Int
        let baseA: [Float]
        let baseB: [Float]
        let skyEnvelope: [Float]
        let subjectMask: [Float]
        let neutralMap: [Float]
        let halationMap: [Float]
        let halationOuter: [Float]
        let bloomMap: [Float]
        let meta: PhotoEngineV5.DecoderMetadata
    }

    struct RenderTelemetry {
        let lookID: LookID
        let plan: V6GradePlan
        let tilesRendered: Int
        let renderSeconds: Double
        let outputSource: String
    }

    static let workingRec2020 = CGColorSpace(name: CGColorSpace.extendedLinearITUR_2020)!
    static let outputDisplayP3 = CGColorSpace(name: CGColorSpace.displayP3)!
    private static let srgbSpace = CGColorSpace(name: CGColorSpace.sRGB)!
    private static let lumaR20: (Float, Float, Float) = (0.26270021, 0.67799807, 0.05930172)

    private static let cacheLock = NSLock()
    private static var preparedCache: [String: PreparedScene] = [:]
    private static var lastTelemetryLock = NSLock()
    private static var _lastTelemetry: RenderTelemetry?

    static var lastRenderTelemetry: RenderTelemetry? { lastTelemetryLock.withLock { _lastTelemetry } }
    static var lastGradePlan: V6GradePlan? { lastTelemetryLock.withLock { _lastTelemetry?.plan } }

    static func clearCaches() {
        cacheLock.withLock { preparedCache.removeAll() }
    }

    static func purgeMemory() {
        clearCaches()
        MetalRuntime.shared?.purgeTilePool()
    }

    static func warm() {
        _ = MetalRuntime.shared
    }

    // MARK: - Fast Math & Guided Filter Helpers (CPU Float32, < 8ms on 512px)

    @inline(__always) private static func clamp(_ x: Float, _ lo: Float, _ hi: Float) -> Float { max(lo, min(hi, x)) }
    @inline(__always) private static func smoothstep(_ e0: Float, _ e1: Float, _ x: Float) -> Float {
        let t = clamp((x - e0) / (e1 - e0), 0, 1)
        return t * t * (3 - 2 * t)
    }
    @inline(__always) private static func mix(_ a: Float, _ b: Float, _ t: Float) -> Float { a + (b - a) * t }
    @inline(__always) private static func srgbOETF(_ x: Float) -> Float {
        let c = clamp(x, 0, 1)
        return c <= 0.0031308 ? 12.92 * c : 1.055 * powf(c, 1.0 / 2.4) - 0.055
    }
    @inline(__always) private static func containR20NonNegative(_ r: Float, _ g: Float, _ b: Float) -> (Float, Float, Float) {
        let mn = min(r, min(g, b))
        if mn >= 0 { return (r, g, b) }
        let y = max(0, r * lumaR20.0 + g * lumaR20.1 + b * lumaR20.2)
        if y <= 1e-7 { return (0, 0, 0) }
        let t = y / (y - mn)
        return (max(0, y + t * (r - y)), max(0, y + t * (g - y)), max(0, y + t * (b - y)))
    }
    @inline(__always) private static func r20ToP3(_ r: Float, _ g: Float, _ b: Float) -> (Float, Float, Float) {
        (
             1.34357825 * r - 0.28217967 * g - 0.06139858 * b,
            -0.06529745 * r + 1.07578792 * g - 0.01049046 * b,
             0.00282179 * r - 0.01959849 * g + 1.01677671 * b
        )
    }
    @inline(__always) private static func p3ToOKLab(_ r: Float, _ g: Float, _ b: Float) -> (Float, Float, Float) {
        let l = 0.48139535 * r + 0.46211163 * g + 0.05649302 * b
        let m = 0.22883604 * r + 0.65322006 * g + 0.11794390 * b
        let s = 0.08481202 * r + 0.22541096 * g + 0.68977702 * b
        let l_ = cbrtf(max(l, 0)), m_ = cbrtf(max(m, 0)), s_ = cbrtf(max(s, 0))
        return (
             0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
             1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
             0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
        )
    }

    private static func pct(_ sorted: [Float], _ q: Double) -> Float {
        guard !sorted.isEmpty else { return 0 }
        return sorted[min(sorted.count - 1, max(0, Int(Double(sorted.count - 1) * q)))]
    }

    private static func boxBlur2D(_ src: [Float], width w: Int, height h: Int, radius r: Int) -> [Float] {
        guard r > 0, w > 0, h > 0 else { return src }
        let kSize = Double(2 * r + 1)
        var horiz = [Float](repeating: 0, count: w * h)
        var prefix = [Double](repeating: 0, count: max(w, h) + 2 * r + 1)
        for y in 0..<h {
            let row = y * w; prefix[0] = 0
            for i in 0..<(w + 2 * r) { prefix[i + 1] = prefix[i] + Double(src[row + max(0, min(w - 1, i - r))]) }
            for x in 0..<w { horiz[row + x] = Float((prefix[x + 2 * r + 1] - prefix[x]) / kSize) }
        }
        var out = [Float](repeating: 0, count: w * h)
        for x in 0..<w {
            prefix[0] = 0
            for i in 0..<(h + 2 * r) { prefix[i + 1] = prefix[i] + Double(horiz[max(0, min(h - 1, i - r)) * w + x]) }
            for y in 0..<h { out[y * w + x] = Float((prefix[y + 2 * r + 1] - prefix[y]) / kSize) }
        }
        return out
    }

    private static func guidedFilter(I: [Float], p: [Float], width w: Int, height h: Int, radius r: Int, eps: Float) -> (meanA: [Float], meanB: [Float], q: [Float]) {
        let n = w * h
        let meanI = boxBlur2D(I, width: w, height: h, radius: r)
        let meanP = boxBlur2D(p, width: w, height: h, radius: r)
        var II = [Float](repeating: 0, count: n), IP = [Float](repeating: 0, count: n)
        for i in 0..<n { II[i] = I[i] * I[i]; IP[i] = I[i] * p[i] }
        let meanII = boxBlur2D(II, width: w, height: h, radius: r)
        let meanIP = boxBlur2D(IP, width: w, height: h, radius: r)
        var a = [Float](repeating: 0, count: n), b = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let varI = max(meanII[i] - meanI[i] * meanI[i], 0)
            let ai = (meanIP[i] - meanI[i] * meanP[i]) / (varI + eps)
            a[i] = ai; b[i] = meanP[i] - ai * meanI[i]
        }
        let meanA = boxBlur2D(a, width: w, height: h, radius: r)
        let meanB = boxBlur2D(b, width: w, height: h, radius: r)
        var q = [Float](repeating: 0, count: n)
        for i in 0..<n { q[i] = meanA[i] * I[i] + meanB[i] }
        return (meanA, meanB, q)
    }

    // MARK: - Stage 1: On-Device Scene Understanding + Vision + GradePlan

    private static func runVisionSubjectMask(srgbProxy: [UInt8], width w: Int, height h: Int) -> (mask: [Float], faceConf: Float, salConf: Float) {
        let n = w * h
        var mask = [Float](repeating: 0, count: n)
        let data = Data(srgbProxy)
        guard let provider = CGDataProvider(data: data as CFData),
              let cg = CGImage(
                width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                space: srgbSpace,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
              ) else { return (mask, 0, 0) }

        let handler = VNImageRequestHandler(cgImage: cg, options: [:])
        let faceReq = VNDetectFaceRectanglesRequest()
        let salReq = VNGenerateAttentionBasedSaliencyImageRequest()
        try? handler.perform([faceReq, salReq])

        var faceConf: Float = 0
        if let faces = faceReq.results, !faces.isEmpty {
            faceConf = min(1.0, Float(faces.count) * 0.85)
            for f in faces {
                let bb = f.boundingBox
                let cx = Float(bb.midX) * Float(w), cy = Float(1.0 - bb.midY) * Float(h)
                let rx = max(Float(bb.width) * Float(w) * 0.95, 16.0)
                let ry = max(Float(bb.height) * Float(h) * 1.15, 16.0)
                for y in 0..<h {
                    let dy = (Float(y) - cy) / ry; if dy * dy > 4.0 { continue }
                    for x in 0..<w {
                        let dx = (Float(x) - cx) / rx
                        let d2 = dx * dx + dy * dy
                        if d2 < 4.0 { let v = expf(-0.5 * d2); if v > mask[y * w + x] { mask[y * w + x] = v } }
                    }
                }
            }
        }
        var salConf: Float = 0
        if let salObs = salReq.results?.first as? VNSaliencyImageObservation {
            let pb = salObs.pixelBuffer
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            let sw = CVPixelBufferGetWidth(pb), sh = CVPixelBufferGetHeight(pb), bpr = CVPixelBufferGetBytesPerRow(pb)
            if let base = CVPixelBufferGetBaseAddress(pb), CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_OneComponent32Float {
                var maxS: Float = 0
                for y in 0..<sh {
                    let row = base.advanced(by: y * bpr).assumingMemoryBound(to: Float.self)
                    for x in 0..<sw { if row[x] > maxS { maxS = row[x] } }
                }
                if maxS > 0.25 {
                    salConf = clamp((maxS - 0.25) / 0.55, 0, 1) * 0.65
                    for y in 0..<h {
                        let sy = min(sh - 1, Int(Float(y) / Float(h) * Float(sh)))
                        let row = base.advanced(by: sy * bpr).assumingMemoryBound(to: Float.self)
                        for x in 0..<w {
                            let sx = min(sw - 1, Int(Float(x) / Float(w) * Float(sw)))
                            let sv = smoothstep(0.32, 0.85, row[sx]) * 0.55
                            if sv > mask[y * w + x] { mask[y * w + x] = sv }
                        }
                    }
                }
            }
            CVPixelBufferUnlockBaseAddress(pb, .readOnly)
        }
        return (boxBlur2D(mask, width: w, height: h, radius: max(4, min(w, h) / 40)), faceConf, salConf)
    }

    private static func estimateSkyEnvelope(
        r20: [Float], Y: [Float], p50: Float, p90: Float, isDimScene: Bool, width w: Int, height h: Int
    ) -> (envelope: [Float], skyMaskProxy: [Float], skyConf: Float, meanSkyY: Float, skyThreshY: Float, isTwilightSky: Bool) {
        let n = w * h
        let skyThreshY = max(p50 * (isDimScene ? 0.65 : 1.05), isDimScene ? 0.008 : 0.07)
        var rawBlue = [Float](repeating: 0, count: n)
        var rawTwi = [Float](repeating: 0, count: n)

        for y in 0..<h {
            let yn = Float(y) / Float(max(1, h - 1))
            let posPrior = 1.0 - smoothstep(0.45, 0.78, yn)
            if posPrior <= 0.001 { continue }
            for x in 0..<w {
                let idx = y * w + x
                let r = max(r20[idx * 4], 0), g = max(r20[idx * 4 + 1], 0), b = max(r20[idx * 4 + 2], 0)
                let lum = Y[idx]
                let sum = r + g + b + 1e-5
                let bn = b / sum, rn = r / sum, gn = g / sum
                let blueDom = smoothstep(0.032, 0.125, bn - rn) * smoothstep(-0.02, 0.055, bn - gn * 0.88)
                let lumCue = smoothstep(skyThreshY * 0.65, skyThreshY * 1.65, lum)
                rawBlue[idx] = posPrior * blueDom * lumCue

                if isDimScene && yn < 0.56 {
                    let twiPos = 1.0 - smoothstep(0.32, 0.56, yn)
                    let coolHint = smoothstep(-0.015, 0.045, bn - rn)
                    rawTwi[idx] = twiPos * coolHint * smoothstep(p50 * 0.55, max(p50 * 1.4, 0.012), lum)
                }
            }
        }
        var sumBlue: Float = 0, sumTwi: Float = 0
        for i in 0..<n { sumBlue += rawBlue[i]; sumTwi += rawTwi[i] }
        let useTwilight = isDimScene && (sumTwi > sumBlue * 1.35) && (sumTwi / Float(n) > 0.08)
        let rawSky = useTwilight ? rawTwi : rawBlue

        var conn = [Float](repeating: 0, count: n)
        for x in 0..<w { conn[x] = rawSky[x] }
        for y in 1..<h {
            let row = y * w, prev = (y - 1) * w
            for x in 0..<w {
                let above = max(conn[prev + x], max(conn[prev + max(0, x - 1)], conn[prev + min(w - 1, x + 1)]))
                conn[row + x] = max(rawSky[row + x] * max(above, y < h / 10 ? 1.0 : 0.0), above * 0.92 * (y < Int(Float(h) * 0.55) ? 1.0 : 0.0))
            }
        }
        for y in 0..<Int(Float(h) * 0.65) {
            let row = y * w
            var run: Float = 0
            for x in 0..<w { run = max(conn[row + x], run * 0.965); conn[row + x] = max(conn[row + x], run * 0.85) }
            run = 0
            for x in stride(from: w - 1, through: 0, by: -1) { run = max(conn[row + x], run * 0.965); conn[row + x] = max(conn[row + x], run * 0.85) }
        }
        let envBlur = boxBlur2D(conn, width: w, height: h, radius: max(12, min(w, h) / 22))
        var envelope = [Float](repeating: 0, count: n)
        var proxyMask = [Float](repeating: 0, count: n)
        var skySum: Float = 0, skyYSum: Float = 0
        for i in 0..<n {
            let env = smoothstep(0.12, 0.45, envBlur[i])
            envelope[i] = env
            let pm = env * rawSky[i]
            proxyMask[i] = pm
            skySum += pm; skyYSum += pm * Y[i]
        }
        let skyFrac = skySum / Float(n)
        let meanSkyY = skySum > 10 ? skyYSum / skySum : p90
        let skyConf = smoothstep(0.025, 0.11, skyFrac)
        return (envelope, proxyMask, skyConf, meanSkyY, skyThreshY, useTwilight)
    }

    static func prepareGlobal(
        url: URL,
        look: LookID,
        captureBias: Double = 0.0,
        crop: Double = 1.0,
        userEV: Double = 0.0,
        enableVision: Bool = true
    ) -> PreparedScene? {
        guard let rt = MetalRuntime.shared else { return nil }
        let userEV = look.isPrint ? 0 : userEV
        let analysisIdentity = look.isPrint && !look.enablesHalation ? PhotographicPrint.version : look.rawValue
        let key = "\(url.path)|\(analysisIdentity)|b\(captureBias)|c\(crop)|e\(userEV)|v\(enableVision)"
        if let hit = cacheLock.withLock({ preparedCache[key] }) { return hit }

        guard let dec = PhotoEngineV5.makeCleanDecoder(url: url, captureBias: captureBias, scaleFactor: 1.0) else { return nil }
        let props = dec.filter.properties as? [String: Any] ?? [:]
        let exif = props[kCGImagePropertyExifDictionary as String] as? [String: Any] ?? [:]
        let expTime = (exif[kCGImagePropertyExifExposureTime as String] as? NSNumber)?.doubleValue ?? 0

        let longNat = max(dec.meta.nativeWidth, dec.meta.nativeHeight)
        dec.filter.scaleFactor = longNat > 512 ? Float(512.0 / Double(longNat)) : 1.0
        guard var img = dec.filter.outputImage else { return nil }
        if crop > 1.001 {
            let e = img.extent, cw = e.width / crop, ch = e.height / crop
            let cropRect = CGRect(x: e.midX - cw * 0.5, y: e.midY - ch * 0.5, width: cw, height: ch)
            img = img.cropped(to: look.isPrint ? cropRect.integral.intersection(e) : cropRect)
        }
        let ext = img.extent.integral
        let pw = Int(ext.width), ph = Int(ext.height)
        guard pw >= 16, ph >= 16 else { return nil }
        var buf = [Float](repeating: 0, count: pw * ph * 4)
        buf.withUnsafeMutableBytes { ptr in
            rt.ciRec2020.render(img, toBitmap: ptr.baseAddress!, rowBytes: pw * 16, bounds: ext, format: .RGBAf, colorSpace: workingRec2020)
        }

        let prep = analyzeProxy(
            proxyR20: buf, width: pw, height: ph, meta: dec.meta, exposureTime: expTime,
            look: look, userEV: Float(userEV), enableVision: enableVision
        )
        cacheLock.withLock {
            if preparedCache.count >= 20 { preparedCache.removeAll() }
            preparedCache[key] = prep
        }
        return prep
    }

    static func analyzeProxy(
        proxyR20: [Float], width pw: Int, height ph: Int,
        meta: PhotoEngineV5.DecoderMetadata, exposureTime: Double,
        look: LookID, userEV: Float, enableVision: Bool
    ) -> PreparedScene {
        let intent = look.intent
        let n = pw * ph
        var Y = [Float](repeating: 0, count: n)
        for i in 0..<n { Y[i] = max(proxyR20[i * 4] * lumaR20.0 + proxyR20[i * 4 + 1] * lumaR20.1 + proxyR20[i * 4 + 2] * lumaR20.2, 1e-6) }
        var sY = Y; sY.sort()
        let p05 = pct(sY, 0.05), p10 = pct(sY, 0.10), p15 = pct(sY, 0.15), p18 = pct(sY, 0.18), p35 = pct(sY, 0.35)
        let p50 = pct(sY, 0.50), p68 = pct(sY, 0.68), p90 = pct(sY, 0.90), p95 = pct(sY, 0.95)
        let p98 = pct(sY, 0.98), p99 = pct(sY, 0.99)

        var sumAll = 0.0, nAll = 0
        for v in Y where v >= p18 && v <= p68 { sumAll += Darwin.log(Double(max(v, 1e-5))); nAll += 1 }
        let keyGeom = Float(exp(sumAll / Double(max(1, nAll))))

        let isDimScene = (p50 < 0.045 && p95 < 0.22) || meta.iso >= 400
        let (skyEnv, skyProxy, skyConf, meanSkyY, skyThreshY, isTwiSky) =
            estimateSkyEnvelope(r20: proxyR20, Y: Y, p50: p50, p90: p90, isDimScene: isDimScene, width: pw, height: ph)

        var diffuseWhiteCands: [Float] = []
        var neutralMap = [Float](repeating: 0, count: n)
        var shadeNeutralA: [Float] = [], shadeNeutralB: [Float] = []
        for i in 0..<n {
            let (cr, cg, cb) = containR20NonNegative(proxyR20[i * 4], proxyR20[i * 4 + 1], proxyR20[i * 4 + 2])
            let y = Y[i]
            let spr = (max(cr, max(cg, cb)) - min(cr, min(cg, cb))) / (y + 1e-4)
            let isCoolShadeNeutral = (y < p50 * 1.45) && (cb >= cr) && (spr < 0.40)
            let neutConf = isCoolShadeNeutral
                ? (1.0 - smoothstep(0.14, 0.44, spr)) * (1.0 - skyProxy[i])
                : (1.0 - smoothstep(0.10, 0.28, spr)) * (1.0 - skyProxy[i])
            neutralMap[i] = clamp(neutConf, 0, 1)
            if skyProxy[i] < 0.25 && spr < 0.26 && y > p50 * 0.9 { diffuseWhiteCands.append(y) }
            if neutConf > 0.55 && y > p05 * 1.2 && y < p50 * 1.1 {
                let (pr, pg, pb) = r20ToP3(cr / max(y, 1e-4) * 0.18, cg / max(y, 1e-4) * 0.18, cb / max(y, 1e-4) * 0.18)
                let (_, oa, ob) = p3ToOKLab(max(pr, 0), max(pg, 0), max(pb, 0))
                shadeNeutralA.append(oa); shadeNeutralB.append(ob)
            }
        }
        diffuseWhiteCands.sort()
        let diffuseWhiteRef: Float = diffuseWhiteCands.count > n / 30 ? pct(diffuseWhiteCands, 0.94) : p95

        let drStops = log2(max(p98, 1e-5) / max(p15, 1e-5))
        let sunShadeSpreadEV = log2(max(p98, 1e-5) / max(p35, 1e-5))
        let isoRisk = smoothstep(500, 3200, meta.iso)
        let noiseRisk = clamp(0.60 * isoRisk + 0.40 * isoRisk * smoothstep(0.05, 0.012, p95), 0, 1)

        let shutterFast = exposureTime > 0 ? smoothstep(1.0 / 60.0, 1.0 / 250.0, Float(exposureTime)) : smoothstep(0.08, 0.22, p95)
        let nightConf = smoothstep(0.036, 0.007, p50) * smoothstep(0.140, 0.040, p95) * (1.0 - 0.85 * shutterFast)
        let daylightConf = clamp(1.0 - nightConf - 0.55 * smoothstep(400, 1600, meta.iso) * smoothstep(0.25, 0.06, p95), 0, 1)
        let harshSunShadeConf = daylightConf * smoothstep(2.4, 4.6, sunShadeSpreadEV) * smoothstep(3.4, 5.6, drStops)
        let overcastFlatConf = daylightConf * (1.0 - smoothstep(2.2, 3.6, drStops))
        let twilightConf = clamp((1.0 - harshSunShadeConf) * smoothstep(0.16, 0.025, p50) * (isTwiSky ? 1.0 : max(skyConf * 0.8, smoothstep(250, 1200, meta.iso))), 0, 1)

        let regime: String
        if nightConf > 0.45 { regime = "night" }
        else if twilightConf > 0.45 { regime = "twilight" }
        else if harshSunShadeConf > 0.35 { regime = "harshSunShade" }
        else if overcastFlatConf > 0.45 { regime = "overcastFlat" }
        else { regime = "balancedDaylight" }

        // Primary Exposure Placement
        let evKeyTarget = log2(0.185 / max(keyGeom, 1e-5))
        let evDiffuseSafe = log2(0.95 / max(diffuseWhiteRef, 1e-5))
        let evP99Safe = log2(1.75 / max(p99, 1e-5))
        let highlightCeiling = min(evDiffuseSafe + 0.35, evP99Safe)
        let hiWeight = mix(0.35, 0.68, harshSunShadeConf)
        let evDayRaw: Float
        if evKeyTarget <= highlightCeiling {
            let wHK = smoothstep(1.30, 0.75, p95) * smoothstep(0.10, -0.20, evKeyTarget)
            evDayRaw = (1 - wHK) * evKeyTarget + wHK * max(evKeyTarget * 0.25, -0.15)
        } else {
            evDayRaw = mix(evKeyTarget, highlightCeiling, hiWeight)
        }
        let posCapDay: Float = meta.isProRAW ? 1.30 : 0.85
        let evDay = evDayRaw >= 0 ? posCapDay * tanhf(evDayRaw / posCapDay) : -0.95 * tanhf(-evDayRaw / 0.95)
        let nightCap = 2.15 - 0.70 * noiseRisk
        let evNight = clamp(log2(0.22 / max(p95, 1e-4)), 0, nightCap)
        let lowLightBlend = max(nightConf, twilightConf * 0.75)
        let printGrade = PhotographicPrint.placeExposure(
            key: keyGeom, diffuse: diffuseWhiteRef, peak: p99,
            p10: p10, p50: p50, p95: p95, noiseRisk: noiseRisk, iso: meta.iso
        )
        let globalExposureEV = look.isPrint ? printGrade.exposure : mix(evDay, evNight, lowLightBlend) + intent.exposureBiasEV

        // Vision Face & Saliency (skipped on 220px look-strip fast renders for instant UI responsiveness!)
        let gainExp = exp2(globalExposureEV + userEV)
        let subjectMask: [Float]
        let subjectConf: Float
        if enableVision {
            var srgbProxy = [UInt8](repeating: 255, count: n * 4)
            for i in 0..<n {
                let (pr, pg, pb) = r20ToP3(max(proxyR20[i * 4] * gainExp, 0), max(proxyR20[i * 4 + 1] * gainExp, 0), max(proxyR20[i * 4 + 2] * gainExp, 0))
                srgbProxy[i * 4]     = UInt8(clamp(srgbOETF(pr / (1 + pr)) * 255, 0, 255))
                srgbProxy[i * 4 + 1] = UInt8(clamp(srgbOETF(pg / (1 + pg)) * 255, 0, 255))
                srgbProxy[i * 4 + 2] = UInt8(clamp(srgbOETF(pb / (1 + pb)) * 255, 0, 255))
            }
            let v = runVisionSubjectMask(srgbProxy: srgbProxy, width: pw, height: ph)
            subjectMask = v.mask
            subjectConf = max(v.faceConf, v.salConf)
        } else {
            subjectMask = [Float](repeating: 0, count: n)
            subjectConf = 0
        }

        var subjEV: Float = 0.0
        if subjectConf > 0.25 {
            var swSum: Float = 0, sLogSum: Float = 0
            for i in 0..<n where subjectMask[i] > 0.35 {
                swSum += subjectMask[i]; sLogSum += subjectMask[i] * log2(max(Y[i] * gainExp, 1e-4))
            }
            if swSum > 10 {
                let deficit = log2(0.19) - (sLogSum / swSum)
                if deficit > 0.25 {
                    subjEV = clamp(deficit * 0.34 * subjectConf * (1.0 - 0.55 * noiseRisk), 0, 0.42)
                }
            }
        }

        // Edge-Aware Multi-Zone Tone Equalizer Guided Filter Base
        var logYExp = [Float](repeating: 0, count: n)
        for i in 0..<n { logYExp[i] = log2(max(Y[i] * gainExp, 1e-5)) }
        let rGF = max(10, Int((Double(min(pw, ph)) * 0.055).rounded()))
        let (baseA, baseB, baseLogY) = guidedFilter(I: logYExp, p: logYExp, width: pw, height: ph, radius: rGF, eps: 0.72)

        var sBase = baseLogY; sBase.sort()
        let b10 = pct(sBase, 0.10), b90 = pct(sBase, 0.90), b98 = pct(sBase, 0.98)
        let pivotLog2: Float = log2(0.18)

        let hiExcess1 = max(0, b90 - (pivotLog2 + 1.45))
        let hiExcess2 = max(0, b98 - (pivotLog2 + 2.15))
        let shDeficit = max(0, (pivotLog2 - 1.45) - b10)
        let nonNight = 1.0 - lowLightBlend
        let cleanSNR = 1.0 - 0.85 * noiseRisk

        let z0: Float = -0.22 * (1.0 - 0.5 * lowLightBlend) - 0.06 * overcastFlatConf
        let z1: Float = clamp(0.10 * harshSunShadeConf * cleanSNR + 0.08 * smoothstep(0.7, 2.3, shDeficit) * nonNight * cleanSNR, 0, 0.26)
        let z2: Float = clamp(0.32 * harshSunShadeConf * cleanSNR + 0.18 * smoothstep(0.4, 1.9, shDeficit) * nonNight * cleanSNR, 0, 0.48)
        let z3: Float = 0.04 * harshSunShadeConf
        let z4: Float = -clamp(0.06 * harshSunShadeConf + 0.10 * smoothstep(0.3, 1.6, hiExcess1), 0, 0.22)
        let z5: Float = -clamp(0.28 * harshSunShadeConf + 0.34 * smoothstep(0.1, 1.8, hiExcess2), 0, 0.68)
        let z6: Float = -clamp(0.48 * harshSunShadeConf + 0.52 * smoothstep(0.1, 2.2, hiExcess2), 0, 1.05)

        let baseContrast = mix(1.06, 1.00, harshSunShadeConf) + 0.12 * overcastFlatConf - 0.03 * nightConf
        let contrastRatio = clamp(baseContrast * intent.contrastMul, 0.94, 1.28)
        let blackAnchorDepth = clamp(0.068 + 0.025 * overcastFlatConf + intent.blackToeAdd, 0.04, 0.16)
        let microGain = clamp((0.18 + 0.06 * overcastFlatConf) * intent.microContrastMul * (1.0 - 0.70 * noiseRisk), 0.04, 0.28)

        var shadeCastA: Float = 0, shadeCastB: Float = 0, shadeCleanup: Float = 0
        if shadeNeutralB.count > n / 40 && daylightConf > 0.45 && twilightConf < 0.35 {
            shadeNeutralA.sort(); shadeNeutralB.sort()
            let medA = pct(shadeNeutralA, 0.50), medB = pct(shadeNeutralB, 0.50)
            if medB < -0.008 {
                shadeCastA = clamp(medA, -0.015, 0.008)
                shadeCastB = clamp(medB, -0.032, 0.0)
                shadeCleanup = clamp(smoothstep(-0.008, -0.026, medB) * daylightConf * 0.68, 0, 0.70)
            }
        }

        let skyExpY = meanSkyY * gainExp
        let brightSkyPull = -0.28 * smoothstep(0.55, 1.35, skyExpY) * daylightConf
        let skyExposureEV = (intent.skyDensityEV + brightSkyPull) * skyConf
        let effNeutralGuard = intent.neutralGuardFloor * (1.0 - 0.72 * max(nightConf, twilightConf))
        let daylightLookAdapt: Float
        if look.isPrint {
            daylightLookAdapt = printGrade.dimness
        } else {
            daylightLookAdapt = intent.isNightLook ? mix(1.0, 0.28, daylightConf * (1.0 - twilightConf)) : 1.0
        }

        var halMap = [Float](repeating: 0, count: n)
        var halOuter = [Float](repeating: 0, count: n)
        var bloomMap = [Float](repeating: 0, count: n)
        if intent.enablesHalation {
            var hRaw = [Float](repeating: 0, count: n)
            let yAvg = boxBlur2D(Y.map { $0 * gainExp }, width: pw, height: ph, radius: max(4, min(pw, ph) / 36))
            let nightGate = max(nightConf, twilightConf * 0.85)
            for i in 0..<n {
                let r = max(proxyR20[i * 4] * gainExp, 0), b = max(proxyR20[i * 4 + 2] * gainExp, 0)
                let y = Y[i] * gainExp
                let prom = log2((y + 0.02) / (yAvg[i] + 0.02))
                let warmGate = smoothstep(1.08, 1.65, (r + 0.01) / (b + 0.01))
                let emitGate = smoothstep(1.1, 3.0, y) * smoothstep(0.75, 1.85, prom) * (1.0 - 0.88 * smoothstep(0.65, 1.35, yAvg[i]))
                if look.isPrint {
                    let nightBoost = 0.25 + 0.75 * max(printGrade.dimness, nightGate)
                    let emit = smoothstep(0.42, 1.65, y) * smoothstep(0.45, 1.55, prom)
                        * (1.0 - 0.82 * smoothstep(0.42, 1.15, yAvg[i]))
                    hRaw[i] = min(emit * powf(max(y, 0), 0.90) * 0.52 * nightBoost, 1.60)
                } else {
                    hRaw[i] = emitGate * max(warmGate, nightGate * smoothstep(2.2, 5.0, y))
                        * (0.20 + 0.80 * nightGate) * min(y * 0.16, 0.90)
                }
            }
            if look.isPrint {
                let rIn = max(2, min(pw, ph) / 96)
                let rOut = max(8, min(pw, ph) / 26)
                halMap = boxBlur2D(boxBlur2D(hRaw, width: pw, height: ph, radius: rIn), width: pw, height: ph, radius: rIn)
                halOuter = boxBlur2D(boxBlur2D(hRaw, width: pw, height: ph, radius: rOut), width: pw, height: ph, radius: rOut)
            } else {
                let h1 = boxBlur2D(hRaw, width: pw, height: ph, radius: max(3, min(pw, ph) / 60))
                let h2 = boxBlur2D(h1, width: pw, height: ph, radius: max(6, min(pw, ph) / 28))
                for i in 0..<n { halMap[i] = 0.55 * h1[i] + 0.45 * h2[i] }
            }
        }
        if look.isPrint {
            var spec = [Float](repeating: 0, count: n)
            for i in 0..<n {
                spec[i] = min(max(Y[i] * gainExp - 1.45, 0), 3.0)
            }
            let rB = max(4, min(pw, ph) / 48)
            bloomMap = boxBlur2D(boxBlur2D(spec, width: pw, height: ph, radius: rB), width: pw, height: ph, radius: rB)
        }

        let plan = V6GradePlan(
            version: look.isPrint ? PhotographicPrint.planVersion : 6,
            creativeLookID: look.rawValue, sceneRegime: regime,
            globalExposureEV: globalExposureEV, shadeCoolCleanup: shadeCleanup,
            shadeCastA: shadeCastA, shadeCastB: shadeCastB,
            contrastRatio: contrastRatio, tonalPivot: 0.49, blackAnchorDepth: blackAnchorDepth,
            highlightShoulderW: look.isPrint ? printGrade.headroom : mix(5.8, 8.8, harshSunShadeConf),
            zoneEV: [z0, z1, z2, z3, z4, z5, z6], pivotLog2: pivotLog2,
            skyExposureEV: skyExposureEV, skyChromaScale: intent.skyChromaMul,
            skyTargetHueDeg: intent.skyTargetHueDeg, skyConfidence: skyConf,
            skyThresholdY: skyThreshY, isTwilightSky: isTwiSky,
            subjectExposureEV: look.isPrint ? min(0.28, subjEV) * (1.0 - 0.65 * noiseRisk) : subjEV, subjectContrastBoost: 0.04 * subjectConf, subjectConfidence: subjectConf,
            neutralProtectionStrength: effNeutralGuard, daylightLookAdaptation: daylightLookAdapt,
            microContrastGain: microGain,
            daylightConfidence: daylightConf, harshSunShadeConfidence: look.isPrint ? printGrade.harshSun : harshSunShadeConf,
            overcastFlatConfidence: overcastFlatConf, twilightConfidence: twilightConf, nightConfidence: nightConf,
            drStops: drStops, sunShadeSpreadEV: sunShadeSpreadEV, noiseRisk: noiseRisk,
            iso: meta.iso, baselineExposure: meta.savedBaselineExposure,
            decoderVersion: look.isPrint ? meta.activeDecoderVersion : nil,
            sourceKind: look.isPrint ? (meta.isProRAW ? "linearRaw" : "mosaicedRaw") : nil,
            asShotTemperature: look.isPrint ? meta.neutralTemperature : nil,
            asShotTint: look.isPrint ? meta.neutralTint : nil
        )
        return PreparedScene(
            plan: plan, pw: pw, ph: ph, baseA: baseA, baseB: baseB,
            skyEnvelope: skyEnv, subjectMask: subjectMask, neutralMap: neutralMap,
            halationMap: halMap, halationOuter: halOuter, bloomMap: bloomMap, meta: meta
        )
    }

    // MARK: - Embedded Metal Shaders (Tiled Still + Adaptive Display-P3 Viewfinder + Fallback)

    private struct StillKernelParams {
        var tileW: Int32; var tileH: Int32
        var tileX0: Int32; var tileY0: Int32
        var fullW: Int32; var fullH: Int32
        var expGain: Float
        var wbR: Float; var wbG: Float; var wbB: Float
        var userContrast: Float; var userSat: Float
        var userHiEV: Float; var userShEV: Float
        var pivotLog2: Float
        var zone0: Float; var zone1: Float; var zone2: Float; var zone3: Float
        var zone4: Float; var zone5: Float; var zone6: Float
        var skyEV: Float; var skyChromaMul: Float; var skyTargetHue: Float; var skyHuePull: Float
        var skyThreshY: Float; var isTwilightSky: Int32
        var subjEV: Float; var subjContrast: Float
        var neutralGuard: Float; var daylightAdapt: Float
        var shadeCleanup: Float; var shadeCastA: Float; var shadeCastB: Float
        var contrastRatio: Float; var tonalPivot: Float; var blackToe: Float
        var shadowMidLift: Float; var mmW: Float
        var hiCoolA: Float; var hiCoolB: Float
        var shTintA: Float; var shTintB: Float; var midTintA: Float; var midTintB: Float
        var hShift0: Float; var hShift1: Float; var hShift2: Float; var hShift3: Float; var hShift4: Float; var hShift5: Float
        var cMul0: Float; var cMul1: Float; var cMul2: Float; var cMul3: Float; var cMul4: Float; var cMul5: Float
        var lShift0: Float; var lShift1: Float; var lShift2: Float; var lShift3: Float; var lShift4: Float; var lShift5: Float
        var sunLeafWarm: Float
        var isMono: Int32
        var monoSkyDarken: Float; var monoSkinLift: Float; var monoWarmBoost: Float
        var hasHalation: Int32
        var printLook: Int32
        var printHeadroom: Float
        var studioHarshSun: Float
        var studioNight: Float
        var studioTwilight: Float
        var studioBloomAmt: Float
    }

    private struct FinishKernelParams {
        var tileW: Int32; var tileH: Int32
        var cropX0: Int32; var cropY0: Int32
        var outW: Int32; var outH: Int32
        var globalX0: Int32; var globalY0: Int32
        var microGain: Float
        var grainAmt: Float
        var grainSeed: UInt32
        var isMono: Int32
        var isPrint: Int32
    }

    private struct PreviewKernelParams {
        var outW: Int32; var outH: Int32
        var rotateRight: Int32
        var cropFactor: Float
        var scaleX: Float; var scaleY: Float
        var isBiPlanarYUV: Int32
        var yuvMatrixMode: Int32   // 0 = BT.709 full, 1 = BT.601 full, 2 = BT.709 video-range
        var expGain: Float
        var wbR: Float; var wbB: Float
        var userContrast: Float; var userSat: Float
        var contrastMul: Float; var blackToe: Float
        var skyDensityEV: Float; var skyTargetHue: Float; var skyHuePull: Float; var skyChromaMul: Float
        var neutralGuard: Float; var daylightAdapt: Float
        var hiCoolA: Float; var hiCoolB: Float
        var shTintA: Float; var shTintB: Float; var midTintA: Float; var midTintB: Float
        var hShift0: Float; var hShift1: Float; var hShift2: Float; var hShift3: Float; var hShift4: Float; var hShift5: Float
        var cMul0: Float; var cMul1: Float; var cMul2: Float; var cMul3: Float; var cMul4: Float; var cMul5: Float
        var lShift0: Float; var lShift1: Float; var lShift2: Float; var lShift3: Float; var lShift4: Float; var lShift5: Float
        var sunLeafWarm: Float
        var isMono: Int32
        var monoSkyDarken: Float; var monoWarmBoost: Float
        var videoEncoding: PhotographicPrint.VideoEncoding
        var printLook: Int32
        var printHeadroom: Float
        var isFallbackMode: Int32  // 1 for processed companion still (slightly gentler contrast than live VF)
        var printSceneScale: Float
        var printScenePower: Float
        var userHiEV: Float
        var userShEV: Float
    }

    private static let metalSource: String = """
    #include <metal_stdlib>
    using namespace metal;

    constant float3 kLumaR20 = float3(0.26270021f, 0.67799807f, 0.05930172f);
    constant float3 kLumaP3  = float3(0.22897456f, 0.69173852f, 0.07928691f);
    constant float kZoneC[7] = { -4.0f, -2.6f, -1.3f, 0.0f, 1.3f, 2.6f, 4.0f };
    constant float kFamC[6]  = { 24.0f, 52.0f, 88.0f, 142.0f, 196.0f, 248.0f };
    constant float kFamS[6]  = { 22.0f, 18.0f, 22.0f,  26.0f,  24.0f,  28.0f };

    inline float sstep(float e0, float e1, float x) {
        float t = clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    inline float angleDeltaDeg(float h, float c) {
        float d = fmod(h - c + 540.0f, 360.0f) - 180.0f;
        return d < -180.0f ? (d + 360.0f) : d;
    }

    inline float3 srgbEOTF(float3 x) {
        float3 c = clamp(x, 0.0f, 1.0f);
        return select(pow((c + 0.055f) / 1.055f, 2.4f), c / 12.92f, c <= 0.04045f);
    }

    inline float3 srgbOETF(float3 x) {
        float3 c = clamp(x, 0.0f, 1.0f);
        return select(1.055f * pow(c, 1.0f / 2.4f) - 0.055f, 12.92f * c, c <= 0.0031308f);
    }

    inline float3 containR20NonNegative(float3 c) {
        float mn = min(c.r, min(c.g, c.b));
        if (mn >= 0.0f) return c;
        float y = max(0.0f, dot(c, kLumaR20));
        if (y <= 1e-7f) return float3(0.0f);
        float t = y / (y - mn);
        return max(float3(0.0f), float3(y) + t * (c - float3(y)));
    }

    inline float3 r20ToP3(float3 c) {
        return float3(
             1.34357825f * c.r - 0.28217967f * c.g - 0.06139858f * c.b,
            -0.06529745f * c.r + 1.07578792f * c.g - 0.01049046f * c.b,
             0.00282179f * c.r - 0.01959849f * c.g + 1.01677671f * c.b
        );
    }

    inline float3 softGamutContainP3(float3 c) {
        float y = clamp(dot(c, kLumaP3), 0.0f, 1.0f);
        float mn = min(c.r, min(c.g, c.b));
        if (mn < 0.0f) {
            if (y > 1e-6f) {
                float t = y / (y - mn);
                c = float3(y) + t * (c - float3(y));
            } else {
                c = float3(0.0f);
            }
        }
        float mx = max(c.r, max(c.g, c.b));
        if (mx > 1.0f && y < 0.9999f) {
            float t = (1.0f - y) / (mx - y);
            c = float3(y) + t * (c - float3(y));
        }
        return clamp(c, 0.0f, 1.0f);
    }

    inline float3 p3ToOKLab(float3 c) {
        float l = 0.48139535f * c.r + 0.46211163f * c.g + 0.05649302f * c.b;
        float m = 0.22883604f * c.r + 0.65322006f * c.g + 0.11794390f * c.b;
        float s = 0.08481202f * c.r + 0.22541096f * c.g + 0.68977702f * c.b;
        float l_ = pow(max(l, 0.0f), 1.0f / 3.0f);
        float m_ = pow(max(m, 0.0f), 1.0f / 3.0f);
        float s_ = pow(max(s, 0.0f), 1.0f / 3.0f);
        return float3(
            0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
            1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
            0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_
        );
    }

    inline float3 oklabToP3(float3 lab) {
        float l_ = lab.x + 0.3963377774f * lab.y + 0.2158037573f * lab.z;
        float m_ = lab.x - 0.1055613458f * lab.y - 0.0638541728f * lab.z;
        float s_ = lab.x - 0.0894841775f * lab.y - 1.2914855480f * lab.z;
        float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
        return float3(
             3.12776942f * l - 2.25713577f * m + 0.12936635f * s,
            -1.09100353f * l + 2.41333075f * m - 0.32232722f * s,
            -0.02601106f * l - 0.50804166f * m + 1.53405272f * s
        );
    }

    inline float3 p3GamutCompressOKLab(float3 lab, float kneeFrac) {
        float C = length(lab.yz);
        if (C < 1e-5f || lab.x <= 0.001f || lab.x >= 0.999f) return lab;
        float invC = 1.0f / C;
        float2 dir = lab.yz * invC;
        float lo = 0.0f, hi = 0.42f;
        for (int it = 0; it < 8; ++it) {
            float mid = 0.5f * (lo + hi);
            float3 rgb = oklabToP3(float3(lab.x, dir.x * mid, dir.y * mid));
            if (rgb.r >= -1e-4f && rgb.g >= -1e-4f && rgb.b >= -1e-4f &&
                rgb.r <= 1.0001f && rgb.g <= 1.0001f && rgb.b <= 1.0001f) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        float cMax = max(lo, 1e-4f);
        float knee = kneeFrac * cMax;
        if (C <= knee) return lab;
        float span = max(cMax - knee, 1e-4f);
        float ex = (C - knee) / span;
        float sc = (knee + span * (ex / (1.0f + ex))) * invC;
        return float3(lab.x, lab.y * sc, lab.z * sc);
    }

    inline float mmScalar(float x) {
        float xp = pow(max(x, 0.0f), 1.24f);
        float f = xp / (xp + pow(0.42f, 1.24f));
        return (f * f) / (f + 0.004f);
    }

    \(PhotographicPrint.metal)

    struct StillParams {
        int tileW; int tileH;
        int tileX0; int tileY0;
        int fullW; int fullH;
        float expGain;
        float wbR; float wbG; float wbB;
        float userContrast; float userSat;
        float userHiEV; float userShEV;
        float pivotLog2;
        float zone0; float zone1; float zone2; float zone3;
        float zone4; float zone5; float zone6;
        float skyEV; float skyChromaMul; float skyTargetHue; float skyHuePull;
        float skyThreshY; int isTwilightSky;
        float subjEV; float subjContrast;
        float neutralGuard; float daylightAdapt;
        float shadeCleanup; float shadeCastA; float shadeCastB;
        float contrastRatio; float tonalPivot; float blackToe;
        float shadowMidLift; float mmW;
        float hiCoolA; float hiCoolB;
        float shTintA; float shTintB; float midTintA; float midTintB;
        float hShift0; float hShift1; float hShift2; float hShift3; float hShift4; float hShift5;
        float cMul0; float cMul1; float cMul2; float cMul3; float cMul4; float cMul5;
        float lShift0; float lShift1; float lShift2; float lShift3; float lShift4; float lShift5;
        float sunLeafWarm;
        int isMono;
        float monoSkyDarken; float monoSkinLift; float monoWarmBoost;
        int hasHalation;
        int printLook;
        float printHeadroom;
        float studioHarshSun;
        float studioNight;
        float studioTwilight;
        float studioBloomAmt;
    };

    kernel void v6AdaptiveGradeTile(
        texture2d<float, access::read>   inR20       [[texture(0)]],
        texture2d<float, access::sample> guidanceTex [[texture(1)]],
        texture2d<float, access::sample> maskTex     [[texture(2)]],
        texture2d<float, access::write>  outOKLab    [[texture(3)]],
        constant StillParams& p                      [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.tileW || int(gid.y) >= p.tileH) return;
        float2 uv = (float2(float(p.tileX0 + int(gid.x)), float(p.tileY0 + int(gid.y))) + 0.5f)
                  / float2(float(p.fullW), float(p.fullH));
        constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);

        float3 raw = inR20.read(gid).rgb;
        if (p.printLook != 0) {
            float4 gS = guidanceTex.sample(s, uv);
            float4 mS = maskTex.sample(s, uv);
            float yRawS = max(dot(raw, kLumaR20), 1e-6f);
            float yExpS = max(yRawS * p.expGain, 1e-5f);
            // Smooth pixel-chromaticity-gated daylight blue sky mask (zero dark blotches on twilight/overcast skies, zero horizon seams!)
            float dayGateS = 1.0f - max(p.studioNight, p.studioTwilight);
            float wSkyS = 0.0f;
            if (dayGateS > 0.02f && p.isTwilightSky == 0) {
                float3 rc = max(raw, float3(0.0f));
                float sm = rc.r + rc.g + rc.b + 1e-5f;
                float rn = rc.r / sm, gn = rc.g / sm, bn = rc.b / sm;
                float posPriorS = 1.0f - sstep(0.35f, 0.72f, uv.y);
                float blueDomS = sstep(0.032f, 0.135f, bn - rn) * sstep(-0.015f, 0.055f, bn - gn * 0.88f);
                float lumGS = sstep(0.16f, 0.48f, yExpS);
                wSkyS = clamp(dayGateS * posPriorS * blueDomS * lumGS, 0.0f, 1.0f);
            }
            float2 vc = (uv - 0.5f) * 2.0f;
            float r2 = vc.x * vc.x * 0.85f + vc.y * vc.y * 0.95f;
            float centerPool = 0.48f * exp(-0.5f * r2 / 0.50f) * (1.0f - wSkyS);
            float subjMask = max(clamp(gS.a, 0.0f, 1.0f), centerPool);

            // Ultra-disciplined specular roll-off & crushed outdoor shadow floor ONLY:
            // NEVER darkens indoor walls/midtones and NEVER lifts shadows on indoor/night scenes,
            // preserving 100% of the deep velvet contrast and luminous punch seen in the viewfinder!
            float relEV = (gS.r * log2(yExpS) + gS.g) - log2(0.18f);
            float hiRec = -(0.26f * p.studioHarshSun + 0.08f) * sstep(2.1f, 4.2f, relEV);
            float shEnv = sstep(-2.2f, -4.0f, relEV) * (1.0f - 0.50f * sstep(-4.8f, -6.6f, relEV));
            float shRec = (0.28f * p.studioHarshSun) * shEnv;
            float hdrDeltaEV = hiRec + shRec;

            // Pre-Print Scene-Linear Multi-Scale CineStill 800T Halation + Specular Optical Bloom
            float invExp = 1.0f / max(p.expGain, 1e-4f);
            if (p.hasHalation != 0) {
                float hIn = max(mS.g, 0.0f);
                float hOut = max(mS.b, 0.0f);
                raw += (float3(1.25f, 0.22f, 0.01f) * hIn + float3(0.92f, 0.36f, 0.04f) * hOut) * invExp;
            }
            if (p.studioBloomAmt > 0.005f) {
                float bVal = min(max(mS.a, 0.0f) * p.studioBloomAmt * 0.20f, 0.32f);
                raw += float3(1.03f, 0.98f, 0.91f) * (bVal * invExp);
            }

            float3 disp = renderStudioGrade(
                raw, p.printLook, uv, p.expGain, float3(p.wbR, p.wbG, p.wbB),
                p.userContrast, p.userSat, p.daylightAdapt,
                wSkyS, subjMask, p.subjEV, hdrDeltaEV, p.userHiEV, p.userShEV
            );
            float yD = dot(disp, kLumaP3);
            outOKLab.write(float4(yD, disp.r, disp.g, disp.b), gid);
            return;
        }
        float yRaw = max(dot(raw, kLumaR20), 1e-6f);

        float4 gSample = guidanceTex.sample(s, uv); // R=baseA, G=baseB, B=skyEnv, A=subjMask
        float4 mSample = maskTex.sample(s, uv);     // R=neutralMap, G=halationMap

        float wSky = 0.0f;
        float env = clamp(gSample.b, 0.0f, 1.0f);
        if (env > 0.005f) {
            float3 rc = max(raw, float3(0.0f));
            float sm = rc.r + rc.g + rc.b + 1e-5f;
            float rn = rc.r / sm, gn = rc.g / sm, bn = rc.b / sm;
            float lumGate = sstep(p.skyThreshY * 0.55f, p.skyThreshY * 1.45f, yRaw);
            float chromGate = (p.isTwilightSky != 0)
                ? sstep(-0.015f, 0.040f, bn - rn)
                : (sstep(0.025f, 0.11f, bn - rn) * sstep(-0.02f, 0.05f, bn - gn * 0.88f));
            wSky = clamp(env * lumGate * chromGate, 0.0f, 1.0f);
        }
        float wSubj = clamp(gSample.a, 0.0f, 1.0f);
        float wNeut = clamp(mSample.r, 0.0f, 1.0f);

        float3 rgb = raw * p.expGain * float3(p.wbR, p.wbG, p.wbB);
        float yExp = max(dot(rgb, kLumaR20), 1e-5f);
        float logY = log2(yExp);

        // Stage 3: 7-Zone Edge-Aware Tone Equalizer + Spatial Sky/Subject + User Highlights/Shadows
        float rel = (gSample.r * logY + gSample.g) - p.pivotLog2;
        float zones[7] = { p.zone0, p.zone1, p.zone2, p.zone3, p.zone4, p.zone5, p.zone6 };
        zones[1] += p.userShEV * 0.55f;
        zones[2] += p.userShEV * 0.65f;
        zones[4] += p.userHiEV * 0.45f;
        zones[5] += p.userHiEV * 0.75f;
        zones[6] += p.userHiEV * 0.90f;
        float wSum = 0.0f, evSum = 0.0f;
        for (int k = 0; k < 7; ++k) {
            float d = (rel - kZoneC[k]) / 1.15f;
            float wk = exp(-0.5f * d * d);
            wSum += wk; evSum += wk * zones[k];
        }
        float deltaEV = (evSum / max(wSum, 1e-5f)) + wSky * p.skyEV + wSubj * p.subjEV;
        rgb *= exp2(clamp(deltaEV, -2.1f, 1.45f));

        if (p.hasHalation != 0) {
            float hVal = max(mSample.g, 0.0f);
            rgb += float3(0.7662483f, 0.2367572f, 0.0168792f) * hVal;
        }

        float3 c = containR20NonNegative(rgb);

        if (p.isMono != 0) {
            float sumRGB = c.r + c.g + c.b + 1e-4f;
            float blueEx = clamp((c.b - 0.5f * (c.r + c.g)) / max(c.b + 0.5f * (c.r + c.g), 1e-4f), 0.0f, 1.0f);
            float warmEx = clamp((c.r - c.b) / sumRGB, 0.0f, 1.0f);
            float yMono = 0.45f * c.r + 0.47f * c.g + 0.08f * c.b;
            float skyMul = 1.0f - p.monoSkyDarken * max(pow(blueEx, 1.15f), wSky * 0.55f);
            float warmMul = 1.0f + p.monoWarmBoost * warmEx + p.monoSkinLift * wSubj * sstep(0.05f, 0.25f, warmEx);
            yMono = max(0.0f, yMono * skyMul * warmMul);
            float L = pow(clamp(mmScalar(yMono) / p.mmW, 0.0f, 1.0f), 1.0f / 3.0f);
            float cRat = clamp(p.contrastRatio * exp2(0.42f * p.userContrast), 0.85f, 1.42f);
            float piv = p.tonalPivot;
            float gHi = 0.94f + (cRat - 1.0f) * 0.90f;
            L = (L <= piv)
                ? piv * pow(clamp(L / piv, 0.0f, 1.0f), cRat)
                : 1.0f - (1.0f - piv) * pow(clamp((1.0f - L) / (1.0f - piv), 0.0f, 1.0f), gHi);
            float toe = p.blackToe * 2.1f * L * exp(-5.2f * L) * (1.0f - L);
            outOKLab.write(float4(clamp(L - toe, 0.0f, 1.0f), 0.0f, 0.0f, 1.0f), gid);
            return;
        }

        // Stage 4: Gentle Rec.2020 AgX Inset (0.13) -> Michaelis-Menten -> Delayed Outset -> OKLab
        float alpha = 0.13f;
        float3 xin = (1.0f - alpha) * c + alpha * float3(
            0.856627f * c.r + 0.095121f * c.g + 0.048252f * c.b,
            0.045799f * c.r + 0.867309f * c.g + 0.086892f * c.b,
            0.029258f * c.r + 0.064351f * c.g + 0.906391f * c.b
        );
        float3 h = clamp(float3(mmScalar(xin.r), mmScalar(xin.g), mmScalar(xin.b)) / p.mmW, 0.0f, 1.0f);
        float yh = dot(h, kLumaR20);
        float outsetW = 1.0f - 0.80f * sstep(0.66f, 0.98f, yh);
        float3 rout = h + outsetW * alpha * float3(
             0.1674f * h.r - 0.1112f * h.g - 0.0562f * h.b,
            -0.0535f * h.r + 0.1550f * h.g - 0.1015f * h.b,
            -0.0341f * h.r - 0.0752f * h.g + 0.1093f * h.b
        );
        float3 p3 = softGamutContainP3(r20ToP3(rout));
        float3 lab = p3ToOKLab(p3);
        float L = lab.x, oa = lab.y, ob = lab.z;

        // Stage 5A: Scene-Adaptive Contrast & Black Anchor
        float cRat = clamp((p.contrastRatio + wSubj * p.subjContrast) * exp2(0.42f * p.userContrast), 0.86f, 1.40f);
        float piv = p.tonalPivot;
        float gHi = 0.95f + (cRat - 1.0f) * 0.82f;
        L = (L <= piv)
            ? piv * pow(clamp(L / piv, 0.0f, 1.0f), cRat)
            : 1.0f - (1.0f - piv) * pow(clamp((1.0f - L) / (1.0f - piv), 0.0f, 1.0f), gHi);
        if (p.shadowMidLift > 1e-4f) {
            float openEnv = sstep(0.03f, 0.18f, L) * (1.0f - sstep(0.32f, 0.56f, L));
            L += p.shadowMidLift * openEnv;
        }
        float toe = p.blackToe * 2.0f * L * exp(-5.4f * L) * (1.0f - L);
        L = clamp(L - toe, 0.0f, 1.0f);

        // Stage 5B: Localized Shade Cool-Cast Cleanup
        if (p.shadeCleanup > 0.01f) {
            float wShade = (1.0f - sstep(0.28f, 0.56f, L)) * sstep(0.04f, 0.14f, L);
            float cleanW = wNeut * wShade * p.shadeCleanup * (1.0f - wSky);
            oa -= p.shadeCastA * cleanW * 0.65f;
            ob -= p.shadeCastB * cleanW * 0.85f;
        }

        // Stage 5C: 6-Family Selective Color Separation + Spatial Sky/Skin/Foliage/Neutral
        float C = sqrt(oa * oa + ob * ob);
        float H = atan2(ob, oa) * (180.0f / 3.14159265f);
        if (H < 0.0f) H += 360.0f;

        float dSkin = angleDeltaDeg(H, 46.0f) / 16.0f;
        float wSkin = clamp(exp(-0.5f * dSkin * dSkin) * sstep(0.015f, 0.045f, C) * (1.0f - sstep(0.11f, 0.17f, C)) * sstep(0.20f, 0.36f, L) * (0.65f + 0.35f * wSubj), 0.0f, 1.0f);

        float hs[6] = { p.hShift0, p.hShift1, p.hShift2, p.hShift3, p.hShift4, p.hShift5 };
        float cm[6] = { p.cMul0, p.cMul1, p.cMul2, p.cMul3, p.cMul4, p.cMul5 };
        float ls[6] = { p.lShift0, p.lShift1, p.lShift2, p.lShift3, p.lShift4, p.lShift5 };
        float fSum = 0.0f, hShift = 0.0f, cMul = 0.0f, lShift = 0.0f;
        for (int k = 0; k < 6; ++k) {
            float d = angleDeltaDeg(H, kFamC[k]) / kFamS[k];
            float wk = exp(-0.5f * d * d);
            fSum += wk; hShift += wk * hs[k]; cMul += wk * cm[k]; lShift += wk * ls[k];
        }
        float invFS = 1.0f / max(fSum, 1e-5f);
        hShift *= invFS; cMul *= invFS; lShift *= invFS;

        if (p.sunLeafWarm > 0.01f) {
            float dLeaf = angleDeltaDeg(H, 128.0f) / 20.0f;
            float wLeaf = exp(-0.5f * dLeaf * dLeaf) * sstep(0.03f, 0.09f, C);
            float sunBright = sstep(0.48f, 0.72f, L);
            hShift -= 14.0f * p.sunLeafWarm * wLeaf * sunBright;
            lShift += 0.022f * p.sunLeafWarm * wLeaf * sunBright;
        }

        hShift *= (1.0f - 0.85f * wSkin);
        cMul = 1.0f + (cMul - 1.0f) * (1.0f - 0.65f * wSkin);
        float neutRestraint = wNeut * p.neutralGuard * (1.0f - sstep(0.025f, 0.075f, C));
        cMul = 1.0f + (cMul - 1.0f) * (1.0f - 0.82f * neutRestraint);

        float H_new = H + hShift * sstep(0.014f, 0.052f, C);
        if (wSky > 0.01f && p.skyHuePull > 0.01f) {
            H_new += angleDeltaDeg(p.skyTargetHue, H_new) * p.skyHuePull * wSky * sstep(0.010f, 0.042f, C);
        }

        float lumCEnv = sstep(0.06f, 0.20f, L) * (1.0f - 0.38f * sstep(0.86f, 0.98f, L));
        float effCMul = 1.0f + (cMul - 1.0f) * lumCEnv;
        if (wSky > 0.01f) {
            float skyC = 1.0f + (p.skyChromaMul - 1.0f) * wSky;
            effCMul = mix(effCMul, skyC, wSky * 0.75f);
        }
        float C_new = C * effCMul * p.userSat;
        if (C_new > 0.145f) {
            float ex = C_new - 0.145f;
            C_new = 0.145f + 0.085f * log(1.0f + ex / 0.085f);
        }

        float cAct = sstep(0.020f, 0.095f, C_new);
        float lEnv = sstep(0.20f, 0.42f, L) * (1.0f - sstep(0.84f, 0.96f, L));
        float dL = lShift * cAct * lEnv * (1.0f - 0.75f * wSkin) + 0.015f * wSkin * wSubj * lEnv;
        L = clamp(L + clamp(dL, -0.048f, 0.044f), 0.0f, 1.0f);

        // Stage 5D: Context-Aware Atmospheric Crossover
        float blackProt = sstep(0.035f, 0.14f, L);
        float whiteProt = 1.0f - sstep(0.91f, 0.99f, L);
        float wSh = (1.0f - sstep(0.16f, 0.48f, L)) * blackProt;
        float wHi = sstep(0.56f, 0.88f, L) * whiteProt;
        float wMid = max(0.0f, 1.0f - wSh - wHi) * blackProt * whiteProt;

        float castGuard = (1.0f - 0.86f * wSkin) * (1.0f - p.neutralGuard * wNeut);
        float crossA = (p.shTintA * wSh + p.midTintA * wMid) * castGuard * p.daylightAdapt
                     + p.hiCoolA * wHi * (1.0f - 0.55f * wSkin) * (1.0f - 0.25f * wNeut);
        float crossB = (p.shTintB * wSh + p.midTintB * wMid) * castGuard * p.daylightAdapt
                     + p.hiCoolB * wHi * (1.0f - 0.55f * wSkin) * (1.0f - 0.25f * wNeut);

        float hRad = H_new * (3.14159265f / 180.0f);
        outOKLab.write(float4(L, C_new * cos(hRad) + crossA, C_new * sin(hRad) + crossB, 1.0f), gid);
    }

    // Fast separable box blur on OKLab L & L^2 for tile-invariant guided micro-contrast
    struct BlurParams { int w; int h; int radius; int stride; };

    kernel void v6BoxHorizL(
        texture2d<float, access::read>  inTex  [[texture(0)]],
        texture2d<float, access::write> outTex [[texture(1)]],
        constant BlurParams& p                 [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.w || int(gid.y) >= p.h) return;
        float sL = 0.0f, sL2 = 0.0f;
        int cnt = 0;
        for (int dx = -p.radius; dx <= p.radius; dx += p.stride) {
            int sx = clamp(int(gid.x) + dx, 0, p.w - 1);
            float L = inTex.read(uint2(sx, gid.y)).x;
            sL += L; sL2 += L * L; cnt++;
        }
        float inv = 1.0f / float(max(cnt, 1));
        outTex.write(float4(sL * inv, sL2 * inv, 0.0f, 1.0f), gid);
    }

    kernel void v6BoxVertL(
        texture2d<float, access::read>  inTex  [[texture(0)]],
        texture2d<float, access::write> outTex [[texture(1)]],
        constant BlurParams& p                 [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.w || int(gid.y) >= p.h) return;
        float s1 = 0.0f, s2 = 0.0f;
        int cnt = 0;
        for (int dy = -p.radius; dy <= p.radius; dy += p.stride) {
            int sy = clamp(int(gid.y) + dy, 0, p.h - 1);
            float2 v = inTex.read(uint2(gid.x, sy)).xy;
            s1 += v.x; s2 += v.y; cnt++;
        }
        float inv = 1.0f / float(max(cnt, 1));
        float mI = s1 * inv;
        float varI = max(s2 * inv - mI * mI, 0.0f);
        float a = varI / (varI + 0.012f);
        float b = mI - a * mI;
        outTex.write(float4(a, b, 0.0f, 1.0f), gid);
    }

    struct FinishParams {
        int tileW; int tileH;
        int cropX0; int cropY0;
        int outW; int outH;
        int globalX0; int globalY0;
        float microGain;
        float grainAmt;
        uint grainSeed;
        int isMono;
        int isPrint;
    };

    kernel void v6MicroContrastAndFinish(
        texture2d<float, access::read>  oklabTex [[texture(0)]],
        texture2d<float, access::read>  abTex    [[texture(1)]],
        texture2d<float, access::write> outRGBA  [[texture(2)]],
        constant FinishParams& p                 [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.outW || int(gid.y) >= p.outH) return;
        uint2 tc = uint2(uint(p.cropX0 + int(gid.x)), uint(p.cropY0 + int(gid.y)));
        float3 lab = oklabTex.read(tc).xyz;
        if (p.isPrint != 0) {
            float4 pack = oklabTex.read(tc);
            float yD = pack.x;
            float3 disp = pack.yzw;
            if (p.microGain > 0.005f) {
                float2 ab = abTex.read(tc).xy;
                float yBase = ab.x * yD + ab.y;
                float detail = yD - yBase;
                float env = sstep(0.08f, 0.24f, yD) * (1.0f - sstep(0.82f, 0.96f, yD));
                float delta = p.microGain * detail * env / (1.0f + abs(detail) / 0.05f);
                float scale = clamp((yD + delta) / max(yD, 1e-4f), 0.80f, 1.24f);
                disp = clamp(disp * scale, 0.0f, 1.0f);
            }
            if (p.grainAmt > 1e-4f) {
                uint gx = uint(p.globalX0 + int(gid.x));
                uint gy = uint(p.globalY0 + int(gid.y));
                uint h = (gx * 374761393u) ^ (gy * 668265263u) ^ (p.grainSeed * 2246822519u + 0x9e3779b9u);
                h = (h ^ (h >> 13)) * 1274126177u;
                float u1 = float(h & 0xffffu) / 65535.0f;
                float u2 = float((h >> 16) & 0xffffu) / 65535.0f;
                float tri = (u1 + u2 - 1.0f);
                float gEnv = sstep(0.05f, 0.22f, yD) * (1.0f - sstep(0.82f, 0.97f, yD));
                disp = clamp(disp + float3(tri * p.grainAmt * gEnv), 0.0f, 1.0f);
            }
            outRGBA.write(float4(disp, 1.0f), gid);
            return;
        }
        float L = lab.x;

        if (p.microGain > 0.005f) {
            float2 ab = abTex.read(tc).xy;
            float baseL = ab.x * L + ab.y;
            float detail = L - baseL;
            float env = sstep(0.08f, 0.22f, L) * (1.0f - sstep(0.84f, 0.96f, L));
            float edgeDamp = 1.0f / (1.0f + abs(detail) / 0.045f);
            float delta = 0.032f * tanh((p.microGain * detail * env * edgeDamp) / 0.032f);
            L = clamp(L + delta, 0.0f, 1.0f);
        }

        if (p.grainAmt > 1e-4f) {
            uint gx = uint(p.globalX0 + int(gid.x));
            uint gy = uint(p.globalY0 + int(gid.y));
            uint h = (gx * 374761393u) ^ (gy * 668265263u) ^ (p.grainSeed * 2246822519u + 0x9e3779b9u);
            h = (h ^ (h >> 13)) * 1274126177u;
            float u1 = float(h & 0xffffu) / 65535.0f;
            float u2 = float((h >> 16) & 0xffffu) / 65535.0f;
            float tri = (u1 + u2 - 1.0f);
            float gEnv = sstep(0.05f, 0.20f, L) * (1.0f - sstep(0.85f, 0.98f, L));
            L = clamp(L + tri * p.grainAmt * gEnv, 0.0f, 1.0f);
        }

        if (p.isMono != 0) {
            float o = srgbOETF(float3(L * L * L)).x;
            outRGBA.write(float4(o, o, o, 1.0f), gid);
        } else {
            float3 safeLab = p3GamutCompressOKLab(float3(L, lab.y, lab.z), 0.80f);
            float3 rgb = srgbOETF(softGamutContainP3(oklabToP3(safeLab)));
            outRGBA.write(float4(rgb, 1.0f), gid);
        }
    }

    // --- Calibrated Display-P3 Adaptive Live Viewfinder & Processed Fallback Kernel ---
    // Accounts for Apple's ALREADY tone-mapped & pre-saturated Display P3 ISP preview:
    //   - Dynamic YCbCr matrix & range (BT.709 full / BT.601 full / BT.709 video)
    //   - Sky chromaticity ceiling + gentle sky refinement (ZERO electric neon cyan sky!)
    //   - Neutral concrete/architecture protection (ZERO cyan sidewalk contamination!)
    //   - Matching look identity, hue relationships, silver panchromatic sky, and tonal mood!
    struct PreviewParams {
        int outW; int outH;
        int rotateRight;
        float cropFactor;
        float scaleX; float scaleY;
        int isBiPlanarYUV;
        int yuvMatrixMode;
        float expGain;
        float wbR; float wbB;
        float userContrast; float userSat;
        float contrastMul; float blackToe;
        float skyDensityEV; float skyTargetHue; float skyHuePull; float skyChromaMul;
        float neutralGuard; float daylightAdapt;
        float hiCoolA; float hiCoolB;
        float shTintA; float shTintB; float midTintA; float midTintB;
        float hShift0; float hShift1; float hShift2; float hShift3; float hShift4; float hShift5;
        float cMul0; float cMul1; float cMul2; float cMul3; float cMul4; float cMul5;
        float lShift0; float lShift1; float lShift2; float lShift3; float lShift4; float lShift5;
        float sunLeafWarm;
        int isMono;
        float monoSkyDarken; float monoWarmBoost;
        int printMatrix, printRange, printPrimaries, printTransfer;
        int printLook;
        float printHeadroom;
        int isFallbackMode;
        float printSceneScale, printScenePower;
        float userHiEV, userShEV;
    };

    inline float3 evalDisplayP3Adaptive(float3 rgbSrgb, float2 uv, constant PreviewParams& p) {
        float3 lin = srgbEOTF(clamp(rgbSrgb, 0.0f, 1.0f));
        // User exposure & warmth in linear P3 with soft highlight shoulder
        if (abs(p.expGain - 1.0f) > 1e-3f || abs(p.wbR - 1.0f) > 1e-3f) {
            lin *= p.expGain * float3(p.wbR, 1.0f, p.wbB);
            lin = lin / (1.0f + max(lin - 0.85f, float3(0.0f)) * 0.45f);
            lin = clamp(lin, 0.0f, 1.0f);
        }

        // Spatial upper-frame sky cue (pixel-chromaticity gated -> zero branch halos, zero false concrete hits!)
        float posPrior = 1.0f - sstep(0.45f, 0.78f, uv.y);
        float sm = lin.r + lin.g + lin.b + 1e-5f;
        float rn = lin.r / sm, gn = lin.g / sm, bn = lin.b / sm;
        float yLin = dot(lin, kLumaP3);
        float wSky = clamp(posPrior * sstep(0.035f, 0.13f, bn - rn) * sstep(-0.02f, 0.055f, bn - gn * 0.88f) * sstep(0.06f, 0.22f, yLin), 0.0f, 1.0f);

        // Neutral surface confidence (protects concrete, white buildings, asphalt from filter casts!)
        float spr = (max(lin.r, max(lin.g, lin.b)) - min(lin.r, min(lin.g, lin.b))) / (yLin + 1e-4f);
        float wNeut = clamp((1.0f - sstep(0.14f, 0.36f, spr)) * (1.0f - wSky), 0.0f, 1.0f);

        if (p.isMono != 0) {
            float blueEx = clamp((lin.b - 0.5f * (lin.r + lin.g)) / max(lin.b + 0.5f * (lin.r + lin.g), 1e-4f), 0.0f, 1.0f);
            float warmEx = clamp((lin.r - lin.b) / sm, 0.0f, 1.0f);
            float yM = 0.45f * lin.r + 0.47f * lin.g + 0.08f * lin.b;
            yM *= (1.0f - p.monoSkyDarken * 0.85f * max(pow(blueEx, 1.15f), wSky * 0.65f)) * (1.0f + p.monoWarmBoost * 0.8f * warmEx);
            float L = pow(clamp(yM, 0.0f, 1.0f), 1.0f / 3.0f);
            float cScale = (p.isFallbackMode != 0) ? 0.65f : 0.72f;
            float cRat = clamp((1.0f + (p.contrastMul - 1.0f) * cScale) * exp2(0.38f * p.userContrast), 0.85f, 1.32f);
            float piv = 0.50f;
            L = (L <= piv)
                ? piv * pow(clamp(L / piv, 0.0f, 1.0f), cRat)
                : 1.0f - (1.0f - piv) * pow(clamp((1.0f - L) / (1.0f - piv), 0.0f, 1.0f), 0.96f + (cRat - 1.0f) * 0.75f);
            L = clamp(L - p.blackToe * 1.4f * L * exp(-5.2f * L) * (1.0f - L), 0.0f, 1.0f);
            float o = srgbOETF(float3(L * L * L)).x;
            return float3(o);
        }

        // Gentle sky density on Display P3 preview (prevents washed-out sky without over-darkening Apple's ISP!)
        if (wSky > 0.01f) {
            float skyGain = exp2(clamp(p.skyDensityEV * 0.30f * wSky, -0.25f, 0.15f));
            lin = clamp(lin * skyGain, 0.0f, 1.0f);
        }

        float3 lab = p3ToOKLab(lin);
        float L = lab.x, oa = lab.y, ob = lab.z;

        // De-duplicated Display-P3 contrast (Apple ISP already applied base tone curve!)
        float cScale = (p.isFallbackMode != 0) ? 0.45f : 0.52f;
        float cRat = clamp((1.0f + (p.contrastMul - 1.0f) * cScale) * exp2(0.38f * p.userContrast), 0.86f, 1.28f);
        float piv = 0.50f;
        L = (L <= piv)
            ? piv * pow(clamp(L / piv, 0.0f, 1.0f), cRat)
            : 1.0f - (1.0f - piv) * pow(clamp((1.0f - L) / (1.0f - piv), 0.0f, 1.0f), 0.97f + (cRat - 1.0f) * 0.65f);
        L = clamp(L - p.blackToe * 1.15f * L * exp(-5.4f * L) * (1.0f - L), 0.0f, 1.0f);

        float C = sqrt(oa * oa + ob * ob);
        float H = atan2(ob, oa) * (180.0f / 3.14159265f);
        if (H < 0.0f) H += 360.0f;

        float dSkin = angleDeltaDeg(H, 46.0f) / 16.0f;
        float wSkin = clamp(exp(-0.5f * dSkin * dSkin) * sstep(0.015f, 0.045f, C) * (1.0f - sstep(0.11f, 0.17f, C)) * sstep(0.20f, 0.36f, L), 0.0f, 1.0f);

        float hs[6] = { p.hShift0, p.hShift1, p.hShift2, p.hShift3, p.hShift4, p.hShift5 };
        float cm[6] = { p.cMul0, p.cMul1, p.cMul2, p.cMul3, p.cMul4, p.cMul5 };
        float ls[6] = { p.lShift0, p.lShift1, p.lShift2, p.lShift3, p.lShift4, p.lShift5 };
        float fSum = 0.0f, hShift = 0.0f, cMul = 0.0f, lShift = 0.0f;
        for (int k = 0; k < 6; ++k) {
            float d = angleDeltaDeg(H, kFamC[k]) / kFamS[k];
            float wk = exp(-0.5f * d * d);
            fSum += wk; hShift += wk * hs[k]; cMul += wk * cm[k]; lShift += wk * ls[k];
        }
        float invFS = 1.0f / max(fSum, 1e-5f);
        hShift *= invFS; cMul *= invFS; lShift *= invFS;

        // De-duplicate saturation on already-vivid Apple ISP Display P3 preview!
        // Positive chroma boosts are damped to 0.55x (so Riviera/Azure skies NEVER turn electric neon cyan!),
        // while intentional desaturation (Chrome) keeps 0.85x strength!
        cMul = (cMul >= 1.0f) ? (1.0f + (cMul - 1.0f) * 0.55f) : (1.0f + (cMul - 1.0f) * 0.85f);
        hShift *= (1.0f - 0.85f * wSkin);
        cMul = 1.0f + (cMul - 1.0f) * (1.0f - 0.65f * wSkin);
        float neutRestraint = wNeut * p.neutralGuard * (1.0f - sstep(0.025f, 0.075f, C));
        cMul = 1.0f + (cMul - 1.0f) * (1.0f - 0.82f * neutRestraint);

        float H_new = H + hShift * 0.85f * sstep(0.014f, 0.052f, C);
        if (wSky > 0.01f && p.skyHuePull > 0.01f) {
            H_new += angleDeltaDeg(p.skyTargetHue, H_new) * (p.skyHuePull * 0.65f) * wSky * sstep(0.012f, 0.045f, C);
        }

        float C_new = C * cMul * p.userSat;
        // CRITICAL VIEWFINDER FIX: Smooth sky chroma ceiling (prevents Apple's already-vivid blue sky from becoming neon electric!)
        if (wSky > 0.01f && C_new > 0.088f) {
            float ex = C_new - 0.088f;
            float cSkyCap = 0.088f + 0.032f * log(1.0f + ex / 0.032f);
            C_new = mix(C_new, cSkyCap, wSky);
        }
        if (C_new > 0.140f) {
            float ex = C_new - 0.140f;
            C_new = 0.140f + 0.075f * log(1.0f + ex / 0.075f);
        }

        float cAct = sstep(0.022f, 0.10f, C_new);
        float lEnv = sstep(0.20f, 0.42f, L) * (1.0f - sstep(0.84f, 0.96f, L));
        L = clamp(L + clamp(lShift * 0.72f * cAct * lEnv * (1.0f - 0.75f * wSkin), -0.035f, 0.035f), 0.0f, 1.0f);

        float blackProt = sstep(0.04f, 0.15f, L);
        float whiteProt = 1.0f - sstep(0.91f, 0.99f, L);
        float wSh = (1.0f - sstep(0.16f, 0.48f, L)) * blackProt;
        float wHi = sstep(0.56f, 0.88f, L) * whiteProt;
        float wMid = max(0.0f, 1.0f - wSh - wHi) * blackProt * whiteProt;

        float castGuard = (1.0f - 0.86f * wSkin) * (1.0f - p.neutralGuard * wNeut);
        float crossA = (p.shTintA * wSh + p.midTintA * wMid) * castGuard * p.daylightAdapt * 0.80f
                     + p.hiCoolA * wHi * (1.0f - 0.55f * wSkin) * (1.0f - 0.30f * wNeut) * 0.78f;
        float crossB = (p.shTintB * wSh + p.midTintB * wMid) * castGuard * p.daylightAdapt * 0.80f
                     + p.hiCoolB * wHi * (1.0f - 0.55f * wSkin) * (1.0f - 0.30f * wNeut) * 0.78f;

        float hRad = H_new * (3.14159265f / 180.0f);
        float3 safeLab = p3GamutCompressOKLab(float3(L, C_new * cos(hRad) + crossA, C_new * sin(hRad) + crossB), 0.80f);
        return srgbOETF(softGamutContainP3(oklabToP3(safeLab)));
    }

    kernel void v6ViewfinderAdaptive(
        texture2d<float, access::sample> texY    [[texture(0)]],
        texture2d<float, access::sample> texCbCr [[texture(1)]],
        texture2d<float, access::write>  outTex  [[texture(2)]],
        constant PreviewParams& p                [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.outW || int(gid.y) >= p.outH) return;
        float2 uv = (float2(gid) + 0.5f) / float2(float(p.outW), float(p.outH));
        float invCrop = 1.0f / max(1.0f, p.cropFactor);
        float2 cUV = (uv - 0.5f) * float2(p.scaleX * invCrop, p.scaleY * invCrop) + 0.5f;
        float2 srcUV = (p.rotateRight != 0) ? float2(cUV.y, 1.0f - cUV.x) : cUV;
        constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);

        float3 rgb;
        if (p.printLook != 0) {
            float3 signal;
            if (p.isBiPlanarYUV != 0) {
                float yRawVF = texY.sample(s, srcUV).r;
                // Edge-gated optical micro-acutance on Y plane: razor-crisp viewfinder with zero halos or amplified shadow noise!
                float2 tx = float2(1.0f / float(max(texY.get_width(), 1u)), 1.0f / float(max(texY.get_height(), 1u)));
                float yAvg4 = 0.25f * (texY.sample(s, srcUV + float2(tx.x, 0.0f)).r
                                     + texY.sample(s, srcUV - float2(tx.x, 0.0f)).r
                                     + texY.sample(s, srcUV + float2(0.0f, tx.y)).r
                                     + texY.sample(s, srcUV - float2(0.0f, tx.y)).r);
                float yDet = yRawVF - yAvg4;
                float crispGate = sstep(0.07f, 0.22f, yRawVF) * (1.0f - sstep(0.88f, 0.99f, yRawVF))
                                * sstep(0.008f, 0.028f, abs(yDet)) * (1.0f - sstep(0.10f, 0.22f, abs(yDet)));
                float yCrisp = clamp(yRawVF + clamp(yDet * 0.48f * crispGate, -0.042f, 0.042f), 0.0f, 1.0f);
                signal = decodePrintVideo(yCrisp, texCbCr.sample(s, srcUV).rg, p.printMatrix, p.printRange);
            } else {
                signal = texY.sample(s, srcUV).rgb;
            }
            float3 scene = printVideoToScene(signal, p.printPrimaries, p.printTransfer, p.printSceneScale, p.printScenePower);

            // Real-time 60fps Cinema Halation tap ring for After Hours practical lights!
            if (p.printLook == 5) {
                float2 off1 = float2(0.008f, 0.008f);
                float2 off2 = float2(0.018f, 0.018f);
                float ySum = 0.0f;
                float2 taps[4] = { float2(off1.x, 0.0f), float2(-off1.x, 0.0f), float2(0.0f, off1.y), float2(0.0f, -off1.y) };
                for (int k = 0; k < 4; ++k) {
                    float yT = p.isBiPlanarYUV != 0 ? texY.sample(s, srcUV + taps[k]).r : dot(texY.sample(s, srcUV + taps[k]).rgb, kLumaP3);
                    ySum += sstep(0.82f, 0.99f, yT);
                }
                float yFar = 0.0f;
                float2 taps2[4] = { float2(off2.x, off2.y), float2(-off2.x, off2.y), float2(off2.x, -off2.y), float2(-off2.x, -off2.y) };
                for (int k = 0; k < 4; ++k) {
                    float yT = p.isBiPlanarYUV != 0 ? texY.sample(s, srcUV + taps2[k]).r : dot(texY.sample(s, srcUV + taps2[k]).rgb, kLumaP3);
                    yFar += sstep(0.84f, 0.99f, yT);
                }
                float hIn = (ySum * 0.25f) * (0.28f + 0.72f * p.daylightAdapt) * 0.24f;
                float hOut = (yFar * 0.25f) * (0.28f + 0.72f * p.daylightAdapt) * 0.16f;
                scene += float3(1.20f, 0.22f, 0.01f) * hIn + float3(0.90f, 0.35f, 0.04f) * hOut;
            }

            float3 scPos = max(scene, float3(0.0f));
            float sm = scPos.r + scPos.g + scPos.b + 1e-5f;
            float rn = scPos.r / sm, gn = scPos.g / sm, bn = scPos.b / sm;
            float ySc = dot(scPos, kLumaR20) * p.expGain;
            float dayGate = 1.0f - clamp(p.daylightAdapt, 0.0f, 1.0f);
            float posPrior = 1.0f - sstep(0.35f, 0.72f, uv.y);
            float wSky = clamp(dayGate * posPrior * sstep(0.032f, 0.135f, bn - rn) * sstep(-0.015f, 0.055f, bn - gn * 0.88f) * sstep(0.16f, 0.48f, ySc), 0.0f, 1.0f);
            float2 vc = (uv - 0.5f) * 2.0f;
            float r2 = vc.x * vc.x * 0.85f + vc.y * vc.y * 0.95f;
            float subjMask = 0.48f * exp(-0.5f * r2 / 0.50f) * (1.0f - wSky);

            float3 disp = renderStudioGrade(
                scene, p.printLook, uv, p.expGain, float3(p.wbR, 1.0f, p.wbB),
                p.userContrast, p.userSat, p.daylightAdapt,
                wSky, subjMask, 0.0f, 0.0f, p.userHiEV, p.userShEV
            );
            outTex.write(float4(disp, 1.0f), gid);
            return;
        }
        if (p.isBiPlanarYUV != 0) {
            float y = texY.sample(s, srcUV).r;
            float2 cbcr = texCbCr.sample(s, srcUV).rg - float2(0.5f);
            if (p.yuvMatrixMode == 2) {
                // Video-range BT.709 (16..235 / 16..240)
                float ys = (y - 16.0f / 255.0f) * (255.0f / 219.0f);
                float2 cs = cbcr * (255.0f / 224.0f);
                rgb = float3(ys + 1.5748f * cs.y, ys - 0.187324f * cs.x - 0.468124f * cs.y, ys + 1.8556f * cs.x);
            } else if (p.yuvMatrixMode == 1) {
                // Full-range BT.601
                rgb = float3(y + 1.402f * cbcr.y, y - 0.344136f * cbcr.x - 0.714136f * cbcr.y, y + 1.772f * cbcr.x);
            } else {
                // Full-range BT.709 (standard Apple 420f P3 / 709)
                rgb = float3(y + 1.5748f * cbcr.y, y - 0.187324f * cbcr.x - 0.468124f * cbcr.y, y + 1.8556f * cbcr.x);
            }
            rgb = clamp(rgb, 0.0f, 1.0f);
        } else {
            rgb = clamp(texY.sample(s, srcUV).rgb, 0.0f, 1.0f);
        }

        float3 graded = evalDisplayP3Adaptive(rgb, uv, p);
        outTex.write(float4(graded, 1.0f), gid);
    }

    kernel void v6DisplayP3RGBA(
        texture2d<float, access::read>  inTex  [[texture(0)]],
        texture2d<float, access::write> outTex [[texture(1)]],
        constant PreviewParams& p              [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.outW || int(gid.y) >= p.outH) return;
        float2 uv = (float2(gid) + 0.5f) / float2(float(p.outW), float(p.outH));
        float3 rgb = inTex.read(gid).rgb;
        if (p.printLook != 0) {
            float3 scene = printVideoToScene(rgb, p.printPrimaries, p.printTransfer, p.printSceneScale, p.printScenePower);
            float3 scPos = max(scene, float3(0.0f));
            float sm = scPos.r + scPos.g + scPos.b + 1e-5f;
            float rn = scPos.r / sm, gn = scPos.g / sm, bn = scPos.b / sm;
            float ySc = dot(scPos, kLumaR20) * p.expGain;
            float dayGate = 1.0f - clamp(p.daylightAdapt, 0.0f, 1.0f);
            float posPrior = 1.0f - sstep(0.35f, 0.72f, uv.y);
            float wSky = clamp(dayGate * posPrior * sstep(0.032f, 0.135f, bn - rn) * sstep(-0.015f, 0.055f, bn - gn * 0.88f) * sstep(0.16f, 0.48f, ySc), 0.0f, 1.0f);
            float2 vc = (uv - 0.5f) * 2.0f;
            float r2 = vc.x * vc.x * 0.85f + vc.y * vc.y * 0.95f;
            float subjMask = 0.48f * exp(-0.5f * r2 / 0.50f) * (1.0f - wSky);
            float3 disp = renderStudioGrade(
                scene, p.printLook, uv, p.expGain, float3(p.wbR, 1.0f, p.wbB),
                p.userContrast, p.userSat, p.daylightAdapt,
                wSky, subjMask, 0.0f, 0.0f, p.userHiEV, p.userShEV
            );
            outTex.write(float4(disp, 1.0f), gid);
            return;
        }
        float3 graded = evalDisplayP3Adaptive(rgb, uv, p);
        outTex.write(float4(graded, 1.0f), gid);
    }
    """

    // MARK: - Live Viewfinder Temporal Adaptation Controller (~5 Hz async, zero frame stalls)

    // The capture buffer and Metal views are retained across queues and used read-only.
    private struct PreviewBuffer: @unchecked Sendable {
        let pixels: CVPixelBuffer
        var luma: CVMetalTexture?
        var chroma: CVMetalTexture?
    }

    private final class LivePreviewAdapter {
        private let lock = NSLock()
        private let queue = DispatchQueue(label: "bettercam.v6.preview.analyzer", qos: .utility)
        private var busy = false
        private var lastUpdateUptime: TimeInterval = 0
        private var smoothedDaylightAdapt: Float = 0.35
        private var smoothedNeutralGuard: Float = 0.88
        private var lastMeanLuma: Float = 0.35
        private var printGrade = PhotographicPrint.PreviewGrade()
        private var printSceneGeneration: Int?

        func printState(generation: Int) -> PhotographicPrint.PreviewGrade {
            lock.withLock { printSceneGeneration == generation ? printGrade : PhotographicPrint.PreviewGrade() }
        }

        func currentFactors(for look: LookID) -> (daylightAdapt: Float, neutralGuard: Float) {
            let intent = look.intent
            return lock.withLock {
                let da: Float = intent.isNightLook ? smoothedDaylightAdapt : 1.0
                let ng = intent.neutralGuardFloor * smoothedNeutralGuard
                return (da, ng)
            }
        }

        func ingestIfDue(pixelBuffer: CVPixelBuffer, crop: Double, generation: Int, isPrint: Bool) {
            let now = ProcessInfo.processInfo.systemUptime
            let shouldRun: Bool = lock.withLock {
                guard !busy, now - lastUpdateUptime >= 0.20 || (isPrint && printSceneGeneration != generation) else { return false }
                busy = true
                lastUpdateUptime = now
                return true
            }
            guard shouldRun else { return }
            let frame = PreviewBuffer(pixels: pixelBuffer)
            queue.async { [weak self] in
                guard let self else { return }
                let pb = frame.pixels
                defer { self.lock.withLock { self.busy = false } }

                if isPrint {
                    let target = PhotoEngineV6.analyzePrintPreview(pb, crop: crop)
                    self.lock.withLock {
                        let changed = self.printSceneGeneration != generation
                        self.printSceneGeneration = generation
                        let alpha: Float = changed ? 1 : 0.23
                        self.printGrade.exposure += alpha * (target.exposure - self.printGrade.exposure)
                        self.printGrade.headroom += alpha * (target.headroom - self.printGrade.headroom)
                        self.printGrade.atmosphere += alpha * (target.atmosphere - self.printGrade.atmosphere)
                        self.printGrade.sceneScale += alpha * (target.sceneScale - self.printGrade.sceneScale)
                        self.printGrade.scenePower += alpha * (target.scenePower - self.printGrade.scenePower)
                    }
                    return
                }
                guard CVPixelBufferLockBaseAddress(pb, .readOnly) == kCVReturnSuccess else { return }
                defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
                let fmt = CVPixelBufferGetPixelFormatType(pb)
                var sumY: Float = 0, darkCount: Int = 0, samples: Int = 0
                if fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange || fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange {
                    let w = CVPixelBufferGetWidthOfPlane(pb, 0)
                    let h = CVPixelBufferGetHeightOfPlane(pb, 0)
                    let bpr = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
                    if let base = CVPixelBufferGetBaseAddressOfPlane(pb, 0) {
                        let stepX = max(1, w / 32), stepY = max(1, h / 24)
                        for y in stride(from: 0, to: h, by: stepY) {
                            let row = base.advanced(by: y * bpr).assumingMemoryBound(to: UInt8.self)
                            for x in stride(from: 0, to: w, by: stepX) {
                                let yf = Float(row[x]) / 255.0
                                sumY += yf
                                if yf < 0.24 { darkCount += 1 }
                                samples += 1
                            }
                        }
                    }
                }
                guard samples >= 32 else { return }
                let meanY = sumY / Float(samples)
                let darkFrac = Float(darkCount) / Float(samples)
                // Estimate night/twilight vs bright daylight smoothly from live ISP preview luma distribution
                let nightEst = PhotoEngineV6.smoothstep(0.32, 0.14, meanY) * PhotoEngineV6.smoothstep(0.45, 0.78, darkFrac)
                let targetDayAdapt = PhotoEngineV6.mix(0.30, 1.0, nightEst)
                let targetNeutScale = 1.0 - 0.65 * nightEst
                self.lock.withLock {
                    // Scene-cut detection: snap faster if mean luma jumps > 0.18
                    let alpha: Float = abs(meanY - self.lastMeanLuma) > 0.18 ? 0.65 : 0.25
                    self.lastMeanLuma = meanY
                    self.smoothedDaylightAdapt += (targetDayAdapt - self.smoothedDaylightAdapt) * alpha
                    self.smoothedNeutralGuard += (targetNeutScale - self.smoothedNeutralGuard) * alpha
                }
            }
        }
    }

    // MARK: - Metal Runtime & Tiled GPU Execution

    private final class MetalRuntime {
        static let shared: MetalRuntime? = MetalRuntime()

        let device: MTLDevice
        let queue: MTLCommandQueue
        let previewQueue: MTLCommandQueue
        let stillTileExecution = NSLock()
        let ciRec2020: CIContext
        let ciDisplayP3: CIContext
        let gradePipe: MTLComputePipelineState
        let blurHPipe: MTLComputePipelineState
        let blurVPipe: MTLComputePipelineState
        let finishPipe: MTLComputePipelineState
        let vfPipe: MTLComputePipelineState
        let rgbaPipe: MTLComputePipelineState
        let textureCache: CVMetalTextureCache?
        let vfInFlight = DispatchSemaphore(value: 3)
        let previewAdapter = LivePreviewAdapter()

        private let tileLock = NSLock()
        private var poolW = 0, poolH = 0, poolOutW = 0, poolOutH = 0
        private var inR20Tex: MTLTexture?
        private var okLabTex: MTLTexture?
        private var tmpBlurTex: MTLTexture?
        private var abBlurTex: MTLTexture?
        private var outRGBA8Tex: MTLTexture?
        private var outRGBA16Tex: MTLTexture?

        private init?() {
            guard let dev = MTLCreateSystemDefaultDevice(),
                  let q = dev.makeCommandQueue(), let previewQueue = dev.makeCommandQueue() else { return nil }
            self.device = dev
            self.queue = q
            self.previewQueue = previewQueue
            self.ciRec2020 = CIContext(mtlCommandQueue: q, options: [
                .workingColorSpace: PhotoEngineV6.workingRec2020,
                .workingFormat: CIFormat.RGBAh,
                .cacheIntermediates: false,
            ])
            self.ciDisplayP3 = CIContext(mtlCommandQueue: q, options: [
                .workingColorSpace: PhotoEngineV6.outputDisplayP3,
                .workingFormat: CIFormat.RGBA8,
                .cacheIntermediates: false,
            ])
            do {
                let lib = try dev.makeLibrary(source: PhotoEngineV6.metalSource, options: nil)
                guard let f1 = lib.makeFunction(name: "v6AdaptiveGradeTile"),
                      let f2 = lib.makeFunction(name: "v6BoxHorizL"),
                      let f3 = lib.makeFunction(name: "v6BoxVertL"),
                      let f4 = lib.makeFunction(name: "v6MicroContrastAndFinish"),
                      let f5 = lib.makeFunction(name: "v6ViewfinderAdaptive"),
                      let f6 = lib.makeFunction(name: "v6DisplayP3RGBA") else { return nil }
                self.gradePipe  = try dev.makeComputePipelineState(function: f1)
                self.blurHPipe  = try dev.makeComputePipelineState(function: f2)
                self.blurVPipe  = try dev.makeComputePipelineState(function: f3)
                self.finishPipe = try dev.makeComputePipelineState(function: f4)
                self.vfPipe     = try dev.makeComputePipelineState(function: f5)
                self.rgbaPipe   = try dev.makeComputePipelineState(function: f6)
            } catch {
                PhotoEngineV6.log.error("V6 Metal compile error: \(error.localizedDescription, privacy: .public)")
                return nil
            }
            var tc: CVMetalTextureCache?
            CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, dev, nil, &tc)
            self.textureCache = tc
        }

        func purgeTilePool() {
            tileLock.withLock {
                inR20Tex = nil; okLabTex = nil; tmpBlurTex = nil; abBlurTex = nil
                outRGBA8Tex = nil; outRGBA16Tex = nil
                poolW = 0; poolH = 0; poolOutW = 0; poolOutH = 0
            }
        }

        func acquireTileTextures(tileW: Int, tileH: Int, outW: Int, outH: Int, bits16: Bool)
            -> (inR20: MTLTexture, okLab: MTLTexture, tmpBlur: MTLTexture, abBlur: MTLTexture, outTex: MTLTexture)?
        {
            return tileLock.withLock {
                if poolW < tileW || poolH < tileH || inR20Tex == nil {
                    let w = max(poolW, tileW), h = max(poolH, tileH)
                    func makeTex(_ fmt: MTLPixelFormat, storage: MTLStorageMode = .private) -> MTLTexture? {
                        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: w, height: h, mipmapped: false)
                        d.usage = [.shaderRead, .shaderWrite]
                        d.storageMode = storage
                        return device.makeTexture(descriptor: d)
                    }
                    guard let tIn = makeTex(.rgba16Float),
                          let tOK = makeTex(.rgba16Float),
                          let tTmp = makeTex(.rg16Float),
                          let tAB = makeTex(.rg16Float) else { return nil }
                    inR20Tex = tIn; okLabTex = tOK; tmpBlurTex = tTmp; abBlurTex = tAB
                    poolW = w; poolH = h
                }
                if poolOutW < outW || poolOutH < outH || (bits16 ? outRGBA16Tex == nil : outRGBA8Tex == nil) {
                    let ow = max(poolOutW, outW), oh = max(poolOutH, outH)
                    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: bits16 ? .rgba16Unorm : .rgba8Unorm, width: ow, height: oh, mipmapped: false)
                    d.usage = [.shaderRead, .shaderWrite]
                    d.storageMode = .shared
                    guard let tOut = device.makeTexture(descriptor: d) else { return nil }
                    if bits16 { outRGBA16Tex = tOut } else { outRGBA8Tex = tOut }
                    poolOutW = ow; poolOutH = oh
                }
                guard let tIn = inR20Tex, let tOK = okLabTex, let tTmp = tmpBlurTex, let tAB = abBlurTex,
                      let tOut = bits16 ? outRGBA16Tex : outRGBA8Tex else { return nil }
                return (tIn, tOK, tTmp, tAB, tOut)
            }
        }

        func makeProxyTexture4(_ a: [Float], _ b: [Float], _ c: [Float], _ d: [Float], width w: Int, height h: Int) -> MTLTexture? {
            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
            desc.usage = [.shaderRead]
            desc.storageMode = .shared
            guard let tex = device.makeTexture(descriptor: desc) else { return nil }
            var fp16 = [Float16](repeating: 0, count: w * h * 4)
            for i in 0..<(w * h) {
                fp16[i * 4]     = Float16(a[i])
                fp16[i * 4 + 1] = Float16(b[i])
                fp16[i * 4 + 2] = Float16(c[i])
                fp16[i * 4 + 3] = Float16(d[i])
            }
            fp16.withUnsafeBytes { raw in
                tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: raw.baseAddress!, bytesPerRow: w * 8)
            }
            return tex
        }
    }

    // MARK: - Native-Resolution 2D Tiled Still Render

    static func renderStillCGImage(
        url: URL,
        look: LookID,
        captureBias: Double = 0.0,
        crop: Double = 1.0,
        maxSide: CGFloat = 0,
        userEV: Double = 0.0,
        userWarmth: Double = 0.0,
        userContrast: Double = 0.0,
        userSaturation: Double = 1.0,
        userHighlights: Double = 0.0,
        userShadows: Double = 0.0,
        userSubject: Double = 0.0,
        enableMicro: Bool = true,
        enableGrain: Bool = true,
        enableVision: Bool = true,
        grainSeed: UInt32 = 1337, savedPlan: V6GradePlan? = nil,
        tileSize: Int = 1024,
        bits16: Bool = false
    ) -> (image: CGImage, telemetry: RenderTelemetry)? {
        let t0 = ProcessInfo.processInfo.systemUptime
        guard let rt = MetalRuntime.shared else { return nil }
        guard let prep = prepareGlobal(url: url, look: look, captureBias: captureBias, crop: crop, userEV: userEV, enableVision: enableVision) else {
            return nil
        }
        guard let dec = PhotoEngineV5.makeCleanDecoder(url: url, captureBias: captureBias, scaleFactor: 1.0) else { return nil }
        let longNat = max(dec.meta.nativeWidth, dec.meta.nativeHeight)
        if maxSide > 0 && Double(longNat) > Double(maxSide) * crop {
            dec.filter.scaleFactor = Float(min(1.0, Double(maxSide) * crop / Double(longNat)))
        }
        guard var img = dec.filter.outputImage else { return nil }
        if crop > 1.001 {
            let e = img.extent, cw = e.width / crop, ch = e.height / crop
            let cropRect = CGRect(x: e.midX - cw * 0.5, y: e.midY - ch * 0.5, width: cw, height: ch)
            img = img.cropped(to: look.isPrint ? cropRect.integral.intersection(e) : cropRect)
        }
        let fullExt = img.extent.integral
        let fullW = Int(fullExt.width), fullH = Int(fullExt.height)
        guard fullW >= 8, fullH >= 8 else { return nil }

        guard let guidanceTex = rt.makeProxyTexture4(prep.baseA, prep.baseB, prep.skyEnvelope, prep.subjectMask, width: prep.pw, height: prep.ph),
              let maskTex = rt.makeProxyTexture4(prep.neutralMap, prep.halationMap, prep.halationOuter, prep.bloomMap, width: prep.pw, height: prep.ph) else {
            return nil
        }

        var plan = prep.plan
        if look.isPrint {
            if let savedPlan, savedPlan.version == PhotographicPrint.planVersion { plan = savedPlan }
            plan.creativeLookID = look.rawValue
        }
        let intent = look.intent
        let rMicro = enableMicro ? max(3, min(18, Int((Double(min(fullW, fullH)) * 0.0085).rounded()))) : 0
        let microStride = rMicro > 8 ? 2 : 1
        let pad = enableMicro ? (rMicro + 4) : 0
        let studioBloom: Float = {
            switch look.printIndex {
            case 1: return 0.05 // Azure
            case 2: return 0.00 // Chrome
            case 3: return 0.10 // Riviera
            case 4: return 0.07 // Chroma
            case 5: return 0.18 // After Hours
            case 6: return 0.14 // Blue Hour
            case 7: return 0.06 // Silver
            default: return 0.0
            }
        }()

        func mmHost(_ x: Float) -> Float {
            let xp = powf(max(x, 0), 1.24)
            let f = xp / (xp + powf(0.42, 1.24))
            return (f * f) / (f + 0.004)
        }
        let mmW = mmHost(plan.highlightShoulderW)
        // Incomplete chromatic adaptation for warm indoor tungsten RAWs (asShotTemp < 4600K):
        // CIRAWFilter 100% neutralizes warm lamps to clinical D65 grey, whereas human vision and
        // Apple's live ISP preserve ~30% of cozy warm indoor atmosphere. Restore that warmth on RAW stills!
        var tungstenWarm: Float = 0.0
        if look.isPrint, let temp = plan.asShotTemperature, temp > 1500, temp < 4600 {
            let t = clamp((4600.0 - temp) / (4600.0 - 2700.0), 0.0, 1.0)
            let smoothT = t * t * (3.0 - 2.0 * t)
            // Keep warm cozy indoor atmosphere across looks (slightly gentler on cool Blue Hour / After Hours)
            let lookScale: Float = look.isNightLook ? 0.55 : 1.0
            tungstenWarm = smoothT * 0.48 * lookScale
        }
        let wbR = exp2f(0.22 * Float(userWarmth) + 0.15 * tungstenWarm)
        let wbB = exp2f(-0.22 * Float(userWarmth) - 0.20 * tungstenWarm)

        let bpc = bits16 ? 16 : 8
        let bpp = bits16 ? 8 : 4
        let outRowBytes = fullW * bpp
        var outBytes = Data(count: fullH * outRowBytes)

        var tilesRendered = 0
        let ts = max(256, tileSize)
        var ty = 0
        while ty < fullH {
            let outH = min(ts, fullH - ty)
            var tx = 0
            while tx < fullW {
                rt.stillTileExecution.lock()
                defer { rt.stillTileExecution.unlock() }
                let outW = min(ts, fullW - tx)
                let x0 = max(0, tx - pad), y0 = max(0, ty - pad)
                let x1 = min(fullW, tx + outW + pad), y1 = min(fullH, ty + outH + pad)
                let tw = x1 - x0, th = y1 - y0
                guard let pool = rt.acquireTileTextures(tileW: tw, tileH: th, outW: outW, outH: outH, bits16: bits16),
                      let cb = rt.queue.makeCommandBuffer() else { return nil }

                // Render ONLY this tile from CIRAWFilter directly into pool.inR20 rows [0..<th] (top-left origin!).
                // Explicitly flip tileImg in its own (0..tw, 0..th) bounds with isFlipped = false so partial edge
                // tiles and smaller tileSize passes NEVER shift inside a larger pooled texture!
                let ciY = fullExt.minY + CGFloat(fullH - y1)
                let ciRect = CGRect(x: fullExt.minX + CGFloat(x0), y: ciY, width: CGFloat(tw), height: CGFloat(th))
                let tileImg = img.cropped(to: ciRect)
                    .transformed(by: CGAffineTransform(translationX: -ciRect.minX, y: -ciRect.minY))
                    .transformed(by: CGAffineTransform(scaleX: 1, y: -1).translatedBy(x: 0, y: -CGFloat(th)))
                let dest = CIRenderDestination(mtlTexture: pool.inR20, commandBuffer: cb)
                dest.colorSpace = workingRec2020
                dest.isFlipped = false
                guard (try? rt.ciRec2020.startTask(toRender: tileImg, from: CGRect(x: 0, y: 0, width: tw, height: th), to: dest, at: .zero)) != nil else { return nil }

                // Pass 1: V6 Adaptive Primary + Tone Equalizer + DRT + Spatial OKLab Grade
                var sp = StillKernelParams(
                    tileW: Int32(tw), tileH: Int32(th), tileX0: Int32(x0), tileY0: Int32(y0),
                    fullW: Int32(fullW), fullH: Int32(fullH),
                    expGain: exp2f(plan.globalExposureEV + Float(userEV)),
                    wbR: wbR, wbG: 1.0, wbB: wbB,
                    userContrast: Float(userContrast), userSat: Float(userSaturation),
                    userHiEV: Float(userHighlights), userShEV: Float(userShadows),
                    pivotLog2: plan.pivotLog2,
                    zone0: plan.zoneEV[0], zone1: plan.zoneEV[1], zone2: plan.zoneEV[2], zone3: plan.zoneEV[3],
                    zone4: plan.zoneEV[4], zone5: plan.zoneEV[5], zone6: plan.zoneEV[6],
                    skyEV: plan.skyExposureEV, skyChromaMul: plan.skyChromaScale,
                    skyTargetHue: plan.skyTargetHueDeg, skyHuePull: intent.skyHuePullStrength,
                    skyThreshY: plan.skyThresholdY, isTwilightSky: plan.isTwilightSky ? 1 : 0,
                    subjEV: plan.subjectExposureEV + (look.isPrint ? Float(userSubject) : 0),
                    subjContrast: plan.subjectContrastBoost,
                    neutralGuard: plan.neutralProtectionStrength, daylightAdapt: plan.daylightLookAdaptation,
                    shadeCleanup: plan.shadeCoolCleanup, shadeCastA: plan.shadeCastA, shadeCastB: plan.shadeCastB,
                    contrastRatio: plan.contrastRatio, tonalPivot: plan.tonalPivot, blackToe: plan.blackAnchorDepth,
                    shadowMidLift: intent.shadowMidLift, mmW: mmW,
                    hiCoolA: intent.highlightCoolA, hiCoolB: intent.highlightCoolB,
                    shTintA: intent.shadowTintA, shTintB: intent.shadowTintB,
                    midTintA: intent.midTintA, midTintB: intent.midTintB,
                    hShift0: intent.hueShiftDeg.0, hShift1: intent.hueShiftDeg.1, hShift2: intent.hueShiftDeg.2,
                    hShift3: intent.hueShiftDeg.3, hShift4: intent.hueShiftDeg.4, hShift5: intent.hueShiftDeg.5,
                    cMul0: intent.chromaMul.0, cMul1: intent.chromaMul.1, cMul2: intent.chromaMul.2,
                    cMul3: intent.chromaMul.3, cMul4: intent.chromaMul.4, cMul5: intent.chromaMul.5,
                    lShift0: intent.lumShift.0, lShift1: intent.lumShift.1, lShift2: intent.lumShift.2,
                    lShift3: intent.lumShift.3, lShift4: intent.lumShift.4, lShift5: intent.lumShift.5,
                    sunLeafWarm: intent.sunLeafWarmShift,
                    isMono: intent.isMono ? 1 : 0,
                    monoSkyDarken: intent.monoSkyDarken, monoSkinLift: intent.monoSkinLift, monoWarmBoost: intent.monoWarmBoost,
                    hasHalation: intent.enablesHalation ? 1 : 0,
                    printLook: look.printIndex, printHeadroom: plan.highlightShoulderW,
                    studioHarshSun: plan.harshSunShadeConfidence,
                    studioNight: plan.nightConfidence,
                    studioTwilight: plan.twilightConfidence,
                    studioBloomAmt: studioBloom
                )
                let tg = MTLSize(width: 16, height: 16, depth: 1)
                guard let enc = cb.makeComputeCommandEncoder() else { return nil }
                do {
                    enc.setComputePipelineState(rt.gradePipe)
                    enc.setTexture(pool.inR20, index: 0)
                    enc.setTexture(guidanceTex, index: 1)
                    enc.setTexture(maskTex, index: 2)
                    enc.setTexture(pool.okLab, index: 3)
                    enc.setBytes(&sp, length: MemoryLayout<StillKernelParams>.stride, index: 0)
                    enc.dispatchThreads(MTLSize(width: tw, height: th, depth: 1), threadsPerThreadgroup: tg)

                    // Pass 2: Guided Micro-Contrast Separable Box Blur on OKLab L
                    if enableMicro && rMicro > 0 {
                        var bp = (Int32(tw), Int32(th), Int32(rMicro), Int32(microStride))
                        enc.setComputePipelineState(rt.blurHPipe)
                        enc.setTexture(pool.okLab, index: 0)
                        enc.setTexture(pool.tmpBlur, index: 1)
                        enc.setBytes(&bp, length: 16, index: 0)
                        enc.dispatchThreads(MTLSize(width: tw, height: th, depth: 1), threadsPerThreadgroup: tg)

                        enc.setComputePipelineState(rt.blurVPipe)
                        enc.setTexture(pool.tmpBlur, index: 0)
                        enc.setTexture(pool.abBlur, index: 1)
                        enc.setBytes(&bp, length: 16, index: 0)
                        enc.dispatchThreads(MTLSize(width: tw, height: th, depth: 1), threadsPerThreadgroup: tg)
                    }

                    // Pass 3: Micro-Contrast + PCG Grain + Exact P3 Gamut Compression -> Output Tile
                    var fp = FinishKernelParams(
                        tileW: Int32(tw), tileH: Int32(th),
                        cropX0: Int32(tx - x0), cropY0: Int32(ty - y0),
                        outW: Int32(outW), outH: Int32(outH),
                        globalX0: Int32(tx), globalY0: Int32(ty),
                        microGain: enableMicro ? (look.isPrint ? PhotographicPrint.clarityGain(for: look.printIndex) * (1.0 - 0.65 * plan.noiseRisk) : plan.microContrastGain) : 0,
                        grainAmt: enableGrain ? ((look.isPrint ? PhotographicPrint.grainAmount(for: look.printIndex) : intent.grainAmount) * (1.0 - 0.65 * plan.noiseRisk)) : 0,
                        grainSeed: grainSeed,
                        isMono: intent.isMono ? 1 : 0, isPrint: look.isPrint ? 1 : 0
                    )
                    enc.setComputePipelineState(rt.finishPipe)
                    enc.setTexture(pool.okLab, index: 0)
                    enc.setTexture(pool.abBlur, index: 1)
                    enc.setTexture(pool.outTex, index: 2)
                    enc.setBytes(&fp, length: MemoryLayout<FinishKernelParams>.stride, index: 0)
                    enc.dispatchThreads(MTLSize(width: outW, height: outH, depth: 1), threadsPerThreadgroup: tg)
                    enc.endEncoding()
                }
                cb.commit()
                cb.waitUntilCompleted()
                guard cb.status == .completed else { return nil }

                // Copy tile bytes into final full-res Display P3 buffer
                let tileRowBytes = outW * bpp
                outBytes.withUnsafeMutableBytes { dstRaw in
                    let dstBase = dstRaw.baseAddress!
                    var tileTmp = [UInt8](repeating: 0, count: outH * tileRowBytes)
                    tileTmp.withUnsafeMutableBytes { tmpRaw in
                        pool.outTex.getBytes(tmpRaw.baseAddress!, bytesPerRow: tileRowBytes, from: MTLRegionMake2D(0, 0, outW, outH), mipmapLevel: 0)
                        for row in 0..<outH {
                            memcpy(dstBase.advanced(by: (ty + row) * outRowBytes + tx * bpp),
                                   tmpRaw.baseAddress!.advanced(by: row * tileRowBytes),
                                   tileRowBytes)
                        }
                    }
                }
                tilesRendered += 1
                tx += ts
            }
            ty += ts
        }

        let bitmapInfo: CGBitmapInfo = bits16
            ? CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder16Little.rawValue)
            : CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue)
        guard let provider = CGDataProvider(data: outBytes as CFData),
              let cg = CGImage(
                width: fullW, height: fullH, bitsPerComponent: bpc, bitsPerPixel: bpc * 4,
                bytesPerRow: outRowBytes, space: outputDisplayP3, bitmapInfo: bitmapInfo,
                provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
              ) else { return nil }

        let dt = ProcessInfo.processInfo.systemUptime - t0
        let tel = RenderTelemetry(lookID: look, plan: plan, tilesRendered: tilesRendered, renderSeconds: dt, outputSource: look.isPrint ? "bettercamRawStudio" : "bettercamRawV6")
        lastTelemetryLock.withLock { _lastTelemetry = tel }
        Task { @MainActor in
            PhotoEngineV6Status.shared.clearError()
            PhotoEngineV6Status.shared.recordRender("\(look.isPrint ? "Studio" : "V6") \(look.name) [\(plan.sceneRegime)] \(tilesRendered)t \(Int(dt * 1000))ms")
        }
        return (cg, tel)
    }

    // MARK: - Full-Resolution Exports (JPEG & True 10-bit Display P3 HEIF)

    static func writeTiledJPEG(
        url: URL, to dst: URL, look: LookID, captureBias: Double = 0.0, crop: Double = 1.0,
        userEV: Double = 0.0, userWarmth: Double = 0.0, userContrast: Double = 0.0,
        userSaturation: Double = 1.0, userHighlights: Double = 0.0, userShadows: Double = 0.0,
        userSubject: Double = 0.0, grainSeed: UInt32 = 1337, savedPlan: V6GradePlan? = nil,
        metadata: [String: Any], quality: CGFloat = 0.95
    ) -> Bool {
        guard let res = renderStillCGImage(
            url: url, look: look, captureBias: captureBias, crop: crop, maxSide: 0,
            userEV: userEV, userWarmth: userWarmth, userContrast: userContrast,
            userSaturation: userSaturation, userHighlights: userHighlights, userShadows: userShadows, userSubject: userSubject,
            grainSeed: grainSeed, savedPlan: savedPlan, bits16: false
        ) else { return false }
        return writeCGImage(res.image, to: dst, uti: UTType.jpeg.identifier, metadata: enrichedMeta(metadata, tel: res.telemetry), quality: quality)
    }

    static func writeTiledHEIF10(
        url: URL, to dst: URL, look: LookID, captureBias: Double = 0.0, crop: Double = 1.0,
        userEV: Double = 0.0, userWarmth: Double = 0.0, userContrast: Double = 0.0,
        userSaturation: Double = 1.0, userHighlights: Double = 0.0, userShadows: Double = 0.0,
        userSubject: Double = 0.0, grainSeed: UInt32 = 1337, savedPlan: V6GradePlan? = nil,
        metadata: [String: Any], quality: CGFloat = 0.94
    ) -> Bool {
        guard let rt = MetalRuntime.shared,
              let res = renderStillCGImage(
                url: url, look: look, captureBias: captureBias, crop: crop, maxSide: 0,
                userEV: userEV, userWarmth: userWarmth, userContrast: userContrast,
                userSaturation: userSaturation, userHighlights: userHighlights, userShadows: userShadows, userSubject: userSubject,
                grainSeed: grainSeed, savedPlan: savedPlan, bits16: true
              ) else { return false }
        let meta = enrichedMeta(metadata, tel: res.telemetry)
        let ci = CIImage(cgImage: res.image).settingProperties(meta)
        do {
            try rt.ciDisplayP3.writeHEIF10Representation(of: ci, to: dst, colorSpace: outputDisplayP3, options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: quality])
            return true
        } catch {
            return writeCGImage(res.image, to: dst, uti: UTType.heic.identifier, metadata: meta, quality: quality)
        }
    }

    private static func enrichedMeta(_ base: [String: Any], tel: RenderTelemetry) -> [String: Any] {
        var meta = base
        var tiff = (meta[kCGImagePropertyTIFFDictionary as String] as? [String: Any]) ?? [:]
        let prev = (tiff[kCGImagePropertyTIFFImageDescription as String] as? String) ?? ""
        let p = tel.plan
        let tag: String
        if tel.lookID.isPrint {
            tag = "source=\(tel.outputSource) engine=\(PhotographicPrint.version) look=\(tel.lookID.rawValue) regime=\(p.sceneRegime) ev=\(String(format: "%.2f", p.globalExposureEV)) sky=\(String(format: "%.2f", p.skyConfidence)) headroom=\(String(format: "%.2f", p.highlightShoulderW))"
        } else {
            tag = "source=\(tel.outputSource) v6=\(version) look=\(tel.lookID.rawValue) regime=\(p.sceneRegime) ev=\(String(format: "%.2f", p.globalExposureEV)) sky=\(String(format: "%.2f", p.skyConfidence)) cR=\(String(format: "%.2f", p.contrastRatio))"
        }
        tiff[kCGImagePropertyTIFFImageDescription as String] = prev.isEmpty ? tag : "\(prev) | \(tag)"
        meta[kCGImagePropertyTIFFDictionary as String] = tiff
        meta[kCGImagePropertyOrientation as String] = 1
        return meta
    }

    private static func writeCGImage(_ cg: CGImage, to dst: URL, uti: String, metadata: [String: Any], quality: CGFloat) -> Bool {
        let tmp = dst.appendingPathExtension("tmp")
        try? FileManager.default.removeItem(at: tmp)
        guard let dest = CGImageDestinationCreateWithURL(tmp as CFURL, uti as CFString, 1, nil) else { return false }
        var opts = metadata
        opts[kCGImageDestinationLossyCompressionQuality as String] = quality
        CGImageDestinationAddImage(dest, cg, opts as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { try? FileManager.default.removeItem(at: tmp); return false }
        do {
            if FileManager.default.fileExists(atPath: dst.path) { _ = try FileManager.default.replaceItemAt(dst, withItemAt: tmp) }
            else { try FileManager.default.moveItem(at: tmp, to: dst) }
            return true
        } catch {
            try? FileManager.default.removeItem(at: tmp)
            return false
        }
    }

    // MARK: - Calibrated Adaptive Live Viewfinder & Processed Fallback (Honors ALL Sliders!)

    private static func makePreviewParams(
        outW: Int, outH: Int, rotateRight: Bool, cropFactor: Float, scaleX: Float, scaleY: Float,
        isBiPlanarYUV: Bool, yuvMatrixMode: Int32, look: LookID,
        exposureEV: Double, warmth: Double, contrast: Double, saturation: Double,
        userHighlights: Double = 0.0, userShadows: Double = 0.0,
        daylightAdapt: Float, neutralGuard: Float, isFallback: Bool,
        encoding: PhotographicPrint.VideoEncoding = .displayP3,
        printGrade: PhotographicPrint.PreviewGrade = .init()
    ) -> PreviewKernelParams {
        let intent = look.intent
        return PreviewKernelParams(
            outW: Int32(outW), outH: Int32(outH), rotateRight: rotateRight ? 1 : 0,
            cropFactor: cropFactor, scaleX: scaleX, scaleY: scaleY,
            isBiPlanarYUV: isBiPlanarYUV ? 1 : 0, yuvMatrixMode: yuvMatrixMode,
            expGain: exp2f(Float(exposureEV)),
            wbR: exp2f(0.22 * Float(warmth)), wbB: exp2f(-0.22 * Float(warmth)),
            userContrast: Float(contrast), userSat: Float(saturation),
            contrastMul: intent.contrastMul, blackToe: 0.055 + intent.blackToeAdd,
            skyDensityEV: intent.skyDensityEV, skyTargetHue: intent.skyTargetHueDeg,
            skyHuePull: intent.skyHuePullStrength, skyChromaMul: intent.skyChromaMul,
            neutralGuard: neutralGuard, daylightAdapt: daylightAdapt,
            hiCoolA: intent.highlightCoolA, hiCoolB: intent.highlightCoolB,
            shTintA: intent.shadowTintA, shTintB: intent.shadowTintB,
            midTintA: intent.midTintA, midTintB: intent.midTintB,
            hShift0: intent.hueShiftDeg.0, hShift1: intent.hueShiftDeg.1, hShift2: intent.hueShiftDeg.2,
            hShift3: intent.hueShiftDeg.3, hShift4: intent.hueShiftDeg.4, hShift5: intent.hueShiftDeg.5,
            cMul0: intent.chromaMul.0, cMul1: intent.chromaMul.1, cMul2: intent.chromaMul.2,
            cMul3: intent.chromaMul.3, cMul4: intent.chromaMul.4, cMul5: intent.chromaMul.5,
            lShift0: intent.lumShift.0, lShift1: intent.lumShift.1, lShift2: intent.lumShift.2,
            lShift3: intent.lumShift.3, lShift4: intent.lumShift.4, lShift5: intent.lumShift.5,
            sunLeafWarm: intent.sunLeafWarmShift,
            isMono: intent.isMono ? 1 : 0,
            monoSkyDarken: intent.monoSkyDarken, monoWarmBoost: intent.monoWarmBoost,
            videoEncoding: encoding, printLook: look.printIndex, printHeadroom: printGrade.headroom,
            isFallbackMode: isFallback ? 1 : 0,
            printSceneScale: printGrade.sceneScale, printScenePower: printGrade.scenePower,
            userHiEV: Float(userHighlights), userShEV: Float(userShadows)
        )
    }

    private static func detectYUVMatrixMode(_ pb: CVPixelBuffer) -> Int32 {
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        if fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange { return 2 }
        if let mat = CVBufferCopyAttachment(pb, kCVImageBufferYCbCrMatrixKey, nil) as? String,
           mat == (kCVImageBufferYCbCrMatrix_ITU_R_601_4 as String) {
            return 1
        }
        return 0 // Full-range BT.709 (Display P3 / ITU-R 709)
    }

    static func analyzePrintPreview(_ buffer: CVPixelBuffer, crop: Double) -> PhotographicPrint.PreviewGrade {
        guard CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return .init() }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let encoding = PhotographicPrint.VideoEncoding(buffer)
        let planar = CVPixelBufferGetPlaneCount(buffer) == 2
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        guard w > 0, h > 0,
              let base = planar ? CVPixelBufferGetBaseAddressOfPlane(buffer, 0) : CVPixelBufferGetBaseAddress(buffer) else { return .init() }
        let rowBytes = planar ? CVPixelBufferGetBytesPerRowOfPlane(buffer, 0) : CVPixelBufferGetBytesPerRow(buffer)
        let insetX = Int(Double(w) * (1 - 1 / max(1, crop)) / 2)
        let insetY = Int(Double(h) * (1 - 1 / max(1, crop)) / 2)
        var samples: [Float] = []
        samples.reserveCapacity(832)
        for y in stride(from: insetY, to: h - insetY, by: max(1, (h - 2 * insetY) / 24)) {
            let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: UInt8.self)
            for x in stride(from: insetX, to: w - insetX, by: max(1, (w - 2 * insetX) / 32)) {
                if planar {
                    samples.append(encoding.videoRange == 1 ? (Float(row[x]) - 16) / 219 : Float(row[x]) / 255)
                } else {
                    let i = 4 * x
                    samples.append((0.213 * Float(row[i + 2]) + 0.715 * Float(row[i + 1]) + 0.072 * Float(row[i])) / 255)
                }
            }
        }
        return PhotographicPrint.previewGrade(samples: samples, transfer: encoding.transfer)
    }

    static func printPreviewState(generation: Int) -> PhotographicPrint.PreviewGrade {
        MetalRuntime.shared?.previewAdapter.printState(generation: generation) ?? .init()
    }

    #if canImport(QuartzCore)
    static func renderViewfinderAsync(
        pixelBuffer: CVPixelBuffer, into layer: CAMetalLayer, look: LookID,
        cropFactor: Double, exposureEV: Double, generation: Int,
        onComplete: @escaping () -> Void
    ) {
        guard let rt = MetalRuntime.shared, rt.vfInFlight.wait(timeout: .now()) == .success else {
            onComplete()
            return
        }
        let grade = rt.previewAdapter.printState(generation: generation)
        rt.previewAdapter.ingestIfDue(pixelBuffer: pixelBuffer, crop: cropFactor, generation: generation, isPrint: look.isPrint)
        guard let drawable = layer.nextDrawable(),
              let cb = viewfinderCommands(pixelBuffer, into: drawable.texture, look: look, crop: cropFactor,
                                          exposureEV: exposureEV, printGrade: grade, runtime: rt) else {
            rt.vfInFlight.signal()
            onComplete()
            return
        }
        cb.present(drawable)
        cb.addCompletedHandler { _ in
            rt.vfInFlight.signal()
            onComplete()
        }
        cb.commit()
    }
    #endif

    static func renderPrintSnapshot(
        _ buffer: CVPixelBuffer, look: LookID, crop: Double, exposureEV: Double,
        grade: PhotographicPrint.PreviewGrade, maxSide: Int = 720
    ) -> CGImage? {
        guard let rt = MetalRuntime.shared else { return nil }
        let sourceW = CVPixelBufferGetWidth(buffer), sourceH = CVPixelBufferGetHeight(buffer)
        let h = min(maxSide, max(sourceW, sourceH))
        guard h > 0 else { return nil }
        let w = max(1, Int((Double(h) * Double(min(sourceW, sourceH)) / Double(max(sourceW, sourceH))).rounded()))
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false)
        descriptor.usage = [.shaderWrite]
        descriptor.storageMode = .shared
        guard let out = rt.device.makeTexture(descriptor: descriptor),
              let cb = viewfinderCommands(buffer, into: out, look: look, crop: crop, exposureEV: exposureEV,
                                          printGrade: grade, runtime: rt) else { return nil }
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else { return nil }
        return displayImage(from: out)
    }

    private static func viewfinderCommands(
        _ pixelBuffer: CVPixelBuffer, into outTex: MTLTexture, look: LookID, crop: Double,
        exposureEV: Double, printGrade: PhotographicPrint.PreviewGrade, runtime rt: MetalRuntime
    ) -> MTLCommandBuffer? {
        guard let tc = rt.textureCache else { return nil }
        let outW = outTex.width, outH = outTex.height
        guard outW > 0, outH > 0 else { return nil }
        let fmt = CVPixelBufferGetPixelFormatType(pixelBuffer)
        let isYUV = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange || fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
        let srcW = CVPixelBufferGetWidth(pixelBuffer), srcH = CVPixelBufferGetHeight(pixelBuffer)
        let rotateRight = srcW > srcH
        let rotW = Float(rotateRight ? srcH : srcW), rotH = Float(rotateRight ? srcW : srcH)
        let srcAspect = rotW / max(rotH, 1), dstAspect = Float(outW) / max(Float(outH), 1)
        let scaleX: Float = srcAspect > dstAspect ? (dstAspect / srcAspect) : 1.0
        let scaleY: Float = srcAspect < dstAspect ? (srcAspect / dstAspect) : 1.0

        var cvTex0: CVMetalTexture?, cvTex1: CVMetalTexture?
        if isYUV {
            CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, tc, pixelBuffer, nil, .r8Unorm, CVPixelBufferGetWidthOfPlane(pixelBuffer, 0), CVPixelBufferGetHeightOfPlane(pixelBuffer, 0), 0, &cvTex0)
            CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, tc, pixelBuffer, nil, .rg8Unorm, CVPixelBufferGetWidthOfPlane(pixelBuffer, 1), CVPixelBufferGetHeightOfPlane(pixelBuffer, 1), 1, &cvTex1)
        } else {
            CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, tc, pixelBuffer, nil, .bgra8Unorm, srcW, srcH, 0, &cvTex0)
        }
        guard let ct0 = cvTex0, let t0 = CVMetalTextureGetTexture(ct0) else { return nil }
        let chroma = cvTex1.flatMap { CVMetalTextureGetTexture($0) }
        guard !isYUV || chroma != nil else { return nil }
        let t1 = chroma ?? t0

        let (dayAdapt, neutGuard) = rt.previewAdapter.currentFactors(for: look)
        let encoding = PhotographicPrint.VideoEncoding(pixelBuffer)
        var vp = makePreviewParams(
            outW: outW, outH: outH, rotateRight: rotateRight, cropFactor: Float(max(1.0, crop)),
            scaleX: scaleX, scaleY: scaleY, isBiPlanarYUV: isYUV, yuvMatrixMode: detectYUVMatrixMode(pixelBuffer),
            look: look, exposureEV: exposureEV + (look.isPrint ? Double(printGrade.exposure) : 0), warmth: 0, contrast: 0, saturation: 1,
            daylightAdapt: look.isPrint ? printGrade.atmosphere : dayAdapt, neutralGuard: neutGuard,
            isFallback: false, encoding: encoding, printGrade: printGrade
        )
        guard let cb = rt.previewQueue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            return nil
        }
        enc.setComputePipelineState(rt.vfPipe)
        enc.setTexture(t0, index: 0)
        enc.setTexture(t1, index: 1)
        enc.setTexture(outTex, index: 2)
        enc.setBytes(&vp, length: MemoryLayout<PreviewKernelParams>.stride, index: 0)
        enc.dispatchThreads(MTLSize(width: outW, height: outH, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
        let retainedInput = PreviewBuffer(pixels: pixelBuffer, luma: ct0, chroma: cvTex1)
        cb.addCompletedHandler { _ in
            withExtendedLifetime(retainedInput) {}
        }
        return cb
    }

    private static func analyzePrintDisplayP3(_ image: CIImage, runtime rt: MetalRuntime) -> PhotographicPrint.PreviewGrade {
        let ext = image.extent.integral
        guard ext.width >= 4, ext.height >= 4 else { return .init() }
        let sw = 32, sh = 24
        let sx = CGFloat(sw) / ext.width, sy = CGFloat(sh) / ext.height
        let tiny = image
            .transformed(by: CGAffineTransform(translationX: -ext.minX, y: -ext.minY))
            .transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        var bytes = [UInt8](repeating: 0, count: sw * sh * 4)
        bytes.withUnsafeMutableBytes { ptr in
            rt.ciDisplayP3.render(tiny, toBitmap: ptr.baseAddress!, rowBytes: sw * 4,
                                  bounds: CGRect(x: 0, y: 0, width: sw, height: sh),
                                  format: .RGBA8, colorSpace: outputDisplayP3)
        }
        var samples: [Float] = []
        samples.reserveCapacity(sw * sh)
        for i in stride(from: 0, to: bytes.count, by: 4) {
            let y = (0.229 * Float(bytes[i]) + 0.692 * Float(bytes[i + 1]) + 0.079 * Float(bytes[i + 2])) / 255.0
            samples.append(y)
        }
        return PhotographicPrint.previewGrade(samples: samples, transfer: 0)
    }

    /// Display-referred adapter for video frames, imports, and processed companions.
    static func renderDisplayP3CIImage(
        _ input: CIImage,
        look: LookID,
        exposureEV: Double = 0.0,
        warmth: Double = 0.0,
        contrast: Double = 0.0,
        saturation: Double = 1.0,
        userHighlights: Double = 0.0,
        userShadows: Double = 0.0,
        isFallback: Bool = false
    ) -> CIImage? {
        guard let rt = MetalRuntime.shared else { return nil }
        let ext = input.extent.integral
        let w = Int(ext.width), h = Int(ext.height)
        guard w >= 4, h >= 4 else { return nil }
        let dIn = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false)
        dIn.usage = [.shaderRead, .shaderWrite]; dIn.storageMode = .private
        let dOut = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false)
        dOut.usage = [.shaderRead, .shaderWrite]; dOut.storageMode = .shared
        guard let inTex = rt.device.makeTexture(descriptor: dIn),
              let outTex = rt.device.makeTexture(descriptor: dOut),
              let cb = rt.queue.makeCommandBuffer() else { return nil }

        let shifted = input.transformed(by: CGAffineTransform(translationX: -ext.minX, y: -ext.minY))
        let dest = CIRenderDestination(mtlTexture: inTex, commandBuffer: cb)
        dest.colorSpace = outputDisplayP3
        dest.isFlipped = true
        guard (try? rt.ciDisplayP3.startTask(toRender: shifted, from: CGRect(x: 0, y: 0, width: w, height: h), to: dest, at: .zero)) != nil else { return nil }

        let (dayAdapt, neutGuard) = rt.previewAdapter.currentFactors(for: look)
        let printGrade = look.isPrint ? analyzePrintDisplayP3(shifted, runtime: rt) : .init()
        var vp = makePreviewParams(
            outW: w, outH: h, rotateRight: false, cropFactor: 1.0, scaleX: 1.0, scaleY: 1.0,
            isBiPlanarYUV: false, yuvMatrixMode: 0, look: look,
            exposureEV: exposureEV + (look.isPrint ? Double(printGrade.exposure) : 0),
            warmth: warmth, contrast: contrast, saturation: saturation,
            userHighlights: userHighlights, userShadows: userShadows,
            daylightAdapt: look.isPrint ? printGrade.atmosphere : dayAdapt,
            neutralGuard: neutGuard, isFallback: isFallback, printGrade: printGrade
        )
        guard let enc = cb.makeComputeCommandEncoder() else { return nil }
        do {
            enc.setComputePipelineState(rt.rgbaPipe)
            enc.setTexture(inTex, index: 0)
            enc.setTexture(outTex, index: 1)
            enc.setBytes(&vp, length: MemoryLayout<PreviewKernelParams>.stride, index: 0)
            enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            enc.endEncoding()
        }
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed, let image = displayImage(from: outTex) else { return nil }
        return CIImage(cgImage: image)
    }

    private static func displayImage(from outTex: MTLTexture) -> CGImage? {
        let w = outTex.width, h = outTex.height


        var bytes = Data(count: w * h * 4)
        bytes.withUnsafeMutableBytes { outTex.getBytes($0.baseAddress!, bytesPerRow: w * 4, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0) }
        guard let prov = CGDataProvider(data: bytes as CFData),
              let cg = CGImage(
                width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                space: outputDisplayP3, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: prov, decode: nil, shouldInterpolate: true, intent: .defaultIntent
              ) else { return nil }
        return cg
    }

    static func renderProcessedCompanionFallback(
        cgImage: CGImage, look: LookID, exposureEV: Double = 0.0,
        warmth: Double = 0.0, contrast: Double = 0.0, saturation: Double = 1.0
    ) -> CIImage? {
        renderDisplayP3CIImage(
            CIImage(cgImage: cgImage), look: look,
            exposureEV: exposureEV, warmth: warmth, contrast: contrast, saturation: saturation, isFallback: true
        )
    }

    static func writeProcessedFallbackJPEG(
        companionURL: URL, to dst: URL, look: LookID, crop: Double = 1.0,
        exposureEV: Double = 0.0, warmth: Double = 0.0, contrast: Double = 0.0, saturation: Double = 1.0,
        metadata: [String: Any], quality: CGFloat = 0.95
    ) -> Bool {
        guard let rt = MetalRuntime.shared,
              let cg = PhotoEngineV5.loadUprightCGImage(url: companionURL, crop: crop),
              let graded = renderProcessedCompanionFallback(cgImage: cg, look: look, exposureEV: exposureEV, warmth: warmth, contrast: contrast, saturation: saturation),
              let outCG = rt.ciDisplayP3.createCGImage(graded, from: graded.extent, format: .RGBA8, colorSpace: outputDisplayP3) else { return false }
        return writeCGImage(outCG, to: dst, uti: UTType.jpeg.identifier, metadata: metadata, quality: quality)
    }

    static func writeProcessedFallbackHEIF10(
        companionURL: URL, to dst: URL, look: LookID, crop: Double = 1.0,
        exposureEV: Double = 0.0, warmth: Double = 0.0, contrast: Double = 0.0, saturation: Double = 1.0,
        metadata: [String: Any], quality: CGFloat = 0.94
    ) -> Bool {
        guard let rt = MetalRuntime.shared,
              let cg = PhotoEngineV5.loadUprightCGImage(url: companionURL, crop: crop),
              let graded = renderProcessedCompanionFallback(cgImage: cg, look: look, exposureEV: exposureEV, warmth: warmth, contrast: contrast, saturation: saturation) else { return false }
        let ci = graded.settingProperties(metadata)
        do {
            try rt.ciDisplayP3.writeHEIF10Representation(of: ci, to: dst, colorSpace: outputDisplayP3, options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: quality])
            return true
        } catch {
            guard let outCG = rt.ciDisplayP3.createCGImage(graded, from: graded.extent, format: .RGBA8, colorSpace: outputDisplayP3) else { return false }
            return writeCGImage(outCG, to: dst, uti: UTType.heic.identifier, metadata: metadata, quality: quality)
        }
    }
}
