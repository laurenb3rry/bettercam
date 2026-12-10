import Accelerate
import Combine
import CoreImage
import CoreVideo
import CryptoKit
import Foundation
import ImageIO
import Metal
import os
#if canImport(QuartzCore)
import QuartzCore
#endif

/// Observable V5 runtime health & active telemetry banner state.
/// Exposes any V5 rendering failure visibly rather than silently falling back to V3/V4/Apple Native.
@MainActor
final class PhotoEngineV5Status: ObservableObject {
    static let shared = PhotoEngineV5Status()
    @Published private(set) var lastError: String? = nil
    @Published private(set) var lastRenderSummary: String = ""

    func reportError(_ message: String) {
        lastError = message
    }

    func clearError() {
        if lastError != nil { lastError = nil }
    }

    func recordRender(_ summary: String) {
        lastRenderSummary = summary
    }
}

/// BetterCam V5 — Professional Hybrid Photographic Imaging Engine (Architecture E).
///
/// Key architectural properties:
///   - Stage 1: Clean unclipped Extended Linear Rec.2020 RAW decode (LTM=0, boost=0, EDR=0,
///              sharpness=0, ProRAW lumaNR=0 <= ISO 800, zero double-application of BaselineExposure).
///   - Stage 2: Smooth continuous dual-regime global scene exposure & robust DR metric on 512px Float32 proxy.
///   - Stage 3A: Noise-gated scene-linear Richardson-Lucy capture restoration on Rec.2020 Y preserving signed chroma.
///   - Stage 4: Corrected C1-smooth, strictly monotonic natural-log local highlight compression computed on
///              global 512px Guided Filter map (100% tile-invariant, 0% flattening on normal scenes).
///   - Stage 3C: Emitter-discriminated physical red-layer halation for CineStill 800T (post-Stage-4, pre-Stage-5).
///   - Stage 5: Luminance-preserving signed Rec.2020 containment (no max(x,0) clipping) -> log2 shaper ->
///              per-look 65^3 RGBA16Float 6-tetrahedron Sakamoto LUT (Rec.2020-native AgX inset + asymptotic
///              Michaelis-Menten + flare tonescale + exact Ottosson OKLab look science + P3 containment + sRGB OETF).
///   - Stage 6: Resolution-normalized OKLab guided micro-texture + global-coordinate-seeded organic grain.
///   - Memory: True 2D tiled Metal execution (1024x1024 tiles + exact receptive-field overlap) keeping explicit
///             Metal GPU working memory under ~48 MB even at full native 48MP (8064x6048).
///   - Viewfinder: Zero-copy CVMetalTextureCache async single-pass 33^3 Display P3 LUT directly into
///                 CAMetalDrawable with ZERO cb.waitUntilCompleted() stalls and exact 0->0 black point.
enum PhotoEngineV5 {
    static var version: String { isFinalMode ? "5.3-reference" : "5.0" }
    static let recipeEngineID = 6
    private static let log = Logger(subsystem: "bettercam", category: "v5")

    enum DetailStageMode: String, Codable {
        case conservativeAcutance = "conservative_oklab_acutance"
        case calibratedRL = "calibrated_lens_psf_rl"
        case legacyV5RL = "legacy_v5_rl"
        case none = "none"
    }

    // MARK: - Build Configuration & Routing

    /// True ONLY when compiled with the dedicated BetterCam V5 Final Trial configuration (`BETTERCAM_V5_FINAL_TRIAL`).
    /// Independent of Xcode launch arguments: remains active after disconnect, backgrounding, or Home Screen relaunch.
    static var compiledFinalTrialBuild: Bool {
        #if BETTERCAM_V5_FINAL_TRIAL
        return true
        #else
        return false
        #endif
    }

    /// True ONLY when compiled with a V5 Trial configuration (`BETTERCAM_V5_TRIAL` or `BETTERCAM_V5_FINAL_TRIAL`).
    static var compiledTrialBuild: Bool {
        #if BETTERCAM_V5_TRIAL || BETTERCAM_V5_FINAL_TRIAL
        return true
        #else
        return false
        #endif
    }

    /// True when the final production V5 imaging pipeline (Phase II appearance + Stage 4B scene-linear
    /// specular prominence + reconciled Stage 2 + conservative OKLab acutance) is active.
    /// Pre-change `BetterCam V5 Trial` leaves this false so baseline V5 remains intact for comparison.
    static var isFinalMode: Bool {
        if compiledFinalTrialBuild {
            return !UserDefaults.standard.bool(forKey: "v5-final-force-off")
        }
        return UserDefaults.standard.string(forKey: "render-engine")?.lowercased() == "v5final"
    }

    /// Runtime activation gate. Never relies solely on Xcode launch arguments in V5 Trial builds.
    static var isActive: Bool {
        if isFinalMode { return true }
        if compiledTrialBuild {
            return !UserDefaults.standard.bool(forKey: "v5-force-off")
        }
        return UserDefaults.standard.string(forKey: "render-engine")?.lowercased() == "v5"
    }

    static var hudBadge: String {
        if compiledFinalTrialBuild { return "V5 FINAL TRIAL" }
        if isFinalMode { return "V5 FINAL" }
        return compiledTrialBuild ? "V5 TRIAL" : "V5"
    }

    /// Default detail-restoration mode: conservative OKLab multiscale acutance in V5 Final
    /// (generic RL is OFF by default and kept strictly behind per-lens PSF calibration / diagnostics).
    static var defaultDetailMode: DetailStageMode {
        guard isFinalMode else { return .legacyV5RL }
        if UserDefaults.standard.bool(forKey: "v5-calibrated-rl-diagnostic") {
            return .calibratedRL
        }
        return .conservativeAcutance
    }

    // MARK: - Seven Reference-Driven V5.3 Photographic Looks (+ Preserved Historical V5/V5.2 IDs)

    enum LookID: String, CaseIterable, Identifiable {
        // Active V5.3 Reference-Driven 7-Look Production Suite (AZURE default!)
        case azure      = "v5r.azure"
        case rChrome    = "v5r.chrome"
        case riviera    = "v5r.riviera"
        case chroma     = "v5r.chroma"
        case afterHours = "v5r.afterhours"
        case blueHour   = "v5r.bluehour"
        case silver     = "v5r.silver"

        // Preserved Historical V5 / V5.2 Look IDs (never silently alter existing saved gallery photos!)
        case hncs       = "v5.hncs"
        case chrome     = "v5.chrome"
        case velvia     = "v5.velvia"
        case c800t      = "v5.800t"
        case mono       = "v5.mono"

        /// Active look catalog displayed in the camera & editor selector.
        /// V5 Final exposes the 7 reference-driven looks (AZURE first as default);
        /// legacy V5 Trial exposes the 5 original V5 looks.
        static var catalogCases: [LookID] {
            if PhotoEngineV5.isFinalMode {
                return [.azure, .rChrome, .riviera, .chroma, .afterHours, .blueHour, .silver]
            }
            return [.hncs, .chrome, .velvia, .c800t, .mono]
        }

        static var defaultLook: LookID {
            PhotoEngineV5.isFinalMode ? .azure : .hncs
        }

        var id: String { rawValue }

        var isReferenceSuite: Bool {
            switch self {
            case .azure, .rChrome, .riviera, .chroma, .afterHours, .blueHour, .silver:
                return true
            case .hncs, .chrome, .velvia, .c800t, .mono:
                return false
            }
        }

        /// Dedicated low-light / twilight looks that opt into OIS-guided steady night shutter
        /// relaxation and 12MP quad-pixel low-light priority in CaptureQualityController.
        var isNightLook: Bool {
            self == .afterHours || self == .blueHour || self == .c800t
        }

        var name: String {
            switch self {
            case .azure:      return "Azure"
            case .rChrome:    return "Chrome"
            case .riviera:    return "Riviera"
            case .chroma:     return "Chroma"
            case .afterHours: return "After Hours"
            case .blueHour:   return "Blue Hour"
            case .silver:     return "Silver"
            case .hncs:       return "HNCS"
            case .chrome:     return "Chrome"
            case .velvia:     return "Velvia"
            case .c800t:      return "800T"
            case .mono:       return "Mono"
            }
        }

        var shortKey: String {
            switch self {
            case .azure:      return "azure"
            case .rChrome:    return "chrome"
            case .riviera:    return "riviera"
            case .chroma:     return "chroma"
            case .afterHours: return "afterhours"
            case .blueHour:   return "bluehour"
            case .silver:     return "silver"
            case .hncs:       return "hncs"
            case .chrome:     return "chrome"
            case .velvia:     return "velvia"
            case .c800t:      return "800t"
            case .mono:       return "mono"
            }
        }

        var fullName: String {
            switch self {
            case .azure:      return "Azure Editorial"
            case .rChrome:    return "Mineral Chrome"
            case .riviera:    return "Riviera Sunlit"
            case .chroma:     return "Chroma Jewel"
            case .afterHours: return "After Hours Cinema"
            case .blueHour:   return "Blue Hour Twilight"
            case .silver:     return "Silver Mono"
            case .hncs:       return PhotoEngineV5.isFinalMode ? "HNCS Editorial" : "HNCS Natural"
            case .chrome:     return "Classic Chrome"
            case .velvia:     return "Velvia Jewel"
            case .c800t:      return "CineStill 800T"
            case .mono:       return "Silver Mono"
            }
        }

        var stillLUTFileName: String {
            if isReferenceSuite { return "v5r_\(shortKey)_lut65_r20_to_p3" }
            let prefix = PhotoEngineV5.isFinalMode ? "v5f" : "v5"
            return "\(prefix)_\(shortKey)_lut65_r20_to_p3"
        }

        var viewfinderLUTFileName: String {
            if isReferenceSuite { return "v5r_\(shortKey)_vf33_p3" }
            let prefix = PhotoEngineV5.isFinalMode ? "v5f" : "v5"
            return "\(prefix)_\(shortKey)_vf33_p3"
        }

        /// Separate calibrated Display-P3 -> Display-P3 LUT for `appleProcessedFallback` stills
        /// (never runs scene-linear RAW operations on display-rendered pixels).
        var fallbackLUTFileName: String {
            if isReferenceSuite { return "v5r_\(shortKey)_fb33_p3" }
            return "v5f_\(shortKey)_fb33_p3"
        }

        var isMono: Bool { self == .silver || self == .mono }
        var enablesHalation: Bool { self == .afterHours || self == .c800t }

        /// Scene-linear Rec.2020 Stage 4B bounded specular prominence lift (EV, <= +0.34 EV).
        var specLiftEV: Float {
            guard PhotoEngineV5.isFinalMode else { return 0.0 }
            switch self {
            case .azure:      return 0.26
            case .rChrome:    return 0.22
            case .riviera:    return 0.22
            case .chroma:     return 0.32
            case .afterHours: return 0.28
            case .blueHour:   return 0.24
            case .silver:     return 0.30
            case .hncs:       return 0.28
            case .chrome:     return 0.22
            case .velvia:     return 0.34
            case .c800t:      return 0.28
            case .mono:       return 0.32
            }
        }

        /// Conservative fine-scale OKLab L acutance gain (Stage 6, noise-gated by detailNoiseScale).
        var fineAcutanceAmount: Float {
            guard PhotoEngineV5.isFinalMode else { return 0.0 }
            switch self {
            case .azure:      return 0.22
            case .rChrome:    return 0.23
            case .riviera:    return 0.20
            case .chroma:     return 0.24
            case .afterHours: return 0.18
            case .blueHour:   return 0.18
            case .silver:     return 0.25
            case .hncs:       return 0.22
            case .chrome:     return 0.23
            case .velvia:     return 0.24
            case .c800t:      return 0.20
            case .mono:       return 0.26
            }
        }

        var microAmount: Float {
            if PhotoEngineV5.isFinalMode {
                switch self {
                case .azure:      return 0.18
                case .rChrome:    return 0.21
                case .riviera:    return 0.16
                case .chroma:     return 0.20
                case .afterHours: return 0.16
                case .blueHour:   return 0.16
                case .silver:     return 0.23
                case .hncs:       return 0.18
                case .chrome:     return 0.20
                case .velvia:     return 0.20
                case .c800t:      return 0.18
                case .mono:       return 0.24
                }
            }
            switch self {
            case .azure, .hncs:   return 0.20
            case .rChrome, .chrome: return 0.20
            case .riviera:        return 0.18
            case .chroma, .velvia: return 0.23
            case .afterHours, .blueHour, .c800t: return 0.18
            case .silver, .mono:  return 0.26
            }
        }

        var grainAmount: Float {
            if PhotoEngineV5.isFinalMode {
                switch self {
                case .azure, .rChrome, .riviera, .chroma, .hncs, .chrome, .velvia: return 0.0
                case .afterHours: return 0.007
                case .blueHour:   return 0.004
                case .silver:     return 0.008
                case .c800t:      return 0.008
                case .mono:       return 0.010
                }
            }
            switch self {
            case .azure, .rChrome, .riviera, .chroma, .hncs, .chrome, .velvia: return 0.0
            case .afterHours, .blueHour, .c800t: return 0.011
            case .silver, .mono:  return 0.013
            }
        }

        /// Resolve a filter identifier to a V5 look.
        /// Exact rawValue matches (including preserved historical `v5.*` IDs) always resolve identically
        /// so saved gallery recipes never silently change appearance.
        static func resolve(_ id: String, strict: Bool = false) -> LookID? {
            if let exact = LookID(rawValue: id) { return exact }
            if strict { return nil }
            let low = id.lowercased()
            if PhotoEngineV5.isFinalMode {
                if low.hasSuffix("mono") || low.hasSuffix("silver") || low.hasSuffix("noir") { return .silver }
                if low.hasSuffix("bluehour") || low.hasSuffix("twilight") { return .blueHour }
                if low.hasSuffix("afterhours") || low.hasSuffix("800t") || low.hasSuffix("neon") { return .afterHours }
                if low.hasSuffix("chroma") || low.hasSuffix("velvia") || low.hasSuffix("jewel") { return .chroma }
                if low.hasSuffix("riviera") || low.hasSuffix("koda") { return .riviera }
                if low.hasSuffix("chrome") || low.hasSuffix("slate") { return .rChrome }
                return .azure
            }
            switch low {
            case "v3.hncs", "hncs": return .hncs
            case "v3.chrome", "chrome": return .chrome
            case "v3.velvia", "velvia": return .velvia
            case "v3.800t", "800t": return .c800t
            case "v3.mono", "mono": return .mono
            default:
                if low.hasSuffix("mono") || low.hasSuffix("silver") || low.hasSuffix("noir") { return .mono }
                if low.hasSuffix("800t") || low.hasSuffix("neon") || low.hasSuffix("afterhours") { return .c800t }
                if low.hasSuffix("velvia") || low.hasSuffix("jewel") || low.hasSuffix("chroma") { return .velvia }
                if low.hasSuffix("chrome") || low.hasSuffix("slate") { return .chrome }
                return .hncs
            }
        }
    }

    // MARK: - Immutable Stage-2 / Stage-4 / Stage-3C Global Scene Analysis

    struct SceneAnalysis {
        let autoEV: Float
        let dr99To50: Float
        let dr95To50: Float
        let drEff: Float
        let nightWeight: Float
        let p10: Float
        let p18: Float
        let p50: Float
        let p68: Float
        let p90: Float
        let p95: Float
        let p98: Float
        let p99: Float
        let keyGeom: Float
        let whiteRef: Float
        let neutralShare: Float
        let ltmPriorEV: Float
        let evKeyRaw: Float
        let evWhiteRaw: Float
        let evDayBeforeKnee: Float
        let evDayAfterKnee: Float
        let evNight: Float
        let controllingCap: String
        let p95Exposed: Float
        let hiCompressKappa: Float
        let shLiftKappa: Float
        let medBaseLog2: Float
        let highKeyGuard: Float
        let iso: Float
        let isProRAW: Bool
        let nativeWidth: Int
        let nativeHeight: Int
        let savedBaselineExposure: Float
        let exifExposureBias: Float
        let appliedCaptureBias: Float
        let activeDecoderVersion: String
        let supportedDecoderVersions: [String]
        let halationPeak: Float
        let isFinalPipeline: Bool
        // Node F bounded scene-aware secondary grading telemetry (V5.2 Creative)
        let noiseRisk: Float
        let greenCastFix: Float
        let c800tTungstenW: Float
        let shadowChromaGuard: Float
        let detailNoiseScale: Float
        let neutralTemperature: Float
        let neutralTint: Float

        var diagnosticDict: [String: Any] {
            [
                "engine": isFinalPipeline ? "BetterCam_V5_Final" : "BetterCam_V5",
                "engineVersion": PhotoEngineV5.version,
                "compiledTrialBuild": PhotoEngineV5.compiledTrialBuild,
                "compiledFinalTrialBuild": PhotoEngineV5.compiledFinalTrialBuild,
                "workingColorSpace": "extendedLinearITUR_2020",
                "workingPixelFormat": "RGBA16Float",
                "outputColorSpace": "displayP3 (sRGB OETF)",
                "autoEV": autoEV,
                "keyGeom": keyGeom,
                "whiteRef": whiteRef,
                "neutralShare": neutralShare,
                "ltmPriorEV": ltmPriorEV,
                "evKeyRaw": evKeyRaw,
                "evWhiteRaw": evWhiteRaw,
                "evDayBeforeKnee": evDayBeforeKnee,
                "evDayAfterKnee": evDayAfterKnee,
                "evNight": evNight,
                "controllingCap": controllingCap,
                "dr99To50": dr99To50,
                "dr95To50": dr95To50,
                "drEff": drEff,
                "nightWeight": nightWeight,
                "p10": p10, "p18": p18, "p50": p50, "p68": p68, "p90": p90, "p95": p95, "p98": p98, "p99": p99,
                "p95Exposed": p95Exposed,
                "hiCompressKappa": hiCompressKappa,
                "shLiftKappa": shLiftKappa,
                "medBaseLog2": medBaseLog2,
                "highKeyGuard": highKeyGuard,
                "iso": iso,
                "isProRAW": isProRAW,
                "nativeWidth": nativeWidth,
                "nativeHeight": nativeHeight,
                "savedBaselineExposure": savedBaselineExposure,
                "exifExposureBias": exifExposureBias,
                "appliedCaptureBias": appliedCaptureBias,
                "activeDecoderVersion": activeDecoderVersion,
                "supportedDecoderVersions": supportedDecoderVersions,
                "halationPeak": halationPeak,
                "noiseRisk": noiseRisk,
                "greenCastFix": greenCastFix,
                "c800tTungstenW": c800tTungstenW,
                "shadowChromaGuard": shadowChromaGuard,
                "detailNoiseScale": detailNoiseScale,
                "neutralTemperature": neutralTemperature,
                "neutralTint": neutralTint,
            ]
        }
    }

    struct GlobalPreparedScene {
        let analysis: SceneAnalysis
        let proxyWidth: Int
        let proxyHeight: Int
        let meanA: [Float]
        let meanB: [Float]
        let specA: [Float]            // Stage 4B scene-linear guided log-Y base slope (512px, tile-invariant)
        let specB: [Float]            // Stage 4B scene-linear guided log-Y base intercept
        let proxyExposedR20: [Float]  // 3 floats per pixel (R,G,B) for optional 800T halation
    }

    struct RenderTelemetry {
        let lookID: LookID
        let lutFile: String
        let lutSHA256: String
        let analysis: SceneAnalysis
        let tileWidth: Int
        let tileHeight: Int
        let tileOverlapPx: Int
        let tilesRendered: Int
        let detailStageMode: DetailStageMode
        let rlEnabled: Bool
        let rlSigma: Float
        let rlIters: Int
        let stage4BSpecLiftEV: Float
        let microRadius: Int
        let microStride: Int
        let halationApplied: Bool
        let halationPeak: Float
        let renderSeconds: Double
        let estimatedPeakTilePoolMB: Double
        let outputSource: String

        var diagnosticDict: [String: Any] {
            var d = analysis.diagnosticDict
            d["lookID"] = lookID.rawValue
            d["lookName"] = lookID.fullName
            d["lutFile"] = lutFile
            d["lutSHA256"] = lutSHA256
            d["tileWidth"] = tileWidth
            d["tileHeight"] = tileHeight
            d["tileOverlapPx"] = tileOverlapPx
            d["tilesRendered"] = tilesRendered
            d["detailStageMode"] = detailStageMode.rawValue
            d["rlEnabled"] = rlEnabled
            d["rlSigma"] = rlSigma
            d["rlIters"] = rlIters
            d["stage4BSpecLiftEV"] = stage4BSpecLiftEV
            d["microRadius"] = microRadius
            d["microStride"] = microStride
            d["halationApplied"] = halationApplied
            d["halationPeak"] = halationPeak
            d["renderSeconds"] = renderSeconds
            d["estimatedPeakTilePoolMB"] = estimatedPeakTilePoolMB
            d["outputSource"] = outputSource
            return d
        }
    }

    // MARK: - Color Spaces & Core Image Contexts

    static let workingRec2020 = CGColorSpace(name: CGColorSpace.extendedLinearITUR_2020)!
    static let outputDisplayP3 = CGColorSpace(name: CGColorSpace.displayP3)!

    private static let lumaR20: (Float, Float, Float) = (0.26270021, 0.67799807, 0.05930172)
    // Display P3 (1.00, 0.20, 0.015) converted via exact M_P3_TO_R20 into Linear Rec.2020
    private static let halationColorR20: (Float, Float, Float) = (0.7662483, 0.2367572, 0.0168792)

    private static let analysisLock = NSLock()
    private static var preparedCache: [String: GlobalPreparedScene] = [:]
    private static var lastTelemetryLock = NSLock()
    private static var _lastTelemetry: RenderTelemetry?

    static var lastRenderTelemetry: RenderTelemetry? {
        lastTelemetryLock.withLock { _lastTelemetry }
    }

    private static func recordTelemetry(_ t: RenderTelemetry) {
        lastTelemetryLock.withLock { _lastTelemetry = t }
        Task { @MainActor in
            PhotoEngineV5Status.shared.clearError()
            PhotoEngineV5Status.shared.recordRender("\(t.lookID.name) \(t.tilesRendered)t \(Int(t.renderSeconds * 1000))ms")
        }
    }

    private static func failRender(_ reason: String) {
        log.error("V5 render failure: \(reason, privacy: .public)")
        Task { @MainActor in
            PhotoEngineV5Status.shared.reportError(reason)
        }
    }

    static func clearCaches() {
        analysisLock.withLock { preparedCache.removeAll() }
    }

    // MARK: - Stage 1: Clean Unclipped Extended-Linear Rec.2020 RAW Decoder

    struct DecoderMetadata {
        let isProRAW: Bool
        let iso: Float
        let nativeWidth: Int
        let nativeHeight: Int
        let savedBaselineExposure: Float
        let exifExposureBias: Float
        let appliedCaptureBias: Float
        let activeDecoderVersion: String
        let supportedDecoderVersions: [String]
        let neutralTemperature: Float
        let neutralTint: Float
    }

    /// Configures a clean, neutral `CIRAWFilter` with zero Apple local tone mapping, zero boost,
    /// zero EDR, zero decoder sharpening, ISO-gated NR, and verified single-application exposure normalization.
    static func makeCleanDecoder(
        url: URL,
        captureBias: Double = 0.0,
        scaleFactor: Float = 1.0
    ) -> (filter: CIRAWFilter, meta: DecoderMetadata)? {
        guard let filter = CIRAWFilter(imageURL: url) else {
            failRender("CIRAWFilter failed to open \(url.lastPathComponent)")
            return nil
        }
        let props = filter.properties as? [String: Any] ?? [:]
        let exif = props[kCGImagePropertyExifDictionary as String] as? [String: Any] ?? [:]
        let isoArr = exif[kCGImagePropertyExifISOSpeedRatings as String] as? [Any]
        let isoNum = (isoArr?.first as? NSNumber)?.floatValue ?? 100.0
        let exifBias = (exif[kCGImagePropertyExifExposureBiasValue as String] as? NSNumber)?.floatValue ?? 0.0
        let isProRAW = filter.isLocalToneMapSupported
        let savedBL = filter.baselineExposure
        let supported = filter.supportedDecoderVersions

        // Runtime-verified decoder version selection:
        // On Bayer CFA RAW (!isProRAW), prefer RAW 9 (.version9DNG / .version9) ONLY if runtime reports it supported;
        // on ProRAW (already demosaiced LinearRaw), keep default .version8DNG / .version8.
        if !isProRAW {
            if #available(iOS 26.0, macOS 26.0, *) {
                if supported.contains(.version9DNG) {
                    filter.decoderVersion = .version9DNG
                } else if supported.contains(.version9) {
                    filter.decoderVersion = .version9
                }
            }
        }

        filter.isDraftModeEnabled = false
        filter.boostAmount = 0.0
        filter.boostShadowAmount = 0.0
        filter.shadowBias = 0.0
        filter.contrastAmount = 0.0
        filter.detailAmount = 0.0
        filter.sharpnessAmount = 0.0
        filter.isGamutMappingEnabled = false
        filter.extendedDynamicRangeAmount = 0.0
        if isProRAW {
            filter.localToneMapAmount = 0.0
        }

        // Research-validated luminance & chroma NR policy (updated with 12.7morn low-light evidence):
        // ProRAW keeps lumaNR = 0 through ISO 800 (preserving 100% fine daylight/portrait texture),
        // then ramps smoothly above ISO 800 up to 0.34 (and colorNR up to 0.65 above ISO 1200) to prevent
        // muddy low-light chroma blotches on high-ISO night frames like bad1/bad2.
        if isProRAW {
            if isoNum <= 800.0 {
                filter.luminanceNoiseReductionAmount = 0.0
            } else {
                filter.luminanceNoiseReductionAmount = min(0.34, log2(isoNum / 800.0) * 0.095)
            }
            if isoNum <= 1200.0 {
                filter.colorNoiseReductionAmount = 0.30
            } else {
                filter.colorNoiseReductionAmount = min(0.65, 0.30 + log2(isoNum / 1200.0) * 0.12)
            }
        } else {
            if isoNum <= 200.0 {
                filter.luminanceNoiseReductionAmount = 0.0
            } else {
                filter.luminanceNoiseReductionAmount = min(0.32, log2(isoNum / 200.0) * 0.09)
            }
            filter.colorNoiseReductionAmount = isoNum <= 800.0 ? 0.40 : min(0.68, 0.40 + log2(isoNum / 800.0) * 0.10)
        }

        // Single-application exposure normalization (empirically verified: CIRAWFilter scales by 2^(BL + exposure)):
        let neutralTemp = filter.neutralTemperature
        let neutralTint = filter.neutralTint
        filter.baselineExposure = 0.0
        filter.exposure = savedBL + Float(captureBias)
        filter.scaleFactor = max(0.02, min(1.0, scaleFactor))

        let nat = filter.nativeSize
        let meta = DecoderMetadata(
            isProRAW: isProRAW,
            iso: isoNum,
            nativeWidth: Int(nat.width.rounded()),
            nativeHeight: Int(nat.height.rounded()),
            savedBaselineExposure: savedBL,
            exifExposureBias: exifBias,
            appliedCaptureBias: Float(captureBias),
            activeDecoderVersion: filter.decoderVersion.rawValue,
            supportedDecoderVersions: supported.map { $0.rawValue },
            neutralTemperature: neutralTemp,
            neutralTint: neutralTint
        )
        return (filter, meta)
    }

    // MARK: - Stage 2 + Stage 4 Proxy + Stage 3C Halation Proxy (CPU Float32, <5 ms on 512px)

    @inline(__always)
    private static func smoothstep(_ e0: Float, _ e1: Float, _ x: Float) -> Float {
        let t = max(0, min(1, (x - e0) / (e1 - e0)))
        return t * t * (3 - 2 * t)
    }

    private static func boxBlur2D(_ src: [Float], width w: Int, height h: Int, radius r: Int) -> [Float] {
        guard r > 0, w > 0, h > 0 else { return src }
        let kSize = Double(2 * r + 1)
        var horiz = [Float](repeating: 0, count: w * h)
        var prefix = [Double](repeating: 0, count: max(w, h) + 2 * r + 1)

        // Horizontal pass (edge-clamped)
        for y in 0..<h {
            let row = y * w
            prefix[0] = 0
            for i in 0..<(w + 2 * r) {
                let sx = max(0, min(w - 1, i - r))
                prefix[i + 1] = prefix[i] + Double(src[row + sx])
            }
            for x in 0..<w {
                horiz[row + x] = Float((prefix[x + 2 * r + 1] - prefix[x]) / kSize)
            }
        }
        // Vertical pass (edge-clamped)
        var out = [Float](repeating: 0, count: w * h)
        for x in 0..<w {
            prefix[0] = 0
            for i in 0..<(h + 2 * r) {
                let sy = max(0, min(h - 1, i - r))
                prefix[i + 1] = prefix[i] + Double(horiz[sy * w + x])
            }
            for y in 0..<h {
                out[y * w + x] = Float((prefix[y + 2 * r + 1] - prefix[y]) / kSize)
            }
        }
        return out
    }

    /// Compute scalar ProRAW LTM median exposure prior on a fast 128px proxy (ProRAW ONLY!).
    /// `ltmPriorEV = clamp(median(log2((Y_ltm050 + eps) / (Y_ltm000 + eps))), 0.0, 1.40)`
    /// Used ONLY as an exposure prior for Stage 2 — never as a local tone map or aesthetic target.
    private static func measureProRAWLTMPriorEV(
        url: URL,
        captureBias: Double,
        crop: Double,
        rt: MetalRuntime
    ) -> Float {
        guard let d0 = makeCleanDecoder(url: url, captureBias: captureBias, scaleFactor: 1.0),
              d0.meta.isProRAW,
              let d5 = makeCleanDecoder(url: url, captureBias: captureBias, scaleFactor: 1.0) else {
            return 0.0
        }
        let longNat = max(d0.meta.nativeWidth, d0.meta.nativeHeight)
        let sc = longNat > 128 ? Float(128.0 / Double(longNat)) : 1.0
        d0.filter.scaleFactor = sc
        d0.filter.localToneMapAmount = 0.0
        d5.filter.scaleFactor = sc
        d5.filter.localToneMapAmount = 0.50

        guard var i0 = d0.filter.outputImage, var i5 = d5.filter.outputImage else { return 0.0 }
        if crop > 1.001 {
            let e0 = i0.extent
            let cw0 = e0.width / crop, ch0 = e0.height / crop
            i0 = i0.cropped(to: CGRect(x: e0.midX - cw0 * 0.5, y: e0.midY - ch0 * 0.5, width: cw0, height: ch0))
            let e5 = i5.extent
            let cw5 = e5.width / crop, ch5 = e5.height / crop
            i5 = i5.cropped(to: CGRect(x: e5.midX - cw5 * 0.5, y: e5.midY - ch5 * 0.5, width: cw5, height: ch5))
        }
        let ext0 = i0.extent.integral
        let ext5 = i5.extent.integral
        let w = min(Int(ext0.width), Int(ext5.width))
        let h = min(Int(ext0.height), Int(ext5.height))
        guard w >= 8, h >= 8 else { return 0.0 }
        let renderRect0 = CGRect(x: ext0.minX, y: ext0.minY, width: CGFloat(w), height: CGFloat(h))
        let renderRect5 = CGRect(x: ext5.minX, y: ext5.minY, width: CGFloat(w), height: CGFloat(h))
        var b0 = [Float](repeating: 0, count: w * h * 4)
        var b5 = [Float](repeating: 0, count: w * h * 4)
        b0.withUnsafeMutableBytes { p in
            rt.ciRec2020.render(i0, toBitmap: p.baseAddress!, rowBytes: w * 16, bounds: renderRect0, format: .RGBAf, colorSpace: workingRec2020)
        }
        b5.withUnsafeMutableBytes { p in
            rt.ciRec2020.render(i5, toBitmap: p.baseAddress!, rowBytes: w * 16, bounds: renderRect5, format: .RGBAf, colorSpace: workingRec2020)
        }
        let eps: Float = 1e-4
        var ratios: [Float] = []
        ratios.reserveCapacity(w * h)
        for i in 0..<(w * h) {
            let y0 = max(b0[i * 4] * lumaR20.0 + b0[i * 4 + 1] * lumaR20.1 + b0[i * 4 + 2] * lumaR20.2, 0.0)
            let y5 = max(b5[i * 4] * lumaR20.0 + b5[i * 4 + 1] * lumaR20.1 + b5[i * 4 + 2] * lumaR20.2, 0.0)
            // Exclude near-black noise floor and saturated highlight ceiling from scalar median
            if y0 > 0.002 && y0 < 0.85 {
                ratios.append(log2((y5 + eps) / (y0 + eps)))
            }
        }
        guard ratios.count >= 16 else { return 0.0 }
        ratios.sort()
        let med = ratios[ratios.count / 2]
        return max(0.0, min(1.40, med))
    }

    /// Analyze a decoded 512px Float32 Extended Linear Rec.2020 buffer and compute the immutable
    /// Stage 2 scene statistics + Stage 4A guided-filter map `(meanA, meanB)` + Stage 4B scene-linear
    /// specular base map `(specA, specB)`.
    static func prepareGlobalFromProxy(
        rgbaFloat32: [Float],
        width w: Int,
        height h: Int,
        userEV: Float,
        meta: DecoderMetadata,
        proRAWLTMPriorEV: Float = 0.0,
        finalPipeline: Bool = PhotoEngineV5.isFinalMode
    ) -> GlobalPreparedScene {
        let n = w * h
        var Y = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let r = rgbaFloat32[i * 4]
            let g = rgbaFloat32[i * 4 + 1]
            let b = rgbaFloat32[i * 4 + 2]
            let y = r * lumaR20.0 + g * lumaR20.1 + b * lumaR20.2
            Y[i] = max(y, 1e-6)
        }

        var sortedY = Y
        sortedY.sort()
        func pct(_ arr: [Float], _ q: Double) -> Float {
            guard !arr.isEmpty else { return 1e-5 }
            let idx = min(arr.count - 1, max(0, Int(Double(arr.count - 1) * q)))
            return arr[idx]
        }
        let p10 = pct(sortedY, 0.10)
        let p18 = pct(sortedY, 0.18)
        let p50 = pct(sortedY, 0.50)
        let p68 = pct(sortedY, 0.68)
        let p90 = pct(sortedY, 0.90)
        let p95 = pct(sortedY, 0.95)
        let p98 = pct(sortedY, 0.98)
        let p99 = pct(sortedY, 0.99)

        // Center box (20%..80%)
        let cy0 = Int(Double(h) * 0.20), cy1 = max(cy0 + 1, Int(Double(h) * 0.80))
        let cx0 = Int(Double(w) * 0.20), cx1 = max(cx0 + 1, Int(Double(w) * 0.80))
        var centerY: [Float] = []
        centerY.reserveCapacity((cy1 - cy0) * (cx1 - cx0))
        for y in cy0..<cy1 {
            let row = y * w
            for x in cx0..<cx1 { centerY.append(Y[row + x]) }
        }
        centerY.sort()
        let pc18 = pct(centerY, 0.18)
        let pc70 = pct(centerY, 0.70)

        var sumAll = 0.0, cntAll = 0
        for v in Y where v >= p18 && v <= p68 {
            sumAll += Darwin.log(Double(max(v, 1e-5)))
            cntAll += 1
        }
        var sumCtr = 0.0, cntCtr = 0
        for v in centerY where v >= pc18 && v <= pc70 {
            sumCtr += Darwin.log(Double(max(v, 1e-5)))
            cntCtr += 1
        }
        let logKAll = cntAll > 16 ? sumAll / Double(cntAll) : Darwin.log(Double(max(p50, 1e-5)))
        let logKCtr = cntCtr > 16 ? sumCtr / Double(cntCtr) : logKAll
        let key = Float(exp(0.40 * logKAll + 0.60 * logKCtr))

        // Smooth continuous dual-regime night/twilight weight (V5.2 widens slightly to catch twilight water/skies!)
        let wNight = finalPipeline
            ? smoothstep(0.038, 0.008, p50) * smoothstep(0.140, 0.040, p95)
            : smoothstep(0.015, 0.004, p50) * smoothstep(0.085, 0.030, p95)

        // Noise risk (combines ISO + extreme baseline push + low signal floor; catches ultra-wide night frames like bad1/bad2)
        let isoRisk = smoothstep(640.0, 3200.0, meta.iso)
        let blRisk = smoothstep(3.0, 5.2, meta.savedBaselineExposure)
        let lowSigRisk = smoothstep(0.045, 0.010, p95)
        let noiseRisk = finalPipeline
            ? max(0.0, min(1.0, 0.55 * isoRisk + 0.45 * isoRisk * max(blRisk, lowSigRisk)))
            : 0.0

        let autoEV: Float
        let wHK: Float
        let whiteRef: Float
        let neutralShare: Float
        let ltmPriorClamped: Float = meta.isProRAW ? max(0.0, min(1.40, proRAWLTMPriorEV)) : 0.0
        let evKeyRaw: Float
        let evWhiteRaw: Float
        let evDayBeforeKnee: Float
        let evDayAfterKnee: Float
        let evNight: Float
        var controllingCap = "dual_anchor_linear"

        if finalPipeline {
            // Reconciled V5 Final Stage 2: High-key-safe dual-anchor exposure with hard daytime caps:
            //   - ProRAW daytime HARD CAP: +1.90 EV (conditioned on ProRAW scalar LTM prior)
            //   - Bayer / non-ProRAW daytime HARD CAP: +0.85 EV (NO ProRAW LTM-deficit logic!)
            //   - Separate smooth night/low-key regime
            var neutralYs: [Float] = []
            neutralYs.reserveCapacity(n / 4)
            for i in 0..<n {
                let r = rgbaFloat32[i * 4], g = rgbaFloat32[i * 4 + 1], b = rgbaFloat32[i * 4 + 2]
                let y = Y[i]
                let spread = max(r, max(g, b)) - min(r, min(g, b))
                if spread < 0.24 * y && y > p50 * 0.60 {
                    neutralYs.append(y)
                }
            }
            neutralShare = Float(neutralYs.count) / Float(max(1, n))
            if neutralShare > 0.08 {
                neutralYs.sort()
                whiteRef = max(pct(neutralYs, 0.90), p90 * 0.90)
            } else {
                whiteRef = p90
            }

            evKeyRaw = log2(0.18 / max(key, 1e-5))
            evWhiteRaw = log2(0.82 / max(whiteRef, 1e-5))
            let evP95Cap = log2(0.95 / max(p95, 1e-5))

            // High-key white-room protection: never pull bright white rooms/curtains down to 18% gray!
            wHK = smoothstep(1.40, 0.85, p95) * smoothstep(0.10, -0.15, evKeyRaw)
            let evKeySafe = (1.0 - wHK) * evKeyRaw + wHK * max(evKeyRaw * 0.20, -0.10)

            // Key anchor drives exposure so dim indoor walls are NEVER pulled upward toward studio white (Y=1.0).
            // The white anchor acts strictly as a highlight ceiling when bright surfaces are already near/above 0.82.
            let evBlend: Float
            let headroomCap: Float
            if evWhiteRaw >= evKeySafe {
                evBlend = evKeySafe
                headroomCap = evP95Cap
            } else {
                evBlend = evWhiteRaw + 0.35 * (evKeySafe - evWhiteRaw)
                headroomCap = evP95Cap + 0.45
            }
            let evTarget = min(evBlend, headroomCap)
            evDayBeforeKnee = evTarget

            if evBlend > headroomCap { controllingCap = "p95_headroom_cap" }
            else if wHK > 0.25 { controllingCap = "highKey_guard" }

            // Smooth positive tanh compression from 0 EV with HARD daytime ceilings:
            //   ProRAW: bounded by LTM-prior-scaled soft ceiling (<= +1.90 EV hard cap)
            //   Bayer/non-ProRAW: <= +0.85 EV hard cap
            let posBound: Float
            let hardCapPos: Float
            if meta.isProRAW {
                posBound = max(0.85, min(1.55, 0.55 + 0.72 * ltmPriorClamped))
                hardCapPos = 1.90
            } else {
                posBound = 0.85
                hardCapPos = 0.85
            }

            if evTarget > 0.0 {
                evDayAfterKnee = min(hardCapPos, posBound * tanh(evTarget / posBound))
                controllingCap = meta.isProRAW
                    ? (evDayAfterKnee >= hardCapPos - 0.02 ? "proRAW_hardCap_1.90" : "proRAW_softKnee")
                    : (evDayAfterKnee >= hardCapPos - 0.02 ? "bayer_hardCap_0.85" : "bayer_softKnee")
            } else if evTarget < -0.50 {
                // V5.2 High-DR highlight protection (fixes bad9/bad10 sunlit-facade blowout while preserving normal scenes!)
                let hiDrNegSpan = 0.30 + 1.05 * smoothstep(1.30, 4.50, p95)
                evDayAfterKnee = -0.50 + hiDrNegSpan * tanh((evTarget + 0.50) / hiDrNegSpan)
                controllingCap = hiDrNegSpan > 0.35 ? "highDR_negative_knee" : "negative_knee"
            } else {
                evDayAfterKnee = evTarget
            }

            // V5.2 Disciplined night exposure cap (prevents +3.4 EV noise blowup on ultra-low-SNR shots like bad1!)
            let nightCap = 2.65 - 0.80 * smoothstep(0.035, 0.009, p95) * smoothstep(800.0, 3200.0, meta.iso)
            evNight = max(0.0, min(nightCap, log2(0.30 / max(p95, 1e-4))))
            autoEV = (1.0 - wNight) * evDayAfterKnee + wNight * evNight
            if wNight > 0.35 { controllingCap = "night_regime" }
        } else {
            // Preserved Pre-Change V5 (5.0) Stage 2 for comparison baseline (`BetterCam V5 Trial`)
            neutralShare = 0.0
            whiteRef = p90
            evNight = max(0.0, min(3.4, log2(0.42 / max(p95, 1e-4))))
            let rawEV = log2(0.18 / max(key, 1e-5))
            evKeyRaw = rawEV
            evWhiteRaw = log2(1.00 / max(p90, 1e-5))
            wHK = smoothstep(1.35, 0.90, p95) * smoothstep(0.0, -0.05, rawEV)
            let hkDamped = max(rawEV * 0.22, -0.15)
            var evAfterHK = (1.0 - wHK) * rawEV + wHK * hkDamped

            let proj98 = p98 * exp2(evAfterHK)
            let wBL = smoothstep(0.10, 0.04, p50) * smoothstep(5.5, 10.0, proj98)
            if wBL > 0 {
                let excessBL = max(0.0, log2(max(proj98, 1e-5) / 5.5))
                evAfterHK -= min(0.35, 0.25 * wBL * excessBL)
            }
            evDayBeforeKnee = evAfterHK
            let evHiCap = log2(0.75 / max(p95, 1e-4))
            let posBound = max(1.15, min(2.05, evHiCap))
            evDayAfterKnee = evAfterHK >= 0
                ? posBound * tanh(evAfterHK / posBound)
                : 0.55 * tanh(evAfterHK / 0.55)
            autoEV = (1.0 - wNight) * evDayAfterKnee + wNight * evNight
            controllingCap = "legacy_v5_tanh"
        }

        let totalGain = exp2(autoEV + userEV)

        let p50Exp = p50 * totalGain
        let p95Exp = p95 * totalGain
        let p99Exp = p99 * totalGain

        let dr99 = log2(max(p99Exp, 1e-5) / max(p50Exp, 1e-5))
        let dr95 = log2(max(p95Exp, 1e-5) / max(p50Exp, 1e-5))
        let drEff = (1.0 - wNight) * (0.45 * dr99 + 0.55 * (dr95 + 0.85))

        let hiKappa: Float
        let shKappa: Float
        if finalPipeline {
            // Stage 4A High-DR Local Highlight Recovery (V5.2):
            //   - Stays ZERO on normal scenes & high-key white interiors (p95Exp < 1.18, p99Exp < 1.90)
            //   - Engages smoothly on backlit interiors (bad3) and extreme sun/shade scenes (bad4, bad9, bad10)
            let hiGate = max(smoothstep(1.18, 2.35, p95Exp), 0.90 * smoothstep(1.90, 4.00, p99Exp))
            hiKappa = 0.82 * smoothstep(3.0, 5.6, drEff) * hiGate
            shKappa = 0.36 * smoothstep(4.4, 6.4, drEff) * (1.0 - wNight) * (1.0 - noiseRisk) * hiGate
        } else {
            hiKappa = smoothstep(3.2, 6.4, drEff) * smoothstep(0.55, 1.25, p95Exp)
            shKappa = smoothstep(4.6, 6.6, drEff) * (1.0 - wNight) * smoothstep(0.75, 1.40, p95Exp)
        }

        // Stage 4A Guided Filter on 512px log2(Y_exp) -> (meanA, meanB)
        var logY = [Float](repeating: 0, count: n)
        var logY2 = [Float](repeating: 0, count: n)
        var proxyExpRGB = [Float](repeating: 0, count: n * 3)
        for i in 0..<n {
            let ly = log2(max(Y[i] * totalGain, 1e-5))
            logY[i] = ly
            logY2[i] = ly * ly
            proxyExpRGB[i * 3]     = rgbaFloat32[i * 4] * totalGain
            proxyExpRGB[i * 3 + 1] = rgbaFloat32[i * 4 + 1] * totalGain
            proxyExpRGB[i * 3 + 2] = rgbaFloat32[i * 4 + 2] * totalGain
        }

        let rGF = max(10, Int((Double(min(h, w)) * 0.055).rounded()))
        let mI = boxBlur2D(logY, width: w, height: h, radius: rGF)
        let mII = boxBlur2D(logY2, width: w, height: h, radius: rGF)
        let epsGF: Float = 1.6
        var aArr = [Float](repeating: 0, count: n)
        var bArr = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let v = max(mII[i] - mI[i] * mI[i], 0.0)
            let a = v / (v + epsGF)
            aArr[i] = a
            bArr[i] = mI[i] - a * mI[i]
        }
        let meanA = boxBlur2D(aArr, width: w, height: h, radius: rGF)
        let meanB = boxBlur2D(bArr, width: w, height: h, radius: rGF)

        var baseVals = [Float](repeating: 0, count: n)
        for i in 0..<n { baseVals[i] = meanA[i] * logY[i] + meanB[i] }
        baseVals.sort()
        let medBase = pct(baseVals, 0.50)

        // Stage 4B Scene-Linear Guided Log-Luminance Base on post-Stage-4A proxy (100% tile-invariant,
        // zero flat-field false positives, edge-safe so text edges & white walls never halo!).
        var specA = [Float](repeating: 0, count: n)
        var specB = [Float](repeating: 0, count: n)
        if finalPipeline {
            var logYSpec = [Float](repeating: 0, count: n)
            var logYSpec2 = [Float](repeating: 0, count: n)
            for i in 0..<n {
                let y0 = max(Y[i] * totalGain, 1e-5)
                var gain4a: Float = 1.0
                if hiKappa > 1e-5 || abs(shKappa) > 1e-5 {
                    let base4a = meanA[i] * logY[i] + meanB[i]
                    let rel = base4a - medBase
                    let eHi = max(rel - 1.45, 0.0)
                    let dHi = hiKappa * (eHi - log1p(0.80 * eHi) / 0.80)
                    let eSh = max(-1.75 - rel, 0.0)
                    let dSh = 0.16 * shKappa * (log1p(0.65 * eSh) / 0.65)
                    gain4a = exp2(-dHi + dSh)
                }
                let ys = log2(max(y0 * gain4a, 0.0) + 0.005)
                logYSpec[i] = ys
                logYSpec2[i] = ys * ys
            }
            let rSpec = max(4, Int((Double(min(h, w)) * 0.015).rounded()))
            let smI = boxBlur2D(logYSpec, width: w, height: h, radius: rSpec)
            let smII = boxBlur2D(logYSpec2, width: w, height: h, radius: rSpec)
            let epsSpec: Float = 0.35
            var saArr = [Float](repeating: 0, count: n)
            var sbArr = [Float](repeating: 0, count: n)
            for i in 0..<n {
                let v = max(smII[i] - smI[i] * smI[i], 0.0)
                let a = v / (v + epsSpec)
                saArr[i] = a
                sbArr[i] = smI[i] - a * smI[i]
            }
            specA = boxBlur2D(saArr, width: w, height: h, radius: rSpec)
            specB = boxBlur2D(sbArr, width: w, height: h, radius: rSpec)
        }

        // Node F: Bounded scene-aware secondary grading scalars (V5.2 Creative)
        let greenCastFix: Float = finalPipeline ? (smoothstep(-16.0, -45.0, meta.neutralTint) * 0.0085) : 0.0
        let tungstenW: Float = smoothstep(4800.0, 3200.0, meta.neutralTemperature)
        let c800tTungstenW: Float = finalPipeline ? max(0.35, min(1.0, 0.35 + 0.65 * max(wNight, tungstenW * 0.85))) : 0.35
        let shadowChromaGuard: Float = finalPipeline ? max(0.0, min(0.90, noiseRisk * 0.85 + wNight * 0.25)) : 0.0
        let detailNoiseScale: Float = finalPipeline ? (1.0 - 0.82 * noiseRisk) : 1.0

        let ana = SceneAnalysis(
            autoEV: autoEV, dr99To50: dr99, dr95To50: dr95, drEff: drEff, nightWeight: wNight,
            p10: p10, p18: p18, p50: p50, p68: p68, p90: p90, p95: p95, p98: p98, p99: p99,
            keyGeom: key, whiteRef: whiteRef, neutralShare: neutralShare, ltmPriorEV: ltmPriorClamped,
            evKeyRaw: evKeyRaw, evWhiteRaw: evWhiteRaw,
            evDayBeforeKnee: evDayBeforeKnee, evDayAfterKnee: evDayAfterKnee, evNight: evNight,
            controllingCap: controllingCap,
            p95Exposed: p95Exp, hiCompressKappa: hiKappa, shLiftKappa: shKappa,
            medBaseLog2: medBase, highKeyGuard: wHK,
            iso: meta.iso, isProRAW: meta.isProRAW,
            nativeWidth: meta.nativeWidth, nativeHeight: meta.nativeHeight,
            savedBaselineExposure: meta.savedBaselineExposure,
            exifExposureBias: meta.exifExposureBias,
            appliedCaptureBias: meta.appliedCaptureBias,
            activeDecoderVersion: meta.activeDecoderVersion,
            supportedDecoderVersions: meta.supportedDecoderVersions,
            halationPeak: 0.0,
            isFinalPipeline: finalPipeline,
            noiseRisk: noiseRisk,
            greenCastFix: greenCastFix,
            c800tTungstenW: c800tTungstenW,
            shadowChromaGuard: shadowChromaGuard,
            detailNoiseScale: detailNoiseScale,
            neutralTemperature: meta.neutralTemperature,
            neutralTint: meta.neutralTint
        )
        return GlobalPreparedScene(analysis: ana, proxyWidth: w, proxyHeight: h,
                                   meanA: meanA, meanB: meanB, specA: specA, specB: specB,
                                   proxyExposedR20: proxyExpRGB)
    }

    /// Stage 3C: Emitter-discriminated physical red-layer halation on the post-Stage-4A 512px proxy.
    /// In V5 Final, strictly requires warm/red spectral dominance or intense compact night emitters —
    /// guaranteeing ZERO red haze around white walls, cool TVs, faces, or daytime windows!
    static func computeGlobalHalationMap(
        prepared: GlobalPreparedScene,
        userHighlights: Float = 0.0,
        userShadows: Float = 0.0
    ) -> (map: [Float], peak: Float) {
        let w = prepared.proxyWidth, h = prepared.proxyHeight, n = w * h
        let ana = prepared.analysis
        let isFinal = ana.isFinalPipeline
        let kappaHi = max(0.0, min(isFinal ? 0.90 : 1.35, ana.hiCompressKappa - 0.45 * userHighlights))
        let kappaSh = max(-0.35, min(isFinal ? 0.85 : 1.20, ana.shLiftKappa + 0.55 * userShadows))
        let betaHi: Float = isFinal ? 0.80 : 0.85
        let hiKnee: Float = isFinal ? 1.45 : 1.25
        let shKnee: Float = isFinal ? -1.75 : -1.60
        let shScale: Float = isFinal ? 0.16 : 0.16
        let shBeta: Float = isFinal ? 0.65 : 0.70

        var Ys4 = [Float](repeating: 0, count: n)
        var Rs4 = [Float](repeating: 0, count: n)
        var Bs4 = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let r = prepared.proxyExposedR20[i * 3]
            let g = prepared.proxyExposedR20[i * 3 + 1]
            let b = prepared.proxyExposedR20[i * 3 + 2]
            let y0 = max(r * lumaR20.0 + g * lumaR20.1 + b * lumaR20.2, 1e-5)
            var gain: Float = 1.0
            if kappaHi > 1e-5 || abs(kappaSh) > 1e-5 {
                let logY = log2(y0)
                let base = prepared.meanA[i] * logY + prepared.meanB[i]
                let rel = base - ana.medBaseLog2
                let eHi = max(rel - hiKnee, 0.0)
                let dHi = kappaHi * (eHi - log1p(betaHi * eHi) / betaHi)
                let eSh = max(shKnee - rel, 0.0)
                let dSh = shScale * kappaSh * (log1p(shBeta * eSh) / shBeta)
                gain = exp2(-dHi + dSh)
            }
            Ys4[i] = max(y0 * gain, 0.0)
            Rs4[i] = max(r * gain, 0.0)
            Bs4[i] = max(b * gain, 0.0)
        }

        let tauY = isFinal ? (2.80 - 1.70 * ana.nightWeight) : (2.80 - 1.75 * ana.nightWeight)
        let rBg = max(8, Int((Double(min(h, w)) * 0.060).rounded()))
        let yBg1 = boxBlur2D(Ys4, width: w, height: h, radius: rBg)
        let yBg = boxBlur2D(yBg1, width: w, height: h, radius: max(4, rBg / 2))

        var emitter = [Float](repeating: 0, count: n)
        var maxE: Float = 0
        for i in 0..<n {
            let y = Ys4[i]
            let eRad = max(y - tauY, 0.0)
            if eRad > 0 {
                let promStops = log2(max(y, 1e-4) / max(yBg[i], 0.05))
                if isFinal {
                    // Strict warm/red emitter & compactness gate: excludes white walls, TVs, faces & daytime windows!
                    let gProm = smoothstep(0.85, 2.00, promStops)
                    let warmRatio = Rs4[i] / max(Bs4[i], 0.05)
                    let gWarm = smoothstep(1.08, 1.70, warmRatio)
                    let gIntenseNight = smoothstep(0.30, 0.75, ana.nightWeight) * smoothstep(3.2, 6.5, y)
                    let gSpectral = max(gWarm, gIntenseNight)
                    // Suppress broad daylight windows where local background is already bright
                    let gNotWindow = 1.0 - 0.90 * smoothstep(0.70, 1.50, yBg[i])
                    let eVal = gProm * gSpectral * gNotWindow * (2.2 * tanh(eRad / 2.2))
                    emitter[i] = eVal
                    if eVal > maxE { maxE = eVal }
                } else {
                    let gProm = smoothstep(0.35, 1.30, promStops)
                    let eVal = gProm * (2.5 * tanh(eRad / 2.5))
                    emitter[i] = eVal
                    if eVal > maxE { maxE = eVal }
                }
            }
        }
        guard maxE >= 1e-4 else {
            return ([Float](repeating: 0, count: n), 0.0)
        }
        let r1 = max(2, Int((Double(min(h, w)) * 0.011).rounded()))
        let r2 = max(6, Int((Double(min(h, w)) * 0.030).rounded()))
        let h1 = boxBlur2D(boxBlur2D(emitter, width: w, height: h, radius: r1), width: w, height: h, radius: max(1, r1 / 2))
        let h2 = boxBlur2D(boxBlur2D(emitter, width: w, height: h, radius: r2), width: w, height: h, radius: max(2, r2 / 2))
        let strength = isFinal ? (0.09 + 0.38 * ana.nightWeight) : (0.12 + 0.40 * ana.nightWeight)
        var out = [Float](repeating: 0, count: n)
        var peak: Float = 0
        for i in 0..<n {
            let v = strength * (0.65 * h1[i] + 0.35 * h2[i])
            out[i] = v
            if v > peak { peak = v }
        }
        return (out, peak)
    }

    // MARK: - Metal Shading Language Kernels (Exact Parity with Python Float64 Reference)

    private static let metalSource = """
    #include <metal_stdlib>
    using namespace metal;

    // Exact CIE / Ottosson Float32 colorimetry matrices (verified Float64 -> Float32)
    constant float3 kLumaR20 = float3(0.26270021f, 0.67799807f, 0.05930172f);
    constant float3 kLumaP3  = float3(0.22897456f, 0.69173852f, 0.07928691f);
    constant float3 kHalColorR20 = float3(0.7662483f, 0.2367572f, 0.0168792f);

    constant float3 kP3ToLMS_0 = float3(0.48137986f, 0.46211837f, 0.05650177f);
    constant float3 kP3ToLMS_1 = float3(0.22883194f, 0.65321682f, 0.11795124f);
    constant float3 kP3ToLMS_2 = float3(0.08394575f, 0.22416527f, 0.69188898f);

    constant float3 kLMSToP3_0 = float3( 3.12776896f, -2.25713577f,  0.12936681f);
    constant float3 kLMSToP3_1 = float3(-1.09100902f,  2.41333171f, -0.32232270f);
    constant float3 kLMSToP3_2 = float3(-0.02601081f, -0.50804132f,  1.53405213f);

    constant float3 kLMSToOK_0 = float3( 0.2104542553f,  0.7936177850f, -0.0040720468f);
    constant float3 kLMSToOK_1 = float3( 1.9779984951f, -2.4285922050f,  0.4505937099f);
    constant float3 kLMSToOK_2 = float3( 0.0259040371f,  0.7827717662f, -0.8086757660f);

    constant float3 kOKToLMS_0 = float3(1.0000000000f,  0.3963377774f,  0.2158037573f);
    constant float3 kOKToLMS_1 = float3(1.0000000000f, -0.1055613458f, -0.0638541728f);
    constant float3 kOKToLMS_2 = float3(1.0000000000f, -0.0894841775f, -1.2914855480f);

    inline float srgbOETF1(float x) {
        x = clamp(x, 0.0f, 1.0f);
        return (x <= 0.0031308f) ? (12.92f * x) : (1.055f * pow(x, 1.0f / 2.4f) - 0.055f);
    }
    inline float3 srgbOETF(float3 c) {
        return float3(srgbOETF1(c.r), srgbOETF1(c.g), srgbOETF1(c.b));
    }
    inline float srgbEOTF1(float x) {
        x = clamp(x, 0.0f, 1.0f);
        return (x <= 0.04045f) ? (x / 12.92f) : pow((x + 0.055f) / 1.055f, 2.4f);
    }
    inline float3 srgbEOTF(float3 c) {
        return float3(srgbEOTF1(c.r), srgbEOTF1(c.g), srgbEOTF1(c.b));
    }

    inline float3 p3ToOKLab(float3 p3Lin) {
        float3 lms = float3(dot(p3Lin, kP3ToLMS_0), dot(p3Lin, kP3ToLMS_1), dot(p3Lin, kP3ToLMS_2));
        float3 c = pow(max(lms, float3(0.0f)), float3(1.0f / 3.0f));
        return float3(dot(c, kLMSToOK_0), dot(c, kLMSToOK_1), dot(c, kLMSToOK_2));
    }
    inline float3 okLabToP3(float3 ok) {
        float3 c = float3(dot(ok, kOKToLMS_0), dot(ok, kOKToLMS_1), dot(ok, kOKToLMS_2));
        float3 lms = c * c * c;
        return float3(dot(lms, kLMSToP3_0), dot(lms, kLMSToP3_1), dot(lms, kLMSToP3_2));
    }

    // Luminance-preserving signed Rec.2020 containment (ZERO max(x, 0) clipping!)
    inline float3 containR20NonNegative(float3 r20) {
        float Y = dot(r20, kLumaR20);
        if (Y <= 0.0f) return float3(0.0f);
        float mn = min(r20.r, min(r20.g, r20.b));
        if (mn >= 0.0f) return r20;
        float s = clamp(Y / max(Y - mn, 1e-7f), 0.0f, 1.0f);
        return max(float3(Y) + (r20 - float3(Y)) * s, float3(0.0f));
    }

    // Luminance-preserving smooth Display P3 gamut containment
    inline float3 softGamutContainP3(float3 p3) {
        float Y = dot(p3, kLumaP3);
        if (Y <= 0.0f) return float3(0.0f);
        float mn = min(p3.r, min(p3.g, p3.b));
        float3 out = p3;
        if (mn < 0.0f) {
            float sn = clamp(Y / max(Y - mn, 1e-7f), 0.0f, 1.0f);
            out = float3(Y) + (out - float3(Y)) * sn;
        }
        float mx = max(out.r, max(out.g, out.b));
        if (mx > 1.0f) {
            float Yc = clamp(Y, 0.0f, 1.0f);
            float sh = clamp((1.0f - Yc) / max(mx - Yc, 1e-7f), 0.0f, 1.0f);
            out = float3(Yc) + (out - float3(Yc)) * sh;
        }
        return clamp(out, float3(0.0f), float3(1.0f));
    }

    // Exact 6-tetrahedron Sakamoto interpolation on N^3 3D LUT texture (width=R, height=G, depth=B)
    inline float3 sampleTetrahedral3D(texture3d<float, access::read> lut, float3 coord, int N) {
        float3 p = clamp(coord, float3(0.0f), float3(1.0f)) * float(N - 1);
        int3 i0 = min(int3(floor(p)), int3(N - 2));
        float3 f = p - float3(i0);
        uint3 b0 = uint3(i0);
        float3 c000 = lut.read(b0).rgb;
        float3 c111 = lut.read(b0 + uint3(1, 1, 1)).rgb;
        float fr = f.x, fg = f.y, fb = f.z;
        if (fr >= fg) {
            if (fg >= fb) {
                float3 c100 = lut.read(b0 + uint3(1, 0, 0)).rgb;
                float3 c110 = lut.read(b0 + uint3(1, 1, 0)).rgb;
                return (1.0f - fr)*c000 + (fr - fg)*c100 + (fg - fb)*c110 + fb*c111;
            } else if (fr >= fb) {
                float3 c100 = lut.read(b0 + uint3(1, 0, 0)).rgb;
                float3 c101 = lut.read(b0 + uint3(1, 0, 1)).rgb;
                return (1.0f - fr)*c000 + (fr - fb)*c100 + (fb - fg)*c101 + fg*c111;
            } else {
                float3 c001 = lut.read(b0 + uint3(0, 0, 1)).rgb;
                float3 c101 = lut.read(b0 + uint3(1, 0, 1)).rgb;
                return (1.0f - fb)*c000 + (fb - fr)*c001 + (fr - fg)*c101 + fg*c111;
            }
        } else {
            if (fb > fg) {
                float3 c001 = lut.read(b0 + uint3(0, 0, 1)).rgb;
                float3 c011 = lut.read(b0 + uint3(0, 1, 1)).rgb;
                return (1.0f - fb)*c000 + (fb - fg)*c001 + (fg - fr)*c011 + fr*c111;
            } else if (fb > fr) {
                float3 c010 = lut.read(b0 + uint3(0, 1, 0)).rgb;
                float3 c011 = lut.read(b0 + uint3(0, 1, 1)).rgb;
                return (1.0f - fg)*c000 + (fg - fb)*c010 + (fb - fr)*c011 + fr*c111;
            } else {
                float3 c010 = lut.read(b0 + uint3(0, 1, 0)).rgb;
                float3 c110 = lut.read(b0 + uint3(1, 1, 0)).rgb;
                return (1.0f - fg)*c000 + (fg - fr)*c010 + (fr - fb)*c110 + fb*c111;
            }
        }
    }

    inline float pcgHash(uint x, uint y, uint salt) {
        uint v = x * 747796405u + y * 2891336453u + salt;
        v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
        v = (v >> 22u) ^ v;
        return float(v) / 4294967295.0f;
    }

    // --- Kernel 1: Exposure Placement + Warmth + Extract Positive Rec.2020 Y ---
    struct ExposeParams {
        float gain;
        float warmth;
        int tileW;
        int tileH;
    };
    kernel void v5ExposeAndExtractLuma(
        texture2d<float, access::read>  inR20    [[texture(0)]],
        texture2d<float, access::write> outExp   [[texture(1)]],
        texture2d<float, access::write> outY     [[texture(2)]],
        texture2d<float, access::write> outU     [[texture(3)]],
        constant ExposeParams& p                 [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.tileW || int(gid.y) >= p.tileH) return;
        float3 c = inR20.read(gid).rgb * p.gain;
        if (abs(p.warmth) > 1e-4f) {
            float3 wb = float3(exp2(0.22f * p.warmth), 1.0f, exp2(-0.22f * p.warmth));
            c *= wb;
        }
        float yRaw = dot(c, kLumaR20);
        float yPos = max(yRaw, 1e-5f);
        outExp.write(float4(c, yRaw), gid);
        outY.write(float4(yPos, 0.0f, 0.0f, 1.0f), gid);
        outU.write(float4(yPos, 0.0f, 0.0f, 1.0f), gid);
    }

    // --- Kernel 2: Separable 5-Tap Gaussian for Richardson-Lucy ---
    struct GaussParams {
        float w0; float w1; float w2;
        int tileW; int tileH;
    };
    kernel void v5RLGaussH(
        texture2d<float, access::read>  src [[texture(0)]],
        texture2d<float, access::write> dst [[texture(1)]],
        constant GaussParams& p             [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.tileW || int(gid.y) >= p.tileH) return;
        int x = int(gid.x), y = int(gid.y), xm = p.tileW - 1;
        float v = p.w0 * src.read(uint2(x, y)).r
                + p.w1 * (src.read(uint2(max(0, x-1), y)).r + src.read(uint2(min(xm, x+1), y)).r)
                + p.w2 * (src.read(uint2(max(0, x-2), y)).r + src.read(uint2(min(xm, x+2), y)).r);
        dst.write(float4(v, 0.0f, 0.0f, 1.0f), gid);
    }
    kernel void v5RLGaussV(
        texture2d<float, access::read>  src [[texture(0)]],
        texture2d<float, access::write> dst [[texture(1)]],
        constant GaussParams& p             [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.tileW || int(gid.y) >= p.tileH) return;
        int x = int(gid.x), y = int(gid.y), ym = p.tileH - 1;
        float v = p.w0 * src.read(uint2(x, y)).r
                + p.w1 * (src.read(uint2(x, max(0, y-1))).r + src.read(uint2(x, min(ym, y+1))).r)
                + p.w2 * (src.read(uint2(x, max(0, y-2))).r + src.read(uint2(x, min(ym, y+2))).r);
        dst.write(float4(v, 0.0f, 0.0f, 1.0f), gid);
    }

    kernel void v5RLRatio(
        texture2d<float, access::read>  origY [[texture(0)]],
        texture2d<float, access::read>  blurU [[texture(1)]],
        texture2d<float, access::write> outR  [[texture(2)]],
        constant int2& dims                   [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= dims.x || int(gid.y) >= dims.y) return;
        float y = origY.read(gid).r;
        float b = max(blurU.read(gid).r, 1e-6f);
        outR.write(float4(clamp(y / b, 0.1f, 10.0f), 0.0f, 0.0f, 1.0f), gid);
    }

    kernel void v5RLUpdateU(
        texture2d<float, access::read>  uIn     [[texture(0)]],
        texture2d<float, access::read>  corrIn  [[texture(1)]],
        texture2d<float, access::write> uOut    [[texture(2)]],
        constant int2& dims                     [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= dims.x || int(gid.y) >= dims.y) return;
        float u = uIn.read(gid).r * corrIn.read(gid).r;
        uOut.write(float4(max(u, 1e-6f), 0.0f, 0.0f, 1.0f), gid);
    }

    // --- Kernel 3: Noise-Gated RL Apply + Stage 4A Local DR + Stage 4B Scene-Linear Specular + Stage 3C Halation + Stage 5 65^3 Look LUT ---
    struct Stage45Params {
        int tileW; int tileH;
        int fullW; int fullH;
        int tileX0; int tileY0;
        int rlEnabled;
        float rlTau;
        float rlClampFrac;
        float kappaHi;
        float kappaSh;
        float medBaseLog2;
        float betaHi;
        float hiKnee;
        float shKnee;
        float shScale;
        float shBeta;
        float specLiftEV;
        int hasHalation;
        int isMono;
        float userSat;
        float userContrast;
    };

    kernel void v5LocalDRHalationAndLookLUT(
        texture2d<float, access::read>   expTex     [[texture(0)]],
        texture2d<float, access::read>   origYTex   [[texture(1)]],
        texture2d<float, access::read>   rlUTex     [[texture(2)]],
        texture2d<float, access::sample> gfMapTex   [[texture(3)]],
        texture2d<float, access::sample> halMapTex  [[texture(4)]],
        texture3d<float, access::read>   lut65      [[texture(5)]],
        texture2d<float, access::write>  outP3      [[texture(6)]],
        texture2d<float, access::sample> specMapTex [[texture(7)]],
        constant Stage45Params& p                   [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.tileW || int(gid.y) >= p.tileH) return;
        float4 expRGBA = expTex.read(gid);
        float3 c = expRGBA.rgb;
        float yRaw = expRGBA.a;
        float y = origYTex.read(gid).r;

        // Stage 3A: Noise-gated Richardson-Lucy rescale preserving signed chromaticity (OFF by default in V5 Final)
        if (p.rlEnabled != 0) {
            float sumY = 0.0f, sumY2 = 0.0f;
            int x = int(gid.x), y0 = int(gid.y);
            int xm = p.tileW - 1, ym = p.tileH - 1;
            for (int dy = -2; dy <= 2; ++dy) {
                int sy = clamp(y0 + dy, 0, ym);
                for (int dx = -2; dx <= 2; ++dx) {
                    int sx = clamp(x + dx, 0, xm);
                    float v = origYTex.read(uint2(sx, sy)).r;
                    sumY += v;
                    sumY2 += v * v;
                }
            }
            float m = sumY * (1.0f / 25.0f);
            float varY = max(sumY2 * (1.0f / 25.0f) - m * m, 0.0f);
            float relStd = sqrt(varY) / max(m, 0.05f);
            float gate = smoothstep(p.rlTau, 2.5f * p.rlTau, relStd) * smoothstep(0.0005f, 0.004f, yRaw);
            float u = rlUTex.read(gid).r;
            float delta = clamp(u - y, -p.rlClampFrac * y, p.rlClampFrac * y);
            float yOut = y + gate * delta;
            c *= (yOut / y);
        }

        // Global normalized UV for sampling 512px illumination, specular & halation maps (100% tile-invariant!)
        constexpr sampler linSamp(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 gUV = float2((float(p.tileX0 + int(gid.x)) + 0.5f) / float(p.fullW),
                            (float(p.tileY0 + int(gid.y)) + 0.5f) / float(p.fullH));

        // Stage 4A: C1-smooth, strictly monotonic natural-log local DR management (high-headroom-only in V5 Final)
        if (p.kappaHi > 1e-5f || abs(p.kappaSh) > 1e-5f) {
            float2 ab = gfMapTex.sample(linSamp, gUV).rg;
            float yCur = max(dot(c, kLumaR20), 1e-5f);
            float logY = log2(yCur);
            float base = ab.x * logY + ab.y;
            float rel = base - p.medBaseLog2;
            float eHi = max(rel - p.hiKnee, 0.0f);
            float dHi = p.kappaHi * (eHi - log(1.0f + p.betaHi * eHi) / p.betaHi);
            float eSh = max(p.shKnee - rel, 0.0f);
            float dSh = p.shScale * p.kappaSh * (log(1.0f + p.shBeta * eSh) / p.shBeta);
            c *= exp2(-dHi + dSh);
        }

        // Stage 4B: Scene-Linear Rec.2020 Bounded Specular Prominence BEFORE Photographic DRT
        // Pure scalar radiance lift (<= +0.28 EV) preserving chromaticity; ZERO flat-field false positives;
        // edge-safe guided base prevents halos around text/step edges; suppresses broad diffuse white walls.
        if (p.specLiftEV > 1e-5f) {
            float y4a = max(dot(c, kLumaR20), 1e-5f);
            float logYs = log2(y4a + 0.005f);
            float2 sab = specMapTex.sample(linSamp, gUV).rg;
            float baseLogYs = sab.x * logYs + sab.y;
            float prom = logYs - baseLogYs;
            float promMask = smoothstep(0.28f, 1.35f, prom);
            float lumGate = smoothstep(0.28f, 0.95f, y4a);
            float broadBaseY = max(exp2(baseLogYs) - 0.005f, 0.0f);
            float broadDiffuseSuppress = 1.0f - 0.80f * smoothstep(0.65f, 1.35f, broadBaseY);
            float specMask = promMask * lumGate * broadDiffuseSuppress;
            c *= exp2(p.specLiftEV * specMask);
        }

        // Stage 3C: Emitter-discriminated physical red-layer halation (CineStill 800T only)
        if (p.hasHalation != 0) {
            float hVal = halMapTex.sample(linSamp, gUV).r;
            c += kHalColorR20 * hVal;
        }

        // Stage 5: Luminance-preserving signed Rec.2020 containment -> log2 shaper -> 65^3 Tetrahedral LUT
        float3 safeR20 = containR20NonNegative(c);
        float3 coord = clamp((log2(safeR20 + 0.00390625f) + 8.0f) / 13.0f, float3(0.0f), float3(1.0f));
        float3 p3Disp = clamp(sampleTetrahedral3D(lut65, coord, 65), float3(0.0f), float3(1.0f));

        // Optional user saturation & contrast edits (Gallery editor)
        if (p.isMono == 0 && (abs(p.userSat - 1.0f) > 1e-3f || abs(p.userContrast) > 1e-3f)) {
            float3 ok = p3ToOKLab(srgbEOTF(p3Disp));
            ok.yz *= max(0.0f, p.userSat);
            if (abs(p.userContrast) > 1e-3f) {
                float gc = exp2(0.45f * p.userContrast);
                float piv = 0.54f;
                ok.x = (ok.x <= piv)
                    ? piv * pow(clamp(ok.x / piv, 0.0f, 1.0f), gc)
                    : 1.0f - (1.0f - piv) * pow(clamp((1.0f - ok.x) / (1.0f - piv), 0.0f, 1.0f), gc);
            }
            p3Disp = srgbOETF(softGamutContainP3(okLabToP3(ok)));
        } else if (p.isMono != 0 && abs(p.userContrast) > 1e-3f) {
            float L = pow(max(srgbEOTF1(p3Disp.r), 0.0f), 1.0f / 3.0f);
            float gc = exp2(0.45f * p.userContrast);
            float piv = 0.52f;
            L = (L <= piv)
                ? piv * pow(clamp(L / piv, 0.0f, 1.0f), gc)
                : 1.0f - (1.0f - piv) * pow(clamp((1.0f - L) / (1.0f - piv), 0.0f, 1.0f), gc);
            float o = srgbOETF1(L * L * L);
            p3Disp = float3(o);
        }

        outP3.write(float4(p3Disp, 1.0f), gid);
    }

    // --- Stage 6 Kernels: Exact OKLab L Guided Micro-Texture + Global-Coord Organic Grain ---
    kernel void v5ExtractOKLabMoments(
        texture2d<float, access::read>  inP3  [[texture(0)]],
        texture2d<float, access::write> outL  [[texture(1)]],
        texture2d<float, access::write> outM  [[texture(2)]],
        constant int2& dims                   [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= dims.x || int(gid.y) >= dims.y) return;
        float3 ok = p3ToOKLab(srgbEOTF(inP3.read(gid).rgb));
        float L = ok.x;
        outL.write(float4(L, 0.0f, 0.0f, 1.0f), gid);
        outM.write(float4(L, L * L, 0.0f, 1.0f), gid);
    }

    struct BoxParams { int radius; int tileW; int tileH; };
    kernel void v5BoxH_RG(
        texture2d<float, access::read>  src [[texture(0)]],
        texture2d<float, access::write> dst [[texture(1)]],
        constant BoxParams& p               [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.tileW || int(gid.y) >= p.tileH) return;
        int x = int(gid.x), y = int(gid.y), xm = p.tileW - 1, r = p.radius;
        float2 acc = float2(0.0f);
        for (int dx = -r; dx <= r; ++dx) {
            acc += src.read(uint2(clamp(x + dx, 0, xm), y)).rg;
        }
        dst.write(float4(acc / float(2 * r + 1), 0.0f, 1.0f), gid);
    }
    kernel void v5BoxV_RG(
        texture2d<float, access::read>  src [[texture(0)]],
        texture2d<float, access::write> dst [[texture(1)]],
        constant BoxParams& p               [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.tileW || int(gid.y) >= p.tileH) return;
        int x = int(gid.x), y = int(gid.y), ym = p.tileH - 1, r = p.radius;
        float2 acc = float2(0.0f);
        for (int dy = -r; dy <= r; ++dy) {
            acc += src.read(uint2(x, clamp(y + dy, 0, ym))).rg;
        }
        dst.write(float4(acc / float(2 * r + 1), 0.0f, 1.0f), gid);
    }

    kernel void v5GuidedAB_RG(
        texture2d<float, access::read>  moments [[texture(0)]],
        texture2d<float, access::write> outAB   [[texture(1)]],
        constant int2& dims                     [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= dims.x || int(gid.y) >= dims.y) return;
        float2 m = moments.read(gid).rg;
        float varI = max(m.y - m.x * m.x, 0.0f);
        float a = varI / (varI + 0.006f);
        float b = m.x - a * m.x;
        outAB.write(float4(a, b, 0.0f, 1.0f), gid);
    }

    struct FinishParams {
        int tileW; int tileH;
        int tileX0; int tileY0;
        int gradStride;
        int isMono;
        float microAmount;
        float grainAmount;
        float fineAcutance;
        int fineRadius;
        float noiseFloorL;
        float greenCastFix;
        float nightShiftA;
        float nightShiftB;
        float nightHiA;
        float nightHiB;
        float shadowChromaGuard;
        float shadowFloorHi;
        float chromaSmoothAmt;
    };
    kernel void v5MicrotextureAndGrainFinish(
        texture2d<float, access::read>  inP3   [[texture(0)]],
        texture2d<float, access::read>  inL    [[texture(1)]],
        texture2d<float, access::read>  meanAB [[texture(2)]],
        texture2d<float, access::write> outP3  [[texture(3)]],
        constant FinishParams& p               [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.tileW || int(gid.y) >= p.tileH) return;
        float3 dispIn = inP3.read(gid).rgb;
        float3 ok = p3ToOKLab(srgbEOTF(dispIn));
        float L = ok.x;
        float a = ok.y;
        float b = ok.z;
        int x = int(gid.x), y = int(gid.y);
        int xm = p.tileW - 1, ym = p.tileH - 1;

        // Node F: Bounded scene-aware secondary grading & noise-gated chroma cleanup in OKLab (V5.3)
        if (p.isMono == 0) {
            // F1: Green-cast contamination correction for severely negative DNG tint
            if (p.greenCastFix > 1e-5f) {
                float gcW = smoothstep(0.03f, 0.14f, L) * (1.0f - smoothstep(0.55f, 0.85f, L));
                a += p.greenCastFix * gcW;
            }
            // F2: Bounded illuminant/night ambient depth boost (AFTER HOURS petrol-cyan, BLUE HOUR cobalt, legacy 800T)
            if (abs(p.nightShiftA) + abs(p.nightShiftB) + abs(p.nightHiA) + abs(p.nightHiB) > 1e-6f) {
                float Ccur = sqrt(a * a + b * b + 1e-10f);
                float Hcur = fmod(atan2(b, a) * 57.2957795f + 360.0f, 360.0f);
                float dhSkin = abs(fmod(Hcur - 49.0f + 180.0f, 360.0f) - 180.0f);
                float skinG = exp(-0.5f * (dhSkin / 16.0f) * (dhSkin / 16.0f))
                    * smoothstep(0.015f, 0.035f, Ccur)
                    * (1.0f - smoothstep(0.115f, 0.165f, Ccur))
                    * smoothstep(0.18f, 0.30f, L);
                float wSh = (1.0f - smoothstep(0.22f, 0.62f, L)) * smoothstep(0.03f, 0.12f, L) * (1.0f - 0.90f * skinG);
                float wHi = smoothstep(0.54f, 0.86f, L) * (1.0f - smoothstep(0.93f, 0.99f, L));
                a += p.nightShiftA * wSh + p.nightHiA * wHi;
                b += p.nightShiftB * wSh + p.nightHiB * wHi;
            }
            // F3: High-ISO chroma-only smoothing in noisy night shadows (preserves OKLab L sharpness 100%!)
            if (p.chromaSmoothAmt > 1e-4f) {
                float smW = p.chromaSmoothAmt * (1.0f - smoothstep(0.24f, 0.50f, L));
                if (smW > 1e-4f) {
                    float sumA = 0.0f, sumB = 0.0f;
                    for (int dy = -2; dy <= 2; ++dy) {
                        int sy = clamp(y + dy, 0, ym);
                        for (int dx = -2; dx <= 2; ++dx) {
                            int sx = clamp(x + dx, 0, xm);
                            float3 nOk = p3ToOKLab(srgbEOTF(inP3.read(uint2(sx, sy)).rgb));
                            sumA += nOk.y;
                            sumB += nOk.z;
                        }
                    }
                    float avgA = sumA * 0.04f;
                    float avgB = sumB * 0.04f;
                    a += smW * (avgA - a);
                    b += smW * (avgB - b);
                }
            }
            // F4: High-ISO near-black shadow floor chroma guard (preserves twilight blue skies & water!)
            if (p.shadowChromaGuard > 1e-4f) {
                float shNoiseZone = 1.0f - smoothstep(0.025f, max(0.08f, p.shadowFloorHi), L);
                float chromaKeep = 1.0f - 0.60f * p.shadowChromaGuard * shNoiseZone;
                a *= chromaKeep;
                b *= chromaKeep;
            }
        }

        if (p.microAmount > 1e-5f || p.fineAcutance > 1e-5f) {
            int d = p.gradStride;
            float gx = abs(inL.read(uint2(min(xm, x + d), y)).r - inL.read(uint2(max(0, x - d), y)).r) * 0.5f;
            float gy = abs(inL.read(uint2(x, min(ym, y + d))).r - inL.read(uint2(x, max(0, y - d))).r) * 0.5f;
            float gEdge = sqrt(gx * gx + gy * gy);
            float Lenv = clamp((L - 0.08f) / 0.16f, 0.0f, 1.0f) * clamp((0.92f - L) / 0.14f, 0.0f, 1.0f);

            float deltaTotal = 0.0f;
            if (p.microAmount > 1e-5f) {
                float2 ab = meanAB.read(gid).rg;
                float Lbase = ab.x * L + ab.y;
                float edgeDamp = 1.0f / (1.0f + (gEdge / 0.042f) * (gEdge / 0.042f));
                float detail = 0.030f * tanh((L - Lbase) / 0.030f);
                deltaTotal += p.microAmount * detail * edgeDamp * Lenv;
            }

            // V5.2 conservative edge-aware OKLab L acutance (noise-gated, halo-suppressed, skin-protected)
            if (p.fineAcutance > 1e-5f) {
                int rf = clamp(p.fineRadius, 1, 2);
                float sumL = 0.0f, sumL2 = 0.0f, wSum = 0.0f;
                for (int dy = -rf; dy <= rf; ++dy) {
                    int sy = clamp(y + dy, 0, ym);
                    for (int dx = -rf; dx <= rf; ++dx) {
                        int sx = clamp(x + dx, 0, xm);
                        float w = exp(-0.5f * float(dx * dx + dy * dy) / max(0.65f, float(rf) * 0.85f));
                        float lv = inL.read(uint2(sx, sy)).r;
                        sumL += w * lv;
                        sumL2 += w * lv * lv;
                        wSum += w;
                    }
                }
                float meanF = sumL / max(wSum, 1e-5f);
                float varF = max(sumL2 / max(wSum, 1e-5f) - meanF * meanF, 0.0f);
                float stdF = sqrt(varF);
                float flatGate = smoothstep(p.noiseFloorL, 2.5f * p.noiseFloorL, stdF);
                float haloSuppress = 1.0f / (1.0f + pow(gEdge / 0.035f, 2.5f));

                float skinSuppress = 1.0f;
                if (p.isMono == 0) {
                    float C = sqrt(a * a + b * b + 1e-10f);
                    float Hdeg = fmod(atan2(b, a) * 57.2957795f + 360.0f, 360.0f);
                    float dh = abs(fmod(Hdeg - 49.0f + 180.0f, 360.0f) - 180.0f);
                    float skinW = exp(-0.5f * (dh / 17.0f) * (dh / 17.0f))
                        * clamp((C - 0.015f) / 0.020f, 0.0f, 1.0f)
                        * clamp((0.170f - C) / 0.050f, 0.0f, 1.0f)
                        * clamp((L - 0.16f) / 0.12f, 0.0f, 1.0f);
                    skinSuppress = 1.0f - 0.65f * skinW;
                }

                float fineDetail = 0.020f * tanh((L - meanF) / 0.020f);
                deltaTotal += p.fineAcutance * fineDetail * flatGate * haloSuppress * skinSuppress * Lenv;
            }
            L = clamp(L + deltaTotal, 0.0f, 1.0f);
        }

        if (p.grainAmount > 1e-5f) {
            uint gx = uint(p.tileX0 + int(gid.x));
            uint gy = uint(p.tileY0 + int(gid.y));
            float g = pcgHash(gx, gy, 1013904223u) + pcgHash(gx, gy, 1664525u) - 1.0f;
            float gEnv = clamp(L / 0.12f, 0.0f, 1.0f) * clamp((1.0f - L) / 0.18f, 0.0f, 1.0f);
            L = clamp(L + p.grainAmount * g * gEnv, 0.0f, 1.0f);
        }

        float3 p3Out;
        if (p.isMono != 0) {
            float o = srgbOETF1(L * L * L);
            p3Out = float3(o);
        } else {
            p3Out = srgbOETF(softGamutContainP3(okLabToP3(float3(L, a, b))));
        }
        outP3.write(float4(p3Out, 1.0f), gid);
    }

    // --- Live Viewfinder Single-Pass Async Kernel (Zero-Copy 420f or BGRA -> 33^3 Display P3 LUT) ---
    struct VFParams {
        int outW; int outH;
        int rotateRight;   // 1 if source CVPixelBuffer is landscape and needs 90deg CW rotation
        float cropFactor;  // >= 1.0 software center crop
        float exposureGain;// exp2(userEV - bias) applied cleanly in linear P3
        int isBiPlanarYUV; // 1 for 420f, 0 for 32BGRA
        float scaleX;      // aspect-fill UV scale X
        float scaleY;      // aspect-fill UV scale Y
    };
    kernel void v5ViewfinderP3LUT(
        texture2d<float, access::sample> texY      [[texture(0)]],
        texture2d<float, access::sample> texCbCr   [[texture(1)]],
        texture3d<float, access::read>   vfLut33   [[texture(2)]],
        texture2d<float, access::write>  outTex    [[texture(3)]],
        constant VFParams& p                       [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.outW || int(gid.y) >= p.outH) return;
        // Aspect-fill + software center crop normalized UV in [0, 1]
        float2 uv = (float2(gid) + 0.5f) / float2(float(p.outW), float(p.outH));
        float invCrop = 1.0f / max(1.0f, p.cropFactor);
        uv = (uv - 0.5f) * float2(p.scaleX * invCrop, p.scaleY * invCrop) + 0.5f;

        // Map portrait UV -> source texture UV (if sensor frame is landscape, rotate 90 deg CW)
        float2 srcUV = (p.rotateRight != 0) ? float2(uv.y, 1.0f - uv.x) : uv;
        constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);

        float3 rgb;
        if (p.isBiPlanarYUV != 0) {
            float y = texY.sample(s, srcUV).r;
            float2 cbcr = texCbCr.sample(s, srcUV).rg - float2(0.5f);
            float r = y + 1.5748f * cbcr.y;
            float g = y - 0.187324f * cbcr.x - 0.468124f * cbcr.y;
            float b = y + 1.8556f * cbcr.x;
            rgb = clamp(float3(r, g, b), float3(0.0f), float3(1.0f));
        } else {
            rgb = clamp(texY.sample(s, srcUV).rgb, float3(0.0f), float3(1.0f));
        }

        // Apply user exposure adjustment in linear Display P3 (cleanly bounded, zero black lift!)
        if (abs(p.exposureGain - 1.0f) > 1e-3f) {
            float3 lin = srgbEOTF(rgb) * p.exposureGain;
            // Soft highlight rolloff for positive viewfinder EV so preview never hard-clips harshly
            lin = lin / (1.0f + max(lin - 0.85f, float3(0.0f)) * 0.45f);
            rgb = srgbOETF(clamp(lin, float3(0.0f), float3(1.0f)));
        }

        float3 graded = clamp(sampleTetrahedral3D(vfLut33, rgb, 33), float3(0.0f), float3(1.0f));
        outTex.write(float4(graded, 1.0f), gid);
    }

    // --- Simple CIImage Display-P3 -> 33^3 Viewfinder LUT Kernel (for video recording / snapshot) ---
    kernel void v5ViewfinderRGBA(
        texture2d<float, access::read>  inTex   [[texture(0)]],
        texture3d<float, access::read>  vfLut33 [[texture(1)]],
        texture2d<float, access::write> outTex  [[texture(2)]],
        constant float& exposureGain            [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;
        float3 rgb = clamp(inTex.read(gid).rgb, float3(0.0f), float3(1.0f));
        if (abs(exposureGain - 1.0f) > 1e-3f) {
            float3 lin = srgbEOTF(rgb) * exposureGain;
            lin = lin / (1.0f + max(lin - 0.85f, float3(0.0f)) * 0.45f);
            rgb = srgbOETF(clamp(lin, float3(0.0f), float3(1.0f)));
        }
        float3 graded = clamp(sampleTetrahedral3D(vfLut33, rgb, 33), float3(0.0f), float3(1.0f));
        outTex.write(float4(graded, 1.0f), gid);
    }
    """

    // MARK: - Metal Runtime & Pooled 2D Tile Resources

    private final class MetalRuntime {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let ciRec2020: CIContext
        let ciDisplayP3: CIContext
        let cvCache: CVMetalTextureCache?

        let pExpose: MTLComputePipelineState
        let pRLGaussH: MTLComputePipelineState
        let pRLGaussV: MTLComputePipelineState
        let pRLRatio: MTLComputePipelineState
        let pRLUpdateU: MTLComputePipelineState
        let pStage45: MTLComputePipelineState
        let pExtractOKL: MTLComputePipelineState
        let pBoxH: MTLComputePipelineState
        let pBoxV: MTLComputePipelineState
        let pGuidedAB: MTLComputePipelineState
        let pFinish: MTLComputePipelineState
        let pViewfinder: MTLComputePipelineState
        let pViewfinderRGBA: MTLComputePipelineState

        private let lutLock = NSLock()
        private var stillLUTs: [String: (tex: MTLTexture, sha256: String)] = [:]
        private var vfLUTs: [String: (tex: MTLTexture, sha256: String)] = [:]
        private var fbLUTs: [String: (tex: MTLTexture, sha256: String)] = [:]

        // Reusable 2D tile texture pool (allocated once up to max tile dim, reused across all tiles!)
        private let poolLock = NSLock()
        private var poolW: Int = 0
        private var poolH: Int = 0
        private var tInRGBA: MTLTexture?
        private var tWorkRGBA: MTLTexture?
        private var tOrigY: MTLTexture?
        private var tRLU: MTLTexture?
        private var tRLTmpA: MTLTexture?
        private var tRLTmpB: MTLTexture?
        private var tMomentsA: MTLTexture?
        private var tMomentsB: MTLTexture?

        // Bounded in-flight semaphore for 60fps async viewfinder (max 3 frames in flight, ZERO waitUntilCompleted!)
        let vfInFlight = DispatchSemaphore(value: 3)

        // Optional external LUT search directory (for macOS CLI parity tests outside an app bundle)
        static var externalLUTSearchDir: URL? = nil

        init?() {
            guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else {
                PhotoEngineV5.failRender("Metal device or command queue unavailable")
                return nil
            }
            let lib: MTLLibrary
            do {
                lib = try dev.makeLibrary(source: PhotoEngineV5.metalSource, options: nil)
            } catch {
                PhotoEngineV5.failRender("Metal shader compile failed: \(error.localizedDescription)")
                return nil
            }
            func makePipe(_ name: String) -> MTLComputePipelineState? {
                guard let fn = lib.makeFunction(name: name) else { return nil }
                return try? dev.makeComputePipelineState(function: fn)
            }
            guard let p1 = makePipe("v5ExposeAndExtractLuma"),
                  let p2 = makePipe("v5RLGaussH"),
                  let p3 = makePipe("v5RLGaussV"),
                  let p4 = makePipe("v5RLRatio"),
                  let p5 = makePipe("v5RLUpdateU"),
                  let p6 = makePipe("v5LocalDRHalationAndLookLUT"),
                  let p7 = makePipe("v5ExtractOKLabMoments"),
                  let p8 = makePipe("v5BoxH_RG"),
                  let p9 = makePipe("v5BoxV_RG"),
                  let p10 = makePipe("v5GuidedAB_RG"),
                  let p11 = makePipe("v5MicrotextureAndGrainFinish"),
                  let p12 = makePipe("v5ViewfinderP3LUT"),
                  let p13 = makePipe("v5ViewfinderRGBA") else {
                PhotoEngineV5.failRender("Failed to initialize V5 Metal compute pipelines")
                return nil
            }
            self.device = dev
            self.queue = q
            self.pExpose = p1; self.pRLGaussH = p2; self.pRLGaussV = p3
            self.pRLRatio = p4; self.pRLUpdateU = p5; self.pStage45 = p6
            self.pExtractOKL = p7; self.pBoxH = p8; self.pBoxV = p9
            self.pGuidedAB = p10; self.pFinish = p11; self.pViewfinder = p12; self.pViewfinderRGBA = p13

            self.ciRec2020 = CIContext(mtlDevice: dev, options: [
                .workingFormat: CIFormat.RGBAh,
                .workingColorSpace: PhotoEngineV5.workingRec2020,
                .cacheIntermediates: false,
            ])
            self.ciDisplayP3 = CIContext(mtlDevice: dev, options: [
                .workingFormat: CIFormat.RGBA8,
                .workingColorSpace: PhotoEngineV5.outputDisplayP3,
                .cacheIntermediates: false,
            ])
            var cache: CVMetalTextureCache?
            CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, dev, nil, &cache)
            self.cvCache = cache
        }

        private func locateLUT(_ fileName: String) -> URL? {
            if let ext = Self.externalLUTSearchDir {
                let candidate = ext.appendingPathComponent("\(fileName).rgba16f")
                if FileManager.default.fileExists(atPath: candidate.path) { return candidate }
            }
            if let u = Bundle.main.url(forResource: fileName, withExtension: "rgba16f", subdirectory: "LUTs") {
                return u
            }
            return Bundle.main.url(forResource: fileName, withExtension: "rgba16f")
        }

        private func upload3DLUT(url: URL, dim: Int) -> (tex: MTLTexture, sha256: String)? {
            guard let data = try? Data(contentsOf: url) else {
                PhotoEngineV5.failRender("Missing V5 LUT binary: \(url.lastPathComponent)")
                return nil
            }
            let expected = dim * dim * dim * 8
            guard data.count == expected else {
                PhotoEngineV5.failRender("Corrupt V5 LUT \(url.lastPathComponent): \(data.count) != \(expected)")
                return nil
            }
            let digest = SHA256.hash(data: data)
            let sha = digest.map { String(format: "%02x", $0) }.joined()

            let desc = MTLTextureDescriptor()
            desc.textureType = .type3D
            desc.pixelFormat = .rgba16Float
            desc.width = dim; desc.height = dim; desc.depth = dim
            desc.usage = [.shaderRead]
            desc.storageMode = .shared
            guard let tex = device.makeTexture(descriptor: desc) else { return nil }
            data.withUnsafeBytes { ptr in
                tex.replace(region: MTLRegionMake3D(0, 0, 0, dim, dim, dim),
                            mipmapLevel: 0, slice: 0,
                            withBytes: ptr.baseAddress!,
                            bytesPerRow: dim * 8,
                            bytesPerImage: dim * dim * 8)
            }
            return (tex, sha)
        }

        func stillLUT(for look: LookID) -> (tex: MTLTexture, sha256: String)? {
            let name = look.stillLUTFileName
            if let cached = lutLock.withLock({ stillLUTs[name] }) { return cached }
            guard let url = locateLUT(name),
                  let loaded = upload3DLUT(url: url, dim: 65) else { return nil }
            lutLock.withLock { stillLUTs[name] = loaded }
            return loaded
        }

        func viewfinderLUT(for look: LookID) -> (tex: MTLTexture, sha256: String)? {
            let name = look.viewfinderLUTFileName
            if let cached = lutLock.withLock({ vfLUTs[name] }) { return cached }
            guard let url = locateLUT(name),
                  let loaded = upload3DLUT(url: url, dim: 33) else { return nil }
            lutLock.withLock { vfLUTs[name] = loaded }
            return loaded
        }

        func fallbackLUT(for look: LookID) -> (tex: MTLTexture, sha256: String)? {
            let name = look.fallbackLUTFileName
            if let cached = lutLock.withLock({ fbLUTs[name] }) { return cached }
            guard let url = locateLUT(name),
                  let loaded = upload3DLUT(url: url, dim: 33) else { return nil }
            lutLock.withLock { fbLUTs[name] = loaded }
            return loaded
        }

        func uploadRG16F(_ a: [Float], _ b: [Float], width w: Int, height h: Int) -> MTLTexture? {
            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg16Float, width: w, height: h, mipmapped: false)
            desc.usage = [.shaderRead]
            desc.storageMode = .shared
            guard let tex = device.makeTexture(descriptor: desc) else { return nil }
            var buf = [Float16](repeating: 0, count: w * h * 2)
            for i in 0..<(w * h) {
                buf[i * 2] = Float16(a[i])
                buf[i * 2 + 1] = Float16(b[i])
            }
            buf.withUnsafeBytes { ptr in
                tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0,
                            withBytes: ptr.baseAddress!, bytesPerRow: w * 4)
            }
            return tex
        }

        func uploadR16F(_ a: [Float], width w: Int, height h: Int) -> MTLTexture? {
            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float, width: w, height: h, mipmapped: false)
            desc.usage = [.shaderRead]
            desc.storageMode = .shared
            guard let tex = device.makeTexture(descriptor: desc) else { return nil }
            var buf = [Float16](repeating: 0, count: w * h)
            for i in 0..<(w * h) { buf[i] = Float16(a[i]) }
            buf.withUnsafeBytes { ptr in
                tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0,
                            withBytes: ptr.baseAddress!, bytesPerRow: w * 2)
            }
            return tex
        }

        struct TilePool {
            let inRGBA: MTLTexture
            let workRGBA: MTLTexture
            let origY: MTLTexture
            let rlU: MTLTexture
            let rlTmpA: MTLTexture
            let rlTmpB: MTLTexture
            let momentsA: MTLTexture
            let momentsB: MTLTexture
            let estimatedMB: Double
        }

        /// Acquire reusable tile texture pool sized for `[w, h]` (grows only if needed; stays <= 46 MB at 48MP!).
        func acquireTilePool(width w: Int, height h: Int) -> TilePool? {
            poolLock.lock()
            defer { poolLock.unlock() }
            if poolW < w || poolH < h || tInRGBA == nil {
                let tw = max(poolW, w), th = max(poolH, h)
                func mk(_ fmt: MTLPixelFormat, rt: Bool = false) -> MTLTexture? {
                    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: tw, height: th, mipmapped: false)
                    d.usage = rt ? [.shaderRead, .shaderWrite, .renderTarget] : [.shaderRead, .shaderWrite]
                    d.storageMode = .private
                    return device.makeTexture(descriptor: d)
                }
                guard let a = mk(.rgba16Float, rt: true),
                      let b = mk(.rgba16Float, rt: false),
                      let c = mk(.r16Float),
                      let d = mk(.r16Float),
                      let e = mk(.r16Float),
                      let f = mk(.r16Float),
                      let g = mk(.rg16Float),
                      let k = mk(.rg16Float) else { return nil }
                poolW = tw; poolH = th
                tInRGBA = a; tWorkRGBA = b; tOrigY = c; tRLU = d
                tRLTmpA = e; tRLTmpB = f; tMomentsA = g; tMomentsB = k
            }
            let px = Double(poolW * poolH)
            let bytes = px * (8 + 8 + 2 + 2 + 2 + 2 + 4 + 4) // 32 bytes/px across pooled intermediates
            return TilePool(inRGBA: tInRGBA!, workRGBA: tWorkRGBA!, origY: tOrigY!, rlU: tRLU!,
                            rlTmpA: tRLTmpA!, rlTmpB: tRLTmpB!, momentsA: tMomentsA!, momentsB: tMomentsB!,
                            estimatedMB: bytes / 1_048_576.0)
        }

        func releaseTilePool() {
            poolLock.withLock {
                poolW = 0; poolH = 0
                tInRGBA = nil; tWorkRGBA = nil; tOrigY = nil; tRLU = nil
                tRLTmpA = nil; tRLTmpB = nil; tMomentsA = nil; tMomentsB = nil
            }
        }
    }

    private static let runtime: MetalRuntime? = MetalRuntime()

    /// Allows offline macOS parity tests to point PhotoEngineV5 at a local LUT folder.
    static func setExternalLUTDirectory(_ url: URL?) {
        MetalRuntime.externalLUTSearchDir = url
    }

    /// Pre-compile Metal shaders and load default 65^3 + 33^3 LUTs on background launch.
    static func warm() {
        DispatchQueue.global(qos: .utility).async {
            guard let rt = runtime else { return }
            let def = LookID.defaultLook
            _ = rt.stillLUT(for: def)
            _ = rt.viewfinderLUT(for: def)
            log.info("PhotoEngineV5 warmed (\(def.name, privacy: .public) 65^3 + 33^3 ready)")
        }
    }

    static func purgeMemory() {
        clearCaches()
        runtime?.releaseTilePool()
    }

    // MARK: - Receptive-Field Derived Tile Geometry

    static func microRadiusAndStride(fullWidth: Int, fullHeight: Int) -> (radius: Int, stride: Int) {
        let m = Double(min(fullWidth, fullHeight))
        let r = max(3, Int((m * 0.0045).rounded()))
        let d = max(1, Int((m / 1200.0).rounded()))
        return (r, d)
    }

    static func requiredTileOverlap(fullWidth: Int, fullHeight: Int, isProRAW: Bool) -> Int {
        let rlIters = isProRAW ? 4 : 5
        let rlSupport = rlIters * 4 + 2
        let (rM, dM) = microRadiusAndStride(fullWidth: fullWidth, fullHeight: fullHeight)
        return rlSupport + 2 * rM + dM + 4
    }

    // MARK: - Core 2D Tile Compute Dispatcher (Shared by Still Image & Native 48MP Tiled Export!)

    private struct ExposeParamsCPU { var gain: Float; var warmth: Float; var tileW: Int32; var tileH: Int32 }
    private struct GaussParamsCPU { var w0: Float; var w1: Float; var w2: Float; var tileW: Int32; var tileH: Int32 }
    private struct Stage45ParamsCPU {
        var tileW: Int32; var tileH: Int32
        var fullW: Int32; var fullH: Int32
        var tileX0: Int32; var tileY0: Int32
        var rlEnabled: Int32
        var rlTau: Float; var rlClampFrac: Float
        var kappaHi: Float; var kappaSh: Float; var medBaseLog2: Float; var betaHi: Float
        var hiKnee: Float; var shKnee: Float; var shScale: Float; var shBeta: Float
        var specLiftEV: Float
        var hasHalation: Int32; var isMono: Int32
        var userSat: Float; var userContrast: Float
    }
    private struct BoxParamsCPU { var radius: Int32; var tileW: Int32; var tileH: Int32 }
    private struct FinishParamsCPU {
        var tileW: Int32; var tileH: Int32
        var tileX0: Int32; var tileY0: Int32
        var gradStride: Int32; var isMono: Int32
        var microAmount: Float; var grainAmount: Float
        var fineAcutance: Float; var fineRadius: Int32; var noiseFloorL: Float
        var greenCastFix: Float
        var nightShiftA: Float; var nightShiftB: Float; var nightHiA: Float; var nightHiB: Float
        var shadowChromaGuard: Float; var shadowFloorHi: Float; var chromaSmoothAmt: Float
    }

    private static func dispatch(_ enc: MTLComputeCommandEncoder, _ pipe: MTLComputePipelineState, _ w: Int, _ h: Int) {
        enc.setComputePipelineState(pipe)
        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(width: w, height: h, depth: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
    }

    /// Clean, zero-aliasing tile encoder using explicit Swift texture ping-pong for RL iterations.
    private static func encodeTilePipelineClean(
        rt: MetalRuntime,
        cb: MTLCommandBuffer,
        pool: MetalRuntime.TilePool,
        tileW: Int, tileH: Int,
        fullW: Int, fullH: Int,
        tileX0: Int, tileY0: Int,
        look: LookID,
        lutTex: MTLTexture,
        gfTex: MTLTexture,
        specTex: MTLTexture?,
        halTex: MTLTexture?,
        analysis: SceneAnalysis,
        userEV: Float,
        warmth: Float,
        saturation: Float,
        contrast: Float,
        userHighlights: Float,
        userShadows: Float,
        detailMode: DetailStageMode,
        enableMicro: Bool,
        enableGrain: Bool
    ) {
        let isFinal = analysis.isFinalPipeline
        let runRL = (detailMode == .calibratedRL || detailMode == .legacyV5RL)
        let nativeMP = Double(analysis.nativeWidth * analysis.nativeHeight) / 1_000_000.0
        let rlSigma: Float = analysis.isProRAW ? (nativeMP <= 16.0 ? 0.72 : 0.85) : 0.85
        let rlIters: Int = (detailMode == .calibratedRL) ? 3 : (analysis.isProRAW ? 4 : 5)
        let baseTau: Float = (detailMode == .calibratedRL) ? 0.010 : (analysis.isProRAW ? (nativeMP <= 16.0 ? 0.014 : 0.016) : 0.018)
        let rlTau: Float = baseTau * sqrt(max(analysis.iso, 100.0) / 100.0)
        let rlClamp: Float = (detailMode == .calibratedRL) ? 0.20 : (analysis.isProRAW ? 0.28 : 0.32)

        let (rMicro, dMicro) = microRadiusAndStride(fullWidth: fullW, fullHeight: fullH)
        let kappaHi = max(0.0, min(isFinal ? 0.90 : 1.35, analysis.hiCompressKappa - 0.45 * userHighlights))
        let kappaSh = max(-0.35, min(isFinal ? 0.85 : 1.20, analysis.shLiftKappa + 0.55 * userShadows))
        var dims = SIMD2<Int32>(Int32(tileW), Int32(tileH))

        guard let enc = cb.makeComputeCommandEncoder() else { return }

        // V5.3 Open-midtone night development boost for weakly lit twilight/night scenes
        // (protects bright neon/lamps via p99Exp gate; 0.0 for historical V5/V5.2 looks)
        var nightBoostEV: Float = 0.0
        if isFinal && look.isReferenceSuite && analysis.nightWeight > 0.15 {
            let p99Exp = analysis.p99 * exp2(analysis.autoEV)
            let lowPeakGate = smoothstep(0.65, 0.18, p99Exp)
            let lookNightGain: Float = (look == .blueHour) ? 0.55 : (look == .afterHours ? 0.45 : 0.30)
            nightBoostEV = lookNightGain * analysis.nightWeight * lowPeakGate
        }

        // 1. Expose & extract positive Rec.2020 Y
        var ep = ExposeParamsCPU(gain: exp2(analysis.autoEV + nightBoostEV + userEV), warmth: warmth, tileW: Int32(tileW), tileH: Int32(tileH))
        enc.setTexture(pool.inRGBA, index: 0)
        enc.setTexture(pool.workRGBA, index: 1)
        enc.setTexture(pool.origY, index: 2)
        enc.setTexture(pool.rlU, index: 3)
        enc.setBytes(&ep, length: MemoryLayout<ExposeParamsCPU>.stride, index: 0)
        dispatch(enc, rt.pExpose, tileW, tileH)

        // 2. Stage 3A: Richardson-Lucy (OFF by default in V5 Final; kept only for calibrated/legacy RL!)
        var curU: MTLTexture = pool.rlU
        var nextU: MTLTexture = pool.momentsA
        if runRL {
            let g0: Float = 1.0
            let g1: Float = exp(-0.5 / (rlSigma * rlSigma))
            let g2: Float = exp(-2.0 / (rlSigma * rlSigma))
            let invSum = 1.0 / (g0 + 2.0 * g1 + 2.0 * g2)
            var gp = GaussParamsCPU(w0: g0 * invSum, w1: g1 * invSum, w2: g2 * invSum, tileW: Int32(tileW), tileH: Int32(tileH))

            for _ in 0..<rlIters {
                enc.setTexture(curU, index: 0); enc.setTexture(pool.rlTmpA, index: 1)
                enc.setBytes(&gp, length: MemoryLayout<GaussParamsCPU>.stride, index: 0)
                dispatch(enc, rt.pRLGaussH, tileW, tileH)

                enc.setTexture(pool.rlTmpA, index: 0); enc.setTexture(pool.rlTmpB, index: 1)
                enc.setBytes(&gp, length: MemoryLayout<GaussParamsCPU>.stride, index: 0)
                dispatch(enc, rt.pRLGaussV, tileW, tileH)

                enc.setTexture(pool.origY, index: 0); enc.setTexture(pool.rlTmpB, index: 1); enc.setTexture(pool.rlTmpA, index: 2)
                enc.setBytes(&dims, length: MemoryLayout<SIMD2<Int32>>.stride, index: 0)
                dispatch(enc, rt.pRLRatio, tileW, tileH)

                enc.setTexture(pool.rlTmpA, index: 0); enc.setTexture(pool.rlTmpB, index: 1)
                enc.setBytes(&gp, length: MemoryLayout<GaussParamsCPU>.stride, index: 0)
                dispatch(enc, rt.pRLGaussH, tileW, tileH)

                enc.setTexture(pool.rlTmpB, index: 0); enc.setTexture(pool.rlTmpA, index: 1)
                enc.setBytes(&gp, length: MemoryLayout<GaussParamsCPU>.stride, index: 0)
                dispatch(enc, rt.pRLGaussV, tileW, tileH)

                enc.setTexture(curU, index: 0); enc.setTexture(pool.rlTmpA, index: 1); enc.setTexture(nextU, index: 2)
                enc.setBytes(&dims, length: MemoryLayout<SIMD2<Int32>>.stride, index: 0)
                dispatch(enc, rt.pRLUpdateU, tileW, tileH)

                swap(&curU, &nextU)
            }
        }

        // 3. Stages 3A-Apply + 4A Local DR + 4B Scene-Linear Specular + 3C Halation + 5 65^3 Look LUT -> writes Display P3 sRGB-OETF into pool.inRGBA
        let specLift: Float = (isFinal && specTex != nil) ? look.specLiftEV : 0.0
        var s45 = Stage45ParamsCPU(
            tileW: Int32(tileW), tileH: Int32(tileH),
            fullW: Int32(fullW), fullH: Int32(fullH),
            tileX0: Int32(tileX0), tileY0: Int32(tileY0),
            rlEnabled: runRL ? 1 : 0,
            rlTau: rlTau, rlClampFrac: rlClamp,
            kappaHi: kappaHi, kappaSh: kappaSh, medBaseLog2: analysis.medBaseLog2 + nightBoostEV,
            betaHi: isFinal ? 0.80 : 0.85,
            hiKnee: isFinal ? 1.45 : 1.25,
            shKnee: isFinal ? -1.75 : -1.60,
            shScale: isFinal ? 0.16 : 0.16,
            shBeta: isFinal ? 0.65 : 0.70,
            specLiftEV: specLift,
            hasHalation: halTex != nil ? 1 : 0,
            isMono: look.isMono ? 1 : 0,
            userSat: saturation, userContrast: contrast
        )
        enc.setTexture(pool.workRGBA, index: 0)
        enc.setTexture(pool.origY, index: 1)
        enc.setTexture(curU, index: 2)
        enc.setTexture(gfTex, index: 3)
        enc.setTexture(halTex ?? gfTex, index: 4)
        enc.setTexture(lutTex, index: 5)
        enc.setTexture(pool.inRGBA, index: 6)
        enc.setTexture(specTex ?? gfTex, index: 7)
        enc.setBytes(&s45, length: MemoryLayout<Stage45ParamsCPU>.stride, index: 0)
        dispatch(enc, rt.pStage45, tileW, tileH)

        // 4. Node F (Scene-Aware Secondary Grading) + Stage 6 (Noise-Gated Multiscale OKLab L Acutance + Grain) -> writes pool.workRGBA
        let detailScale: Float = isFinal ? analysis.detailNoiseScale : 1.0
        let microAmt: Float = (enableMicro && detailMode != .none) ? (look.microAmount * (isFinal ? (0.45 + 0.55 * detailScale) : 1.0)) : 0.0
        let fineAmt: Float = (enableMicro && isFinal && detailMode == .conservativeAcutance) ? (look.fineAcutanceAmount * detailScale) : 0.0
        let grainAmt: Float = enableGrain ? (look.grainAmount * detailScale) : 0.0

        if microAmt > 1e-5 || fineAmt > 1e-5 {
            enc.setTexture(pool.inRGBA, index: 0)
            enc.setTexture(pool.origY, index: 1)
            enc.setTexture(pool.momentsA, index: 2)
            enc.setBytes(&dims, length: MemoryLayout<SIMD2<Int32>>.stride, index: 0)
            dispatch(enc, rt.pExtractOKL, tileW, tileH)

            if microAmt > 1e-5 {
                var bp = BoxParamsCPU(radius: Int32(rMicro), tileW: Int32(tileW), tileH: Int32(tileH))
                enc.setTexture(pool.momentsA, index: 0); enc.setTexture(pool.momentsB, index: 1)
                enc.setBytes(&bp, length: MemoryLayout<BoxParamsCPU>.stride, index: 0)
                dispatch(enc, rt.pBoxH, tileW, tileH)

                enc.setTexture(pool.momentsB, index: 0); enc.setTexture(pool.momentsA, index: 1)
                enc.setBytes(&bp, length: MemoryLayout<BoxParamsCPU>.stride, index: 0)
                dispatch(enc, rt.pBoxV, tileW, tileH)

                enc.setTexture(pool.momentsA, index: 0); enc.setTexture(pool.momentsB, index: 1)
                enc.setBytes(&dims, length: MemoryLayout<SIMD2<Int32>>.stride, index: 0)
                dispatch(enc, rt.pGuidedAB, tileW, tileH)

                enc.setTexture(pool.momentsB, index: 0); enc.setTexture(pool.momentsA, index: 1)
                enc.setBytes(&bp, length: MemoryLayout<BoxParamsCPU>.stride, index: 0)
                dispatch(enc, rt.pBoxH, tileW, tileH)

                enc.setTexture(pool.momentsA, index: 0); enc.setTexture(pool.momentsB, index: 1)
                enc.setBytes(&bp, length: MemoryLayout<BoxParamsCPU>.stride, index: 0)
                dispatch(enc, rt.pBoxV, tileW, tileH)
            }
        }

        let fineRad = Int32(max(1, min(2, Int((Double(min(fullW, fullH)) / 1800.0).rounded()))))
        let noiseFloorL = Float(0.0045 * sqrt(Double(max(analysis.iso, 100.0)) / 100.0))
        var nShA: Float = 0.0, nShB: Float = 0.0, nHiA: Float = 0.0, nHiB: Float = 0.0
        if isFinal {
            if look == .afterHours || look == .blueHour {
                let nightAmp = max(0.0, min(1.0, analysis.nightWeight * 0.85 + smoothstep(4600.0, 3200.0, analysis.neutralTemperature) * 0.50))
                if nightAmp > 0.05 {
                    if look == .afterHours {
                        nShA = -0.0085 * nightAmp; nShB = -0.0110 * nightAmp
                        nHiA = +0.0045 * nightAmp; nHiB = +0.0105 * nightAmp
                    } else {
                        nShA = -0.0010 * nightAmp; nShB = -0.0160 * nightAmp
                        nHiA = +0.0030 * nightAmp; nHiB = +0.0105 * nightAmp
                    }
                }
            } else if look == .c800t {
                let c800tExtra = max(0.0, (analysis.c800tTungstenW - 0.42) / 0.58)
                nShA = -0.0065 * c800tExtra; nShB = -0.0155 * c800tExtra
                nHiA = +0.0050 * c800tExtra; nHiB = +0.0110 * c800tExtra
            }
        }
        let chromaSmoothAmt: Float = (isFinal && look.isReferenceSuite && !look.isMono && analysis.noiseRisk > 0.45)
            ? (0.62 * smoothstep(0.45, 0.92, analysis.noiseRisk)) : 0.0
        let shadowFloorHi: Float = look.isReferenceSuite
            ? (0.12 + 0.04 * smoothstep(0.45, 0.90, analysis.noiseRisk)) : 0.16
        var fp = FinishParamsCPU(
            tileW: Int32(tileW), tileH: Int32(tileH),
            tileX0: Int32(tileX0), tileY0: Int32(tileY0),
            gradStride: Int32(dMicro), isMono: look.isMono ? 1 : 0,
            microAmount: microAmt, grainAmount: grainAmt,
            fineAcutance: fineAmt, fineRadius: fineRad, noiseFloorL: noiseFloorL,
            greenCastFix: isFinal ? analysis.greenCastFix : 0.0,
            nightShiftA: nShA, nightShiftB: nShB, nightHiA: nHiA, nightHiB: nHiB,
            shadowChromaGuard: isFinal ? analysis.shadowChromaGuard : 0.0,
            shadowFloorHi: shadowFloorHi,
            chromaSmoothAmt: chromaSmoothAmt
        )
        enc.setTexture(pool.inRGBA, index: 0)
        enc.setTexture(pool.origY, index: 1)
        enc.setTexture(pool.momentsB, index: 2)
        enc.setTexture(pool.workRGBA, index: 3)
        enc.setBytes(&fp, length: MemoryLayout<FinishParamsCPU>.stride, index: 0)
        dispatch(enc, rt.pFinish, tileW, tileH)
        enc.endEncoding()
    }

    // MARK: - Public Still Rendering API (URL -> Native Tiled JPEG, CGImage, or CIImage)

    /// Prepare global Stage 2/4A/4B analysis for a RAW file URL (cached by URL + crop + captureBias + userEV + mode).
    static func prepareGlobal(
        url: URL,
        captureBias: Double = 0.0,
        crop: Double = 1.0,
        userEV: Double = 0.0
    ) -> GlobalPreparedScene? {
        guard let rt = runtime else { return nil }
        let isFinal = isFinalMode
        let key = "\(url.path)|m=\(isFinal ? 1 : 0)|b=\(String(format: "%.3f", captureBias))|c=\(String(format: "%.3f", crop))|e=\(String(format: "%.3f", userEV))"
        if let cached = analysisLock.withLock({ preparedCache[key] }) { return cached }

        guard let dec = makeCleanDecoder(url: url, captureBias: captureBias, scaleFactor: 1.0) else { return nil }
        let longNat = max(dec.meta.nativeWidth, dec.meta.nativeHeight)
        let proxyScale = longNat > 512 ? Float(512.0 / Double(longNat)) : 1.0
        dec.filter.scaleFactor = proxyScale
        guard var img = dec.filter.outputImage else {
            failRender("CIRAWFilter returned nil proxy image for \(url.lastPathComponent)")
            return nil
        }
        if crop > 1.001 {
            let e = img.extent
            let cw = e.width / crop, ch = e.height / crop
            img = img.cropped(to: CGRect(x: e.midX - cw * 0.5, y: e.midY - ch * 0.5, width: cw, height: ch))
        }
        let ext = img.extent.integral
        let pw = Int(ext.width), ph = Int(ext.height)
        guard pw >= 8, ph >= 8 else { return nil }
        var rgba = [Float](repeating: 0, count: pw * ph * 4)
        rgba.withUnsafeMutableBytes { ptr in
            rt.ciRec2020.render(img, toBitmap: ptr.baseAddress!, rowBytes: pw * 16,
                                bounds: ext, format: .RGBAf, colorSpace: workingRec2020)
        }
        let ltmPriorEV: Float = (isFinal && dec.meta.isProRAW)
            ? measureProRAWLTMPriorEV(url: url, captureBias: captureBias, crop: crop, rt: rt)
            : 0.0
        let prepared = prepareGlobalFromProxy(
            rgbaFloat32: rgba, width: pw, height: ph,
            userEV: Float(userEV), meta: dec.meta,
            proRAWLTMPriorEV: ltmPriorEV, finalPipeline: isFinal
        )
        analysisLock.withLock {
            if preparedCache.count >= 24 { preparedCache.removeAll() }
            preparedCache[key] = prepared
        }
        return prepared
    }

    /// Render a RAW URL through the complete 2D-tiled V5 pipeline into a Display P3 `CGImage`
    /// (8-bit for JPEG/preview or 16-bit for 10-bit HEIF master!) at native (`maxSide == 0`) or bounded resolution.
    /// Peak Metal tile memory stays under ~50 MB even at full 48MP!
    static func renderStillCGImage(
        url: URL,
        look: LookID,
        captureBias: Double = 0.0,
        crop: Double = 1.0,
        maxSide: Int = 0,
        userEV: Double = 0.0,
        warmth: Double = 0.0,
        saturation: Double = 1.0,
        contrast: Double = 0.0,
        userHighlights: Double = 0.0,
        userShadows: Double = 0.0,
        detailMode: DetailStageMode? = nil,
        enableRL: Bool? = nil,
        enableMicro: Bool = true,
        enableGrain: Bool = true,
        bits16: Bool = false,
        tileSize: Int = 1024
    ) -> (cgImage: CGImage, telemetry: RenderTelemetry)? {
        let tStart = ProcessInfo.processInfo.systemUptime
        guard let rt = runtime,
              let lutEntry = rt.stillLUT(for: look),
              let prepared = prepareGlobal(url: url, captureBias: captureBias, crop: crop, userEV: userEV) else {
            return nil
        }

        let resolvedDetail: DetailStageMode
        if let dm = detailMode {
            resolvedDetail = dm
        } else if let rl = enableRL {
            resolvedDetail = rl ? (prepared.analysis.isFinalPipeline ? .calibratedRL : .legacyV5RL)
                                : (prepared.analysis.isFinalPipeline ? .conservativeAcutance : .none)
        } else {
            resolvedDetail = defaultDetailMode
        }

        // Open clean full/target-resolution decoder
        let natMax = max(prepared.analysis.nativeWidth, prepared.analysis.nativeHeight)
        let targetScale: Float = (maxSide > 0 && natMax > maxSide)
            ? Float(min(1.0, (Double(maxSide) * max(1.0, crop)) / Double(natMax)))
            : 1.0
        guard let dec = makeCleanDecoder(url: url, captureBias: captureBias, scaleFactor: targetScale),
              var srcImg = dec.filter.outputImage else {
            failRender("CIRAWFilter failed full decode for \(url.lastPathComponent)")
            return nil
        }
        if crop > 1.001 {
            let e = srcImg.extent
            let cw = e.width / crop, ch = e.height / crop
            srcImg = srcImg.cropped(to: CGRect(x: e.midX - cw * 0.5, y: e.midY - ch * 0.5, width: cw, height: ch))
        }
        // Normalize origin to (0, 0)
        let srcExt = srcImg.extent.integral
        srcImg = srcImg.transformed(by: CGAffineTransform(translationX: -srcExt.minX, y: -srcExt.minY))
        let fullW = Int(srcExt.width), fullH = Int(srcExt.height)
        guard fullW >= 8, fullH >= 8 else { return nil }

        return renderTiledRec2020CIImage(
            rt: rt, srcRec2020: srcImg, fullW: fullW, fullH: fullH,
            prepared: prepared, look: look, lutEntry: lutEntry,
            userEV: Float(userEV), warmth: Float(warmth), saturation: Float(saturation),
            contrast: Float(contrast), userHighlights: Float(userHighlights), userShadows: Float(userShadows),
            detailMode: resolvedDetail, enableMicro: enableMicro, enableGrain: enableGrain,
            bits16: bits16, tileSize: tileSize, startTime: tStart
        )
    }

    /// Directly render a raw Float32 Extended Linear Rec.2020 buffer `[H * W * 3]` through the exact
    /// Metal 2D-tiled pipeline (used by offline macOS Python-to-Metal numerical parity & synthetic tests!).
    static func renderFloat32Rec2020Buffer(
        rgbFloat32: [Float],
        width fullW: Int,
        height fullH: Int,
        look: LookID,
        iso: Float = 100.0,
        isProRAW: Bool = true,
        proRAWLTMPriorEV: Float = 0.0,
        userEV: Float = 0.0,
        warmth: Float = 0.0,
        saturation: Float = 1.0,
        contrast: Float = 0.0,
        userHighlights: Float = 0.0,
        userShadows: Float = 0.0,
        detailMode: DetailStageMode? = nil,
        enableRL: Bool? = nil,
        enableMicro: Bool = true,
        enableGrain: Bool = true,
        tileSize: Int = 1024
    ) -> (rgba8: [UInt8], telemetry: RenderTelemetry)? {
        let tStart = ProcessInfo.processInfo.systemUptime
        guard let rt = runtime, let lutEntry = rt.stillLUT(for: look) else { return nil }

        let resolvedDetail: DetailStageMode
        if let dm = detailMode {
            resolvedDetail = dm
        } else if let rl = enableRL {
            resolvedDetail = rl ? (isFinalMode ? .calibratedRL : .legacyV5RL)
                                : (isFinalMode ? .conservativeAcutance : .none)
        } else {
            resolvedDetail = defaultDetailMode
        }

        // Pack RGB -> RGBA Float32 for CIImage + proxy analysis
        var rgba = [Float](repeating: 1.0, count: fullW * fullH * 4)
        for i in 0..<(fullW * fullH) {
            rgba[i * 4]     = rgbFloat32[i * 3]
            rgba[i * 4 + 1] = rgbFloat32[i * 3 + 1]
            rgba[i * 4 + 2] = rgbFloat32[i * 3 + 2]
        }
        let data = rgba.withUnsafeBufferPointer { Data(buffer: $0) }
        let ciSrc = CIImage(bitmapData: data, bytesPerRow: fullW * 16,
                            size: CGSize(width: fullW, height: fullH),
                            format: .RGBAf, colorSpace: workingRec2020)

        let longSide = max(fullW, fullH)
        let meta = DecoderMetadata(
            isProRAW: isProRAW, iso: iso, nativeWidth: fullW, nativeHeight: fullH,
            savedBaselineExposure: 0, exifExposureBias: 0, appliedCaptureBias: 0,
            activeDecoderVersion: "synthetic_f32", supportedDecoderVersions: ["synthetic_f32"],
            neutralTemperature: 5500.0, neutralTint: 0.0
        )
        let prepared: GlobalPreparedScene
        if longSide > 512 {
            let scale = 512.0 / Double(longSide)
            let pw = max(32, Int((Double(fullW) * scale).rounded()))
            let ph = max(32, Int((Double(fullH) * scale).rounded()))
            var proxyRGBA = [Float](repeating: 1.0, count: pw * ph * 4)
            for py in 0..<ph {
                let fy = max(0.0, min(Double(fullH - 1), (Double(py) + 0.5) * Double(fullH) / Double(ph) - 0.5))
                let y0 = Int(floor(fy)), y1 = min(fullH - 1, y0 + 1), wy = Float(fy - Double(y0))
                for px in 0..<pw {
                    let fx = max(0.0, min(Double(fullW - 1), (Double(px) + 0.5) * Double(fullW) / Double(pw) - 0.5))
                    let x0 = Int(floor(fx)), x1 = min(fullW - 1, x0 + 1), wx = Float(fx - Double(x0))
                    let i00 = (y0 * fullW + x0) * 4, i10 = (y0 * fullW + x1) * 4
                    let i01 = (y1 * fullW + x0) * 4, i11 = (y1 * fullW + x1) * 4
                    let dst = (py * pw + px) * 4
                    for c in 0..<3 {
                        let top = rgba[i00 + c] * (1 - wx) + rgba[i10 + c] * wx
                        let bot = rgba[i01 + c] * (1 - wx) + rgba[i11 + c] * wx
                        proxyRGBA[dst + c] = top * (1 - wy) + bot * wy
                    }
                }
            }
            prepared = prepareGlobalFromProxy(rgbaFloat32: proxyRGBA, width: pw, height: ph,
                                              userEV: userEV, meta: meta, proRAWLTMPriorEV: proRAWLTMPriorEV)
        } else {
            prepared = prepareGlobalFromProxy(rgbaFloat32: rgba, width: fullW, height: fullH,
                                              userEV: userEV, meta: meta, proRAWLTMPriorEV: proRAWLTMPriorEV)
        }

        guard let res = renderTiledRec2020CIImage(
            rt: rt, srcRec2020: ciSrc, fullW: fullW, fullH: fullH,
            prepared: prepared, look: look, lutEntry: lutEntry,
            userEV: userEV, warmth: warmth, saturation: saturation,
            contrast: contrast, userHighlights: userHighlights, userShadows: userShadows,
            detailMode: resolvedDetail, enableMicro: enableMicro, enableGrain: enableGrain,
            bits16: false, tileSize: tileSize, startTime: tStart
        ) else { return nil }

        var outBytes = [UInt8](repeating: 0, count: fullW * fullH * 4)
        outBytes.withUnsafeMutableBytes { ptr in
            if let ctx = CGContext(data: ptr.baseAddress, width: fullW, height: fullH,
                                   bitsPerComponent: 8, bytesPerRow: fullW * 4,
                                   space: outputDisplayP3,
                                   bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) {
                ctx.draw(res.cgImage, in: CGRect(x: 0, y: 0, width: fullW, height: fullH))
            }
        }
        return (outBytes, res.telemetry)
    }

    /// Core 2D tiled rendering loop shared by all V5 still paths (gallery preview, editor, 12MP & 48MP HEIF10/JPEG export, parity tests).
    private static func renderTiledRec2020CIImage(
        rt: MetalRuntime,
        srcRec2020: CIImage,
        fullW: Int, fullH: Int,
        prepared: GlobalPreparedScene,
        look: LookID,
        lutEntry: (tex: MTLTexture, sha256: String),
        userEV: Float, warmth: Float, saturation: Float, contrast: Float,
        userHighlights: Float, userShadows: Float,
        detailMode: DetailStageMode, enableMicro: Bool, enableGrain: Bool,
        bits16: Bool,
        tileSize: Int,
        startTime: TimeInterval
    ) -> (cgImage: CGImage, telemetry: RenderTelemetry)? {
        guard let gfTex = rt.uploadRG16F(prepared.meanA, prepared.meanB,
                                         width: prepared.proxyWidth, height: prepared.proxyHeight) else {
            failRender("Failed to upload Stage 4A guided-filter texture")
            return nil
        }
        var specTex: MTLTexture? = nil
        if prepared.analysis.isFinalPipeline && !prepared.specA.isEmpty {
            specTex = rt.uploadRG16F(prepared.specA, prepared.specB,
                                     width: prepared.proxyWidth, height: prepared.proxyHeight)
        }
        var halTex: MTLTexture? = nil
        var halPeak: Float = 0.0
        if look.enablesHalation {
            let hal = computeGlobalHalationMap(prepared: prepared, userHighlights: userHighlights, userShadows: userShadows)
            halPeak = hal.peak
            if hal.peak >= 1e-4 {
                halTex = rt.uploadR16F(hal.map, width: prepared.proxyWidth, height: prepared.proxyHeight)
            }
        }

        let pad = requiredTileOverlap(fullWidth: fullW, fullHeight: fullH, isProRAW: prepared.analysis.isProRAW)
        let maxTileW = min(fullW, tileSize + 2 * pad)
        let maxTileH = min(fullH, tileSize + 2 * pad)
        guard let pool = rt.acquireTilePool(width: maxTileW, height: maxTileH) else {
            failRender("Failed to allocate Metal tile texture pool (\(maxTileW)x\(maxTileH))")
            return nil
        }

        let bytesPerPixel = bits16 ? 8 : 4
        var outData = Data(count: fullW * fullH * bytesPerPixel)
        var tileReadback = [Float16](repeating: 0, count: maxTileW * maxTileH * 4)
        var tilesRendered = 0

        let readDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float,
                                                                width: maxTileW, height: maxTileH, mipmapped: false)
        readDesc.usage = [.shaderRead]
        readDesc.storageMode = .shared
        guard let stagingTex = rt.device.makeTexture(descriptor: readDesc) else {
            failRender("Failed to allocate tile staging readback texture")
            return nil
        }

        let ok = outData.withUnsafeMutableBytes { outRaw -> Bool in
            var y0 = 0
            while y0 < fullH {
                let y1 = min(fullH, y0 + tileSize)
                let iy0 = max(0, y0 - pad)
                let iy1 = min(fullH, y1 + pad)
                let th = iy1 - iy0

                var x0 = 0
                while x0 < fullW {
                    let x1 = min(fullW, x0 + tileSize)
                    let ix0 = max(0, x0 - pad)
                    let ix1 = min(fullW, x1 + pad)
                    let tw = ix1 - ix0

                    let ciY = fullH - iy1
                    let ciRect = CGRect(x: ix0, y: ciY, width: tw, height: th)
                    let shifted = srcRec2020.cropped(to: ciRect)
                        .transformed(by: CGAffineTransform(translationX: -ciRect.minX, y: -ciRect.minY))
                        .transformed(by: CGAffineTransform(scaleX: 1, y: -1).translatedBy(x: 0, y: -CGFloat(th)))

                    guard let cb = rt.queue.makeCommandBuffer() else { return false }
                    let dest = CIRenderDestination(mtlTexture: pool.inRGBA, commandBuffer: cb)
                    dest.colorSpace = workingRec2020
                    dest.isFlipped = false
                    do {
                        try rt.ciRec2020.startTask(toRender: shifted, from: CGRect(x: 0, y: 0, width: tw, height: th),
                                                   to: dest, at: .zero)
                    } catch {
                        failRender("Core Image tile render failed: \(error.localizedDescription)")
                        return false
                    }

                    encodeTilePipelineClean(
                        rt: rt, cb: cb, pool: pool,
                        tileW: tw, tileH: th, fullW: fullW, fullH: fullH,
                        tileX0: ix0, tileY0: iy0,
                        look: look, lutTex: lutEntry.tex, gfTex: gfTex, specTex: specTex, halTex: halTex,
                        analysis: prepared.analysis,
                        userEV: userEV, warmth: warmth, saturation: saturation, contrast: contrast,
                        userHighlights: userHighlights, userShadows: userShadows,
                        detailMode: detailMode, enableMicro: enableMicro, enableGrain: enableGrain
                    )

                    let oy0 = y0 - iy0, ox0 = x0 - ix0
                    let outW = x1 - x0, outH = y1 - y0
                    if let blit = cb.makeBlitCommandEncoder() {
                        blit.copy(from: pool.workRGBA, sourceSlice: 0, sourceLevel: 0,
                                  sourceOrigin: MTLOrigin(x: ox0, y: oy0, z: 0),
                                  sourceSize: MTLSize(width: outW, height: outH, depth: 1),
                                  to: stagingTex, destinationSlice: 0, destinationLevel: 0,
                                  destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
                        blit.endEncoding()
                    }
                    cb.commit()
                    cb.waitUntilCompleted()
                    if let err = cb.error {
                        failRender("Metal tile execution error: \(err.localizedDescription)")
                        return false
                    }

                    let rowFloats = outW * 4
                    tileReadback.withUnsafeMutableBytes { rb in
                        stagingTex.getBytes(rb.baseAddress!, bytesPerRow: outW * 8,
                                            from: MTLRegionMake2D(0, 0, outW, outH), mipmapLevel: 0)
                    }
                    if bits16 {
                        let dstPtr = outRaw.bindMemory(to: UInt16.self).baseAddress!
                        for row in 0..<outH {
                            let srcBase = row * rowFloats
                            let dstBase = ((y0 + row) * fullW + x0) * 4
                            for col in 0..<outW {
                                let si = srcBase + col * 4
                                let di = dstBase + col * 4
                                dstPtr[di]     = UInt16(max(0, min(65535, Int(Float(tileReadback[si])     * 65535.0 + 0.5))))
                                dstPtr[di + 1] = UInt16(max(0, min(65535, Int(Float(tileReadback[si + 1]) * 65535.0 + 0.5))))
                                dstPtr[di + 2] = UInt16(max(0, min(65535, Int(Float(tileReadback[si + 2]) * 65535.0 + 0.5))))
                                dstPtr[di + 3] = 65535
                            }
                        }
                    } else {
                        let dstPtr = outRaw.bindMemory(to: UInt8.self).baseAddress!
                        for row in 0..<outH {
                            let srcBase = row * rowFloats
                            let dstBase = ((y0 + row) * fullW + x0) * 4
                            for col in 0..<outW {
                                let si = srcBase + col * 4
                                let di = dstBase + col * 4
                                dstPtr[di]     = UInt8(max(0, min(255, Int(Float(tileReadback[si])     * 255.0 + 0.5))))
                                dstPtr[di + 1] = UInt8(max(0, min(255, Int(Float(tileReadback[si + 1]) * 255.0 + 0.5))))
                                dstPtr[di + 2] = UInt8(max(0, min(255, Int(Float(tileReadback[si + 2]) * 255.0 + 0.5))))
                                dstPtr[di + 3] = 255
                            }
                        }
                    }
                    tilesRendered += 1
                    x0 = x1
                }
                y0 = y1
            }
            return true
        }
        guard ok else { return nil }

        let bitmapInfo: CGBitmapInfo = bits16
            ? CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder16Little.rawValue)
            : CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue)

        guard let provider = CGDataProvider(data: outData as CFData),
              let cg = CGImage(
                width: fullW, height: fullH,
                bitsPerComponent: bits16 ? 16 : 8,
                bitsPerPixel: bits16 ? 64 : 32,
                bytesPerRow: fullW * bytesPerPixel,
                space: outputDisplayP3,
                bitmapInfo: bitmapInfo,
                provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
              ) else {
            failRender("Failed to assemble final Display P3 CGImage (\(fullW)x\(fullH), bits16=\(bits16))")
            return nil
        }

        let (rM, dM) = microRadiusAndStride(fullWidth: fullW, fullHeight: fullH)
        let nativeMP = Double(prepared.analysis.nativeWidth * prepared.analysis.nativeHeight) / 1_000_000.0
        let runRL = (detailMode == .calibratedRL || detailMode == .legacyV5RL)
        let rlSigma: Float = prepared.analysis.isProRAW ? (nativeMP <= 16.0 ? 0.72 : 0.85) : 0.85
        let rlIters: Int = (detailMode == .calibratedRL) ? 3 : (prepared.analysis.isProRAW ? 4 : 5)
        let elapsed = ProcessInfo.processInfo.systemUptime - startTime
        let a0 = prepared.analysis
        let anaFinal = SceneAnalysis(
            autoEV: a0.autoEV, dr99To50: a0.dr99To50, dr95To50: a0.dr95To50, drEff: a0.drEff,
            nightWeight: a0.nightWeight,
            p10: a0.p10, p18: a0.p18, p50: a0.p50, p68: a0.p68, p90: a0.p90, p95: a0.p95, p98: a0.p98, p99: a0.p99,
            keyGeom: a0.keyGeom, whiteRef: a0.whiteRef, neutralShare: a0.neutralShare, ltmPriorEV: a0.ltmPriorEV,
            evKeyRaw: a0.evKeyRaw, evWhiteRaw: a0.evWhiteRaw,
            evDayBeforeKnee: a0.evDayBeforeKnee, evDayAfterKnee: a0.evDayAfterKnee, evNight: a0.evNight,
            controllingCap: a0.controllingCap,
            p95Exposed: a0.p95Exposed, hiCompressKappa: a0.hiCompressKappa,
            shLiftKappa: a0.shLiftKappa, medBaseLog2: a0.medBaseLog2,
            highKeyGuard: a0.highKeyGuard, iso: a0.iso,
            isProRAW: a0.isProRAW, nativeWidth: a0.nativeWidth, nativeHeight: a0.nativeHeight,
            savedBaselineExposure: a0.savedBaselineExposure,
            exifExposureBias: a0.exifExposureBias,
            appliedCaptureBias: a0.appliedCaptureBias,
            activeDecoderVersion: a0.activeDecoderVersion,
            supportedDecoderVersions: a0.supportedDecoderVersions,
            halationPeak: halPeak,
            isFinalPipeline: a0.isFinalPipeline,
            noiseRisk: a0.noiseRisk,
            greenCastFix: a0.greenCastFix,
            c800tTungstenW: a0.c800tTungstenW,
            shadowChromaGuard: a0.shadowChromaGuard,
            detailNoiseScale: a0.detailNoiseScale,
            neutralTemperature: a0.neutralTemperature,
            neutralTint: a0.neutralTint
        )
        let tel = RenderTelemetry(
            lookID: look, lutFile: look.stillLUTFileName, lutSHA256: lutEntry.sha256,
            analysis: anaFinal, tileWidth: tileSize, tileHeight: tileSize, tileOverlapPx: pad,
            tilesRendered: tilesRendered, detailStageMode: detailMode,
            rlEnabled: runRL, rlSigma: rlSigma, rlIters: rlIters,
            stage4BSpecLiftEV: (a0.isFinalPipeline && specTex != nil) ? look.specLiftEV : 0.0,
            microRadius: rM, microStride: dM,
            halationApplied: halTex != nil, halationPeak: halPeak,
            renderSeconds: elapsed,
            estimatedPeakTilePoolMB: pool.estimatedMB + Double(maxTileW * maxTileH * 8) / 1_048_576.0,
            outputSource: "bettercamRaw"
        )
        recordTelemetry(tel)
        return (cg, tel)
    }

    /// Write full native-resolution Display P3 JPEG with complete EXIF/GPS/TIFF metadata & explicit V5 provenance.
    static func writeTiledJPEG(
        url: URL,
        look: LookID,
        captureBias: Double = 0.0,
        crop: Double = 1.0,
        userEV: Double = 0.0,
        warmth: Double = 0.0,
        saturation: Double = 1.0,
        contrast: Double = 0.0,
        userHighlights: Double = 0.0,
        userShadows: Double = 0.0,
        metadata: [String: Any],
        quality: Double = 0.95,
        to destination: URL
    ) -> Bool {
        guard let res = renderStillCGImage(
            url: url, look: look, captureBias: captureBias, crop: crop, maxSide: 0,
            userEV: userEV, warmth: warmth, saturation: saturation, contrast: contrast,
            userHighlights: userHighlights, userShadows: userShadows, bits16: false
        ) else {
            return false
        }
        return writeEncodedImage(
            cgImage: res.cgImage,
            typeIdentifier: "public.jpeg",
            metadata: metadata,
            provenanceTag: "source=bettercamRaw v5=\(version) look=\(look.rawValue) lut=\(look.stillLUTFileName) sha=\(res.telemetry.lutSHA256.prefix(12)) dec=\(res.telemetry.analysis.activeDecoderVersion) detail=\(res.telemetry.detailStageMode.rawValue)",
            quality: quality,
            to: destination
        )
    }

    /// Write full native-resolution 10-bit Display P3 HEIF master (`public.heic`) where supported,
    /// preserving exact Display P3 ICC tagging, 10-bit tonal fidelity, EXIF/GPS/TIFF, and explicit provenance.
    static func writeTiledHEIF10(
        url: URL,
        look: LookID,
        captureBias: Double = 0.0,
        crop: Double = 1.0,
        userEV: Double = 0.0,
        warmth: Double = 0.0,
        saturation: Double = 1.0,
        contrast: Double = 0.0,
        userHighlights: Double = 0.0,
        userShadows: Double = 0.0,
        metadata: [String: Any],
        quality: Double = 0.94,
        to destination: URL
    ) -> Bool {
        guard let rt = runtime,
              let res = renderStillCGImage(
                url: url, look: look, captureBias: captureBias, crop: crop, maxSide: 0,
                userEV: userEV, warmth: warmth, saturation: saturation, contrast: contrast,
                userHighlights: userHighlights, userShadows: userShadows, bits16: true
              ) else {
            return false
        }
        let prov = "source=bettercamRaw v5=\(version) look=\(look.rawValue) lut=\(look.stillLUTFileName) sha=\(res.telemetry.lutSHA256.prefix(12)) dec=\(res.telemetry.analysis.activeDecoderVersion) detail=\(res.telemetry.detailStageMode.rawValue)"
        return writeHEIF10FromCGImage(
            rt: rt, cgImage: res.cgImage, metadata: metadata,
            provenanceTag: prov, quality: quality, to: destination
        )
    }

    // MARK: - Calibrated Display-P3 Processed-Companion Fallback Renderer (`source=appleProcessedFallback`)

    /// Renders a same-shot Apple processed companion (`CGImage` / Display P3) through BetterCam's
    /// SEPARATE calibrated `33^3` Display-P3 fallback look LUT (`v5f_<look>_fb33_p3.rgba16f`).
    /// Never runs scene-linear RAW operations on display-rendered pixels; preserves Apple spatial detail.
    static func renderProcessedCompanionFallback(
        cgImage: CGImage,
        look: LookID,
        exposureEV: Double = 0.0
    ) -> (cgImage: CGImage, lutFile: String, lutSHA256: String)? {
        guard let rt = runtime,
              let fbLut = rt.fallbackLUT(for: look) else { return nil }
        let w = cgImage.width, h = cgImage.height
        guard w >= 4, h >= 4 else { return nil }

        // Render via Metal compute in Display P3 [0, 1] at native full resolution (zero downscale/upscale!)
        let dIn = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false)
        dIn.usage = [.shaderRead, .shaderWrite, .renderTarget]
        dIn.storageMode = .private
        let dOut = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false)
        dOut.usage = [.shaderRead, .shaderWrite]
        dOut.storageMode = .shared
        guard let inTex = rt.device.makeTexture(descriptor: dIn),
              let outTex = rt.device.makeTexture(descriptor: dOut),
              let cb = rt.queue.makeCommandBuffer() else { return nil }

        let ciIn = CIImage(cgImage: cgImage)
        let dest = CIRenderDestination(mtlTexture: inTex, commandBuffer: cb)
        dest.colorSpace = outputDisplayP3
        dest.isFlipped = true
        do {
            try rt.ciDisplayP3.startTask(toRender: ciIn, from: CGRect(x: 0, y: 0, width: w, height: h), to: dest, at: .zero)
        } catch { return nil }

        if let enc = cb.makeComputeCommandEncoder() {
            var gain = exp2(Float(exposureEV))
            enc.setTexture(inTex, index: 0)
            enc.setTexture(fbLut.tex, index: 1)
            enc.setTexture(outTex, index: 2)
            enc.setBytes(&gain, length: MemoryLayout<Float>.stride, index: 0)
            dispatch(enc, rt.pViewfinderRGBA, w, h)
            enc.endEncoding()
        }
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.error == nil else { return nil }

        var rgba8 = Data(count: w * h * 4)
        rgba8.withUnsafeMutableBytes { ptr in
            outTex.getBytes(ptr.baseAddress!, bytesPerRow: w * 4, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        }
        guard let provider = CGDataProvider(data: rgba8 as CFData),
              let outCG = CGImage(
                width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                space: outputDisplayP3,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
              ) else { return nil }
        return (outCG, look.fallbackLUTFileName, fbLut.sha256)
    }

    static func writeProcessedFallbackJPEG(
        companionURL: URL,
        look: LookID,
        crop: Double = 1.0,
        userEV: Double = 0.0,
        metadata: [String: Any],
        quality: Double = 0.95,
        to destination: URL
    ) -> Bool {
        guard let compCG = loadUprightCGImage(url: companionURL, crop: crop),
              let rendered = renderProcessedCompanionFallback(cgImage: compCG, look: look, exposureEV: userEV) else {
            return false
        }
        return writeEncodedImage(
            cgImage: rendered.cgImage,
            typeIdentifier: "public.jpeg",
            metadata: metadata,
            provenanceTag: "source=appleProcessedFallback v5=\(version) look=\(look.rawValue) lut=\(rendered.lutFile) sha=\(rendered.lutSHA256.prefix(12))",
            quality: quality,
            to: destination
        )
    }

    static func writeProcessedFallbackHEIF10(
        companionURL: URL,
        look: LookID,
        crop: Double = 1.0,
        userEV: Double = 0.0,
        metadata: [String: Any],
        quality: Double = 0.94,
        to destination: URL
    ) -> Bool {
        guard let rt = runtime,
              let compCG = loadUprightCGImage(url: companionURL, crop: crop),
              let rendered = renderProcessedCompanionFallback(cgImage: compCG, look: look, exposureEV: userEV) else {
            return false
        }
        return writeHEIF10FromCGImage(
            rt: rt, cgImage: rendered.cgImage, metadata: metadata,
            provenanceTag: "source=appleProcessedFallback v5=\(version) look=\(look.rawValue) lut=\(rendered.lutFile) sha=\(rendered.lutSHA256.prefix(12))",
            quality: quality, to: destination
        )
    }

    static func loadUprightCGImage(url: URL, crop: Double = 1.0) -> CGImage? {
        guard let rt = runtime,
              var img = CIImage(contentsOf: url, options: [.applyOrientationProperty: true]) else { return nil }
        if crop > 1.001 {
            let e = img.extent
            let cw = (e.width / crop).rounded(), ch = (e.height / crop).rounded()
            let x = (e.midX - cw * 0.5).rounded(), y = (e.midY - ch * 0.5).rounded()
            img = img.cropped(to: CGRect(x: x, y: y, width: cw, height: ch))
                .transformed(by: CGAffineTransform(translationX: -x, y: -y))
        }
        return rt.ciDisplayP3.createCGImage(img, from: img.extent.integral, format: .RGBA8, colorSpace: outputDisplayP3)
    }

    private static func writeEncodedImage(
        cgImage: CGImage,
        typeIdentifier: String,
        metadata: [String: Any],
        provenanceTag: String,
        quality: Double,
        to destination: URL
    ) -> Bool {
        guard let dest = CGImageDestinationCreateWithURL(destination as CFURL, typeIdentifier as CFString, 1, nil) else {
            failRender("CGImageDestinationCreateWithURL failed for \(destination.lastPathComponent)")
            return false
        }
        var props = metadata
        props[kCGImageDestinationLossyCompressionQuality as String] = quality
        var tiff = (props[kCGImagePropertyTIFFDictionary as String] as? [String: Any]) ?? [:]
        let prevDesc = (tiff[kCGImagePropertyTIFFImageDescription as String] as? String) ?? ""
        tiff[kCGImagePropertyTIFFImageDescription as String] = prevDesc.isEmpty ? provenanceTag : "\(prevDesc) | \(provenanceTag)"
        props[kCGImagePropertyTIFFDictionary as String] = tiff
        props[kCGImagePropertyOrientation as String] = 1
        CGImageDestinationAddImage(dest, cgImage, props as CFDictionary)
        let ok = CGImageDestinationFinalize(dest)
        if !ok { failRender("CGImageDestinationFinalize failed for \(destination.lastPathComponent)") }
        return ok
    }

    private static func writeHEIF10FromCGImage(
        rt: MetalRuntime,
        cgImage: CGImage,
        metadata: [String: Any],
        provenanceTag: String,
        quality: Double,
        to destination: URL
    ) -> Bool {
        var props = metadata
        var tiff = (props[kCGImagePropertyTIFFDictionary as String] as? [String: Any]) ?? [:]
        let prevDesc = (tiff[kCGImagePropertyTIFFImageDescription as String] as? String) ?? ""
        tiff[kCGImagePropertyTIFFImageDescription as String] = prevDesc.isEmpty ? provenanceTag : "\(prevDesc) | \(provenanceTag)"
        props[kCGImagePropertyTIFFDictionary as String] = tiff
        props[kCGImagePropertyOrientation as String] = 1
        // Primary path: CIContext.writeHEIF10Representation guarantees true 10-bit HEIC with Display P3 ICC profile!
        let ci = CIImage(cgImage: cgImage).settingProperties(props)
        do {
            try rt.ciDisplayP3.writeHEIF10Representation(
                of: ci, to: destination, colorSpace: outputDisplayP3,
                options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): quality]
            )
            return true
        } catch {
            // Fallback to ImageIO HEIC if hardware 10-bit encoder unavailable in simulator/host
            return writeEncodedImage(
                cgImage: cgImage, typeIdentifier: "public.heic", metadata: metadata,
                provenanceTag: provenanceTag, quality: quality, to: destination
            )
        }
    }

    // MARK: - Async 60fps Live Viewfinder (ZERO waitUntilCompleted()!)

    #if canImport(QuartzCore)
    /// Single-pass async Metal compute kernel: zero-copy `CVPixelBuffer` (420f or 32BGRA) ->
    /// `33^3` Display P3 viewfinder LUT -> `CAMetalDrawable.texture` with async `cb.present(drawable); cb.commit()`.
    /// Bounded in-flight semaphore (3) prevents unbounded queues, stale frames, or thermal instability.
    static func renderViewfinderAsync(
        pixelBuffer pb: CVPixelBuffer,
        to layer: CAMetalLayer,
        look: LookID,
        crop: Double,
        exposureEV: Double,
        completion: @escaping () -> Void
    ) -> Bool {
        guard let rt = runtime,
              let vfLut = rt.viewfinderLUT(for: look),
              let cvCache = rt.cvCache else {
            return false
        }
        guard rt.vfInFlight.wait(timeout: .now()) == .success else { return false }
        guard let drawable = layer.nextDrawable() else {
            rt.vfInFlight.signal()
            return false
        }

        let planeCount = CVPixelBufferGetPlaneCount(pb)
        let isBiPlanar = planeCount >= 2
        let srcW = CVPixelBufferGetWidth(pb)
        let srcH = CVPixelBufferGetHeight(pb)
        let rotateRight: Int32 = srcW > srcH ? 1 : 0

        var cvTexY: CVMetalTexture?
        var cvTexCbCr: CVMetalTexture?
        if isBiPlanar {
            let yW = CVPixelBufferGetWidthOfPlane(pb, 0), yH = CVPixelBufferGetHeightOfPlane(pb, 0)
            let cW = CVPixelBufferGetWidthOfPlane(pb, 1), cH = CVPixelBufferGetHeightOfPlane(pb, 1)
            CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cvCache, pb, nil, .r8Unorm, yW, yH, 0, &cvTexY)
            CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cvCache, pb, nil, .rg8Unorm, cW, cH, 1, &cvTexCbCr)
        } else {
            CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cvCache, pb, nil, .bgra8Unorm, srcW, srcH, 0, &cvTexY)
        }
        guard let tY = cvTexY.flatMap({ CVMetalTextureGetTexture($0) }) else {
            rt.vfInFlight.signal()
            return false
        }
        let tCbCr = cvTexCbCr.flatMap { CVMetalTextureGetTexture($0) } ?? tY

        guard let cb = rt.queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else {
            rt.vfInFlight.signal()
            return false
        }

        struct VFParamsCPU {
            var outW: Int32; var outH: Int32
            var rotateRight: Int32
            var cropFactor: Float
            var exposureGain: Float
            var isBiPlanarYUV: Int32
            var scaleX: Float
            var scaleY: Float
        }
        let outTex = drawable.texture
        let uprightW = Double(rotateRight != 0 ? srcH : srcW)
        let uprightH = Double(rotateRight != 0 ? srcW : srcH)
        let srcAspect = uprightW / max(uprightH, 1.0)
        let outAspect = Double(outTex.width) / max(Double(outTex.height), 1.0)
        // Aspect-fill: map output [0,1] onto largest inscribed rectangle of src matching outAspect
        let scaleX: Float = outAspect < srcAspect ? Float(outAspect / srcAspect) : 1.0
        let scaleY: Float = outAspect > srcAspect ? Float(srcAspect / outAspect) : 1.0
        var vp = VFParamsCPU(
            outW: Int32(outTex.width), outH: Int32(outTex.height),
            rotateRight: rotateRight,
            cropFactor: Float(max(1.0, crop)),
            exposureGain: exp2(Float(exposureEV)),
            isBiPlanarYUV: isBiPlanar ? 1 : 0,
            scaleX: scaleX, scaleY: scaleY
        )
        enc.setTexture(tY, index: 0)
        enc.setTexture(tCbCr, index: 1)
        enc.setTexture(vfLut.tex, index: 2)
        enc.setTexture(outTex, index: 3)
        enc.setBytes(&vp, length: MemoryLayout<VFParamsCPU>.stride, index: 0)
        dispatch(enc, rt.pViewfinder, outTex.width, outTex.height)
        enc.endEncoding()

        // Retain CVMetalTextures until GPU completes (prevents premature release!)
        let holdY = cvTexY, holdC = cvTexCbCr
        cb.addCompletedHandler { _ in
            _ = holdY; _ = holdC
            rt.vfInFlight.signal()
            completion()
        }
        cb.present(drawable)
        cb.commit()
        return true
    }
    #endif

    /// Apply the calibrated `33^3` Display P3 viewfinder LUT to a `CIImage` (for video recording,
    /// shutter snapshots, diagnostic preview capture, or legacy preview fallback).
    static func renderViewfinderCIImage(
        _ image: CIImage,
        look: LookID,
        exposureEV: Double = 0.0
    ) -> CIImage? {
        guard let rt = runtime, let vfLut = rt.viewfinderLUT(for: look) else { return nil }
        let ext = image.extent.integral
        let w = Int(ext.width), h = Int(ext.height)
        guard w >= 2, h >= 2 else { return nil }
        let shifted = image.transformed(by: CGAffineTransform(translationX: -ext.minX, y: -ext.minY))

        let dIn = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false)
        dIn.usage = [.shaderRead, .shaderWrite, .renderTarget]
        dIn.storageMode = .private
        let dOut = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false)
        dOut.usage = [.shaderRead, .shaderWrite]
        dOut.storageMode = .private
        guard let inTex = rt.device.makeTexture(descriptor: dIn),
              let outTex = rt.device.makeTexture(descriptor: dOut),
              let cb = rt.queue.makeCommandBuffer() else { return nil }

        let dest = CIRenderDestination(mtlTexture: inTex, commandBuffer: cb)
        dest.colorSpace = outputDisplayP3
        dest.isFlipped = true
        do {
            try rt.ciDisplayP3.startTask(toRender: shifted, from: CGRect(x: 0, y: 0, width: w, height: h), to: dest, at: .zero)
        } catch { return nil }

        if let enc = cb.makeComputeCommandEncoder() {
            var gain = exp2(Float(exposureEV))
            enc.setTexture(inTex, index: 0)
            enc.setTexture(vfLut.tex, index: 1)
            enc.setTexture(outTex, index: 2)
            enc.setBytes(&gain, length: MemoryLayout<Float>.stride, index: 0)
            dispatch(enc, rt.pViewfinderRGBA, w, h)
            enc.endEncoding()
        }
        cb.commit()
        cb.waitUntilCompleted()
        // CIImage(mtlTexture:) uses bottom-left origin; flip back upright since render used isFlipped=true
        return CIImage(mtlTexture: outTex, options: [.colorSpace: outputDisplayP3])?
            .transformed(by: CGAffineTransform(scaleX: 1, y: -1).translatedBy(x: 0, y: -CGFloat(h)))
            .transformed(by: CGAffineTransform(translationX: ext.minX, y: ext.minY))
    }

    /// Convenience helper returning verified SHA-256 checksums for a look's LUTs (for Diagnostics).
    static func lutChecksums(for look: LookID) -> (stillSHA256: String, vfSHA256: String, fbSHA256: String) {
        let s = runtime?.stillLUT(for: look)?.sha256 ?? "UNLOADED"
        let v = runtime?.viewfinderLUT(for: look)?.sha256 ?? "UNLOADED"
        let f = runtime?.fallbackLUT(for: look)?.sha256 ?? "UNLOADED"
        return (s, v, f)
    }
}
