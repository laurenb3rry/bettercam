import Combine
import CoreVideo
import Foundation
import Metal
import os
import simd

// =============================================================================
// BetterCam Definitive (v9.0-definitive) — Protected Three-System Contracts
// =============================================================================
// Strictly separates:
//   - System A: Capture Engine (`DefinitiveCaptureEngine.swift`)
//   - System B: Technical Image Quality Engine (`DefinitiveTechnicalIQEngine.swift`)
//   - System C: Professional Photographic Grading Engine (`DefinitiveGradingEngine.swift`)
//
// Zero changes to historical V1/V2/V3/V4/V5/V6/Studio engines or saved recipes.
// =============================================================================

@MainActor
final class DefinitiveEngineStatus: ObservableObject {
    static let shared = DefinitiveEngineStatus()

    @Published private(set) var lastError: String? = nil
    @Published private(set) var activePreviewTier: Int = 2
    @Published private(set) var activeCaptureModeTag: String = "RAW"
    @Published private(set) var lutSourceTag: String = "BACKBONE"
    @Published private(set) var lastRenderSummary: String = ""

    func reportError(_ message: String) { lastError = message }
    func clearError() { if lastError != nil { lastError = nil } }
    func updatePreviewTier(_ tier: Int) { if activePreviewTier != tier { activePreviewTier = tier } }
    func updateCaptureMode(_ tag: String) { if activeCaptureModeTag != tag { activeCaptureModeTag = tag } }
    func updateLUTSource(_ tag: String) { if lutSourceTag != tag { lutSourceTag = tag } }
    func recordRender(_ summary: String) { lastRenderSummary = summary }
}

/// Canonical 5 BetterCam Definitive (`engine = 9`) stocks:
/// Neutral (clean Display P3 passthrough) + 4 v18 Cinema Drama photographic stocks.
public enum DefinitiveLookID: String, CaseIterable, Identifiable, Codable, Sendable {
    case neutral   = "v18.neutral"
    case drama     = "v18.drama"
    case deep      = "v18.deep"
    case editorial = "v18.editorial"
    case silver    = "v18.silver"

    public static let defaultLook: DefinitiveLookID = .drama
    public static var captureDefaultLook: DefinitiveLookID {
        DefinitiveGradingEngine.isLiveColorGradingEnabled ? .drama : .neutral
    }
    public var id: String { rawValue }
    public var isNeutral: Bool { self == .neutral }
    public var isMono: Bool { self == .silver }
    public var isNightLook: Bool { self == .deep }
    public var enablesEmitterHalation: Bool { !isMono && !isNeutral }

    public var shortKey: String {
        rawValue.replacingOccurrences(of: "v18.", with: "")
    }

    public var name: String {
        switch self {
        case .neutral:   return "Neutral"
        case .drama:     return "Drama"
        case .deep:      return "Deep"
        case .editorial: return "Editorial"
        case .silver:    return "Silver"
        }
    }

    public var displayName: String { name }

    public var fullName: String {
        switch self {
        case .neutral:   return "V18 Neutral"
        case .drama:     return "V18 Drama"
        case .deep:      return "V18 Deep"
        case .editorial: return "V18 Editorial"
        case .silver:    return "V18 Silver"
        }
    }

    public var stockProfile: V18StockProfile {
        if self == .neutral { return V18StockProfile.neutral }
        return BetterCamV18Weights.stocks.first(where: { $0.id == rawValue }) ?? BetterCamV18Weights.stocks[0]
    }

    public var stockUniforms: V18StockUniforms {
        V18StockUniforms(profile: stockProfile)
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
        self = Self.resolve(raw, strict: false) ?? .drama
    }

    /// Resolves `v18.*` and legacy `v9.*` Definitive look IDs seamlessly while returning `nil`
    /// for non-Definitive historical IDs (`v1..v7`, `editorial`, etc.) so V1–V8 recipes keep working.
    public static func resolve(_ raw: String?, strict: Bool = false) -> DefinitiveLookID? {
        guard let raw else { return nil }
        if let exact = DefinitiveLookID(rawValue: raw) { return exact }
        if strict { return nil }
        let low = raw.lowercased()
        switch low {
        case "v18.neutral", "v9.neutral":
            return .neutral
        case "v18.drama", "v9.azure", "v9.riviera", "v9.chroma":
            return .drama
        case "v18.deep", "v9.afterhours", "v9.bluehour", "v9.chrome":
            return .deep
        case "v18.editorial":
            return .editorial
        case "v18.silver", "v9.silver":
            return .silver
        default:
            guard low.hasPrefix("v18.") || low.hasPrefix("v9.") else { return nil }
            if low.hasSuffix("neutral") { return .neutral }
            if low.hasSuffix("silver") || low.hasSuffix("mono") || low.hasSuffix("noir") { return .silver }
            if low.hasSuffix("deep") || low.hasSuffix("afterhours") || low.hasSuffix("bluehour") || low.hasSuffix("chrome") { return .deep }
            if low.hasSuffix("editorial") { return .editorial }
            return .drama
        }
    }
}

/// Complete dynamic CVImageBuffer color encoding descriptor (8-bit & 10-bit, SDR & HLG).
/// Respects all CVImageBuffer attachments; untagged 420f full-range defaults to BT.601
/// per Gate E empirical verification on iPhone Pro ISP buffers.
public struct VideoColorEncodingV9: Codable, Equatable, Sendable {
    public enum YCbCrMatrix: Int32, Codable, Sendable { case bt709 = 0, bt601 = 1, bt2020 = 2 }
    public enum SignalRange: Int32, Codable, Sendable { case full = 0, video = 1 }
    public enum Primaries: Int32, Codable, Sendable   { case rec709 = 0, displayP3 = 1, rec2020 = 2 }
    public enum Transfer: Int32, Codable, Sendable    { case sRGB = 0, rec709 = 1, hlg = 2, linear = 3 }
    public enum AdapterTier: Int32, Codable, Sendable { case tier1HighLatitudeHLG = 1, tier2DerivedSDR = 2 }

    public var pixelFormat: UInt32
    public var bitDepth: Int32
    public var isBiPlanarYUV: Int32
    public var matrix: YCbCrMatrix
    public var range: SignalRange
    public var primaries: Primaries
    public var transfer: Transfer
    public var tier: AdapterTier

    public static let displayP3SDR = VideoColorEncodingV9(
        pixelFormat: kCVPixelFormatType_32BGRA,
        bitDepth: 8,
        isBiPlanarYUV: 0,
        matrix: .bt709,
        range: .full,
        primaries: .displayP3,
        transfer: .sRGB,
        tier: .tier2DerivedSDR
    )

    public init(
        pixelFormat: UInt32 = kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
        bitDepth: Int32 = 8,
        isBiPlanarYUV: Int32 = 1,
        matrix: YCbCrMatrix = .bt601,
        range: SignalRange = .full,
        primaries: Primaries = .displayP3,
        transfer: Transfer = .sRGB,
        tier: AdapterTier = .tier2DerivedSDR
    ) {
        self.pixelFormat = pixelFormat
        self.bitDepth = bitDepth
        self.isBiPlanarYUV = isBiPlanarYUV
        self.matrix = matrix
        self.range = range
        self.primaries = primaries
        self.transfer = transfer
        self.tier = tier
    }

    public init(pixelBuffer: CVPixelBuffer) {
        let fmt = CVPixelBufferGetPixelFormatType(pixelBuffer)
        self.pixelFormat = fmt
        let is10 = (fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
                 || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange)
        self.bitDepth = is10 ? 10 : 8
        let isYUV = is10
                 || fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                 || fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        self.isBiPlanarYUV = isYUV ? 1 : 0
        self.range = (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
                   || fmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange) ? .video : .full

        func att(_ key: CFString) -> String? {
            CVBufferCopyAttachment(pixelBuffer, key, nil) as? String
        }
        let m = att(kCVImageBufferYCbCrMatrixKey)
        if m == kCVImageBufferYCbCrMatrix_ITU_R_2020 as String {
            self.matrix = .bt2020
        } else if m == kCVImageBufferYCbCrMatrix_ITU_R_601_4 as String {
            self.matrix = .bt601
        } else if m == kCVImageBufferYCbCrMatrix_ITU_R_709_2 as String {
            self.matrix = .bt709
        } else if is10 {
            self.matrix = .bt2020
        } else if fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange {
            // Verified empirically via Gate E on iPhone Pro ISP 420f buffers:
            // untagged 420f full-range defaults to BT.601 in CoreVideo/CoreImage.
            self.matrix = .bt601
        } else {
            self.matrix = .bt709
        }

        let p = att(kCVImageBufferColorPrimariesKey)
        if p == kCVImageBufferColorPrimaries_ITU_R_2020 as String {
            self.primaries = .rec2020
        } else if p == kCVImageBufferColorPrimaries_ITU_R_709_2 as String {
            self.primaries = .rec709
        } else {
            self.primaries = .displayP3
        }

        let t = att(kCVImageBufferTransferFunctionKey)
        if t == kCVImageBufferTransferFunction_ITU_R_2100_HLG as String {
            self.transfer = .hlg
        } else if t == kCVImageBufferTransferFunction_Linear as String {
            self.transfer = .linear
        } else if t == kCVImageBufferTransferFunction_ITU_R_709_2 as String
               || t == kCVImageBufferTransferFunction_ITU_R_2020 as String {
            self.transfer = .rec709
        } else {
            self.transfer = .sRGB
        }

        self.tier = (self.transfer == .hlg && self.bitDepth == 10)
            ? .tier1HighLatitudeHLG
            : .tier2DerivedSDR
    }

    public static func provenance(_ buffer: CVPixelBuffer) -> [String: Any] {
        let enc = VideoColorEncodingV9(pixelBuffer: buffer)
        return [
            "pixelFormatCode": enc.pixelFormat,
            "bitDepth": enc.bitDepth,
            "isBiPlanarYUV": enc.isBiPlanarYUV == 1,
            "matrix": enc.matrix.rawValue,
            "range": enc.range.rawValue,
            "primaries": enc.primaries.rawValue,
            "transfer": enc.transfer.rawValue,
            "adapterTier": enc.tier.rawValue,
            "width": CVPixelBufferGetWidth(buffer),
            "height": CVPixelBufferGetHeight(buffer),
            "attachmentYCbCrMatrix": (CVBufferCopyAttachment(buffer, kCVImageBufferYCbCrMatrixKey, nil) as? String) ?? "missing",
            "attachmentPrimaries": (CVBufferCopyAttachment(buffer, kCVImageBufferColorPrimariesKey, nil) as? String) ?? "missing",
            "attachmentTransfer": (CVBufferCopyAttachment(buffer, kCVImageBufferTransferFunctionKey, nil) as? String) ?? "missing",
        ]
    }
}

/// Compact, persistable, inspectable GradingPlan v10 (~40 scalars; NO pixel maps persisted).
/// Shared across live viewfinder, still development, gallery, editor, and export.
public struct GradingPlanV10: Codable, Equatable, Sendable {
    public static let currentVersion: Int = 10

    public var version: Int = GradingPlanV10.currentVersion
    public var lookID: String
    public var sceneRegime: String

    // Immutable SceneProxyMetrics summary
    public var physicalEV100: Float
    public var drStops: Float
    public var diffuseWhiteLinearY: Float
    public var midtoneLinearY: Float
    public var noiseRisk: Float
    public var flareRisk: Float
    public var mixedLightingConfidence: Float
    public var skyConfidence: Float
    public var skinConfidence: Float
    public var foliageConfidence: Float
    public var neutralArchConfidence: Float

    // Upstream Scene-Linear Rec.2020 Parameters (before 65^3 Look LUT)
    public var exposureEV: Float
    public var wbTempShiftMired: Float
    public var wbTintShift: Float
    public var localHighlightRollEV: Float
    public var localShadowOpenEV: Float
    public var skyDensityEV: Float
    public var backlitFaceEV: Float
    public var contrastScale: Float
    public var contrastPivotLog2: Float

    // Look & Downstream Minimal OKLab Finishing Parameters
    public var lookStrength: Float
    public var colorDensityScale: Float
    public var chromaSeparationScale: Float
    public var skySecondaryC: Float
    public var skinSecondaryA: Float
    public var foliageSecondaryH: Float
    public var neutralArchGuard: Float
    public var blackPointOffset: Float
    public var halationStrength: Float
    public var specularBloomStrength: Float
    public var grainScale: Float

    // Still -> Viewfinder reconciliation audit fields (midtone-only; never imports ISP LTM lift!)
    public var reconcileMidtoneDeltaEV: Float
    public var reconcileShadowOpenEV: Float

    public init(
        version: Int = GradingPlanV10.currentVersion,
        lookID: String = DefinitiveLookID.defaultLook.rawValue,
        sceneRegime: String = "balancedDaylight",
        physicalEV100: Float = 10.0,
        drStops: Float = 4.0,
        diffuseWhiteLinearY: Float = 0.85,
        midtoneLinearY: Float = 0.18,
        noiseRisk: Float = 0.0,
        flareRisk: Float = 0.0,
        mixedLightingConfidence: Float = 0.0,
        skyConfidence: Float = 0.0,
        skinConfidence: Float = 0.0,
        foliageConfidence: Float = 0.0,
        neutralArchConfidence: Float = 0.0,
        exposureEV: Float = 0.0,
        wbTempShiftMired: Float = 0.0,
        wbTintShift: Float = 0.0,
        localHighlightRollEV: Float = 0.0,
        localShadowOpenEV: Float = 0.0,
        skyDensityEV: Float = 0.0,
        backlitFaceEV: Float = 0.0,
        contrastScale: Float = 1.0,
        contrastPivotLog2: Float = -2.473931,
        lookStrength: Float = 1.0,
        colorDensityScale: Float = 1.0,
        chromaSeparationScale: Float = 1.0,
        skySecondaryC: Float = 0.0,
        skinSecondaryA: Float = 0.0,
        foliageSecondaryH: Float = 0.0,
        neutralArchGuard: Float = 0.45,
        blackPointOffset: Float = 0.0,
        halationStrength: Float = 0.0,
        specularBloomStrength: Float = 0.0,
        grainScale: Float = 0.0,
        reconcileMidtoneDeltaEV: Float = 0.0,
        reconcileShadowOpenEV: Float = 0.0
    ) {
        self.version = version
        self.lookID = lookID
        self.sceneRegime = sceneRegime
        self.physicalEV100 = physicalEV100
        self.drStops = drStops
        self.diffuseWhiteLinearY = diffuseWhiteLinearY
        self.midtoneLinearY = midtoneLinearY
        self.noiseRisk = noiseRisk
        self.flareRisk = flareRisk
        self.mixedLightingConfidence = mixedLightingConfidence
        self.skyConfidence = skyConfidence
        self.skinConfidence = skinConfidence
        self.foliageConfidence = foliageConfidence
        self.neutralArchConfidence = neutralArchConfidence
        self.exposureEV = exposureEV
        self.wbTempShiftMired = wbTempShiftMired
        self.wbTintShift = wbTintShift
        self.localHighlightRollEV = localHighlightRollEV
        self.localShadowOpenEV = localShadowOpenEV
        self.skyDensityEV = skyDensityEV
        self.backlitFaceEV = backlitFaceEV
        self.contrastScale = contrastScale
        self.contrastPivotLog2 = contrastPivotLog2
        self.lookStrength = lookStrength
        self.colorDensityScale = colorDensityScale
        self.chromaSeparationScale = chromaSeparationScale
        self.skySecondaryC = skySecondaryC
        self.skinSecondaryA = skinSecondaryA
        self.foliageSecondaryH = foliageSecondaryH
        self.neutralArchGuard = neutralArchGuard
        self.blackPointOffset = blackPointOffset
        self.halationStrength = halationStrength
        self.specularBloomStrength = specularBloomStrength
        self.grainScale = grainScale
        self.reconcileMidtoneDeltaEV = reconcileMidtoneDeltaEV
        self.reconcileShadowOpenEV = reconcileShadowOpenEV
    }

    public static func neutral(for look: DefinitiveLookID, physicalEV100: Float = 8.0) -> GradingPlanV10 {
        GradingPlanV10(
            version: GradingPlanV10.currentVersion,
            lookID: look.rawValue,
            sceneRegime: "balancedDaylight",
            physicalEV100: physicalEV100,
            drStops: 5.0,
            diffuseWhiteLinearY: 0.85,
            midtoneLinearY: 0.18,
            noiseRisk: 0.0,
            flareRisk: 0.0,
            mixedLightingConfidence: 0.0,
            skyConfidence: 0.0,
            skinConfidence: 0.0,
            foliageConfidence: 0.0,
            neutralArchConfidence: 0.5,
            exposureEV: 0.0,
            wbTempShiftMired: 0.0,
            wbTintShift: 0.0,
            localHighlightRollEV: 0.0,
            localShadowOpenEV: 0.0,
            skyDensityEV: 0.0,
            backlitFaceEV: 0.0,
            contrastScale: 1.0,
            contrastPivotLog2: log2(0.18),
            lookStrength: 1.0,
            colorDensityScale: 1.0,
            chromaSeparationScale: 1.0,
            skySecondaryC: 0.0,
            skinSecondaryA: 0.0,
            foliageSecondaryH: 0.0,
            neutralArchGuard: 0.85,
            blackPointOffset: 0.0,
            halationStrength: 0.0,
            specularBloomStrength: 0.0,
            grainScale: 0.0,
            reconcileMidtoneDeltaEV: 0.0,
            reconcileShadowOpenEV: 0.0
        )
    }
}

/// Frozen at exact shutter press on the live viewfinder; reconciles first RAW still midtone EV only.
public struct FrozenCapturePlanV10: Codable, Equatable, Sendable {
    public var schemaVersion: Int = 1
    public var activeLookID: String
    public var frozenPlan: GradingPlanV10
    public var vfMidtoneLinearY: Float
    /// Read-only Gate E telemetry (NEVER drives still shadow lift!).
    public var vfP10LinearY: Float
    public var vfP90LinearY: Float
    public var vfDynamicRangeStops: Float
    public var vfCCT: Float
    public var vfTint: Float
    public var vfPhysicalEV100: Float
    public var vfUserEV: Float
    public var previewEncoding: VideoColorEncodingV9
    public var previewPTS: Double

    public init(
        schemaVersion: Int = 1,
        activeLookID: String,
        frozenPlan: GradingPlanV10,
        vfMidtoneLinearY: Float,
        vfP10LinearY: Float = 0.03,
        vfP90LinearY: Float = 0.65,
        vfDynamicRangeStops: Float = 4.4,
        vfCCT: Float = 5500,
        vfTint: Float = 0,
        vfPhysicalEV100: Float = 10,
        vfUserEV: Float = 0,
        previewEncoding: VideoColorEncodingV9 = .displayP3SDR,
        previewPTS: Double = 0
    ) {
        self.schemaVersion = schemaVersion
        self.activeLookID = activeLookID
        self.frozenPlan = frozenPlan
        self.vfMidtoneLinearY = vfMidtoneLinearY
        self.vfP10LinearY = vfP10LinearY
        self.vfP90LinearY = vfP90LinearY
        self.vfDynamicRangeStops = vfDynamicRangeStops
        self.vfCCT = vfCCT
        self.vfTint = vfTint
        self.vfPhysicalEV100 = vfPhysicalEV100
        self.vfUserEV = vfUserEV
        self.previewEncoding = previewEncoding
        self.previewPTS = previewPTS
    }
}

/// Exact `BCPERF v=1` structured performance & total-process-memory logger matching
/// `07_verification/harness/gate_F_perf.py`.
enum BCPERFLogger {
    enum Stage: String {
        case vfFrame        = "vf_frame"
        case vfPlanUpdate   = "vf_plan_update"
        case shutterToThumb = "shutter_to_thumb"
        case rawDecode      = "raw_decode"
        case systemB        = "systemB"
        case systemC        = "systemC"
        case exportHEIF10   = "export_heif10"
        case exportJPEG     = "export_jpeg"
        case galleryThumb   = "gallery_thumb"
        case galleryDetail  = "gallery_detail"
        case editorSlider   = "editor_slider"
    }

    private static let log = Logger(subsystem: "bettercam", category: "perf")
    private static let lock = NSLock()
    private static var recentLines: [String] = []
    private static var vfCounter: Int = 0

    static func memoryMB() -> (rssMB: Double, physFootprintMB: Double) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return (0, 0) }
        return (Double(info.resident_size) / 1_048_576.0, Double(info.phys_footprint) / 1_048_576.0)
    }

    /// Emits exact `BCPERF v=1 stage=<name> ms=<float> rss_mb=<float> phys_footprint_mb=<float> res=<WxH> engine=<ver>`.
    static func emit(
        stage: Stage,
        ms: Double,
        width: Int,
        height: Int,
        engine: String = DefinitiveEngine.version,
        sampleEvery: Int = 1
    ) {
        if sampleEvery > 1 {
            let take: Bool = lock.withLock {
                vfCounter &+= 1
                return (vfCounter % sampleEvery) == 0
            }
            guard take else { return }
        }
        let mem = memoryMB()
        let line = String(
            format: "BCPERF v=1 stage=%@ ms=%.2f rss_mb=%.1f phys_footprint_mb=%.1f res=%dx%d engine=%@",
            stage.rawValue, max(0, ms), max(0, mem.rssMB), max(0, mem.physFootprintMB),
            max(0, width), max(0, height), engine
        )
        log.notice("\(line, privacy: .public)")
        lock.withLock {
            recentLines.append(line)
            if recentLines.count > 120 { recentLines.removeFirst(recentLines.count - 120) }
        }
    }

    static func snapshotRecentLines() -> [String] {
        lock.withLock { recentLines }
    }
}

/// Top-level runtime feature flag & version identity for BetterCam Definitive (`engine = 9`).
enum DefinitiveEngine {
    static let version = "9.0-definitive"
    static let engineID = 9
    static let planVersion = 10

    static var compiledDefinitiveBuild: Bool {
        #if BETTERCAM_DEFINITIVE
        return true
        #else
        return false
        #endif
    }

    static var isActive: Bool {
        if compiledDefinitiveBuild {
            return !UserDefaults.standard.bool(forKey: "definitive-force-off")
        }
        return UserDefaults.standard.string(forKey: "render-engine")?.lowercased() == "v9"
    }

    static var hudBadge: String {
        compiledDefinitiveBuild ? "V9 PRO" : "V9"
    }

    static func warm() {
        DefinitiveTechnicalIQEngine.warm()
        DefinitiveGradingEngine.warm()
        BayerBurstEngine.warmAsync()
    }

    static func purgeMemory() {
        DefinitiveTechnicalIQEngine.purgeMemory()
        DefinitiveGradingEngine.purgeMemory()
    }
}

// =============================================================================
// Optical Physics & BetterCam v18 Cinema Drama Contracts
// =============================================================================

/// Metal-aligned optical physics uniform configuration shared across System B / System C
/// cinema optical shaders (MTF roll-off, subtractive density, linear bloom, film halation,
/// atmospheric depth haze, and organic film grain).
///
/// Exact MSL struct layout (copy verbatim into Metal shaders — 64 bytes, 16-byte aligned):
/// ```metal
/// struct OpticalPhysicsConfig {
///     float  mtfHighFreqSoften;          // offset  0 (4B)  [default 0.28, range 0.0...0.6]
///     float  mtfMidFreqBoost;            // offset  4 (4B)  [default 0.18, range 0.0...0.4]
///     float  subtractiveDensityStrength; // offset  8 (4B)  [default 0.35, range 0.0...0.7]
///     float  linearBloomStrength;        // offset 12 (4B)  [default 0.08, range 0.0...0.25]
///     float  linearBloomThreshold;       // offset 16 (4B)  [default 0.85]
///     float  halationStrength;           // offset 20 (4B)  [default 0.18, unlocked for all looks]
///     float  halationThreshold;          // offset 24 (4B)  [default 1.05]
///     float  depthHazeStrength;          // offset 28 (4B)  [default 0.12, range 0.0...0.35]
///     float3 depthHazeTint;              // offset 32 (16B, 16-byte aligned; default float3(0.86, 0.92, 1.00))
///     float  grainStrength;              // offset 48 (4B)  [default 0.22]
///     float  _pad0;                      // offset 52 (4B)
///     float  _pad1;                      // offset 56 (4B)
///     float  _pad2;                      // offset 60 (4B)
/// }; // sizeof == 64, alignof == 16
/// ```
public struct OpticalPhysicsConfig: Equatable, Sendable, Codable {
    public var mtfHighFreqSoften: Float
    public var mtfMidFreqBoost: Float
    public var subtractiveDensityStrength: Float
    public var linearBloomStrength: Float
    public var linearBloomThreshold: Float
    public var halationStrength: Float
    public var halationThreshold: Float
    public var depthHazeStrength: Float
    public var depthHazeTint: SIMD3<Float>
    public var grainStrength: Float
    private var _pad0: Float = 0.0
    private var _pad1: Float = 0.0
    private var _pad2: Float = 0.0

    public static let `default` = OpticalPhysicsConfig()
    public static let defaultConfig = OpticalPhysicsConfig()

    /// Neutral optical bypass configuration (all effect strengths 0.0).
    public static let bypass = OpticalPhysicsConfig(
        mtfHighFreqSoften: 0.0,
        mtfMidFreqBoost: 0.0,
        subtractiveDensityStrength: 0.0,
        linearBloomStrength: 0.0,
        linearBloomThreshold: 0.85,
        halationStrength: 0.0,
        halationThreshold: 1.05,
        depthHazeStrength: 0.0,
        depthHazeTint: SIMD3<Float>(0.86, 0.92, 1.00),
        grainStrength: 0.0
    )

    /// BetterCam v18 Cinema Drama optical bypass (zero DoG MTF so System B hits zero-copy auto-bypass).
    public static let v18Bypass = OpticalPhysicsConfig(
        mtfHighFreqSoften: 0.0,
        mtfMidFreqBoost: 0.0,
        subtractiveDensityStrength: 0.0,
        linearBloomStrength: 0.0,
        linearBloomThreshold: 0.85,
        halationStrength: 0.0,
        halationThreshold: 1.05,
        depthHazeStrength: 0.0,
        depthHazeTint: SIMD3<Float>(0.86, 0.92, 1.00),
        grainStrength: 0.0
    )

    public init(
        mtfHighFreqSoften: Float = 0.28,
        mtfMidFreqBoost: Float = 0.18,
        subtractiveDensityStrength: Float = 0.35,
        linearBloomStrength: Float = 0.08,
        linearBloomThreshold: Float = 0.85,
        halationStrength: Float = 0.18,
        halationThreshold: Float = 1.05,
        depthHazeStrength: Float = 0.12,
        depthHazeTint: SIMD3<Float> = SIMD3<Float>(0.86, 0.92, 1.00),
        grainStrength: Float = 0.22
    ) {
        self.mtfHighFreqSoften = mtfHighFreqSoften
        self.mtfMidFreqBoost = mtfMidFreqBoost
        self.subtractiveDensityStrength = subtractiveDensityStrength
        self.linearBloomStrength = linearBloomStrength
        self.linearBloomThreshold = linearBloomThreshold
        self.halationStrength = halationStrength
        self.halationThreshold = halationThreshold
        self.depthHazeStrength = depthHazeStrength
        self.depthHazeTint = depthHazeTint
        self.grainStrength = grainStrength
        self._pad0 = 0.0
        self._pad1 = 0.0
        self._pad2 = 0.0
    }

    /// Returns a copy clamped to documented safe optical bounds with non-finite values replaced by defaults.
    public func clamped() -> OpticalPhysicsConfig {
        func cl(_ v: Float, _ lo: Float, _ hi: Float, fallback: Float) -> Float {
            guard v.isFinite else { return fallback }
            return min(max(v, lo), hi)
        }
        return OpticalPhysicsConfig(
            mtfHighFreqSoften: cl(mtfHighFreqSoften, 0.0, 0.6, fallback: 0.28),
            mtfMidFreqBoost: cl(mtfMidFreqBoost, 0.0, 0.4, fallback: 0.18),
            subtractiveDensityStrength: cl(subtractiveDensityStrength, 0.0, 0.7, fallback: 0.35),
            linearBloomStrength: cl(linearBloomStrength, 0.0, 0.25, fallback: 0.08),
            linearBloomThreshold: cl(linearBloomThreshold, 0.25, 4.0, fallback: 0.85),
            halationStrength: cl(halationStrength, 0.0, 0.6, fallback: 0.18),
            halationThreshold: cl(halationThreshold, 0.5, 4.0, fallback: 1.05),
            depthHazeStrength: cl(depthHazeStrength, 0.0, 0.35, fallback: 0.12),
            depthHazeTint: SIMD3<Float>(
                cl(depthHazeTint.x, 0.0, 2.0, fallback: 0.86),
                cl(depthHazeTint.y, 0.0, 2.0, fallback: 0.92),
                cl(depthHazeTint.z, 0.0, 2.0, fallback: 1.00)
            ),
            grainStrength: cl(grainStrength, 0.0, 1.0, fallback: 0.22)
        )
    }

    /// Runtime check verifying Swift `MemoryLayout` matches the 64-byte MSL struct layout verbatim.
    public static func verifyMetalLayout() -> Bool {
        MemoryLayout<OpticalPhysicsConfig>.size == 64
            && MemoryLayout<OpticalPhysicsConfig>.stride == 64
            && MemoryLayout<OpticalPhysicsConfig>.alignment == 16
            && MemoryLayout<OpticalPhysicsConfig>.offset(of: \.mtfHighFreqSoften) == 0
            && MemoryLayout<OpticalPhysicsConfig>.offset(of: \.mtfMidFreqBoost) == 4
            && MemoryLayout<OpticalPhysicsConfig>.offset(of: \.subtractiveDensityStrength) == 8
            && MemoryLayout<OpticalPhysicsConfig>.offset(of: \.linearBloomStrength) == 12
            && MemoryLayout<OpticalPhysicsConfig>.offset(of: \.linearBloomThreshold) == 16
            && MemoryLayout<OpticalPhysicsConfig>.offset(of: \.halationStrength) == 20
            && MemoryLayout<OpticalPhysicsConfig>.offset(of: \.halationThreshold) == 24
            && MemoryLayout<OpticalPhysicsConfig>.offset(of: \.depthHazeStrength) == 28
            && MemoryLayout<OpticalPhysicsConfig>.offset(of: \.depthHazeTint) == 32
            && MemoryLayout<OpticalPhysicsConfig>.offset(of: \.grainStrength) == 48
            && MemoryLayout<OpticalPhysicsConfig>.offset(of: \._pad0) == 52
            && MemoryLayout<OpticalPhysicsConfig>.offset(of: \._pad1) == 56
            && MemoryLayout<OpticalPhysicsConfig>.offset(of: \._pad2) == 60
    }

    private enum CodingKeys: String, CodingKey {
        case mtfHighFreqSoften
        case mtfMidFreqBoost
        case subtractiveDensityStrength
        case linearBloomStrength
        case linearBloomThreshold
        case halationStrength
        case halationThreshold
        case depthHazeStrength
        case depthHazeTint
        case grainStrength
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = OpticalPhysicsConfig.default
        self.init(
            mtfHighFreqSoften: try c.decodeIfPresent(Float.self, forKey: .mtfHighFreqSoften) ?? d.mtfHighFreqSoften,
            mtfMidFreqBoost: try c.decodeIfPresent(Float.self, forKey: .mtfMidFreqBoost) ?? d.mtfMidFreqBoost,
            subtractiveDensityStrength: try c.decodeIfPresent(Float.self, forKey: .subtractiveDensityStrength) ?? d.subtractiveDensityStrength,
            linearBloomStrength: try c.decodeIfPresent(Float.self, forKey: .linearBloomStrength) ?? d.linearBloomStrength,
            linearBloomThreshold: try c.decodeIfPresent(Float.self, forKey: .linearBloomThreshold) ?? d.linearBloomThreshold,
            halationStrength: try c.decodeIfPresent(Float.self, forKey: .halationStrength) ?? d.halationStrength,
            halationThreshold: try c.decodeIfPresent(Float.self, forKey: .halationThreshold) ?? d.halationThreshold,
            depthHazeStrength: try c.decodeIfPresent(Float.self, forKey: .depthHazeStrength) ?? d.depthHazeStrength,
            depthHazeTint: try c.decodeIfPresent(SIMD3<Float>.self, forKey: .depthHazeTint) ?? d.depthHazeTint,
            grainStrength: try c.decodeIfPresent(Float.self, forKey: .grainStrength) ?? d.grainStrength
        )
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(mtfHighFreqSoften, forKey: .mtfHighFreqSoften)
        try c.encode(mtfMidFreqBoost, forKey: .mtfMidFreqBoost)
        try c.encode(subtractiveDensityStrength, forKey: .subtractiveDensityStrength)
        try c.encode(linearBloomStrength, forKey: .linearBloomStrength)
        try c.encode(linearBloomThreshold, forKey: .linearBloomThreshold)
        try c.encode(halationStrength, forKey: .halationStrength)
        try c.encode(halationThreshold, forKey: .halationThreshold)
        try c.encode(depthHazeStrength, forKey: .depthHazeStrength)
        try c.encode(depthHazeTint, forKey: .depthHazeTint)
        try c.encode(grainStrength, forKey: .grainStrength)
    }
}

// =============================================================================
// BetterCam v18 Cinema Drama — Controller Knobs, Grading State & Metal Uniforms
// =============================================================================

/// 10 bounded Resolve Controller MLP output knobs for BetterCam v18 Cinema Drama.
public struct V18ControllerKnobs: Codable, Equatable, Sendable {
    public var ev: Float
    public var contrast: Float
    public var pivot: Float
    public var shLift: Float
    public var wbTemp: Float
    public var skyND: Float
    public var depthNF: Float
    public var subjWin: Float
    public var midVib: Float
    public var subDens: Float

    public static let neutral = V18ControllerKnobs(
        ev: 0.0,
        contrast: 1.0,
        pivot: 0.18,
        shLift: 0.0,
        wbTemp: 0.0,
        skyND: 0.0,
        depthNF: 0.0,
        subjWin: 0.0,
        midVib: 0.0,
        subDens: 0.0
    )

    public init(
        ev: Float = 0.0,
        contrast: Float = 1.0,
        pivot: Float = 0.18,
        shLift: Float = 0.0,
        wbTemp: Float = 0.0,
        skyND: Float = 0.0,
        depthNF: Float = 0.0,
        subjWin: Float = 0.0,
        midVib: Float = 0.0,
        subDens: Float = 0.0
    ) {
        self.ev = ev
        self.contrast = contrast
        self.pivot = pivot
        self.shLift = shLift
        self.wbTemp = wbTemp
        self.skyND = skyND
        self.depthNF = depthNF
        self.subjWin = subjWin
        self.midVib = midVib
        self.subDens = subDens
    }
}

/// Complete, persistable per-frame v18 Cinema Drama grading state (MLP knobs + surgical triggers + darkK).
public struct V18GradingState: Codable, Equatable, Sendable {
    public var lookID: DefinitiveLookID
    public var rawKnobs: V18ControllerKnobs
    public var resolvedKnobs: V18ControllerKnobs
    public var nightCleanMud: Float
    public var halBoost: Float
    public var twiArchEV: Float
    public var fgKeyEV: Float
    public var darkK: Float
    public var p20L: Float
    public var p55L: Float
    public var padTone: Float
    public var padColor: Float
    public var skyFrac: Float
    public var perFrac: Float
    public var diagnosticTag: String
    public var schemaVersion: String? = BetterCamV18Weights.schemaVersion
    public var hasDepthMap: Bool? = nil

    public init(
        lookID: DefinitiveLookID = .defaultLook,
        rawKnobs: V18ControllerKnobs = .neutral,
        resolvedKnobs: V18ControllerKnobs = .neutral,
        nightCleanMud: Float = 0.0,
        halBoost: Float = 1.0,
        twiArchEV: Float = 0.0,
        fgKeyEV: Float = 0.0,
        darkK: Float = 0.0,
        p20L: Float = 0.18,
        p55L: Float = 0.45,
        padTone: Float = 0.0,
        padColor: Float = 0.0,
        skyFrac: Float = 0.0,
        perFrac: Float = 0.0,
        diagnosticTag: String = "neutral",
        schemaVersion: String? = BetterCamV18Weights.schemaVersion,
        hasDepthMap: Bool? = nil
    ) {
        self.lookID = lookID
        self.rawKnobs = rawKnobs
        self.resolvedKnobs = resolvedKnobs
        self.nightCleanMud = nightCleanMud
        self.halBoost = halBoost
        self.twiArchEV = twiArchEV
        self.fgKeyEV = fgKeyEV
        self.darkK = darkK
        self.p20L = p20L
        self.p55L = p55L
        self.padTone = padTone
        self.padColor = padColor
        self.skyFrac = skyFrac
        self.perFrac = perFrac
        self.diagnosticTag = diagnosticTag
        self.schemaVersion = schemaVersion
        self.hasDepthMap = hasDepthMap
    }

    public func matchesStillCache(
        look: DefinitiveLookID,
        padTone: Float,
        padColor: Float,
        hasDepthMap currentHasDepthMap: Bool,
        userEV: Double,
        userWarmth: Double,
        userContrast: Double,
        userSaturation: Double,
        userHighlights: Double,
        userShadows: Double,
        userSky: Double
    ) -> Bool {
        schemaVersion == BetterCamV18Weights.schemaVersion
            && hasDepthMap == currentHasDepthMap
            && lookID == look
            && abs(self.padTone - padTone) < 1e-4
            && abs(self.padColor - padColor) < 1e-4
            && abs(userEV) < 1e-4
            && abs(userWarmth) < 1e-4
            && abs(userContrast) < 1e-4
            && abs(userSaturation - 1.0) < 1e-4
            && abs(userHighlights) < 1e-4
            && abs(userShadows) < 1e-4
            && abs(userSky) < 1e-4
    }

    public static func neutral(
        for look: DefinitiveLookID,
        padTone: Float = 0.0,
        padColor: Float = 0.0
    ) -> V18GradingState {
        let profile = look.stockProfile
        var resolved = V18ControllerKnobs.neutral
        resolved.ev = (look.isNeutral ? 0.0 : (profile.evBias + BetterCamV18Weights.rawMeteringTrimEV)) + padTone * 0.34
        resolved.contrast = min(max(1.0 - padTone * 0.14, 0.92), 1.42)
        resolved.shLift = min(max(padTone * 0.25, 0.0), 0.95)
        return V18GradingState(
            lookID: look,
            rawKnobs: .neutral,
            resolvedKnobs: resolved,
            nightCleanMud: 0.0,
            halBoost: look.isNeutral ? 0.0 : 1.0,
            twiArchEV: 0.0,
            fgKeyEV: 0.0,
            darkK: 0.0,
            p20L: 0.18,
            p55L: 0.45,
            padTone: padTone,
            padColor: padColor,
            skyFrac: 0.0,
            perFrac: 0.0,
            diagnosticTag: look.isNeutral ? "neutral-p3" : "neutral"
        )
    }
}

/// Exact 544-byte, 16-byte-aligned Metal uniform struct carrying a single v18 film stock profile.
///
/// Exact MSL struct layout:
/// ```metal
/// struct V18StockUniforms {
///     uint   isMono;              // offset   0
///     float  evBias;              // offset   4
///     float  darkKMax;            // offset   8
///     float  hiPopStrength;       // offset  12
///     float  splitToneScale;      // offset  16
///     float  subtractiveDensity;  // offset  20
///     float  satKnee;             // offset  24
///     float  satSpan;             // offset  28
///     float  blueSkyDensity;      // offset  32
///     float  blueSkyHueRad;       // offset  36
///     float  midClarity;          // offset  40
///     float  fineAcutance;        // offset  44
///     float  grainStrength;       // offset  48
///     float  satBoostFactor;      // offset  52
///     float  subDensityCoeff;     // offset  56
///     float  hiDesatCoeff;        // offset  60
///     float4 bwRGBMix;            // offset  64 (16B)
///     float4 colorSlice[6];       // offset  80 (96B: .x=dL, .y=cMult, .z=dHRad, .w=0)
///     float4 tetraVertices[6];    // offset 176 (96B: .xyz=R,G,B,C,M,Y, .w=0)
///     float4 knotsRGBA[17];       // offset 272 (272B: .x=knotsR, .y=knotsG, .z=knotsB, .w=bwKnots)
/// }; // sizeof == 544, alignof == 16
/// ```
public struct V18StockUniforms: Sendable {
    public var isMono: UInt32
    public var evBias: Float
    public var darkKMax: Float
    public var hiPopStrength: Float
    public var splitToneScale: Float
    public var subtractiveDensity: Float
    public var satKnee: Float
    public var satSpan: Float
    public var blueSkyDensity: Float
    public var blueSkyHueRad: Float
    public var midClarity: Float
    public var fineAcutance: Float
    public var grainStrength: Float
    public var satBoostFactor: Float
    public var subDensityCoeff: Float
    public var hiDesatCoeff: Float

    public var bwRGBMix: SIMD4<Float>
    public var colorSlice: (
        SIMD4<Float>, SIMD4<Float>, SIMD4<Float>,
        SIMD4<Float>, SIMD4<Float>, SIMD4<Float>
    )
    public var tetraVertices: (
        SIMD4<Float>, SIMD4<Float>, SIMD4<Float>,
        SIMD4<Float>, SIMD4<Float>, SIMD4<Float>
    )
    public var knotsRGBA: (
        SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>,
        SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>,
        SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>,
        SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>,
        SIMD4<Float>
    )

    public init(profile: V18StockProfile) {
        self.isMono = profile.isMono ? 1 : 0
        self.evBias = profile.evBias
        self.darkKMax = profile.darkKMax
        self.hiPopStrength = profile.hiPopStrength
        self.splitToneScale = profile.splitToneScale
        self.subtractiveDensity = profile.subtractiveDensity
        self.satKnee = profile.satKnee
        self.satSpan = profile.satSpan
        self.blueSkyDensity = profile.blueSkyDensity
        self.blueSkyHueRad = profile.blueSkyHueRad
        self.midClarity = profile.midClarity
        self.fineAcutance = profile.fineAcutance
        self.grainStrength = profile.grainStrength
        self.satBoostFactor = profile.printEngine.satBoostFactor
        self.subDensityCoeff = profile.printEngine.subDensityCoeff
        self.hiDesatCoeff = profile.printEngine.hiDesatCoeff

        self.bwRGBMix = SIMD4<Float>(profile.bwRGBMix.x, profile.bwRGBMix.y, profile.bwRGBMix.z, 0.0)

        func slice(_ i: Int) -> SIMD4<Float> {
            let dL = i < profile.colorSliceDL.count ? profile.colorSliceDL[i] : 0.0
            let cMult = i < profile.colorSliceCMult.count ? profile.colorSliceCMult[i] : 1.0
            let dHRad = i < profile.colorSliceDHRad.count ? profile.colorSliceDHRad[i] : 0.0
            return SIMD4<Float>(dL, cMult, dHRad, 0.0)
        }
        self.colorSlice = (slice(0), slice(1), slice(2), slice(3), slice(4), slice(5))

        func vertex(_ i: Int) -> SIMD4<Float> {
            guard i < profile.printEngine.tetraVertices.count else { return SIMD4<Float>(0, 0, 0, 0) }
            let v = profile.printEngine.tetraVertices[i]
            return SIMD4<Float>(v.x, v.y, v.z, 0.0)
        }
        self.tetraVertices = (vertex(0), vertex(1), vertex(2), vertex(3), vertex(4), vertex(5))

        func knot(_ i: Int) -> SIMD4<Float> {
            let linear = Float(i) / 16.0
            let r = i < profile.printEngine.knotsR.count ? profile.printEngine.knotsR[i] : linear
            let g = i < profile.printEngine.knotsG.count ? profile.printEngine.knotsG[i] : linear
            let b = i < profile.printEngine.knotsB.count ? profile.printEngine.knotsB[i] : linear
            let w = i < profile.bwKnots.count ? profile.bwKnots[i] : linear
            return SIMD4<Float>(r, g, b, w)
        }
        self.knotsRGBA = (
            knot(0), knot(1), knot(2), knot(3),
            knot(4), knot(5), knot(6), knot(7),
            knot(8), knot(9), knot(10), knot(11),
            knot(12), knot(13), knot(14), knot(15),
            knot(16)
        )
    }

    /// Runtime check verifying Swift `MemoryLayout` matches the 544-byte MSL struct layout verbatim.
    @discardableResult
    public static func verifyMetalLayout() -> Bool {
        MemoryLayout<V18StockUniforms>.size == 544
            && MemoryLayout<V18StockUniforms>.stride == 544
            && MemoryLayout<V18StockUniforms>.alignment == 16
            && MemoryLayout<V18StockUniforms>.offset(of: \.isMono) == 0
            && MemoryLayout<V18StockUniforms>.offset(of: \.evBias) == 4
            && MemoryLayout<V18StockUniforms>.offset(of: \.darkKMax) == 8
            && MemoryLayout<V18StockUniforms>.offset(of: \.hiPopStrength) == 12
            && MemoryLayout<V18StockUniforms>.offset(of: \.splitToneScale) == 16
            && MemoryLayout<V18StockUniforms>.offset(of: \.subtractiveDensity) == 20
            && MemoryLayout<V18StockUniforms>.offset(of: \.satKnee) == 24
            && MemoryLayout<V18StockUniforms>.offset(of: \.satSpan) == 28
            && MemoryLayout<V18StockUniforms>.offset(of: \.blueSkyDensity) == 32
            && MemoryLayout<V18StockUniforms>.offset(of: \.blueSkyHueRad) == 36
            && MemoryLayout<V18StockUniforms>.offset(of: \.midClarity) == 40
            && MemoryLayout<V18StockUniforms>.offset(of: \.fineAcutance) == 44
            && MemoryLayout<V18StockUniforms>.offset(of: \.grainStrength) == 48
            && MemoryLayout<V18StockUniforms>.offset(of: \.satBoostFactor) == 52
            && MemoryLayout<V18StockUniforms>.offset(of: \.subDensityCoeff) == 56
            && MemoryLayout<V18StockUniforms>.offset(of: \.hiDesatCoeff) == 60
            && MemoryLayout<V18StockUniforms>.offset(of: \.bwRGBMix) == 64
            && MemoryLayout<V18StockUniforms>.offset(of: \.colorSlice) == 80
            && MemoryLayout<V18StockUniforms>.offset(of: \.tetraVertices) == 176
            && MemoryLayout<V18StockUniforms>.offset(of: \.knotsRGBA) == 272
    }
}

/// Exact 160-byte, 16-byte-aligned Metal uniform struct carrying per-frame v18 knobs, geometry, and flags.
///
/// Exact MSL struct layout:
/// ```metal
/// struct V18FrameUniforms {
///     float4 resolved0;     // offset   0: (ev, contrast, pivot, shLift)
///     float4 resolved1;     // offset  16: (wbTemp, skyND, depthNF, subjWin)
///     float4 resolved2;     // offset  32: (midVib, subDens, nightCleanMud, halBoost)
///     float4 resolved3;     // offset  48: (twiArchEV, fgKeyEV, darkK, padColor)
///     float4 userAdjust;    // offset  64: (userSaturation, userHighlights, padTone, viewfinderContrastScale)
///     float4 vfTransform;   // offset  80: (cropFactor, srcWidth, srcHeight, aspectScaleHint)
///     uint4  tileGeom;      // offset  96: (fullWidth, fullHeight, tileOriginX, tileOriginY)
///     uint4  tileCrop;      // offset 112: (tileCropX0, tileCropY0, outWidth, outHeight)
///     uint4  flagsAndSeed;  // offset 128: (grainSeed, flagsBitmask, isBiPlanarYUV, videoMatrix)
///     uint4  videoEncoding; // offset 144: (videoRange, videoPrimaries, videoTransfer, adapterTier)
/// }; // sizeof == 160, alignof == 16
/// ```
public struct V18FrameUniforms: Sendable {
    public static let flagEnableGrain: UInt32           = 1 << 0
    public static let flagHasSkyMask: UInt32            = 1 << 1
    public static let flagHasDepthMap: UInt32           = 1 << 2
    public static let flagHasPersonMask: UInt32         = 1 << 3
    public static let flagIsViewfinder: UInt32          = 1 << 4
    public static let flagIsHLG10: UInt32               = 1 << 5
    public static let flagEnableClarityAcutance: UInt32 = 1 << 6
    public static let flagBypassUserPad: UInt32         = 1 << 7
    public static let flagIsNeutral: UInt32             = 1 << 8

    public var resolved0: SIMD4<Float>
    public var resolved1: SIMD4<Float>
    public var resolved2: SIMD4<Float>
    public var resolved3: SIMD4<Float>
    public var userAdjust: SIMD4<Float>
    public var vfTransform: SIMD4<Float>
    public var tileGeom: SIMD4<UInt32>
    public var tileCrop: SIMD4<UInt32>
    public var flagsAndSeed: SIMD4<UInt32>
    public var videoEncoding: SIMD4<UInt32>

    public init(
        resolved0: SIMD4<Float> = SIMD4<Float>(0.0, 1.0, 0.18, 0.0),
        resolved1: SIMD4<Float> = SIMD4<Float>(0.0, 0.0, 0.0, 0.0),
        resolved2: SIMD4<Float> = SIMD4<Float>(0.0, 0.0, 0.0, 1.0),
        resolved3: SIMD4<Float> = SIMD4<Float>(0.0, 0.0, 0.0, 0.0),
        userAdjust: SIMD4<Float> = SIMD4<Float>(1.0, 0.0, 0.0, 0.85),
        vfTransform: SIMD4<Float> = SIMD4<Float>(1.0, 0.0, 0.0, 0.0),
        tileGeom: SIMD4<UInt32> = SIMD4<UInt32>(0, 0, 0, 0),
        tileCrop: SIMD4<UInt32> = SIMD4<UInt32>(0, 0, 0, 0),
        flagsAndSeed: SIMD4<UInt32> = SIMD4<UInt32>(1337, 0, 0, 0),
        videoEncoding: SIMD4<UInt32> = SIMD4<UInt32>(0, 1, 0, 2)
    ) {
        self.resolved0 = resolved0
        self.resolved1 = resolved1
        self.resolved2 = resolved2
        self.resolved3 = resolved3
        self.userAdjust = userAdjust
        self.vfTransform = vfTransform
        self.tileGeom = tileGeom
        self.tileCrop = tileCrop
        self.flagsAndSeed = flagsAndSeed
        self.videoEncoding = videoEncoding
    }

    /// Runtime check verifying Swift `MemoryLayout` matches the 160-byte MSL struct layout verbatim.
    @discardableResult
    public static func verifyMetalLayout() -> Bool {
        MemoryLayout<V18FrameUniforms>.size == 160
            && MemoryLayout<V18FrameUniforms>.stride == 160
            && MemoryLayout<V18FrameUniforms>.alignment == 16
            && MemoryLayout<V18FrameUniforms>.offset(of: \.resolved0) == 0
            && MemoryLayout<V18FrameUniforms>.offset(of: \.resolved1) == 16
            && MemoryLayout<V18FrameUniforms>.offset(of: \.resolved2) == 32
            && MemoryLayout<V18FrameUniforms>.offset(of: \.resolved3) == 48
            && MemoryLayout<V18FrameUniforms>.offset(of: \.userAdjust) == 64
            && MemoryLayout<V18FrameUniforms>.offset(of: \.vfTransform) == 80
            && MemoryLayout<V18FrameUniforms>.offset(of: \.tileGeom) == 96
            && MemoryLayout<V18FrameUniforms>.offset(of: \.tileCrop) == 112
            && MemoryLayout<V18FrameUniforms>.offset(of: \.flagsAndSeed) == 128
            && MemoryLayout<V18FrameUniforms>.offset(of: \.videoEncoding) == 144
    }
}
