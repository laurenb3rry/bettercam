import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import Metal
import os

// =============================================================================
// BetterCam Definitive — Protected System B: Technical Image Quality Engine
// =============================================================================
// Owns EXCLUSIVELY:
//   1. Clean scene-linear Extended Rec.2020 (D65) RAW decode (CIRAWFilter, LTM=0,
//      boost=0, sharpness=0, detail=0, EDR=0, single BaselineExposure+captureBias)
//   2. ISO-gated technical luminance & chroma noise reduction
//   3. Scene-linear 2-level separable DoG optical MTF shaping
//      (5-tap fine sigma=0.85 + 11-tap mid sigma=2.40 on Rec.2020 luminance Y,
//       governed by `OpticalPhysicsConfig`, auto-bypassed at ISO >= 6400 or crop >= 1.55x)
//   4. Standalone neutral diagnostic render path (ZERO System C creative grading)
//      for independent Gate-A sharpness/MTF50/noise verification
//   5. 3-shot LRU cached 2400px linear Rec.2020 GPU guide texture for instant editor drags
//
// Output Boundary (System B -> System C):
//   - Color space: Extended Linear Rec.2020 (D65), gamma = 1.0
//   - Range: Signed unbounded Float16/Float32 (negative wide-gamut preserved!)
//   - Reference: 0.18 middle gray
//   - Tile overlap: 16 px nominal / 24 px safety margin (< 36 MB @ 48MP)
// =============================================================================

/// RAW decode policy controlling CIRAWFilter tone curve, EDR headroom, and System B Display-Prep/MicroDeconv.
enum RawDecodeMode: Int, Codable, Hashable, Sendable {
    /// Single-stage CIRAWFilter Display P3 Neutral (boost=1.0, shBoost=0.0, ltm=0.0, edr=0.0, NO Display-Prep).
    case neutralDisplay = 0
    /// Legacy v18 Cinema Drama stocks (Drama/Deep/Editorial/Silver): boost=0.0, edr=1.0 + Display-Prep.
    case linearV18 = 1
    /// Pure scene-linear Extended Rec.2020 for Layer 3 (`BetterCamColorist.mlpackage`): boost=0.0, edr=1.0, NO Display-Prep.
    case sceneLinearPure = 2
}

/// Exact immutable metadata emitted by System B's clean RAW decoder.
struct TechnicalDecodeMetadata: Codable, Equatable, Sendable {
    let isProRAW: Bool
    let isSystemABayer: Bool
    let nativeWidth: Int
    let nativeHeight: Int
    let iso: Float
    let exposureTimeSec: Double
    let fNumber: Float
    let focalLengthMM: Float
    let physicalEV100: Float
    let savedBaselineExposure: Float
    let appliedCaptureBias: Float
    let neutralTemperature: Float
    let neutralTint: Float
    let decoderVersion: String
    let decodeMode: RawDecodeMode

    init(
        isProRAW: Bool,
        isSystemABayer: Bool = false,
        nativeWidth: Int,
        nativeHeight: Int,
        iso: Float,
        exposureTimeSec: Double,
        fNumber: Float,
        focalLengthMM: Float = 6.76,
        physicalEV100: Float,
        savedBaselineExposure: Float,
        appliedCaptureBias: Float,
        neutralTemperature: Float,
        neutralTint: Float,
        decoderVersion: String,
        decodeMode: RawDecodeMode = .linearV18
    ) {
        self.isProRAW = isProRAW
        self.isSystemABayer = isSystemABayer
        self.nativeWidth = nativeWidth
        self.nativeHeight = nativeHeight
        self.iso = iso
        self.exposureTimeSec = exposureTimeSec
        self.fNumber = fNumber
        self.focalLengthMM = focalLengthMM
        self.physicalEV100 = physicalEV100
        self.savedBaselineExposure = savedBaselineExposure
        self.appliedCaptureBias = appliedCaptureBias
        self.neutralTemperature = neutralTemperature
        self.neutralTint = neutralTint
        self.decoderVersion = decoderVersion
        self.decodeMode = decodeMode
    }

    private enum CodingKeys: String, CodingKey {
        case isProRAW
        case isSystemABayer
        case nativeWidth
        case nativeHeight
        case iso
        case exposureTimeSec
        case fNumber
        case focalLengthMM
        case physicalEV100
        case savedBaselineExposure
        case appliedCaptureBias
        case neutralTemperature
        case neutralTint
        case decoderVersion
        case decodeMode
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.isProRAW = try c.decode(Bool.self, forKey: .isProRAW)
        self.isSystemABayer = try c.decodeIfPresent(Bool.self, forKey: .isSystemABayer) ?? false
        self.nativeWidth = try c.decode(Int.self, forKey: .nativeWidth)
        self.nativeHeight = try c.decode(Int.self, forKey: .nativeHeight)
        self.iso = try c.decode(Float.self, forKey: .iso)
        self.exposureTimeSec = try c.decode(Double.self, forKey: .exposureTimeSec)
        self.fNumber = try c.decode(Float.self, forKey: .fNumber)
        self.focalLengthMM = try c.decodeIfPresent(Float.self, forKey: .focalLengthMM) ?? 6.76
        self.physicalEV100 = try c.decode(Float.self, forKey: .physicalEV100)
        self.savedBaselineExposure = try c.decode(Float.self, forKey: .savedBaselineExposure)
        self.appliedCaptureBias = try c.decode(Float.self, forKey: .appliedCaptureBias)
        self.neutralTemperature = try c.decode(Float.self, forKey: .neutralTemperature)
        self.neutralTint = try c.decode(Float.self, forKey: .neutralTint)
        self.decoderVersion = try c.decode(String.self, forKey: .decoderVersion)
        self.decodeMode = try c.decodeIfPresent(RawDecodeMode.self, forKey: .decodeMode) ?? .linearV18
    }
}

/// System B configuration (locked with @recovery; directly tunable after Gate-A finalization).
struct TechnicalIQConfig: Equatable, Sendable {
    var enableTechnicalNR: Bool = true
    /// Enables 2-level separable DoG optical MTF shaping (kept as `enableDetailRestoration` for caller compatibility).
    var enableDetailRestoration: Bool = true
    /// Fed from CaptureProvenanceV9 (System A -> B): MTF shaping bypasses automatically for crop >= 1.55x.
    var effectiveCropRatio: Double = 1.0
    var isEditorInteractive: Bool = false
}

/// Cached 2400px System B scene-linear Extended Rec.2020 Metal texture for 0ms-RAW-decode editor drags.
struct CachedLinearGuide {
    let texture: MTLTexture
    let width: Int
    let height: Int
    let meta: TechnicalDecodeMetadata
    let proxyRGBA32F: [Float]
    let proxyWidth: Int
    let proxyHeight: Int
}

enum DefinitiveTechnicalIQEngine {
    static let workingRec2020 = CGColorSpace(name: CGColorSpace.extendedLinearITUR_2020)!
    static let outputDisplayP3 = CGColorSpace(name: CGColorSpace.displayP3)!
    private static let log = Logger(subsystem: "bettercam", category: "systemB.techIQ")

    static let sharedDevice: MTLDevice? = MTLCreateSystemDefaultDevice()
    static let sharedCommandQueue: MTLCommandQueue? = sharedDevice?.makeCommandQueue()

    // MARK: - Receptive-Field Tile Overlap

    /// Exact tile overlap radius in pixels (`16 px` nominal / `24 px` safety margin).
    static func requiredTileOverlap(
        fullWidth: Int,
        fullHeight: Int,
        isProRAW: Bool,
        isSystemABayer: Bool = false,
        config: TechnicalIQConfig,
        opticalPhysics: OpticalPhysicsConfig = .v18Bypass,
        decodeMode: RawDecodeMode = .linearV18
    ) -> Int {
        _ = isProRAW
        guard decodeMode == .linearV18 else { return 0 }
        let phys = opticalPhysics.clamped()
        let needsBayerMicroDeconv = isSystemABayer
            && config.enableDetailRestoration
            && config.effectiveCropRatio < 1.55
        let needsMTF = config.enableDetailRestoration
            && config.effectiveCropRatio < 1.55
            && (phys.mtfHighFreqSoften > 0.0 || phys.mtfMidFreqBoost > 0.0)
        guard needsBayerMicroDeconv || needsMTF else {
            return 0
        }
        // 2-level separable DoG (5-tap fine radius 2px + 11-tap mid radius 5px)
        // safely inside the 16px nominal overlap / 24px safety margin for >= 30MP.
        return (fullWidth * fullHeight >= 30_000_000) ? 24 : 16
    }

    // MARK: - Stage 1: Clean SDR-Anchored Wide-Gamut Rec.2020 RAW Decoder

    /// Applies ISO- and scale-aware technical luma/chroma NR to `CIRAWFilter`.
    /// Must be re-applied whenever `filter.scaleFactor` is lowered below `0.75` so downscaled
    /// previews/thumbnails stay above Apple's chroma NR downscale cliff (`>= 0.55`).
    private static func applyTechnicalNoiseReduction(
        to filter: CIRAWFilter,
        isProRAW: Bool,
        iso isoNum: Float,
        scaleFactor: Float,
        enabled: Bool
    ) {
        let targetLumaNR: Float
        let targetChromaNR: Float
        if enabled {
            if isProRAW {
                targetLumaNR = isoNum <= 1000.0
                    ? 0.0
                    : min(0.16, log2(isoNum / 1000.0) * 0.045)
                targetChromaNR = isoNum <= 1000.0
                    ? 0.28
                    : min(0.52, 0.28 + log2(isoNum / 1000.0) * 0.075)
            } else {
                // ISO- & scale-aware Chroma NR (zero luma blur through ISO 800; kills rainbow confetti
                // and avoids Apple CIRAWFilter's downscale threshold cliff below scaleFactor 0.75).
                let iso = Double(isoNum)
                targetLumaNR = iso <= 800.0
                    ? 0.0
                    : Float(min(0.12, log2(iso / 800.0) * 0.06))
                let scaleFloor: Double = (scaleFactor < 0.75) ? 0.55 : 0.35
                let isoRamp: Double = iso <= 200.0
                    ? 0.35
                    : min(0.70, 0.35 + log2(iso / 200.0) * 0.115)
                targetChromaNR = Float(max(scaleFloor, isoRamp))
            }
        } else {
            targetLumaNR = 0.0
            targetChromaNR = 0.0
        }
        if filter.isLuminanceNoiseReductionSupported {
            filter.luminanceNoiseReductionAmount = targetLumaNR
        }
        if filter.isColorNoiseReductionSupported {
            filter.colorNoiseReductionAmount = targetChromaNR
        }
    }

    /// Builds a clean 16-bit float wide-gamut Rec.2020 `CIRAWFilter` configured for `decodeMode`:
    /// - `.neutralDisplay`: Single-stage CIRAWFilter Display P3 Neutral (`boost=1.0`, `shBoost=0.0`, `ltm=0.0`, `edr=0.0`, NO Display-Prep)
    /// - `.linearV18`: Scene-linear EDR (`boost=0.0`, `shBoost=0.0`, `ltm=0.0`, `edr=1.0`) + Photochemical Display-Prep
    /// - `.sceneLinearPure`: Pure scene-linear EDR (`boost=0.0`, `shBoost=0.0`, `ltm=0.0`, `edr=1.0`, NO Display-Prep)
    static func makeCleanDecoder(
        url: URL,
        captureBias: Double = 0.0,
        scaleFactor: Float = 1.0,
        config: TechnicalIQConfig = .init(),
        decodeMode: RawDecodeMode = .linearV18
    ) -> (filter: CIRAWFilter, meta: TechnicalDecodeMetadata)? {
        guard let filter = CIRAWFilter(imageURL: url) else {
            log.error("CIRAWFilter failed to open \(url.lastPathComponent, privacy: .public)")
            return nil
        }

        let props = filter.properties as? [String: Any] ?? [:]
        let exif = props[kCGImagePropertyExifDictionary as String] as? [String: Any] ?? [:]
        let tiff = props[kCGImagePropertyTIFFDictionary as String] as? [String: Any] ?? [:]
        let software: String = {
            if let s = tiff[kCGImagePropertyTIFFSoftware as String] as? String, !s.isEmpty {
                return s
            }
            guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
                  let srcProps = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any],
                  let srcTIFF = srcProps[kCGImagePropertyTIFFDictionary as String] as? [String: Any],
                  let s = srcTIFF[kCGImagePropertyTIFFSoftware as String] as? String else {
                return ""
            }
            return s
        }()
        let isoArr = exif[kCGImagePropertyExifISOSpeedRatings as String] as? [Any]
        let isoNum = max(25.0, (isoArr?.first as? NSNumber)?.floatValue ?? 100.0)
        let expTime = max(1e-6, (exif[kCGImagePropertyExifExposureTime as String] as? NSNumber)?.doubleValue ?? (1.0 / 120.0))
        let fNum = max(1.0, (exif[kCGImagePropertyExifFNumber as String] as? NSNumber)?.floatValue ?? 1.78)
        let rawFocalMM = (exif[kCGImagePropertyExifFocalLength as String] as? NSNumber)?.floatValue
        let focalMM: Float = (rawFocalMM?.isFinite == true && (rawFocalMM ?? 0.0) > 0.0) ? (rawFocalMM ?? 6.76) : 6.76
        let isBetterCamSystemA = software.hasPrefix("BetterCam SystemA")
        let isProRAW = filter.isLocalToneMapSupported && !isBetterCamSystemA
        let isSystemABayer = isBetterCamSystemA
        let savedBL = filter.baselineExposure
        let supported = filter.supportedDecoderVersions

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
        filter.isLensCorrectionEnabled = true
        if isProRAW {
            // Preserve legacy ProRAW rendering consistency for existing library captures.
            filter.localToneMapAmount = 1.0
            filter.boostAmount = 0.50
            filter.boostShadowAmount = 0.90
            filter.shadowBias = 0.0
            filter.contrastAmount = 0.0
            filter.detailAmount = 0.0
            filter.sharpnessAmount = 0.0
            filter.isGamutMappingEnabled = true
            filter.extendedDynamicRangeAmount = 0.0
        } else {
            // Non-ProRAW Bayer CFA / BetterCam System A v4 Bayer & legacy DNGs:
            // Zero shadow lift (boostShadowAmount=0.0 kills Apple's +10-13 DN milky shadow lift),
            // zero LTM, zero sharpening/detail/contrast; branch boost & EDR strictly on decodeMode.
            if filter.isLocalToneMapSupported {
                filter.localToneMapAmount = 0.0
            }
            filter.boostShadowAmount = 0.0
            filter.shadowBias = 0.0
            filter.contrastAmount = 0.0
            filter.detailAmount = 0.0
            filter.sharpnessAmount = 0.0
            filter.isGamutMappingEnabled = true
            if decodeMode == .neutralDisplay {
                filter.boostAmount = 1.0
                filter.extendedDynamicRangeAmount = 0.0
            } else {
                filter.boostAmount = 0.0
                filter.extendedDynamicRangeAmount = 1.0
            }
        }

        let clampedScale = max(0.02, min(1.0, scaleFactor))
        applyTechnicalNoiseReduction(
            to: filter,
            isProRAW: isProRAW,
            iso: isoNum,
            scaleFactor: clampedScale,
            enabled: config.enableTechnicalNR
        )

        // Single-application capture bias compensation: preserve `filter.baselineExposure` in
        // CIRAWFilter's pre-tone-curve slot and apply only `captureBias` via `filter.exposure`.
        let neutralTemp = filter.neutralTemperature
        let neutralTint = filter.neutralTint
        filter.exposure = Float(captureBias)
        filter.scaleFactor = clampedScale

        let nat = filter.nativeSize
        let ev100 = Float(log2((Double(fNum) * Double(fNum)) / expTime) - log2(Double(isoNum) / 100.0))
        let meta = TechnicalDecodeMetadata(
            isProRAW: isProRAW,
            isSystemABayer: isSystemABayer,
            nativeWidth: Int(nat.width.rounded()),
            nativeHeight: Int(nat.height.rounded()),
            iso: isoNum,
            exposureTimeSec: expTime,
            fNumber: fNum,
            focalLengthMM: focalMM,
            physicalEV100: ev100,
            savedBaselineExposure: savedBL,
            appliedCaptureBias: Float(captureBias),
            neutralTemperature: neutralTemp,
            neutralTint: neutralTint,
            decoderVersion: filter.decoderVersion.rawValue,
            decodeMode: decodeMode
        )
        return (filter, meta)
    }

    static func croppedRawImage(from filter: CIRAWFilter, crop: Double) -> CIImage? {
        guard var img = filter.outputImage else { return nil }
        if crop > 1.001 {
            let e = img.extent
            let cw = (e.width / crop).rounded()
            let ch = (e.height / crop).rounded()
            let cropRect = CGRect(x: (e.midX - cw * 0.5).rounded(), y: (e.midY - ch * 0.5).rounded(), width: cw, height: ch)
                .integral.intersection(e)
            img = img.cropped(to: cropRect)
        }
        return img
    }

    // MARK: - Photochemical Display-Prep Transform (Pure Bayer DNGs -> Viewfinder WYSIWYG Parity)

    /// Computes scene-aware Photochemical Display-Prep parameters (`midLiftEV`, `toeKnee`).
    ///
    /// Strictly zero night boost (`0.88 EV`, `toeKnee = 0.08`) for ProRAW, daylight, indoor, dusk,
    /// and low-ISO (`<= 640`) dark interiors. In deep night (`physicalEV100 < 3.5` i.e. `BV < -1.5`,
    /// AND `iso > 640`), smoothly ramps `midLiftEV` up to `+1.04 EV` while keeping `toeKnee = 0.08`
    /// constant (avoiding deep-shadow noise amplification while preserving viewfinder-to-gallery parity).
    ///
    /// Note on per-lens `BaselineExposure` parity: `CIRAWFilter` applies Apple's preserved
    /// `factoryBaselineEV` (`0.0 EV` on Main 24mm and UW 16mm; `+1.08..+1.17 EV` on Telephoto to
    /// normalize darker raw sensor DNs up into Main's standard linear domain) before Display-Prep,
    /// so all three lenses enter this transform in the same normalized scene-linear domain and stay
    /// matched to live viewfinder brightness at `midLiftEV = 0.88` without over-brightening Main 24mm.
    static func displayPrepParameters(for meta: TechnicalDecodeMetadata) -> (midLiftEV: Float, toeKnee: Float) {
        guard !meta.isProRAW, meta.physicalEV100.isFinite, meta.iso.isFinite else {
            return (0.88, 0.08)
        }
        func smoothstep(_ e0: Float, _ e1: Float, _ x: Float) -> Float {
            let t = max(Float(0.0), min(Float(1.0), (e0 - x) / (e0 - e1)))
            return t * t * (3.0 - 2.0 * t)
        }
        let darkT = smoothstep(3.5, 1.5, meta.physicalEV100) * smoothstep(640.0, 1200.0, meta.iso)
        let midLiftEV: Float = 0.88 + 0.16 * darkT
        let toeKnee: Float = 0.08
        return (midLiftEV, toeKnee)
    }

    /// Deterministic, halo-free, hue-preserving Photochemical Display-Prep Transform for pure
    /// non-ProRAW Bayer CFA DNGs (`!meta.isProRAW`).
    ///
    /// - Anchors deep blacks cleanly at `1.0x` at `y = 0` (zero lifted milky black leather).
    /// - Smoothly ramps midtones by `+midLiftEV` (default `+0.88 EV`, up to `+1.10 EV` in deep night)
    ///   through `y = toeKnee` (default `0.08`, down to `0.05` in deep night) to match Apple's live
    ///   viewfinder ISP even with conservative DNG `BaselineExposure`.
    /// - Applies a strictly C¹-continuous rational shoulder (`yLift > 0.55`, slope `1.0` at knee)
    ///   compressing linear EDR highlights cleanly below `0.985 < 1.0`.
    /// - Applies a strictly C¹-continuous luminance- and hue-preserving highlight chroma rolloff
    ///   above `max(0.82, yOut)` so saturated color channels never hard-clip or twist hue.
    static func applyPhotochemicalDisplayPrep(
        _ rgb: SIMD3<Float>,
        midLiftEV: Float = 0.88,
        toeKnee: Float = 0.08
    ) -> SIMD3<Float> {
        let c = SIMD3<Float>(
            rgb.x.isFinite ? rgb.x : 0.0,
            rgb.y.isFinite ? rgb.y : 0.0,
            rgb.z.isFinite ? rgb.z : 0.0
        )
        let y = max(0.0, 0.2627 * c.x + 0.6780 * c.y + 0.0593 * c.z)
        guard y.isFinite, y > 1e-6 else {
            return SIMD3<Float>(0.0, 0.0, 0.0)
        }
        // Black-anchored Hermite toe: exact 1.0x at y = 0, rising smoothly to +midLiftEV midtones at y >= toeKnee
        let safeKnee = max(Float(1e-4), toeKnee.isFinite ? toeKnee : 0.08)
        let safeMidEV = midLiftEV.isFinite ? midLiftEV : 0.88
        let t = min(1.0, max(0.0, y / safeKnee))
        let toeT = t * t * (3.0 - 2.0 * t)
        let midGain: Float = exp2f(safeMidEV)
        let gain: Float = 1.0 + (midGain - 1.0) * toeT
        let yLift = y * gain

        // C¹-continuous rational luminance shoulder (slope == 1.0 at knee 0.55, asymptote 0.985 < 1.0)
        let shoulderStart: Float = 0.55
        let shoulderHeadroom: Float = 0.435
        let yOut: Float
        if yLift <= shoulderStart {
            yOut = yLift
        } else {
            let d = yLift - shoulderStart
            yOut = shoulderStart + shoulderHeadroom * (d / (d + shoulderHeadroom))
        }
        var out = c * (yOut / y)

        // C¹-continuous luminance- & hue-preserving highlight chroma rolloff (keeps max channel < 0.995)
        let peak = max(out.x, max(out.y, out.z))
        let peakKnee = max(Float(0.82), yOut)
        if peak > peakKnee && peak > yOut + 1e-5 {
            let peakHeadroom: Float = 0.995 - peakKnee
            let dP = peak - peakKnee
            let peakOut = peakKnee + peakHeadroom * (dP / (dP + peakHeadroom))
            let alpha = max(0.0, min(1.0, (peakOut - yOut) / (peak - yOut)))
            let gray = SIMD3<Float>(repeating: yOut)
            out = gray + (out - gray) * alpha
        }
        return out
    }

    // MARK: - Clean 384-512px Scene-Linear Rec.2020 Proxy (System B -> System C Analyzer)

    private static func renderLinearProxy(
        from filter: CIRAWFilter,
        meta: TechnicalDecodeMetadata,
        crop: Double,
        maxSide: Int,
        enableTechnicalNR: Bool = true,
        runtime rt: Runtime
    ) -> (rgba32f: [Float], width: Int, height: Int, meta: TechnicalDecodeMetadata)? {
        let t0 = ProcessInfo.processInfo.systemUptime
        let longNat = max(meta.nativeWidth, meta.nativeHeight)
        let proxyScale: Float
        if longNat > maxSide {
            proxyScale = Float(max(0.02, min(1.0, Double(maxSide) * max(1.0, crop) / Double(longNat))))
        } else {
            proxyScale = 1.0
        }
        filter.scaleFactor = proxyScale
        applyTechnicalNoiseReduction(
            to: filter,
            isProRAW: meta.isProRAW,
            iso: meta.iso,
            scaleFactor: proxyScale,
            enabled: enableTechnicalNR
        )
        guard let img = croppedRawImage(from: filter, crop: crop) else { return nil }
        let ext = img.extent.integral
        let pw = Int(ext.width), ph = Int(ext.height)
        guard pw >= 16, ph >= 16 else { return nil }

        var buf = [Float](repeating: 0, count: pw * ph * 4)
        buf.withUnsafeMutableBytes { ptr in
            rt.ciLock.withLock {
                rt.ciRec2020.render(img, toBitmap: ptr.baseAddress!, rowBytes: pw * 16, bounds: ext, format: .RGBAf, colorSpace: workingRec2020)
            }
        }
        // Sanitize any NaN/Inf values from CIRAWFilter EDR output and soft-clamp extreme EDR spikes
        // so specular outliers can never poison V18SceneAnalyzer / BetterCamSkySeg / V18GradingState.
        // Apply Photochemical Display-Prep ONLY for non-ProRAW Bayer DNGs in `.linearV18` mode.
        let applyDisplayPrep = !meta.isProRAW && (meta.decodeMode == .linearV18)
        let dp = displayPrepParameters(for: meta)
        let edrKnee: Float = 8.0
        let edrSpan: Float = 8.0
        for i in stride(from: 0, to: buf.count, by: 4) {
            if applyDisplayPrep {
                let prepped = applyPhotochemicalDisplayPrep(
                    SIMD3<Float>(buf[i], buf[i + 1], buf[i + 2]),
                    midLiftEV: dp.midLiftEV,
                    toeKnee: dp.toeKnee
                )
                buf[i] = prepped.x
                buf[i + 1] = prepped.y
                buf[i + 2] = prepped.z
            } else {
                for c in 0..<3 {
                    var v = buf[i + c]
                    if !v.isFinite {
                        v = 0.0
                    } else if v < -4.0 {
                        v = -4.0
                    } else if v > edrKnee {
                        v = edrKnee + edrSpan * tanhf((v - edrKnee) / edrSpan)
                    }
                    buf[i + c] = v
                }
            }
            let a = buf[i + 3]
            buf[i + 3] = a.isFinite ? min(1.0, max(0.0, a)) : 1.0
        }
        let ms = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0
        BCPERFLogger.emit(stage: .rawDecode, ms: ms, width: pw, height: ph)
        return (buf, pw, ph, meta)
    }

    static func decodeLinearProxy(
        url: URL,
        crop: Double = 1.0,
        captureBias: Double = 0.0,
        maxSide: Int = 512,
        config: TechnicalIQConfig = .init(),
        decodeMode: RawDecodeMode = .linearV18
    ) -> (rgba32f: [Float], width: Int, height: Int, meta: TechnicalDecodeMetadata)? {
        guard let rt = Runtime.shared,
              let dec = makeCleanDecoder(url: url, captureBias: captureBias, scaleFactor: 1.0, config: config, decodeMode: decodeMode) else {
            return nil
        }
        return renderLinearProxy(from: dec.filter, meta: dec.meta, crop: crop, maxSide: maxSide, enableTechnicalNR: config.enableTechnicalNR, runtime: rt)
    }

    // MARK: - 3-Shot LRU Cached 2400px Linear Guide Texture (Zero RAW Re-Decode on Editor Sliders!)

    private struct GuideCacheKey: Hashable {
        let path: String
        let cropKey: Int
        let biasKey: Int
        let detailEnabled: Bool
        let effCropKey: Int
        let mtfSoftenKey: Int
        let mtfBoostKey: Int
        let maxSide: Int
        let decodeMode: RawDecodeMode
    }

    private static let guideLock = NSLock()
    private static var guideLRU: [(key: GuideCacheKey, value: CachedLinearGuide)] = []
    private static let maxGuideEntries = 3

    static func cachedOrDecodeLinearGuide(
        url: URL,
        crop: Double = 1.0,
        captureBias: Double = 0.0,
        maxSide: Int = 2400,
        config: TechnicalIQConfig = .init(),
        opticalPhysics: OpticalPhysicsConfig = .v18Bypass,
        decodeMode: RawDecodeMode = .linearV18
    ) -> CachedLinearGuide? {
        let phys = opticalPhysics.clamped()
        let key = GuideCacheKey(
            path: url.path,
            cropKey: Int((crop * 1000.0).rounded()),
            biasKey: Int((captureBias * 1000.0).rounded()),
            detailEnabled: config.enableDetailRestoration,
            effCropKey: Int((config.effectiveCropRatio * 100.0).rounded()),
            mtfSoftenKey: Int((phys.mtfHighFreqSoften * 1000.0).rounded()),
            mtfBoostKey: Int((phys.mtfMidFreqBoost * 1000.0).rounded()),
            maxSide: maxSide,
            decodeMode: decodeMode
        )
        let shouldCacheInLRU = maxSide > 512
        if shouldCacheInLRU, let hit = guideLock.withLock({ guideLRU.first(where: { $0.key == key })?.value }) {
            return hit
        }
        // Single CIRAWFilter open: render the guide tile first, then adjust scaleFactor on the same
        // filter instance to render the 512px proxy without opening CIRAWFilter twice.
        guard let rt = Runtime.shared,
              let dec = makeCleanDecoder(url: url, captureBias: captureBias, scaleFactor: 1.0, config: config, decodeMode: decodeMode) else {
            return nil
        }
        let longNat = max(dec.meta.nativeWidth, dec.meta.nativeHeight)
        if longNat > maxSide {
            let guideScale = Float(max(0.02, min(1.0, Double(maxSide) * max(1.0, crop) / Double(longNat))))
            dec.filter.scaleFactor = guideScale
            applyTechnicalNoiseReduction(
                to: dec.filter,
                isProRAW: dec.meta.isProRAW,
                iso: dec.meta.iso,
                scaleFactor: guideScale,
                enabled: config.enableTechnicalNR
            )
        }
        guard let img = croppedRawImage(from: dec.filter, crop: crop) else { return nil }
        let ext = img.extent.integral
        let w = Int(ext.width), h = Int(ext.height)
        guard w >= 16, h >= 16 else { return nil }

        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
        desc.usage = [.shaderRead, .shaderWrite, .renderTarget]
        desc.storageMode = .private
        guard let outTex = rt.device.makeTexture(descriptor: desc) else { return nil }

        let t0 = ProcessInfo.processInfo.systemUptime
        // R4 Fix #1: Serialize `ciRec2020` across encode + commit + waitUntilCompleted so two
        // concurrent threads NEVER have overlapping uncommitted `CIRAWFilter` tasks in `ciRec2020`.
        let ok: Bool = rt.ciLock.withLock {
            guard let cb = rt.queue.makeCommandBuffer() else { return false }
            guard encodeTechnicalTile(
                from: img,
                tileRectCI: ext,
                tileSize: (w, h),
                fullSize: (w, h),
                meta: dec.meta,
                config: config,
                opticalPhysics: phys,
                into: outTex,
                commandBuffer: cb,
                ciLockHeld: true
            ) else { return false }
            cb.commit()
            cb.waitUntilCompleted()
            return cb.status == .completed
        }
        guard ok else { return nil }

        let ms = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0
        BCPERFLogger.emit(stage: .systemB, ms: ms, width: w, height: h)

        guard let proxy = renderLinearProxy(from: dec.filter, meta: dec.meta, crop: crop, maxSide: 512, enableTechnicalNR: config.enableTechnicalNR, runtime: rt) else {
            return nil
        }

        let entry = CachedLinearGuide(
            texture: outTex,
            width: w,
            height: h,
            meta: dec.meta,
            proxyRGBA32F: proxy.rgba32f,
            proxyWidth: proxy.width,
            proxyHeight: proxy.height
        )
        if shouldCacheInLRU {
            guideLock.withLock {
                guideLRU.removeAll { $0.key == key }
                guideLRU.insert((key, entry), at: 0)
                if guideLRU.count > maxGuideEntries {
                    guideLRU.removeLast(guideLRU.count - maxGuideEntries)
                }
            }
        }
        return entry
    }

    // MARK: - Dedicated Isolated Look-Strip Linear Decoder (R4 Fix #4)

    /// Dedicated, fully isolated look-strip RAW decoder for `DefinitiveGradingEngine.renderLookStripTiles`.
    /// Uses its own private `MTLCommandQueue`, `CIContext` (`.cacheIntermediates: false`), and `stripLock`,
    /// allocates fresh exact-size `(w, h)` `.rgba16Float` textures per call (zero LRU caching, zero shared
    /// `ciRec2020`, zero shared `rawIn` pool, `dest.isFlipped = true`), applies Display-Prep ONLY when
    /// `!meta.isProRAW && decodeMode == .linearV18`, and waits for GPU completion before releasing `stripLock`.
    static func decodeLookStripLinearTexture(
        url: URL,
        crop: Double = 1.0,
        captureBias: Double = 0.0,
        maxSide: Int = 220,
        config: TechnicalIQConfig = .init(),
        decodeMode: RawDecodeMode = .linearV18
    ) -> (texture: MTLTexture, meta: TechnicalDecodeMetadata, width: Int, height: Int, fullWidth: Int, fullHeight: Int)? {
        guard let rt = Runtime.shared,
              let dec = makeCleanDecoder(
                url: url,
                captureBias: captureBias,
                scaleFactor: 1.0,
                config: config,
                decodeMode: decodeMode
              ) else {
            return nil
        }
        let clampedMaxSide = max(32, maxSide)
        let longNat = max(dec.meta.nativeWidth, dec.meta.nativeHeight)
        if longNat > clampedMaxSide {
            let stripScale = Float(max(0.02, min(1.0, Double(clampedMaxSide) * max(1.0, crop) / Double(longNat))))
            dec.filter.scaleFactor = stripScale
            applyTechnicalNoiseReduction(
                to: dec.filter,
                isProRAW: dec.meta.isProRAW,
                iso: dec.meta.iso,
                scaleFactor: stripScale,
                enabled: config.enableTechnicalNR
            )
        }
        guard let img = croppedRawImage(from: dec.filter, crop: crop) else { return nil }
        let ext = img.extent.integral
        let w = Int(ext.width), h = Int(ext.height)
        guard w >= 8, h >= 8 else { return nil }

        let shifted = img.cropped(to: ext)
            .transformed(by: CGAffineTransform(translationX: -ext.minX, y: -ext.minY))

        let outDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
        outDesc.usage = [.shaderRead, .shaderWrite, .renderTarget]
        outDesc.storageMode = .private
        guard let outTex = rt.device.makeTexture(descriptor: outDesc) else { return nil }

        let shouldApplyDisplayPrep = !dec.meta.isProRAW && (decodeMode == .linearV18)
        let dp = displayPrepParameters(for: dec.meta)
        let renderRect = CGRect(x: 0, y: 0, width: w, height: h)

        let ok: Bool = rt.stripLock.withLock {
            guard let cb = rt.stripQueue.makeCommandBuffer() else { return false }
            if !shouldApplyDisplayPrep {
                let dest = CIRenderDestination(mtlTexture: outTex, commandBuffer: cb)
                dest.colorSpace = workingRec2020
                dest.isFlipped = true
                guard (try? rt.ciStripRec2020.startTask(toRender: shifted, from: renderRect, to: dest, at: .zero)) != nil else {
                    return false
                }
            } else {
                guard let rawInTex = rt.device.makeTexture(descriptor: outDesc) else { return false }
                let dest = CIRenderDestination(mtlTexture: rawInTex, commandBuffer: cb)
                dest.colorSpace = workingRec2020
                dest.isFlipped = true
                guard (try? rt.ciStripRec2020.startTask(toRender: shifted, from: renderRect, to: dest, at: .zero)) != nil else {
                    return false
                }
                var sp = TileDimParams(
                    w: Int32(w),
                    h: Int32(h),
                    applyDisplayPrep: 1,
                    displayPrepMidEV: dp.midLiftEV,
                    displayPrepToeKnee: dp.toeKnee
                )
                guard let enc = cb.makeComputeCommandEncoder() else { return false }
                enc.setComputePipelineState(rt.pPhotochemicalDisplayPrep)
                enc.setTexture(rawInTex, index: 0)
                enc.setTexture(outTex, index: 1)
                enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
                enc.dispatchThreads(
                    MTLSize(width: w, height: h, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
                )
                enc.endEncoding()
            }
            cb.commit()
            cb.waitUntilCompleted()
            return cb.status == .completed
        }
        guard ok else { return nil }

        let fullW = max(1, Int((Double(dec.meta.nativeWidth) / max(1.0, crop)).rounded()))
        let fullH = max(1, Int((Double(dec.meta.nativeHeight) / max(1.0, crop)).rounded()))
        return (texture: outTex, meta: dec.meta, width: w, height: h, fullWidth: fullW, fullHeight: fullH)
    }

    /// Computes ISO- and lens-aware band-pass DoG micro-deconvolution parameters for System A Bayer DNGs.
    ///   - Main / Tele (`focalLengthMM > 2.5` or unknown): baseline `strength = 0.22 -> 0.11` (ISO 800..6400),
    ///     `coreThresh = 0.012 -> 0.028`, strict `±0.15 EV` gain clamp.
    ///   - Ultra-Wide (`0 < focalLengthMM <= 2.5`, e.g. `2.22 mm` physical): targeted post-unwarp optical MTF
    ///     recovery (`strength = baseStrength * 1.35`, `~0.297 -> ~0.149`), same noise coring, strict `±0.18 EV`
    ///     gain clamp with full OKLab skin/sky protection and highlight overshoot damping in `v9SysBBayerMicroDeconv`.
    static func bayerMicroDeconvSettings(
        iso: Float,
        focalLengthMM: Float
    ) -> (strength: Float, coreThresh: Float, maxEV: Float) {
        let safeISO = iso.isFinite ? max(iso, 800.0) : 800.0
        let isoNorm = max(Float(0.0), min(Float(1.0), log2(safeISO / 800.0) / log2(6400.0 / 800.0)))
        let baseStrength: Float = 0.22 - 0.11 * isoNorm
        let coreThresh: Float = 0.012 + 0.016 * isoNorm
        let isUltraWide = focalLengthMM.isFinite && focalLengthMM > 0.0 && focalLengthMM <= 2.5
        if isUltraWide {
            return (strength: baseStrength * 1.35, coreThresh: coreThresh, maxEV: 0.18)
        } else {
            return (strength: baseStrength, coreThresh: coreThresh, maxEV: 0.15)
        }
    }

    // MARK: - Tiled Metal Execution (System B -> Scene-Linear Extended Rec.2020 Tile Texture)

    /// Encodes System B (CIRAWFilter tile decode + scene-linear 2-level separable DoG MTF shaping)
    /// into `outLinearR20` (`.rgba16Float`, Extended Linear Rec.2020 D65, signed wide-gamut preserved).
    @discardableResult
    static func encodeTechnicalTile(
        from rawImage: CIImage,
        tileRectCI: CGRect,
        tileSize: (width: Int, height: Int),
        fullSize: (width: Int, height: Int),
        meta: TechnicalDecodeMetadata,
        config: TechnicalIQConfig,
        opticalPhysics: OpticalPhysicsConfig = .v18Bypass,
        into outLinearR20: MTLTexture,
        commandBuffer cb: MTLCommandBuffer,
        ciLockHeld: Bool = false
    ) -> Bool {
        _ = fullSize
        guard let rt = Runtime.shared else { return false }
        let tw = tileSize.width, th = tileSize.height
        guard tw > 0, th > 0 else { return false }

        // R4 Fix #2: Translate cropped CI tile to origin (0, 0) WITHOUT manual Y-flip, and set
        // `dest.isFlipped = true` on every CIRenderDestination so `at: .zero` ALWAYS writes to Metal (0, 0).
        let tileImg = rawImage.cropped(to: tileRectCI)
            .transformed(by: CGAffineTransform(translationX: -tileRectCI.minX, y: -tileRectCI.minY))

        // Clamp optical physics config and auto-bypass MTF shaping at ISO >= 6400, crop >= 1.55x,
        // non-v18 decode modes, or when both MTF shaping strengths are <= 0.
        var phys = opticalPhysics.clamped()
        let shouldRunMTF = (meta.decodeMode == .linearV18)
            && config.enableDetailRestoration
            && meta.iso < 6400.0
            && config.effectiveCropRatio < 1.55
            && (phys.mtfHighFreqSoften > 0.0 || phys.mtfMidFreqBoost > 0.0)
        // Only non-ProRAW Bayer DNGs in `.linearV18` mode apply Display-Prep; `.neutralDisplay`
        // and `.sceneLinearPure` bypass Display-Prep & MicroDeconv for 100% crisp untouched CIRAWFilter v9 output.
        let shouldApplyDisplayPrep = !meta.isProRAW && (meta.decodeMode == .linearV18)
        let shouldRunBayerMicroDeconv = meta.isSystemABayer
            && (meta.decodeMode == .linearV18)
            && config.enableDetailRestoration
            && config.effectiveCropRatio < 1.55
            && meta.iso < 6400.0
        let dp = displayPrepParameters(for: meta)

        func makeDeconvParams() -> BayerMicroDeconvParams {
            let s = Self.bayerMicroDeconvSettings(iso: meta.iso, focalLengthMM: meta.focalLengthMM)
            return BayerMicroDeconvParams(
                w: Int32(tw),
                h: Int32(th),
                strength: s.strength,
                coreThresh: s.coreThresh,
                maxPosGain: exp2f(s.maxEV),
                minNegGain: exp2f(-s.maxEV)
            )
        }

        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(width: tw, height: th, depth: 1)

        func encodeBody() -> Bool {
            if !shouldRunMTF {
                if !shouldApplyDisplayPrep && !shouldRunBayerMicroDeconv {
                    // Zero-copy direct fast-path (ProRAW, `.neutralDisplay`, `.sceneLinearPure`):
                    // decode straight into outLinearR20 untouched.
                    let dest = CIRenderDestination(mtlTexture: outLinearR20, commandBuffer: cb)
                    dest.colorSpace = workingRec2020
                    dest.isFlipped = true
                    return (try? rt.ciRec2020.startTask(toRender: tileImg, from: CGRect(x: 0, y: 0, width: tw, height: th), to: dest, at: .zero)) != nil
                }
                guard let rawIn = rt.checkoutRawIn(width: tw, height: th, commandBuffer: cb) else {
                    return false
                }
                let dest = CIRenderDestination(mtlTexture: rawIn, commandBuffer: cb)
                dest.colorSpace = workingRec2020
                dest.isFlipped = true
                guard (try? rt.ciRec2020.startTask(toRender: tileImg, from: CGRect(x: 0, y: 0, width: tw, height: th), to: dest, at: .zero)) != nil else {
                    return false
                }
                var sp = TileDimParams(
                    w: Int32(tw),
                    h: Int32(th),
                    applyDisplayPrep: 1,
                    displayPrepMidEV: dp.midLiftEV,
                    displayPrepToeKnee: dp.toeKnee
                )

                if shouldRunBayerMicroDeconv {
                    // System A Bayer DNG: Photochemical Display-Prep + band-pass DoG (sigma 0.85 vs 2.40)
                    // optical demosaic micro-contrast recovery using concurrency-safe per-CB pooled scratch.
                    guard let preppedTex = rt.checkoutRGBA16Scratch(width: tw, height: th, commandBuffer: cb),
                          let lumaTex = rt.checkoutR32Scratch(width: tw, height: th, commandBuffer: cb),
                          let blurTmp = rt.checkoutR32Scratch(width: tw, height: th, commandBuffer: cb),
                          let fineY = rt.checkoutR32Scratch(width: tw, height: th, commandBuffer: cb),
                          let enc = cb.makeComputeCommandEncoder() else {
                        return false
                    }
                    var deconvParams = makeDeconvParams()

                    // Pass 1: Display-Prep RGB -> preppedTex + Rec.2020 luminance Y -> lumaTex
                    enc.setComputePipelineState(rt.pDisplayPrepAndLuma)
                    enc.setTexture(rawIn, index: 0)
                    enc.setTexture(preppedTex, index: 1)
                    enc.setTexture(lumaTex, index: 2)
                    enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
                    enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

                    // Pass 2 & 3: Fine Gaussian (sigma = 0.85): lumaTex -> blurTmp -> fineY
                    enc.setComputePipelineState(rt.pMTFGaussFineH)
                    enc.setTexture(lumaTex, index: 0)
                    enc.setTexture(blurTmp, index: 1)
                    enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
                    enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

                    enc.setComputePipelineState(rt.pMTFGaussFineV)
                    enc.setTexture(blurTmp, index: 0)
                    enc.setTexture(fineY, index: 1)
                    enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
                    enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

                    // Pass 4 & 5: Mid Gaussian (sigma = 2.40): lumaTex -> blurTmp -> lumaTex (holds midY)
                    enc.setComputePipelineState(rt.pMTFGaussMidH)
                    enc.setTexture(lumaTex, index: 0)
                    enc.setTexture(blurTmp, index: 1)
                    enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
                    enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

                    enc.setComputePipelineState(rt.pMTFGaussMidV)
                    enc.setTexture(blurTmp, index: 0)
                    enc.setTexture(lumaTex, index: 1)
                    enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
                    enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

                    // Pass 6: Halo-proof, skin/sky-protected DoG micro-deconvolution -> outLinearR20
                    enc.setComputePipelineState(rt.pBayerMicroDeconv)
                    enc.setTexture(preppedTex, index: 0)
                    enc.setTexture(fineY, index: 1)
                    enc.setTexture(lumaTex, index: 2)
                    enc.setTexture(outLinearR20, index: 3)
                    enc.setBytes(&deconvParams, length: MemoryLayout<BayerMicroDeconvParams>.stride, index: 0)
                    enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

                    enc.endEncoding()
                    return true
                }

                // Non-System-A Bayer DNG (or System A Bayer with micro-deconv bypassed):
                // 1-pass halo-free Photochemical Display-Prep Transform into outLinearR20.
                guard let enc = cb.makeComputeCommandEncoder() else { return false }
                enc.setComputePipelineState(rt.pPhotochemicalDisplayPrep)
                enc.setTexture(rawIn, index: 0)
                enc.setTexture(outLinearR20, index: 1)
                enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
                enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
                enc.endEncoding()
                return true
            }

            guard let rawIn = rt.checkoutRawIn(width: tw, height: th, commandBuffer: cb),
                  let lumaWork = rt.checkoutR32Scratch(width: tw, height: th, commandBuffer: cb),
                  let blurTmp = rt.checkoutR32Scratch(width: tw, height: th, commandBuffer: cb),
                  let fineY = rt.checkoutR32Scratch(width: tw, height: th, commandBuffer: cb) else {
                guard !shouldApplyDisplayPrep else { return false }
                let dest = CIRenderDestination(mtlTexture: outLinearR20, commandBuffer: cb)
                dest.colorSpace = workingRec2020
                dest.isFlipped = true
                return (try? rt.ciRec2020.startTask(toRender: tileImg, from: CGRect(x: 0, y: 0, width: tw, height: th), to: dest, at: .zero)) != nil
            }

            // 1. Decode clean Extended Linear Rec.2020 tile into per-CB rawIn (unclipped signed Float16)
            let dest = CIRenderDestination(mtlTexture: rawIn, commandBuffer: cb)
            dest.colorSpace = workingRec2020
            dest.isFlipped = true
            guard (try? rt.ciRec2020.startTask(toRender: tileImg, from: CGRect(x: 0, y: 0, width: tw, height: th), to: dest, at: .zero)) != nil else {
                return false
            }

            // 2. 2-Level Separable DoG MTF Shaping on scene-linear Rec.2020 luminance Y:
            //    - Y_fine = 5-tap separable Gaussian (sigma = 0.85, radius 2px)
            //    - Y_mid  = 11-tap separable Gaussian (sigma = 2.40, radius 5px, within 16px tile pad)
            //    - HF = Y - Y_fine, MF = Y_fine - Y_mid
            //    - Y_shaped = max(0, Y - mtfHighFreqSoften * HF + mtfMidFreqBoost * MF)
            //    - ratio = clamp(Y_shaped / max(Y, 1e-5), 0.75, 1.30); rgb_out = rgb * ratio
            //    - If !meta.isProRAW, v9SysBMTFApply composes Photochemical Display-Prep on the final write.
            var sp = TileDimParams(
                w: Int32(tw),
                h: Int32(th),
                applyDisplayPrep: shouldApplyDisplayPrep ? 1 : 0,
                displayPrepMidEV: dp.midLiftEV,
                displayPrepToeKnee: dp.toeKnee
            )

            let preppedTexForDeconv: MTLTexture? = shouldRunBayerMicroDeconv
                ? rt.checkoutRGBA16Scratch(width: tw, height: th, commandBuffer: cb)
                : nil
            if shouldRunBayerMicroDeconv && preppedTexForDeconv == nil { return false }

            guard let enc = cb.makeComputeCommandEncoder() else { return false }

            // Extract scene-linear Rec.2020 luminance Y -> lumaWork
            enc.setComputePipelineState(rt.pExtractLuma)
            enc.setTexture(rawIn, index: 0)
            enc.setTexture(lumaWork, index: 1)
            enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
            enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

            // Fine blur (sigma = 0.85, 5-tap, radius 2px): lumaWork -> blurTmp -> fineY
            enc.setComputePipelineState(rt.pMTFGaussFineH)
            enc.setTexture(lumaWork, index: 0)
            enc.setTexture(blurTmp, index: 1)
            enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
            enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

            enc.setComputePipelineState(rt.pMTFGaussFineV)
            enc.setTexture(blurTmp, index: 0)
            enc.setTexture(fineY, index: 1)
            enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
            enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

            // Mid blur (sigma = 2.40, 11-tap, radius 5px): lumaWork -> blurTmp -> lumaWork (holds Y_mid)
            enc.setComputePipelineState(rt.pMTFGaussMidH)
            enc.setTexture(lumaWork, index: 0)
            enc.setTexture(blurTmp, index: 1)
            enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
            enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

            enc.setComputePipelineState(rt.pMTFGaussMidV)
            enc.setTexture(blurTmp, index: 0)
            enc.setTexture(lumaWork, index: 1)
            enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
            enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

            // Recombine shaped luminance ratio back onto signed Extended Linear Rec.2020 RGB
            enc.setComputePipelineState(rt.pMTFApply)
            enc.setTexture(rawIn, index: 0)
            enc.setTexture(fineY, index: 1)
            enc.setTexture(lumaWork, index: 2)
            enc.setTexture(preppedTexForDeconv ?? outLinearR20, index: 3)
            enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
            enc.setBytes(&phys, length: MemoryLayout<OpticalPhysicsConfig>.stride, index: 1)
            enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

            // If System A Bayer micro-deconvolution is also active, run it right after Display-Prep
            if let preppedTex = preppedTexForDeconv {
                var deconvParams = makeDeconvParams()

                enc.setComputePipelineState(rt.pExtractLuma)
                enc.setTexture(preppedTex, index: 0)
                enc.setTexture(lumaWork, index: 1)
                enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
                enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

                enc.setComputePipelineState(rt.pMTFGaussFineH)
                enc.setTexture(lumaWork, index: 0)
                enc.setTexture(blurTmp, index: 1)
                enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
                enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

                enc.setComputePipelineState(rt.pMTFGaussFineV)
                enc.setTexture(blurTmp, index: 0)
                enc.setTexture(fineY, index: 1)
                enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
                enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

                enc.setComputePipelineState(rt.pMTFGaussMidH)
                enc.setTexture(lumaWork, index: 0)
                enc.setTexture(blurTmp, index: 1)
                enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
                enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

                enc.setComputePipelineState(rt.pMTFGaussMidV)
                enc.setTexture(blurTmp, index: 0)
                enc.setTexture(lumaWork, index: 1)
                enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
                enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

                enc.setComputePipelineState(rt.pBayerMicroDeconv)
                enc.setTexture(preppedTex, index: 0)
                enc.setTexture(fineY, index: 1)
                enc.setTexture(lumaWork, index: 2)
                enc.setTexture(outLinearR20, index: 3)
                enc.setBytes(&deconvParams, length: MemoryLayout<BayerMicroDeconvParams>.stride, index: 0)
                enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
            }

            enc.endEncoding()
            return true
        }

        // Serialize shared `ciRec2020.startTask(...)` + tile command encoding across concurrent queues
        // without re-entering the non-recursive `rt.ciLock` when the caller already holds it across commit+wait.
        return ciLockHeld ? encodeBody() : rt.ciLock.withLock(encodeBody)
    }

    // MARK: - Standalone Neutral Technical Diagnostic Output (Zero System C Grading — Gate A!)

    /// Renders System B directly through a fixed neutral ACES2-style viewing transform
    /// (bypassing System C completely) so @verifier can measure true MTF50, texture, noise, and haloing.
    static func renderNeutralTechnicalDiagnostic(
        url: URL,
        crop: Double = 1.0,
        captureBias: Double = 0.0,
        config: TechnicalIQConfig = .init(),
        opticalPhysics: OpticalPhysicsConfig = .v18Bypass,
        tileSize: Int = 1024
    ) -> CGImage? {
        guard let rt = Runtime.shared,
              let dec = makeCleanDecoder(url: url, captureBias: captureBias, scaleFactor: 1.0, config: config),
              let img = croppedRawImage(from: dec.filter, crop: crop) else { return nil }
        let ext = img.extent.integral
        let fullW = Int(ext.width), fullH = Int(ext.height)
        guard fullW >= 8, fullH >= 8 else { return nil }

        let pad = requiredTileOverlap(
            fullWidth: fullW,
            fullHeight: fullH,
            isProRAW: dec.meta.isProRAW,
            isSystemABayer: dec.meta.isSystemABayer,
            config: config,
            opticalPhysics: opticalPhysics,
            decodeMode: dec.meta.decodeMode
        )
        let rowBytes = fullW * 4
        var outBytes = Data(count: fullH * rowBytes)

        let ts = max(256, tileSize)
        var tileTmp = [UInt8](repeating: 0, count: ts * ts * 4)
        var ty = 0
        while ty < fullH {
            let outH = min(ts, fullH - ty)
            var tx = 0
            while tx < fullW {
                let outW = min(ts, fullW - tx)
                let x0 = max(0, tx - pad), y0 = max(0, ty - pad)
                let x1 = min(fullW, tx + outW + pad), y1 = min(fullH, ty + outH + pad)
                let tw = x1 - x0, th = y1 - y0
                let ciY = ext.minY + CGFloat(fullH - y1)
                let ciRect = CGRect(x: ext.minX + CGFloat(x0), y: ciY, width: CGFloat(tw), height: CGFloat(th))

                let ok: Bool = rt.tileLock.withLock {
                    guard let outR20 = rt.acquireLinearOutput(width: tw, height: th),
                          let outDisp = rt.acquireDiagRGBA8(width: outW, height: outH) else { return false }
                    let gpuOK: Bool = rt.ciLock.withLock {
                        guard let cb = rt.queue.makeCommandBuffer() else { return false }
                        guard encodeTechnicalTile(
                            from: img, tileRectCI: ciRect, tileSize: (tw, th), fullSize: (fullW, fullH),
                            meta: dec.meta, config: config, opticalPhysics: opticalPhysics, into: outR20, commandBuffer: cb,
                            ciLockHeld: true
                        ) else { return false }

                        var dp = DiagParams(cropX0: Int32(tx - x0), cropY0: Int32(ty - y0), outW: Int32(outW), outH: Int32(outH))
                        guard let enc = cb.makeComputeCommandEncoder() else { return false }
                        enc.setComputePipelineState(rt.pNeutralDiag)
                        enc.setTexture(outR20, index: 0)
                        enc.setTexture(outDisp, index: 1)
                        enc.setBytes(&dp, length: MemoryLayout<DiagParams>.stride, index: 0)
                        enc.dispatchThreads(MTLSize(width: outW, height: outH, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                        enc.endEncoding()
                        cb.commit()
                        cb.waitUntilCompleted()
                        return cb.status == .completed
                    }
                    guard gpuOK else { return false }

                    let tileRowBytes = outW * 4
                    tileTmp.withUnsafeMutableBytes { tmpPtr in
                        outDisp.getBytes(tmpPtr.baseAddress!, bytesPerRow: tileRowBytes, from: MTLRegionMake2D(0, 0, outW, outH), mipmapLevel: 0)
                        outBytes.withUnsafeMutableBytes { dstPtr in
                            for row in 0..<outH {
                                memcpy(dstPtr.baseAddress!.advanced(by: (ty + row) * rowBytes + tx * 4),
                                       tmpPtr.baseAddress!.advanced(by: row * tileRowBytes),
                                       tileRowBytes)
                            }
                        }
                    }
                    return true
                }
                guard ok else { return nil }
                tx += ts
            }
            ty += ts
        }

        guard let provider = CGDataProvider(data: outBytes as CFData) else { return nil }
        return CGImage(
            width: fullW, height: fullH, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: rowBytes, space: outputDisplayP3,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        )
    }

    static func warm() {
        DispatchQueue.global(qos: .background).asyncAfter(deadline: .now() + 0.6) {
            _ = Runtime.shared
        }
    }

    static func purgeMemory() {
        guideLock.withLock { guideLRU.removeAll() }
        Runtime.shared?.purgeScratch()
    }

    // MARK: - Runtime-Compiled Metal Shaders (Zero .metal Build-Phase Files!)

    private struct TileDimParams {
        var w: Int32
        var h: Int32
        var applyDisplayPrep: UInt32 = 0
        var pad: UInt32 = 0
        var displayPrepMidEV: Float = 0.88
        var displayPrepToeKnee: Float = 0.08
        var pad2: Float = 0.0
        var pad3: Float = 0.0
    }
    private struct BayerMicroDeconvParams {
        var w: Int32
        var h: Int32
        var strength: Float
        var coreThresh: Float
        var maxPosGain: Float
        var minNegGain: Float
        var pad0: Float = 0.0
        var pad1: Float = 0.0
    }
    private struct DiagParams { var cropX0: Int32; var cropY0: Int32; var outW: Int32; var outH: Int32 }

    private static let metalSource: String = """
    #include <metal_stdlib>
    using namespace metal;

    constant float3 kLumaR20 = float3(0.2627f, 0.6780f, 0.0593f);

    // Normalized 5-tap Gaussian kernel (sigma = 0.85, radius 2px, sum == 1.0)
    constant float kMTFGaussFineW[3] = {
        0.47022084f, 0.23537051f, 0.02951907f
    };

    // Normalized 11-tap Gaussian kernel (sigma = 2.40, radius 5px, sum == 1.0)
    constant float kMTFGaussMidW[6] = {
        0.16978788f, 0.15567093f, 0.11998031f,
        0.07773456f, 0.04233698f, 0.01938328f
    };

    struct TileDimParams {
        int   w;
        int   h;
        uint  applyDisplayPrep;
        uint  _pad;
        float displayPrepMidEV;
        float displayPrepToeKnee;
        float _pad2;
        float _pad3;
    };
    static_assert(sizeof(TileDimParams) == 32, "TileDimParams must be 32 bytes");
    struct BayerMicroDeconvParams {
        int   w;
        int   h;
        float strength;
        float coreThresh;
        float maxPosGain;
        float minNegGain;
        float _pad0;
        float _pad1;
    };
    static_assert(sizeof(BayerMicroDeconvParams) == 32, "BayerMicroDeconvParams must be 32 bytes");
    struct DiagParams { int cropX0; int cropY0; int outW; int outH; };

    // Exact 64-byte / 16-byte-aligned layout matching Swift `OpticalPhysicsConfig`
    struct OpticalPhysicsConfig {
        float  mtfHighFreqSoften;          // offset  0
        float  mtfMidFreqBoost;            // offset  4
        float  subtractiveDensityStrength; // offset  8
        float  linearBloomStrength;        // offset 12
        float  linearBloomThreshold;       // offset 16
        float  halationStrength;           // offset 20
        float  halationThreshold;          // offset 24
        float  depthHazeStrength;          // offset 28
        float3 depthHazeTint;              // offset 32 (16B align/stride)
        float  grainStrength;              // offset 48
        float  _pad0;                      // offset 52
        float  _pad1;                      // offset 56
        float  _pad2;                      // offset 60
    }; // sizeof == 64, alignof == 16

    static_assert(sizeof(OpticalPhysicsConfig) == 64, "OpticalPhysicsConfig must be 64 bytes");
    static_assert(alignof(OpticalPhysicsConfig) == 16, "OpticalPhysicsConfig must be 16-byte aligned");

    kernel void v9SysBExtractLuma(
        texture2d<float, access::read>  inR20 [[texture(0)]],
        texture2d<float, access::write> origY [[texture(1)]],
        constant TileDimParams& p             [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.w || int(gid.y) >= p.h) return;
        float3 c = inR20.read(gid).rgb;
        c = select(float3(0.0f), c, isfinite(c));
        c = clamp(c, float3(-4.0f), float3(16.0f));
        float y = max(dot(c, kLumaR20), 0.0f);
        origY.write(float4(y, 0.0f, 0.0f, 1.0f), gid);
    }

    kernel void v9SysBMTFGaussFineH(
        texture2d<float, access::read>  src [[texture(0)]],
        texture2d<float, access::write> dst [[texture(1)]],
        constant TileDimParams& p           [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.w || int(gid.y) >= p.h) return;
        int x = int(gid.x);
        int maxX = p.w - 1;
        float sum = kMTFGaussFineW[0] * src.read(gid).r;
        for (int r = 1; r <= 2; ++r) {
            float xm = src.read(uint2(uint(max(0, x - r)), gid.y)).r;
            float xp = src.read(uint2(uint(min(maxX, x + r)), gid.y)).r;
            sum += kMTFGaussFineW[r] * (xm + xp);
        }
        dst.write(float4(sum, 0.0f, 0.0f, 1.0f), gid);
    }

    kernel void v9SysBMTFGaussFineV(
        texture2d<float, access::read>  src [[texture(0)]],
        texture2d<float, access::write> dst [[texture(1)]],
        constant TileDimParams& p           [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.w || int(gid.y) >= p.h) return;
        int y = int(gid.y);
        int maxY = p.h - 1;
        float sum = kMTFGaussFineW[0] * src.read(gid).r;
        for (int r = 1; r <= 2; ++r) {
            float ym = src.read(uint2(gid.x, uint(max(0, y - r)))).r;
            float yp = src.read(uint2(gid.x, uint(min(maxY, y + r)))).r;
            sum += kMTFGaussFineW[r] * (ym + yp);
        }
        dst.write(float4(sum, 0.0f, 0.0f, 1.0f), gid);
    }

    kernel void v9SysBMTFGaussMidH(
        texture2d<float, access::read>  src [[texture(0)]],
        texture2d<float, access::write> dst [[texture(1)]],
        constant TileDimParams& p           [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.w || int(gid.y) >= p.h) return;
        int x = int(gid.x);
        int maxX = p.w - 1;
        float sum = kMTFGaussMidW[0] * src.read(gid).r;
        for (int r = 1; r <= 5; ++r) {
            float xm = src.read(uint2(uint(max(0, x - r)), gid.y)).r;
            float xp = src.read(uint2(uint(min(maxX, x + r)), gid.y)).r;
            sum += kMTFGaussMidW[r] * (xm + xp);
        }
        dst.write(float4(sum, 0.0f, 0.0f, 1.0f), gid);
    }

    kernel void v9SysBMTFGaussMidV(
        texture2d<float, access::read>  src [[texture(0)]],
        texture2d<float, access::write> dst [[texture(1)]],
        constant TileDimParams& p           [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.w || int(gid.y) >= p.h) return;
        int y = int(gid.y);
        int maxY = p.h - 1;
        float sum = kMTFGaussMidW[0] * src.read(gid).r;
        for (int r = 1; r <= 5; ++r) {
            float ym = src.read(uint2(gid.x, uint(max(0, y - r)))).r;
            float yp = src.read(uint2(gid.x, uint(min(maxY, y + r)))).r;
            sum += kMTFGaussMidW[r] * (ym + yp);
        }
        dst.write(float4(sum, 0.0f, 0.0f, 1.0f), gid);
    }

    // Halo-free, deterministic, hue-preserving Photochemical Display-Prep Transform
    // matching `DefinitiveTechnicalIQEngine.applyPhotochemicalDisplayPrep(_:midLiftEV:toeKnee:)` bit-for-bit.
    inline float3 applyPhotochemicalDisplayPrep(float3 rgb, float midLiftEV, float toeKnee) {
        float3 c = select(float3(0.0f), rgb, isfinite(rgb));
        float y = max(0.0f, dot(c, kLumaR20));
        if (!isfinite(y) || y <= 1e-6f) {
            return float3(0.0f);
        }
        // Black-anchored Hermite toe: exact 1.0x at y = 0, rising smoothly to +midLiftEV midtones at y >= toeKnee
        float safeKnee = max(1e-4f, isfinite(toeKnee) ? toeKnee : 0.08f);
        float safeMidEV = isfinite(midLiftEV) ? midLiftEV : 0.88f;
        float t = clamp(y / safeKnee, 0.0f, 1.0f);
        float toeT = t * t * (3.0f - 2.0f * t);
        float midGain = exp2(safeMidEV);
        float gain = 1.0f + (midGain - 1.0f) * toeT;
        float yLift = y * gain;

        // C¹-continuous rational luminance shoulder (slope == 1.0 at knee 0.55, asymptote 0.985 < 1.0)
        const float shoulderStart = 0.55f;
        const float shoulderHeadroom = 0.435f;
        float yOut = yLift;
        if (yLift > shoulderStart) {
            float d = yLift - shoulderStart;
            yOut = shoulderStart + shoulderHeadroom * (d / (d + shoulderHeadroom));
        }
        float3 out = c * (yOut / y);

        // C¹-continuous luminance- & hue-preserving highlight chroma rolloff (keeps max channel < 0.995)
        float peak = max(out.r, max(out.g, out.b));
        float peakKnee = max(0.82f, yOut);
        if (peak > peakKnee && peak > yOut + 1e-5f) {
            float peakHeadroom = 0.995f - peakKnee;
            float dP = peak - peakKnee;
            float peakOut = peakKnee + peakHeadroom * (dP / (dP + peakHeadroom));
            float alpha = clamp((peakOut - yOut) / (peak - yOut), 0.0f, 1.0f);
            float3 gray = float3(yOut);
            out = gray + (out - gray) * alpha;
        }
        return out;
    }

    // 1-pass Photochemical Display-Prep kernel for pure non-ProRAW Bayer DNG tiles (.rgba16Float Extended Linear Rec.2020)
    kernel void v9SysBPhotochemicalDisplayPrep(
        texture2d<float, access::read>  inR20  [[texture(0)]],
        texture2d<float, access::write> outR20 [[texture(1)]],
        constant TileDimParams& p              [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.w || int(gid.y) >= p.h) return;
        float3 rgb = inR20.read(gid).rgb;
        float3 prepped = applyPhotochemicalDisplayPrep(rgb, p.displayPrepMidEV, p.displayPrepToeKnee);
        outR20.write(float4(prepped, 1.0f), gid);
    }

    // Combined Display-Prep + Rec.2020 perceptual luminance extraction for System A Bayer micro-deconvolution
    kernel void v9SysBDisplayPrepAndLuma(
        texture2d<float, access::read>  inR20      [[texture(0)]],
        texture2d<float, access::write> preppedR20 [[texture(1)]],
        texture2d<float, access::write> outLuma    [[texture(2)]],
        constant TileDimParams& p                  [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.w || int(gid.y) >= p.h) return;
        float3 rgb = inR20.read(gid).rgb;
        float3 prepped = applyPhotochemicalDisplayPrep(rgb, p.displayPrepMidEV, p.displayPrepToeKnee);
        preppedR20.write(float4(prepped, 1.0f), gid);
        float y = max(dot(prepped, kLumaR20), 1e-5f);
        outLuma.write(float4(y, 0.0f, 0.0f, 1.0f), gid);
    }

    // Direct Linear Extended Rec.2020 (D65) -> OKLab conversion (M_sRGB_to_LMS * M_Rec2020_to_sRGB)
    inline float3 linearRec2020ToOKLab(float3 c) {
        float3 rgb = max(select(float3(0.0f), c, isfinite(c)), float3(0.0f));
        float l = 0.61675579f * rgb.r + 0.36019840f * rgb.g + 0.02304582f * rgb.b;
        float m = 0.26513307f * rgb.r + 0.63583937f * rgb.g + 0.09902757f * rgb.b;
        float s = 0.10010264f * rgb.r + 0.20390652f * rgb.g + 0.69599085f * rgb.b;
        float l_ = pow(max(l, 0.0f), 1.0f / 3.0f);
        float m_ = pow(max(m, 0.0f), 1.0f / 3.0f);
        float s_ = pow(max(s, 0.0f), 1.0f / 3.0f);
        return float3(
            0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
            1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
            0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_
        );
    }

    // Lightweight, halo-proof optical demosaic micro-contrast recovery strictly for System A Bayer DNGs.
    // Band-pass DoG (fine sigma=0.85 minus mid sigma=2.40) targets 1.0-2.5px demosaic softness while
    // rejecting 1px Nyquist noise and broad >3px halos, with soft coring, OKLab skin/sky protection,
    // highlight bright-overshoot damping, and strict +-0.15 EV gain clamping.
    kernel void v9SysBBayerMicroDeconv(
        texture2d<float, access::read>  preppedR20 [[texture(0)]],
        texture2d<float, access::read>  fineY      [[texture(1)]],
        texture2d<float, access::read>  midY       [[texture(2)]],
        texture2d<float, access::write> outR20     [[texture(3)]],
        constant BayerMicroDeconvParams& p         [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.w || int(gid.y) >= p.h) return;
        float3 rgb = preppedR20.read(gid).rgb;
        rgb = select(float3(0.0f), rgb, isfinite(rgb));

        float yFine = fineY.read(gid).r;
        float yMid  = midY.read(gid).r;
        float dog = (yFine - yMid) / max(yMid, 0.015f);
        float absDog = abs(dog);
        float coredDog = sign(dog) * max(0.0f, absDog - p.coreThresh)
                       * smoothstep(p.coreThresh, p.coreThresh * 2.5f, absDog);

        // OKLab skin and sky protection masks
        float3 lab = linearRec2020ToOKLab(rgb);
        float C = length(lab.yz);
        float hDeg = (C > 1e-5f) ? (atan2(lab.z, lab.y) * 57.2957795f) : 0.0f;
        if (hDeg < 0.0f) hDeg += 360.0f;

        float dhSkin = abs(fmod(hDeg - 48.0f + 540.0f, 360.0f) - 180.0f);
        float skinHW = exp(-(dhSkin * dhSkin) / (18.0f * 18.0f));
        float skinCW = smoothstep(0.018f, 0.042f, C) * (1.0f - smoothstep(0.115f, 0.175f, C));
        float skinLW = smoothstep(0.20f, 0.36f, lab.x) * (1.0f - smoothstep(0.84f, 0.96f, lab.x));
        float skinW  = clamp(skinHW * skinCW * skinLW, 0.0f, 1.0f);

        float skyHW = smoothstep(188.0f, 206.0f, hDeg) * (1.0f - smoothstep(268.0f, 285.0f, hDeg));
        float skyCW = smoothstep(0.025f, 0.055f, C);
        float skyLW = smoothstep(0.40f, 0.54f, lab.x);
        float skyW  = clamp(skyHW * skyCW * skyLW, 0.0f, 1.0f);

        float effStrength = p.strength * (1.0f - 0.78f * skinW) * (1.0f - 0.88f * skyW);
        float delta = effStrength * coredDog;
        if (delta > 0.0f) {
            // Asymmetrically damp positive bright-side overshoot near highlights (yMid > 0.65)
            float hiDamp = 1.0f - 0.80f * smoothstep(0.65f, 0.92f, yMid);
            delta *= hiDamp;
        }
        float gain = clamp(1.0f + delta, p.minNegGain, p.maxPosGain);
        outR20.write(float4(rgb * gain, 1.0f), gid);
    }

    // 2-level DoG MTF luminance shaping recombined onto signed Extended Linear Rec.2020 RGB
    kernel void v9SysBMTFApply(
        texture2d<float, access::read>  inR20  [[texture(0)]],
        texture2d<float, access::read>  fineY  [[texture(1)]],
        texture2d<float, access::read>  midY   [[texture(2)]],
        texture2d<float, access::write> outR20 [[texture(3)]],
        constant TileDimParams& p              [[buffer(0)]],
        constant OpticalPhysicsConfig& phys    [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.w || int(gid.y) >= p.h) return;
        float3 rgb = inR20.read(gid).rgb;
        rgb = select(float3(0.0f), rgb, isfinite(rgb));
        rgb = clamp(rgb, float3(-4.0f), float3(16.0f));
        float y = max(dot(rgb, kLumaR20), 0.0f);
        float yFine = fineY.read(gid).r;
        float yMid  = midY.read(gid).r;

        float hf = y - yFine;
        float mf = yFine - yMid;
        float yShaped = max(0.0f, y - (phys.mtfHighFreqSoften * hf) + (phys.mtfMidFreqBoost * mf));
        float ratio = clamp(yShaped / max(y, 1e-5f), 0.75f, 1.30f);
        float3 outRGB = rgb * ratio;
        if (p.applyDisplayPrep != 0u) {
            outRGB = applyPhotochemicalDisplayPrep(outRGB, p.displayPrepMidEV, p.displayPrepToeKnee);
        }
        outR20.write(float4(outRGB, 1.0f), gid);
    }

    // Standalone neutral technical viewing transform (ACES2-style backbone s2=0.40, g=1.44, t1=0.028, w=15.0)
    // ZERO System C creative look or adaptive ops — exclusively for Gate-A technical sharpness/noise verification.
    inline float mmNeutral(float x) {
        float xp = pow(max(x, 0.0f), 1.44f);
        float f = xp / (xp + pow(0.40f, 1.44f));
        return (f * f) / (f + 0.028f);
    }

    kernel void v9SysBNeutralDiagnostic(
        texture2d<float, access::read>  inR20   [[texture(0)]],
        texture2d<float, access::write> outRGBA [[texture(1)]],
        constant DiagParams& p                  [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.outW || int(gid.y) >= p.outH) return;
        float3 c = inR20.read(uint2(uint(p.cropX0 + int(gid.x)), uint(p.cropY0 + int(gid.y)))).rgb;
        float y = max(dot(c, kLumaR20), 0.0f);
        float mn = min(c.r, min(c.g, c.b));
        if (mn < 0.0f && y > 1e-7f) {
            float t = y / (y - mn);
            c = max(float3(0.0f), float3(y) + t * (c - float3(y)));
        } else if (mn < 0.0f) {
            c = float3(0.0f);
        }
        float wNorm = mmNeutral(15.0f);
        float yMapped = clamp(mmNeutral(y) / max(wNorm, 1e-5f), 0.0f, 1.0f);
        float3 r20Mapped = (y > 1e-6f) ? c * (yMapped / y) : float3(0.0f);
        float3 p3 = float3(
             1.34357825f * r20Mapped.r - 0.28217967f * r20Mapped.g - 0.06139858f * r20Mapped.b,
            -0.06529745f * r20Mapped.r + 1.07578792f * r20Mapped.g - 0.01049046f * r20Mapped.b,
             0.00282179f * r20Mapped.r - 0.01959849f * r20Mapped.g + 1.01677671f * r20Mapped.b
        );
        p3 = clamp(p3, 0.0f, 1.0f);
        float3 srgb = select(1.055f * pow(p3, 1.0f / 2.4f) - 0.055f, 12.92f * p3, p3 <= 0.0031308f);
        outRGBA.write(float4(srgb, 1.0f), gid);
    }
    """

    // MARK: - Pooled Scratch Metal Runtime

    private final class Runtime: @unchecked Sendable {
        static let shared: Runtime? = Runtime()

        let device: MTLDevice
        let queue: MTLCommandQueue
        let stripQueue: MTLCommandQueue
        let ciRec2020: CIContext
        let ciStripRec2020: CIContext
        let pExtractLuma: MTLComputePipelineState
        let pMTFGaussFineH: MTLComputePipelineState
        let pMTFGaussFineV: MTLComputePipelineState
        let pMTFGaussMidH: MTLComputePipelineState
        let pMTFGaussMidV: MTLComputePipelineState
        let pMTFApply: MTLComputePipelineState
        let pPhotochemicalDisplayPrep: MTLComputePipelineState
        let pDisplayPrepAndLuma: MTLComputePipelineState
        let pBayerMicroDeconv: MTLComputePipelineState
        let pNeutralDiag: MTLComputePipelineState

        let tileLock = NSLock()
        let ciLock = NSLock()
        let stripLock = NSLock()
        private let scratchLock = NSLock()
        private var freeRawInPool: [MTLTexture] = []
        private var freeRGBA16Pool: [MTLTexture] = []
        private var freeR32Pool: [MTLTexture] = []
        private var diagLinTex: MTLTexture?
        private var diagOutTex: MTLTexture?

        private init?() {
            guard OpticalPhysicsConfig.verifyMetalLayout(),
                  MemoryLayout<TileDimParams>.stride == 32,
                  MemoryLayout<BayerMicroDeconvParams>.stride == 32 else {
                DefinitiveTechnicalIQEngine.log.error("System B Swift/Metal uniform layout mismatch")
                return nil
            }
            guard let dev = DefinitiveTechnicalIQEngine.sharedDevice ?? MTLCreateSystemDefaultDevice(),
                  let q = DefinitiveTechnicalIQEngine.sharedCommandQueue ?? dev.makeCommandQueue(),
                  let sq = dev.makeCommandQueue() else { return nil }
            self.device = dev
            self.queue = q
            self.stripQueue = sq
            self.ciRec2020 = CIContext(mtlCommandQueue: q, options: [
                .workingColorSpace: DefinitiveTechnicalIQEngine.workingRec2020,
                .workingFormat: CIFormat.RGBAh,
                .cacheIntermediates: false,
            ])
            self.ciStripRec2020 = CIContext(mtlCommandQueue: sq, options: [
                .workingColorSpace: DefinitiveTechnicalIQEngine.workingRec2020,
                .workingFormat: CIFormat.RGBAh,
                .cacheIntermediates: false,
            ])
            let functionNames = [
                "v9SysBExtractLuma",
                "v9SysBMTFGaussFineH",
                "v9SysBMTFGaussFineV",
                "v9SysBMTFGaussMidH",
                "v9SysBMTFGaussMidV",
                "v9SysBMTFApply",
                "v9SysBPhotochemicalDisplayPrep",
                "v9SysBDisplayPrepAndLuma",
                "v9SysBBayerMicroDeconv",
                "v9SysBNeutralDiagnostic",
            ]
            guard let pipelines = MetalPipelineCache.loadComputePipelines(
                device: dev,
                engineID: "SysBTechIQ",
                mslSource: DefinitiveTechnicalIQEngine.metalSource,
                functionNames: functionNames
            ),
            let pExtractLuma = pipelines["v9SysBExtractLuma"],
            let pMTFGaussFineH = pipelines["v9SysBMTFGaussFineH"],
            let pMTFGaussFineV = pipelines["v9SysBMTFGaussFineV"],
            let pMTFGaussMidH = pipelines["v9SysBMTFGaussMidH"],
            let pMTFGaussMidV = pipelines["v9SysBMTFGaussMidV"],
            let pMTFApply = pipelines["v9SysBMTFApply"],
            let pPhotochemicalDisplayPrep = pipelines["v9SysBPhotochemicalDisplayPrep"],
            let pDisplayPrepAndLuma = pipelines["v9SysBDisplayPrepAndLuma"],
            let pBayerMicroDeconv = pipelines["v9SysBBayerMicroDeconv"],
            let pNeutralDiag = pipelines["v9SysBNeutralDiagnostic"] else {
                DefinitiveTechnicalIQEngine.log.error("System B Metal pipeline cache load failed")
                return nil
            }
            self.pExtractLuma              = pExtractLuma
            self.pMTFGaussFineH            = pMTFGaussFineH
            self.pMTFGaussFineV            = pMTFGaussFineV
            self.pMTFGaussMidH             = pMTFGaussMidH
            self.pMTFGaussMidV             = pMTFGaussMidV
            self.pMTFApply                 = pMTFApply
            self.pPhotochemicalDisplayPrep = pPhotochemicalDisplayPrep
            self.pDisplayPrepAndLuma       = pDisplayPrepAndLuma
            self.pBayerMicroDeconv         = pBayerMicroDeconv
            self.pNeutralDiag              = pNeutralDiag
        }

        /// Checks out an `.rgba16Float` render-target texture for RAW tile decode / Display-Prep,
        /// returning tile-sized buffers to a small concurrency-safe pool once `cb` completes.
        /// R4 Fix #3: Strictly requires exact dimension matches (`$0.width == w && $0.height == h`) — NEVER `>=`.
        func checkoutRawIn(width w: Int, height h: Int, commandBuffer cb: MTLCommandBuffer) -> MTLTexture? {
            let isSmallTile = (w <= 320 && h <= 320)
            let tex: MTLTexture? = scratchLock.withLock {
                if !isSmallTile {
                    if let idx = freeRawInPool.firstIndex(where: { $0.width == w && $0.height == h }) {
                        return freeRawInPool.remove(at: idx)
                    }
                }
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
                d.usage = [.shaderRead, .shaderWrite, .renderTarget]
                d.storageMode = .private
                return device.makeTexture(descriptor: d)
            }
            guard let rawIn = tex else { return nil }
            if !isSmallTile {
                cb.addCompletedHandler { [weak self] _ in
                    guard let self else { return }
                    self.scratchLock.withLock {
                        if self.freeRawInPool.count < 2, rawIn.width <= 1600, rawIn.height <= 1600 {
                            self.freeRawInPool.append(rawIn)
                        }
                    }
                }
            }
            return rawIn
        }

        /// Concurrency-safe per-command-buffer `.rgba16Float` compute scratch checkout for Display-Prepped RGB tiles.
        /// R4 Fix #3: Strictly requires exact dimension matches (`$0.width == w && $0.height == h`) — NEVER `>=`.
        func checkoutRGBA16Scratch(width w: Int, height h: Int, commandBuffer cb: MTLCommandBuffer) -> MTLTexture? {
            let isSmallTile = (w <= 320 && h <= 320)
            let tex: MTLTexture? = scratchLock.withLock {
                if !isSmallTile {
                    if let idx = freeRGBA16Pool.firstIndex(where: { $0.width == w && $0.height == h }) {
                        return freeRGBA16Pool.remove(at: idx)
                    }
                }
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
                d.usage = [.shaderRead, .shaderWrite]
                d.storageMode = .private
                return device.makeTexture(descriptor: d)
            }
            guard let scratch = tex else { return nil }
            if !isSmallTile {
                cb.addCompletedHandler { [weak self] _ in
                    guard let self else { return }
                    self.scratchLock.withLock {
                        if self.freeRGBA16Pool.count < 4, scratch.width <= 1600, scratch.height <= 1600 {
                            self.freeRGBA16Pool.append(scratch)
                        }
                    }
                }
            }
            return scratch
        }

        /// Concurrency-safe per-command-buffer `.r32Float` compute scratch checkout for DoG luminance/blur passes.
        /// R4 Fix #3: Strictly requires exact dimension matches (`$0.width == w && $0.height == h`) — NEVER `>=`.
        func checkoutR32Scratch(width w: Int, height h: Int, commandBuffer cb: MTLCommandBuffer) -> MTLTexture? {
            let isSmallTile = (w <= 320 && h <= 320)
            let tex: MTLTexture? = scratchLock.withLock {
                if !isSmallTile {
                    if let idx = freeR32Pool.firstIndex(where: { $0.width == w && $0.height == h }) {
                        return freeR32Pool.remove(at: idx)
                    }
                }
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: w, height: h, mipmapped: false)
                d.usage = [.shaderRead, .shaderWrite]
                d.storageMode = .private
                return device.makeTexture(descriptor: d)
            }
            guard let scratch = tex else { return nil }
            if !isSmallTile {
                cb.addCompletedHandler { [weak self] _ in
                    guard let self else { return }
                    self.scratchLock.withLock {
                        if self.freeR32Pool.count < 6, scratch.width <= 1600, scratch.height <= 1600 {
                            self.freeR32Pool.append(scratch)
                        }
                    }
                }
            }
            return scratch
        }

        func acquireLinearOutput(width w: Int, height h: Int) -> MTLTexture? {
            if let existing = diagLinTex, existing.width == w, existing.height == h { return existing }
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite, .renderTarget]
            d.storageMode = .private
            diagLinTex = device.makeTexture(descriptor: d)
            return diagLinTex
        }

        func acquireDiagRGBA8(width w: Int, height h: Int) -> MTLTexture? {
            if let existing = diagOutTex, existing.width == w, existing.height == h { return existing }
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .shared
            diagOutTex = device.makeTexture(descriptor: d)
            return diagOutTex
        }

        func purgeScratch() {
            scratchLock.withLock {
                freeRawInPool.removeAll()
                freeRGBA16Pool.removeAll()
                freeR32Pool.removeAll()
            }
            tileLock.withLock {
                diagLinTex = nil; diagOutTex = nil
            }
        }
    }
}
