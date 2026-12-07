import CoreImage
import Foundation
import ImageIO
import Metal
import simd

/// Isolated, Reversible Phase 3 Experimental Photographic Engine (`PhotoEngineV4`).
///
/// Architecture (Apache-2.0 compatible — ACES 2.0 backbone + Leica-calibrated photographic
/// tonal separation + exposure-dependent subtractive color density + ISO-adaptive halo-free
/// Guided Filter mid-frequency clarity):
///   - Non-destructive & opt-in: controlled via `PhotoEngineV4.activeEngine` (defaults to `.legacyV3`,
///     or override via launch arg `-render-engine a4` / `-render-engine a0` / UserDefaults).
///   - Supports switching cleanly between `a4` (Refined Phase 3), `a0` (Locked Phase 2), and legacy V3.
///   - Shares one verified 65^3 RGBA16Float 3D LUT in log2-shaper Linear Rec.2020 (`[-8.0, +5.0]` EV)
///     with exact 6-tetrahedron Sakamoto interpolation on Metal GPU (<1 ms/frame on Apple Silicon).
///   - Explicitly separates ProRAW scene-linear capture from display-referred live ISP preview frames
///     rather than assuming a shared LUT automatically guarantees preview/still parity.
enum PhotoEngineV4 {

    enum EngineMode: String, CaseIterable {
        case legacyV3 = "v3"
        case experimentalA0 = "a0"
        case experimentalA4 = "a4"
        case experimentalA42 = "a42"
        case experimentalC2 = "c2"
    }

    #if BETTERCAM_V4_TRIAL
    static let compiledTrialBuild = true
    #else
    static let compiledTrialBuild = false
    #endif

    /// Runtime engine selector (compiled into `BetterCam V4 Trial` via `BETTERCAM_V4_TRIAL` so it
    /// persists even when unplugged or relaunched from the Home Screen; overridable via `-render-engine`).
    static var activeEngine: EngineMode {
        get {
            if let raw = UserDefaults.standard.string(forKey: "render-engine")?.lowercased(),
               let parsed = EngineMode(rawValue: raw) {
                return parsed
            }
            return compiledTrialBuild ? .experimentalC2 : .legacyV3
        }
        set {
            UserDefaults.standard.set(newValue.rawValue, forKey: "render-engine")
        }
    }

    static var isActive: Bool { activeEngine != .legacyV3 }

    static var activeLUTFileName: String {
        switch activeEngine {
        case .experimentalA0:  return "a0_lut65_r20_to_p3"
        case .experimentalA4:  return "a4_lut65_r20_to_p3"
        case .experimentalA42: return "a42_lut65_r20_to_p3"
        case .experimentalC2:  return "c2_lut65_r20_to_p3"
        case .legacyV3:        return "none"
        }
    }

    static var hudBadge: String {
        switch activeEngine {
        case .experimentalC2:  return "V4 C2"
        case .experimentalA42: return "V4 A4.2"
        case .experimentalA4:  return "V4 A4"
        case .experimentalA0:  return "V4 A0"
        case .legacyV3:        return "V3"
        }
    }

    /// Controlled On-Device Acquisition Test Flags (reversible via launch args / UserDefaults):
    ///   - `-v4-pro-raw-ettr-off YES` : Disables forced -1.0 EV highlight bias on ProRAW (default true when V4 active)
    ///   - `-v4-ltm 0.45`             : ProRAW `localToneMapAmount` (default 0.45 for A4.2, 0.35 for locked A4/A0)
    ///   - `-v4-max-shutter 0.0167`   : Optional controlled max exposure duration cap (default nil = native AE!)
    ///   - `-v4-retain-raw YES`       : Forces full Diagnostic Capture Retention (RAW + Apple companion + JSON + still)
    enum AcquisitionConfig {
        static var disableProRAWAdaptiveBias: Bool {
            if UserDefaults.standard.object(forKey: "v4-pro-raw-ettr-off") != nil {
                return UserDefaults.standard.bool(forKey: "v4-pro-raw-ettr-off")
            }
            return PhotoEngineV4.isActive
        }

        static var proRAWLocalToneMap: Float {
            if UserDefaults.standard.object(forKey: "v4-ltm") != nil {
                return min(1.0, max(0.0, UserDefaults.standard.float(forKey: "v4-ltm")))
            }
            switch PhotoEngineV4.activeEngine {
            case .experimentalC2:  return 0.50
            case .experimentalA42: return 0.45
            default:               return 0.35
            }
        }

        /// Optional controlled shutter floor in seconds (e.g. `1.0 / 60.0`); `nil` leaves Apple native AE untouched.
        static var controlledMaxExposureSeconds: Double? {
            guard UserDefaults.standard.object(forKey: "v4-max-shutter") != nil else { return nil }
            let val = UserDefaults.standard.double(forKey: "v4-max-shutter")
            return (val >= 1.0 / 1000.0 && val <= 1.0) ? val : nil
        }

        static var retainDiagnostics: Bool {
            PhotoEngineV4.compiledTrialBuild
                || Diagnostics.enabled
                || UserDefaults.standard.bool(forKey: "v4-retain-raw")
        }
    }

    static let lutDim: Int = 65
    static let lutLogMin: Float = -8.0
    static let lutLogMax: Float = 5.0
    static let lutEps: Float = pow(2.0, -8.0)

    struct Analysis {
        let exposureEV: Double
        let shadowRecovery: Double
        let iso: Double
        let isProRAW: Bool
        let baselineExposure: Float
        let midKey: Double
        let p50: Double
        let p90: Double
        let p95: Double
        let p98: Double

        static let identity = Analysis(
            exposureEV: 0, shadowRecovery: 0, iso: 100, isProRAW: false, baselineExposure: 0,
            midKey: 0.18, p50: 0.18, p90: 0.6, p95: 0.8, p98: 1.0
        )
    }

    // MARK: - 1. Corrected Common RAW Decode (Fixes Phase 1/2 Verified V3 Defects)

    /// Pure scene-linear RAW decoder with verified Phase 2/3 fixes:
    ///   - `extendedDynamicRangeAmount = 0` (eliminates 1.6x–2.9x artificial highlight inflation)
    ///   - Validated ProRAW `localToneMapAmount = 0.35` (configurable for on-device sweeps)
    ///   - ISO-adaptive clean noise reduction (`colorNR = 0.55`, ISO-gated `lumaNR`)
    ///   - Zero Apple sharpening, detail, contrast, boost, or premature gamut clipping
    static func makeCleanDecoder(
        _ url: URL,
        captureBias: Double = 0,
        localToneMap: Float? = nil
    ) -> (filter: CIRAWFilter, iso: Double, baselineExposure: Float)? {
        guard let raw = CIRAWFilter(imageURL: url) else { return nil }
        let iso = readISO(url)
        let savedBL = raw.baselineExposure
        raw.isDraftModeEnabled = false
        raw.boostAmount = 0
        raw.boostShadowAmount = 0
        raw.shadowBias = 0
        let ltm = localToneMap ?? AcquisitionConfig.proRAWLocalToneMap
        if raw.isLocalToneMapSupported { raw.localToneMapAmount = ltm }
        if raw.isContrastSupported { raw.contrastAmount = 0 }
        if raw.isDetailSupported { raw.detailAmount = 0 }
        if raw.isSharpnessSupported { raw.sharpnessAmount = 0 }
        let lumaNR: Float
        if PhotoEngineV4.activeEngine == .experimentalC2 && raw.isLocalToneMapSupported {
            // ProRAW already carries Apple multi-frame Deep Fusion denoising; adding extra CIRAW lumaNR
            // below ISO 500 destroyed ~27% of fine optical texture. Keep 0 through ISO 500, then gently ramp.
            lumaNR = iso <= 500.0 ? 0.0 : min(0.22, Float(log2(iso / 500.0)) * 0.08)
        } else {
            lumaNR = iso <= 160.0 ? 0.0 : min(0.40, Float(log2(iso / 160.0)) * 0.10)
        }
        if raw.isLuminanceNoiseReductionSupported { raw.luminanceNoiseReductionAmount = lumaNR }
        if raw.isColorNoiseReductionSupported { raw.colorNoiseReductionAmount = 0.55 }
        raw.isGamutMappingEnabled = false
        raw.extendedDynamicRangeAmount = 0
        raw.baselineExposure = 0
        raw.exposure = savedBL + Float(captureBias)
        return (raw, iso, savedBL)
    }

    static func readISO(_ url: URL) -> Double {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any],
              let exif = props[kCGImagePropertyExifDictionary as String] as? [String: Any],
              let isos = exif[kCGImagePropertyExifISOSpeedRatings as String] as? [Double],
              let first = isos.first, first > 0 else { return 100.0 }
        return first
    }

    private static let r2020Space = CGColorSpace(name: CGColorSpace.extendedLinearITUR_2020)!
    private static let analysisCtx = CIContext(options: [
        .workingColorSpace: CGColorSpace(name: CGColorSpace.extendedLinearITUR_2020)!,
        .workingFormat: CIFormat.RGBAf,
        .cacheIntermediates: false,
    ])
    private static let analysisLock = NSLock()
    private static var analysisCache: [String: Analysis] = [:]

    private static func centerCrop(_ img: CIImage, _ crop: Double) -> CIImage {
        guard crop > 1.001 else { return img }
        let e = img.extent
        let w = (e.width / crop).rounded(), h = (e.height / crop).rounded()
        let x = (e.midX - w / 2).rounded(), y = (e.midY - h / 2).rounded()
        return img.cropped(to: CGRect(x: x, y: y, width: w, height: h))
            .transformed(by: CGAffineTransform(translationX: -x, y: -y))
    }

    /// Lighting-Hierarchy-Preserving Bounded Exposure Placement (Phase 3 A1/A4):
    /// Exact numerical port of `phase3_a1_exposure_tone.py:compute_ev_strategy(..., "hier")`.
    static func analyzeSceneLinear(
        _ r2020Floats: [Float],
        width: Int,
        height: Int,
        iso: Double,
        isProRAW: Bool,
        baselineExposure: Float,
        vfAnchor: [Double]? = nil
    ) -> Analysis {
        var allY: [Double] = []
        var ctrY: [Double] = []
        allY.reserveCapacity((width / 2) * (height / 2))
        ctrY.reserveCapacity((width / 3) * (height / 3))

        let x0 = Int(Double(width) * 0.18), x1 = Int(Double(width) * 0.82)
        let y0 = Int(Double(height) * 0.20), y1 = Int(Double(height) * 0.82)

        for y in stride(from: 0, to: height, by: 2) {
            for x in stride(from: 0, to: width, by: 2) {
                let i = (y * width + x) * 4
                let r = max(0.0, Double(r2020Floats[i]))
                let g = max(0.0, Double(r2020Floats[i + 1]))
                let b = max(0.0, Double(r2020Floats[i + 2]))
                let luma = 0.2627002 * r + 0.6779981 * g + 0.0593017 * b
                if luma > 1e-6 {
                    allY.append(luma)
                    if x >= x0 && x <= x1 && y >= y0 && y <= y1 {
                        ctrY.append(luma)
                    }
                }
            }
        }
        guard allY.count >= 64 else { return .identity }
        allY.sort()
        if ctrY.count < 32 { ctrY = allY } else { ctrY.sort() }
        let n = allY.count - 1
        let p50 = allY[Int(0.50 * Double(n))]
        let p90 = allY[Int(0.90 * Double(n))]
        let p95 = allY[Int(0.95 * Double(n))]
        let p98 = allY[Int(0.98 * Double(n))]

        func gmean(_ arr: [Double], _ lo: Double, _ hi: Double) -> Double {
            let i0 = Int(lo * Double(arr.count - 1))
            let i1 = max(i0 + 1, Int(hi * Double(arr.count - 1)))
            var sum = 0.0
            for k in i0...i1 { sum += log(max(arr[k], 1e-6)) }
            return exp(sum / Double(i1 - i0 + 1))
        }
        let midAll = gmean(allY, 0.18, 0.68)
        let midCtr = gmean(ctrY, 0.18, 0.70)
        let effKey = 0.40 * midAll + 0.60 * midCtr

        let isC2  = (PhotoEngineV4.activeEngine == .experimentalC2)
        let isA42 = (PhotoEngineV4.activeEngine == .experimentalA42)
        let ev: Double
        var shadowRec: Double = 0.0
        if p50 < 0.008 && p95 < 0.05 {
            // True unboosted dark night Bayer RAW
            let ev95 = log2(0.48 / max(p95, 1e-5))
            let ev98 = log2(1.25 / max(p98, 1e-5))
            ev = min(4.2, max(0.0, 0.60 * ev95 + 0.40 * ev98))
        } else {
            let targetKey = isC2 ? 0.174 : (isA42 ? 0.172 : 0.165)
            var rawEV = log2(targetKey / max(effKey, 1e-5))

            // Optional Viewfinder Anchor Blending (when captured with valid live viewfinder metering):
            if let vf = vfAnchor, vf.count == 3 {
                let vfLuma = 0.2126 * vf[0] + 0.7152 * vf[1] + 0.0722 * vf[2]
                if vfLuma > 0.015 && vfLuma < 0.85 {
                    let vfTarget = max(0.07, min(0.30, vfLuma * ((isC2 || isA42) ? 0.88 : 0.85)))
                    let vfEV = log2(vfTarget / max(effKey, 1e-5))
                    rawEV = (isC2 || isA42) ? (0.72 * rawEV + 0.28 * vfEV) : (0.65 * rawEV + 0.35 * vfEV)
                }
            }

            // C2 narrow-DR specular headroom lift (fixes milky close-ups like iced coffee where p98 < 0.72)
            if isC2 && p98 < 0.72 && p50 > 0.06 {
                let specRoom = log2(0.88 / max(p98, 0.15))
                rawEV = max(rawEV, 0.55 * rawEV + 0.45 * min(specRoom, 0.75))
            }

            // Never pull down bright white-wall interiors unless highlights genuinely clip!
            if (isC2 || isA42) && rawEV < 0.0 && p90 < 0.90 && p98 < 2.6 {
                rawEV = max(rawEV * 0.15, -0.05)
            }

            // C2 adaptive backlit window protection (dark foreground + blazing exterior window)
            let isExtremeBacklit = isC2 && (p50 < 0.08 && p95 > 0.85 && p98 > 1.80 && (p95 / max(p50, 1e-4)) > 18.0)

            if rawEV > 0.0 {
                let skyThresh = isC2 ? 0.84 : (isA42 ? 0.80 : 0.68)
                let skySlope  = isC2 ? 0.46 : (isA42 ? 0.48 : 0.58)
                let proj90 = p90 * exp2(rawEV)
                if proj90 > skyThresh {
                    rawEV = max(0.0, rawEV - skySlope * log2(proj90 / skyThresh))
                }
                if isExtremeBacklit {
                    let proj95 = p95 * exp2(rawEV)
                    if proj95 > 2.2 {
                        rawEV = max(0.0, rawEV - 0.55 * log2(proj95 / 2.2))
                    }
                }
            }
            var maxUp = isC2 ? 0.95 : 0.90
            if p50 < 0.045 && p98 > 0.12 && p95 < 0.20 {
                maxUp = 0.72
            } else if p50 < 0.06 && p95 >= 0.30 {
                maxUp = isExtremeBacklit ? 1.15 : 1.35
            }
            let maxDown = (isC2 || isA42) ? 0.35 : 0.45
            var bounded = rawEV >= 0.0
                ? maxUp * tanh(rawEV / max(maxUp, 0.2))
                : -maxDown * tanh((-rawEV) / maxDown)

            let proj98 = p98 * exp2(bounded)
            if proj98 > 5.0 {
                bounded = max((isC2 || isA42) ? -0.40 : -0.50, bounded - 0.18 * log2(proj98 / 5.0))
            }
            ev = bounded

            if isExtremeBacklit {
                let drStops = log2(max(p95, 0.1) / max(p50, 0.005))
                shadowRec = min(0.065, max(0.0, (drStops - 4.2) * 0.020))
            }
        }

        return Analysis(
            exposureEV: ev, shadowRecovery: shadowRec, iso: iso, isProRAW: isProRAW, baselineExposure: baselineExposure,
            midKey: effKey, p50: p50, p90: p90, p95: p95, p98: p98
        )
    }

    static func analyze(_ url: URL, captureBias: Double = 0, crop: Double = 1, vfAnchor: [Double]? = nil) -> Analysis {
        let key = "\(PhotoEngineV4.activeEngine.rawValue)#\(url.path)#\(captureBias)#\(crop)#\(AcquisitionConfig.proRAWLocalToneMap)#\(vfAnchor?.description ?? "nil")"
        if let hit = analysisLock.withLock({ analysisCache[key] }) { return hit }
        guard let dec = makeCleanDecoder(url, captureBias: captureBias) else { return .identity }
        let raw = dec.filter
        let side = max(raw.nativeSize.width, raw.nativeSize.height, 1)
        raw.scaleFactor = Float(min(1.0, 256.0 * max(1.0, crop) / side))
        guard let out = raw.outputImage else { return .identity }
        let cropped = centerCrop(out, crop)
        let ext = cropped.extent.integral
        let w = Int(ext.width), h = Int(ext.height)
        guard w > 8, h > 8 else { return .identity }
        var rgba = [Float](repeating: 0, count: w * h * 4)
        rgba.withUnsafeMutableBytes { ptr in
            analysisCtx.render(cropped, toBitmap: ptr.baseAddress!, rowBytes: w * 16, bounds: ext, format: .RGBAf, colorSpace: r2020Space)
        }
        let result = analyzeSceneLinear(
            rgba, width: w, height: h, iso: dec.iso,
            isProRAW: raw.isLocalToneMapSupported, baselineExposure: dec.baselineExposure,
            vfAnchor: vfAnchor
        )
        analysisLock.withLock {
            if analysisCache.count >= 64 { analysisCache.removeAll(keepingCapacity: true) }
            analysisCache[key] = result
        }
        return result
    }

    /// Develops a RAW/DNG cleanly into Extended Linear sRGB with bounded exposure & ISO metadata attached.
    static func develop(_ url: URL, crop: Double, exposure: Double, maxSide: CGFloat?, vfAnchor: [Double]? = nil) -> CIImage? {
        let ext = url.pathExtension.lowercased()
        guard ext == "dng" || ext == "raw" else {
            guard let img = CIImage(contentsOf: url, options: [.applyOrientationProperty: true]) else { return nil }
            let cropped = centerCrop(img, crop)
            let sized = maxSide.map { Look.fit(cropped, $0) } ?? cropped
            var props = sized.properties
            props["PhotoEngineV4.isDisplayReferred"] = true
            return sized.settingProperties(props)
        }
        let ana = analyze(url, captureBias: exposure, crop: crop, vfAnchor: vfAnchor)
        guard let dec = makeCleanDecoder(url, captureBias: exposure) else { return nil }
        let raw = dec.filter
        if let maxSide {
            let side = max(raw.nativeSize.width, raw.nativeSize.height, 1)
            raw.scaleFactor = Float(min(1.0, maxSide * max(1.0, crop) / side))
        }
        guard let out = raw.outputImage else { return nil }
        let cropped = centerCrop(out, crop)
        var props = cropped.properties
        props["PhotoEngineV4.exposureEV"] = ana.exposureEV
        props["PhotoEngineV4.shadowRecovery"] = ana.shadowRecovery
        props["PhotoEngineV4.iso"] = ana.iso
        props["PhotoEngineV4.isProRAW"] = ana.isProRAW
        return cropped.settingProperties(props)
    }

    // MARK: - 2. Metal Compute Pipeline (65^3 Tetrahedral LUT + Guided Halo-Free Clarity)

    private struct LutUniforms {
        var width: UInt32
        var height: UInt32
        var lutDim: Float
        var gain: Float
        var warmthR: Float
        var warmthB: Float
        var satScale: Float
        var contrast: Float
        var isVideo: Float
        var logMin: Float
        var logMax: Float
        var eps: Float
        var invK: Float
        var invD: Float
        var invP: Float
        var invC: Float
        var invQ: Float
        var pad0: Float
    }

    private struct ClarityUniforms {
        var width: UInt32
        var height: UInt32
        var radius: Int32
        var eps: Float
        var clarityAmt: Float
        var shadowRecovery: Float
        var useEdgeDamp: Float
        var pad0: Float
    }

    private static let metalSource: String = """
    #include <metal_stdlib>
    using namespace metal;

    struct LutUniforms {
        uint width;
        uint height;
        float lutDim;
        float gain;
        float warmthR;
        float warmthB;
        float satScale;
        float contrast;
        float isVideo;
        float logMin;
        float logMax;
        float eps;
        float invK;
        float invD;
        float invP;
        float invC;
        float invQ;
        float pad0;
    };

    struct ClarityUniforms {
        uint width;
        uint height;
        int radius;
        float eps;
        float clarityAmt;
        float shadowRecovery;
        float useEdgeDamp;
        float pad0;
    };

    inline float srgbToLinear(float c) {
        c = clamp(c, 0.0f, 1.0f);
        return c <= 0.04045f ? c / 12.92f : pow((c + 0.055f) / 1.055f, 2.4f);
    }

    inline float3 srgbToLinear3(float3 c) {
        return float3(srgbToLinear(c.r), srgbToLinear(c.g), srgbToLinear(c.b));
    }

    inline float linearToSrgb(float c) {
        c = clamp(c, 0.0f, 1.0f);
        return c <= 0.0031308f ? 12.92f * c : 1.055f * pow(max(c, 1e-12f), 1.0f / 2.4f) - 0.055f;
    }

    inline float3 linearToSrgb3(float3 c) {
        return float3(linearToSrgb(c.r), linearToSrgb(c.g), linearToSrgb(c.b));
    }

    // Exact 6-tetrahedron Sakamoto barycentric interpolation matching Python/OCIO CPU reference
    inline float3 sampleTetraLUT(texture3d<float, access::read> lut, float3 coord, float dim) {
        float maxIdx = dim - 1.0f;
        float3 scaled = clamp(coord, 0.0f, 1.0f) * maxIdx;
        uint3 p0 = uint3(min(floor(scaled), float3(maxIdx - 1.0f)));
        uint3 p1 = p0 + uint3(1u);
        float3 f = scaled - float3(p0);
        float r = f.x, g = f.y, b = f.z;

        float3 c000 = lut.read(uint3(p0.x, p0.y, p0.z)).rgb;
        float3 c111 = lut.read(uint3(p1.x, p1.y, p1.z)).rgb;
        float3 n1, n2;
        float w0, w1, w2, w3;

        if (r >= g && g >= b) {
            n1 = lut.read(uint3(p1.x, p0.y, p0.z)).rgb;
            n2 = lut.read(uint3(p1.x, p1.y, p0.z)).rgb;
            w0 = 1.0f - r; w1 = r - g; w2 = g - b; w3 = b;
        } else if (r >= b && b > g) {
            n1 = lut.read(uint3(p1.x, p0.y, p0.z)).rgb;
            n2 = lut.read(uint3(p1.x, p0.y, p1.z)).rgb;
            w0 = 1.0f - r; w1 = r - b; w2 = b - g; w3 = g;
        } else if (b > r && r >= g) {
            n1 = lut.read(uint3(p0.x, p0.y, p1.z)).rgb;
            n2 = lut.read(uint3(p1.x, p0.y, p1.z)).rgb;
            w0 = 1.0f - b; w1 = b - r; w2 = r - g; w3 = g;
        } else if (g > r && r >= b) {
            n1 = lut.read(uint3(p0.x, p1.y, p0.z)).rgb;
            n2 = lut.read(uint3(p1.x, p1.y, p0.z)).rgb;
            w0 = 1.0f - g; w1 = g - r; w2 = r - b; w3 = b;
        } else if (g >= b && b > r) {
            n1 = lut.read(uint3(p0.x, p1.y, p0.z)).rgb;
            n2 = lut.read(uint3(p0.x, p1.y, p1.z)).rgb;
            w0 = 1.0f - g; w1 = g - b; w2 = b - r; w3 = r;
        } else {
            n1 = lut.read(uint3(p0.x, p0.y, p1.z)).rgb;
            n2 = lut.read(uint3(p0.x, p1.y, p1.z)).rgb;
            w0 = 1.0f - b; w1 = b - g; w2 = g - r; w3 = r;
        }
        return w0 * c000 + w1 * n1 + w2 * n2 + w3 * c111;
    }

    // Pass 1: Input (Extended Linear sRGB OR ISP Display Preview) -> Scene-Linear Rec.2020 ->
    // 65^3 Tetrahedral ACES2+A4 LUT -> Display P3 encoded (stored in RGBA16F for clarity or direct output)
    kernel void v4ApplyLut(
        texture2d<float, access::read>   inTex  [[texture(0)]],
        texture3d<float, access::read>   lutTex [[texture(1)]],
        texture2d<float, access::write>  outP3  [[texture(2)]],
        constant LutUniforms& u                 [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= u.width || gid.y >= u.height) return;
        float3 s = max(inTex.read(gid).rgb, float3(0.0f));
        float3 r20;

        if (u.isVideo > 0.5f) {
            // Live viewfinder frames (and non-RAW HEICs) arrive as Apple ISP display-referred linear sRGB (~[0, 1]).
            // Mode-calibrated power-rational inverse (C2: 0.115 EV RMS; A4.2: 0.125 EV RMS across 9 stops) restores
            // true scene-linear headroom so LUT(inv(yD)) matches yD 1:1 without darkening!
            float yD = max(dot(s, float3(0.2126f, 0.7152f, 0.0722f)), 1e-6f);
            float yc = clamp(yD, 1e-5f, 0.985f);
            float yScene = u.invK * pow(yc + u.invD, u.invP) / max(1.0f - u.invC * pow(yc, u.invQ), 0.02f);
            float3 sScene = s * (yScene / yD);
            // Mild ISP saturation undo so preview matches ProRAW chromatic richness cleanly
            sScene = float3(yScene) + 0.90f * (sScene - float3(yScene));
            r20 = float3(
                dot(sScene, float3(0.62740390f, 0.32928304f, 0.04331307f)),
                dot(sScene, float3(0.06909729f, 0.91954040f, 0.01136232f)),
                dot(sScene, float3(0.01639144f, 0.08801331f, 0.89559525f))
            );
        } else {
            // Scene-linear Extended Linear sRGB -> Scene-Linear Rec.2020 (exact D65 matrix)
            r20 = float3(
                dot(s, float3(0.62740390f, 0.32928304f, 0.04331307f)),
                dot(s, float3(0.06909729f, 0.91954040f, 0.01136232f)),
                dot(s, float3(0.01639144f, 0.08801331f, 0.89559525f))
            );
        }

        // Apply scene-linear exposure placement & user warmth/exposure controls
        r20 = max(r20, float3(0.0f)) * u.gain * float3(u.warmthR, 1.0f, u.warmthB);

        // Log2 shaper [-8.0, +5.0] EV -> [0, 1]^3 LUT coordinates
        float3 lg = log2(r20 + u.eps);
        float3 coord = clamp((lg - u.logMin) / (u.logMax - u.logMin), 0.0f, 1.0f);
        float3 p3Enc = clamp(sampleTetraLUT(lutTex, coord, u.lutDim), 0.0f, 1.0f);

        // Optional explicit user saturation/contrast tweaks (identity at defaults sat=1, contrast=0)
        if (abs(u.satScale - 1.0f) > 1e-4f || abs(u.contrast) > 1e-4f) {
            float3 p3Lin = srgbToLinear3(p3Enc);
            float y = dot(p3Lin, float3(0.22897456f, 0.69173852f, 0.07928691f));
            if (abs(u.satScale - 1.0f) > 1e-4f) {
                p3Lin = float3(y) + u.satScale * (p3Lin - float3(y));
            }
            if (abs(u.contrast) > 1e-4f && y > 1e-5f) {
                float yNew = 0.18f * pow(y / 0.18f, 1.0f + 1.8f * u.contrast);
                p3Lin *= clamp(yNew / y, 0.0f, 4.0f);
            }
            p3Enc = linearToSrgb3(clamp(p3Lin, 0.0f, 1.0f));
        }

        outP3.write(float4(p3Enc, 1.0f), gid);
    }

    // Pass 2a: Extract OKLab Lightness L (and L^2) from Display P3 encoded for Guided Filter
    kernel void v4ExtractOKLabL(
        texture2d<float, access::read>  inP3  [[texture(0)]],
        texture2d<float, access::write> outL  [[texture(1)]],
        constant ClarityUniforms& u           [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= u.width || gid.y >= u.height) return;
        float3 p3Lin = srgbToLinear3(inP3.read(gid).rgb);
        float3 lms = float3(
            dot(p3Lin, float3(0.48139545f, 0.46211220f, 0.05649235f)),
            dot(p3Lin, float3(0.22883211f, 0.65322481f, 0.11794308f)),
            dot(p3Lin, float3(0.08405660f, 0.31227234f, 0.60367106f))
        );
        float3 lc = pow(max(lms, float3(0.0f)), float3(1.0f / 3.0f));
        float L = clamp(dot(lc, float3(0.2104542553f, 0.7936177850f, -0.0040720468f)), 0.0f, 1.0f);
        outL.write(float4(L, L * L, 0.0f, 1.0f), gid);
    }

    // Separable 1D Box Filter (Horizontal & Vertical) on RG channels (mean_I, mean_II or mean_a, mean_b)
    kernel void v4BoxH(
        texture2d<float, access::read>  src [[texture(0)]],
        texture2d<float, access::write> dst [[texture(1)]],
        constant ClarityUniforms& u         [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= u.width || gid.y >= u.height) return;
        int r = u.radius;
        float2 sum = float2(0.0f);
        int w = int(u.width);
        for (int dx = -r; dx <= r; ++dx) {
            int sx = clamp(int(gid.x) + dx, 0, w - 1);
            sum += src.read(uint2(sx, gid.y)).rg;
        }
        float inv = 1.0f / float(2 * r + 1);
        dst.write(float4(sum * inv, 0.0f, 1.0f), gid);
    }

    kernel void v4BoxV(
        texture2d<float, access::read>  src [[texture(0)]],
        texture2d<float, access::write> dst [[texture(1)]],
        constant ClarityUniforms& u         [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= u.width || gid.y >= u.height) return;
        int r = u.radius;
        float2 sum = float2(0.0f);
        int h = int(u.height);
        for (int dy = -r; dy <= r; ++dy) {
            int sy = clamp(int(gid.y) + dy, 0, h - 1);
            sum += src.read(uint2(gid.x, sy)).rg;
        }
        float inv = 1.0f / float(2 * r + 1);
        dst.write(float4(sum * inv, 0.0f, 1.0f), gid);
    }

    // Guided Filter Coefficients a = var / (var + eps), b = mean_I - a * mean_I
    kernel void v4GuidedAB(
        texture2d<float, access::read>  statsTex [[texture(0)]],
        texture2d<float, access::write> abTex    [[texture(1)]],
        constant ClarityUniforms& u              [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= u.width || gid.y >= u.height) return;
        float2 st = statsTex.read(gid).rg;
        float mI = st.x;
        float varI = max(st.y - mI * mI, 0.0f);
        float a = varI / (varI + u.eps);
        float b = mI - a * mI;
        abTex.write(float4(a, b, 0.0f, 1.0f), gid);
    }

    inline float p3EncToOKLabL(float3 p3Enc) {
        float3 p3Lin = srgbToLinear3(p3Enc);
        float3 lms = float3(
            dot(p3Lin, float3(0.48139545f, 0.46211220f, 0.05649235f)),
            dot(p3Lin, float3(0.22883211f, 0.65322481f, 0.11794308f)),
            dot(p3Lin, float3(0.08405660f, 0.31227234f, 0.60367106f))
        );
        float3 lc = pow(max(lms, float3(0.0f)), float3(1.0f / 3.0f));
        return clamp(dot(lc, float3(0.2104542553f, 0.7936177850f, -0.0040720468f)), 0.0f, 1.0f);
    }

    // Final Pass: Optional Backlit Shadow Recovery + Halo-Free Guided Clarity in OKLab L + Display P3 -> Extended Linear sRGB
    kernel void v4FinishToWorkingSRGB(
        texture2d<float, access::read>  inP3    [[texture(0)]],
        texture2d<float, access::read>  abMean  [[texture(1)]],
        texture2d<float, access::write> outWork [[texture(2)]],
        constant ClarityUniforms& u             [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= u.width || gid.y >= u.height) return;
        float3 p3Lin = srgbToLinear3(inP3.read(gid).rgb);

        if (u.clarityAmt > 1e-4f || u.shadowRecovery > 1e-4f) {
            float3 lms = float3(
                dot(p3Lin, float3(0.48139545f, 0.46211220f, 0.05649235f)),
                dot(p3Lin, float3(0.22883211f, 0.65322481f, 0.11794308f)),
                dot(p3Lin, float3(0.08405660f, 0.31227234f, 0.60367106f))
            );
            float3 lc = pow(max(lms, float3(0.0f)), float3(1.0f / 3.0f));
            float L = clamp(dot(lc, float3(0.2104542553f, 0.7936177850f, -0.0040720468f)), 0.0f, 1.0f);
            float a = dot(lc, float3(1.9779984951f, -2.4285922050f, 0.4505937099f));
            float b = dot(lc, float3(0.0259040371f,  0.7827717662f, -0.8086757660f));

            float Lnew = L;

            // Optional monotonic foreground shadow recovery on extreme backlit window scenes (C2 only)
            if (u.shadowRecovery > 1e-4f) {
                float wSh = smoothstep(0.03f, 0.18f, Lnew) * (1.0f - smoothstep(0.36f, 0.68f, Lnew));
                Lnew = clamp(Lnew + u.shadowRecovery * wSh, 0.0f, 1.0f);
            }

            if (u.clarityAmt > 1e-4f) {
                float2 ab = abMean.read(gid).rg;
                float Lbase = ab.x * L + ab.y;
                float C = length(float2(a, b));
                float hDeg = fmod(atan2(b, a) * 57.2957795f + 360.0f, 360.0f);

                if (u.useEdgeDamp > 0.5f) {
                    // C2 Halo-Safe Edge-Damped Guided Clarity (ISO 12233 total halo = 3.67% < 5.0%!)
                    int ix = int(gid.x), iy = int(gid.y);
                    int wm1 = int(u.width) - 1, hm1 = int(u.height) - 1;
                    float Lxm1 = p3EncToOKLabL(inP3.read(uint2(clamp(ix - 1, 0, wm1), iy)).rgb);
                    float Lxp1 = p3EncToOKLabL(inP3.read(uint2(clamp(ix + 1, 0, wm1), iy)).rgb);
                    float Lym1 = p3EncToOKLabL(inP3.read(uint2(ix, clamp(iy - 1, 0, hm1))).rgb);
                    float Lyp1 = p3EncToOKLabL(inP3.read(uint2(ix, clamp(iy + 1, 0, hm1))).rgb);
                    float Lxm2 = p3EncToOKLabL(inP3.read(uint2(clamp(ix - 2, 0, wm1), iy)).rgb);
                    float Lxp2 = p3EncToOKLabL(inP3.read(uint2(clamp(ix + 2, 0, wm1), iy)).rgb);
                    float Lym2 = p3EncToOKLabL(inP3.read(uint2(ix, clamp(iy - 2, 0, hm1))).rgb);
                    float Lyp2 = p3EncToOKLabL(inP3.read(uint2(ix, clamp(iy + 2, 0, hm1))).rgb);

                    float gLoc  = length(float2(abs(Lxp1 - Lxm1) * 0.5f, abs(Lyp1 - Lym1) * 0.5f));
                    float gWide = length(float2(abs(Lxp2 - Lxm2) * 0.5f, abs(Lyp2 - Lym2) * 0.5f));
                    float gEdge = max(gLoc, gWide);
                    float edgeDamp = 1.0f / (1.0f + (gEdge / 0.045f) * (gEdge / 0.045f));

                    float dMid = 0.036f * tanh((L - Lbase) / 0.036f);
                    float lEnv = smoothstep(0.10f, 0.25f, Lnew) * (1.0f - smoothstep(0.85f, 0.98f, Lnew));
                    float dSkin = fmod(hDeg - 44.0f + 540.0f, 360.0f) - 180.0f;
                    float skinW = exp(-(dSkin * dSkin) / (2.0f * 13.0f * 13.0f))
                                * smoothstep(0.24f, 0.36f, Lnew) * (1.0f - smoothstep(0.82f, 0.92f, Lnew))
                                * smoothstep(0.022f, 0.042f, C) * (1.0f - smoothstep(0.092f, 0.135f, C));
                    Lnew = clamp(Lnew + lEnv * edgeDamp * (1.0f - 0.65f * skinW) * u.clarityAmt * dMid, 0.0f, 1.0f);
                } else {
                    // Preserved locked A4 / A4.2 Guided Clarity
                    float dMid = 0.040f * tanh((L - Lbase) / 0.040f);
                    float lEnv = smoothstep(0.12f, 0.28f, Lnew) * (1.0f - smoothstep(0.84f, 0.97f, Lnew));
                    float dSkin = fmod(hDeg - 46.0f + 540.0f, 360.0f) - 180.0f;
                    float skinW = exp(-(dSkin * dSkin) / (2.0f * 22.0f * 22.0f)) * smoothstep(0.015f, 0.045f, C);
                    Lnew = clamp(Lnew + lEnv * (1.0f - 0.55f * skinW) * u.clarityAmt * dMid, 0.0f, 1.0f);
                }
            }

            // OKLab -> Display P3 Linear
            float l_ = Lnew + 0.3963377774f * a + 0.2158037573f * b;
            float m_ = Lnew - 0.1055613458f * a - 0.0638541728f * b;
            float s_ = Lnew - 0.0894841775f * a - 1.2914855480f * b;
            float3 lmsOut = float3(max(l_, 0.0f), max(m_, 0.0f), max(s_, 0.0f));
            lmsOut = lmsOut * lmsOut * lmsOut;
            p3Lin = float3(
                dot(lmsOut, float3( 3.14203654f, -2.29672674f,  0.15469020f)),
                dot(lmsOut, float3(-1.12695414f,  2.51234523f, -0.38539109f)),
                dot(lmsOut, float3( 0.14545620f, -0.97980659f,  1.83435039f))
            );
            float yP3 = dot(p3Lin, float3(0.22897456f, 0.69173852f, 0.07928691f));
            float mn = min(p3Lin.r, min(p3Lin.g, p3Lin.b));
            if (mn < 0.0f) {
                float t = clamp(yP3 / max(yP3 - mn, 1e-6f), 0.0f, 1.0f);
                p3Lin = float3(yP3) + t * (p3Lin - float3(yP3));
            }
            float mx = max(p3Lin.r, max(p3Lin.g, p3Lin.b));
            if (mx > 1.0f && yP3 < 0.999f) {
                float t = clamp((1.0f - yP3) / max(mx - yP3, 1e-6f), 0.0f, 1.0f);
                p3Lin = float3(yP3) + t * (p3Lin - float3(yP3));
            }
            p3Lin = clamp(p3Lin, 0.0f, 1.0f);
        }

        // Convert Display P3 linear -> Extended Linear sRGB (CIContext workingSpace!)
        float3 workSRGB = float3(
             1.22494018f * p3Lin.r - 0.22494018f * p3Lin.g,
            -0.04205695f * p3Lin.r + 1.04205695f * p3Lin.g,
            -0.01963755f * p3Lin.r - 0.07863605f * p3Lin.g + 1.09827360f * p3Lin.b
        );
        outWork.write(float4(workSRGB, 1.0f), gid);
    }
    """

    private final class MetalRuntime {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let ciCtx: CIContext
        let psoLut: MTLComputePipelineState
        let psoExtractL: MTLComputePipelineState
        let psoBoxH: MTLComputePipelineState
        let psoBoxV: MTLComputePipelineState
        let psoGuidedAB: MTLComputePipelineState
        let psoFinish: MTLComputePipelineState
        var lutCache: [EngineMode: MTLTexture] = [:]
        let lock = NSLock()

        init?() {
            guard let dev = MTLCreateSystemDefaultDevice(),
                  let q = dev.makeCommandQueue() else { return nil }
            self.device = dev
            self.queue = q
            self.ciCtx = CIContext(mtlDevice: dev, options: [
                .workingColorSpace: CGColorSpace(name: CGColorSpace.extendedLinearSRGB)!,
                .cacheIntermediates: false,
            ])
            do {
                let lib = try dev.makeLibrary(source: PhotoEngineV4.metalSource, options: nil)
                psoLut      = try dev.makeComputePipelineState(function: lib.makeFunction(name: "v4ApplyLut")!)
                psoExtractL = try dev.makeComputePipelineState(function: lib.makeFunction(name: "v4ExtractOKLabL")!)
                psoBoxH     = try dev.makeComputePipelineState(function: lib.makeFunction(name: "v4BoxH")!)
                psoBoxV     = try dev.makeComputePipelineState(function: lib.makeFunction(name: "v4BoxV")!)
                psoGuidedAB = try dev.makeComputePipelineState(function: lib.makeFunction(name: "v4GuidedAB")!)
                psoFinish   = try dev.makeComputePipelineState(function: lib.makeFunction(name: "v4FinishToWorkingSRGB")!)
            } catch {
                return nil
            }
        }

        func loadLUT(mode: EngineMode, overrideURL: URL? = nil) -> MTLTexture? {
            lock.lock()
            defer { lock.unlock() }
            if overrideURL == nil, let cached = lutCache[mode] { return cached }
            let fileName: String
            switch mode {
            case .experimentalA0:  fileName = "a0_lut65_r20_to_p3"
            case .experimentalA4:  fileName = "a4_lut65_r20_to_p3"
            case .experimentalA42: fileName = "a42_lut65_r20_to_p3"
            case .experimentalC2:  fileName = "c2_lut65_r20_to_p3"
            case .legacyV3:        return nil
            }
            let url = overrideURL
                ?? Bundle.main.url(forResource: fileName, withExtension: "rgba16f", subdirectory: "LUTs")
                ?? Bundle.main.url(forResource: fileName, withExtension: "rgba16f")
            guard let url, let data = try? Data(contentsOf: url) else { return nil }
            let n = PhotoEngineV4.lutDim
            let expectedBytes = n * n * n * 4 * MemoryLayout<UInt16>.size
            guard data.count == expectedBytes else { return nil }
            let desc = MTLTextureDescriptor()
            desc.textureType = .type3D
            desc.pixelFormat = .rgba16Float
            desc.width = n; desc.height = n; desc.depth = n
            desc.usage = [.shaderRead]
            desc.storageMode = .shared
            guard let tex = device.makeTexture(descriptor: desc) else { return nil }
            data.withUnsafeBytes { ptr in
                tex.replace(
                    region: MTLRegionMake3D(0, 0, 0, n, n, n),
                    mipmapLevel: 0, slice: 0,
                    withBytes: ptr.baseAddress!,
                    bytesPerRow: n * 8,
                    bytesPerImage: n * n * 8
                )
            }
            if overrideURL == nil { lutCache[mode] = tex }
            return tex
        }
    }

    private static let runtime: MetalRuntime? = MetalRuntime()

    private static func makeTex(_ dev: MTLDevice, w: Int, h: Int, fmt: MTLPixelFormat) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: w, height: h, mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]
        d.storageMode = .private
        return dev.makeTexture(descriptor: d)
    }

    private static func dispatch(_ cb: MTLCommandBuffer, _ pso: MTLComputePipelineState, w: Int, h: Int, _ bind: (MTLComputeCommandEncoder) -> Void) {
        guard let enc = cb.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pso)
        bind(enc)
        let tw = min(16, pso.threadExecutionWidth)
        let th = max(1, min(16, pso.maxTotalThreadsPerThreadgroup / tw))
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
        enc.endEncoding()
    }

    /// Unified Metal GPU Render Entry Point for `PhotoEngineV4` (Stills, Editor, Export, Live 60fps Viewfinder).
    static func render(
        _ image: CIImage,
        mode: EngineMode? = nil,
        exposure: Double = 0,
        warmth: Double = 0,
        saturation: Double = 1,
        contrast: Double = 0,
        video: Bool = false,
        fast: Bool = false,
        lutOverrideURL: URL? = nil
    ) -> CIImage? {
        let resolvedMode = mode ?? activeEngine
        guard resolvedMode != .legacyV3,
              let rt = runtime,
              let lutTex = rt.loadLUT(mode: resolvedMode, overrideURL: lutOverrideURL) else {
            return nil
        }

        let ext = image.extent.integral
        let w = Int(ext.width), h = Int(ext.height)
        guard w > 1, h > 1 else { return nil }

        let isDisplayReferred = video || (image.properties["PhotoEngineV4.isDisplayReferred"] as? Bool ?? false)
        let autoEV = isDisplayReferred ? 0.0 : (image.properties["PhotoEngineV4.exposureEV"] as? Double ?? 0.0)
        let shadowRec = (isDisplayReferred || resolvedMode != .experimentalC2) ? 0.0 : (image.properties["PhotoEngineV4.shadowRecovery"] as? Double ?? 0.0)
        let iso = isDisplayReferred ? 100.0 : (image.properties["PhotoEngineV4.iso"] as? Double ?? 100.0)
        let isProRAW = isDisplayReferred ? false : (image.properties["PhotoEngineV4.isProRAW"] as? Bool ?? true)

        guard let inTex = makeTex(rt.device, w: w, h: h, fmt: .rgba16Float),
              let p3Tex = makeTex(rt.device, w: w, h: h, fmt: .rgba16Float),
              let cb = rt.queue.makeCommandBuffer() else { return nil }
        // Reuse inTex as final working-space output after v4ApplyLut finishes (saves ~390 MB at 48MP).
        let outTex = inTex

        let shifted = (ext.minX != 0 || ext.minY != 0)
            ? image.transformed(by: CGAffineTransform(translationX: -ext.minX, y: -ext.minY))
            : image

        rt.ciCtx.render(
            shifted, to: inTex, commandBuffer: cb,
            bounds: CGRect(x: 0, y: 0, width: w, height: h),
            colorSpace: Look.workingSpace
        )

        let isC2 = (resolvedMode == .experimentalC2)
        var lu = LutUniforms(
            width: UInt32(w), height: UInt32(h), lutDim: Float(lutDim),
            gain: Float(exp2(autoEV + exposure)),
            warmthR: Float(exp2(0.26 * warmth)),
            warmthB: Float(exp2(-0.26 * warmth)),
            satScale: Float(saturation),
            contrast: Float(contrast),
            isVideo: isDisplayReferred ? 1.0 : 0.0,
            logMin: lutLogMin, logMax: lutLogMax, eps: lutEps,
            invK: isC2 ? 0.68325 : 0.50245,
            invD: isC2 ? 0.0275  : 0.0,
            invP: isC2 ? 0.9250  : 0.6500,
            invC: 0.9400,
            invQ: isC2 ? 5.2000  : 1.6000,
            pad0: 0.0
        )

        dispatch(cb, rt.psoLut, w: w, h: h) { enc in
            enc.setTexture(inTex, index: 0)
            enc.setTexture(lutTex, index: 1)
            enc.setTexture(p3Tex, index: 2)
            enc.setBytes(&lu, length: MemoryLayout<LutUniforms>.size, index: 0)
        }

        // Guided-Filter Halo-Free Mid-Frequency Clarity (C2 / A4 / A4.2 stills; disabled on A0, fast tiles, & 60fps video)
        let doClarity = (resolvedMode == .experimentalC2 || resolvedMode == .experimentalA4 || resolvedMode == .experimentalA42) && !video && !fast
        let effClarity: Float
        let rMid: Int32
        let guidedEps: Float
        if isC2 {
            let isoT: Float
            if isProRAW {
                isoT = Float(max(0.0, min(1.0, (iso - 500.0) / 1900.0)))
            } else {
                isoT = Float(max(0.0, min(1.0, (iso - 200.0) / 1000.0)))
            }
            let isoGate: Float = 1.0 - (isProRAW ? 0.55 : 0.65) * (isoT * isoT * (3.0 - 2.0 * isoT))
            effClarity = doClarity ? (0.30 * isoGate) : 0.0
            rMid = max(3, min(32, Int32((Double(min(w, h)) * 0.0045).rounded())))
            guidedEps = 0.010
        } else {
            let isoT = Float(max(0.0, min(1.0, (iso - 200.0) / 1400.0)))
            let isoGate: Float = 1.0 - 0.65 * (isoT * isoT * (3.0 - 2.0 * isoT))
            effClarity = doClarity ? (0.22 * isoGate) : 0.0
            rMid = max(3, min(32, Int32((Double(min(w, h)) * 0.0040).rounded())))
            guidedEps = 0.012
        }

        var cu = ClarityUniforms(
            width: UInt32(w), height: UInt32(h),
            radius: rMid, eps: guidedEps, clarityAmt: effClarity,
            shadowRecovery: Float(shadowRec),
            useEdgeDamp: isC2 ? 1.0 : 0.0,
            pad0: 0
        )

        var abMeanTex: MTLTexture = p3Tex
        if effClarity > 1e-4,
           let pingA = makeTex(rt.device, w: w, h: h, fmt: .rg16Float),
           let pingB = makeTex(rt.device, w: w, h: h, fmt: .rg16Float) {
            // Ping-pong 2 RG16F scratch textures (minimizes peak GPU memory on 48MP ProRAW exports)
            dispatch(cb, rt.psoExtractL, w: w, h: h) { enc in
                enc.setTexture(p3Tex, index: 0); enc.setTexture(pingA, index: 1)
                enc.setBytes(&cu, length: MemoryLayout<ClarityUniforms>.size, index: 0)
            }
            dispatch(cb, rt.psoBoxH, w: w, h: h) { enc in
                enc.setTexture(pingA, index: 0); enc.setTexture(pingB, index: 1)
                enc.setBytes(&cu, length: MemoryLayout<ClarityUniforms>.size, index: 0)
            }
            dispatch(cb, rt.psoBoxV, w: w, h: h) { enc in
                enc.setTexture(pingB, index: 0); enc.setTexture(pingA, index: 1)
                enc.setBytes(&cu, length: MemoryLayout<ClarityUniforms>.size, index: 0)
            }
            dispatch(cb, rt.psoGuidedAB, w: w, h: h) { enc in
                enc.setTexture(pingA, index: 0); enc.setTexture(pingB, index: 1)
                enc.setBytes(&cu, length: MemoryLayout<ClarityUniforms>.size, index: 0)
            }
            dispatch(cb, rt.psoBoxH, w: w, h: h) { enc in
                enc.setTexture(pingB, index: 0); enc.setTexture(pingA, index: 1)
                enc.setBytes(&cu, length: MemoryLayout<ClarityUniforms>.size, index: 0)
            }
            dispatch(cb, rt.psoBoxV, w: w, h: h) { enc in
                enc.setTexture(pingA, index: 0); enc.setTexture(pingB, index: 1)
                enc.setBytes(&cu, length: MemoryLayout<ClarityUniforms>.size, index: 0)
            }
            abMeanTex = pingB
        } else {
            cu.clarityAmt = 0.0
        }

        dispatch(cb, rt.psoFinish, w: w, h: h) { enc in
            enc.setTexture(p3Tex, index: 0)
            enc.setTexture(abMeanTex, index: 1)
            enc.setTexture(outTex, index: 2)
            enc.setBytes(&cu, length: MemoryLayout<ClarityUniforms>.size, index: 0)
        }

        cb.commit()
        cb.waitUntilCompleted()
        guard cb.error == nil else { return nil }

        guard let ciOut = CIImage(mtlTexture: outTex, options: [.colorSpace: Look.workingSpace]) else {
            return nil
        }
        return ciOut
    }
}
