import CoreVideo
import Foundation

/// BetterCam Studio (v8.0-studio) — DaVinci Resolve Studio-Grade Photographic Color Engine.
///
/// Unified scene-referred Metal rendering architecture shared by full-resolution RAW stills
/// and the live 60fps Display-P3 viewfinder:
///   1. Scene-Linear Rec.2020 Primary Exposure + Guided-Filter HDR Latitude Equalizer + Spatial Relighting
///   2. Pre-Print Scene-Linear Multi-Scale Film Halation (CineStill 800T) & Optical Specular Bloom
///   3. Official Blackmagic Design DaVinci Wide Gamut (DWG) + Negative Emulsion Spectral Matrix
///   4. Official DaVinci Intermediate (DI) Log Contrast, Pivot & Luminance-Zone Split-Tone / Printer Lights
///   5. Steve Yedlin's Exact 6-Tetrahedra RGBCMY Color Warping (Black & White Anchored)
///   6. DaVinci Resolve 19 ColorSlice: 6-Vector Subtractive Saturation, Beer-Lambert CMY Dye Density & Skin Slice
///   7. Per-Channel Sensitometric Kodak 2383 / Fuji 3513 / Editorial / Silver-Gelatin Print Film Emulation DRT
///   8. Tile-Invariant Edge-Preserving Guided-Filter Midtone Clarity + Noise-Aware Micro-Grain
enum PhotographicPrint {
    static let version = "8.1-studio"
    static let engineID = 8
    static let planVersion = 9

    static var isActive: Bool {
        #if BETTERCAM_PHOTOGRAPHIC
        true
        #else
        false
        #endif
    }

    static func placeExposure(
        key: Float, diffuse: Float, peak: Float,
        p10: Float? = nil, p50: Float? = nil, p95: Float? = nil,
        noiseRisk: Float = 0, iso: Float = 100
    ) -> (exposure: Float, headroom: Float, dimness: Float, harshSun: Float) {
        let k = max(key, 1e-4)
        let white = max(diffuse, 0.005)
        let bright = max(peak, white)
        let effP10 = max(p10 ?? (k * 0.28), 1e-4)
        let effP50 = max(p50 ?? k, 1e-4)
        let effP95 = max(p95 ?? white, 1e-4)

        func sstep(_ e0: Float, _ e1: Float, _ x: Float) -> Float {
            let t = min(1, max(0, (x - e0) / (e1 - e0)))
            return t * t * (3 - 2 * t)
        }

        let nightConf = sstep(0.042, 0.008, effP50) * sstep(0.16, 0.045, effP95)
        let twilightConf = (1 - nightConf) * sstep(0.10, 0.022, effP50) * sstep(0.28, 0.08, effP95)
        let dimness = min(1, max(nightConf, twilightConf * 0.85))
        let drStops = log2(max(bright, 1e-4) / effP10)
        // Genuine harsh outdoor sunlight only (never classify an ISO 800-1600 indoor lamp room as harsh sun!)
        let outdoorGate = 1 - sstep(220, 640, iso)
        let harshSun = (1 - dimness) * outdoorGate * sstep(4.5, 6.8, drStops)

        let evKey = log2(0.235 / k)
        let evHiSafe = log2(1.15 / white)
        // Only let a tiny bright bulb/specular peak (p99) pull down global exposure when diffuse surfaces
        // themselves are already bright; never let one hallway ceiling light darken an entire indoor room!
        let bulbAllowance = 0.70 * (1 - sstep(0.45, 1.05, white))
        let evP99Safe = log2(2.60 / bright) + bulbAllowance
        let hiCeil = min(evHiSafe + 0.18, evP99Safe)
        let evDayRaw: Float
        if evKey > hiCeil {
            let wHi = 0.62 + 0.20 * harshSun
            evDayRaw = evKey * (1 - wHi) + hiCeil * wHi
        } else {
            evDayRaw = evKey
        }
        let evDay = min(1.65, max(-1.05, evDayRaw))
        let nightCap = 1.90 - 1.00 * noiseRisk
        let evNight = min(nightCap, max(-0.25, log2(0.22 / effP95)))
        let lowBlend = max(nightConf, twilightConf * 0.72)
        let exposure = evDay * (1 - lowBlend) + evNight * lowBlend
        let headroom = min(1.5, max(0, log2(bright / 0.95) + exposure))
        return (exposure, headroom, dimness, harshSun)
    }

    struct PreviewGrade: Codable, Equatable {
        var exposure: Float = 0
        var headroom: Float = 0
        var atmosphere: Float = 0.42
        var sceneScale: Float = 1
        var scenePower: Float = 1
    }

    struct CaptureProvenance: Codable, Equatable {
        let viewfinderLook: String
        let preview: PreviewGrade
        let previewEV: Double
        let pixelFormat: UInt32
        let encoding: VideoEncoding
        let previewPTS: Double
        let crop: Double
    }

    static func previewGrade(samples: [Float], transfer: Int32) -> PreviewGrade {
        guard !samples.isEmpty else { return PreviewGrade() }
        let sorted = samples.sorted()
        func estimate(_ q: Float) -> Float {
            let code = max(0, sorted[Int(Float(sorted.count - 1) * q)])
            let y: Float
            switch transfer {
            case 2: y = code
            case 1: y = code < 0.081 ? code / 4.5 : pow((code + 0.099) / 1.099, 1 / 0.45)
            default: y = code <= 0.04045 ? code / 12.92 : pow((code + 0.055) / 1.055, 2.4)
            }
            // Calibrated inverse of Apple ISP SDR S-curve (pow 0.93 undoes ISP contrast cleanly so
            // live viewfinder and RAW still share the EXACT same punchy Kodak 2383 contrast curve!)
            return 0.78 * pow(y, 0.93) / (1 - 0.56 * min(y, 0.96))
        }
        let p10 = estimate(0.10), p45 = estimate(0.45), p50 = estimate(0.50)
        let p94 = estimate(0.94), p95 = estimate(0.95), p99 = estimate(0.99)
        let span = log2(max(p99, 0.01) / max(p10, 0.004))
        let lowContrast = min(1, max(0, (5.2 - span) / 1.8))
        let grade = placeExposure(
            key: p45, diffuse: p94, peak: p99,
            p10: p10, p50: p50, p95: p95
        )
        let previewEV = min(0.45, max(-0.55, grade.exposure * 0.38 - 0.30 * lowContrast))
        return PreviewGrade(
            exposure: previewEV,
            headroom: grade.headroom,
            atmosphere: grade.dimness,
            sceneScale: 1.0,
            scenePower: 1.0
        )
    }

    struct VideoEncoding: Codable, Equatable {
        var matrix: Int32 = 0
        var videoRange: Int32 = 0
        var primaries: Int32 = 1
        var transfer: Int32 = 0

        // Core Image has already converted CIImage inputs into encoded Display P3.
        static let displayP3 = Self()

        init() {}

        init(_ buffer: CVPixelBuffer) {
            func attachment(_ key: CFString) -> String? {
                CVBufferCopyAttachment(buffer, key, nil) as? String
            }
            let format = CVPixelBufferGetPixelFormatType(buffer)
            videoRange = format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ? 1 : 0
            let m = attachment(kCVImageBufferYCbCrMatrixKey)
            if m == nil, format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange { matrix = 1 }
            if m == kCVImageBufferYCbCrMatrix_ITU_R_601_4 as String { matrix = 1 }
            if m == kCVImageBufferYCbCrMatrix_ITU_R_2020 as String { matrix = 2 }
            let p = attachment(kCVImageBufferColorPrimariesKey)
            if p == kCVImageBufferColorPrimaries_ITU_R_709_2 as String { primaries = 0 }
            if p == kCVImageBufferColorPrimaries_ITU_R_2020 as String { primaries = 2 }
            let t = attachment(kCVImageBufferTransferFunctionKey)
            if t == kCVImageBufferTransferFunction_ITU_R_709_2 as String ||
                t == kCVImageBufferTransferFunction_ITU_R_2020 as String { transfer = 1 }
            if t == kCVImageBufferTransferFunction_Linear as String { transfer = 2 }
        }

        static func provenance(_ buffer: CVPixelBuffer) -> [String: Any] {
            let encoding = Self(buffer)
            let keys = [kCVImageBufferYCbCrMatrixKey, kCVImageBufferColorPrimariesKey,
                        kCVImageBufferTransferFunctionKey]
            var result: [String: Any] = [
                "pixelFormatCode": CVPixelBufferGetPixelFormatType(buffer),
                "width": CVPixelBufferGetWidth(buffer), "height": CVPixelBufferGetHeight(buffer),
                "videoRange": encoding.videoRange == 1
            ]
            for key in keys {
                result[key as String] = (CVBufferCopyAttachment(buffer, key, nil) as? String) ?? "missing"
            }
            return result
        }
    }

    static func clarityGain(for printLook: Int32) -> Float {
        switch printLook {
        case 1: return 0.22 // Azure
        case 2: return 0.32 // Chrome
        case 3: return 0.18 // Riviera
        case 4: return 0.24 // Chroma
        case 5: return 0.22 // After Hours
        case 6: return 0.20 // Blue Hour
        case 7: return 0.32 // Silver
        default: return 0.20
        }
    }

    static func grainAmount(for printLook: Int32) -> Float {
        switch printLook {
        case 2: return 0.008 // Chrome tactile documentary micro-grain
        case 5: return 0.011 // After Hours subtle 500T/800T cinema grain
        case 7: return 0.010 // Silver archival silver-gelatin grain
        default: return 0.0  // Azure, Riviera, Chroma, Blue Hour stay razor-clean
        }
    }

    static let metal = """
    // =========================================================================
    // BetterCam Studio v8.0 — DaVinci Resolve Studio-Grade Color Engine (Metal)
    // =========================================================================

    constant float3 kLumaDWG = float3(0.27411851f, 0.87363190f, -0.14775041f);

    // Official Blackmagic Design DaVinci Wide Gamut (D65) conversion matrices
    // Rec.2020 (D65) -> DaVinci Wide Gamut (D65)
    inline float3 r20ToDWG(float3 c) {
        return float3(
             0.89211212f * c.r + 0.02436917f * c.g + 0.08351871f * c.b,
             0.03261660f * c.r + 0.78613752f * c.g + 0.18124589f * c.b,
             0.06997705f * c.r + 0.10474949f * c.g + 0.82527346f * c.b
        );
    }

    // DaVinci Wide Gamut (D65) -> Display P3 (D65)
    inline float3 dwgToP3(float3 c) {
        return float3(
             1.53154371f * c.r - 0.38718495f * c.g - 0.14435874f * c.b,
            -0.10031767f * c.r + 1.41325475f * c.g - 0.31293708f * c.b,
            -0.09046195f * c.r - 0.19316358f * c.g + 1.28362552f * c.b
        );
    }

    // Display P3 (D65) -> DaVinci Wide Gamut (D65)
    inline float3 p3ToDWG(float3 c) {
        return float3(
             0.67351724f * c.r + 0.20159152f * c.g + 0.12489123f * c.b,
             0.06032906f * c.r + 0.75003421f * c.g + 0.18963673f * c.b,
             0.05654380f * c.r + 0.12707418f * c.g + 0.81638203f * c.b
        );
    }

    inline float3 containNonNeg(float3 c, float3 lumaW) {
        float mn = min(c.r, min(c.g, c.b));
        if (mn >= 0.0f) return c;
        float y = max(0.0f, dot(c, lumaW));
        if (y <= 1e-7f) return float3(0.0f);
        float t = y / max(y - mn, 1e-7f);
        return max(float3(0.0f), float3(y) + t * (c - float3(y)));
    }

    // Official Blackmagic Design DaVinci Intermediate (DI) OETF / EOTF
    inline float3 linToDI(float3 x) {
        const float DI_A = 0.0075f;
        const float DI_B = 7.0f;
        const float DI_C = 0.07329248f;
        const float DI_M = 10.44426855f;
        const float DI_LIN_CUT = 0.00262409f;
        float3 xc = max(x, float3(-0.005f));
        return select((log2(max(xc + DI_A, float3(1e-7f))) + DI_B) * DI_C, xc * DI_M, xc <= DI_LIN_CUT);
    }

    inline float3 diToLin(float3 v) {
        const float DI_A = 0.0075f;
        const float DI_B = 7.0f;
        const float DI_C = 0.07329248f;
        const float DI_M = 10.44426855f;
        const float DI_LOG_CUT = 0.02740668f;
        return select(exp2(v / DI_C - DI_B) - DI_A, v / DI_M, v <= DI_LOG_CUT);
    }

    inline float linToDIScalar(float x) {
        float xc = max(x, -0.005f);
        return xc <= 0.00262409f ? xc * 10.44426855f : (log2(max(xc + 0.0075f, 1e-7f)) + 7.0f) * 0.07329248f;
    }

    inline float diToLinScalar(float v) {
        return v <= 0.02740668f ? v / 10.44426855f : exp2(v / 0.07329248f - 7.0f) - 0.0075f;
    }

    // Steve Yedlin's Exact 6-Tetrahedra RGBCMY Color Interpolation (Black & White anchored)
    inline float3 tetrahedralWarp(float3 rgb, float3 rv, float3 gv, float3 bv, float3 cv, float3 mv, float3 yv) {
        float r = rgb.r, g = rgb.g, b = rgb.b;
        const float3 wv = float3(1.0f);
        if (r >= g) {
            if (g >= b)      return (r - g) * rv + (g - b) * yv + b * wv;
            else if (r >= b) return (r - b) * rv + (b - g) * mv + g * wv;
            else             return (b - r) * bv + (r - g) * mv + g * wv;
        } else {
            if (b >= g)      return (b - g) * bv + (g - r) * cv + r * wv;
            else if (g >= r) {
                if (b >= r)  return (g - b) * gv + (b - r) * cv + r * wv;
                else         return (g - r) * gv + (r - b) * yv + b * wv;
            } else           return (g - r) * gv + (r - b) * yv + b * wv;
        }
    }

    // Sensitometric Film Print Characteristic Curve (Kodak 2383 / Fuji 3513 / Silver Gelatin)
    // Bright luminous midtones (~0.45 sRGB at 18% gray), deep velvety blacks, crisp highlight roll-off!
    inline float filmPrintChannel(float x, float pivot, float slope, float toe, float shoulder, float lift) {
        float xc = max(x, 0.0f);
        float rel = pow(xc / max(pivot, 1e-4f), slope);
        float toeF = rel / (rel + toe);
        float shIn = rel * (0.265f * (1.0f + toe));
        float val = toeF * shIn / pow(1.0f + pow(shIn, shoulder), 1.0f / shoulder);
        return clamp(lift + (1.0f - lift) * val, 0.0f, 1.0f);
    }

    struct StudioStock {
        float expBias;
        float diContrast, diPivot;
        float3 shSplit, midSplit, hiSplit;
        float3 negRow0, negRow1, negRow2;
        float3 tetraR, tetraG, tetraB, tetraC, tetraM, tetraY;
        float csSat0, csSat1, csSat2, csSat3, csSat4, csSat5;
        float csDens0, csDens1, csDens2, csDens3, csDens4, csDens5;
        float globalSat, globalDens;
        float skinSat, skinDens, skinWarm, skinProtect;
        float inset, outsetFrac;
        float3 pivotRGB, slopeRGB, toeRGB, shRGB, liftRGB;
        float bleachBypass;
        float skyEV, subjEV, vignette;
        float daylightSplitScale;
        int isMono;
        float3 monoWeights;
        float monoSkyDarken, monoWarmLift, seleniumCool, paperWarm;
    };

    inline StudioStock studioStock(int look) {
        switch (look) {
        case 2: // CHROME — Mineral Documentary & Classic Chrome / Bleach-Bypass Print
            return {
                0.04f, 1.16f, 0.332f,
                float3(-0.014f, 0.004f, 0.006f), float3(-0.004f, 0.002f, 0.000f), float3(0.009f, 0.006f, -0.011f),
                float3(1.06f, -0.06f, 0.00f), float3(-0.03f, 0.98f, 0.05f), float3(-0.02f, 0.06f, 0.96f),
                float3(0.98f, 0.05f, 0.01f), float3(-0.04f, 0.86f, 0.11f), float3(-0.02f, 0.11f, 0.88f),
                float3(-0.02f, 0.89f, 0.91f), float3(0.92f, 0.04f, 0.88f), float3(0.96f, 0.92f, 0.05f),
                1.18f, 0.80f, 0.82f, 0.90f, 0.82f, 0.76f,
                0.48f, 0.16f, 0.56f, 0.44f, 0.58f, 0.30f,
                0.93f, 0.14f, 0.96f, 0.02f, 0.06f, 0.85f,
                0.26f, 0.72f,
                float3(0.178f, 0.181f, 0.186f), float3(1.28f, 1.29f, 1.26f),
                float3(0.105f, 0.098f, 0.092f), float3(1.66f, 1.64f, 1.70f), float3(0.0f, 0.0f, 0.0f),
                0.28f, -0.50f, 0.18f, 0.34f, 1.0f,
                0, float3(0.0f), 0.0f, 0.0f, 0.0f, 0.0f
            };
        case 3: // RIVIERA — Sunlit Mediterranean Cinema (Kodak 2383 D58 + Turquoise & Warm Ivory)
            return {
                0.16f, 1.10f, 0.348f,
                float3(-0.011f, 0.006f, 0.009f), float3(0.005f, 0.003f, -0.007f), float3(0.010f, 0.006f, -0.013f),
                float3(1.06f, -0.03f, -0.03f), float3(0.00f, 1.02f, -0.02f), float3(-0.03f, 0.08f, 0.95f),
                float3(1.03f, 0.08f, -0.02f), float3(0.01f, 0.96f, 0.05f), float3(-0.05f, 0.16f, 0.94f),
                float3(-0.05f, 1.02f, 0.98f), float3(1.01f, 0.02f, 0.92f), float3(1.03f, 0.99f, -0.04f),
                1.24f, 1.15f, 1.08f, 1.32f, 1.14f, 1.04f,
                0.30f, 0.03f, 0.28f, 0.26f, 0.44f, 0.18f,
                1.08f, 0.06f, 1.02f, -0.02f, 0.14f, 0.88f,
                0.26f, 0.80f,
                float3(0.171f, 0.176f, 0.183f), float3(1.19f, 1.20f, 1.21f),
                float3(0.068f, 0.062f, 0.058f), float3(1.50f, 1.53f, 1.60f), float3(0.0f, 0.001f, 0.001f),
                0.0f, -0.46f, 0.22f, 0.18f, 1.0f,
                0, float3(0.0f), 0.0f, 0.0f, 0.0f, 0.0f
            };
        case 4: // CHROMA — Rich Photographic Jewel Tones (Ektachrome / Velvia + 2383 Cinema)
            return {
                0.10f, 1.14f, 0.340f,
                float3(-0.011f, 0.003f, 0.014f), float3(0.002f, 0.001f, -0.002f), float3(0.006f, 0.004f, -0.006f),
                float3(1.07f, -0.04f, -0.03f), float3(-0.04f, 1.08f, -0.04f), float3(-0.04f, 0.02f, 1.02f),
                float3(1.05f, 0.02f, -0.03f), float3(-0.06f, 1.00f, 0.05f), float3(-0.05f, 0.04f, 1.02f),
                float3(-0.06f, 1.02f, 1.05f), float3(1.03f, -0.04f, 1.00f), float3(1.04f, 1.00f, -0.05f),
                1.40f, 1.30f, 1.34f, 1.40f, 1.38f, 1.24f,
                0.50f, 0.12f, 0.54f, 0.44f, 0.68f, 0.36f,
                1.15f, 0.12f, 1.02f, 0.00f, 0.00f, 0.94f,
                0.24f, 0.88f,
                float3(0.172f, 0.175f, 0.178f), float3(1.26f, 1.26f, 1.27f),
                float3(0.082f, 0.078f, 0.074f), float3(1.60f, 1.60f, 1.62f), float3(0.0f, 0.0f, 0.0f),
                0.0f, -0.54f, 0.20f, 0.24f, 1.0f,
                0, float3(0.0f), 0.0f, 0.0f, 0.0f, 0.0f
            };
        case 5: // AFTER HOURS — Kodak Vision3 500T/200T + 2383 Print + CineStill 800T Scarlet Halation
            return {
                0.12f, 1.15f, 0.328f,
                float3(-0.028f, 0.011f, 0.020f), float3(-0.010f, 0.004f, 0.007f), float3(0.022f, 0.009f, -0.025f),
                float3(1.07f, -0.05f, -0.02f), float3(-0.02f, 1.05f, -0.03f), float3(-0.06f, 0.09f, 0.97f),
                float3(1.05f, 0.04f, -0.04f), float3(-0.07f, 0.94f, 0.12f), float3(-0.06f, 0.18f, 0.94f),
                float3(-0.07f, 1.01f, 1.05f), float3(1.02f, -0.02f, 0.94f), float3(1.05f, 0.95f, -0.08f),
                1.34f, 1.24f, 1.12f, 1.36f, 1.20f, 1.10f,
                0.42f, 0.14f, 0.44f, 0.40f, 0.56f, 0.26f,
                1.12f, 0.10f, 1.04f, 0.00f, 0.20f, 0.85f,
                0.26f, 0.82f,
                float3(0.181f, 0.174f, 0.171f), float3(1.27f, 1.22f, 1.19f),
                float3(0.092f, 0.068f, 0.060f), float3(1.46f, 1.54f, 1.66f), float3(0.0f, 0.001f, 0.002f),
                0.0f, -0.50f, 0.26f, 0.36f, 0.60f,
                0, float3(0.0f), 0.0f, 0.0f, 0.0f, 0.0f
            };
        case 6: // BLUE HOUR — Deep Atmospheric Cobalt Twilight & Liquid Gold Highlights
            return {
                0.08f, 1.14f, 0.330f,
                float3(-0.022f, -0.002f, 0.034f), float3(-0.009f, -0.001f, 0.017f), float3(0.016f, 0.008f, -0.015f),
                float3(1.04f, -0.03f, -0.01f), float3(-0.02f, 1.00f, 0.02f), float3(-0.03f, -0.01f, 1.04f),
                float3(1.04f, 0.06f, -0.03f), float3(-0.05f, 0.92f, 0.14f), float3(-0.05f, 0.03f, 1.04f),
                float3(-0.05f, 0.90f, 1.06f), float3(0.94f, -0.01f, 0.93f), float3(1.05f, 0.96f, -0.07f),
                1.24f, 1.30f, 0.96f, 1.16f, 1.38f, 0.84f,
                0.32f, 0.05f, 0.46f, 0.38f, 0.60f, 0.34f,
                1.10f, 0.10f, 1.02f, 0.00f, 0.16f, 0.86f,
                0.25f, 0.82f,
                float3(0.183f, 0.177f, 0.168f), float3(1.25f, 1.22f, 1.17f),
                float3(0.090f, 0.074f, 0.054f), float3(1.50f, 1.56f, 1.68f), float3(0.0f, 0.001f, 0.003f),
                0.0f, -0.58f, 0.24f, 0.34f, 0.72f,
                0, float3(0.0f), 0.0f, 0.0f, 0.0f, 0.0f
            };
        case 7: // SILVER — High-Fashion Silver-Gelatin Editorial Monochrome
            return {
                0.08f, 1.18f, 0.338f,
                float3(0.0f), float3(0.0f), float3(0.0f),
                float3(1,0,0), float3(0,1,0), float3(0,0,1),
                float3(1,0,0), float3(0,1,0), float3(0,0,1), float3(0,1,1), float3(1,0,1), float3(1,1,0),
                1,1,1,1,1,1, 0,0,0,0,0,0, 1,0, 1,0,0,0,
                0.0f, 0.0f,
                float3(0.176f), float3(1.30f), float3(0.102f), float3(1.64f), float3(0.0f),
                0.0f, -0.62f, 0.24f, 0.34f, 1.0f,
                1, float3(0.48f, 0.46f, 0.06f), 0.56f, 0.24f, 0.015f, 0.010f
            };
        default: // 1: AZURE — Signature Luxury Cinematic Editorial (Default)
            return {
                0.08f, 1.11f, 0.336f,
                float3(-0.011f, 0.001f, 0.017f), float3(-0.003f, 0.000f, 0.005f), float3(0.004f, 0.002f, -0.003f),
                float3(1.05f, -0.04f, -0.01f), float3(-0.02f, 1.04f, -0.02f), float3(-0.02f, 0.03f, 0.99f),
                float3(1.02f, 0.04f, -0.02f), float3(-0.05f, 0.95f, 0.07f), float3(-0.04f, 0.03f, 0.98f),
                float3(-0.04f, 0.98f, 1.03f), float3(0.98f, -0.02f, 0.95f), float3(1.01f, 0.98f, -0.03f),
                1.20f, 1.06f, 1.16f, 1.24f, 1.28f, 1.05f,
                0.28f, 0.05f, 0.42f, 0.32f, 0.56f, 0.18f,
                1.06f, 0.08f, 1.03f, 0.00f, 0.08f, 0.85f,
                0.24f, 0.82f,
                float3(0.174f, 0.178f, 0.180f), float3(1.22f, 1.23f, 1.21f),
                float3(0.074f, 0.068f, 0.064f), float3(1.60f, 1.58f, 1.62f), float3(0.0f, 0.0f, 0.001f),
                0.0f, -0.45f, 0.20f, 0.22f, 1.0f,
                0, float3(0.0f), 0.0f, 0.0f, 0.0f, 0.0f
            };
        }
    }

    // DaVinci Resolve 19 ColorSlice: 6 Hue Vectors + Dedicated Skin Slice
    inline float3 colorSliceSubtractive(float3 rgbLin, StudioStock st, float userSat) {
        float3 c = max(rgbLin, float3(1e-6f));
        float y = max(dot(c, kLumaP3), 1e-6f);
        float3 rn = c / y;
        float mx = max(c.r, max(c.g, c.b));
        float mn = min(c.r, min(c.g, c.b));
        float purity = clamp((mx - mn) / max(mx, 1e-6f), 0.0f, 1.0f);

        float alpha = 0.5f * (2.0f * c.r - c.g - c.b);
        float beta  = 0.8660254f * (c.g - c.b);
        float hue = atan2(beta, alpha) * (180.0f / 3.14159265f);
        if (hue < 0.0f) hue += 360.0f;

        const float cen[6] = { 0.0f, 60.0f, 120.0f, 180.0f, 240.0f, 300.0f };
        float sats[6] = { st.csSat0, st.csSat1, st.csSat2, st.csSat3, st.csSat4, st.csSat5 };
        float dens[6] = { st.csDens0, st.csDens1, st.csDens2, st.csDens3, st.csDens4, st.csDens5 };

        float wSum = 0.0f, sAcc = 0.0f, dAcc = 0.0f;
        for (int k = 0; k < 6; ++k) {
            float dh = angleDeltaDeg(hue, cen[k]) / 34.0f;
            float wk = exp(-0.5f * dh * dh);
            wSum += wk; sAcc += wk * sats[k]; dAcc += wk * dens[k];
        }
        float invW = 1.0f / max(wSum, 1e-5f);
        float sVec = (sAcc * invW) * st.globalSat * userSat;
        float dVec = (dAcc * invW) + st.globalDens;

        // Dedicated Skin Vector protection (Resolve 19 ColorSlice Skin slice)
        float dhSkin = angleDeltaDeg(hue, 28.0f) / 16.0f;
        float wSkin = exp(-0.5f * dhSkin * dhSkin)
            * sstep(0.08f, 0.24f, purity) * (1.0f - sstep(0.54f, 0.78f, purity)) * sstep(0.04f, 0.16f, y);
        sVec = mix(sVec, st.skinSat * userSat, st.skinProtect * wSkin);
        dVec = mix(dVec, st.skinDens, 0.90f * wSkin);

        float satPow = clamp(sVec, 0.40f, 1.72f);
        float pGate = sstep(0.04f, 0.18f, purity);
        float3 rs = mix(rn, pow(max(rn, float3(1e-4f)), satPow), pGate);
        if (abs(st.skinWarm) > 1e-4f) {
            rs.r *= (1.0f + st.skinWarm * 0.08f * wSkin);
            rs.b *= (1.0f - st.skinWarm * 0.08f * wSkin);
        }
        float yNew = max(dot(rs, kLumaP3), 1e-5f);

        float hiTaper = 1.0f - 0.55f * sstep(0.95f, 3.8f, y);
        float densEV = -dVec * pow(purity, 1.35f) * hiTaper;
        float densGain = exp2(clamp(densEV, -1.25f, 0.45f));
        return rs * ((y / yNew) * densGain);
    }

    // Per-Channel Kodak 2383 / Fuji 3513 Film Print Emulation DRT (DWG -> Display Linear P3)
    inline float3 printFilmEmulation(float3 dwg, StudioStock st) {
        float3 p3 = containNonNeg(dwgToP3(dwg), kLumaP3);
        float a = st.inset;
        float3x3 mInset = float3x3(
            float3(0.856f, 0.042f, 0.026f),
            float3(0.098f, 0.876f, 0.068f),
            float3(0.046f, 0.082f, 0.906f)
        );
        float3 xin = max((1.0f - a) * p3 + a * (mInset * p3), float3(0.0f));
        float3 out = float3(
            filmPrintChannel(xin.r, st.pivotRGB.r, st.slopeRGB.r, st.toeRGB.r, st.shRGB.r, st.liftRGB.r),
            filmPrintChannel(xin.g, st.pivotRGB.g, st.slopeRGB.g, st.toeRGB.g, st.shRGB.g, st.liftRGB.g),
            filmPrintChannel(xin.b, st.pivotRGB.b, st.slopeRGB.b, st.toeRGB.b, st.shRGB.b, st.liftRGB.b)
        );
        // Delayed outset (inverse of inset matrix for crisp shadows/mids + creamy film highlights)
        float yOut = dot(out, kLumaP3);
        float outsetW = (1.0f - 0.74f * sstep(0.55f, 0.96f, yOut)) * st.outsetFrac * a;
        float3 deltaOut = float3(
             0.168f * out.r - 0.114f * out.g - 0.054f * out.b,
            -0.049f * out.r + 0.149f * out.g - 0.100f * out.b,
            -0.030f * out.r - 0.079f * out.g + 0.109f * out.b
        );
        out += outsetW * deltaOut;

        // Optional Bleach-Bypass Silver Retention (CHROME documentary print!)
        if (st.bleachBypass > 0.001f) {
            float yb = clamp(dot(out, kLumaP3), 0.0f, 1.0f);
            float yg = pow(max(yb, 1e-6f), 1.0f / 2.2f);
            float silG = yg < 0.5f ? (2.0f * yg * yg) : (1.0f - 2.0f * (1.0f - yg) * (1.0f - yg));
            float sil = pow(clamp(silG, 0.0f, 1.0f), 2.2f);
            out = mix(out, float3(yb), st.bleachBypass * 0.24f);
            float yCur = max(dot(out, kLumaP3), 1e-5f);
            float yTgt = mix(yCur, sil, st.bleachBypass * 0.28f);
            out *= (yTgt / yCur);
        }
        return softGamutContainP3(out);
    }

    // Unified Studio Grading Function (Called identically by full-res RAW stills & live 60fps viewfinder!)
    // Returns encoded Display P3 RGB [0, 1].
    inline float3 renderStudioGrade(
        float3 sceneR20, int look, float2 uv,
        float gain, float3 whiteBalance,
        float userContrast, float userSat,
        float atmosphere, float skyMask, float subjMask, float subjEVExtra,
        float hdrDeltaEV, float userHiEV, float userShEV
    ) {
        StudioStock st = studioStock(look);
        float3 rgb = containNonNeg(sceneR20 * (gain * exp2(st.expBias)) * whiteBalance, kLumaR20);
        float yLin = max(dot(rgb, kLumaR20), 1e-5f);

        // Optical Studio Vignette (broad elliptical corner grounding, zero harsh rings)
        float2 vc = (uv - 0.5f) * 2.0f;
        float r2 = vc.x * vc.x * 0.85f + vc.y * vc.y * 0.95f;
        float vigMask = sstep(0.35f, 1.70f, r2);

        float hiGate = sstep(0.22f, 0.95f, yLin);
        float shGate = 1.0f - sstep(0.03f, 0.28f, yLin);
        float skyEv = st.skyEV * skyMask;
        float subjEv = (st.subjEV * 0.55f + subjEVExtra) * subjMask * (1.0f - sstep(0.45f, 1.6f, yLin));
        float vigEv = -st.vignette * vigMask;
        float totalEV = clamp(hdrDeltaEV + skyEv + subjEv + vigEv + 0.72f * (userHiEV * hiGate + userShEV * shGate), -1.65f, 1.40f);
        rgb *= exp2(totalEV);

        // Special Path: SILVER High-Fashion Silver-Gelatin Monochrome
        if (st.isMono != 0) {
            float3 p3 = containNonNeg(r20ToP3(rgb), kLumaP3);
            float csum = p3.r + p3.g + p3.b + 1e-5f;
            float blueEx = clamp((p3.b - 0.5f * (p3.r + p3.g)) / max(p3.b + 0.5f * (p3.r + p3.g), 1e-4f), 0.0f, 1.0f);
            float warmEx = clamp((p3.r - p3.b) / csum, 0.0f, 1.0f);
            float ym = dot(p3, st.monoWeights);
            ym *= (1.0f - st.monoSkyDarken * max(pow(blueEx, 1.15f), skyMask * 0.65f));
            ym *= (1.0f + st.monoWarmLift * warmEx);
            float di = linToDIScalar(ym);
            float cEff = st.diContrast * exp2(0.42f * userContrast);
            di = st.diPivot + (di - st.diPivot) * cEff;
            ym = max(diToLinScalar(di), 0.0f);
            float outLin = filmPrintChannel(ym, st.pivotRGB.x, st.slopeRGB.x, st.toeRGB.x, st.shRGB.x, st.liftRGB.x);
            float outS = srgbOETF(float3(outLin)).x;
            float shW = sstep(0.03f, 0.16f, outS) * (1.0f - sstep(0.28f, 0.58f, outS));
            float hiW = sstep(0.55f, 0.86f, outS) * (1.0f - sstep(0.93f, 0.995f, outS));
            return clamp(float3(
                outS - st.seleniumCool * 0.55f * shW + st.paperWarm * 0.65f * hiW,
                outS - st.seleniumCool * 0.12f * shW + st.paperWarm * 0.35f * hiW,
                outS + st.seleniumCool * 0.85f * shW - st.paperWarm * 0.55f * hiW
            ), 0.0f, 1.0f);
        }

        // Convert Rec.2020 -> Official DaVinci Wide Gamut (DWG) + Negative Emulsion Matrix
        float3 dwg = containNonNeg(r20ToDWG(rgb), kLumaDWG);
        float3 neg = float3(dot(dwg, st.negRow0), dot(dwg, st.negRow1), dot(dwg, st.negRow2));
        dwg = containNonNeg(neg, kLumaDWG);

        // DaVinci Intermediate (DI) Log: Contrast, Pivot & Luminance-Zone Split-Tone / Printer Lights
        float3 di = linToDI(dwg);
        float cEff = st.diContrast * exp2(0.42f * userContrast);
        di = st.diPivot + (di - st.diPivot) * cEff;

        float diLuma = 0.274f * di.r + 0.654f * di.g + 0.072f * di.b;
        float blkProt = sstep(0.025f, 0.11f, diLuma);
        float whtProt = 1.0f - sstep(0.66f, 0.86f, diLuma);
        float wSh  = (1.0f - sstep(0.16f, 0.40f, diLuma)) * blkProt;
        float wHi  = sstep(0.42f, 0.66f, diLuma) * whtProt;
        float wMid = max(0.0f, 1.0f - wSh - wHi) * blkProt * whtProt;
        float splitScale = mix(st.daylightSplitScale, 1.0f, clamp(atmosphere, 0.0f, 1.0f));
        di += (wSh * st.shSplit + wMid * st.midSplit + wHi * st.hiSplit) * splitScale;

        // Steve Yedlin's 6-Tetrahedra RGBCMY Warp in DI Log
        float3 diClamp = clamp(di, 0.0f, 1.0f);
        float3 diWarped = tetrahedralWarp(diClamp, st.tetraR, st.tetraG, st.tetraB, st.tetraC, st.tetraM, st.tetraY) + (di - diClamp);

        // DaVinci Resolve 19 ColorSlice Subtractive Saturation & Beer-Lambert CMY Dye Density
        float3 dwgPost = max(diToLin(diWarped), float3(0.0f));
        float3 p3Pre = containNonNeg(dwgToP3(dwgPost), kLumaP3);
        float3 p3Sliced = colorSliceSubtractive(p3Pre, st, userSat);
        float3 dwgSliced = containNonNeg(p3ToDWG(p3Sliced), kLumaDWG);

        // Per-Channel Kodak 2383 / Fuji 3513 Film Print Emulation DRT -> Display P3 OETF
        return srgbOETF(printFilmEmulation(dwgSliced, st));
    }

    inline float3 decodePrintVideo(float y, float2 chroma, int matrix, int videoRange) {
        chroma -= 128.0f / 255.0f;
        if (videoRange != 0) {
            y = (y - 16.0f / 255.0f) * (255.0f / 219.0f);
            chroma *= 255.0f / 224.0f;
        }
        float kr = matrix == 1 ? 0.299f : (matrix == 2 ? 0.2627f : 0.2126f);
        float kb = matrix == 1 ? 0.114f : (matrix == 2 ? 0.0593f : 0.0722f);
        float r = y + 2.0f * (1.0f - kr) * chroma.y;
        float b = y + 2.0f * (1.0f - kb) * chroma.x;
        return float3(r, (y - kr * r - kb * b) / (1.0f - kr - kb), b);
    }

    inline float3 printVideoToScene(float3 signal, int primaries, int transfer, float sceneScale, float scenePower) {
        const float3x3 p3ToScene = float3x3(
            float3(0.753833f, 0.045744f, -0.001210f),
            float3(0.198597f, 0.941777f, 0.017602f),
            float3(0.047570f, 0.012479f, 0.983608f));
        const float3x3 r709ToScene = float3x3(
            float3(0.627404f, 0.069097f, 0.016392f),
            float3(0.329283f, 0.919540f, 0.088013f),
            float3(0.043313f, 0.011362f, 0.895595f));
        float3 a = abs(signal);
        float3 lin = transfer == 2 ? signal : sign(signal) * (transfer == 1
            ? select(pow((a + 0.099f) / 1.099f, 1.0f / 0.45f), a / 4.5f, a < 0.081f)
            : select(pow((a + 0.055f) / 1.055f, 2.4f), a / 12.92f, a <= 0.04045f));
        float3 r20 = primaries == 2 ? lin : (primaries == 0 ? r709ToScene : p3ToScene) * lin;
        float y = max(dot(r20, kLumaR20), 1e-5f);
        // Calibrated inverse of Apple ISP SDR S-curve (matches previewGrade & RAW still contrast 1:1!)
        float sceneY = 0.78f * pow(y, 0.93f) / (1.0f - 0.56f * min(y, 0.96f));
        sceneY *= pow(max(sceneY / 0.24f, 1.0f), scenePower - 1.0f) * sceneScale;
        return r20 * (sceneY / y);
    }
    """
}
