import CoreImage
import Foundation
import Metal
import os
import simd
import Vision

/// BetterCam V3 Pure-Metal 6-Stage Photographic Image-Formation Engine:
///   Stage 1: Photometric Zone-System Exposure + Conservative Fluorescent Cast Guard + UW Rectilinear Dewarp
///   Stage 2: True Full-Scale Spatial Light Shaping (1/32 macro illumination field + unclipped HDR sky recovery
///            + physical cos^4 optical framing + upstream non-destructive Sky/Subject/Ground Light Masks)
///   Stage 3: Scene-Linear Dual-Scale Optical Physics (Radiance-gated CineStill red-layer halation + glass bloom)
///   Stage 4 & 5: Exact 6-Tetrahedron 65³ Display P3 LUT (Two-Anchor 12-Stop Hybrid Tonescale + Continuous OKLCh
///                Color Volume + True Fujifilm Color Chrome Subtractive Density + Hasselblad HNCS Separation)
///   Stage 6: Organic Materiality Finishing (Halo-free medium-format clarity + resolution-normalized silver grain)
enum CinemaEngine {
    private static let logger = Logger(subsystem: "bettercam", category: "cinema")

    /// Upstream scene-linear photometric & lighting state computed from RAW or smoothed live viewfinder.
    struct ScenePrep: Equatable {
        var exposureEV: Double = 0.0
        var drEV: Double = 6.5
        var isNight: Bool = false
        var isExtremeBacklit: Bool = false
        var wb: SIMD3<Float> = SIMD3(1, 1, 1)
        var focal35mm: Float = 35.0
        var isMono: Bool = false

        static let identity = ScenePrep()
    }

    /// Upstream non-destructive spatial light shaping masks (run in scene-linear Rec.2020 BEFORE the Look!).
    struct LightMasks {
        var skyEV: Float = 0.0          // -1.5 .. +0.8 EV sky recovery / atmosphere
        var subjectEV: Float = 0.0      // -0.8 .. +1.0 EV Vision subject mask (or focus-point radial spotlight)
        var groundEV: Float = 0.0       // -1.2 .. +0.6 EV foreground concrete / edge grounding
        var focusX: Float = 0.5
        var focusY: Float = 0.46
        var subjectMaskImage: CIImage? = nil

        var isActive: Bool { abs(skyEV) > 1e-3 || abs(subjectEV) > 1e-3 || abs(groundEV) > 1e-3 }
        static let identity = LightMasks()
    }

    // MARK: - Apple Vision Foreground Subject Mask Cache (Zero-Download Neural Engine Masking!)

    private static let maskCache = NSCache<NSString, CIImage>()
    private static let maskQueue = DispatchQueue(label: "bettercam.v3.subjectmask", qos: .userInitiated)

    /// Generates (and caches) a soft, feathered `[0, 1]` foreground subject mask via iOS 17+
    /// `VNGenerateForegroundInstanceMaskRequest` so the Darkroom `SUBJECT` light-shaping slider
    /// illuminates the actual subject cleanly upstream of the V3 color engine.
    static func subjectMask(forKey key: String, displayGuide: CGImage) -> CIImage? {
        let nsKey = key as NSString
        if let hit = maskCache.object(forKey: nsKey) { return hit }
        guard #available(iOS 17.0, *) else { return nil }
        let request = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(cgImage: displayGuide, options: [:])
        do {
            try handler.perform([request])
            guard let obs = request.results?.first, !obs.allInstances.isEmpty else { return nil }
            let buf = try obs.generateScaledMaskForImage(forInstances: obs.allInstances, from: handler)
            let rawMask = CIImage(cvPixelBuffer: buf)
            // Soft photographic feathering (~1.8% of short edge) so lighting transitions have zero cutout edges!
            let feather = max(4.0, min(rawMask.extent.width, rawMask.extent.height) * 0.018)
            let feathered = rawMask
                .clampedToExtent()
                .applyingGaussianBlur(sigma: feather)
                .cropped(to: rawMask.extent)
            maskCache.setObject(feathered, forKey: nsKey)
            return feathered
        } catch {
            return nil
        }
    }

    static func cachedSubjectMask(forKey key: String) -> CIImage? {
        maskCache.object(forKey: key as NSString)
    }

    // MARK: - Photometric Zone-System Scene Analysis (EXIF EV100-Aware)

    private static let rec2020Space = CGColorSpace(name: CGColorSpace.extendedLinearITUR_2020)!
    private static let analysisContext = CIContext(options: [
        .workingColorSpace: rec2020Space,
        .cacheIntermediates: false,
        .priorityRequestLow: true,
    ])

    static func analyzeSceneLinear(
        _ linearImage: CIImage,
        ev100: Double? = nil,
        isMono: Bool = false
    ) -> ScenePrep {
        let small = Look.fit(linearImage, 192)
        let bounds = small.extent.integral
        let w = Int(bounds.width), h = Int(bounds.height)
        guard w >= 8, h >= 8 else { return .identity }
        let count = w * h
        var rgba = [Float](repeating: 0, count: count * 4)
        analysisContext.render(small, toBitmap: &rgba, rowBytes: w * 16, bounds: bounds,
                               format: .RGBAf, colorSpace: rec2020Space)

        var lumas = [Double]()
        lumas.reserveCapacity(count)
        var gOverRB = 0.0
        var gCnt = 0

        for i in 0..<count {
            let r = Double(max(0, rgba[i * 4]))
            let g = Double(max(0, rgba[i * 4 + 1]))
            let b = Double(max(0, rgba[i * 4 + 2]))
            let y = 0.2627002 * r + 0.6779981 * g + 0.0593017 * b
            guard y.isFinite else { continue }
            lumas.append(max(1e-5, y))

            if y > 0.04 && y < 1.5 && r > 1e-4 && b > 1e-4 {
                let mx = max(r, max(g, b)), mn = min(r, min(g, b))
                if (mx - mn) / max(mx, 1e-4) < 0.22 {
                    gOverRB += g / sqrt(r * b)
                    gCnt += 1
                }
            }
        }
        guard lumas.count >= 64 else { return .identity }
        lumas.sort()
        let n = lumas.count - 1
        let p05 = lumas[Int(0.05 * Double(n))]
        let p50 = lumas[Int(0.50 * Double(n))]
        let p95 = lumas[Int(0.95 * Double(n))]
        let p98 = lumas[Int(0.98 * Double(n))]

        // Trimmed geometric midtone key [p15..p80]
        let loIdx = Int(0.15 * Double(n))
        let hiIdx = max(loIdx + 1, Int(0.80 * Double(n)))
        var logSum = 0.0
        for idx in loIdx...hiIdx { logSum += log(lumas[idx]) }
        let midKey = exp(logSum / Double(hiIdx - loIdx + 1))

        let dr = log2(max(p98, 1e-4) / max(p05, 1e-5))
        // True physical night classification: EXIF EV100 < 5.5 OR raw p95 < 0.04 (unexposed night Bayer/ProRAW)
        let isNight = ((ev100 ?? 10.0) < 5.5) || (p95 < 0.04)
        let isExtremeBacklit = !isNight && (p95 / max(p50, 1e-5) > 16.0 || dr > 8.6)

        var ev: Double
        if isNight {
            // Place illuminated shopfronts/lights/wet reflections around ~0.36 linear so lights & halation shine
            // while dark night shadows stay deep velvety navy/black!
            let evFromP95 = log2(0.38 / max(p95, 1e-5))
            let evFromP98 = log2(0.90 / max(p98, 1e-5))
            ev = min(5.5, max(-1.0, 0.55 * evFromP95 + 0.45 * evFromP98))
        } else {
            // Photographic Daylight & Indoor Placement:
            // Grounds midtones firmly (~0.185) while letting bright whites reach luminous highlights (~0.98)!
            let evMid = log2(0.185 / max(midKey, 1e-5))
            let evHi  = log2(0.98  / max(p95, 1e-5))
            if dr < 6.5 {
                ev = 0.58 * evMid + 0.42 * evHi
            } else {
                ev = evMid
                let projP95 = p95 * exp2(ev)
                if projP95 > 2.2 {
                    ev -= 0.42 * log2(projP95 / 2.2)
                }
            }
            ev = min(3.8, max(-1.6, ev))
        }

        // Strict mercury-green fluorescent spike trim ONLY (never alters natural daylight warmth!)
        var wb = SIMD3<Float>(1, 1, 1)
        if !isMono && gCnt > 40 {
            let meanG = gOverRB / Double(gCnt)
            if meanG > 1.055 {
                let trim = Float(min(0.10, (meanG - 1.055) * 0.65))
                wb = SIMD3(1.0 + trim * 0.35, 1.0 - trim * 0.65, 1.0 + trim * 0.35)
            }
        }

        return ScenePrep(
            exposureEV: ev,
            drEV: dr,
            isNight: isNight,
            isExtremeBacklit: isExtremeBacklit,
            wb: wb,
            focal35mm: 35.0,
            isMono: isMono
        )
    }

    // MARK: - Live Viewfinder Temporal Smoother (Zero-Flicker 60fps Parity)

    private static let vfLock = NSLock()
    private static var vfSmoothed = ScenePrep.identity
    private static var vfLastUpdate: TimeInterval = 0

    static func resetViewfinderPrep() {
        vfLock.withLock {
            vfSmoothed = .identity
            vfLastUpdate = 0
        }
    }

    static func updateViewfinderPrep(from ungradedVideoFrame: CIImage, isMono: Bool) {
        let now = ProcessInfo.processInfo.systemUptime
        guard vfLock.withLock({ now - vfLastUpdate >= 0.09 }) else { return }

        guard let adapted = V2.diagnosticAdaptedVideo(ungradedVideoFrame) else { return }
        let measured = analyzeSceneLinear(adapted, ev100: nil, isMono: isMono)
        vfLock.withLock {
            let dt = min(0.5, max(0.02, vfLastUpdate > 0 ? now - vfLastUpdate : 0.35))
            vfLastUpdate = now
            let alpha = 1.0 - exp(-dt / 0.35)
            vfSmoothed.drEV = vfSmoothed.drEV + alpha * (measured.drEV - vfSmoothed.drEV)
            vfSmoothed.isNight = measured.isNight
            vfSmoothed.isExtremeBacklit = measured.isExtremeBacklit
            let af = Float(alpha)
            vfSmoothed.wb = vfSmoothed.wb + af * (measured.wb - vfSmoothed.wb)
            vfSmoothed.isMono = isMono
        }
    }

    static func currentViewfinderPrep(isMono: Bool) -> ScenePrep {
        vfLock.withLock {
            var p = vfSmoothed
            p.exposureEV = 0.0
            p.isMono = isMono
            if isMono { p.wb = SIMD3(1, 1, 1) }
            return p
        }
    }

    // MARK: - Pure-Metal V3 Execution Engine

    private struct PrepUniforms {
        var width: UInt32
        var height: UInt32
        var gain: Float
        var wbR: Float
        var wbG: Float
        var wbB: Float
        var warmth: Float
        var saturation: Float
        var contrast: Float
        var isVideo: Float
        var vn: Float
        var vm: Float
        var vt: Float
        var vs0: Float
        var vdesat: Float
        var isMono: Float
        var skyRecoveryEV: Float
        var skyTintR: Float
        var skyTintG: Float
        var skyTintB: Float
        var vignetteEV: Float
        var isNight: Float
        var uwDewarp: Float
        var maskSkyEV: Float
        var maskSubjectEV: Float
        var maskGroundEV: Float
        var focusX: Float
        var focusY: Float
        var hasSubjectMask: Float
        var pad0: Float
    }

    private struct MacroUniforms {
        var width: UInt32
        var height: UInt32
        var srcWidth: UInt32
        var srcHeight: UInt32
        var stride: Float
        var thresh: Float
        var halR: Float
        var halG: Float
        var halB: Float
        var isMono: Float
    }

    private struct FinalUniforms {
        var width: UInt32
        var height: UInt32
        var lutDim: Float
        var macroContrast: Float
        var microClarity: Float
        var halationStrength: Float
        var bloomStrength: Float
        var grainAmount: Float
        var isMono: Float
        var hasSpatial: Float
        var seed: UInt32
        var pad0: UInt32
    }

    private final class MetalState {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let ciContext: CIContext
        let psoPrep: MTLComputePipelineState
        let psoDown: MTLComputePipelineState
        let psoBlurH: MTLComputePipelineState
        let psoBlurV: MTLComputePipelineState
        let psoHal: MTLComputePipelineState
        let psoFinal: MTLComputePipelineState
        let dummyMask: MTLTexture

        private let lutLock = NSLock()
        private var lutTextures: [String: MTLTexture] = [:]

        init?() {
            guard let dev = MTLCreateSystemDefaultDevice(),
                  let q = dev.makeCommandQueue() else { return nil }
            self.device = dev
            self.queue = q
            self.ciContext = CIContext(mtlCommandQueue: q, options: [
                .workingColorSpace: Look.workingSpace,
                .cacheIntermediates: false,
            ])
            let dDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Unorm, width: 1, height: 1, mipmapped: false)
            dDesc.usage = [.shaderRead]
            dDesc.storageMode = .shared
            guard let dummy = dev.makeTexture(descriptor: dDesc) else { return nil }
            var zero: UInt8 = 0
            dummy.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &zero, bytesPerRow: 1)
            self.dummyMask = dummy

            do {
                let lib = try dev.makeLibrary(source: Self.metalSource, options: nil)
                func pso(_ name: String) throws -> MTLComputePipelineState {
                    guard let fn = lib.makeFunction(name: name) else {
                        throw NSError(domain: "CinemaEngine", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing \(name)"])
                    }
                    return try dev.makeComputePipelineState(function: fn)
                }
                self.psoPrep  = try pso("v3LinearPrep")
                self.psoDown  = try pso("v3Down2x")
                self.psoBlurH = try pso("v3BlurH")
                self.psoBlurV = try pso("v3BlurV")
                self.psoHal   = try pso("v3ExtractHalation")
                self.psoFinal = try pso("v3FinalComposite")
            } catch {
                logger.error("V3 Metal compile failed: \(error.localizedDescription, privacy: .public)")
                return nil
            }
        }

        func lutTexture(for profile: V2.Profile, dimension n: Int) -> MTLTexture? {
            let key = "v\(V2.version)-\(profile.rawValue)-\(n)"
            if let hit = lutLock.withLock({ lutTextures[key] }) { return hit }

            let data = V2.spectralCubeNSData(for: profile, dimension: n) as Data
            guard data.count == n * n * n * 4 * MemoryLayout<Float>.size else { return nil }

            let desc = MTLTextureDescriptor()
            desc.textureType = .type3D
            desc.pixelFormat = .rgba32Float
            desc.width = n; desc.height = n; desc.depth = n
            desc.usage = [.shaderRead]
            desc.storageMode = .shared
            guard let tex = device.makeTexture(descriptor: desc) else { return nil }

            data.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                tex.replace(
                    region: MTLRegionMake3D(0, 0, 0, n, n, n),
                    mipmapLevel: 0, slice: 0,
                    withBytes: base,
                    bytesPerRow: n * 16,
                    bytesPerImage: n * n * 16
                )
            }
            lutLock.withLock { lutTextures[key] = tex }
            return tex
        }

        private static let metalSource = """
        #include <metal_stdlib>
        using namespace metal;

        struct PrepUniforms {
            uint width;
            uint height;
            float gain;
            float wbR;
            float wbG;
            float wbB;
            float warmth;
            float saturation;
            float contrast;
            float isVideo;
            float vn;
            float vm;
            float vt;
            float vs0;
            float vdesat;
            float isMono;
            float skyRecoveryEV;
            float skyTintR;
            float skyTintG;
            float skyTintB;
            float vignetteEV;
            float isNight;
            float uwDewarp;
            float maskSkyEV;
            float maskSubjectEV;
            float maskGroundEV;
            float focusX;
            float focusY;
            float hasSubjectMask;
            float pad0;
        };

        struct MacroUniforms {
            uint width;
            uint height;
            uint srcWidth;
            uint srcHeight;
            float stride;
            float thresh;
            float halR;
            float halG;
            float halB;
            float isMono;
        };

        struct FinalUniforms {
            uint width;
            uint height;
            float lutDim;
            float macroContrast;
            float microClarity;
            float halationStrength;
            float bloomStrength;
            float grainAmount;
            float isMono;
            float hasSpatial;
            uint seed;
            uint pad0;
        };

        constant float3 kR20Luma = float3(0.2627002f, 0.6779981f, 0.0593017f);
        constant float3 kP3Luma  = float3(0.2289746f, 0.6917385f, 0.0792869f);
        constant float kGaussW[5] = { 0.227027f, 0.1945946f, 0.1216216f, 0.054054f, 0.016216f };

        // Stage 1 + Stage 2b: Input -> Scene-Linear Rec.2020 + UW Dewarp + Photometric Exposure + WB
        // + Automatic HDR Sky Recovery + Physical cos^4 Framing + Upstream Spatial Light Shaping Masks!
        kernel void v3LinearPrep(
            texture2d<float, access::sample> inTex      [[texture(0)]],
            texture2d<float, access::sample> subjMask   [[texture(1)]],
            texture2d<float, access::write>  r20Out     [[texture(2)]],
            texture2d<float, access::write>  logYOut    [[texture(3)]],
            constant PrepUniforms& u                    [[buffer(0)]],
            uint2 gid [[thread_position_in_grid]])
        {
            if (gid.x >= u.width || gid.y >= u.height) return;
            constexpr sampler linSamp(coord::normalized, address::clamp_to_edge, filter::linear);
            float2 uv = (float2(gid) + 0.5f) / float2(u.width, u.height);
            float2 sampleUV = uv;
            if (u.uwDewarp > 0.005f) {
                float2 p = uv * 2.0f - 1.0f;
                float aspect = float(u.width) / max(float(u.height), 1.0f);
                float2 pa = float2(p.x * aspect, p.y);
                float r2Norm = dot(pa, pa) / max(aspect * aspect + 1.0f, 1.0f);
                float k1 = -0.068f * u.uwDewarp;
                float k2 =  0.014f * u.uwDewarp;
                float radialScale = 1.0f + k1 * r2Norm + k2 * r2Norm * r2Norm;
                sampleUV = clamp((p * radialScale) * 0.5f + 0.5f, float2(0.0005f), float2(0.9995f));
            }
            float3 s = inTex.sample(linSamp, sampleUV).rgb;
            float3 r20;
            if (u.isVideo > 0.5f) {
                float3 p = max(float3(
                    dot(s, float3(0.8224621f, 0.1775380f, 0.0f)),
                    dot(s, float3(0.0331941f, 0.9668058f, 0.0f)),
                    dot(s, float3(0.0170827f, 0.0723974f, 0.9105199f))
                ), float3(0.0f));
                float yDisp = max(dot(p, kP3Luma), 1e-6f);
                float yc = min(yDisp, 0.992f);
                float f = min(0.5f * (yc + sqrt(yc * yc + 4.0f * yc * u.vt)), u.vm * 0.9995f);
                float q = pow(f / u.vm, 1.0f / u.vn);
                float yScene = u.vs0 * q / max(1.0f - q, 1e-5f);
                float3 pScene = p * (yScene / yDisp);
                float3 pDesat = float3(yScene) + u.vdesat * (pScene - float3(yScene));
                r20 = float3(
                    dot(pDesat, float3( 0.7538330f, 0.1985974f, 0.0475696f)),
                    dot(pDesat, float3( 0.0457438f, 0.9417772f, 0.0124789f)),
                    dot(pDesat, float3(-0.0012103f, 0.0176017f, 0.9836086f))
                );
            } else {
                r20 = float3(
                    dot(s, float3(0.6274039f, 0.3292830f, 0.0433131f)),
                    dot(s, float3(0.0690973f, 0.9195404f, 0.0113623f)),
                    dot(s, float3(0.0163914f, 0.0880133f, 0.8955953f))
                );
            }

            r20 = max(r20, float3(0.0f)) * u.gain * float3(u.wbR, u.wbG, u.wbB);

            // Physical medium-format cos^4(theta) optical framing
            float2 pN = uv * 2.0f - 1.0f;
            float r2 = dot(pN, pN) * 0.5f;
            r20 *= exp2(u.vignetteEV * (0.65f * r2 * r2 + 0.35f * r2));

            // Automatic Unclipped HDR Sky Atmosphere Recovery + Editable SKY Mask (upstream in scene-linear!)
            float y = max(dot(r20, kR20Luma), 1e-6f);
            float topW = 1.0f - smoothstep(0.14f, 0.62f, uv.y);
            float mx = max(r20.r, max(r20.g, r20.b));
            float mn = min(r20.r, min(r20.g, r20.b));
            float sat = mx > 1e-4f ? (mx - mn) / mx : 0.0f;
            float isSkyHue = 1.0f - smoothstep(0.28f, 0.55f, sat) * smoothstep(1.08f, 1.38f, r20.r / max(r20.b, 1e-4f));

            if (u.skyRecoveryEV > 0.01f && u.isNight < 0.5f && y > 0.72f) {
                float lumW = smoothstep(0.75f, 1.65f, y);
                float skyW = topW * lumW * isSkyHue;
                r20 *= exp2(-u.skyRecoveryEV * skyW);
                float paleW = skyW * (1.0f - smoothstep(0.06f, 0.22f, sat));
                r20 *= mix(float3(1.0f), float3(u.skyTintR, u.skyTintG, u.skyTintB), paleW);
            }
            if (abs(u.maskSkyEV) > 0.005f) {
                // User SKY Mask: smoothly targets bright upper sky region + adds cool cyan/cobalt density when darkened!
                float skyLumW = smoothstep(0.32f, 0.92f, y);
                float skyMaskW = (1.0f - smoothstep(0.18f, 0.68f, uv.y)) * skyLumW * isSkyHue;
                r20 *= exp2(u.maskSkyEV * skyMaskW);
                if (u.maskSkyEV < -0.02f && u.isMono < 0.5f) {
                    float coolAmt = clamp(-u.maskSkyEV / 1.4f, 0.0f, 1.0f) * skyMaskW;
                    r20 *= mix(float3(1.0f), float3(0.86f, 0.99f, 1.12f), coolAmt * 0.65f);
                }
            }

            // User SUBJECT Light Mask (Apple Vision Foreground Instance Mask, or focus-point radial spotlight!)
            if (abs(u.maskSubjectEV) > 0.005f) {
                float subjW;
                if (u.hasSubjectMask > 0.5f) {
                    subjW = clamp(subjMask.sample(linSamp, uv).r, 0.0f, 1.0f);
                } else {
                    float2 dF = (uv - float2(u.focusX, u.focusY)) * float2(1.0f, 0.82f);
                    subjW = exp(-dot(dF, dF) / (2.0f * 0.28f * 0.28f));
                }
                // Lifts subject while subtly burning background (-22%) for true Gustavo directional hierarchy!
                float subjDelta = u.maskSubjectEV * (subjW - 0.22f * (1.0f - subjW));
                r20 *= exp2(subjDelta);
            }

            // User GROUND / Edge Burn Mask (Bottom linear gradient + subtle outer edge burn)
            if (abs(u.maskGroundEV) > 0.005f) {
                float botW = smoothstep(0.46f, 0.96f, uv.y);
                float edgeW = smoothstep(0.38f, 1.05f, r2);
                float gndW = clamp(botW * 0.85f + edgeW * 0.35f, 0.0f, 1.0f);
                r20 *= exp2(u.maskGroundEV * gndW);
            }

            // User Global Warmth, Saturation, Contrast (cleanly upstream of the Look!)
            if (u.isMono < 0.5f && abs(u.warmth) > 1e-4f) {
                r20 *= float3(exp2(0.30f * u.warmth), 1.0f, exp2(-0.30f * u.warmth));
            }
            y = max(dot(r20, kR20Luma), 1e-6f);
            if (u.isMono < 0.5f && abs(u.saturation - 1.0f) > 1e-4f) {
                r20 = max(float3(y) + u.saturation * (r20 - float3(y)), float3(0.0f));
            }
            if (abs(u.contrast) > 1e-4f) {
                r20 *= pow(y / 0.18f, 2.2f * u.contrast);
                y = max(dot(r20, kR20Luma), 1e-6f);
            }

            // Soft skin-tone guard for halo-free micro-clarity
            float skin = 0.0f;
            if (u.isMono < 0.5f) {
                float rg = r20.r / max(r20.g, 1e-5f);
                float gb = r20.g / max(r20.b, 1e-5f);
                skin = exp(-pow((rg - 1.32f) / 0.28f, 2.0f)) * exp(-pow((gb - 1.28f) / 0.34f, 2.0f))
                     * smoothstep(0.03f, 0.10f, y) * (1.0f - smoothstep(0.75f, 1.45f, y));
            }

            r20Out.write(float4(r20, clamp(skin, 0.0f, 1.0f)), gid);
            logYOut.write(float4(clamp(log2(max(y, 1e-5f) / 0.18f), -7.0f, 7.0f), 0, 0, 1), gid);
        }

        kernel void v3Down2x(
            texture2d<float, access::sample> src [[texture(0)]],
            texture2d<float, access::write>  dst [[texture(1)]],
            constant MacroUniforms& u            [[buffer(0)]],
            uint2 gid [[thread_position_in_grid]])
        {
            if (gid.x >= u.width || gid.y >= u.height) return;
            constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
            float2 inv = 1.0f / float2(u.srcWidth, u.srcHeight);
            float2 uv = (float2(gid) + 0.5f) / float2(u.width, u.height);
            float4 v = 0.25f * (
                src.sample(s, uv + float2(-0.5f, -0.5f) * inv) +
                src.sample(s, uv + float2( 0.5f, -0.5f) * inv) +
                src.sample(s, uv + float2(-0.5f,  0.5f) * inv) +
                src.sample(s, uv + float2( 0.5f,  0.5f) * inv)
            );
            dst.write(v, gid);
        }

        kernel void v3BlurH(
            texture2d<float, access::sample> src [[texture(0)]],
            texture2d<float, access::write>  dst [[texture(1)]],
            constant MacroUniforms& u            [[buffer(0)]],
            uint2 gid [[thread_position_in_grid]])
        {
            if (gid.x >= u.width || gid.y >= u.height) return;
            constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
            float2 inv = 1.0f / float2(u.width, u.height);
            float2 uv = (float2(gid) + 0.5f) * inv;
            float4 acc = src.sample(s, uv) * kGaussW[0];
            for (int k = 1; k <= 4; ++k) {
                float2 off = float2(float(k) * u.stride * inv.x, 0.0f);
                acc += (src.sample(s, uv + off) + src.sample(s, uv - off)) * kGaussW[k];
            }
            dst.write(acc, gid);
        }

        kernel void v3BlurV(
            texture2d<float, access::sample> src [[texture(0)]],
            texture2d<float, access::write>  dst [[texture(1)]],
            constant MacroUniforms& u            [[buffer(0)]],
            uint2 gid [[thread_position_in_grid]])
        {
            if (gid.x >= u.width || gid.y >= u.height) return;
            constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
            float2 inv = 1.0f / float2(u.width, u.height);
            float2 uv = (float2(gid) + 0.5f) * inv;
            float4 acc = src.sample(s, uv) * kGaussW[0];
            for (int k = 1; k <= 4; ++k) {
                float2 off = float2(0.0f, float(k) * u.stride * inv.y);
                acc += (src.sample(s, uv + off) + src.sample(s, uv - off)) * kGaussW[k];
            }
            dst.write(acc, gid);
        }

        // Stage 3: Radiance-gated spectral red-layer halation + color-preserving glass bloom
        kernel void v3ExtractHalation(
            texture2d<float, access::sample> r20Tex [[texture(0)]],
            texture2d<float, access::write>  halOut [[texture(1)]],
            texture2d<float, access::write>  blmOut [[texture(2)]],
            constant MacroUniforms& u               [[buffer(0)]],
            uint2 gid [[thread_position_in_grid]])
        {
            if (gid.x >= u.width || gid.y >= u.height) return;
            constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
            float2 uv = (float2(gid) + 0.5f) / float2(u.width, u.height);
            float3 c = max(r20Tex.sample(s, uv).rgb, float3(0.0f));
            float y = dot(c, kR20Luma);
            float peak = max(y, max(c.r, max(c.g, c.b)) * 0.80f);

            float exH = max(peak - u.thresh, 0.0f);
            float energyH = exH / (1.0f + 0.12f * exH);
            float3 hal = energyH * float3(u.halR, u.halG, u.halB);

            float exB = max(y - 1.15f, 0.0f);
            float energyB = exB / (1.0f + 0.18f * exB);
            float3 blm = (y > 1e-4f) ? (c * (energyB / y)) : float3(0.0f);
            if (u.isMono > 0.5f) {
                blm = float3(dot(blm, kR20Luma));
                hal = float3(0.0f);
            }
            halOut.write(float4(hal, 1.0f), gid);
            blmOut.write(float4(blm, 1.0f), gid);
        }

        inline float3 sampleTetraLUT(texture3d<float, access::read> lut, float3 coord, float dim) {
            float maxIdx = dim - 1.0f;
            float3 scaled = clamp(coord, 0.0f, 1.0f) * maxIdx;
            uint3 p0 = uint3(min(floor(scaled), float3(maxIdx - 1.0f)));
            uint3 p1 = p0 + uint3(1u);
            float3 f = scaled - float3(p0);
            float3 c000 = lut.read(uint3(p0.x, p0.y, p0.z)).rgb;
            float3 c111 = lut.read(uint3(p1.x, p1.y, p1.z)).rgb;
            if (f.x >= f.y) {
                if (f.y >= f.z) {
                    float3 c100 = lut.read(uint3(p1.x, p0.y, p0.z)).rgb;
                    float3 c110 = lut.read(uint3(p1.x, p1.y, p0.z)).rgb;
                    return (1.0f - f.x) * c000 + (f.x - f.y) * c100 + (f.y - f.z) * c110 + f.z * c111;
                } else if (f.x >= f.z) {
                    float3 c100 = lut.read(uint3(p1.x, p0.y, p0.z)).rgb;
                    float3 c101 = lut.read(uint3(p1.x, p0.y, p1.z)).rgb;
                    return (1.0f - f.x) * c000 + (f.x - f.z) * c100 + (f.z - f.y) * c101 + f.y * c111;
                } else {
                    float3 c001 = lut.read(uint3(p0.x, p0.y, p1.z)).rgb;
                    float3 c101 = lut.read(uint3(p1.x, p0.y, p1.z)).rgb;
                    return (1.0f - f.z) * c000 + (f.z - f.x) * c001 + (f.x - f.y) * c101 + f.y * c111;
                }
            } else {
                if (f.z >= f.y) {
                    float3 c001 = lut.read(uint3(p0.x, p0.y, p1.z)).rgb;
                    float3 c011 = lut.read(uint3(p0.x, p1.y, p1.z)).rgb;
                    return (1.0f - f.z) * c000 + (f.z - f.y) * c001 + (f.y - f.x) * c011 + f.x * c111;
                } else if (f.z >= f.x) {
                    float3 c010 = lut.read(uint3(p0.x, p1.y, p0.z)).rgb;
                    float3 c011 = lut.read(uint3(p0.x, p1.y, p1.z)).rgb;
                    return (1.0f - f.y) * c000 + (f.y - f.z) * c010 + (f.z - f.x) * c011 + f.x * c111;
                } else {
                    float3 c010 = lut.read(uint3(p0.x, p1.y, p0.z)).rgb;
                    float3 c110 = lut.read(uint3(p1.x, p1.y, p0.z)).rgb;
                    return (1.0f - f.y) * c000 + (f.y - f.x) * c010 + (f.x - f.z) * c110 + f.z * c111;
                }
            }
        }

        inline float hash21(float2 p, uint seed) {
            uint2 q = uint2(p) + uint2(seed * 1664525u, seed * 1013904223u);
            uint n = q.x * 374761393u + q.y * 668265263u;
            n = (n ^ (n >> 13u)) * 1274126177u;
            return float(n ^ (n >> 16u)) * (1.0f / 4294967296.0f);
        }

        inline float smoothGrain(float2 coord, uint seed) {
            float2 i = floor(coord);
            float2 f = fract(coord);
            float2 u = f * f * (3.0f - 2.0f * f);
            float a = hash21(i, seed);
            float b = hash21(i + float2(1, 0), seed);
            float c = hash21(i + float2(0, 1), seed);
            float d = hash21(i + float2(1, 1), seed);
            float n1 = mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
            float n2 = hash21(floor(coord * 0.5f) + float2(71.0f, 37.0f), seed ^ 0x9e3779b9u);
            return (n1 + 0.55f * n2) / 1.55f - 0.5f;
        }

        // Stage 2a + Stage 3 + Stage 4/5 (65^3 Tetrahedral LUT) + Stage 6 (Clarity + Organic Grain)
        kernel void v3FinalComposite(
            texture2d<float, access::read>   r20Tex    [[texture(0)]],
            texture2d<float, access::sample> logFine   [[texture(1)]],
            texture2d<float, access::sample> logMacro  [[texture(2)]],
            texture2d<float, access::sample> halTight  [[texture(3)]],
            texture2d<float, access::sample> halWide   [[texture(4)]],
            texture2d<float, access::sample> bloomTex  [[texture(5)]],
            texture3d<float, access::read>   lutTex    [[texture(6)]],
            texture2d<float, access::write>  outTex    [[texture(7)]],
            constant FinalUniforms& u                  [[buffer(0)]],
            uint2 gid [[thread_position_in_grid]])
        {
            if (gid.x >= u.width || gid.y >= u.height) return;
            constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
            float2 uv = (float2(gid) + 0.5f) / float2(u.width, u.height);

            float4 px = r20Tex.read(gid);
            float3 r20 = max(px.rgb, float3(0.0f));
            float skinMask = px.a;

            if (u.hasSpatial > 0.5f) {
                float y = max(dot(r20, kR20Luma), 1e-6f);
                float logY = clamp(log2(y / 0.18f), -7.0f, 7.0f);
                float gMacro = logMacro.sample(s, uv).r;
                float gFine  = logFine.sample(s, uv).r;

                // Full-scale macro illumination hierarchy sculpting (zero halos!)
                float macroDiff = clamp(gFine - gMacro, -2.5f, 2.5f);
                float macroEnv = smoothstep(-4.2f, -1.6f, logY) * (1.0f - smoothstep(2.0f, 4.0f, logY));
                float macroDeltaEV = u.macroContrast * macroEnv * tanh(macroDiff / 1.4f) * 1.25f;

                // Halo-free medium-format micro-clarity (skin-protected)
                float detail = clamp(logY - gFine, -1.4f, 1.4f);
                float edgeStop = exp(-(detail * detail) / (2.0f * 0.42f * 0.42f));
                float clarEnv = smoothstep(-3.2f, -1.2f, logY) * (1.0f - smoothstep(1.8f, 3.4f, logY));
                float skinGuard = mix(1.0f, 0.32f, skinMask);
                float clarDeltaEV = u.microClarity * clarEnv * edgeStop * skinGuard * detail;

                r20 *= exp2(clamp(macroDeltaEV + clarDeltaEV, -1.6f, 1.6f));
            }

            if (u.halationStrength > 1e-4f) {
                float3 hT = max(halTight.sample(s, uv).rgb, float3(0.0f));
                float3 hW = max(halWide.sample(s, uv).rgb, float3(0.0f));
                r20 += u.halationStrength * (0.65f * hT + 0.58f * hW);
            }
            if (u.bloomStrength > 1e-4f) {
                float3 bG = max(bloomTex.sample(s, uv).rgb, float3(0.0f));
                r20 += u.bloomStrength * bG;
            }

            // Stage 4 & 5: Exact 6-Tetrahedron LUT -> Display P3 sRGB [0, 1]
            float3 sh = clamp((log2(max(r20, float3(1e-7f)) / 0.18f) + 10.0f) / 17.0f, 0.0f, 1.0f);
            float3 p3Enc = clamp(sampleTetraLUT(lutTex, sh, u.lutDim), 0.0f, 1.0f);

            // Stage 6: Resolution-Normalized Signal-Dependent Organic Silver-Halide Grain
            if (u.grainAmount > 1e-4f) {
                float grainScale = 1400.0f / max(float(max(u.width, u.height)), 1.0f);
                float2 gCoord = float2(gid) * grainScale;
                float gL = smoothGrain(gCoord, u.seed);
                float lumaP = dot(p3Enc, kP3Luma);
                float bell = pow(clamp(4.0f * lumaP * (1.0f - lumaP), 0.0f, 1.0f), 0.72f);
                if (u.isMono > 0.5f) {
                    p3Enc = clamp(p3Enc + float3(gL * u.grainAmount * bell * 2.2f), 0.0f, 1.0f);
                } else {
                    float gC = smoothGrain(gCoord * 0.65f + float2(19.3f, 41.7f), u.seed ^ 0x517cc1b7u);
                    float3 gRGB = float3(gL + 0.18f * gC, gL - 0.12f * gC, gL + 0.16f * gC);
                    p3Enc = clamp(p3Enc + gRGB * (u.grainAmount * bell * 2.1f), 0.0f, 1.0f);
                }
            }

            // Decode Display P3 sRGB -> Display P3 Linear -> Extended Linear sRGB working space
            float3 p3Lin = mix(
                p3Enc / 12.92f,
                pow((p3Enc + 0.055f) / 1.055f, float3(2.4f)),
                step(float3(0.04045f), p3Enc)
            );
            float3 outSRGB = float3(
                dot(p3Lin, float3( 1.2249402f, -0.2249402f,  0.0000000f)),
                dot(p3Lin, float3(-0.0420570f,  1.0420570f,  0.0000000f)),
                dot(p3Lin, float3(-0.0196376f, -0.0786360f,  1.0982736f))
            );
            outTex.write(float4(outSRGB, 1.0f), gid);
        }
        """
    }

    private static let metalState: MetalState? = MetalState()

    private static func makeTex(_ device: MTLDevice, w: Int, h: Int, fmt: MTLPixelFormat,
                                usage: MTLTextureUsage = [.shaderRead, .shaderWrite],
                                storage: MTLStorageMode = .private) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: max(1, w), height: max(1, h), mipmapped: false)
        d.usage = usage
        d.storageMode = storage
        return device.makeTexture(descriptor: d)
    }

    private static func dispatch2D(_ cb: MTLCommandBuffer, _ pso: MTLComputePipelineState,
                                   w: Int, h: Int, bind: (MTLComputeCommandEncoder) -> Void) {
        guard let enc = cb.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pso)
        bind(enc)
        let tgW = min(16, pso.threadExecutionWidth)
        let tgH = min(16, max(1, pso.maxTotalThreadsPerThreadgroup / tgW))
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: tgW, height: tgH, depth: 1))
        enc.endEncoding()
    }

    /// Executes the complete pure-Metal V3 6-Stage Engine in one GPU command buffer.
    static func render(
        profile: V2.Profile,
        image: CIImage,
        prep: ScenePrep,
        masks: LightMasks = .identity,
        exposure: Double,
        warmth: Double,
        saturation: Double,
        contrast: Double,
        grainSeed: UInt32 = 20261205,
        video: Bool = false,
        fast: Bool = false
    ) -> CIImage? {
        guard let mtl = metalState else { return nil }
        let ext = image.extent.integral
        let w = Int(ext.width), h = Int(ext.height)
        guard w >= 4, h >= 4 else { return nil }

        let spec = V2.spec(for: profile)
        let lutDim = (video || fast) ? V2.previewDimension : V2.dimension
        guard let lutTex = mtl.lutTexture(for: profile, dimension: lutDim) else { return nil }

        return autoreleasepool {
            let workingSpace = Look.workingSpace
            guard let inTex  = makeTex(mtl.device, w: w, h: h, fmt: .rgba16Float, usage: [.shaderRead, .shaderWrite, .renderTarget]),
                  let r20Tex = makeTex(mtl.device, w: w, h: h, fmt: .rgba16Float),
                  let logY0  = makeTex(mtl.device, w: w, h: h, fmt: .r16Float),
                  let outTex = makeTex(mtl.device, w: w, h: h, fmt: .rgba16Float, storage: .shared) else { return nil }

            // Render CoreImage source into inTex on the SAME MTLCommandQueue via CIRenderDestination
            // (and wait on stills) so multi-pass CIRAWFilter tiles ALWAYS complete before Metal compute!
            let originImg = image
                .transformed(by: CGAffineTransform(translationX: -ext.minX, y: -ext.minY))
                .transformed(by: CGAffineTransform(scaleX: 1, y: -1))
                .transformed(by: CGAffineTransform(translationX: 0, y: CGFloat(h)))
            let inDest = CIRenderDestination(mtlTexture: inTex, commandBuffer: nil)
            inDest.colorSpace = workingSpace
            inDest.isFlipped = false
            guard let inTask = try? mtl.ciContext.startTask(
                toRender: originImg,
                from: CGRect(x: 0, y: 0, width: w, height: h),
                to: inDest,
                at: .zero
            ) else { return nil }
            if !video {
                _ = try? inTask.waitUntilCompleted()
            }

            // Optional Vision foreground subject mask texture (rendered at bounded <= 384px for <0.3ms GPU upload!)
            var subjTex: MTLTexture = mtl.dummyMask
            var hasSubjMask: Float = 0.0
            if abs(masks.subjectEV) > 0.005, let mImg = masks.subjectMaskImage {
                let mExt = mImg.extent.integral
                let mw = min(384, max(16, Int(mExt.width)))
                let mh = min(384, max(16, Int(mExt.height)))
                if let mTex = makeTex(mtl.device, w: mw, h: mh, fmt: .rgba8Unorm, usage: [.shaderRead, .shaderWrite, .renderTarget]) {
                    let sx = CGFloat(mw) / max(mExt.width, 1), sy = CGFloat(mh) / max(mExt.height, 1)
                    let mFitted = mImg
                        .transformed(by: CGAffineTransform(translationX: -mExt.minX, y: -mExt.minY))
                        .transformed(by: CGAffineTransform(scaleX: sx, y: -sy))
                        .transformed(by: CGAffineTransform(translationX: 0, y: CGFloat(mh)))
                    let mDest = CIRenderDestination(mtlTexture: mTex, commandBuffer: nil)
                    mDest.colorSpace = CGColorSpaceCreateDeviceRGB()
                    mDest.isFlipped = false
                    if let mTask = try? mtl.ciContext.startTask(
                        toRender: mFitted,
                        from: CGRect(x: 0, y: 0, width: mw, height: mh),
                        to: mDest,
                        at: .zero
                    ) {
                        if !video { _ = try? mTask.waitUntilCompleted() }
                        subjTex = mTex
                        hasSubjMask = 1.0
                    }
                }
            }

            guard let cb = mtl.queue.makeCommandBuffer() else { return nil }

            // Stage 1 + 2b: Linear Prep + UW Dewarp + HDR Sky Recovery + Upstream Spatial Masks
            let uwDewarp = Float(min(1.0, max(0.0, (23.5 - Double(prep.focal35mm)) / 8.5)))
            let totalEV = (video ? 0.0 : prep.exposureEV) + exposure
            var pu = PrepUniforms(
                width: UInt32(w), height: UInt32(h),
                gain: Float(exp2(totalEV)),
                wbR: prep.wb.x, wbG: prep.wb.y, wbB: prep.wb.z,
                warmth: Float(profile.isMono ? 0.0 : warmth),
                saturation: Float(profile.isMono ? 1.0 : saturation),
                contrast: Float(contrast),
                isVideo: video ? 1.0 : 0.0,
                vn: Float(V2.previewNValue), vm: Float(V2.previewMValue),
                vt: Float(V2.previewTValue), vs0: Float(V2.previewS0Value), vdesat: Float(V2.previewDesatValue),
                isMono: profile.isMono ? 1.0 : 0.0,
                skyRecoveryEV: Float(spec.skyRecoveryEV),
                skyTintR: spec.skyCoolTint.x, skyTintG: spec.skyCoolTint.y, skyTintB: spec.skyCoolTint.z,
                vignetteEV: spec.vignetteEV,
                isNight: prep.isNight ? 1.0 : 0.0,
                uwDewarp: uwDewarp,
                maskSkyEV: masks.skyEV,
                maskSubjectEV: masks.subjectEV,
                maskGroundEV: masks.groundEV,
                focusX: masks.focusX,
                focusY: masks.focusY,
                hasSubjectMask: hasSubjMask,
                pad0: 0
            )
            dispatch2D(cb, mtl.psoPrep, w: w, h: h) { enc in
                enc.setTexture(inTex, index: 0)
                enc.setTexture(subjTex, index: 1)
                enc.setTexture(r20Tex, index: 2)
                enc.setTexture(logY0, index: 3)
                enc.setBytes(&pu, length: MemoryLayout<PrepUniforms>.size, index: 0)
            }

            let doSpatial = !fast && min(w, h) >= 64
            var fineLogTex: MTLTexture = logY0
            var macroLogTex: MTLTexture = logY0
            var halTightTex: MTLTexture = r20Tex
            var halWideTex: MTLTexture = r20Tex
            var bloomTex: MTLTexture = r20Tex

            func down(_ s: MTLTexture, _ d: MTLTexture) {
                var mu = MacroUniforms(width: UInt32(d.width), height: UInt32(d.height), srcWidth: UInt32(s.width), srcHeight: UInt32(s.height),
                                       stride: 1, thresh: 0, halR: 0, halG: 0, halB: 0, isMono: 0)
                dispatch2D(cb, mtl.psoDown, w: d.width, h: d.height) { enc in
                    enc.setTexture(s, index: 0); enc.setTexture(d, index: 1)
                    enc.setBytes(&mu, length: MemoryLayout<MacroUniforms>.size, index: 0)
                }
            }
            func blur(_ s: MTLTexture, _ tmp: MTLTexture, _ d: MTLTexture, stride: Float) {
                var mu = MacroUniforms(width: UInt32(d.width), height: UInt32(d.height), srcWidth: UInt32(s.width), srcHeight: UInt32(s.height),
                                       stride: stride, thresh: 0, halR: 0, halG: 0, halB: 0, isMono: 0)
                dispatch2D(cb, mtl.psoBlurH, w: d.width, h: d.height) { enc in
                    enc.setTexture(s, index: 0); enc.setTexture(tmp, index: 1)
                    enc.setBytes(&mu, length: MemoryLayout<MacroUniforms>.size, index: 0)
                }
                dispatch2D(cb, mtl.psoBlurV, w: d.width, h: d.height) { enc in
                    enc.setTexture(tmp, index: 0); enc.setTexture(d, index: 1)
                    enc.setBytes(&mu, length: MemoryLayout<MacroUniforms>.size, index: 0)
                }
            }

            // Stage 2a: Full-Scale Macro Log-Luminance Field (down to 1/32 on stills, 1/16 on 60fps viewfinder!)
            if doSpatial {
                let w1 = max(8, w / 2),  h1 = max(8, h / 2)
                let w2 = max(8, w1 / 2), h2 = max(8, h1 / 2)
                let w3 = max(8, w2 / 2), h3 = max(8, h2 / 2)
                let w4 = max(4, w3 / 2), h4 = max(4, h3 / 2)
                let w5 = max(4, w4 / 2), h5 = max(4, h4 / 2)
                if let l1 = makeTex(mtl.device, w: w1, h: h1, fmt: .r16Float),
                   let l2 = makeTex(mtl.device, w: w2, h: h2, fmt: .r16Float),
                   let l2Tmp = makeTex(mtl.device, w: w2, h: h2, fmt: .r16Float),
                   let l2Fine = makeTex(mtl.device, w: w2, h: h2, fmt: .r16Float),
                   let l3 = makeTex(mtl.device, w: w3, h: h3, fmt: .r16Float),
                   let l4 = makeTex(mtl.device, w: w4, h: h4, fmt: .r16Float),
                   let l5 = makeTex(mtl.device, w: w5, h: h5, fmt: .r16Float),
                   let l5Tmp = makeTex(mtl.device, w: w5, h: h5, fmt: .r16Float),
                   let l5Macro = makeTex(mtl.device, w: w5, h: h5, fmt: .r16Float) {
                    down(logY0, l1); down(l1, l2); down(l2, l3); down(l3, l4); down(l4, l5)
                    blur(l2, l2Tmp, l2Fine, stride: 1.4)
                    blur(l5, l5Tmp, l5Macro, stride: 1.6)
                    fineLogTex = l2Fine
                    macroLogTex = l5Macro
                }
            }

            // Stage 3: Dual-Scale Scene-Linear Red-Layer Halation + Glass Bloom
            let halStr: Float = doSpatial ? (spec.halationStrength * (prep.isNight ? 1.55 : 0.78)) : 0.0
            let blmStr: Float = doSpatial ? (spec.bloomStrength * (prep.isNight ? 1.50 : 1.0)) : 0.0
            if halStr > 1e-4 || blmStr > 1e-4 {
                let cap = video ? 256 : 400
                let hw = max(16, min(cap, w / 4)), hh = max(16, min(cap, h / 4))
                if let halRaw = makeTex(mtl.device, w: hw, h: hh, fmt: .rgba16Float),
                   let halTmp = makeTex(mtl.device, w: hw, h: hh, fmt: .rgba16Float),
                   let halT   = makeTex(mtl.device, w: hw, h: hh, fmt: .rgba16Float),
                   let halW   = makeTex(mtl.device, w: hw, h: hh, fmt: .rgba16Float),
                   let blmRaw = makeTex(mtl.device, w: hw, h: hh, fmt: .rgba16Float),
                   let blmTmp = makeTex(mtl.device, w: hw, h: hh, fmt: .rgba16Float),
                   let blmF   = makeTex(mtl.device, w: hw, h: hh, fmt: .rgba16Float) {
                    var hu = MacroUniforms(
                        width: UInt32(hw), height: UInt32(hh), srcWidth: UInt32(w), srcHeight: UInt32(h),
                        stride: 1, thresh: spec.halationThresh,
                        halR: spec.halationColor.x, halG: spec.halationColor.y, halB: spec.halationColor.z,
                        isMono: profile.isMono ? 1.0 : 0.0
                    )
                    dispatch2D(cb, mtl.psoHal, w: hw, h: hh) { enc in
                        enc.setTexture(r20Tex, index: 0)
                        enc.setTexture(halRaw, index: 1)
                        enc.setTexture(blmRaw, index: 2)
                        enc.setBytes(&hu, length: MemoryLayout<MacroUniforms>.size, index: 0)
                    }
                    let shortSide = Float(min(hw, hh))
                    if halStr > 1e-4 {
                        blur(halRaw, halTmp, halT, stride: max(1.0, shortSide * 0.008))
                        blur(halT, halTmp, halW, stride: max(2.2, shortSide * 0.032))
                        halTightTex = halT
                        halWideTex = halW
                    }
                    if blmStr > 1e-4 {
                        blur(blmRaw, blmTmp, blmF, stride: max(1.6, shortSide * 0.022))
                        bloomTex = blmF
                    }
                }
            }

            // Adaptive Macro Contrast Sculpture
            let macroContrast: Float
            if prep.isNight {
                macroContrast = 0.06
            } else if prep.isExtremeBacklit {
                macroContrast = -0.22
            } else if prep.drEV < 7.2 {
                let t = Float(min(1.0, (7.2 - prep.drEV) / 2.6))
                macroContrast = spec.macroContrastBoost * (0.45 + 0.55 * t)
            } else {
                macroContrast = spec.macroContrastBoost * 0.35
            }

            let grainAmt: Float = (fast || video) ? (video ? spec.grainAmount * 0.65 : 0.0)
                : (spec.grainAmount * (prep.isNight ? 1.25 : 1.0))

            var fu = FinalUniforms(
                width: UInt32(w), height: UInt32(h),
                lutDim: Float(lutDim),
                macroContrast: macroContrast,
                microClarity: spec.microClarity,
                halationStrength: halStr,
                bloomStrength: blmStr,
                grainAmount: grainAmt,
                isMono: profile.isMono ? 1.0 : 0.0,
                hasSpatial: doSpatial ? 1.0 : 0.0,
                seed: grainSeed,
                pad0: 0
            )
            dispatch2D(cb, mtl.psoFinal, w: w, h: h) { enc in
                enc.setTexture(r20Tex, index: 0)
                enc.setTexture(fineLogTex, index: 1)
                enc.setTexture(macroLogTex, index: 2)
                enc.setTexture(halTightTex, index: 3)
                enc.setTexture(halWideTex, index: 4)
                enc.setTexture(bloomTex, index: 5)
                enc.setTexture(lutTex, index: 6)
                enc.setTexture(outTex, index: 7)
                enc.setBytes(&fu, length: MemoryLayout<FinalUniforms>.size, index: 0)
            }

            cb.commit()
            cb.waitUntilCompleted()
            guard cb.status == .completed else { return nil }

            guard let ciOut = CIImage(mtlTexture: outTex, options: [.colorSpace: workingSpace])?
                .transformed(by: CGAffineTransform(scaleX: 1, y: -1))
                .transformed(by: CGAffineTransform(translationX: 0, y: CGFloat(h))) else { return nil }
            if video {
                return ciOut
                    .transformed(by: CGAffineTransform(translationX: ext.minX, y: ext.minY))
                    .settingProperties(image.properties)
            }
            guard let cg = mtl.ciContext.createCGImage(ciOut, from: CGRect(x: 0, y: 0, width: w, height: h),
                                                       format: .RGBAh, colorSpace: workingSpace) else { return nil }
            return CIImage(cgImage: cg)
                .transformed(by: CGAffineTransform(translationX: ext.minX, y: ext.minY))
                .settingProperties(image.properties)
        }
    }
}
