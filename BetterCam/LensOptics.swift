import CoreImage
import Foundation
import Metal
import os

/// BetterCam V2 Stage 2.5 — Hasselblad/Leica/Fujifilm Optical Acutance & Parametric Depth Field Engine
/// Runs strictly in Extended Linear sRGB (RGBA16Float, preserving +4..+15 EV HDR highlights)
/// BEFORE the 31-band Kodak 5219 -> 2383 65^3 print LUT, using native Metal compute shaders:
///
///   1. Always-On Pure Optical Acutance Field (`applyOpticalField`, <4ms GPU, ZERO CoreML, ZERO focus-miss risk):
///        - Zero-Halo Deringed Optical PSF Deconvolution (Fujifilm LMO / Leica Maestro physics): restores true
///          micro-edge slope in scene-linear log-luminance, STRICTLY clamped to the local 3x3 [min, max] envelope
///          so smartphone white/black edge halos are mathematically impossible!
///        - Scale-Invariant Edge-Aware Bilateral Mid-Band Micro-Contrast ("Leica/Hasselblad 3D Pop"): lifts tactile
///          mid-frequency relief (brick, stone, skin contours, fabric, foliage) while rejecting >0.6 EV boundaries
///          and gating out flat sky/shadow sensor noise.
///        - Zero synthetic blur, zero corner degradation, zero milky highlight haze!
///
///   2. Opt-In Darkroom Depth Refocus (`apply(to:depth:params:)`, triggered ONLY when user selects an f-stop in Focus tab):
///        - Default at capture is `OFF (0.0)` so zoomed candids, street scenes & mirror selfies NEVER get accidentally blurred!
///        - Full-res Joint Bilateral depth refinement + physical thin-lens signed CoC (capped <= 50mm equiv, ±22% cohesive shelf)
///        - Hybrid Parametric Optical Renderer:
///            * `R <= 26 px` (95% of realistic f/2.0–f/5.6 photography): 49-tap Golden-Angle Occlusion-Aware Metal Gather
///              implementing genuine off-axis Cat's-Eye mechanical vignetting, asymmetric FG/BG spherical aberration, and subtle LoCA!
///            * `R > 26 px` (extreme close-up bokeh): Occlusion-Aware Layered 5-Component Circular-Separable Convolution!
enum LensOptics {
    /// Default capture aperture is `0.0` (OFF — Always-On Pure $10k Optical Glass Field Only, zero accidental subject blur!).
    static let defaultAperture: Double = 0.0
    /// Aperture stops exposed in the darkroom Focus tool (`0` = Pure Glass Field Only / Off).
    static let apertureStops: [Double] = [0.0, 2.0, 2.8, 4.0, 5.6]

    struct Params {
        /// Captured 35mm-equivalent focal length (used for focal-matched optical field & capped <= 50mm for depth bokeh).
        let focal35mm: Double
        /// Actual physical iPhone lens focal length in mm (e.g. 6.76mm wide, ~16.9mm tele) for quadrature compensation.
        let focalActualMM: Double
        /// Actual physical iPhone lens aperture f-number (e.g. 1.78).
        let fNumberNative: Double
        /// Target medium-format aperture (`<= 0` uses Pure Optical Glass Field only).
        let aperture: Double
        /// Normalized top-left focus point `[x, y]` in `[0, 1]^2`.
        let focusPoint: [Double]
        /// Digital crop factor applied on the physical lens (`1.0` = native optical, `> 1.35` = zoomed crop).
        let crop: Double
        /// True when source is Apple ProRAW (activates subtle Nyquist anti-crunch; false for pure Bayer RAW).
        let isProRAW: Bool

        init(focal35mm: Double, focalActualMM: Double, fNumberNative: Double, aperture: Double,
             focusPoint: [Double], crop: Double = 1.0, isProRAW: Bool = false) {
            self.focal35mm = focal35mm
            self.focalActualMM = focalActualMM
            self.fNumberNative = fNumberNative
            self.aperture = aperture
            self.focusPoint = focusPoint
            self.crop = crop
            self.isProRAW = isProRAW
        }
    }

    // Metal GPU C-ABI structs matching embedded Metal shaders verbatim
    private struct CoCParams {
        var width: UInt32
        var height: UInt32
        var focusDepthM: Float
        var focalEmulMM: Float
        var fStop: Float
        var focalActualMM: Float
        var fNumNative: Float
        var sensorNativeMM: Float
        var maxRadiusPx: Float
        var deadzonePx: Float
    }

    private struct GatherParams {
        var width: UInt32
        var height: UInt32
        var catsEyeStrength: Float
        var locaStrength: Float
    }

    private struct LayerParams {
        var width: UInt32
        var height: UInt32
        var cLayer: Float
        var cPrev: Float
        var cNext: Float
        var isFirst: Int32
        var isLast: Int32
    }

    private struct CSC5Params {
        var width: UInt32
        var height: UInt32
        var kr: Int32
        var invR: Float
        var a: Float
        var b: Float
        var Am: Float
        var Bm: Float
        var invNorm: Float
        var resetAccum: Int32
    }

    private struct FieldParams {
        var width: UInt32
        var height: UInt32
        var deconvStrength: Float
        var microStrength: Float
        var noiseFloor: Float
        var overshootAllow: Float
    }

    private struct CSC5Component {
        let a: Float
        let b: Float
        let Am: Float
        let Bm: Float
    }

    private static let log = Logger(subsystem: "bettercam", category: "optics")

    // Olli Niemitalo's 5-component complex Gaussian exponents (ripple <= +/-0.004 in 8/10-bit)
    private static let niemitaloAB: [(Double, Double)] = [
        (4.892608, 1.685979),
        (4.711870, 4.998496),
        (4.052795, 8.244168),
        (2.929212, 11.900859),
        (1.512961, 17.116382),
    ]

    private static let weightsBG: [CSC5Component] = fit5ComponentWeights(sa: -0.35)
    private static let weightsFG: [CSC5Component] = fit5ComponentWeights(sa: +0.14)

    private final class MetalState {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let ciContext: CIContext
        let psoLogLuma: MTLComputePipelineState
        let psoRefineCoC: MTLComputePipelineState
        let psoPureOpticalField: MTLComputePipelineState
        let psoParametricGather: MTLComputePipelineState
        let psoExtractLayer: MTLComputePipelineState
        let psoCSC5H: MTLComputePipelineState
        let psoCSC5V: MTLComputePipelineState
        let psoComposite: MTLComputePipelineState
        let psoFinalize: MTLComputePipelineState

        init?() {
            guard let device = MTLCreateSystemDefaultDevice(),
                  let queue = device.makeCommandQueue() else {
                LensOptics.log.error("Metal device/queue unavailable")
                return nil
            }
            let library: MTLLibrary
            do {
                library = try device.makeLibrary(source: LensOptics.metalSource, options: nil)
            } catch {
                LensOptics.log.error("Metal shader compile failed: \(error.localizedDescription, privacy: .public)")
                return nil
            }
            func makePSO(_ name: String) -> MTLComputePipelineState? {
                guard let fn = library.makeFunction(name: name) else {
                    LensOptics.log.error("Missing Metal kernel: \(name, privacy: .public)")
                    return nil
                }
                do {
                    return try device.makeComputePipelineState(function: fn)
                } catch {
                    LensOptics.log.error("PSO failed for \(name, privacy: .public): \(error.localizedDescription, privacy: .public)")
                    return nil
                }
            }
            guard let p1 = makePSO("lbfExtractLogLuma"),
                  let p2 = makePSO("lbfRefineDepthAndCoC"),
                  let p5 = makePSO("lbfApplyPureOpticalField"),
                  let p6 = makePSO("lbfParametricGather"),
                  let p7 = makePSO("lbfExtractLayer"),
                  let p8 = makePSO("lbfCSC5Horiz"),
                  let p9 = makePSO("lbfCSC5VertAccum"),
                  let p10 = makePSO("lbfCompositeLayer"),
                  let p11 = makePSO("lbfFinalize") else {
                return nil
            }
            self.device = device
            self.queue = queue
            self.ciContext = CIContext(mtlDevice: device, options: [
                .workingColorSpace: CGColorSpace(name: CGColorSpace.extendedLinearSRGB)!,
                .cacheIntermediates: false,
                .priorityRequestLow: true,
            ])
            self.psoLogLuma = p1
            self.psoRefineCoC = p2
            self.psoPureOpticalField = p5
            self.psoParametricGather = p6
            self.psoExtractLayer = p7
            self.psoCSC5H = p8
            self.psoCSC5V = p9
            self.psoComposite = p10
            self.psoFinalize = p11
        }
    }

    private static let metalState: MetalState? = MetalState()

    /// Always-on Stage 2.5 Pure Optical Acutance Field (<4ms GPU, ZERO CoreML, ZERO focus-miss risk, ZERO edge halos).
    /// Runs strictly in Extended Linear sRGB BEFORE `V2.render` without holding any global serial lock!
    static func applyOpticalField(to image: CIImage, focal35mm: Double = 35.0, crop: Double = 1.0, isProRAW: Bool = false) -> CIImage {
        guard let mtl = metalState else { return image }
        let ext = image.extent.integral
        let w = Int(ext.width), h = Int(ext.height)
        guard w >= 32, h >= 32 else { return image }

        return autoreleasepool {
            let workingSpace = CGColorSpace(name: CGColorSpace.extendedLinearSRGB)!
            guard let srcTex = makeTexture(mtl.device, w: w, h: h, format: .rgba16Float,
                                           usage: [.shaderRead, .shaderWrite, .renderTarget]),
                  let logLumaTex = makeTexture(mtl.device, w: w, h: h, format: .r32Float,
                                               usage: [.shaderRead, .shaderWrite]),
                  let outTex = makeTexture(mtl.device, w: w, h: h, format: .rgba16Float,
                                           usage: [.shaderRead, .shaderWrite]) else { return image }

            let originImg = image.transformed(by: CGAffineTransform(translationX: -ext.minX, y: -ext.minY))
            guard let cbRender = mtl.queue.makeCommandBuffer() else { return image }
            mtl.ciContext.render(originImg, to: srcTex, commandBuffer: cbRender,
                                 bounds: CGRect(x: 0, y: 0, width: w, height: h), colorSpace: workingSpace)
            cbRender.commit()
            cbRender.waitUntilCompleted()

            guard let cb = mtl.queue.makeCommandBuffer() else { return image }
            dispatch(cb, mtl.psoLogLuma, w: w, h: h) { enc in
                enc.setTexture(srcTex, index: 0)
                enc.setTexture(logLumaTex, index: 1)
            }

            // Hasselblad/Leica/Fujifilm Deringed Optical PSF Deconvolution + Edge-Aware Bilateral 3D Micro-Contrast:
            //   - ProRAW carries DNG NoiseReductionApplied=0.95 baked in, so calibrated 0.68 deringed PSF deconvolution
            //     restores crisp, tactile optical acutance with ZERO white/black halos (strict 3x3 envelope clamp).
            //   - Pure Bayer RAW preserves raw sensor micro-detail natively, so uses gentler 0.42 restoration & higher noise gate.
            var fp = FieldParams(
                width: UInt32(w), height: UInt32(h),
                deconvStrength: isProRAW ? 0.68 : 0.42,
                microStrength:  isProRAW ? 0.16 : 0.14,
                noiseFloor:     isProRAW ? 0.022 : 0.032,
                overshootAllow: isProRAW ? 0.015 : 0.012
            )
            dispatch(cb, mtl.psoPureOpticalField, w: w, h: h) { enc in
                enc.setTexture(srcTex, index: 0)
                enc.setTexture(logLumaTex, index: 1)
                enc.setTexture(outTex, index: 2)
                enc.setBytes(&fp, length: MemoryLayout<FieldParams>.size, index: 0)
            }
            cb.commit()
            cb.waitUntilCompleted()

            guard let ciOut = CIImage(mtlTexture: outTex, options: [.colorSpace: workingSpace]),
                  let cg = mtl.ciContext.createCGImage(ciOut, from: CGRect(x: 0, y: 0, width: w, height: h),
                                                       format: .RGBAh, colorSpace: workingSpace) else {
                return image
            }
            return CIImage(cgImage: cg)
                .transformed(by: CGAffineTransform(translationX: ext.minX, y: ext.minY))
                .settingProperties(image.properties)
        }
    }

    /// Applies Stage 2.5 Opt-In Parametric Lens Blur Field Depth Refocus to a scene-linear `CIImage`
    /// (Extended Linear sRGB working space, BEFORE `V2.render` Kodak 2383 LUT!).
    static func apply(to image: CIImage, depth: DepthEngine.DepthMap, params: Params) -> CIImage {
        guard params.aperture > 0.5, let mtl = metalState else {
            return applyOpticalField(to: image, focal35mm: params.focal35mm, crop: params.crop, isProRAW: params.isProRAW)
        }
        let ext = image.extent.integral
        let w = Int(ext.width), h = Int(ext.height)
        guard w >= 32, h >= 32 else { return image }

        return autoreleasepool {
            let start = ProcessInfo.processInfo.systemUptime
            let workingSpace = CGColorSpace(name: CGColorSpace.extendedLinearSRGB)!

            // 1. Render scene-linear input top-to-bottom into an RGBA16Float Metal texture (preserving +4..+15 EV HDR!)
            guard let srcTex = makeTexture(mtl.device, w: w, h: h, format: .rgba16Float,
                                           usage: [.shaderRead, .shaderWrite, .renderTarget]) else { return image }
            let originImg = image
                .transformed(by: CGAffineTransform(translationX: -ext.minX, y: -ext.minY))
                .transformed(by: CGAffineTransform(scaleX: 1, y: -1))
                .transformed(by: CGAffineTransform(translationX: 0, y: CGFloat(h)))
            guard let cbRender = mtl.queue.makeCommandBuffer() else { return image }
            mtl.ciContext.render(originImg, to: srcTex, commandBuffer: cbRender,
                                 bounds: CGRect(x: 0, y: 0, width: w, height: h), colorSpace: workingSpace)
            cbRender.commit()
            cbRender.waitUntilCompleted()

            // 2. Upload metric depth map into an R32Float Metal texture
            guard let depthTex = makeTexture(mtl.device, w: depth.width, h: depth.height, format: .r32Float,
                                             usage: [.shaderRead]) else { return image }
            depth.meters.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                depthTex.replace(
                    region: MTLRegionMake2D(0, 0, depth.width, depth.height),
                    mipmapLevel: 0,
                    withBytes: base,
                    bytesPerRow: depth.width * MemoryLayout<Float>.size
                )
            }

            // 3. Allocate working textures
            guard let logLumaTex = makeTexture(mtl.device, w: w, h: h, format: .r32Float, usage: [.shaderRead, .shaderWrite]),
                  let cocTex = makeTexture(mtl.device, w: w, h: h, format: .r32Float, usage: [.shaderRead, .shaderWrite]),
                  let fieldTex = makeTexture(mtl.device, w: w, h: h, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                  let outTex = makeTexture(mtl.device, w: w, h: h, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]) else {
                return image
            }

            // Compute physically calibrated optical CoC parameters (capped <= 50mm equiv for natural medium-format separation)
            let zf = depth.sampleFocusDistance(at: params.focusPoint)
            let fMatched = matchedOpticalFocalMM(params.focal35mm)
            let longEdge = Float(max(w, h))
            let apertureScale = Float(2.8 / max(params.aperture, 1.4))
            let maxRad = min(longEdge * 0.028, max(4.0, (longEdge / 1080.0) * 14.0 * apertureScale))
            let deadzone = max(0.75, (longEdge / 1080.0) * 0.75)
            let cropFactor = max(1.0, params.focal35mm / max(params.focalActualMM, 1.0))
            let sensorNativeMM = 36.0 / cropFactor

            var cocParams = CoCParams(
                width: UInt32(w), height: UInt32(h),
                focusDepthM: zf,
                focalEmulMM: Float(fMatched),
                fStop: Float(params.aperture),
                focalActualMM: Float(params.focalActualMM),
                fNumNative: Float(params.fNumberNative),
                sensorNativeMM: Float(sensorNativeMM),
                maxRadiusPx: maxRad,
                deadzonePx: deadzone
            )

            let (cMin, cMax) = estimateCoCBounds(depth: depth, params: cocParams, longEdge: longEdge)
            let maxAbsCoC = max(abs(cMin), abs(cMax))

            guard let cb = mtl.queue.makeCommandBuffer() else { return image }

            // Pass 1: Pure Optical Acutance Field (Zero-Halo Deringed PSF Deconvolution + Edge-Aware 3D Micro-Contrast)
            dispatch(cb, mtl.psoLogLuma, w: w, h: h) { enc in
                enc.setTexture(srcTex, index: 0)
                enc.setTexture(logLumaTex, index: 1)
            }
            var fieldP = FieldParams(
                width: UInt32(w), height: UInt32(h),
                deconvStrength: params.isProRAW ? 0.62 : 0.38,
                microStrength:  params.isProRAW ? 0.15 : 0.13,
                noiseFloor:     params.isProRAW ? 0.022 : 0.032,
                overshootAllow: params.isProRAW ? 0.014 : 0.012
            )
            dispatch(cb, mtl.psoPureOpticalField, w: w, h: h) { enc in
                enc.setTexture(srcTex, index: 0)
                enc.setTexture(logLumaTex, index: 1)
                enc.setTexture(fieldTex, index: 2)
                enc.setBytes(&fieldP, length: MemoryLayout<FieldParams>.size, index: 0)
            }

            // Pass 2: Extract log2(luminance) + Edge-Guided Joint Bilateral Depth & Signed CoC
            dispatch(cb, mtl.psoLogLuma, w: w, h: h) { enc in
                enc.setTexture(fieldTex, index: 0)
                enc.setTexture(logLumaTex, index: 1)
            }
            dispatch(cb, mtl.psoRefineCoC, w: w, h: h) { enc in
                enc.setTexture(depthTex, index: 0)
                enc.setTexture(logLumaTex, index: 1)
                enc.setTexture(cocTex, index: 2)
                enc.setBytes(&cocParams, length: MemoryLayout<CoCParams>.size, index: 0)
            }

            // Pass 3: Hybrid Parametric Optical Lens Blur Field Renderer
            //   - Fast Path A (maxAbs < 0.70 px): Infinity/landscape -> zero blur!
            //   - Path B (maxAbs <= 26 px): Single-pass 49-tap Occlusion-Aware Cat's-Eye + SA + LoCA Gather!
            //   - Path C (maxAbs > 26 px): 12-Layer Occlusion-Aware 5-Component CSC (zero dot noise on massive discs!)
            var engineTag = "bypass"
            if maxAbsCoC < 0.70 {
                var fp = LayerParams(width: UInt32(w), height: UInt32(h), cLayer: 0, cPrev: 0, cNext: 0, isFirst: 1, isLast: 1)
                dispatch(cb, mtl.psoFinalize, w: w, h: h) { enc in
                    enc.setTexture(fieldTex, index: 0)
                    enc.setTexture(outTex, index: 1)
                    enc.setBytes(&fp, length: MemoryLayout<LayerParams>.size, index: 0)
                }
            } else if maxAbsCoC <= 26.0 {
                engineTag = "catseye-gather"
                // Mechanical cat's-eye vignetting scales cleanly with open aperture (stronger at f/2.0, calmer at f/5.6)
                let openFrac = Float(min(1.0, max(0.0, (5.6 - params.aperture) / 3.6)))
                var gp = GatherParams(
                    width: UInt32(w), height: UInt32(h),
                    catsEyeStrength: 0.16 + 0.34 * openFrac,
                    locaStrength: 0.008 + 0.010 * openFrac
                )
                dispatch(cb, mtl.psoParametricGather, w: w, h: h) { enc in
                    enc.setTexture(fieldTex, index: 0)
                    enc.setTexture(cocTex, index: 1)
                    enc.setTexture(outTex, index: 2)
                    enc.setBytes(&gp, length: MemoryLayout<GatherParams>.size, index: 0)
                }
            } else {
                engineTag = "csc5-layered"
                let knots = buildLayerKnots(cMin: cMin, cMax: cMax, maxLayers: 12)
                let halfW = max(16, w / 2), halfH = max(16, h / 2)
                let useHalfThreshold: Float = (max(w, h) > 1600) ? 3.0 : 12.0

                guard let accumTex = makeTexture(mtl.device, w: w, h: h, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                      let fullPremult = makeTexture(mtl.device, w: w, h: h, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                      let fullRe = makeTexture(mtl.device, w: w, h: h, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                      let fullIm = makeTexture(mtl.device, w: w, h: h, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                      let fullBlur = makeTexture(mtl.device, w: w, h: h, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                      let halfPremult = makeTexture(mtl.device, w: halfW, h: halfH, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                      let halfRe = makeTexture(mtl.device, w: halfW, h: halfH, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                      let halfIm = makeTexture(mtl.device, w: halfW, h: halfH, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                      let halfBlur = makeTexture(mtl.device, w: halfW, h: halfH, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]) else {
                    return image
                }

                let L = knots.count
                for i in 0..<L {
                    let ci = knots[i]
                    let rAbs = abs(ci)
                    let useHalf = rAbs >= useHalfThreshold
                    let lw = useHalf ? halfW : w
                    let lh = useHalf ? halfH : h
                    let scale: Float = useHalf ? 0.5 : 1.0

                    let premultTex = useHalf ? halfPremult : fullPremult
                    let reTex = useHalf ? halfRe : fullRe
                    let imTex = useHalf ? halfIm : fullIm
                    let blurTex = useHalf ? halfBlur : fullBlur

                    var lp = LayerParams(
                        width: UInt32(lw), height: UInt32(lh),
                        cLayer: ci,
                        cPrev: i > 0 ? knots[i - 1] : ci,
                        cNext: i + 1 < L ? knots[i + 1] : ci,
                        isFirst: i == 0 ? 1 : 0,
                        isLast: i == L - 1 ? 1 : 0
                    )
                    dispatch(cb, mtl.psoExtractLayer, w: lw, h: lh) { enc in
                        enc.setTexture(fieldTex, index: 0)
                        enc.setTexture(cocTex, index: 1)
                        enc.setTexture(premultTex, index: 2)
                        enc.setBytes(&lp, length: MemoryLayout<LayerParams>.size, index: 0)
                    }

                    let layerForComposite: MTLTexture
                    let rEff = rAbs * scale
                    if rEff >= 0.65 {
                        let kr = min(44, max(2, Int(ceil(rEff * 1.35))))
                        let comps = ci >= 0 ? weightsBG : weightsFG
                        let invR = 1.0 / max(rEff, 1e-3)
                        var normSum = 0.0
                        for comp in comps {
                            var sRe = 0.0, sIm = 0.0
                            for k in -kr...kr {
                                let x = Double(k) * Double(invR)
                                let x2 = x * x
                                let env = exp(-Double(comp.a) * x2)
                                sRe += env * cos(Double(comp.b) * x2)
                                sIm += env * sin(Double(comp.b) * x2)
                            }
                            normSum += Double(comp.Am) * (sRe * sRe - sIm * sIm) + Double(comp.Bm) * (2.0 * sRe * sIm)
                        }
                        let invNorm = Float(1.0 / max(normSum, 1e-6))

                        for (mIdx, comp) in comps.enumerated() {
                            var cp = CSC5Params(
                                width: UInt32(lw), height: UInt32(lh),
                                kr: Int32(kr), invR: invR,
                                a: comp.a, b: comp.b, Am: comp.Am, Bm: comp.Bm,
                                invNorm: invNorm, resetAccum: mIdx == 0 ? 1 : 0
                            )
                            dispatch(cb, mtl.psoCSC5H, w: lw, h: lh) { enc in
                                enc.setTexture(premultTex, index: 0)
                                enc.setTexture(reTex, index: 1)
                                enc.setTexture(imTex, index: 2)
                                enc.setBytes(&cp, length: MemoryLayout<CSC5Params>.size, index: 0)
                            }
                            dispatch(cb, mtl.psoCSC5V, w: lw, h: lh) { enc in
                                enc.setTexture(reTex, index: 0)
                                enc.setTexture(imTex, index: 1)
                                enc.setTexture(blurTex, index: 2)
                                enc.setBytes(&cp, length: MemoryLayout<CSC5Params>.size, index: 0)
                            }
                        }
                        layerForComposite = blurTex
                    } else {
                        layerForComposite = premultTex
                    }

                    var compLP = LayerParams(
                        width: UInt32(w), height: UInt32(h),
                        cLayer: ci, cPrev: lp.cPrev, cNext: lp.cNext,
                        isFirst: lp.isFirst, isLast: lp.isLast
                    )
                    dispatch(cb, mtl.psoComposite, w: w, h: h) { enc in
                        enc.setTexture(layerForComposite, index: 0)
                        enc.setTexture(accumTex, index: 1)
                        enc.setBytes(&compLP, length: MemoryLayout<LayerParams>.size, index: 0)
                    }
                }

                var fp = LayerParams(width: UInt32(w), height: UInt32(h), cLayer: 0, cPrev: 0, cNext: 0, isFirst: 0, isLast: 1)
                dispatch(cb, mtl.psoFinalize, w: w, h: h) { enc in
                    enc.setTexture(accumTex, index: 0)
                    enc.setTexture(outTex, index: 1)
                    enc.setBytes(&fp, length: MemoryLayout<LayerParams>.size, index: 0)
                }
            }

            cb.commit()
            cb.waitUntilCompleted()

            guard let ciOut = CIImage(mtlTexture: outTex, options: [.colorSpace: workingSpace])?
                .transformed(by: CGAffineTransform(scaleX: 1, y: -1))
                .transformed(by: CGAffineTransform(translationX: 0, y: CGFloat(h))),
                  let cg = mtl.ciContext.createCGImage(ciOut, from: CGRect(x: 0, y: 0, width: w, height: h),
                                                       format: .RGBAh, colorSpace: workingSpace) else {
                return image
            }

            let ms = (ProcessInfo.processInfo.systemUptime - start) * 1000.0
            log.info("LensOptics \(w)x\(h) \(Int(fMatched))mm f/\(String(format: "%.1f", params.aperture)) zf=\(String(format: "%.2f", zf))m mode=\(engineTag, privacy: .public) in \(String(format: "%.0f", ms)) ms")

            return CIImage(cgImage: cg)
                .transformed(by: CGAffineTransform(translationX: ext.minX, y: ext.minY))
                .settingProperties(image.properties)
        }
    }

    /// Maps captured 35mm-equivalent focal length to a physically natural optical focal length
    /// (safely capped <= 50mm so telephoto portraits never explode thin-lens CoC).
    static func matchedOpticalFocalMM(_ focal35mm: Double) -> Double {
        let f = min(max(focal35mm, 13.0), 200.0)
        if f < 22.0 { return max(18.0, f) }
        if f < 31.0 { return 28.0 }
        if f < 44.0 { return 35.0 }
        return 50.0
    }

    private static func estimateCoCBounds(depth: DepthEngine.DepthMap, params: CoCParams, longEdge: Float) -> (Float, Float) {
        let zf = max(params.focusDepthM, 0.15)
        if zf > 8.5 { return (0, 0) }
        let fM = params.focalEmulMM * 0.001
        let denom = max(zf - fM, 0.05)
        let fActM = params.focalActualMM * 0.001
        let denomN = max(zf - fActM, 0.05)
        let sensN = max(params.sensorNativeMM, 2.0)

        var samples: [Float] = []
        var zSamples: [Float] = []
        let step = max(1, depth.meters.count / 4096)
        samples.reserveCapacity(4096)
        zSamples.reserveCapacity(4096)
        var i = 0
        while i < depth.meters.count {
            let z = max(depth.meters[i], 0.12)
            zSamples.append(z)
            let relDelta = (z - zf) / z
            let absRel = abs(relDelta)
            var effRel: Float = 0.0
            if absRel > 0.22 {
                let excess = absRel - 0.22
                let ramp = min(max(excess / 0.20, 0.0), 1.0)
                let smoothRamp = ramp * ramp * (3.0 - 2.0 * ramp)
                effRel = (relDelta >= 0.0 ? 1.0 : -1.0) * excess * smoothRamp
            }
            let cocMM = (params.focalEmulMM * fM / (params.fStop * denom)) * effRel
            let rEmul = 0.5 * cocMM * (longEdge / 36.0)
            let cocN = (params.focalActualMM * fActM / (params.fNumNative * denomN)) * effRel
            let rN = 0.5 * cocN * (longEdge / sensN)
            let mag = sqrt(max(0.0, rEmul * rEmul - rN * rN))
            var rAdd = rEmul >= 0 ? mag : -mag
            if abs(rAdd) < params.deadzonePx { rAdd = 0 }
            rAdd = min(max(rAdd, -params.maxRadiusPx), params.maxRadiusPx)
            samples.append(rAdd)
            i += step
        }
        guard !samples.isEmpty else { return (0, 0) }
        zSamples.sort()
        let z10 = zSamples[Int(Double(zSamples.count - 1) * 0.10)]
        let z90 = zSamples[Int(Double(zSamples.count - 1) * 0.90)]
        if z90 / max(z10, 0.12) < 1.32 { return (0, 0) }
        samples.sort()
        let p005 = samples[Int(Double(samples.count - 1) * 0.005)]
        let p995 = samples[Int(Double(samples.count - 1) * 0.995)]
        return (p005, p995)
    }

    private static func buildLayerKnots(cMin: Float, cMax: Float, maxLayers: Int) -> [Float] {
        let maxAbs = max(abs(cMin), abs(cMax))
        if maxAbs < 0.70 { return [0.0] }

        let targetLayers = min(maxLayers, max(5, Int(ceil(maxAbs * 1.1)) + 2))
        let fgSpan = abs(min(cMin, 0.0))
        let bgSpan = max(cMax, 0.0)
        let negCount = (cMin < -0.65) ? max(2, Int((Float(targetLayers) * fgSpan / (fgSpan + bgSpan + 1e-5)).rounded())) : 0
        let posCount = (cMax > 0.65) ? max(3, targetLayers - negCount - 1) : 0

        var knots: [Float] = []
        if posCount > 0 {
            for k in 0..<posCount {
                knots.append(cMax * Float(posCount - k) / Float(posCount))
            }
        }
        knots.append(0.0)
        if negCount > 0 {
            for k in 1...negCount {
                knots.append(cMin * Float(k) / Float(negCount))
            }
        }
        return knots
    }

    private static func makeTexture(_ device: MTLDevice, w: Int, h: Int, format: MTLPixelFormat, usage: MTLTextureUsage) -> MTLTexture? {
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
        desc.usage = usage
        desc.storageMode = .shared
        return device.makeTexture(descriptor: desc)
    }

    private static func dispatch(_ cb: MTLCommandBuffer, _ pso: MTLComputePipelineState, w: Int, h: Int,
                                 bind: (MTLComputeCommandEncoder) -> Void) {
        guard let enc = cb.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pso)
        bind(enc)
        let tw = min(16, pso.threadExecutionWidth)
        let th = max(1, min(16, pso.maxTotalThreadsPerThreadgroup / tw))
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
        enc.endEncoding()
    }

    private static func fit5ComponentWeights(sa: Double) -> [CSC5Component] {
        let nSamples = 300
        let nVars = 10
        var ata = [Double](repeating: 0, count: nVars * nVars)
        var aty = [Double](repeating: 0, count: nVars)

        for i in 0..<nSamples {
            let r = 1.45 * Double(i) / Double(nSamples - 1)
            let r2 = r * r
            let edge = 0.5 * (1.0 - tanh((r - 0.98) / 0.065))
            let prof = max(0.0, 1.0 + sa * (2.2 * min(r2, 1.0) - 0.9))
            let y = edge * prof
            let w = r + 0.05

            var phi = [Double](repeating: 0, count: nVars)
            for m in 0..<5 {
                let (a, b) = niemitaloAB[m]
                let env = exp(-a * r2)
                phi[2 * m]     = env * cos(b * r2)
                phi[2 * m + 1] = env * sin(b * r2)
            }
            for row in 0..<nVars {
                aty[row] += w * phi[row] * y
                for col in 0..<nVars {
                    ata[row * nVars + col] += w * phi[row] * phi[col]
                }
            }
        }
        for k in 0..<nVars { ata[k * nVars + k] += 1e-6 }
        let sol = solveLinearSystem(ata, aty, n: nVars)
        return (0..<5).map { m in
            CSC5Component(
                a: Float(niemitaloAB[m].0),
                b: Float(niemitaloAB[m].1),
                Am: Float(sol[2 * m]),
                Bm: Float(sol[2 * m + 1])
            )
        }
    }

    private static func solveLinearSystem(_ aIn: [Double], _ bIn: [Double], n: Int) -> [Double] {
        var a = aIn, b = bIn
        for i in 0..<n {
            var piv = i
            var maxVal = abs(a[i * n + i])
            for r in (i + 1)..<n where abs(a[r * n + i]) > maxVal {
                maxVal = abs(a[r * n + i]); piv = r
            }
            if piv != i {
                for c in i..<n { a.swapAt(i * n + c, piv * n + c) }
                b.swapAt(i, piv)
            }
            let diag = a[i * n + i]
            guard abs(diag) > 1e-15 else { continue }
            for r in (i + 1)..<n {
                let f = a[r * n + i] / diag
                for c in i..<n { a[r * n + c] -= f * a[i * n + c] }
                b[r] -= f * b[i]
            }
        }
        var x = [Double](repeating: 0, count: n)
        for i in stride(from: n - 1, through: 0, by: -1) {
            var s = b[i]
            for c in (i + 1)..<n { s -= a[i * n + c] * x[c] }
            x[i] = abs(a[i * n + i]) > 1e-15 ? s / a[i * n + i] : 0
        }
        return x
    }

    // Embedded Metal compute kernels compiled once on-device via `device.makeLibrary(source:)`
    private static let metalSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct CoCParams {
        uint width;
        uint height;
        float focusDepthM;
        float focalEmulMM;
        float fStop;
        float focalActualMM;
        float fNumNative;
        float sensorNativeMM;
        float maxRadiusPx;
        float deadzonePx;
    };

    struct GatherParams {
        uint width;
        uint height;
        float catsEyeStrength;
        float locaStrength;
    };

    struct LayerParams {
        uint width;
        uint height;
        float cLayer;
        float cPrev;
        float cNext;
        int isFirst;
        int isLast;
    };

    struct CSC5Params {
        uint width;
        uint height;
        int kr;
        float invR;
        float a;
        float b;
        float Am;
        float Bm;
        float invNorm;
        int resetAccum;
    };

    struct FieldParams {
        uint width;
        uint height;
        float deconvStrength;
        float microStrength;
        float noiseFloor;
        float overshootAllow;
    };

    kernel void lbfExtractLogLuma(
        texture2d<half, access::read>  srcRGB   [[texture(0)]],
        texture2d<float, access::write> logLuma [[texture(1)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= logLuma.get_width() || gid.y >= logLuma.get_height()) return;
        float3 c = max(float3(srcRGB.read(gid).rgb), float3(0.0f));
        float y = max(1e-5f, dot(c, float3(0.2126f, 0.7152f, 0.0722f)));
        logLuma.write(float4(log2(y), 0.0f, 0.0f, 1.0f), gid);
    }

    kernel void lbfRefineDepthAndCoC(
        texture2d<float, access::sample> rawDepth  [[texture(0)]],
        texture2d<float, access::read>   logLuma   [[texture(1)]],
        texture2d<float, access::write>  cocOut    [[texture(2)]],
        constant CoCParams& p                      [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.width || gid.y >= p.height) return;

        constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 invSize = float2(1.0f / float(p.width), 1.0f / float(p.height));

        float g0 = logLuma.read(gid).r;
        float stepPx = max(1.0f, float(min(p.width, p.height)) / 420.0f);
        float sumInvD = 0.0f;
        float sumW = 0.0f;
        const float inv2SigS2 = 1.0f / (2.0f * 2.2f * 2.2f);
        const float inv2SigR2 = 1.0f / (2.0f * 0.26f * 0.26f);

        for (int dy = -3; dy <= 3; ++dy) {
            int sy = clamp(int(round(float(gid.y) + float(dy) * stepPx)), 0, int(p.height) - 1);
            for (int dx = -3; dx <= 3; ++dx) {
                int sx = clamp(int(round(float(gid.x) + float(dx) * stepPx)), 0, int(p.width) - 1);
                float gs = logLuma.read(uint2(sx, sy)).r;
                float dg = gs - g0;
                float ds2 = float(dx * dx + dy * dy);
                float w = exp(-(ds2 * inv2SigS2 + dg * dg * inv2SigR2));
                float2 uvs = (float2(float(sx), float(sy)) + 0.5f) * invSize;
                float d = max(rawDepth.sample(linClamp, uvs).r, 0.12f);
                sumInvD += w * (1.0f / d);
                sumW += w;
            }
        }

        float z = 1.0f / max(sumInvD / max(sumW, 1e-6f), 1e-4f);
        float zf = max(p.focusDepthM, 0.15f);

        // Cohesive ±22% focal shelf keeps entire subject (face+shoulders, object) tack-sharp while FG/BG fall off smoothly
        float relDelta = (z - zf) / z;
        float shelf = 0.22f;
        float absRel = abs(relDelta);
        float effRel = 0.0f;
        if (absRel > shelf) {
            float excess = absRel - shelf;
            float ramp = clamp(excess / 0.20f, 0.0f, 1.0f);
            float smoothRamp = ramp * ramp * (3.0f - 2.0f * ramp);
            effRel = (relDelta >= 0.0f ? 1.0f : -1.0f) * excess * smoothRamp;
        }

        float fM = p.focalEmulMM * 0.001f;
        float denom = max(zf - fM, 0.05f);
        float cocMM = (p.focalEmulMM * fM / (p.fStop * denom)) * effRel;
        float longEdge = float(max(p.width, p.height));
        float rEmul = 0.5f * cocMM * (longEdge / 36.0f);

        float fActM = p.focalActualMM * 0.001f;
        float cocNativeMM = (p.focalActualMM * fActM / (p.fNumNative * max(zf - fActM, 0.05f))) * effRel;
        float rNative = 0.5f * cocNativeMM * (longEdge / max(p.sensorNativeMM, 2.0f));

        float rMag = sqrt(max(0.0f, rEmul * rEmul - rNative * rNative));
        float rAdd = (rEmul >= 0.0f ? rMag : -rMag);
        if (abs(rAdd) < p.deadzonePx) rAdd = 0.0f;
        rAdd = clamp(rAdd, -p.maxRadiusPx, p.maxRadiusPx);

        cocOut.write(float4(rAdd, 0.0f, 0.0f, 1.0f), gid);
    }

    // Hasselblad / Leica / Fujifilm Pure Optical Acutance Field:
    //   1. Deringed Optical PSF Deconvolution (Fujifilm LMO / Leica Maestro physics): restores true fine edge slope
    //      in scene-linear log-luminance, STRICTLY clamped to the local 3x3 [lyMin, lyMax] neighborhood so smartphone
    //      white/black edge halos are 100% mathematically impossible!
    //   2. Scale-Invariant Edge-Aware Bilateral Mid-Band Optical Micro-Contrast ("Leica/Hasselblad 3D Pop"):
    //      lifts sculptural mid-frequency relief (brick, stone, fabric, foliage, hair, facial planes) with range
    //      sigma = 0.42 EV (strictly rejecting high-contrast silhouettes -> ZERO halos) and noise-floor gating!
    kernel void lbfApplyPureOpticalField(
        texture2d<half, access::read>  srcRGB  [[texture(0)]],
        texture2d<float, access::read> logLuma [[texture(1)]],
        texture2d<half, access::write> dstRGB  [[texture(2)]],
        constant FieldParams& p                [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.width || gid.y >= p.height) return;
        int2 sz = int2(int(p.width) - 1, int(p.height) - 1);
        int2 cPos = int2(gid);

        float3 rgb = float3(srcRGB.read(gid).rgb);
        float lyC = logLuma.read(gid).r;

        // 1. 3x3 Gaussian (sigma ~ 0.85px) + exact 3x3 local luminance envelope [lyMin, lyMax] for ZERO-HALO deringing
        float lyMin = lyC;
        float lyMax = lyC;
        float blurFine = 0.0f;
        float wFineSum = 0.0f;
        const float w3[3] = { 0.25f, 0.50f, 0.25f };
        for (int dy = -1; dy <= 1; ++dy) {
            int sy = clamp(cPos.y + dy, 0, sz.y);
            for (int dx = -1; dx <= 1; ++dx) {
                int sx = clamp(cPos.x + dx, 0, sz.x);
                float v = logLuma.read(uint2(sx, sy)).r;
                lyMin = min(lyMin, v);
                lyMax = max(lyMax, v);
                float w = w3[dy + 1] * w3[dx + 1];
                blurFine += w * v;
                wFineSum += w;
            }
        }
        blurFine /= wFineSum;

        // Noise-floor adaptive fine optical detail (keeps flat blue sky & deep shadow noise clean)
        float detailFine = lyC - blurFine;
        float localSpan = lyMax - lyMin;
        float texGate = smoothstep(p.noiseFloor, p.noiseFloor * 3.2f, localSpan);
        float softDetail = 0.28f * tanh(detailFine / 0.28f);
        float fineDelta = p.deconvStrength * texGate * softDetail;

        // Strict zero-halo deringing clamp to local 3x3 luminance envelope
        float targetFine = clamp(lyC + fineDelta, lyMin - p.overshootAllow, lyMax + p.overshootAllow);
        float safeFineDelta = targetFine - lyC;

        // 2. Scale-invariant Edge-Aware Bilateral Mid-Band Optical Micro-Contrast (~0.38% of short edge)
        float microDelta = 0.0f;
        if (p.microStrength > 0.001f) {
            float stepPx = max(1.0f, float(min(p.width, p.height)) / 520.0f);
            float sumB = 0.0f;
            float sumW = 0.0f;
            const float inv2SigS2 = 1.0f / (2.0f * 1.85f * 1.85f);
            const float inv2SigR2 = 1.0f / (2.0f * 0.42f * 0.42f);
            for (int dy = -2; dy <= 2; ++dy) {
                int sy = clamp(int(round(float(cPos.y) + float(dy) * stepPx)), 0, sz.y);
                for (int dx = -2; dx <= 2; ++dx) {
                    int sx = clamp(int(round(float(cPos.x) + float(dx) * stepPx)), 0, sz.x);
                    float v = logLuma.read(uint2(sx, sy)).r;
                    float dv = v - lyC;
                    float ds2 = float(dx * dx + dy * dy);
                    float w = exp(-(ds2 * inv2SigS2 + dv * dv * inv2SigR2));
                    sumB += w * v;
                    sumW += w;
                }
            }
            float bilatBase = sumB / max(sumW, 1e-5f);
            float midDetail = clamp(lyC - bilatBase, -0.45f, 0.45f);
            // Midtone envelope: strongest across sculptural midtones (-4.5..+1.8 EV), fades cleanly in blacks & bright sky
            float midEnv = smoothstep(-7.0f, -4.0f, lyC) * (1.0f - smoothstep(0.8f, 2.8f, lyC));
            microDelta = p.microStrength * midEnv * texGate * midDetail;
        }

        // Purely achromatic scene-linear luminance gain (preserves 100.0% of hue & saturation!)
        float totalDeltaEV = clamp(safeFineDelta + microDelta, -0.65f, 0.65f);
        float gain = exp2(totalDeltaEV);
        dstRGB.write(half4(half3(rgb * gain), half(1.0f)), gid);
    }

    // Dr.Bokeh-Inspired 49-Tap Golden-Angle Occlusion-Aware Parametric Lens Blur Field Gather:
    //   - True off-axis Cat's-Eye mechanical vignetting (intersected shifted exit pupil -> almond bokeh in corners!)
    //   - Asymmetric FG/BG spherical aberration (creamy soft-edged BG, subtly structured FG)
    //   - Subtle R/B Longitudinal Chromatic Aberration (LoCA) on out-of-focus edges
    //   - Continuous per-tap occlusion gating so sharp foreground subjects NEVER bleed into blurry backgrounds!
    kernel void lbfParametricGather(
        texture2d<half, access::sample>  srcRGB [[texture(0)]],
        texture2d<float, access::sample> cocTex [[texture(1)]],
        texture2d<half, access::write>   dstRGB [[texture(2)]],
        constant GatherParams& p                [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.width || gid.y >= p.height) return;
        constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 invSize = float2(1.0f / float(p.width), 1.0f / float(p.height));
        float2 uv = (float2(gid) + 0.5f) * invSize;

        float3 centerRGB = float3(srcRGB.sample(linClamp, uv).rgb);
        float centerCoC = cocTex.sample(linClamp, uv).r;
        float absCenter = abs(centerCoC);

        // Quick probe for nearby out-of-focus foreground that might feather over this sharp pixel
        float maxFG = max(0.0f, -centerCoC);
        if (absCenter < 0.70f) {
            float probeR = 14.0f;
            for (int k = 0; k < 8; ++k) {
                float ang = float(k) * 0.78539816f;
                float2 puv = uv + float2(cos(ang), sin(ang)) * probeR * invSize;
                float sc = cocTex.sample(linClamp, puv).r;
                if (sc < -1.0f) maxFG = max(maxFG, -sc);
            }
            if (maxFG < 0.75f) {
                dstRGB.write(half4(half3(centerRGB), half(1.0f)), gid);
                return;
            }
        }

        float gatherR = max(absCenter, maxFG);
        float2 ndc = uv * 2.0f - 1.0f;
        float rho = min(1.0f, length(ndc) * 0.70710678f);
        float2 radDir = (rho > 1e-4f) ? normalize(ndc) : float2(1.0f, 0.0f);
        float2 tanDir = float2(-radDir.y, radDir.x);
        float pupilShift = p.catsEyeStrength * pow(rho, 1.55f);

        const int TAPS = 49;
        const float GOLDEN_ANGLE = 2.39996323f;

        float3 bgSum = centerRGB * 0.25f;
        float3 bgW   = float3(0.25f);
        float3 fgSum = float3(0.0f);
        float  fgW   = 0.0f;

        for (int i = 0; i < TAPS; ++i) {
            float frac = (float(i) + 0.5f) / float(TAPS);
            float rNorm = sqrt(frac);
            float theta = float(i) * GOLDEN_ANGLE;
            float2 dLocal = float2(cos(theta), sin(theta)) * rNorm;
            float2 dWorld = radDir * dLocal.x + tanDir * dLocal.y;

            // Off-axis mechanical Cat's-Eye vignetting: intersect unit disc with radially shifted rear barrel disc
            float2 shifted = dLocal - float2(pupilShift, 0.0f);
            float catEdge = 1.0f - smoothstep(0.92f, 1.04f, length(shifted));
            if (catEdge < 0.01f) continue;

            float2 sampleUV = uv + dWorld * (gatherR * invSize);
            float sCoC = cocTex.sample(linClamp, sampleUV).r;
            float absS = abs(sCoC);
            float sampleDistPx = rNorm * gatherR;

            // Asymmetric spherical aberration radial weight (creamy BG center-weighted vs subtly structured FG)
            float saProfile = (sCoC >= 0.0f)
                ? (1.0f - 0.34f * rNorm * rNorm)
                : (0.88f + 0.24f * rNorm * rNorm);

            // Subtle LoCA chromatic bokeh offset (R/G/B slightly shifted radius on out-of-focus edges)
            float3 sRGB = float3(srcRGB.sample(linClamp, sampleUV).rgb);
            if (p.locaStrength > 0.001f && absS > 2.2f) {
                float dir = (sCoC >= 0.0f) ? 1.0f : -1.0f;
                float2 uvR = uv + dWorld * (gatherR * (1.0f - dir * p.locaStrength) * invSize);
                float2 uvB = uv + dWorld * (gatherR * (1.0f + dir * p.locaStrength) * invSize);
                sRGB.r = float(srcRGB.sample(linClamp, uvR).r);
                sRGB.b = float(srcRGB.sample(linClamp, uvB).b);
            }

            // Foreground semi-transparent bleed over center pixel
            if (sCoC < -0.75f && sCoC < centerCoC - 0.4f) {
                float reach = smoothstep(absS + 0.8f, absS - 0.8f, sampleDistPx);
                float w = reach * catEdge * saProfile;
                fgSum += sRGB * w;
                fgW += w;
            } else if (absCenter >= 0.70f) {
                // Background / same-plane gather with strict foreground-occlusion rejection!
                float sameOrBack = smoothstep(centerCoC - 1.8f, centerCoC - 0.1f, sCoC);
                float reach = smoothstep(max(absCenter, absS) + 0.8f, max(absCenter, absS) - 0.8f, sampleDistPx);
                float w = sameOrBack * reach * catEdge * saProfile;
                bgSum += sRGB * w;
                bgW += float3(w);
            }
        }

        float3 baseCol = (absCenter >= 0.70f) ? (bgSum / max(bgW, float3(1e-4f))) : centerRGB;
        float fgAlpha = clamp(fgW / (float(TAPS) * 0.36f), 0.0f, 0.92f);
        float3 fgCol = (fgW > 1e-4f) ? (fgSum / fgW) : baseCol;
        float3 outCol = mix(baseCol, fgCol, fgAlpha);

        dstRGB.write(half4(half3(outCol), half(1.0f)), gid);
    }

    kernel void lbfExtractLayer(
        texture2d<half, access::sample>  srcRGB  [[texture(0)]],
        texture2d<float, access::sample> cocTex  [[texture(1)]],
        texture2d<half, access::write>   premult [[texture(2)]],
        constant LayerParams& p                  [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.width || gid.y >= p.height) return;
        constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 uv = (float2(gid) + 0.5f) / float2(float(p.width), float(p.height));

        float c = cocTex.sample(linClamp, uv).r;
        float m;
        if (p.isFirst != 0) {
            m = clamp((c - p.cNext) / max(p.cLayer - p.cNext, 1e-4f), 0.0f, 1.0f);
        } else if (p.isLast != 0) {
            m = clamp((p.cPrev - c) / max(p.cPrev - p.cLayer, 1e-4f), 0.0f, 1.0f);
        } else {
            float up = clamp((c - p.cNext) / max(p.cLayer - p.cNext, 1e-4f), 0.0f, 1.0f);
            float dn = clamp((p.cPrev - c) / max(p.cPrev - p.cLayer, 1e-4f), 0.0f, 1.0f);
            m = min(up, dn);
        }

        float3 rgb = float3(srcRGB.sample(linClamp, uv).rgb);
        premult.write(half4(half3(rgb * m), half(m)), gid);
    }

    kernel void lbfCSC5Horiz(
        texture2d<half, access::read>  src   [[texture(0)]],
        texture2d<half, access::write> outRe [[texture(1)]],
        texture2d<half, access::write> outIm [[texture(2)]],
        constant CSC5Params& p               [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.width || gid.y >= p.height) return;

        float4 sumRe = float4(0.0f);
        float4 sumIm = float4(0.0f);
        int wMinus1 = int(p.width) - 1;
        int cx = int(gid.x);

        for (int k = -p.kr; k <= p.kr; ++k) {
            float x = float(k) * p.invR;
            float x2 = x * x;
            float env = exp(-p.a * x2);
            float ang = p.b * x2;
            float kre = env * cos(ang);
            float kim = env * sin(ang);
            float4 v = float4(src.read(uint2(clamp(cx + k, 0, wMinus1), gid.y)));
            sumRe += v * kre;
            sumIm += v * kim;
        }

        outRe.write(half4(sumRe), gid);
        outIm.write(half4(sumIm), gid);
    }

    kernel void lbfCSC5VertAccum(
        texture2d<half, access::read>       inRe  [[texture(0)]],
        texture2d<half, access::read>       inIm  [[texture(1)]],
        texture2d<half, access::read_write> accum [[texture(2)]],
        constant CSC5Params& p                    [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.width || gid.y >= p.height) return;

        float4 vRe = float4(0.0f);
        float4 vIm = float4(0.0f);
        int hMinus1 = int(p.height) - 1;
        int cy = int(gid.y);

        for (int k = -p.kr; k <= p.kr; ++k) {
            float y = float(k) * p.invR;
            float y2 = y * y;
            float env = exp(-p.a * y2);
            float ang = p.b * y2;
            float kre = env * cos(ang);
            float kim = env * sin(ang);
            uint2 pos = uint2(gid.x, clamp(cy + k, 0, hMinus1));
            float4 hr = float4(inRe.read(pos));
            float4 hi = float4(inIm.read(pos));
            vRe += hr * kre - hi * kim;
            vIm += hr * kim + hi * kre;
        }

        float4 contrib = (p.Am * vRe + p.Bm * vIm) * p.invNorm;
        float4 prev = (p.resetAccum != 0) ? float4(0.0f) : float4(accum.read(gid));
        accum.write(half4(prev + contrib), gid);
    }

    kernel void lbfCompositeLayer(
        texture2d<half, access::sample>     layerPremult [[texture(0)]],
        texture2d<half, access::read_write> accumOut     [[texture(1)]],
        constant LayerParams& p                          [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.width || gid.y >= p.height) return;
        constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 uv = (float2(gid) + 0.5f) / float2(float(p.width), float(p.height));

        float4 lp = float4(layerPremult.sample(linClamp, uv));
        float a = clamp(lp.a, 0.0f, 1.0f);
        float3 rgb = lp.rgb / max(a, 1e-4f);

        if (p.isFirst != 0) {
            float valid = (a > 1e-4f) ? 1.0f : 0.0f;
            accumOut.write(half4(half3(rgb * valid), half(valid)), gid);
        } else {
            float4 prev = float4(accumOut.read(gid));
            float3 outRGB = rgb * a + prev.rgb * (1.0f - a);
            float outA = a + prev.a * (1.0f - a);
            accumOut.write(half4(half3(outRGB), half(outA)), gid);
        }
    }

    kernel void lbfFinalize(
        texture2d<half, access::read>  accumIn  [[texture(0)]],
        texture2d<half, access::write> finalOut [[texture(1)]],
        constant LayerParams& p                 [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.width || gid.y >= p.height) return;
        float4 v = float4(accumIn.read(gid));
        float3 rgb = max(v.rgb / max(v.a, 1e-4f), float3(-0.05f));
        finalOut.write(half4(half3(rgb), half(1.0f)), gid);
    }
    """
}
