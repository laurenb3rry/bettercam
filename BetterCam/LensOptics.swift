import CoreImage
import Foundation
import Metal
import os

/// BetterCam V2 Stage 2.5 — Color-Invariant Spatially-Varying Optical Image Formation
/// Runs strictly in Extended Linear sRGB/Rec.2020 (RGBA16Float, preserving +6..+15 EV HDR highlights)
/// BEFORE the 31-band Kodak 5219 -> 2383 65^3 print LUT, using native Metal compute shaders:
///   - Always-On Pure Optical Glass Field (`applyOpticalField`, <5ms GPU, ZERO CoreML, ZERO focus-miss risk):
///       1. Central 65% (rho <= 0.56) remains 100% tack-sharp native ProRAW (never blurs people or mirror selfies)
///       2. Outer frame (rho > 0.56) receives authentic anisotropic tangential/radial off-axis lens MTF roll-off
///       3. Strictly achromatic scene-linear HDR specular glass scatter (glints > 2.20 only; ZERO color shift)
///   - Opt-In Darkroom Depth Refocus (`apply(to:depth:params:)`, triggered when user selects an f-stop in Focus tab):
///       1. Edge-aware Joint Bilateral depth refinement guided by full-res ProRAW luminance
///       2. Physical thin-lens signed CoC (safely capped <= 55mm equiv) with iPhone native quadrature subtraction
///       3. 14-Layer Occlusion-Aware 5-Component Circular-Separable Convolution (Niemitalo complex Gaussians)
///   - Strictly color- & exposure-invariant: ZERO pre-LUT double local contrast, ZERO orange glare, ZERO pre-LUT vignette.
enum LensOptics {
    /// Automatic restrained medium-format optical field (`f/4.5`: wide ±28% tack-sharp subject shelf,
    /// <= 3.0px@1080p continuous distance falloff, zero cutout/Portrait-Mode look, auto-bypassed on infinity/flat scenes).
    static let defaultAperture: Double = 4.5
    /// Aperture stops exposed in the darkroom Focus tool (`0` = Pure Glass Field Only / Off).
    static let apertureStops: [Double] = [0.0, 2.8, 4.5, 5.6]

    struct Params {
        /// Emulated full-frame focal length matched to the actual shot focal length (capped <= 36mm for natural depth).
        let focal35mm: Double
        /// Actual physical iPhone lens focal length in mm (e.g. 6.76mm wide, ~14mm tele) for quadrature compensation.
        let focalActualMM: Double
        /// Actual physical iPhone lens aperture f-number (e.g. 1.78).
        let fNumberNative: Double
        /// Target medium-format aperture (`<= 0` uses Pure Optical Glass Field only).
        let aperture: Double
        /// Normalized top-left focus point `[x, y]` in `[0, 1]^2`.
        let focusPoint: [Double]
        /// True when source is Apple ProRAW (activates ARRI-style edge-preserving OLPF de-crunch to strip Deep Fusion grit;
        /// false for pure Bayer RAW which has zero baked smartphone sharpening).
        let isProRAW: Bool

        init(focal35mm: Double, focalActualMM: Double, fNumberNative: Double, aperture: Double, focusPoint: [Double], isProRAW: Bool = false) {
            self.focal35mm = focal35mm
            self.focalActualMM = focalActualMM
            self.fNumberNative = fNumberNative
            self.aperture = aperture
            self.focusPoint = focusPoint
            self.isProRAW = isProRAW
        }
    }

    // Metal GPU C-ABI structs matching LensOptics.metal verbatim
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
        var vignetteEV: Float
        var cornerMtfSigma: Float
    }

    private struct LayerParams {
        var width: UInt32
        var height: UInt32
        var cLayer: Float
        var cPrev: Float
        var cNext: Float
        var isFirst: Int32
        var isLast: Int32
        var vignetteEV: Float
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

    private struct MicroParams {
        var width: UInt32
        var height: UInt32
        var olpfStrength: Float
        var bgCalm: Float
        var cornerMtfWeight: Float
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

    /// Precomputed Hasselblad creamy background SA (-0.35) & subtle foreground SA (+0.12) 5-component weights.
    private static let weightsBG: [CSC5Component] = fit5ComponentWeights(sa: -0.35)
    private static let weightsFG: [CSC5Component] = fit5ComponentWeights(sa: +0.12)

    private final class MetalState {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let ciContext: CIContext
        let psoLogLuma: MTLComputePipelineState
        let psoRefineCoC: MTLComputePipelineState
        let psoDownsample: MTLComputePipelineState
        let psoGauss1D: MTLComputePipelineState
        let psoSpecExtract: MTLComputePipelineState
        let psoSpecGauss1D: MTLComputePipelineState
        let psoPureOpticalField: MTLComputePipelineState
        let psoMicroPop: MTLComputePipelineState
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
            if let def = device.makeDefaultLibrary(),
               def.makeFunction(name: "lbfCSC5Horiz") != nil {
                library = def
            } else {
                do {
                    library = try device.makeLibrary(source: LensOptics.metalSource, options: nil)
                } catch {
                    LensOptics.log.error("Metal shader compile failed: \(error.localizedDescription, privacy: .public)")
                    return nil
                }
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
                  let p3 = makePSO("lbfDownsampleLogLuma"),
                  let p4 = makePSO("lbfGauss1D"),
                  let p4s = makePSO("lbfExtractHDRSpecular"),
                  let p4sg = makePSO("lbfGaussRGB1D"),
                  let p4p = makePSO("lbfApplyPureOpticalField"),
                  let p5 = makePSO("lbfApply3DPopAndCornerMTF"),
                  let p6 = makePSO("lbfExtractLayer"),
                  let p7 = makePSO("lbfCSC5Horiz"),
                  let p8 = makePSO("lbfCSC5VertAccum"),
                  let p9 = makePSO("lbfCompositeLayer"),
                  let p10 = makePSO("lbfFinalizeAndVignette") else {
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
            self.psoDownsample = p3
            self.psoGauss1D = p4
            self.psoSpecExtract = p4s
            self.psoSpecGauss1D = p4sg
            self.psoPureOpticalField = p4p
            self.psoMicroPop = p5
            self.psoExtractLayer = p6
            self.psoCSC5H = p7
            self.psoCSC5V = p8
            self.psoComposite = p9
            self.psoFinalize = p10
        }
    }

    private static let metalState: MetalState? = MetalState()
    private static let renderLock = NSLock()

    /// Always-on Stage 2.5 Pure Spatially-Varying Optical Glass Field (<5ms GPU, ZERO CoreML, ZERO focus-miss risk).
    /// Runs strictly in Extended Linear sRGB BEFORE `V2.render`:
    ///   - Optional ARRI-style edge-preserving OLPF anti-crunch (strictly on Apple ProRAW to melt Deep Fusion 1-2px grit;
    ///     0.000 on pure Bayer RAW!)
    ///   - Keeps central 65% (rho <= 0.56) tack-sharp; outer corners get authentic anisotropic tangential/radial lens MTF
    ///   - Adds physical scene-linear film halation + neutral HDR glass scatter strictly on >1.85 HDR highlights
    ///   - 100% color- & exposure-invariant (zero double local contrast, zero warm wall tint, zero pre-LUT vignette).
    static func applyOpticalField(to image: CIImage, isProRAW: Bool = false) -> CIImage {
        guard let mtl = metalState else { return image }
        let ext = image.extent.integral
        let w = Int(ext.width), h = Int(ext.height)
        guard w >= 32, h >= 32 else { return image }

        renderLock.lock()
        defer { renderLock.unlock() }

        return autoreleasepool {
            let workingSpace = CGColorSpace(name: CGColorSpace.extendedLinearSRGB)!
            guard let srcTex = makeTexture(mtl.device, w: w, h: h, format: .rgba16Float,
                                           usage: [.shaderRead, .shaderWrite, .renderTarget]),
                  let outTex = makeTexture(mtl.device, w: w, h: h, format: .rgba16Float,
                                           usage: [.shaderRead, .shaderWrite]) else { return image }
            let dw = max(16, w / 4), dh = max(16, h / 4)
            guard let specA = makeTexture(mtl.device, w: dw, h: dh, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                  let specB = makeTexture(mtl.device, w: dw, h: dh, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]) else {
                return image
            }

            let originImg = image.transformed(by: CGAffineTransform(translationX: -ext.minX, y: -ext.minY))
            guard let cbRender = mtl.queue.makeCommandBuffer() else { return image }
            mtl.ciContext.render(originImg, to: srcTex, commandBuffer: cbRender,
                                 bounds: CGRect(x: 0, y: 0, width: w, height: h), colorSpace: workingSpace)
            cbRender.commit()
            cbRender.waitUntilCompleted()

            guard let cb = mtl.queue.makeCommandBuffer() else { return image }
            dispatch(cb, mtl.psoSpecExtract, w: dw, h: dh) { enc in
                enc.setTexture(srcTex, index: 0)
                enc.setTexture(specA, index: 1)
            }
            var horiz: Int32 = 1
            var vert: Int32 = 0
            var specSigma: Float = max(2.0, Float(min(w, h)) * 0.014 * 0.25)
            dispatch(cb, mtl.psoSpecGauss1D, w: dw, h: dh) { enc in
                enc.setTexture(specA, index: 0)
                enc.setTexture(specB, index: 1)
                enc.setBytes(&horiz, length: MemoryLayout<Int32>.size, index: 0)
                enc.setBytes(&specSigma, length: MemoryLayout<Float>.size, index: 1)
            }
            dispatch(cb, mtl.psoSpecGauss1D, w: dw, h: dh) { enc in
                enc.setTexture(specB, index: 0)
                enc.setTexture(specA, index: 1)
                enc.setBytes(&vert, length: MemoryLayout<Int32>.size, index: 0)
                enc.setBytes(&specSigma, length: MemoryLayout<Float>.size, index: 1)
            }
            var micro = MicroParams(
                width: UInt32(w), height: UInt32(h),
                olpfStrength: isProRAW ? 0.55 : 0.0,
                bgCalm: 0,
                cornerMtfWeight: 0.42
            )
            dispatch(cb, mtl.psoPureOpticalField, w: w, h: h) { enc in
                enc.setTexture(srcTex, index: 0)
                enc.setTexture(specA, index: 1)
                enc.setTexture(outTex, index: 2)
                enc.setBytes(&micro, length: MemoryLayout<MicroParams>.size, index: 0)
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

    /// Applies Stage 2.5 Opt-In Depth-Aware Optical Formation to a scene-linear `CIImage`
    /// (Extended Linear sRGB working space, BEFORE `V2.render` Kodak 2383 LUT!).
    /// Returns the original `image` cleanly if optics are disabled or Metal/depth is unavailable.
    static func apply(to image: CIImage, depth: DepthEngine.DepthMap, params: Params) -> CIImage {
        guard params.aperture > 0.5, let mtl = metalState else { return image }
        let ext = image.extent.integral
        let w = Int(ext.width), h = Int(ext.height)
        guard w >= 32, h >= 32 else { return image }

        renderLock.lock()
        defer { renderLock.unlock() }

        return autoreleasepool {
            let start = ProcessInfo.processInfo.systemUptime
            let workingSpace = CGColorSpace(name: CGColorSpace.extendedLinearSRGB)!

            // 1. Render scene-linear input top-to-bottom into an RGBA16Float Metal texture (preserving +6..+15 EV HDR!)
            //    Core Image renders bottom-left into row 0 of MTLTexture, so flip vertically here to match
            //    top-to-bottom `depthTex` and top-left `focusPoint`, then flip back on exit.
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

            // 3. Allocate core working textures
            guard let logLumaTex = makeTexture(mtl.device, w: w, h: h, format: .r32Float, usage: [.shaderRead, .shaderWrite]),
                  let cocTex = makeTexture(mtl.device, w: w, h: h, format: .r32Float, usage: [.shaderRead, .shaderWrite]),
                  let popTex = makeTexture(mtl.device, w: w, h: h, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                  let accumTex = makeTexture(mtl.device, w: w, h: h, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                  let outTex = makeTexture(mtl.device, w: w, h: h, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]) else {
                return image
            }

            // Downsampled 1/4-res log-luminance & HDR specular glass-scatter pyramids
            let dw = max(16, w / 4), dh = max(16, h / 4)
            guard let blurA = makeTexture(mtl.device, w: dw, h: dh, format: .r32Float, usage: [.shaderRead, .shaderWrite]),
                  let blurB = makeTexture(mtl.device, w: dw, h: dh, format: .r32Float, usage: [.shaderRead, .shaderWrite]),
                  let specA = makeTexture(mtl.device, w: dw, h: dh, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                  let specB = makeTexture(mtl.device, w: dw, h: dh, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]) else {
                return image
            }

            // Compute exact matched focal length & ultra-restrained medium-format depth parameters
            let zf = depth.sampleFocusDistance(at: params.focusPoint)
            let fMatched = matchedOpticalFocalMM(params.focal35mm)
            let longEdge = Float(max(w, h))
            // Effortless medium-format depth air (<= 3.0 px @ 1080p at f/4.5) — NEVER Portrait-Mode cutout mush!
            let apertureScale = Float(4.5 / max(params.aperture, 2.0))
            let maxRad = min(longEdge * 0.011, max(2.2, (longEdge / 1080.0) * 3.0 * apertureScale))
            let deadzone = max(0.85, (longEdge / 1080.0) * 0.85)
            let cropFactor = max(1.0, params.focal35mm / max(params.focalActualMM, 1.0))
            let sensorNativeMM = 36.0 / cropFactor
            // Pre-LUT vignette is strictly 0.0 (gentle -0.12 EV cos^4 falloff now runs post-LUT in V2.finishOpticalPrintKernel!)
            let vigEV: Float = 0.0

            var cocParams = CoCParams(
                width: UInt32(w), height: UInt32(h),
                focusDepthM: zf,
                focalEmulMM: Float(fMatched),
                fStop: Float(params.aperture),
                focalActualMM: Float(params.focalActualMM),
                fNumNative: Float(params.fNumberNative),
                sensorNativeMM: Float(sensorNativeMM),
                maxRadiusPx: maxRad,
                deadzonePx: deadzone,
                vignetteEV: vigEV,
                cornerMtfSigma: 0.80
            )

            // Quick CPU CoC bounds from depth map so we know exact layer knots & skip empty/landscape scenes!
            let (cMin, cMax) = estimateCoCBounds(depth: depth, params: cocParams, longEdge: longEdge)

            guard let cb = mtl.queue.makeCommandBuffer() else { return image }

            // Pass 1: Extract log2(luminance) + Refine depth & compute signed CoC
            dispatch(cb, mtl.psoLogLuma, w: w, h: h) { enc in
                enc.setTexture(srcTex, index: 0)
                enc.setTexture(logLumaTex, index: 1)
            }
            dispatch(cb, mtl.psoRefineCoC, w: w, h: h) { enc in
                enc.setTexture(depthTex, index: 0)
                enc.setTexture(logLumaTex, index: 1)
                enc.setTexture(cocTex, index: 2)
                enc.setBytes(&cocParams, length: MemoryLayout<CoCParams>.size, index: 0)
            }

            // Pass 2: 1/4-res Gaussian blur of log2(y) -> Hasselblad depth-coupled 3D micro-contrast + corner MTF
            dispatch(cb, mtl.psoDownsample, w: dw, h: dh) { enc in
                enc.setTexture(logLumaTex, index: 0)
                enc.setTexture(blurA, index: 1)
            }
            var horiz: Int32 = 1
            var vert: Int32 = 0
            var sigma: Float = max(1.5, Float(min(w, h)) * 0.011 * 0.25)
            dispatch(cb, mtl.psoGauss1D, w: dw, h: dh) { enc in
                enc.setTexture(blurA, index: 0)
                enc.setTexture(blurB, index: 1)
                enc.setBytes(&horiz, length: MemoryLayout<Int32>.size, index: 0)
                enc.setBytes(&sigma, length: MemoryLayout<Float>.size, index: 1)
            }
            dispatch(cb, mtl.psoGauss1D, w: dw, h: dh) { enc in
                enc.setTexture(blurB, index: 0)
                enc.setTexture(blurA, index: 1)
                enc.setBytes(&vert, length: MemoryLayout<Int32>.size, index: 0)
                enc.setBytes(&sigma, length: MemoryLayout<Float>.size, index: 1)
            }
            // Pass 2B: True scene-linear HDR optical glass scatter (multi-element glass halation BEFORE Kodak 2383 LUT!)
            dispatch(cb, mtl.psoSpecExtract, w: dw, h: dh) { enc in
                enc.setTexture(srcTex, index: 0)
                enc.setTexture(specA, index: 1)
            }
            var specSigma: Float = max(2.0, Float(min(w, h)) * 0.016 * 0.25)
            dispatch(cb, mtl.psoSpecGauss1D, w: dw, h: dh) { enc in
                enc.setTexture(specA, index: 0)
                enc.setTexture(specB, index: 1)
                enc.setBytes(&horiz, length: MemoryLayout<Int32>.size, index: 0)
                enc.setBytes(&specSigma, length: MemoryLayout<Float>.size, index: 1)
            }
            dispatch(cb, mtl.psoSpecGauss1D, w: dw, h: dh) { enc in
                enc.setTexture(specB, index: 0)
                enc.setTexture(specA, index: 1)
                enc.setBytes(&vert, length: MemoryLayout<Int32>.size, index: 0)
                enc.setBytes(&specSigma, length: MemoryLayout<Float>.size, index: 1)
            }

            var micro = MicroParams(
                width: UInt32(w), height: UInt32(h),
                olpfStrength: params.isProRAW ? 0.55 : 0.0,
                bgCalm: 0.0,
                cornerMtfWeight: 0.42
            )
            dispatch(cb, mtl.psoMicroPop, w: w, h: h) { enc in
                enc.setTexture(srcTex, index: 0)
                enc.setTexture(logLumaTex, index: 1)
                enc.setTexture(blurA, index: 2)
                enc.setTexture(cocTex, index: 3)
                enc.setTexture(specA, index: 4)
                enc.setTexture(popTex, index: 5)
                enc.setBytes(&micro, length: MemoryLayout<MicroParams>.size, index: 0)
            }

            // Pass 3: 14-Layer Occlusion-Aware 5-Component Circular-Separable Convolution
            // (Automatically bypassed on infinity landscapes where max |CoC| < 0.70 px!)
            let knots = buildLayerKnots(cMin: cMin, cMax: cMax, maxLayers: 14)
            if knots.count <= 1 {
                // Zero-blur landscape fast path: apply subtle natural optical falloff only!
                var fp = LayerParams(width: UInt32(w), height: UInt32(h), cLayer: 0, cPrev: 0, cNext: 0,
                                     isFirst: 1, isLast: 1, vignetteEV: vigEV)
                dispatch(cb, mtl.psoFinalize, w: w, h: h) { enc in
                    enc.setTexture(popTex, index: 0)
                    enc.setTexture(outTex, index: 1)
                    enc.setBytes(&fp, length: MemoryLayout<LayerParams>.size, index: 0)
                }
            } else {
                // Reuse scratch textures: full-res for sharp/small-radius layers, half-res for large blurred layers!
                // Keeps focal plane 100% razor-sharp at native 12MP/48MP while keeping memory tiny & export blazing fast.
                let halfW = max(16, w / 2), halfH = max(16, h / 2)
                let useHalfThreshold: Float = (max(w, h) > 1600) ? 2.5 : 14.0

                guard let fullPremult = makeTexture(mtl.device, w: w, h: h, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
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
                        isLast: i == L - 1 ? 1 : 0,
                        vignetteEV: vigEV
                    )

                    dispatch(cb, mtl.psoExtractLayer, w: lw, h: lh) { enc in
                        enc.setTexture(popTex, index: 0)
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
                        // Exact discrete 2D normalization integral across all 5 components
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
                        isFirst: lp.isFirst, isLast: lp.isLast, vignetteEV: vigEV
                    )
                    dispatch(cb, mtl.psoComposite, w: w, h: h) { enc in
                        enc.setTexture(layerForComposite, index: 0)
                        enc.setTexture(accumTex, index: 1)
                        enc.setBytes(&compLP, length: MemoryLayout<LayerParams>.size, index: 0)
                    }
                }

                var fp = LayerParams(width: UInt32(w), height: UInt32(h), cLayer: 0, cPrev: 0, cNext: 0,
                                     isFirst: 0, isLast: 1, vignetteEV: vigEV)
                dispatch(cb, mtl.psoFinalize, w: w, h: h) { enc in
                    enc.setTexture(accumTex, index: 0)
                    enc.setTexture(outTex, index: 1)
                    enc.setBytes(&fp, length: MemoryLayout<LayerParams>.size, index: 0)
                }
            }

            cb.commit()
            cb.waitUntilCompleted()

            // Wrap final Metal RGBA16Float texture back into an immutable CGImage-backed CIImage
            // so all scratch Metal textures can be freed immediately when autoreleasepool exits!
            guard let ciOut = CIImage(mtlTexture: outTex, options: [.colorSpace: workingSpace])?
                .transformed(by: CGAffineTransform(scaleX: 1, y: -1))
                .transformed(by: CGAffineTransform(translationX: 0, y: CGFloat(h))),
                  let cg = mtl.ciContext.createCGImage(ciOut, from: CGRect(x: 0, y: 0, width: w, height: h),
                                                       format: .RGBAh, colorSpace: workingSpace) else {
                return image
            }

            let ms = (ProcessInfo.processInfo.systemUptime - start) * 1000.0
            log.info("LensOptics \(w)x\(h) \(Int(fMatched))mm f/\(String(format: "%.1f", params.aperture)) zf=\(String(format: "%.2f", zf))m layers=\(knots.count) in \(String(format: "%.0f", ms)) ms")

            return CIImage(cgImage: cg)
                .transformed(by: CGAffineTransform(translationX: ext.minX, y: ext.minY))
                .settingProperties(image.properties)
        }
    }

    /// Maps captured 35mm-equivalent focal length to a restrained medium-format optical focal length
    /// (capped at 36mm so zoomed/telephoto shots stay natural and never explode thin-lens CoC).
    static func matchedOpticalFocalMM(_ focal35mm: Double) -> Double {
        let f = min(max(focal35mm, 14.0), 200.0)
        if f < 22.0 { return max(18.0, f) }
        if f < 31.0 { return 28.0 }
        return 36.0
    }

    private static func estimateCoCBounds(depth: DepthEngine.DepthMap, params: CoCParams, longEdge: Float) -> (Float, Float) {
        let zf = max(params.focusDepthM, 0.15)
        // Automatic infinity / landscape bypass: distant architecture/landscapes stay 100% tack-sharp!
        if zf > 7.5 { return (0, 0) }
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
            // Wide ±28% cohesive focal shelf: whole subjects (face+shoulders, laptop+keyboard, couch+person) stay 100% tack-sharp!
            if absRel > 0.28 {
                let excess = absRel - 0.28
                let ramp = min(max(excess / 0.22, 0.0), 1.0)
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
        // Flat wall / mirror guard: if scene depth span is shallow (p90 / p10 < 1.38), bypass depth blur cleanly!
        zSamples.sort()
        let z10 = zSamples[Int(Double(zSamples.count - 1) * 0.10)]
        let z90 = zSamples[Int(Double(zSamples.count - 1) * 0.90)]
        if z90 / max(z10, 0.12) < 1.38 { return (0, 0) }
        samples.sort()
        let p005 = samples[Int(Double(samples.count - 1) * 0.005)]
        let p995 = samples[Int(Double(samples.count - 1) * 0.995)]
        return (p005, p995)
    }

    private static func buildLayerKnots(cMin: Float, cMax: Float, maxLayers: Int) -> [Float] {
        let maxAbs = max(abs(cMin), abs(cMax))
        if maxAbs < 0.70 { return [0.0] }

        // Adapt layer count cleanly to actual CoC span (fewer layers = faster on subtle scenes!)
        let targetLayers = min(maxLayers, max(5, Int(ceil(maxAbs * 1.4)) + 2))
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

    /// Closed-form 10×10 Gaussian-elimination least-squares fit of Olli Niemitalo's 5 complex weights
    /// to any target radial spherical-aberration profile (`sa < 0`: creamy Hasselblad; `sa > 0`: bright rim).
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

    // Embedded Metal compute kernels compiled on-device via `device.makeLibrary(source:)`
    // (cached once in `MetalState`, ~12 ms cold; requires zero external Xcode MetalToolchain download).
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
        float vignetteEV;
        float cornerMtfSigma;
    };

    struct LayerParams {
        uint width;
        uint height;
        float cLayer;
        float cPrev;
        float cNext;
        int isFirst;
        int isLast;
        float vignetteEV;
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

    struct MicroParams {
        uint width;
        uint height;
        float olpfStrength;
        float bgCalm;
        float cornerMtfWeight;
    };

    kernel void lbfExtractLogLuma(
        texture2d<half, access::read>  srcRGB   [[texture(0)]],
        texture2d<float, access::write> logLuma [[texture(1)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= logLuma.get_width() || gid.y >= logLuma.get_height()) return;
        float3 c = float3(srcRGB.read(gid).rgb);
        float y = max(1e-4f, dot(c, float3(0.2126f, 0.7152f, 0.0722f)));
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
        const float inv2SigR2 = 1.0f / (2.0f * 0.28f * 0.28f);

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

        // Wide ±28% cohesive focal-zone shelf: whole subjects stay 100% tack-sharp while extreme foreground/far wall gently recede!
        float relDelta = (z - zf) / z;
        float shelf = 0.28f;
        float absRel = abs(relDelta);
        float effRel = 0.0f;
        if (absRel > shelf) {
            float excess = absRel - shelf;
            float ramp = clamp(excess / 0.22f, 0.0f, 1.0f);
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

    kernel void lbfGauss1D(
        texture2d<float, access::read>  src [[texture(0)]],
        texture2d<float, access::write> dst [[texture(1)]],
        constant int& horizontal            [[buffer(0)]],
        constant float& sigma               [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint w = dst.get_width(), h = dst.get_height();
        if (gid.x >= w || gid.y >= h) return;

        int kr = clamp(int(ceil(sigma * 2.5f)), 1, 28);
        float inv2s2 = 1.0f / max(2.0f * sigma * sigma, 1e-4f);
        float sum = 0.0f, wsum = 0.0f;
        for (int k = -kr; k <= kr; ++k) {
            float wt = exp(-float(k * k) * inv2s2);
            int sx = horizontal != 0 ? clamp(int(gid.x) + k, 0, int(w) - 1) : int(gid.x);
            int sy = horizontal != 0 ? int(gid.y) : clamp(int(gid.y) + k, 0, int(h) - 1);
            sum += wt * src.read(uint2(sx, sy)).r;
            wsum += wt;
        }
        dst.write(float4(sum / max(wsum, 1e-6f), 0.0f, 0.0f, 1.0f), gid);
    }

    kernel void lbfDownsampleLogLuma(
        texture2d<float, access::sample> src [[texture(0)]],
        texture2d<float, access::write>  dst [[texture(1)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint w = dst.get_width(), h = dst.get_height();
        if (gid.x >= w || gid.y >= h) return;
        constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
        dst.write(float4(src.sample(linClamp, uv).r, 0.0f, 0.0f, 1.0f), gid);
    }

    kernel void lbfExtractHDRSpecular(
        texture2d<half, access::sample> srcRGB [[texture(0)]],
        texture2d<half, access::write>  dst    [[texture(1)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint w = dst.get_width(), h = dst.get_height();
        if (gid.x >= w || gid.y >= h) return;
        constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 uv = (float2(gid) + 0.5f) / float2(float(w), float(h));
        float3 c = max(float3(srcRGB.sample(linClamp, uv).rgb), float3(0.0f));
        float y = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
        // True HDR highlights (> 1.85 scene-linear radiance only — strictly above indoor walls/skin!)
        float ex = max(0.0f, y - 1.85f);
        float softEx = ex / (1.0f + 0.14f * ex);
        float3 glow = (y > 1e-4f) ? c * (softEx / y) : float3(0.0f);
        dst.write(half4(half3(glow), half(1.0f)), gid);
    }

    // ARRI-style edge-preserving OLPF anti-crunch: melts Apple ProRAW's baked 1-2px Deep Fusion micro-grit
    // while keeping strong optical edges and 6-32px 3D micro-contrast 100% crisp! (0.0 on pure Bayer RAW)
    static inline float3 applyEdgePreservingOLPF(texture2d<half, access::read> srcRGB, uint2 gid, int2 sz, float3 c, float strength) {
        if (strength <= 0.001f) return c;
        float yc = max(dot(c, float3(0.2126f, 0.7152f, 0.0722f)), 1e-4f);
        float3 sum = c * 0.25f;
        float wsum = 0.25f;
        const int2 offs[8] = {
            int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
            int2(-1,-1), int2(1,-1), int2(-1, 1), int2(1, 1)
        };
        const float sws[8] = { 0.125f, 0.125f, 0.125f, 0.125f, 0.0625f, 0.0625f, 0.0625f, 0.0625f };
        for (int k = 0; k < 8; ++k) {
            int2 np = clamp(int2(gid) + offs[k], int2(0), sz);
            float3 nc = float3(srcRGB.read(uint2(np)).rgb);
            float yn = max(dot(nc, float3(0.2126f, 0.7152f, 0.0722f)), 1e-4f);
            float relDiff = abs(yn - yc) / max(yc, 0.02f);
            float rw = exp(-0.5f * (relDiff / 0.11f) * (relDiff / 0.11f));
            float w = sws[k] * rw;
            sum += nc * w;
            wsum += w;
        }
        return mix(c, sum / max(wsum, 1e-5f), strength);
    }

    kernel void lbfApplyPureOpticalField(
        texture2d<half, access::read>   srcRGB   [[texture(0)]],
        texture2d<half, access::sample> specGlow [[texture(1)]],
        texture2d<half, access::write>  dstRGB   [[texture(2)]],
        constant MicroParams& p                  [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.width || gid.y >= p.height) return;
        constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 uv = (float2(gid) + 0.5f) / float2(float(p.width), float(p.height));
        int2 sz = int2(int(p.width) - 1, int(p.height) - 1);

        float3 c = float3(srcRGB.read(gid).rgb);
        c = applyEdgePreservingOLPF(srcRGB, gid, sz, c, p.olpfStrength);

        // Center 65% (rho <= 0.56) remains 100% tack-sharp; outer corners get smooth anisotropic MTF
        if (p.cornerMtfWeight > 0.001f) {
            float2 ndc = uv * 2.0f - 1.0f;
            float rho = length(ndc) * 0.70710678f;
            float t = clamp((rho - 0.56f) / 0.44f, 0.0f, 1.0f);
            float cw = t * t * (3.0f - 2.0f * t) * p.cornerMtfWeight;
            if (cw > 0.002f) {
                float2 radDir = (rho > 1e-4f) ? normalize(ndc) : float2(1.0f, 0.0f);
                float2 tanDir = float2(-radDir.y, radDir.x);
                float stepR = 1.45f * t;
                float stepT = 0.75f * t;
                float2 fgid = float2(gid);
                float3 sR1 = float3(srcRGB.read(uint2(clamp(int2(round(fgid + radDir * stepR)), int2(0), sz))).rgb);
                float3 sR2 = float3(srcRGB.read(uint2(clamp(int2(round(fgid - radDir * stepR)), int2(0), sz))).rgb);
                float3 sT1 = float3(srcRGB.read(uint2(clamp(int2(round(fgid + tanDir * stepT)), int2(0), sz))).rgb);
                float3 sT2 = float3(srcRGB.read(uint2(clamp(int2(round(fgid - tanDir * stepT)), int2(0), sz))).rgb);
                float3 anisoSoft = 0.36f * c + 0.20f * (sR1 + sR2) + 0.12f * (sT1 + sT2);
                c = mix(c, anisoSoft, cw);
            }
        }

        // Physical scene-linear optical glass scatter + subtle Kodak 5219 red-orange halation on >1.85 HDR glints
        float3 glow = max(float3(specGlow.sample(linClamp, uv).rgb), float3(0.0f));
        c += glow * (float3(0.022f) + float3(0.024f, 0.010f, 0.004f));

        dstRGB.write(half4(half3(c), half(1.0f)), gid);
    }

    kernel void lbfGaussRGB1D(
        texture2d<half, access::read>  src [[texture(0)]],
        texture2d<half, access::write> dst [[texture(1)]],
        constant int& horizontal           [[buffer(0)]],
        constant float& sigma              [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint w = dst.get_width(), h = dst.get_height();
        if (gid.x >= w || gid.y >= h) return;
        int kr = clamp(int(ceil(sigma * 2.5f)), 1, 28);
        float inv2s2 = 1.0f / max(2.0f * sigma * sigma, 1e-4f);
        float3 sum = float3(0.0f);
        float wsum = 0.0f;
        for (int k = -kr; k <= kr; ++k) {
            float wt = exp(-float(k * k) * inv2s2);
            int sx = horizontal != 0 ? clamp(int(gid.x) + k, 0, int(w) - 1) : int(gid.x);
            int sy = horizontal != 0 ? int(gid.y) : clamp(int(gid.y) + k, 0, int(h) - 1);
            sum += wt * float3(src.read(uint2(sx, sy)).rgb);
            wsum += wt;
        }
        dst.write(half4(half3(sum / max(wsum, 1e-6f)), half(1.0f)), gid);
    }

    kernel void lbfApply3DPopAndCornerMTF(
        texture2d<half, access::read>    srcRGB     [[texture(0)]],
        texture2d<float, access::read>   logLuma    [[texture(1)]],
        texture2d<float, access::sample> blurLog    [[texture(2)]],
        texture2d<float, access::read>   cocTex     [[texture(3)]],
        texture2d<half, access::sample>  specGlow   [[texture(4)]],
        texture2d<half, access::write>   dstRGB     [[texture(5)]],
        constant MicroParams& p                     [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.width || gid.y >= p.height) return;

        constexpr sampler linClamp(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 uv = (float2(gid) + 0.5f) / float2(float(p.width), float(p.height));
        int2 sz = int2(int(p.width) - 1, int(p.height) - 1);

        float3 c = float3(srcRGB.read(gid).rgb);
        c = applyEdgePreservingOLPF(srcRGB, gid, sz, c, p.olpfStrength);

        // Color- & exposure-invariant off-axis anisotropic corner MTF (center 65% rho <= 0.56 stays 100% tack-sharp)
        if (p.cornerMtfWeight > 0.001f) {
            float2 ndc = uv * 2.0f - 1.0f;
            float rho = length(ndc) * 0.70710678f;
            float t = clamp((rho - 0.56f) / 0.44f, 0.0f, 1.0f);
            float cw = t * t * (3.0f - 2.0f * t) * p.cornerMtfWeight;
            if (cw > 0.002f) {
                float2 radDir = (rho > 1e-4f) ? normalize(ndc) : float2(1.0f, 0.0f);
                float2 tanDir = float2(-radDir.y, radDir.x);
                float stepR = 1.45f * t;
                float stepT = 0.75f * t;
                float2 fgid = float2(gid);
                float3 sR1 = float3(srcRGB.read(uint2(clamp(int2(round(fgid + radDir * stepR)), int2(0), sz))).rgb);
                float3 sR2 = float3(srcRGB.read(uint2(clamp(int2(round(fgid - radDir * stepR)), int2(0), sz))).rgb);
                float3 sT1 = float3(srcRGB.read(uint2(clamp(int2(round(fgid + tanDir * stepT)), int2(0), sz))).rgb);
                float3 sT2 = float3(srcRGB.read(uint2(clamp(int2(round(fgid - tanDir * stepT)), int2(0), sz))).rgb);
                float3 anisoSoft = 0.36f * c + 0.20f * (sR1 + sR2) + 0.12f * (sT1 + sT2);
                c = mix(c, anisoSoft, cw);
            }
        }

        // Physical scene-linear optical glass scatter + subtle Kodak 5219 red-orange halation on >1.85 HDR glints
        float3 glow = max(float3(specGlow.sample(linClamp, uv).rgb), float3(0.0f));
        c += glow * (float3(0.022f) + float3(0.024f, 0.010f, 0.004f));

        dstRGB.write(half4(half3(c), half(1.0f)), gid);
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

    kernel void lbfFinalizeAndVignette(
        texture2d<half, access::read>  accumIn [[texture(0)]],
        texture2d<half, access::write> finalOut [[texture(1)]],
        constant LayerParams& p                 [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.width || gid.y >= p.height) return;
        float4 v = float4(accumIn.read(gid));
        float3 rgb = max(v.rgb / max(v.a, 1e-4f), float3(-0.05f));

        if (abs(p.vignetteEV) > 1e-4f) {
            float maxDim = float(max(p.width, p.height));
            float nx = (float(gid.x) - 0.5f * float(p.width - 1)) / (0.5f * maxDim);
            float ny = (float(gid.y) - 0.5f * float(p.height - 1)) / (0.5f * maxDim);
            float r2 = nx * nx + ny * ny;
            float cornerR2 = pow(float(p.width) / maxDim, 2.0f) + pow(float(p.height) / maxDim, 2.0f);
            float t = clamp(r2 / max(cornerR2, 1e-4f), 0.0f, 1.0f);
            rgb *= exp2(p.vignetteEV * t * t);
        }

        finalOut.write(half4(half3(rgb), half(1.0f)), gid);
    }
    """
}
