// =============================================================================
// BetterCam Definitive (v18 Cinema Drama) — Adaptive Colorist Brain
// =============================================================================
// Pure-Swift + Accelerate vDSP 32->64->64->10 Resolve Controller MLP,
// Core ML SegFormer-B0 sky segmentation (`SkySegmentationEngine`),
// Apple Vision person segmentation (`PersonSegmentationEngine`),
// exact 32-scope photometric/semantic analyzer + baked print-engine CPU
// evaluator + surgical drama triggers + post-print `darkK` solver
// (`V18SceneAnalyzer`), and ~12 Hz async viewfinder planner
// (`LiveGradingPlanner`).
// =============================================================================

import Foundation
import Metal
import simd
#if canImport(CoreML)
import CoreML
#endif
#if canImport(Accelerate)
import Accelerate
#endif
#if canImport(CoreVideo)
import CoreVideo
#endif
#if canImport(CoreGraphics)
import CoreGraphics
#endif
#if canImport(Vision)
import Vision
#endif
#if canImport(os)
import os
#endif

// MARK: - Capture Metadata Contract (Preserved for System B / System C)

public struct CaptureMetadataV10: Equatable, Sendable {
    public var iso: Float
    public var exposureTimeSeconds: Double
    public var apertureF: Float
    public var asShotCCT: Float
    public var asShotTint: Float
    public var baselineExposureEV: Float
    public var captureBiasEV: Float
    public var isProRAW: Bool
    public var focalLength35mm: Float
    public var cropFactor: Float
    public var brightnessValueBV: Float? // EXIF APEX BrightnessValue (BV ≈ EV100 - 5.0)

    public init(
        iso: Float = 100,
        exposureTimeSeconds: Double = 1.0 / 125.0,
        apertureF: Float = 1.78,
        asShotCCT: Float = 5500,
        asShotTint: Float = 0,
        baselineExposureEV: Float = 0,
        captureBiasEV: Float = 0,
        isProRAW: Bool = true,
        focalLength35mm: Float = 24,
        cropFactor: Float = 1.0,
        brightnessValueBV: Float? = nil
    ) {
        self.iso = iso
        self.exposureTimeSeconds = exposureTimeSeconds
        self.apertureF = apertureF
        self.asShotCCT = asShotCCT
        self.asShotTint = asShotTint
        self.baselineExposureEV = baselineExposureEV
        self.captureBiasEV = captureBiasEV
        self.isProRAW = isProRAW
        self.focalLength35mm = focalLength35mm
        self.cropFactor = cropFactor
        self.brightnessValueBV = brightnessValueBV
    }

    /// Physical scene illuminance EV100 = log2(N^2 / t) - log2(ISO / 100), anchored by EXIF BV when present.
    /// Invariant to System A's shutter-vs-ISO motion-freezing choices.
    public var physicalEV100: Float {
        let n = max(Double(apertureF), 0.7)
        let t = max(exposureTimeSeconds, 1e-6)
        let i = max(Double(iso), 12.0)
        let evExp = Float(log2((n * n) / t) - log2(i / 100.0))
        if let bv = brightnessValueBV, bv.isFinite {
            return min(evExp, bv + 5.0)
        }
        return evExp
    }
}

// MARK: - Internal Color & Math Helpers

enum V18Math {
    static let luma709 = SIMD3<Float>(0.2126, 0.7152, 0.0722)

    @inline(__always)
    static func clamp(_ x: Float, _ lo: Float, _ hi: Float) -> Float {
        max(lo, min(hi, x))
    }

    @inline(__always)
    static func clamp3(_ v: SIMD3<Float>, _ lo: Float, _ hi: Float) -> SIMD3<Float> {
        SIMD3<Float>(clamp(v.x, lo, hi), clamp(v.y, lo, hi), clamp(v.z, lo, hi))
    }

    @inline(__always)
    static func mix(_ a: Float, _ b: Float, _ t: Float) -> Float {
        a + (b - a) * t
    }

    @inline(__always)
    static func smoothstep(_ e0: Float, _ e1: Float, _ x: Float) -> Float {
        let denom = e1 - e0
        if abs(denom) < 1e-12 { return x < e0 ? 0.0 : 1.0 }
        let t = clamp((x - e0) / denom, 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)
    }

    @inline(__always)
    static func sigmoid(_ x: Float) -> Float {
        if x >= 0.0 {
            let e = expf(-x)
            return 1.0 / (1.0 + e)
        } else {
            let e = expf(x)
            return e / (1.0 + e)
        }
    }

    @inline(__always)
    static func srgbToLinearScalar(_ x: Float) -> Float {
        let c = clamp(x, 0.0, 1.0)
        if c <= 0.04045 { return c / 12.92 }
        return powf((c + 0.055) / 1.055, 2.4)
    }

    @inline(__always)
    static func linearToSRGBScalar(_ x: Float) -> Float {
        let c = max(x, 0.0)
        if c <= 0.0031308 { return c * 12.92 }
        return 1.055 * powf(c, 1.0 / 2.4) - 0.055
    }

    @inline(__always)
    static func srgbToLinear(_ v: SIMD3<Float>) -> SIMD3<Float> {
        SIMD3<Float>(
            srgbToLinearScalar(v.x),
            srgbToLinearScalar(v.y),
            srgbToLinearScalar(v.z)
        )
    }

    @inline(__always)
    static func linearToSRGB(_ v: SIMD3<Float>) -> SIMD3<Float> {
        SIMD3<Float>(
            linearToSRGBScalar(v.x),
            linearToSRGBScalar(v.y),
            linearToSRGBScalar(v.z)
        )
    }

    /// Constant-luminance containment for negative linear sRGB components.
    @inline(__always)
    static func containNonNegativeLinearSRGB(_ rgb: SIMD3<Float>) -> SIMD3<Float> {
        let r = rgb.x.isFinite ? rgb.x : 0.0
        let g = rgb.y.isFinite ? rgb.y : 0.0
        let b = rgb.z.isFinite ? rgb.z : 0.0
        let mn = min(r, min(g, b))
        if mn >= 0.0 { return SIMD3<Float>(r, g, b) }
        let y = max(0.0, r * luma709.x + g * luma709.y + b * luma709.z)
        if y <= 1e-7 { return .zero }
        let t = y / max(y - mn, 1e-7)
        return SIMD3<Float>(
            max(0.0, y + t * (r - y)),
            max(0.0, y + t * (g - y)),
            max(0.0, y + t * (b - y))
        )
    }

    /// Exact Björn Ottosson Linear sRGB -> OKLab conversion.
    @inline(__always)
    static func linearSRGBToOKLab(_ rgb: SIMD3<Float>) -> SIMD3<Float> {
        let r = max(rgb.x, 0.0)
        let g = max(rgb.y, 0.0)
        let b = max(rgb.z, 0.0)
        let l = cbrtf(max(0.0, 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b))
        let m = cbrtf(max(0.0, 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b))
        let s = cbrtf(max(0.0, 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b))
        return SIMD3<Float>(
             0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
             1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
             0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
        )
    }

    @inline(__always)
    static func percentile(_ sorted: [Float], _ q: Double) -> Float {
        guard !sorted.isEmpty else { return 0.0 }
        let pos = max(0.0, min(Double(sorted.count - 1), Double(sorted.count - 1) * q))
        let lo = Int(floor(pos))
        let hi = min(sorted.count - 1, lo + 1)
        let frac = Float(pos - Double(lo))
        return sorted[lo] + (sorted[hi] - sorted[lo]) * frac
    }

    @inline(__always)
    static func sampleBilinear(_ data: [Float], width w: Int, height h: Int, u: Float, v: Float) -> Float {
        guard w > 0, h > 0, data.count == w * h else { return 0.0 }
        let fx = clamp(u, 0.0, 1.0) * Float(max(1, w - 1))
        let fy = clamp(v, 0.0, 1.0) * Float(max(1, h - 1))
        let x0 = Int(fx)
        let y0 = Int(fy)
        let x1 = min(w - 1, x0 + 1)
        let y1 = min(h - 1, y0 + 1)
        let tx = fx - Float(x0)
        let ty = fy - Float(y0)
        let row0 = y0 * w
        let row1 = y1 * w
        let v00 = data[row0 + x0]
        let v10 = data[row0 + x1]
        let v01 = data[row1 + x0]
        let v11 = data[row1 + x1]
        let top = v00 + (v10 - v00) * tx
        let bot = v01 + (v11 - v01) * tx
        return top + (bot - top) * ty
    }

    @inline(__always)
    static func float16BitsToFloat32(_ bits: UInt16) -> Float {
        #if arch(arm64)
        return Float(Float16(bitPattern: bits))
        #else
        let sign = UInt32(bits & 0x8000) << 16
        let exp = UInt32((bits >> 10) & 0x1F)
        let frac = UInt32(bits & 0x03FF)
        if exp == 0 {
            if frac == 0 { return Float(bitPattern: sign) }
            var f = frac
            var e: Int32 = -14
            while (f & 0x0400) == 0 { f <<= 1; e -= 1 }
            f &= 0x03FF
            let fExp = UInt32(e + 127) << 23
            return Float(bitPattern: sign | fExp | (f << 13))
        } else if exp == 31 {
            return Float(bitPattern: sign | 0x7F800000 | (frac << 13))
        } else {
            let fExp = (exp + 112) << 23
            return Float(bitPattern: sign | fExp | (frac << 13))
        }
        #endif
    }

    @inline(__always)
    static func evalKnot17(_ x: Float, _ knots: [Float]) -> Float {
        guard knots.count >= 17 else { return clamp(x, 0.0, 1.0) }
        let t = clamp(x, 0.0, 1.0) * 16.0
        let i0 = min(15, max(0, Int(floorf(t))))
        let i1 = i0 + 1
        let f = t - Float(i0)
        return knots[i0] + (knots[i1] - knots[i0]) * f
    }
}

// MARK: - V18 Proxy Semantic & Depth Disparity Masks

/// Transient low-resolution spatial masks consumed by `V18SceneAnalyzer` and uploaded to Metal
/// for full-frame light sculpting (`skyND`, `depthNF`, `subjWin`, `twiArchEV`, `fgKeyEV`).
///
/// - `skyMask`: `[0, 1]` sky probability (`64x64` from `SkySegmentationEngine`).
/// - `personMask`: `[0, 1]` person matte (`64x64` viewfinder `.fast`, `128x128` still `.accurate`).
/// - `depthDisparity`: ALREADY inverted disparity (`1.0 = near`, `0.0 = far`, P5..P95 normalized).
public struct V18ProxyMasks: Sendable {
    public var skyMask: [Float]
    public var skyWidth: Int
    public var skyHeight: Int
    public var personMask: [Float]
    public var personWidth: Int
    public var personHeight: Int
    public var depthDisparity: [Float]
    public var depthWidth: Int
    public var depthHeight: Int

    public static let empty = V18ProxyMasks()

    public init(
        skyMask: [Float] = [],
        skyWidth: Int = 0,
        skyHeight: Int = 0,
        personMask: [Float] = [],
        personWidth: Int = 0,
        personHeight: Int = 0,
        depthDisparity: [Float] = [],
        depthWidth: Int = 0,
        depthHeight: Int = 0
    ) {
        self.skyMask = skyMask
        self.skyWidth = skyWidth
        self.skyHeight = skyHeight
        self.personMask = personMask
        self.personWidth = personWidth
        self.personHeight = personHeight
        self.depthDisparity = depthDisparity
        self.depthWidth = depthWidth
        self.depthHeight = depthHeight
    }

    public var hasSkyMask: Bool {
        skyWidth > 0 && skyHeight > 0 && skyMask.count == skyWidth * skyHeight
    }

    public var hasPersonMask: Bool {
        personWidth > 0 && personHeight > 0 && personMask.count == personWidth * personHeight
    }

    public var hasDepthDisparity: Bool {
        depthWidth > 0 && depthHeight > 0 && depthDisparity.count == depthWidth * depthHeight
    }

    private static let depthReadbackQueueLock = NSLock()
    private static var cachedDepthReadbackDeviceID: UInt64 = 0
    private static var cachedDepthReadbackQueue: MTLCommandQueue?

    private static func sharedDepthReadbackQueue(for device: MTLDevice) -> MTLCommandQueue? {
        depthReadbackQueueLock.withLock {
            if let q = cachedDepthReadbackQueue, cachedDepthReadbackDeviceID == device.registryID {
                return q
            }
            guard let q = device.makeCommandQueue() else { return nil }
            cachedDepthReadbackDeviceID = device.registryID
            cachedDepthReadbackQueue = q
            return q
        }
    }

    /// Reads a normalized `.r16Float` (or `.r32Float`) depth `MTLTexture` (`0.0 = near`, `1.0 = far`
    /// from `DepthTextureConverter` or `DepthEngine.DepthMap.makeNormalizedMTLTexture`), resizes
    /// bilinearly to `targetWidth x targetHeight`, converts to disparity `1.0 - val`, and applies
    /// P5..P95 normalization to `[0, 1]` (`1.0 = near`, `0.0 = far`).
    public static func extractDisparity(
        fromDepthTexture texture: MTLTexture,
        targetWidth: Int,
        targetHeight: Int
    ) -> (values: [Float], width: Int, height: Int)? {
        let srcW = texture.width
        let srcH = texture.height
        guard srcW > 0, srcH > 0, targetWidth > 0, targetHeight > 0 else { return nil }

        let readableTex: MTLTexture
        if texture.storageMode == .private {
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: texture.pixelFormat,
                width: srcW,
                height: srcH,
                mipmapped: false
            )
            desc.usage = [.shaderRead]
            desc.storageMode = .shared
            guard let staging = texture.device.makeTexture(descriptor: desc),
                  let queue = sharedDepthReadbackQueue(for: texture.device),
                  let cb = queue.makeCommandBuffer(),
                  let blit = cb.makeBlitCommandEncoder() else {
                return nil
            }
            blit.copy(
                from: texture,
                sourceSlice: 0,
                sourceLevel: 0,
                sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                sourceSize: MTLSize(width: srcW, height: srcH, depth: 1),
                to: staging,
                destinationSlice: 0,
                destinationLevel: 0,
                destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
            )
            blit.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            readableTex = staging
        } else {
            readableTex = texture
        }

        let srcCount = srcW * srcH
        var rawDepth = [Float](repeating: 0.0, count: srcCount)
        let region = MTLRegionMake2D(0, 0, srcW, srcH)

        switch readableTex.pixelFormat {
        case .r16Float:
            var halfBuf = [UInt16](repeating: 0, count: srcCount)
            halfBuf.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                readableTex.getBytes(
                    base,
                    bytesPerRow: srcW * MemoryLayout<UInt16>.size,
                    from: region,
                    mipmapLevel: 0
                )
            }
            for i in 0..<srcCount {
                rawDepth[i] = V18Math.float16BitsToFloat32(halfBuf[i])
            }
        case .r32Float:
            rawDepth.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                readableTex.getBytes(
                    base,
                    bytesPerRow: srcW * MemoryLayout<Float>.size,
                    from: region,
                    mipmapLevel: 0
                )
            }
        default:
            return nil
        }

        let dstCount = targetWidth * targetHeight
        var rawDisp = [Float](repeating: 0.5, count: dstCount)
        var validDisp: [Float] = []
        validDisp.reserveCapacity(dstCount)

        let invW = targetWidth > 1 ? 1.0 / Float(targetWidth - 1) : 0.0
        let invH = targetHeight > 1 ? 1.0 / Float(targetHeight - 1) : 0.0
        for y in 0..<targetHeight {
            let v = Float(y) * invH
            let row = y * targetWidth
            for x in 0..<targetWidth {
                let u = Float(x) * invW
                let dVal = V18Math.sampleBilinear(rawDepth, width: srcW, height: srcH, u: u, v: v)
                if dVal.isFinite {
                    let disp = V18Math.clamp(1.0 - dVal, 0.0, 1.0)
                    rawDisp[row + x] = disp
                    validDisp.append(disp)
                } else {
                    rawDisp[row + x] = 0.5
                }
            }
        }

        guard validDisp.count >= max(8, dstCount / 20) else { return nil }
        validDisp.sort()
        let p5 = V18Math.percentile(validDisp, 0.05)
        let p95 = V18Math.percentile(validDisp, 0.95)
        let span = p95 - p5

        if span > 1e-4 {
            let invSpan = 1.0 / span
            for i in 0..<dstCount {
                rawDisp[i] = V18Math.clamp((rawDisp[i] - p5) * invSpan, 0.0, 1.0)
            }
        } else {
            for i in 0..<dstCount {
                rawDisp[i] = V18Math.clamp(rawDisp[i], 0.0, 1.0)
            }
        }

        return (rawDisp, targetWidth, targetHeight)
    }
}

// MARK: - V18 Resolve Controller MLP (Pure Swift + Accelerate vDSP, Zero Core ML)

/// Evaluates the 32 -> 64 (LayerNorm+SiLU) -> 64 (SiLU) -> 10 Resolve Controller MLP
/// using `BetterCamV18Weights` and Accelerate `vDSP` in < 0.05 ms on CPU.
public enum V18ControllerMLP {

    public static func predict(scopes32: [Float]) -> V18ControllerKnobs {
        let mean = BetterCamV18Weights.mlpMean
        let std = BetterCamV18Weights.mlpStd
        let fc1W = BetterCamV18Weights.mlpFC1W
        let fc1B = BetterCamV18Weights.mlpFC1B
        let ln1W = BetterCamV18Weights.mlpLN1W
        let ln1B = BetterCamV18Weights.mlpLN1B
        let fc2W = BetterCamV18Weights.mlpFC2W
        let fc2B = BetterCamV18Weights.mlpFC2B
        let fc3W = BetterCamV18Weights.mlpFC3W
        let fc3B = BetterCamV18Weights.mlpFC3B

        // 1. Standardize 32-element scope vector: x = (s - mean) / std
        var x = [Float](repeating: 0.0, count: 32)
        for i in 0..<32 {
            let raw = i < scopes32.count ? scopes32[i] : mean[i]
            x[i] = raw.isFinite ? raw : mean[i]
        }

        var h1 = [Float](repeating: 0.0, count: 64)
        var h2 = [Float](repeating: 0.0, count: 64)
        var z  = [Float](repeating: 0.0, count: 10)

        #if canImport(Accelerate)
        // vDSP_vsub(B, 1, A, 1, C, 1, N) computes C = A - B
        var diff = [Float](repeating: 0.0, count: 32)
        vDSP_vsub(mean, 1, x, 1, &diff, 1, 32)
        // vDSP_vdiv(B, 1, A, 1, C, 1, N) computes C = A / B
        vDSP_vdiv(std, 1, diff, 1, &x, 1, 32)

        // 2. FC1: h1 = mlpFC1W [64x32] * x [32x1] + mlpFC1B [64]
        vDSP_mmul(fc1W, 1, x, 1, &h1, 1, 64, 1, 32)
        vDSP_vadd(h1, 1, fc1B, 1, &h1, 1, 64)

        // 3. LayerNorm (eps = 1e-5) with mlpLN1W / mlpLN1B
        var mu: Float = 0.0
        vDSP_meanv(h1, 1, &mu, 64)
        var negMu = -mu
        var centered = [Float](repeating: 0.0, count: 64)
        vDSP_vsadd(h1, 1, &negMu, &centered, 1, 64)
        var variance: Float = 0.0
        vDSP_measqv(centered, 1, &variance, 64)
        var invStd: Float = 1.0 / sqrtf(variance + 1e-5)
        vDSP_vsmul(centered, 1, &invStd, &h1, 1, 64)
        vDSP_vma(h1, 1, ln1W, 1, ln1B, 1, &h1, 1, 64)

        // 4. SiLU activation: h1 = h1 / (1 + exp(-h1))
        for i in 0..<64 {
            let v = h1[i]
            h1[i] = v * V18Math.sigmoid(v)
        }

        // 5. FC2: h2 = SiLU(mlpFC2W [64x64] * h1 [64x1] + mlpFC2B [64])
        vDSP_mmul(fc2W, 1, h1, 1, &h2, 1, 64, 1, 64)
        vDSP_vadd(h2, 1, fc2B, 1, &h2, 1, 64)
        for i in 0..<64 {
            let v = h2[i]
            h2[i] = v * V18Math.sigmoid(v)
        }

        // 6. FC3: z = mlpFC3W [10x64] * h2 [64x1] + mlpFC3B [10]
        vDSP_mmul(fc3W, 1, h2, 1, &z, 1, 10, 1, 64)
        vDSP_vadd(z, 1, fc3B, 1, &z, 1, 10)
        #else
        for i in 0..<32 {
            x[i] = (x[i] - mean[i]) / max(std[i], 1e-6)
        }
        for r in 0..<64 {
            var acc = fc1B[r]
            let row = r * 32
            for c in 0..<32 { acc += fc1W[row + c] * x[c] }
            h1[r] = acc
        }
        var mu: Float = 0.0
        for i in 0..<64 { mu += h1[i] }
        mu /= 64.0
        var variance: Float = 0.0
        for i in 0..<64 { let d = h1[i] - mu; variance += d * d }
        variance /= 64.0
        let invStd = 1.0 / sqrtf(variance + 1e-5)
        for i in 0..<64 {
            let v = (h1[i] - mu) * invStd * ln1W[i] + ln1B[i]
            h1[i] = v * V18Math.sigmoid(v)
        }
        for r in 0..<64 {
            var acc = fc2B[r]
            let row = r * 64
            for c in 0..<64 { acc += fc2W[row + c] * h1[c] }
            h2[r] = acc * V18Math.sigmoid(acc)
        }
        for r in 0..<10 {
            var acc = fc3B[r]
            let row = r * 64
            for c in 0..<64 { acc += fc3W[row + c] * h2[c] }
            z[r] = acc
        }
        #endif

        // 7. Exact bounded Resolve Controller activations
        return V18ControllerKnobs(
            ev: tanhf(z[0]) * 0.45,
            contrast: 0.96 + V18Math.sigmoid(z[1]) * 0.42,
            pivot: 0.13 + V18Math.sigmoid(z[2]) * 0.14,
            shLift: V18Math.sigmoid(z[3]) * 0.85,
            wbTemp: -0.03 + V18Math.sigmoid(z[4]) * 0.085,
            skyND: -V18Math.sigmoid(z[5]) * 0.80,
            depthNF: -V18Math.sigmoid(z[6]) * 0.65,
            subjWin: -0.30 + V18Math.sigmoid(z[7]) * 0.70,
            midVib: V18Math.sigmoid(z[8]) * 0.38,
            subDens: V18Math.sigmoid(z[9]) * 1.05
        )
    }
}

// MARK: - Core ML Sky Segmentation Engine (`BetterCamSkySeg`)

/// Thread-safe, lazy-loaded singleton wrapping `BetterCamSkySeg.mlmodelc` (fallback `.mlpackage`).
/// Converts linear-sRGB RGBA32F proxy -> display sRGB `[0, 1]` resized to `256x256` NCHW Float32
/// (`"srgbProxy"`) and reads `"skyProb"` `[1, 1, 64, 64]` clamped to `[0, 1]`.
public final class SkySegmentationEngine: @unchecked Sendable {
    public static let shared = SkySegmentationEngine()

    public static let inputSize: Int = 256
    public static let outputSize: Int = 64

    #if canImport(os)
    private static let log = Logger(subsystem: "bettercam", category: "skyseg")
    #endif

    private let stateLock = NSLock()
    private let loadLock = NSLock()
    private let inferLock = NSLock()
    private let explicitModelURL: URL?

    #if canImport(CoreML)
    private var cachedModel: MLModel?
    /// Reusable `[1, 3, 256, 256]` float32 input buffer (768 KB) protected by `inferLock`
    /// to eliminate per-inference heap allocation & zeroing churn.
    private var reusableInputArray: MLMultiArray?
    #endif
    private var loadAttempted: Bool = false
    private var hasTriggeredPostFirstFrameWarmup: Bool = false

    public init(explicitModelURL: URL? = nil) {
        self.explicitModelURL = explicitModelURL
    }

    public var isModelLoaded: Bool {
        stateLock.withLock {
            #if canImport(CoreML)
            return cachedModel != nil
            #else
            return false
            #endif
        }
    }

    public var isModelAvailable: Bool {
        if isModelLoaded { return true }
        return resolveModelURL() != nil
    }

    public func warm() {
        #if canImport(CoreML)
        DispatchQueue.global(qos: .background).async { [weak self] in
            _ = self?.loadModelIfNeeded()
        }
        #endif
    }

    /// One-shot post-first-viewfinder-frame warmup trigger so `BetterCamSkySeg` never
    /// competes with app launch or frame-0 Metal rendering.
    public func markFirstViewfinderFrameRendered() {
        let shouldTrigger: Bool = stateLock.withLock {
            if hasTriggeredPostFirstFrameWarmup { return false }
            hasTriggeredPostFirstFrameWarmup = true
            return true
        }
        guard shouldTrigger else { return }
        #if canImport(CoreML)
        DispatchQueue.global(qos: .background).asyncAfter(deadline: .now() + 0.3) { [weak self] in
            _ = self?.loadModelIfNeeded()
        }
        #endif
    }

    private func resolveModelURL() -> URL? {
        if let explicit = explicitModelURL, FileManager.default.fileExists(atPath: explicit.path) {
            return explicit
        }
        let bundle = Bundle.main
        if let url = bundle.url(forResource: "BetterCamSkySeg", withExtension: "mlmodelc") {
            return url
        }
        if let url = bundle.url(forResource: "BetterCamSkySeg", withExtension: "mlmodelc", subdirectory: "Models") {
            return url
        }
        if let url = bundle.url(forResource: "BetterCamSkySeg", withExtension: "mlpackage") {
            return url
        }
        if let url = bundle.url(forResource: "BetterCamSkySeg", withExtension: "mlpackage", subdirectory: "Models") {
            return url
        }
        return nil
    }

    #if canImport(CoreML)
    private func loadModelIfNeeded() -> MLModel? {
        if let existing = stateLock.withLock({ cachedModel }) {
            return existing
        }
        loadLock.lock()
        defer { loadLock.unlock() }
        let alreadyAttempted: Bool = stateLock.withLock {
            if cachedModel != nil { return true }
            if loadAttempted { return true }
            loadAttempted = true
            return false
        }
        if let existing = stateLock.withLock({ cachedModel }) {
            return existing
        }
        if alreadyAttempted { return nil }

        guard let sourceURL = resolveModelURL() else {
            return nil
        }

        // Use `.cpuAndGPU` (matching DepthEngine) to avoid 30-90s cold ANE MIL compilation stalls on launch.
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndGPU

        do {
            let compiledURL: URL
            if sourceURL.pathExtension == "mlpackage" {
                compiledURL = try MLModel.compileModel(at: sourceURL)
            } else {
                compiledURL = sourceURL
            }
            let model = try MLModel(contentsOf: compiledURL, configuration: config)
            stateLock.withLock {
                cachedModel = model
            }
            #if canImport(os)
            Self.log.info("Loaded BetterCamSkySeg from \(sourceURL.lastPathComponent, privacy: .public) (.cpuAndGPU)")
            #endif
            return model
        } catch {
            #if canImport(os)
            Self.log.error("Failed to load BetterCamSkySeg: \(error.localizedDescription, privacy: .public)")
            #endif
            return nil
        }
    }
    #endif

    /// Non-blocking viewfinder sky mask prediction: returns `nil` immediately in 0 ms if
    /// `BetterCamSkySeg` has not finished warming yet, avoiding any CoreML load stall on frames 0..N.
    public func predictSkyMaskIfReady(
        fromLinearSRGBRGBA32F pixels: [Float],
        width: Int,
        height: Int
    ) -> (mask: [Float], width: Int, height: Int)? {
        guard width > 0, height > 0, pixels.count >= width * height * 4 else {
            return nil
        }
        #if canImport(CoreML)
        guard let model = stateLock.withLock({ cachedModel }) else {
            return nil
        }
        return runInference(model: model, fromLinearSRGBRGBA32F: pixels, width: width, height: height)
        #else
        return nil
        #endif
    }

    /// Predicts a `64x64` `[0, 1]` sky probability map from a linear-sRGB RGBA32F proxy.
    /// Returns a graceful `64x64` zero mask if the model is unavailable or inference fails.
    public func predictSkyMask(
        fromLinearSRGBRGBA32F pixels: [Float],
        width: Int,
        height: Int
    ) -> (mask: [Float], width: Int, height: Int) {
        let outW = Self.outputSize
        let outH = Self.outputSize
        let zeroFallback = ([Float](repeating: 0.0, count: outW * outH), outW, outH)

        guard width > 0, height > 0, pixels.count >= width * height * 4 else {
            return zeroFallback
        }

        #if canImport(CoreML)
        guard let model = loadModelIfNeeded() else {
            return zeroFallback
        }
        return runInference(model: model, fromLinearSRGBRGBA32F: pixels, width: width, height: height)
        #else
        return zeroFallback
        #endif
    }

    #if canImport(CoreML)
    private func runInference(
        model: MLModel,
        fromLinearSRGBRGBA32F pixels: [Float],
        width: Int,
        height: Int
    ) -> (mask: [Float], width: Int, height: Int) {
        let outW = Self.outputSize
        let outH = Self.outputSize
        let zeroFallback = ([Float](repeating: 0.0, count: outW * outH), outW, outH)

        let inW = Self.inputSize
        let inH = Self.inputSize
        let planeSize = inW * inH

        let output: MLFeatureProvider
        do {
            inferLock.lock()
            defer { inferLock.unlock() }

            let inputArray: MLMultiArray
            if let existing = reusableInputArray {
                inputArray = existing
            } else {
                let created = try MLMultiArray(
                    shape: [1, 3, NSNumber(value: inH), NSNumber(value: inW)],
                    dataType: .float32
                )
                reusableInputArray = created
                inputArray = created
            }

            let dstPtr = inputArray.dataPointer.assumingMemoryBound(to: Float.self)
            let invOutW = inW > 1 ? Float(width - 1) / Float(inW - 1) : 0.0
            let invOutH = inH > 1 ? Float(height - 1) / Float(inH - 1) : 0.0

            pixels.withUnsafeBufferPointer { srcBuf in
                guard let src = srcBuf.baseAddress else { return }
                for y in 0..<inH {
                    let fy = Float(y) * invOutH
                    let y0 = Int(fy)
                    let y1 = min(height - 1, y0 + 1)
                    let ty = fy - Float(y0)
                    let row0 = y0 * width * 4
                    let row1 = y1 * width * 4
                    let dstRow = y * inW

                    for x in 0..<inW {
                        let fx = Float(x) * invOutW
                        let x0 = Int(fx)
                        let x1 = min(width - 1, x0 + 1)
                        let tx = fx - Float(x0)

                        let i00 = row0 + x0 * 4
                        let i10 = row0 + x1 * 4
                        let i01 = row1 + x0 * 4
                        let i11 = row1 + x1 * 4

                        let w00 = (1.0 - tx) * (1.0 - ty)
                        let w10 = tx * (1.0 - ty)
                        let w01 = (1.0 - tx) * ty
                        let w11 = tx * ty

                        let linR = src[i00] * w00 + src[i10] * w10 + src[i01] * w01 + src[i11] * w11
                        let linG = src[i00 + 1] * w00 + src[i10 + 1] * w10 + src[i01 + 1] * w01 + src[i11 + 1] * w11
                        let linB = src[i00 + 2] * w00 + src[i10 + 2] * w10 + src[i01 + 2] * w01 + src[i11 + 2] * w11

                        let c = V18Math.containNonNegativeLinearSRGB(SIMD3<Float>(linR, linG, linB))
                        let idx = dstRow + x
                        dstPtr[idx]                 = V18Math.clamp(V18Math.linearToSRGBScalar(c.x), 0.0, 1.0)
                        dstPtr[planeSize + idx]     = V18Math.clamp(V18Math.linearToSRGBScalar(c.y), 0.0, 1.0)
                        dstPtr[planeSize * 2 + idx] = V18Math.clamp(V18Math.linearToSRGBScalar(c.z), 0.0, 1.0)
                    }
                }
            }

            let provider = try MLDictionaryFeatureProvider(dictionary: [
                "srgbProxy": MLFeatureValue(multiArray: inputArray)
            ])
            output = try model.prediction(from: provider)
        } catch {
            #if canImport(os)
            Self.log.error("Sky segmentation inference failed: \(error.localizedDescription, privacy: .public)")
            #endif
            return zeroFallback
        }

        guard let skyArr = output.featureValue(for: "skyProb")?.multiArrayValue else {
            return zeroFallback
        }

        let shape = skyArr.shape.map(\.intValue)
        let strides = skyArr.strides.map(\.intValue)
        let maskH: Int
        let maskW: Int
        let strideY: Int
        let strideX: Int

        if shape.count == 4 {
            maskH = shape[2]
            maskW = shape[3]
            strideY = strides[2]
            strideX = strides[3]
        } else if shape.count == 3 {
            maskH = shape[1]
            maskW = shape[2]
            strideY = strides[1]
            strideX = strides[2]
        } else if shape.count == 2 {
            maskH = shape[0]
            maskW = shape[1]
            strideY = strides[0]
            strideX = strides[1]
        } else {
            return zeroFallback
        }
        guard maskW > 0, maskH > 0 else { return zeroFallback }

        var rawMask = [Float](repeating: 0.0, count: maskW * maskH)
        for y in 0..<maskH {
            let dstRow = y * maskW
            let srcRow = y * strideY
            for x in 0..<maskW {
                let v = Self.readFloat(from: skyArr, offset: srcRow + x * strideX)
                rawMask[dstRow + x] = v.isFinite ? V18Math.clamp(v, 0.0, 1.0) : 0.0
            }
        }

        if maskW == outW && maskH == outH {
            return (rawMask, outW, outH)
        }
        var resized = [Float](repeating: 0.0, count: outW * outH)
        let invRW = outW > 1 ? 1.0 / Float(outW - 1) : 0.0
        let invRH = outH > 1 ? 1.0 / Float(outH - 1) : 0.0
        for y in 0..<outH {
            let v = Float(y) * invRH
            let row = y * outW
            for x in 0..<outW {
                let u = Float(x) * invRW
                resized[row + x] = V18Math.clamp(
                    V18Math.sampleBilinear(rawMask, width: maskW, height: maskH, u: u, v: v),
                    0.0, 1.0
                )
            }
        }
        return (resized, outW, outH)
    }
    #endif

    #if canImport(CoreML)
    @inline(__always)
    private static func readFloat(from array: MLMultiArray, offset: Int) -> Float {
        switch array.dataType {
        case .float32:
            return array.dataPointer.assumingMemoryBound(to: Float.self)[offset]
        case .float16:
            #if arch(arm64)
            return Float(array.dataPointer.assumingMemoryBound(to: Float16.self)[offset])
            #else
            return V18Math.float16BitsToFloat32(array.dataPointer.assumingMemoryBound(to: UInt16.self)[offset])
            #endif
        case .double:
            return Float(array.dataPointer.assumingMemoryBound(to: Double.self)[offset])
        default:
            return array[offset].floatValue
        }
    }
    #endif
}

// MARK: - Apple Vision Person Segmentation Engine

/// Wraps Apple Vision `VNGeneratePersonSegmentationRequest` (`.fast` -> `64x64` for 12 Hz viewfinder,
/// `.accurate` -> `128x128` for stills) with graceful zero-mask fallback on error.
public enum PersonSegmentationEngine {

    public static func predictPersonMask(
        fromLinearSRGBRGBA32F pixels: [Float],
        width: Int,
        height: Int,
        accurate: Bool
    ) -> (mask: [Float], width: Int, height: Int) {
        let outSide = accurate ? 128 : 64
        let fallback = ([Float](repeating: 0.0, count: outSide * outSide), outSide, outSide)
        guard width > 0, height > 0, pixels.count >= width * height * 4 else {
            return fallback
        }

        #if canImport(Vision) && canImport(CoreGraphics)
        // Convert linear sRGB RGBA32F to display sRGB RGBA8 CGImage
        var rgba8 = [UInt8](repeating: 255, count: width * height * 4)
        let count = width * height
        for i in 0..<count {
            let base = i * 4
            let c = V18Math.containNonNegativeLinearSRGB(
                SIMD3<Float>(pixels[base], pixels[base + 1], pixels[base + 2])
            )
            rgba8[base]     = UInt8(V18Math.clamp(V18Math.linearToSRGBScalar(c.x) * 255.0 + 0.5, 0.0, 255.0))
            rgba8[base + 1] = UInt8(V18Math.clamp(V18Math.linearToSRGBScalar(c.y) * 255.0 + 0.5, 0.0, 255.0))
            rgba8[base + 2] = UInt8(V18Math.clamp(V18Math.linearToSRGBScalar(c.z) * 255.0 + 0.5, 0.0, 255.0))
            rgba8[base + 3] = 255
        }

        guard let cs = CGColorSpace(name: CGColorSpace.sRGB),
              let provider = CGDataProvider(data: Data(rgba8) as CFData),
              let cgImage = CGImage(
                width: width,
                height: height,
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                bytesPerRow: width * 4,
                space: cs,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider,
                decode: nil,
                shouldInterpolate: true,
                intent: .defaultIntent
              ) else {
            return fallback
        }

        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: .up, options: [:])
        return runVisionPersonSegmentation(handler: handler, accurate: accurate, outSide: outSide)
        #else
        return fallback
        #endif
    }

    public static func predictPersonMask(
        fromPixelBuffer pixelBuffer: CVPixelBuffer,
        accurate: Bool
    ) -> (mask: [Float], width: Int, height: Int) {
        let outSide = accurate ? 128 : 64
        #if canImport(Vision)
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        return runVisionPersonSegmentation(handler: handler, accurate: accurate, outSide: outSide)
        #else
        return ([Float](repeating: 0.0, count: outSide * outSide), outSide, outSide)
        #endif
    }

    #if canImport(Vision)
    private static func runVisionPersonSegmentation(
        handler: VNImageRequestHandler,
        accurate: Bool,
        outSide: Int
    ) -> (mask: [Float], width: Int, height: Int) {
        let fallback = ([Float](repeating: 0.0, count: outSide * outSide), outSide, outSide)
        if #available(iOS 15.0, macOS 12.0, *) {
            let request = VNGeneratePersonSegmentationRequest()
            request.qualityLevel = accurate ? .accurate : .fast
            request.outputPixelFormat = kCVPixelFormatType_OneComponent8
            do {
                try handler.perform([request])
            } catch {
                return fallback
            }
            guard let observation = request.results?.first else {
                return fallback
            }
            let maskPB = observation.pixelBuffer
            guard CVPixelBufferLockBaseAddress(maskPB, .readOnly) == kCVReturnSuccess else {
                return fallback
            }
            defer { CVPixelBufferUnlockBaseAddress(maskPB, .readOnly) }

            let mw = CVPixelBufferGetWidth(maskPB)
            let mh = CVPixelBufferGetHeight(maskPB)
            let rowBytes = CVPixelBufferGetBytesPerRow(maskPB)
            guard mw > 0, mh > 0, let base = CVPixelBufferGetBaseAddress(maskPB) else {
                return fallback
            }

            let srcPtr = base.assumingMemoryBound(to: UInt8.self)
            var out = [Float](repeating: 0.0, count: outSide * outSide)
            let inv255: Float = 1.0 / 255.0
            let scaleX = outSide > 1 ? Float(mw - 1) / Float(outSide - 1) : 0.0
            let scaleY = outSide > 1 ? Float(mh - 1) / Float(outSide - 1) : 0.0

            for y in 0..<outSide {
                let fy = Float(y) * scaleY
                let y0 = Int(fy)
                let y1 = min(mh - 1, y0 + 1)
                let ty = fy - Float(y0)
                let r0 = y0 * rowBytes
                let r1 = y1 * rowBytes
                let dstRow = y * outSide
                for x in 0..<outSide {
                    let fx = Float(x) * scaleX
                    let x0 = Int(fx)
                    let x1 = min(mw - 1, x0 + 1)
                    let tx = fx - Float(x0)
                    let v00 = Float(srcPtr[r0 + x0]) * inv255
                    let v10 = Float(srcPtr[r0 + x1]) * inv255
                    let v01 = Float(srcPtr[r1 + x0]) * inv255
                    let v11 = Float(srcPtr[r1 + x1]) * inv255
                    let top = v00 + (v10 - v00) * tx
                    let bot = v01 + (v11 - v01) * tx
                    out[dstRow + x] = V18Math.clamp(top + (bot - top) * ty, 0.0, 1.0)
                }
            }
            return (out, outSide, outSide)
        }
        return fallback
    }
    #endif
}

// MARK: - V18 Scene Analyzer, Print Engine CPU & Frame State Solver

public enum V18SceneAnalyzer {

    /// Extracts the exact 32-element scope vector for `V18ControllerMLP` plus auxiliary trigger metrics
    /// (`rShOverBSh`, `skyC`, `skyHDeg`, `fgY`, `bgNonSkyY`, `bgC`) from a linear-sRGB RGBA32F proxy.
    public static func extractScopes32(
        linearSRGBRGBA32F pixels: [Float],
        width: Int,
        height: Int,
        masks: V18ProxyMasks
    ) -> (
        scopes: [Float],
        rShOverBSh: Float,
        skyC: Float,
        skyHDeg: Float,
        fgY: Float,
        bgNonSkyY: Float,
        bgC: Float
    ) {
        let defaultScopes = BetterCamV18Weights.mlpMean
        guard width > 0, height > 0, pixels.count >= width * height * 4 else {
            return (defaultScopes, 1.0, 0.0, 220.0, 0.45, 0.45, 0.02)
        }

        // Subsample to <= ~128x128 so CPU scope extraction stays < 1 ms even on 256x256 proxies.
        let step = max(1, max(width, height) / 128)
        let estCount = ((width + step - 1) / step) * ((height + step - 1) / step)

        var allY: [Float] = []
        var allC: [Float] = []
        allY.reserveCapacity(estCount)
        allC.reserveCapacity(estCount)

        var fgYs: [Float] = []
        var mdYs: [Float] = []
        var bgYs: [Float] = []
        var skyYs: [Float] = []
        var gndYs: [Float] = []
        var perYs: [Float] = []
        var skinLs: [Float] = []
        var skinCs: [Float] = []
        var skyCs: [Float] = []
        var skySinSum: Double = 0.0
        var skyCosSum: Double = 0.0
        var skyHueWeight: Double = 0.0
        var bgNonSkyYs: [Float] = []
        var bgNonSkyCs: [Float] = []

        var sumR: Double = 0.0
        var sumG: Double = 0.0
        var sumB: Double = 0.0
        var shSumR: Double = 0.0
        var shSumB: Double = 0.0
        var shCount: Int = 0

        var skyCount: Int = 0
        var perCount: Int = 0
        var hotCount: Int = 0
        var grnCount: Int = 0
        var totalSamples: Int = 0

        let hasSky = masks.hasSkyMask
        let hasPer = masks.hasPersonMask
        let hasDep = masks.hasDepthDisparity

        let invW = width > 1 ? 1.0 / Float(width - 1) : 0.0
        let invH = height > 1 ? 1.0 / Float(height - 1) : 0.0
        let radToDeg: Float = 180.0 / Float.pi

        pixels.withUnsafeBufferPointer { buf in
            guard let ptr = buf.baseAddress else { return }
            for y in stride(from: 0, to: height, by: step) {
                let v = Float(y) * invH
                let rowBase = y * width * 4
                for x in stride(from: 0, to: width, by: step) {
                    let u = Float(x) * invW
                    let idx = rowBase + x * 4
                    let lin = V18Math.containNonNegativeLinearSRGB(
                        SIMD3<Float>(ptr[idx], ptr[idx + 1], ptr[idx + 2])
                    )
                    let linClamped = V18Math.clamp3(lin, 0.0, 1.0)
                    let srgb = V18Math.linearToSRGB(linClamped)
                    let ySrgb = srgb.x * 0.2126 + srgb.y * 0.7152 + srgb.z * 0.0722

                    let lab = V18Math.linearSRGBToOKLab(linClamped)
                    let L = lab.x
                    let oa = lab.y
                    let ob = lab.z
                    let C = hypotf(oa, ob)
                    var hDeg = atan2f(ob, oa) * radToDeg
                    if hDeg < 0.0 { hDeg += 360.0 }

                    totalSamples += 1
                    allY.append(ySrgb)
                    allC.append(C)

                    sumR += Double(linClamped.x)
                    sumG += Double(linClamped.y)
                    sumB += Double(linClamped.z)

                    if ySrgb < 0.25 {
                        shSumR += Double(linClamped.x)
                        shSumB += Double(linClamped.z)
                        shCount += 1
                    }

                    if max(srgb.x, max(srgb.y, srgb.z)) > 0.92 || max(lin.x, max(lin.y, lin.z)) > 0.95 {
                        hotCount += 1
                    }
                    if hDeg >= 100.0 && hDeg <= 168.0 && C > 0.032 && L > 0.14 {
                        grnCount += 1
                    }

                    let skyW = hasSky ? V18Math.sampleBilinear(masks.skyMask, width: masks.skyWidth, height: masks.skyHeight, u: u, v: v) : 0.0
                    let perW = hasPer ? V18Math.sampleBilinear(masks.personMask, width: masks.personWidth, height: masks.personHeight, u: u, v: v) : 0.0
                    let disp = hasDep ? V18Math.sampleBilinear(masks.depthDisparity, width: masks.depthWidth, height: masks.depthHeight, u: u, v: v) : 0.5

                    if hasDep {
                        if disp > 0.66 {
                            fgYs.append(ySrgb)
                        } else if disp >= 0.33 {
                            mdYs.append(ySrgb)
                        } else {
                            bgYs.append(ySrgb)
                        }
                    }

                    if skyW > 0.50 {
                        skyCount += 1
                        skyYs.append(ySrgb)
                        skyCs.append(C)
                        let w = Double(max(C, 1e-4))
                        let hRad = Double(atan2f(ob, oa))
                        skySinSum += sin(hRad) * w
                        skyCosSum += cos(hRad) * w
                        skyHueWeight += w
                    } else if skyW < 0.25 {
                        gndYs.append(ySrgb)
                    }

                    if perW > 0.50 {
                        perCount += 1
                        perYs.append(ySrgb)
                        if hDeg >= 18.0 && hDeg <= 72.0 && C >= 0.018 && C <= 0.18 && L >= 0.18 && L <= 0.88 {
                            skinLs.append(L)
                            skinCs.append(C)
                        }
                    }

                    // Background non-sky pixels for Bright Colorless Street Negative Fill trigger
                    if hasDep {
                        if disp < 0.36 && skyW < 0.30 && perW < 0.25 {
                            bgNonSkyYs.append(ySrgb)
                            bgNonSkyCs.append(C)
                        }
                    } else if skyW < 0.30 && perW < 0.25 {
                        bgNonSkyYs.append(ySrgb)
                        bgNonSkyCs.append(C)
                    }
                }
            }
        }

        guard totalSamples > 0 else {
            return (defaultScopes, 1.0, 0.0, 220.0, 0.45, 0.45, 0.02)
        }

        allY.sort()
        allC.sort()

        let q02 = V18Math.percentile(allY, 0.02)
        let q05 = V18Math.percentile(allY, 0.05)
        let q10 = V18Math.percentile(allY, 0.10)
        let q25 = V18Math.percentile(allY, 0.25)
        let q50 = V18Math.percentile(allY, 0.50)
        let q75 = V18Math.percentile(allY, 0.75)
        let q90 = V18Math.percentile(allY, 0.90)
        let q95 = V18Math.percentile(allY, 0.95)
        let q98 = V18Math.percentile(allY, 0.98)
        let spread = q90 - q10
        let iqr = q75 - q25

        let invN = 1.0 / Float(totalSamples)
        let skyFrac = Float(skyCount) * invN
        let perFrac = Float(perCount) * invN
        let isSmall: Float = (perFrac > 0.005 && perFrac < 0.10) ? 1.0 : 0.0

        func medianOr(_ arr: inout [Float], fallback: Float) -> Float {
            guard arr.count >= 8 else { return fallback }
            arr.sort()
            return V18Math.percentile(arr, 0.50)
        }

        let perY = medianOr(&perYs, fallback: q50)
        let fgY: Float
        let mdY: Float
        let bgY: Float
        if hasDep {
            fgY = medianOr(&fgYs, fallback: perCount >= 8 ? perY : q50)
            mdY = medianOr(&mdYs, fallback: q50)
            bgY = medianOr(&bgYs, fallback: q50)
        } else {
            // Depthless fallback: use person as foreground proxy when present, else neutral midtone
            fgY = perCount >= 8 ? perY : q50
            mdY = q50
            bgY = medianOr(&bgNonSkyYs, fallback: q50)
        }
        let fgMinusBg = hasDep ? (fgY - bgY) : (perCount >= 8 ? (fgY - bgY) : 0.0)

        let skyY = medianOr(&skyYs, fallback: q50)
        let gndY = medianOr(&gndYs, fallback: q50)
        let skyGnd: Float = skyFrac > 0.02 ? (skyY - gndY) : 0.0

        let perMinusBg: Float = perCount >= 8 ? (perY - bgY) : 0.0
        let skinL = medianOr(&skinLs, fallback: 0.55)
        let skinC = medianOr(&skinCs, fallback: 0.06)

        let c50 = V18Math.percentile(allC, 0.50)
        let c80 = V18Math.percentile(allC, 0.80)
        let c95 = V18Math.percentile(allC, 0.95)

        let hotFrac = Float(hotCount) * invN
        let meanR = Float(sumR) * invN
        let meanG = max(Float(sumG) * invN, 1e-4)
        let meanB = Float(sumB) * invN
        let rOverGMinus1 = V18Math.clamp(meanR / meanG - 1.0, -1.0, 2.0)
        let bOverGMinus1 = V18Math.clamp(meanB / meanG - 1.0, -1.0, 2.0)
        let grnFrac = Float(grnCount) * invN

        // Auxiliary metrics for surgical drama triggers
        let rShOverBSh: Float
        if shCount >= 16 {
            rShOverBSh = Float(shSumR / max(shSumB, 1e-6))
        } else {
            rShOverBSh = Float(sumR / max(sumB, 1e-6))
        }

        let skyC = medianOr(&skyCs, fallback: 0.0)
        let skyHDeg: Float
        if skyHueWeight > 1e-6 {
            var deg = Float(atan2(skySinSum, skyCosSum) * (180.0 / Double.pi))
            if deg < 0.0 { deg += 360.0 }
            skyHDeg = deg
        } else {
            skyHDeg = 220.0
        }

        let bgNonSkyY = medianOr(&bgNonSkyYs, fallback: bgY)
        let bgC = medianOr(&bgNonSkyCs, fallback: c50)

        let scopes: [Float] = [
            q02, q05, q10, q25, q50, q75, q90, q95, q98,
            spread, iqr,
            fgY, mdY, bgY, fgMinusBg,
            skyFrac, skyY, gndY, skyGnd,
            perFrac, isSmall, perY, perMinusBg, skinL, skinC,
            c50, c80, c95,
            hotFrac, rOverGMinus1, bOverGMinus1, grnFrac
        ]

        return (scopes, rShOverBSh, skyC, skyHDeg, fgY, bgNonSkyY, bgC)
    }

    /// Exact baked v18 Print Engine CPU evaluator verified against `BetterCamV18ParityVectors.json`
    /// (`expected_s2_drama_out` max abs error 7.45e-8; `expected_s1_deep_out` max abs error 1.19e-7).
    ///
    /// Exact formula (color stock):
    /// 1. `lin = srgbToLinear(clamp(srgb, 0, 1))`
    /// 2. `y = dot(lin, (0.2126, 0.7152, 0.0722))`; `s = (max - min) / (max + 1e-4)`
    ///    `lin2 = (y + (lin - y) * satBoostFactor) * (1 - subDensityCoeff * pow(s, 1.5))`
    /// 3. `sr2 = linearToSRGB(clamp(lin2, 0, 1))`
    /// 4. Yedlin 6-tetrahedron cube warp in sRGB with `Black=(0,0,0), White=(1,1,1)` and
    ///    `tetraVertices[0..5] = (R, G, B, C, M, Y)`, clamped to `[0, 1]`
    /// 5. Per-channel 17-knot piecewise-linear curve (`knotsR`, `knotsG`, `knotsB`)
    /// 6. Highlight shoulder desaturation toward Rec.709 luma:
    ///    `lOut = dot(out, (0.2126, 0.7152, 0.0722))`
    ///    `hiW = pow(clamp((lOut - 0.70) / 0.30, 0, 1), 1.6)`
    ///    `out = clamp(out + (lOut - out) * (hiDesatCoeff * hiW), 0, 1)`
    ///
    /// For monochrome (`stock.isMono == true`):
    /// `lum = clamp(dot(srgb, bwRGBMix), 0, 1)` -> 17-knot `bwKnots` -> grayscale.
    public static func evaluatePrintEngineCPU(
        srgb: SIMD3<Float>,
        stock: V18StockProfile
    ) -> SIMD3<Float> {
        let clamped = V18Math.clamp3(srgb, 0.0, 1.0)

        if stock.isMono {
            let lum = V18Math.clamp(
                clamped.x * stock.bwRGBMix.x + clamped.y * stock.bwRGBMix.y + clamped.z * stock.bwRGBMix.z,
                0.0, 1.0
            )
            let m = V18Math.evalKnot17(lum, stock.bwKnots)
            return SIMD3<Float>(m, m, m)
        }

        let pe = stock.printEngine

        // 1. sRGB -> linear
        let lin = V18Math.srgbToLinear(clamped)

        // 2. Linear saturation boost + subtractive dye density
        let y = lin.x * 0.2126 + lin.y * 0.7152 + lin.z * 0.0722
        let mx = max(lin.x, max(lin.y, lin.z))
        let mn = min(lin.x, min(lin.y, lin.z))
        let sat = (mx - mn) / (mx + 1e-4)
        let density = 1.0 - pe.subDensityCoeff * powf(max(sat, 0.0), 1.5)
        let lin2 = (SIMD3<Float>(repeating: y) + (lin - SIMD3<Float>(repeating: y)) * pe.satBoostFactor) * density

        // 3. Linear -> sRGB
        let sr2 = V18Math.linearToSRGB(V18Math.clamp3(lin2, 0.0, 1.0))

        // 4. Yedlin 6-tetrahedron cube warp (R, G, B, C, M, Y; Black = 0, White = 1)
        let warped: SIMD3<Float>
        if pe.tetraVertices.count >= 6 {
            let vR = pe.tetraVertices[0]
            let vG = pe.tetraVertices[1]
            let vB = pe.tetraVertices[2]
            let vC = pe.tetraVertices[3]
            let vM = pe.tetraVertices[4]
            let vY = pe.tetraVertices[5]
            let vW = SIMD3<Float>(1.0, 1.0, 1.0)
            let r = sr2.x, g = sr2.y, b = sr2.z
            let raw: SIMD3<Float>
            if r >= g {
                if g >= b {
                    raw = (r - g) * vR + (g - b) * vY + b * vW
                } else if r >= b {
                    raw = (r - b) * vR + (b - g) * vM + g * vW
                } else {
                    raw = (b - r) * vB + (r - g) * vM + g * vW
                }
            } else {
                if b >= g {
                    raw = (b - g) * vB + (g - r) * vC + r * vW
                } else if b >= r {
                    raw = (g - b) * vG + (b - r) * vC + r * vW
                } else {
                    raw = (g - r) * vG + (r - b) * vY + b * vW
                }
            }
            warped = V18Math.clamp3(raw, 0.0, 1.0)
        } else {
            warped = sr2
        }

        // 5. Per-channel 17-knot piecewise-linear tone curve
        var out = SIMD3<Float>(
            V18Math.evalKnot17(warped.x, pe.knotsR),
            V18Math.evalKnot17(warped.y, pe.knotsG),
            V18Math.evalKnot17(warped.z, pe.knotsB)
        )

        // 6. Highlight shoulder desaturation toward Rec.709 luma
        let lOut = out.x * 0.2126 + out.y * 0.7152 + out.z * 0.0722
        let hiT = V18Math.clamp((lOut - 0.70) / 0.30, 0.0, 1.0)
        if hiT > 0.0 {
            let hiW = pe.hiDesatCoeff * powf(hiT, 1.6)
            out = out + (SIMD3<Float>(repeating: lOut) - out) * hiW
        }

        return V18Math.clamp3(out, 0.0, 1.0)
    }

    /// Solves the complete `V18GradingState` (32-scope extraction -> vDSP MLP -> stock/pad/slider
    /// composition -> 4 surgical drama triggers -> post-print CPU `darkK` solve).
    ///
    /// - Note: `userSaturation` and `userHighlights` are zero-centered deltas (`0.0` = neutral);
    ///   `userEV` is in EV stops; `userWarmth`, `userContrast`, `userShadows`, `userSky` are
    ///   normalized `[-1, +1]` deltas (`0.0` = neutral).
    public static func solveFrameState(
        linearSRGBRGBA32F pixels: [Float],
        width: Int,
        height: Int,
        look: DefinitiveLookID,
        masks: V18ProxyMasks,
        padTone: Float = 0.0,
        padColor: Float = 0.0,
        userEV: Float = 0.0,
        userWarmth: Float = 0.0,
        userContrast: Float = 0.0,
        userSaturation: Float = 0.0,
        userHighlights: Float = 0.0,
        userShadows: Float = 0.0,
        userSky: Float = 0.0,
        isViewfinder: Bool = false
    ) -> V18GradingState {
        guard width > 0, height > 0, pixels.count >= width * height * 4 else {
            return V18GradingState.neutral(for: look, padTone: padTone, padColor: padColor)
        }

        let stock = look.stockProfile
        let tone = V18Math.clamp(padTone.isFinite ? padTone : 0.0, -1.0, 1.0)
        let color = V18Math.clamp(padColor.isFinite ? padColor : 0.0, -1.0, 1.0)

        // 1. 32-scope extraction + auxiliary trigger metrics
        let ext = extractScopes32(
            linearSRGBRGBA32F: pixels,
            width: width,
            height: height,
            masks: masks
        )
        let scopes = ext.scopes
        let p50 = scopes[4]
        let p90 = scopes[6]
        let skyFrac = scopes[15]
        let skyY = scopes[16]
        let gndY = scopes[17]
        let perFrac = scopes[19]

        // 2. Accelerate vDSP Controller MLP
        let rawKnobs = V18ControllerMLP.predict(scopes32: scopes)
        var k = rawKnobs

        // 3. Stock bias, metering trim, 2D Tone pad
        k.ev += stock.evBias + BetterCamV18Weights.rawMeteringTrimEV + tone * 0.34
        k.contrast = V18Math.clamp(k.contrast - tone * 0.14, 0.92, 1.42)
        k.shLift = V18Math.clamp(k.shLift + tone * 0.25, 0.0, 0.95)

        // 4. Four v18 surgical drama triggers (smoothstep-gated in viewfinder for zero pan flicker)
        var nightCleanMud: Float = 0.0
        var halBoost: Float = 1.0
        var twiArchEV: Float = 0.0
        var fgKeyEV: Float = 0.0
        var diagTags: [String] = []

        // Trigger A: Night (#23)
        let nightRaw = V18Math.clamp((0.25 - p50) / 0.10, 0.0, 1.0)
            * V18Math.clamp((0.60 - p90) / 0.18, 0.0, 1.0)
            * V18Math.clamp((0.10 - skyFrac) / 0.08, 0.0, 1.0)
        let nightActiveW: Float
        if isViewfinder {
            nightActiveW = nightRaw * V18Math.smoothstep(0.18, 0.34, nightRaw)
        } else {
            nightActiveW = nightRaw > 0.25 ? nightRaw : 0.0
        }
        if nightActiveW > 1e-4 {
            k.ev += 0.34 * nightActiveW
            k.contrast += 0.18 * nightActiveW
            k.shLift = max(0.0, k.shLift - 0.26 * nightActiveW)
            nightCleanMud = nightActiveW * V18Math.clamp((ext.rShOverBSh - 1.32) / 1.05, 0.0, 1.0)
            halBoost = 1.0 + 0.35 * nightActiveW
            if nightActiveW > 0.20 { diagTags.append("Night") }
        }

        // Trigger B: Twilight Canyon (#30) vs Trigger C: Blue-Sky Polarizer (N12)
        let twiW: Float
        if isViewfinder {
            twiW = V18Math.smoothstep(0.05, 0.11, skyFrac)
                * V18Math.smoothstep(0.50, 0.58, skyY)
                * V18Math.smoothstep(0.23, 0.15, gndY)
        } else {
            twiW = (skyFrac > 0.08 && skyY > 0.54 && gndY < 0.19) ? 1.0 : 0.0
        }
        if twiW > 1e-4 {
            k.skyND -= 0.52 * twiW
            k.midVib += 0.12 * twiW
            twiArchEV = 0.26 * twiW
            if twiW > 0.25 { diagTags.append("TwiCanyon") }
        }

        let polW: Float
        if isViewfinder {
            let hueGate = V18Math.smoothstep(188.0, 206.0, ext.skyHDeg)
                * V18Math.smoothstep(285.0, 267.0, ext.skyHDeg)
            polW = (1.0 - twiW)
                * V18Math.smoothstep(0.07, 0.13, skyFrac)
                * V18Math.smoothstep(0.52, 0.60, skyY)
                * V18Math.smoothstep(0.054, 0.070, ext.skyC)
                * hueGate
        } else {
            let eligible = (twiW <= 0.0)
                && skyFrac > 0.10
                && skyY > 0.56
                && ext.skyC > 0.062
                && ext.skyHDeg >= 198.0
                && ext.skyHDeg <= 275.0
            polW = eligible ? 1.0 : 0.0
        }
        if polW > 1e-4 {
            let polMag = V18Math.clamp(
                (skyY - 0.52) * 1.15 * V18Math.clamp((ext.skyC - 0.055) / 0.045, 0.35, 1.0),
                0.12, 0.36
            ) * polW
            k.skyND -= polMag
            if polMag > 0.04 {
                diagTags.append(String(format: "Pol-%.2f", polMag))
            }
        }

        // Trigger D: Bright Colorless Street Negative Fill (#02)
        let stallDelta = ext.bgNonSkyY - ext.fgY
        let stallW: Float
        if isViewfinder {
            stallW = V18Math.smoothstep(0.015, 0.045, perFrac)
                * V18Math.smoothstep(0.40, 0.32, ext.fgY)
                * V18Math.smoothstep(0.46, 0.54, ext.bgNonSkyY)
                * V18Math.smoothstep(0.86, 0.78, ext.bgNonSkyY)
                * V18Math.smoothstep(0.12, 0.20, stallDelta)
                * V18Math.smoothstep(0.054, 0.038, ext.bgC)
        } else {
            let eligible = perFrac > 0.03
                && ext.fgY < 0.36
                && ext.bgNonSkyY > 0.50
                && ext.bgNonSkyY < 0.82
                && stallDelta > 0.16
                && ext.bgC < 0.046
            stallW = eligible ? 1.0 : 0.0
        }
        if stallW > 1e-4 {
            let drv = V18Math.clamp((stallDelta - 0.14) / 0.20, 0.45, 1.0) * stallW
            k.depthNF -= 0.40 * drv
            k.contrast += 0.10 * drv
            fgKeyEV = 0.16 * drv
            if drv > 0.20 { diagTags.append("StallNF") }
        }

        // 5. User darkroom slider deltas
        if userEV.isFinite && userEV != 0.0 {
            k.ev = V18Math.clamp(k.ev + userEV, -3.5, 3.5)
        }
        if userWarmth.isFinite && userWarmth != 0.0 {
            k.wbTemp = V18Math.clamp(k.wbTemp + userWarmth * 0.14, -0.35, 0.35)
        }
        if userContrast.isFinite && userContrast != 0.0 {
            k.contrast = V18Math.clamp(k.contrast + userContrast * 0.28, 0.65, 1.65)
        }
        if userShadows.isFinite && userShadows != 0.0 {
            k.shLift = V18Math.clamp(k.shLift + userShadows * 0.55, 0.0, 1.35)
        }
        if userSky.isFinite && userSky != 0.0 {
            k.skyND = V18Math.clamp(k.skyND + userSky * 0.45, -1.60, 0.60)
        }
        if userSaturation.isFinite && userSaturation != 0.0 {
            k.midVib = V18Math.clamp(k.midVib + userSaturation * 0.25, 0.0, 0.80)
        }

        // 6. Post-print `darkK` solve on downsampled proxy (<= 64x64 samples, < 0.4 ms)
        let (p20L, p55L, darkK) = solvePostPrintDarkK(
            linearSRGBRGBA32F: pixels,
            width: width,
            height: height,
            stock: stock,
            knobs: k,
            nightCleanMud: nightCleanMud,
            twiArchEV: twiArchEV,
            fgKeyEV: fgKeyEV,
            userHighlights: userHighlights.isFinite ? userHighlights : 0.0,
            masks: masks,
            isViewfinder: isViewfinder
        )

        let suffix = diagTags.isEmpty ? "" : (" " + diagTags.joined(separator: " "))
        let diag = String(format: "p55:%.2f k:%.2f%@", p55L, darkK, suffix)

        return V18GradingState(
            lookID: look,
            rawKnobs: rawKnobs,
            resolvedKnobs: k,
            nightCleanMud: nightCleanMud,
            halBoost: halBoost,
            twiArchEV: twiArchEV,
            fgKeyEV: fgKeyEV,
            darkK: darkK,
            p20L: p20L,
            p55L: p55L,
            padTone: tone,
            padColor: color,
            skyFrac: skyFrac,
            perFrac: perFrac,
            diagnosticTag: diag,
            schemaVersion: BetterCamV18Weights.schemaVersion,
            hasDepthMap: masks.hasDepthDisparity
        )
    }

    private static func solvePostPrintDarkK(
        linearSRGBRGBA32F pixels: [Float],
        width: Int,
        height: Int,
        stock: V18StockProfile,
        knobs: V18ControllerKnobs,
        nightCleanMud: Float,
        twiArchEV: Float,
        fgKeyEV: Float,
        userHighlights: Float,
        masks: V18ProxyMasks,
        isViewfinder: Bool
    ) -> (p20L: Float, p55L: Float, darkK: Float) {
        let step = max(1, max(width, height) / 64)
        let estCount = ((width + step - 1) / step) * ((height + step - 1) / step)
        var outLs: [Float] = []
        outLs.reserveCapacity(estCount)

        let expGain = exp2f(knobs.ev)
        let contrast = isViewfinder ? (1.0 + (knobs.contrast - 1.0) * 0.85) : knobs.contrast
        let pivot = max(knobs.pivot, 0.05)
        let wbGain = SIMD3<Float>(1.0 + knobs.wbTemp, 1.0, 1.0 - knobs.wbTemp)
        let coolGain = SIMD3<Float>(
            1.0 - 0.19 * nightCleanMud,
            1.0 - 0.02 * nightCleanMud,
            1.0 + 0.34 * nightCleanMud
        )
        let kneeStart = V18Math.clamp(0.72 + userHighlights * 0.12, 0.52, 0.90)
        let kneeHeadroom = max(1.0 - kneeStart, 0.10)

        let hasSky = masks.hasSkyMask
        let hasPer = masks.hasPersonMask
        let hasDep = masks.hasDepthDisparity
        let invW = width > 1 ? 1.0 / Float(width - 1) : 0.0
        let invH = height > 1 ? 1.0 / Float(height - 1) : 0.0

        pixels.withUnsafeBufferPointer { buf in
            guard let ptr = buf.baseAddress else { return }
            for y in stride(from: 0, to: height, by: step) {
                let v = Float(y) * invH
                let rowBase = y * width * 4
                for x in stride(from: 0, to: width, by: step) {
                    let u = Float(x) * invW
                    let idx = rowBase + x * 4
                    var c = V18Math.containNonNegativeLinearSRGB(
                        SIMD3<Float>(ptr[idx], ptr[idx + 1], ptr[idx + 2])
                    )

                    // 1. Exposure
                    c *= expGain

                    // 2. Shadow safety lift
                    let y1 = c.x * 0.2126 + c.y * 0.7152 + c.z * 0.0722
                    if knobs.shLift > 1e-4 {
                        c *= exp2f(knobs.shLift * expf(-y1 / 0.15))
                    }

                    // 3. Luminance-locked contrast (92% luma / 8% RGB) around pivot
                    if abs(contrast - 1.0) > 1e-4 {
                        let yc = max(c.x * 0.2126 + c.y * 0.7152 + c.z * 0.0722, 1e-5)
                        let ycOut = pivot * powf(yc / pivot, contrast)
                        let cLuma = c * (ycOut / yc)
                        let cRGB = SIMD3<Float>(
                            pivot * powf(max(c.x, 1e-5) / pivot, contrast),
                            pivot * powf(max(c.y, 1e-5) / pivot, contrast),
                            pivot * powf(max(c.z, 1e-5) / pivot, contrast)
                        )
                        c = cLuma * 0.92 + cRGB * 0.08
                    }

                    // 4. Neutral WB trim + optional night shadow-mud cleanup
                    c *= wbGain
                    if nightCleanMud > 1e-4 {
                        let yn = c.x * 0.2126 + c.y * 0.7152 + c.z * 0.0722
                        let wMud = expf(-yn / 0.24)
                        c *= (SIMD3<Float>(repeating: 1.0) + (coolGain - SIMD3<Float>(repeating: 1.0)) * wMud)
                    }

                    // 5. Light sculpting (skyND, depthNF, subjWin, twiArchEV, fgKeyEV)
                    var sculptEV: Float = 0.0
                    let skyW = hasSky ? V18Math.sampleBilinear(masks.skyMask, width: masks.skyWidth, height: masks.skyHeight, u: u, v: v) : 0.0
                    let perW = hasPer ? V18Math.sampleBilinear(masks.personMask, width: masks.personWidth, height: masks.personHeight, u: u, v: v) : 0.0
                    let disp = hasDep ? V18Math.sampleBilinear(masks.depthDisparity, width: masks.depthWidth, height: masks.depthHeight, u: u, v: v) : 0.5

                    if hasSky {
                        sculptEV += knobs.skyND * skyW
                        if twiArchEV != 0.0 {
                            sculptEV += twiArchEV * (1.0 - skyW)
                        }
                    }
                    if hasDep {
                        let bgNFMask = (1.0 - disp) * (1.0 - skyW) * (1.0 - perW)
                        sculptEV += knobs.depthNF * bgNFMask
                        if fgKeyEV != 0.0 {
                            sculptEV += fgKeyEV * max(disp * (1.0 - skyW), perW)
                        }
                    } else if fgKeyEV != 0.0 && hasPer {
                        sculptEV += fgKeyEV * perW
                    }
                    if hasPer {
                        sculptEV += knobs.subjWin * perW
                    }
                    if abs(sculptEV) > 1e-4 {
                        c *= exp2f(sculptEV)
                    }

                    // 6. Highlight roll-off knee
                    let yPre = c.x * 0.2126 + c.y * 0.7152 + c.z * 0.0722
                    if yPre > kneeStart {
                        let yPost = kneeStart + kneeHeadroom * (1.0 - expf(-(yPre - kneeStart) / 0.75))
                        c *= (yPost / max(yPre, 1e-5))
                    }

                    // 7. Pre-print sRGB -> Baked Print Engine -> OKLab L
                    let preSRGB = V18Math.linearToSRGB(V18Math.clamp3(c, 0.0, 1.0))
                    let printedSRGB = evaluatePrintEngineCPU(srgb: preSRGB, stock: stock)
                    let printedLin = V18Math.srgbToLinear(printedSRGB)
                    let outL = V18Math.linearSRGBToOKLab(printedLin).x
                    if outL.isFinite {
                        outLs.append(outL)
                    }
                }
            }
        }

        guard !outLs.isEmpty else {
            return (0.18, 0.45, 0.0)
        }
        outLs.sort()
        let p20L = V18Math.percentile(outLs, 0.20)
        let p55L = V18Math.percentile(outLs, 0.55)
        let floorK = V18Math.smoothstep(0.17, 0.35, p20L)
        let midK = V18Math.smoothstep(0.35, 0.54, p55L) * V18Math.smoothstep(0.13, 0.22, p20L)
        let darkK = stock.darkKMax * max(floorK, 0.92 * midK)
        return (p20L, p55L, darkK)
    }
}

// MARK: - Lens-Switch Exposure & White-Balance Convergence Gate

/// Pure-Swift convergence gate that holds the outgoing clean viewfinder frame across physical
/// lens switches until the cold-started incoming sensor has delivered at least
/// `minIncomingFrames` frames and either AE/AWB has converged or incoming median luma is within
/// `±maxLumaDeviationEV` of the outgoing lens (capped at `maxHoldDurationSeconds`).
public struct LensSwitchConvergenceGate: Equatable, Sendable {
    /// Minimum incoming frames from the new device before opening the gate (1 valid incoming frame enters 100ms GPU crossfade immediately).
    public static let minIncomingFrames: Int = 1
    /// Hard 180 ms safety ceiling with >= 1 incoming frame so lens switching never stalls.
    public static let maxHoldDurationSeconds: TimeInterval = 0.180
    /// Unconditional 220 ms hard safety ceiling so the viewfinder can never remain held indefinitely.
    public static let unconditionalCapSeconds: TimeInterval = 0.220
    /// Acceptable median luma deviation (`±1.5 EV`) relative to the outgoing lens's settled luma.
    public static let maxLumaDeviationEV: Double = 1.5

    public private(set) var isActive: Bool = false
    public private(set) var startedAt: TimeInterval = 0.0
    public private(set) var incomingFrameCount: Int = 0
    public private(set) var outgoingExpectedLuma: Double? = nil

    public init() {}

    public mutating func begin(at now: TimeInterval, outgoingLuma: Double?) {
        self.isActive = true
        self.startedAt = now
        self.incomingFrameCount = 0
        self.outgoingExpectedLuma = outgoingLuma
    }

    public mutating func reset() {
        self.isActive = false
        self.startedAt = 0.0
        self.incomingFrameCount = 0
        self.outgoingExpectedLuma = nil
    }

    /// Evaluates an incoming frame from the switched device.
    /// Returns `true` when the gate opens (safe to enter GPU shader crossfade and unfreeze `LiveGradingPlanner`),
    /// or `false` while continuing to run the 120Hz GPU zoom-bridge on the outgoing clean frame.
    public mutating func evaluateIncomingFrame(
        at now: TimeInterval,
        isAdjustingExposure: Bool,
        isAdjustingWhiteBalance: Bool,
        incomingMedianLuma: Double?
    ) -> Bool {
        guard isActive else { return true }

        incomingFrameCount += 1
        let elapsed = max(0.0, now - startedAt)

        // Hard safety ceiling (180 ms with >= 1 incoming frame, or 220 ms unconditional).
        if (elapsed >= Self.maxHoldDurationSeconds && incomingFrameCount >= 1)
            || elapsed >= Self.unconditionalCapSeconds {
            isActive = false
            return true
        }

        // Requirement 1: at least `minIncomingFrames` valid incoming frames from the new sensor.
        guard incomingFrameCount >= Self.minIncomingFrames else {
            return false
        }

        // Requirement 2a: hardware AE & AWB both settled.
        let sensorsSettled = !isAdjustingWhiteBalance && !isAdjustingExposure

        // Requirement 2b: incoming median luma is within ±1.5 EV of the outgoing lens's expected luma.
        let lumaWithinTolerance: Bool
        if let incoming = incomingMedianLuma, incoming.isFinite, incoming > 0.005,
           let expected = outgoingExpectedLuma, expected.isFinite, expected > 0.005 {
            lumaWithinTolerance = abs(log2(incoming / expected)) <= Self.maxLumaDeviationEV
        } else {
            lumaWithinTolerance = false
        }

        if sensorsSettled || lumaWithinTolerance {
            isActive = false
            return true
        }
        return false
    }
}

// MARK: - Live ~4 Hz Viewfinder Grading Planner

/// Thread-safe async viewfinder planner running sky segmentation, `.fast` person segmentation,
/// 32-scope extraction, vDSP MLP, smoothstep-gated triggers, and post-print `darkK` at ~4 Hz
/// (`Task(priority: .utility)`) with `alpha = 0.38` EMA smoothing (same ~0.6s convergence at 3x lower ANE/CPU load),
/// immediate look-switch/cold-start solve, scene-cut snap, lens-switch state hold, and epoch-guarded staleness rejection.
public final class LiveGradingPlanner: @unchecked Sendable {

    public static let defaultTargetHz: Double = 4.0
    public static let defaultEMAAlpha: Float = 0.38
    public static let zoomFreezeCooldownSeconds: CFTimeInterval = 0.250

    public let emaAlpha: Float
    public let minUpdateIntervalSeconds: TimeInterval

    private let lock = NSLock()
    private var activeLook: DefinitiveLookID = .defaultLook
    private var currentState: V18GradingState = V18GradingState.neutral(for: .defaultLook)
    private var currentSolvedUserEV: Float = 0.0
    private var currentMasks: V18ProxyMasks = .empty
    private var maskEpoch: UInt64 = 0
    private var hasSampleForLook: Bool = false
    private var lastSampleLook: DefinitiveLookID? = nil
    private var isBusy: Bool = false
    private var lastDispatchTimestamp: CFTimeInterval = 0.0
    private var epoch: UInt64 = 0
    private var lastGeneration: Int = -1
    private var isZoomActive: Bool = false
    private var lastZoomActivityTime: CFTimeInterval = -1e9
    private var isLensSwitchFrozen: Bool = false
    private var lensSwitchUnfreezeEpoch: UInt64 = 0

    public init(
        targetHz: Double = LiveGradingPlanner.defaultTargetHz,
        emaAlpha: Float = LiveGradingPlanner.defaultEMAAlpha
    ) {
        self.minUpdateIntervalSeconds = 1.0 / max(1.0, targetHz)
        self.emaAlpha = V18Math.clamp(emaAlpha, 0.0, 1.0)
    }

    /// Resets per-look EMA state on look switch, bumps `epoch` to discard any in-flight work
    /// for the old look, and forces immediate inference on the next viewfinder frame.
    public func resetForLookChange(to look: DefinitiveLookID) {
        lock.withLock {
            activeLook = look
            hasSampleForLook = false
            lastSampleLook = nil
            lastDispatchTimestamp = 0.0
            epoch &+= 1
            // Preserve existing masks & pad offsets while updating stock identity cleanly
            currentState = V18GradingState.neutral(
                for: look,
                padTone: currentState.padTone,
                padColor: currentState.padColor
            )
            currentSolvedUserEV = 0.0
        }
    }

    /// Holds the previous valid grading state and masks across zoom/lens generation transitions
    /// to eliminate white/exposure flashes.
    public func onLensOrGenerationChange(newGeneration: Int, look: DefinitiveLookID) {
        lock.withLock {
            lastGeneration = newGeneration
            if activeLook != look {
                activeLook = look
                hasSampleForLook = false
                lastSampleLook = nil
                lastDispatchTimestamp = 0.0
                epoch &+= 1
                currentState.lookID = look
                currentSolvedUserEV = 0.0
            }
        }
    }

    /// Freezes or releases live viewfinder grading updates while the user is actively pinching or scrubbing zoom.
    public func setZoomActive(_ active: Bool, now: CFTimeInterval = ProcessInfo.processInfo.systemUptime) {
        lock.withLock {
            isZoomActive = active
            lastZoomActivityTime = now
        }
    }

    /// Extends the post-zoom grading freeze cooldown window during continuous focal scrubbing.
    public func noteZoomScrub(now: CFTimeInterval = ProcessInfo.processInfo.systemUptime) {
        lock.withLock {
            lastZoomActivityTime = now
        }
    }

    /// True while a zoom gesture is active or within `zoomFreezeCooldownSeconds` (250 ms) after release.
    public func isZoomFrozen(now: CFTimeInterval = ProcessInfo.processInfo.systemUptime) -> Bool {
        lock.withLock {
            isZoomFrozenLocked(now: now)
        }
    }

    private func isZoomFrozenLocked(now: CFTimeInterval) -> Bool {
        isZoomActive || (now - lastZoomActivityTime) < Self.zoomFreezeCooldownSeconds
    }

    /// Freezes or unfreezes live viewfinder grading ingestion across physical lens switches so cold,
    /// un-converged startup frames never trigger dark/night adaptive grading tints.
    public func setLensSwitchFrozen(_ frozen: Bool, now: CFTimeInterval = ProcessInfo.processInfo.systemUptime) {
        _ = now
        lock.withLock {
            if frozen {
                isLensSwitchFrozen = true
                epoch &+= 1
            } else {
                isLensSwitchFrozen = false
                lastDispatchTimestamp = 0.0
                lensSwitchUnfreezeEpoch &+= 1
            }
        }
    }

    /// True while a physical lens switch convergence hold is freezing live grading ingestion.
    public func isLensSwitchFreezeActive() -> Bool {
        lock.withLock { isLensSwitchFrozen }
    }

    internal func currentLensSwitchUnfreezeEpoch() -> UInt64 {
        lock.withLock { lensSwitchUnfreezeEpoch }
    }

    /// Thread-safe O(1) snapshot for the 60fps Metal viewfinder render pass.
    public func snapshotState(for look: DefinitiveLookID) -> (state: V18GradingState, solvedUserEV: Float, masks: V18ProxyMasks, maskEpoch: UInt64) {
        lock.withLock {
            if activeLook != look {
                activeLook = look
                hasSampleForLook = false
                lastSampleLook = nil
                lastDispatchTimestamp = 0.0
                epoch &+= 1
                currentState = V18GradingState.neutral(
                    for: look,
                    padTone: currentState.padTone,
                    padColor: currentState.padColor
                )
                currentSolvedUserEV = 0.0
            }
            return (currentState, currentSolvedUserEV, currentMasks, maskEpoch)
        }
    }

    /// Schedules an asynchronous ~12 Hz v18 analysis pass if the planner is idle and either due
    /// (`timestamp - lastDispatchTimestamp >= 1/12 s`), newly switched look, or `forceImmediate`.
    /// Never blocks the caller.
    @discardableResult
    public func ingestViewfinderFrameIfDue(
        linearSRGBProxy: [Float],
        width: Int,
        height: Int,
        pixelBuffer: CVPixelBuffer? = nil,
        look: DefinitiveLookID,
        padTone: Float,
        padColor: Float,
        userEV: Float = 0.0,
        timestamp: CFTimeInterval = ProcessInfo.processInfo.systemUptime,
        forceImmediate: Bool = false
    ) -> Bool {
        _ = pixelBuffer
        guard width > 0, height > 0, linearSRGBProxy.count >= width * height * 4 else {
            return false
        }

        let safeUserEV: Float = userEV.isFinite ? userEV : 0.0

        let (shouldRun, capturedEpoch): (Bool, UInt64) = lock.withLock {
            if isLensSwitchFrozen {
                return (false, epoch)
            }
            let switchedLook = (activeLook != look)
            if switchedLook {
                activeLook = look
                hasSampleForLook = false
                lastSampleLook = nil
                lastDispatchTimestamp = 0.0
                epoch &+= 1
                currentState = V18GradingState.neutral(for: look, padTone: padTone, padColor: padColor)
                currentSolvedUserEV = 0.0
            }
            let needsFirst = switchedLook || !hasSampleForLook || (lastSampleLook != look)
            if !switchedLook && !needsFirst && !forceImmediate && isZoomFrozenLocked(now: timestamp) {
                return (false, epoch)
            }
            guard !isBusy else { return (false, epoch) }
            guard forceImmediate || needsFirst || (timestamp - lastDispatchTimestamp >= minUpdateIntervalSeconds) else {
                return (false, epoch)
            }
            isBusy = true
            lastDispatchTimestamp = timestamp
            return (true, epoch)
        }

        guard shouldRun else { return false }

        Task(priority: .utility) { [weak self] in
            guard let self else { return }

            let sky = SkySegmentationEngine.shared.predictSkyMaskIfReady(
                fromLinearSRGBRGBA32F: linearSRGBProxy,
                width: width,
                height: height
            )
            // Always run person segmentation on the upright, crop-matched, bias-compensated proxy
            // so viewfinder personMask aligns identically with skyMask and still captures.
            let person = PersonSegmentationEngine.predictPersonMask(
                fromLinearSRGBRGBA32F: linearSRGBProxy,
                width: width,
                height: height,
                accurate: false
            )

            let masks = V18ProxyMasks(
                skyMask: sky?.mask ?? [],
                skyWidth: sky?.width ?? 0,
                skyHeight: sky?.height ?? 0,
                personMask: person.mask,
                personWidth: person.width,
                personHeight: person.height,
                depthDisparity: [],
                depthWidth: 0,
                depthHeight: 0
            )

            let solved = V18SceneAnalyzer.solveFrameState(
                linearSRGBRGBA32F: linearSRGBProxy,
                width: width,
                height: height,
                look: look,
                masks: masks,
                padTone: padTone,
                padColor: padColor,
                userEV: safeUserEV,
                isViewfinder: true
            )

            self.lock.withLock {
                self.isBusy = false
                // Discard stale result if lens-switch frozen, look, or epoch changed mid-flight.
                guard !self.isLensSwitchFrozen, self.epoch == capturedEpoch, self.activeLook == look else {
                    return
                }

                let snapNow = (!self.hasSampleForLook || self.lastSampleLook != look)
                if !snapNow && self.isZoomFrozenLocked(now: ProcessInfo.processInfo.systemUptime) {
                    return
                }
                if snapNow {
                    self.currentState = solved
                    self.currentSolvedUserEV = safeUserEV
                    self.currentMasks = masks
                    self.maskEpoch &+= 1
                } else {
                    let prev = self.currentState
                    let sceneCut = abs(solved.p55L - prev.p55L) > 0.22
                        || abs(solved.resolvedKnobs.ev - prev.resolvedKnobs.ev) > 0.35
                    let a: Float = sceneCut ? 0.70 : self.emaAlpha
                    self.currentState = Self.blendState(previous: prev, next: solved, alpha: a)
                    self.currentSolvedUserEV = V18Math.mix(self.currentSolvedUserEV, safeUserEV, a)
                    self.currentMasks = Self.blendMasks(previous: self.currentMasks, next: masks, alpha: sceneCut ? 1.0 : max(a, 0.35))
                    self.maskEpoch &+= 1
                }
                self.hasSampleForLook = true
                self.lastSampleLook = look
            }
        }

        return true
    }

    private static func blendKnobs(
        previous p: V18ControllerKnobs,
        next n: V18ControllerKnobs,
        alpha a: Float
    ) -> V18ControllerKnobs {
        V18ControllerKnobs(
            ev: V18Math.mix(p.ev, n.ev, a),
            contrast: V18Math.mix(p.contrast, n.contrast, a),
            pivot: V18Math.mix(p.pivot, n.pivot, a),
            shLift: V18Math.mix(p.shLift, n.shLift, a),
            wbTemp: V18Math.mix(p.wbTemp, n.wbTemp, a),
            skyND: V18Math.mix(p.skyND, n.skyND, a),
            depthNF: V18Math.mix(p.depthNF, n.depthNF, a),
            subjWin: V18Math.mix(p.subjWin, n.subjWin, a),
            midVib: V18Math.mix(p.midVib, n.midVib, a),
            subDens: V18Math.mix(p.subDens, n.subDens, a)
        )
    }

    private static func blendState(
        previous p: V18GradingState,
        next n: V18GradingState,
        alpha a: Float
    ) -> V18GradingState {
        V18GradingState(
            lookID: n.lookID,
            rawKnobs: blendKnobs(previous: p.rawKnobs, next: n.rawKnobs, alpha: a),
            resolvedKnobs: blendKnobs(previous: p.resolvedKnobs, next: n.resolvedKnobs, alpha: a),
            nightCleanMud: V18Math.mix(p.nightCleanMud, n.nightCleanMud, a),
            halBoost: V18Math.mix(p.halBoost, n.halBoost, a),
            twiArchEV: V18Math.mix(p.twiArchEV, n.twiArchEV, a),
            fgKeyEV: V18Math.mix(p.fgKeyEV, n.fgKeyEV, a),
            darkK: V18Math.mix(p.darkK, n.darkK, a),
            p20L: V18Math.mix(p.p20L, n.p20L, a),
            p55L: V18Math.mix(p.p55L, n.p55L, a),
            padTone: n.padTone,
            padColor: n.padColor,
            skyFrac: V18Math.mix(p.skyFrac, n.skyFrac, a),
            perFrac: V18Math.mix(p.perFrac, n.perFrac, a),
            diagnosticTag: n.diagnosticTag,
            schemaVersion: n.schemaVersion,
            hasDepthMap: n.hasDepthMap
        )
    }

    private static func blendMasks(
        previous p: V18ProxyMasks,
        next n: V18ProxyMasks,
        alpha a: Float
    ) -> V18ProxyMasks {
        if a >= 0.999 { return n }

        func blendPlane(_ prev: [Float], _ next: [Float], alpha: Float) -> [Float] {
            guard prev.count == next.count, !next.isEmpty else { return next }
            var out = [Float](repeating: 0.0, count: next.count)
            #if canImport(Accelerate)
            // out = prev + alpha * (next - prev)
            var diff = [Float](repeating: 0.0, count: next.count)
            vDSP_vsub(prev, 1, next, 1, &diff, 1, vDSP_Length(next.count))
            var alphaVar = alpha
            vDSP_vsma(diff, 1, &alphaVar, prev, 1, &out, 1, vDSP_Length(next.count))
            #else
            for i in 0..<next.count {
                out[i] = prev[i] + (next[i] - prev[i]) * alpha
            }
            #endif
            return out
        }

        let sky = (p.skyWidth == n.skyWidth && p.skyHeight == n.skyHeight)
            ? blendPlane(p.skyMask, n.skyMask, alpha: a)
            : n.skyMask
        let per = (p.personWidth == n.personWidth && p.personHeight == n.personHeight)
            ? blendPlane(p.personMask, n.personMask, alpha: a)
            : n.personMask

        return V18ProxyMasks(
            skyMask: sky,
            skyWidth: n.skyWidth,
            skyHeight: n.skyHeight,
            personMask: per,
            personWidth: n.personWidth,
            personHeight: n.personHeight,
            depthDisparity: n.depthDisparity,
            depthWidth: n.depthWidth,
            depthHeight: n.depthHeight
        )
    }
}
