import CoreImage
import CoreML
import Foundation
import Metal
import os
import Vision

/// On-device MIT-licensed Microsoft MoGe-2 ViT-S (INT8 CoreML) metric depth engine
/// with compact Float16 sidecar caching and Vision-based smart subject auto-focus.
/// Runs strictly off-main-thread on low-priority queues — never touches the 60fps viewfinder.
enum DepthEngine {
    struct DepthMap: Sendable {
        let width: Int
        let height: Int
        /// Row-major (top-to-bottom) metric scene depth in meters.
        let meters: [Float]

        /// Median metric depth in meters around a top-left normalized point (fx, fy) in [0, 1]^2.
        func sampleFocusDistance(at focusPoint: [Double]) -> Float {
            guard width > 0, height > 0, meters.count == width * height else { return 2.0 }
            let fx = focusPoint.count >= 2 ? min(max(focusPoint[0], 0.0), 1.0) : 0.5
            let fy = focusPoint.count >= 2 ? min(max(focusPoint[1], 0.0), 1.0) : 0.46
            let cx = Int((fx * Double(width - 1)).rounded())
            let cy = Int((fy * Double(height - 1)).rounded())
            let rad = max(3, min(width, height) / 70)
            var patch: [Float] = []
            patch.reserveCapacity((2 * rad + 1) * (2 * rad + 1))
            let y0 = max(0, cy - rad), y1 = min(height - 1, cy + rad)
            let x0 = max(0, cx - rad), x1 = min(width - 1, cx + rad)
            for y in y0...y1 {
                let row = y * width
                for x in x0...x1 {
                    let v = meters[row + x]
                    if v.isFinite && v > 0.08 { patch.append(v) }
                }
            }
            guard !patch.isEmpty else { return 2.0 }
            patch.sort()
            return max(0.15, patch[patch.count / 2])
        }

        /// Converts this metric depth map (meters, smaller = near, larger = far) into a normalized
        /// `.r16Float` 2D `MTLTexture` with `0.0 = near` and `1.0 = far` using robust P2..P98
        /// percentile normalization matching `DepthTextureConverter.normalizeDepthSamples`.
        func makeNormalizedMTLTexture(device: MTLDevice) -> MTLTexture? {
            let count = width * height
            guard width > 0, height > 0, meters.count == count else { return nil }

            let minValid: Float = 1e-4
            let step = max(1, count / 4096)
            var validSub: [Float] = []
            validSub.reserveCapacity(min(count, 4096))
            var sampledTotal = 0
            for i in stride(from: 0, to: count, by: step) {
                sampledTotal += 1
                let v = meters[i]
                if v.isFinite && v > minValid {
                    validSub.append(v)
                }
            }
            guard sampledTotal > 0, Double(validSub.count) / Double(sampledTotal) >= 0.05 else {
                return nil
            }

            validSub.sort()
            let n = validSub.count
            let nearM = validSub[min(n - 1, Int(Double(n - 1) * 0.02))]
            let farM = validSub[min(n - 1, Int(Double(n - 1) * 0.98))]
            guard farM.isFinite && farM > minValid else { return nil }

            let span = max(farM - nearM, 0.25)
            let invSpan = 1.0 / span

            var halfBits = [UInt16](repeating: 0, count: count)
            for i in 0..<count {
                let v = meters[i]
                let norm: Float
                if v.isFinite && v > minValid {
                    norm = min(1.0, max(0.0, (v - nearM) * invSpan))
                } else {
                    norm = 0.0
                }
                halfBits[i] = Self.float32ToFloat16Bits(norm)
            }

            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .r16Float,
                width: width,
                height: height,
                mipmapped: false
            )
            desc.usage = [.shaderRead]
            desc.storageMode = .shared
            guard let texture = device.makeTexture(descriptor: desc) else { return nil }
            halfBits.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                texture.replace(
                    region: MTLRegionMake2D(0, 0, width, height),
                    mipmapLevel: 0,
                    withBytes: base,
                    bytesPerRow: width * MemoryLayout<UInt16>.size
                )
            }
            return texture
        }

        @inline(__always)
        private static func float32ToFloat16Bits(_ value: Float) -> UInt16 {
            guard value.isFinite else {
                return value.isNaN ? 0x7E00 : (value.sign == .minus ? 0xFC00 : 0x7C00)
            }
            let bits = value.bitPattern
            let sign = UInt16((bits >> 16) & 0x8000)
            let exp = Int((bits >> 23) & 0xFF) - 127
            let frac = bits & 0x007FFFFF
            if exp > 15 { return sign | 0x7C00 }
            if exp < -14 {
                if exp < -24 { return sign }
                let mant = (0x00800000 | frac) >> UInt32(-14 - exp + 13)
                return sign | UInt16(mant)
            }
            let hExp = UInt16(exp + 15) << 10
            let hFrac = UInt16((frac + 0x00001000) >> 13)
            if hFrac == 0x0400 {
                return sign | (UInt16(exp + 16) << 10)
            }
            return sign | hExp | hFrac
        }
    }

    private static let log = Logger(subsystem: "bettercam", category: "depth")
    private static let modelLock = NSLock()
    private static var cachedModel: MLModel?
    private static var modelLoadFailed = false

    private static let inferLock = NSLock()
    private static let renderSpace = CGColorSpace(name: CGColorSpace.sRGB)!
    private static let context = CIContext(options: [
        .workingColorSpace: CGColorSpace(name: CGColorSpace.extendedLinearSRGB)!,
        .cacheIntermediates: false,
        .priorityRequestLow: true,
    ])

    /// Sidecar magic: "BCMD" (BetterCam Metric Depth) + UInt16 version(1) + UInt16 width + UInt16 height + Float16[]
    private static let sidecarMagic: UInt32 = 0x444D4342 // "BCMD" little-endian
    private static let sidecarVersion: UInt16 = 1

    /// MoGe-2 ViT-S CoreML fixed landscape tracing dimensions (1 × 3 × 512 × 768).
    private static let modelW = 768
    private static let modelH = 512

    /// Sidecar URL next to the original photo (`Documents/Shots/<id>.depth`).
    static func sidecarURL(for rawURL: URL) -> URL {
        rawURL.deletingPathExtension().appendingPathExtension("depth")
    }

    /// Loads a cached metric depth sidecar from disk (< 1 ms).
    static func loadCached(for rawURL: URL) -> DepthMap? {
        let url = sidecarURL(for: rawURL)
        guard let data = try? Data(contentsOf: url), data.count >= 12 else { return nil }
        return data.withUnsafeBytes { raw -> DepthMap? in
            let magic = raw.load(fromByteOffset: 0, as: UInt32.self)
            let ver = raw.load(fromByteOffset: 4, as: UInt16.self)
            let w = Int(raw.load(fromByteOffset: 6, as: UInt16.self))
            let h = Int(raw.load(fromByteOffset: 8, as: UInt16.self))
            guard magic == sidecarMagic, ver == sidecarVersion, w > 0, h > 0 else { return nil }
            let count = w * h
            guard data.count == 12 + count * 2 else { return nil }
            let src = raw.baseAddress!.advanced(by: 12).assumingMemoryBound(to: Float16.self)
            var meters = [Float](repeating: 2.0, count: count)
            for i in 0..<count {
                let v = Float(src[i])
                meters[i] = (v.isFinite && v > 0.08) ? v : 100.0
            }
            return DepthMap(width: w, height: h, meters: meters)
        }
    }

    private static func saveSidecar(_ map: DepthMap, for rawURL: URL) {
        let count = map.width * map.height
        guard count > 0, map.meters.count == count else { return }
        var data = Data(capacity: 12 + count * 2)
        var magic = sidecarMagic
        var ver = sidecarVersion
        var w = UInt16(map.width)
        var h = UInt16(map.height)
        var pad: UInt16 = 0
        withUnsafeBytes(of: &magic) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: &ver) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: &w) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: &h) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: &pad) { data.append(contentsOf: $0) }
        var f16 = [Float16](repeating: 2.0, count: count)
        for i in 0..<count {
            f16[i] = Float16(min(max(map.meters[i], 0.08), 60000.0))
        }
        f16.withUnsafeBufferPointer { data.append(contentsOf: UnsafeRawBufferPointer($0)) }
        try? data.write(to: sidecarURL(for: rawURL), options: .atomic)
    }

    /// Pre-warms `MoGe2ViTS` asynchronously after launch so the very first photo has zero CoreML cold-load delay.
    static func warm() {
        DispatchQueue.global(qos: .background).asyncAfter(deadline: .now() + 1.2) {
            _ = loadModel()
        }
    }

    /// Loads `MoGe2ViTS.mlmodelc` from the app bundle (or compiles an `.mlpackage` fallback for CLI tests).
    private static func loadModel(explicitURL: URL? = nil) -> MLModel? {
        modelLock.lock()
        defer { modelLock.unlock() }
        if let m = cachedModel { return m }
        if modelLoadFailed && explicitURL == nil { return nil }

        // Use `.cpuAndGPU`: MoGe-2 ViT-S's scaledDotProductAttention + int8 blockwise ops are
        // arch-gated off ANE, and `.all` triggers a 30–90s cold ANE MIL compilation stall on first launch!
        // `.cpuAndGPU` loads in ~150ms and runs directly on Apple Silicon GPU in ~70–120ms.
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndGPU

        var candidateURLs: [URL] = []
        if let explicitURL { candidateURLs.append(explicitURL) }
        if let compiled = Bundle.main.url(forResource: "MoGe2ViTS", withExtension: "mlmodelc") {
            candidateURLs.append(compiled)
        }
        if let pkg = Bundle.main.url(forResource: "MoGe2ViTS", withExtension: "mlpackage") {
            candidateURLs.append(pkg)
        }

        for url in candidateURLs {
            do {
                let loadURL: URL
                if url.pathExtension == "mlpackage" {
                    loadURL = try MLModel.compileModel(at: url)
                } else {
                    loadURL = url
                }
                let model = try MLModel(contentsOf: loadURL, configuration: config)
                cachedModel = model
                log.info("Loaded MoGe2ViTS CoreML model from \(url.lastPathComponent, privacy: .public)")
                return model
            } catch {
                log.error("Failed to load MoGe2ViTS from \(url.path, privacy: .public): \(error.localizedDescription, privacy: .public)")
            }
        }
        modelLoadFailed = true
        return nil
    }

    /// Returns cached metric depth for `rawURL`, or runs MoGe-2 ViT-S once on `rgbImage` and persists `.depth`.
    /// `rgbImage` should be an sRGB/Display P3 display-referred preview image (e.g. V2 graded at ~768px)
    /// oriented identically to the developed still.
    static func ensureDepth(for rawURL: URL?, rgbImage: CIImage, modelURL: URL? = nil) -> DepthMap? {
        if let rawURL, let cached = loadCached(for: rawURL) {
            return cached
        }
        let start = ProcessInfo.processInfo.systemUptime
        guard let map = estimateMetricDepth(from: rgbImage, modelURL: modelURL) else { return nil }
        if let rawURL {
            saveSidecar(map, for: rawURL)
        }
        let ms = (ProcessInfo.processInfo.systemUptime - start) * 1000.0
        log.info("MoGe-2 metric depth \(map.width)x\(map.height) in \(String(format: "%.0f", ms), privacy: .public) ms")
        return map
    }

    /// Runs MoGe-2 ViT-S CoreML inference and recovers metric depth in meters via exact focal/shift optimization.
    static func estimateMetricDepth(from image: CIImage, modelURL: URL? = nil) -> DepthMap? {
        guard let model = loadModel(explicitURL: modelURL) else { return nil }

        let ext = image.extent
        guard ext.width > 16, ext.height > 16 else { return nil }
        let isPortrait = ext.height > ext.width

        // Rotate portrait photos 90° CCW into landscape 768×512 so MoGe-2 sees natural 3:2/4:3 geometry without squashing!
        var work = image.transformed(by: CGAffineTransform(translationX: -ext.minX, y: -ext.minY))
        if isPortrait {
            // Rotate 90° CW in UI/top-left coords (= -90° in CoreImage bottom-left coords):
            // pixel (x, y) in portrait WxH -> landscape HxW
            work = work
                .transformed(by: CGAffineTransform(rotationAngle: -.pi / 2))
            let re = work.extent
            work = work.transformed(by: CGAffineTransform(translationX: -re.minX, y: -re.minY))
        }

        let we = work.extent
        let sx = CGFloat(modelW) / max(we.width, 1)
        let sy = CGFloat(modelH) / max(we.height, 1)
        let resized = work.transformed(by: CGAffineTransform(scaleX: sx, y: sy))

        var rgba8 = [UInt8](repeating: 0, count: modelW * modelH * 4)
        context.render(
            resized,
            toBitmap: &rgba8,
            rowBytes: modelW * 4,
            bounds: CGRect(x: 0, y: 0, width: modelW, height: modelH),
            format: .RGBA8,
            colorSpace: renderSpace
        )

        // Pack into MLMultiArray Float32 [1, 3, 512, 768] in [0, 1] RGB (CHW planar layout)
        guard let inputArr = try? MLMultiArray(
            shape: [1, 3, NSNumber(value: modelH), NSNumber(value: modelW)],
            dataType: .float32
        ) else { return nil }

        let planeSize = modelW * modelH
        let ptr = inputArr.dataPointer.assumingMemoryBound(to: Float.self)
        let inv255: Float = 1.0 / 255.0
        for i in 0..<planeSize {
            ptr[i]                 = Float(rgba8[i * 4]) * inv255
            ptr[planeSize + i]     = Float(rgba8[i * 4 + 1]) * inv255
            ptr[planeSize * 2 + i] = Float(rgba8[i * 4 + 2]) * inv255
        }

        let output: MLFeatureProvider
        do {
            inferLock.lock()
            defer { inferLock.unlock() }
            let provider = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(multiArray: inputArr)])
            output = try model.prediction(from: provider)
        } catch {
            log.error("MoGe-2 CoreML prediction failed: \(error.localizedDescription, privacy: .public)")
            return nil
        }

        guard let pointsArr = output.featureValue(for: "points")?.multiArrayValue,
              let maskArr = output.featureValue(for: "mask")?.multiArrayValue,
              let scaleArr = output.featureValue(for: "metric_scale")?.multiArrayValue else {
            log.error("MoGe-2 CoreML missing expected outputs (points/mask/metric_scale)")
            return nil
        }

        let metricScale = readScalarFloat(scaleArr, index: 0)
        guard metricScale.isFinite && metricScale > 1e-4 else { return nil }

        // Extract points [1, 512, 768, 3] and mask [1, 512, 768] (Float16 or Float32)
        let n = modelW * modelH
        var px = [Float](repeating: 0, count: n)
        var py = [Float](repeating: 0, count: n)
        var pz = [Float](repeating: 0, count: n)
        var valid = [Bool](repeating: true, count: n)

        extractPointsAndMask(pointsArr: pointsArr, maskArr: maskArr, n: n, px: &px, py: &py, pz: &pz, valid: &valid)

        // Exact MoGe-2 recover_focal_shift on a 64×64 subsampled grid (< 0.4 ms!)
        let shift = recoverOptimalShift(px: px, py: py, pz: pz, valid: valid, width: modelW, height: modelH)

        // Compute metric depth in meters = (z + shift) * metric_scale
        var finiteSamples: [Float] = []
        finiteSamples.reserveCapacity(n / 16)
        var depthLand = [Float](repeating: 100.0, count: n)
        for i in 0..<n {
            let zCam = pz[i] + shift
            if valid[i] && zCam.isFinite && zCam > 0.005 {
                let m = zCam * metricScale
                if m.isFinite && m > 0.08 && m < 2000.0 {
                    depthLand[i] = m
                    if (i & 15) == 0 { finiteSamples.append(m) }
                } else {
                    valid[i] = false
                }
            } else {
                valid[i] = false
            }
        }
        finiteSamples.sort()
        let p995: Float = finiteSamples.isEmpty ? 50.0 : finiteSamples[Int(Double(finiteSamples.count - 1) * 0.995)]
        let farFill = min(500.0, max(80.0, p995 * 2.5))
        for i in 0..<n where !valid[i] {
            depthLand[i] = farFill
        }

        if !isPortrait {
            return DepthMap(width: modelW, height: modelH, meters: depthLand)
        }

        // Rotate depth map back 90° CCW to portrait (width = 512, height = 768)
        // Forward transform rotated image 90° CW: landscape (lx, ly) came from portrait (px = ly, py = H_p - 1 - lx)?
        // Wait: CoreImage bottom-left rotation by -pi/2 maps (x_bl, y_bl) -> (y_bl, W_p - 1 - x_bl).
        // In top-left bitmap coordinates:
        //   y_bl = H_p - 1 - y_tl, x_bl = x_tl
        //   new_x_bl = H_p - 1 - y_tl  =>  lx = H_p - 1 - py
        //   new_y_bl = W_p - 1 - x_tl  =>  ly = H_l - 1 - new_y_bl = W_p - 1 - (W_p - 1 - px) = px
        // Inverse: given portrait (px in 0..<512, py in 0..<768):
        //   lx = (modelW - 1) - py, ly = px
        let outW = modelH // 512
        let outH = modelW // 768
        var depthPort = [Float](repeating: farFill, count: outW * outH)
        for pyIdx in 0..<outH {
            let lx = (modelW - 1) - pyIdx
            let dstRow = pyIdx * outW
            for pxIdx in 0..<outW {
                let ly = pxIdx
                depthPort[dstRow + pxIdx] = depthLand[ly * modelW + lx]
            }
        }
        return DepthMap(width: outW, height: outH, meters: depthPort)
    }

    private static func readScalarFloat(_ arr: MLMultiArray, index: Int) -> Float {
        switch arr.dataType {
        case .float16:
            return Float(arr.dataPointer.assumingMemoryBound(to: Float16.self)[index])
        case .float32:
            return arr.dataPointer.assumingMemoryBound(to: Float.self)[index]
        case .double:
            return Float(arr.dataPointer.assumingMemoryBound(to: Double.self)[index])
        default:
            return arr[index].floatValue
        }
    }

    private static func extractPointsAndMask(
        pointsArr: MLMultiArray, maskArr: MLMultiArray, n: Int,
        px: inout [Float], py: inout [Float], pz: inout [Float], valid: inout [Bool]
    ) {
        let pStrides = pointsArr.strides.map(\.intValue)
        let mStrides = maskArr.strides.map(\.intValue)
        let pDense = (pStrides.count == 4 && pStrides[3] == 1 && pStrides[2] == 3 && pStrides[1] == modelW * 3)
        let mDense = (mStrides.count == 3 && mStrides[2] == 1 && mStrides[1] == modelW)

        if pDense && pointsArr.dataType == .float16 {
            let src = pointsArr.dataPointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<n {
                let k = i * 3
                px[i] = Float(src[k])
                py[i] = Float(src[k + 1])
                pz[i] = Float(src[k + 2])
            }
        } else if pDense && pointsArr.dataType == .float32 {
            let src = pointsArr.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<n {
                let k = i * 3
                px[i] = src[k]
                py[i] = src[k + 1]
                pz[i] = src[k + 2]
            }
        } else {
            let sY = pStrides[1], sX = pStrides[2], sC = pStrides[3]
            for y in 0..<modelH {
                for x in 0..<modelW {
                    let i = y * modelW + x
                    let base = y * sY + x * sX
                    px[i] = readScalarFloat(pointsArr, index: base)
                    py[i] = readScalarFloat(pointsArr, index: base + sC)
                    pz[i] = readScalarFloat(pointsArr, index: base + 2 * sC)
                }
            }
        }

        if mDense && maskArr.dataType == .float16 {
            let src = maskArr.dataPointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<n { valid[i] = Float(src[i]) > 0.5 }
        } else if mDense && maskArr.dataType == .float32 {
            let src = maskArr.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<n { valid[i] = src[i] > 0.5 }
        } else {
            let sY = mStrides[1], sX = mStrides[2]
            for y in 0..<modelH {
                for x in 0..<modelW {
                    valid[y * modelW + x] = readScalarFloat(maskArr, index: y * sY + x * sX) > 0.5
                }
            }
        }
    }

    /// 1D optimal Z-shift recovery matching Microsoft MoGe-2 `solve_optimal_focal_shift`:
    /// minimizes sum |f(s) * (x,y)/(z+s) - (u,v)|^2 over a 64×64 grid in < 0.4 ms.
    private static func recoverOptimalShift(
        px: [Float], py: [Float], pz: [Float], valid: [Bool], width: Int, height: Int
    ) -> Float {
        let gW = 64, gH = 64
        let aspect = Double(width) / Double(height)
        let diag = sqrt(1.0 + aspect * aspect)
        let spanX = aspect / diag
        let spanY = 1.0 / diag

        var sx: [Double] = [], sy: [Double] = [], sz: [Double] = []
        var su: [Double] = [], sv: [Double] = []
        sx.reserveCapacity(gW * gH); sy.reserveCapacity(gW * gH); sz.reserveCapacity(gW * gH)
        su.reserveCapacity(gW * gH); sv.reserveCapacity(gW * gH)

        var minZ = Double.infinity
        for gy in 0..<gH {
            let y = Int((Double(gy) + 0.5) * Double(height) / Double(gH))
            let v = -spanY + 2.0 * spanY * (Double(y) + 0.5) / Double(height)
            let row = y * width
            for gx in 0..<gW {
                let x = Int((Double(gx) + 0.5) * Double(width) / Double(gW))
                let idx = row + x
                guard valid[idx] else { continue }
                let xv = Double(px[idx]), yv = Double(py[idx]), zv = Double(pz[idx])
                guard xv.isFinite, yv.isFinite, zv.isFinite else { continue }
                let u = -spanX + 2.0 * spanX * (Double(x) + 0.5) / Double(width)
                sx.append(xv); sy.append(yv); sz.append(zv)
                su.append(u); sv.append(v)
                if zv < minZ { minZ = zv }
            }
        }
        let m = sx.count
        guard m >= 32 else { return 0 }

        func loss(_ shift: Double) -> Double {
            var num = 0.0, den = 0.0
            for i in 0..<m {
                let d = sz[i] + shift
                if d <= 1e-4 { return 1e18 }
                let inv = 1.0 / d
                let xp = sx[i] * inv, yp = sy[i] * inv
                num += xp * su[i] + yp * sv[i]
                den += xp * xp + yp * yp
            }
            guard den > 1e-12 else { return 1e18 }
            let f = num / den
            var err = 0.0
            for i in 0..<m {
                let inv = 1.0 / (sz[i] + shift)
                let ex = f * sx[i] * inv - su[i]
                let ey = f * sy[i] * inv - sv[i]
                err += ex * ex + ey * ey
            }
            return err
        }

        // Coarse bracket search + golden-section refinement (guaranteed convergence, zero NaNs!)
        let loBound = max(-minZ + 0.02, -5.0)
        var bestS = max(0.0, loBound)
        var bestL = loss(bestS)
        let steps = 40
        let hiBound = max(bestS + 6.0, 6.0)
        for k in 0...steps {
            let cand = loBound + (hiBound - loBound) * Double(k) / Double(steps)
            let l = loss(cand)
            if l < bestL { bestL = l; bestS = cand }
        }
        var a = max(loBound, bestS - (hiBound - loBound) / Double(steps))
        var b = min(hiBound, bestS + (hiBound - loBound) / Double(steps))
        let phi = 0.6180339887498949
        var c = b - phi * (b - a)
        var d = a + phi * (b - a)
        var fc = loss(c), fd = loss(d)
        for _ in 0..<24 {
            if fc < fd {
                b = d; d = c; fd = fc
                c = b - phi * (b - a); fc = loss(c)
            } else {
                a = c; c = d; fc = fd
                d = a + phi * (b - a); fd = loss(d)
            }
        }
        return Float(0.5 * (a + b))
    }

    // MARK: - Hardware-Aligned Multi-Zone AF (Depth + Optical Sharpness + Portrait Gate)

    /// Detects the true photographic subject focus point `[x, y]` (top-left normalized [0, 1]^2)
    /// when the user did not manually tap-to-focus at capture:
    ///   1. Computes the dominant foreground/central subject depth from `depth` (central 45% AF zone).
    ///   2. Accepts a Vision face ONLY when it is a genuine portrait subject (large enough, central,
    ///      and NOT sitting far behind a closer central subject — prevents hijacking focus onto a tiny
    ///      background bystander when shooting a foreground object!).
    ///   3. Otherwise runs a 7×7 multi-zone optical AF grid combining actual lens sharpness energy
    ///      (Tenengrad gradient in the captured photo), center weighting, and dominant foreground proximity.
    static func detectAutoFocusPoint(in image: CIImage, depth: DepthMap? = nil) -> [Double] {
        let ext = image.extent
        guard ext.width > 16, ext.height > 16 else { return [0.5, 0.48] }
        let scale = min(1.0, 384.0 / max(ext.width, ext.height))
        let small = image
            .transformed(by: CGAffineTransform(translationX: -ext.minX, y: -ext.minY))
            .transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        let b = small.extent.integral
        let w = Int(b.width), h = Int(b.height)
        guard w >= 24, h >= 24 else { return [0.5, 0.48] }

        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        context.render(small, toBitmap: &rgba, rowBytes: w * 4, bounds: b, format: .RGBA8, colorSpace: renderSpace)

        // 1. Estimate dominant central subject depth (25th percentile in central 45%×45% AF zone)
        let centerNearDepth: Float? = depth.map { d in
            var vals: [Float] = []
            let x0 = Int(Double(d.width) * 0.275), x1 = Int(Double(d.width) * 0.725)
            let y0 = Int(Double(d.height) * 0.275), y1 = Int(Double(d.height) * 0.725)
            vals.reserveCapacity(((x1 - x0) / 4 + 1) * ((y1 - y0) / 4 + 1))
            for y in stride(from: y0, to: y1, by: 4) {
                let row = y * d.width
                for x in stride(from: x0, to: x1, by: 4) {
                    let v = d.meters[row + x]
                    if v.isFinite && v > 0.10 { vals.append(v) }
                }
            }
            guard !vals.isEmpty else { return 2.0 }
            vals.sort()
            return vals[Int(Double(vals.count - 1) * 0.25)]
        }

        // 2. Vision Face + Foreground Instance Subject Lock (locks cleanly onto faces, people, pets, laptops, objects!)
        if let cg = context.createCGImage(small, from: b, format: .RGBA8, colorSpace: renderSpace) {
            let handler = VNImageRequestHandler(cgImage: cg, orientation: .up, options: [:])
            let faceReq = VNDetectFaceRectanglesRequest()
            if (try? handler.perform([faceReq])) != nil,
               let faces = faceReq.results, !faces.isEmpty {
                let candidates = faces.filter { f in
                    let box = f.boundingBox
                    let area = box.width * box.height
                    // Must be a true portrait face (>= 1.8% of frame area)
                    guard area >= 0.018 else { return false }
                    guard box.midX >= 0.12 && box.midX <= 0.88 && box.midY >= 0.12 && box.midY <= 0.88 else { return false }
                    // Must NOT sit far behind a dominant closer foreground subject!
                    if let d = depth, let nearZ = centerNearDepth {
                        let fx = Double(box.midX)
                        let fy = 1.0 - Double(box.minY + box.height * 0.62)
                        let faceZ = d.sampleFocusDistance(at: [fx, fy])
                        if faceZ > nearZ * 1.55 { return false }
                    }
                    return true
                }
                if let best = candidates.max(by: { a, b in
                    let scoreA = (a.boundingBox.width * a.boundingBox.height) / (0.35 + hypot(a.boundingBox.midX - 0.5, a.boundingBox.midY - 0.5))
                    let scoreB = (b.boundingBox.width * b.boundingBox.height) / (0.35 + hypot(b.boundingBox.midX - 0.5, b.boundingBox.midY - 0.5))
                    return scoreA < scoreB
                }) {
                    let box = best.boundingBox
                    let fx = min(max(Double(box.midX), 0.10), 0.90)
                    let fy = min(max(1.0 - Double(box.minY + box.height * 0.62), 0.10), 0.90)
                    return [fx, fy]
                }
            }

            // 2B. Apple Vision Foreground Instance Mask: identifies the actual hero subject (person on couch,
            //     laptop, dog, mug) without ever being fooled by high-frequency background windows or rugs!
            if #available(iOS 17.0, macOS 14.0, *) {
                let fgReq = VNGenerateForegroundInstanceMaskRequest()
                if (try? handler.perform([fgReq])) != nil,
                   let obs = fgReq.results?.first,
                   !obs.allInstances.isEmpty,
                   let maskPB = try? obs.generateScaledMaskForImage(forInstances: obs.allInstances, from: handler) {
                    CVPixelBufferLockBaseAddress(maskPB, .readOnly)
                    defer { CVPixelBufferUnlockBaseAddress(maskPB, .readOnly) }
                    let mw = CVPixelBufferGetWidth(maskPB)
                    let mh = CVPixelBufferGetHeight(maskPB)
                    let rowBytes = CVPixelBufferGetBytesPerRow(maskPB)
                    if let base = CVPixelBufferGetBaseAddress(maskPB), mw > 8, mh > 8 {
                        let ptr = base.assumingMemoryBound(to: Float.self)
                        let floatStride = rowBytes / MemoryLayout<Float>.size
                        var sumX = 0.0, sumY = 0.0, sumW = 0.0
                        let step = max(1, min(mw, mh) / 96)
                        var totalSamples = 0
                        for y in stride(from: 0, to: mh, by: step) {
                            let row = y * floatStride
                            for x in stride(from: 0, to: mw, by: step) {
                                totalSamples += 1
                                let v = Double(ptr[row + x])
                                if v > 0.5 {
                                    sumX += Double(x) * v
                                    sumY += Double(y) * v
                                    sumW += v
                                }
                            }
                        }
                        let coverage = sumW / Double(max(totalSamples, 1))
                        if coverage >= 0.04 && coverage <= 0.72 && sumW > 1.0 {
                            let fx = min(max((sumX / sumW) / Double(mw), 0.12), 0.88)
                            let fy = min(max((sumY / sumW) / Double(mh), 0.12), 0.88)
                            return [fx, fy]
                        }
                    }
                }
            }
        }

        // 3. Multi-Zone Optical AF (7×7 central grid fusing actual captured sharpness + foreground prominence + center bias)
        var luma = [Float](repeating: 0, count: w * h)
        for i in 0..<(w * h) {
            let r = Float(rgba[i * 4]), g = Float(rgba[i * 4 + 1]), bl = Float(rgba[i * 4 + 2])
            luma[i] = (0.2126 * r + 0.7152 * g + 0.0722 * bl) * (1.0 / 255.0)
        }

        var bestScore: Double = -1.0
        var bestPt: [Double] = [0.5, 0.48]
        let gridN = 7
        for gy in 0..<gridN {
            let ny = 0.20 + 0.60 * (Double(gy) + 0.5) / Double(gridN)
            let py0 = max(1, Int((ny - 0.04) * Double(h)))
            let py1 = min(h - 2, Int((ny + 0.04) * Double(h)))
            for gx in 0..<gridN {
                let nx = 0.20 + 0.60 * (Double(gx) + 0.5) / Double(gridN)
                let px0 = max(1, Int((nx - 0.04) * Double(w)))
                let px1 = min(w - 2, Int((nx + 0.04) * Double(w)))

                // Tenengrad optical sharpness energy inside this AF zone (ignoring clipped highlight blobs)
                var sharpSum = 0.0
                var count = 0
                for y in stride(from: py0, to: py1, by: 2) {
                    let row = y * w
                    for x in stride(from: px0, to: px1, by: 2) {
                        let c = luma[row + x]
                        if c > 0.96 { continue }
                        let gxVal = Double(luma[row + x + 1] - luma[row + x - 1])
                        let gyVal = Double(luma[row + w + x] - luma[row - w + x])
                        sharpSum += gxVal * gxVal + gyVal * gyVal
                        count += 1
                    }
                }
                let sharp = count > 4 ? sqrt(sharpSum / Double(count)) : 0.0

                // Photographic center weight
                let distC = hypot(nx - 0.50, ny - 0.48)
                let centerW = exp(-(distC * distC) / (2.0 * 0.28 * 0.28))

                // Depth prominence weight: favors the dominant foreground/central subject over far background walls
                var depthW = 1.0
                if let d = depth, let nearZ = centerNearDepth {
                    let z = Double(d.sampleFocusDistance(at: [nx, ny]))
                    let ratio = z / max(Double(nearZ), 0.15)
                    // Strong preference for planes near the dominant foreground subject (ratio ~ 0.8..1.35)
                    depthW = 1.0 / (0.35 + max(0.0, ratio - 1.05) * 1.8 + max(0.0, 0.70 - ratio) * 0.8)
                }

                let score = (0.04 + sharp) * centerW * depthW
                if score > bestScore {
                    bestScore = score
                    bestPt = [nx, ny]
                }
            }
        }
        return bestPt
    }
}
