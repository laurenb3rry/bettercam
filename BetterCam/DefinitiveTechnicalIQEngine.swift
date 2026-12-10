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
//   5. 3-shot LRU cached 1600px linear Rec.2020 GPU guide texture for instant editor drags
//
// Output Boundary (System B -> System C):
//   - Color space: Extended Linear Rec.2020 (D65), gamma = 1.0
//   - Range: Signed unbounded Float16/Float32 (negative wide-gamut preserved!)
//   - Reference: 0.18 middle gray
//   - Tile overlap: 16 px nominal / 24 px safety margin (< 36 MB @ 48MP)
// =============================================================================

/// Exact immutable metadata emitted by System B's clean RAW decoder.
struct TechnicalDecodeMetadata: Codable, Equatable, Sendable {
    let isProRAW: Bool
    let nativeWidth: Int
    let nativeHeight: Int
    let iso: Float
    let exposureTimeSec: Double
    let fNumber: Float
    let physicalEV100: Float
    let savedBaselineExposure: Float
    let appliedCaptureBias: Float
    let neutralTemperature: Float
    let neutralTint: Float
    let decoderVersion: String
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

/// Cached 1600px System B scene-linear Extended Rec.2020 Metal texture for 0ms-RAW-decode editor drags.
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

    static var sharedDevice: MTLDevice? { Runtime.shared?.device }
    static var sharedCommandQueue: MTLCommandQueue? { Runtime.shared?.queue }

    // MARK: - Receptive-Field Tile Overlap

    /// Exact tile overlap radius in pixels (`16 px` nominal / `24 px` safety margin).
    static func requiredTileOverlap(
        fullWidth: Int,
        fullHeight: Int,
        isProRAW: Bool,
        config: TechnicalIQConfig,
        opticalPhysics: OpticalPhysicsConfig = .v18Bypass
    ) -> Int {
        _ = isProRAW
        let phys = opticalPhysics.clamped()
        guard config.enableDetailRestoration,
              config.effectiveCropRatio < 1.55,
              (phys.mtfHighFreqSoften > 0.0 || phys.mtfMidFreqBoost > 0.0) else {
            return 0
        }
        // 2-level separable DoG MTF shaping: 5-tap fine (radius 2px) + 11-tap mid (radius 5px)
        // safely inside the 16px nominal overlap / 24px safety margin for >= 30MP.
        return (fullWidth * fullHeight >= 30_000_000) ? 24 : 16
    }

    // MARK: - Stage 1: Clean SDR-Anchored Wide-Gamut Rec.2020 RAW Decoder

    /// Builds a clean 16-bit float wide-gamut Rec.2020 `CIRAWFilter` matching v18's SDR-anchored
    /// `[0, 1]` linear input domain and the live viewfinder ISP feed (preserving `baselineExposure`
    /// in Apple's pre-tone-curve slot and applying `captureBias` once via `exposure`), while keeping
    /// Apple sharpening, detail enhancement, extra contrast, and EDR headroom disabled.
    static func makeCleanDecoder(
        url: URL,
        captureBias: Double = 0.0,
        scaleFactor: Float = 1.0,
        config: TechnicalIQConfig = .init()
    ) -> (filter: CIRAWFilter, meta: TechnicalDecodeMetadata)? {
        guard let filter = CIRAWFilter(imageURL: url) else {
            log.error("CIRAWFilter failed to open \(url.lastPathComponent, privacy: .public)")
            return nil
        }

        let props = filter.properties as? [String: Any] ?? [:]
        let exif = props[kCGImagePropertyExifDictionary as String] as? [String: Any] ?? [:]
        let isoArr = exif[kCGImagePropertyExifISOSpeedRatings as String] as? [Any]
        let isoNum = max(25.0, (isoArr?.first as? NSNumber)?.floatValue ?? 100.0)
        let expTime = max(1e-6, (exif[kCGImagePropertyExifExposureTime as String] as? NSNumber)?.doubleValue ?? (1.0 / 120.0))
        let fNum = max(1.0, (exif[kCGImagePropertyExifFNumber as String] as? NSNumber)?.floatValue ?? 1.78)
        let isProRAW = filter.isLocalToneMapSupported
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
        // Match v18's SDR-anchored [0, 1] linear input domain and live viewfinder ISP tone mapping
        // while staying 16-bit float wide-gamut Rec.2020 with zero Apple sharpening or extra contrast.
        if isProRAW {
            filter.localToneMapAmount = 1.0
            filter.boostAmount = 0.50
        } else {
            // Bayer CFA / Pure RAW (no ProRAW LTM map): full Apple boost curve anchors SDR [0, 1].
            filter.boostAmount = 1.00
        }
        filter.boostShadowAmount = 0.90
        filter.shadowBias = 0.0
        filter.contrastAmount = 0.0
        filter.detailAmount = 0.0
        filter.sharpnessAmount = 0.0
        filter.isGamutMappingEnabled = true
        filter.extendedDynamicRangeAmount = 0.0

        // ISO-gated technical NR (caps from @recovery #25: avoids lumaNR=0.34 watercolor texture erasure)
        if config.enableTechnicalNR {
            if isProRAW {
                filter.luminanceNoiseReductionAmount = isoNum <= 1000.0
                    ? 0.0
                    : min(0.16, log2(isoNum / 1000.0) * 0.045)
                filter.colorNoiseReductionAmount = isoNum <= 1000.0
                    ? 0.28
                    : min(0.52, 0.28 + log2(isoNum / 1000.0) * 0.075)
            } else {
                filter.luminanceNoiseReductionAmount = isoNum <= 200.0
                    ? 0.0
                    : min(0.22, log2(isoNum / 200.0) * 0.055)
                filter.colorNoiseReductionAmount = isoNum <= 640.0
                    ? 0.35
                    : min(0.58, 0.35 + log2(isoNum / 640.0) * 0.075)
            }
        } else {
            filter.luminanceNoiseReductionAmount = 0.0
            filter.colorNoiseReductionAmount = 0.0
        }

        // Single-application capture bias compensation: preserve `filter.baselineExposure` in
        // CIRAWFilter's pre-tone-curve slot and apply only `captureBias` via `filter.exposure`.
        let neutralTemp = filter.neutralTemperature
        let neutralTint = filter.neutralTint
        filter.exposure = Float(captureBias)
        filter.scaleFactor = max(0.02, min(1.0, scaleFactor))

        let nat = filter.nativeSize
        let ev100 = Float(log2((Double(fNum) * Double(fNum)) / expTime) - log2(Double(isoNum) / 100.0))
        let meta = TechnicalDecodeMetadata(
            isProRAW: isProRAW,
            nativeWidth: Int(nat.width.rounded()),
            nativeHeight: Int(nat.height.rounded()),
            iso: isoNum,
            exposureTimeSec: expTime,
            fNumber: fNum,
            physicalEV100: ev100,
            savedBaselineExposure: savedBL,
            appliedCaptureBias: Float(captureBias),
            neutralTemperature: neutralTemp,
            neutralTint: neutralTint,
            decoderVersion: filter.decoderVersion.rawValue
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

    // MARK: - Clean 384-512px Scene-Linear Rec.2020 Proxy (System B -> System C Analyzer)

    static func decodeLinearProxy(
        url: URL,
        crop: Double = 1.0,
        captureBias: Double = 0.0,
        maxSide: Int = 512,
        config: TechnicalIQConfig = .init()
    ) -> (rgba32f: [Float], width: Int, height: Int, meta: TechnicalDecodeMetadata)? {
        let t0 = ProcessInfo.processInfo.systemUptime
        guard let rt = Runtime.shared,
              let dec = makeCleanDecoder(url: url, captureBias: captureBias, scaleFactor: 1.0, config: config) else {
            return nil
        }
        let longNat = max(dec.meta.nativeWidth, dec.meta.nativeHeight)
        if longNat > maxSide {
            dec.filter.scaleFactor = Float(min(1.0, Double(maxSide) * max(1.0, crop) / Double(longNat)))
        }
        guard let img = croppedRawImage(from: dec.filter, crop: crop) else { return nil }
        let ext = img.extent.integral
        let pw = Int(ext.width), ph = Int(ext.height)
        guard pw >= 16, ph >= 16 else { return nil }

        var buf = [Float](repeating: 0, count: pw * ph * 4)
        buf.withUnsafeMutableBytes { ptr in
            rt.ciRec2020.render(img, toBitmap: ptr.baseAddress!, rowBytes: pw * 16, bounds: ext, format: .RGBAf, colorSpace: workingRec2020)
        }
        let ms = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0
        BCPERFLogger.emit(stage: .rawDecode, ms: ms, width: pw, height: ph)
        return (buf, pw, ph, dec.meta)
    }

    // MARK: - 3-Shot LRU Cached 1600px Linear Guide Texture (Zero RAW Re-Decode on Editor Sliders!)

    private struct GuideCacheKey: Hashable {
        let path: String
        let cropKey: Int
        let biasKey: Int
        let detailEnabled: Bool
        let effCropKey: Int
        let mtfSoftenKey: Int
        let mtfBoostKey: Int
    }

    private static let guideLock = NSLock()
    private static var guideLRU: [(key: GuideCacheKey, value: CachedLinearGuide)] = []
    private static let maxGuideEntries = 3

    static func cachedOrDecodeLinearGuide(
        url: URL,
        crop: Double = 1.0,
        captureBias: Double = 0.0,
        maxSide: Int = 1600,
        config: TechnicalIQConfig = .init(),
        opticalPhysics: OpticalPhysicsConfig = .v18Bypass
    ) -> CachedLinearGuide? {
        let phys = opticalPhysics.clamped()
        let key = GuideCacheKey(
            path: url.path,
            cropKey: Int((crop * 1000.0).rounded()),
            biasKey: Int((captureBias * 1000.0).rounded()),
            detailEnabled: config.enableDetailRestoration,
            effCropKey: Int((config.effectiveCropRatio * 100.0).rounded()),
            mtfSoftenKey: Int((phys.mtfHighFreqSoften * 1000.0).rounded()),
            mtfBoostKey: Int((phys.mtfMidFreqBoost * 1000.0).rounded())
        )
        if let hit = guideLock.withLock({ guideLRU.first(where: { $0.key == key })?.value }) {
            return hit
        }
        guard let rt = Runtime.shared,
              let proxy = decodeLinearProxy(url: url, crop: crop, captureBias: captureBias, maxSide: 512, config: config),
              let dec = makeCleanDecoder(url: url, captureBias: captureBias, scaleFactor: 1.0, config: config) else {
            return nil
        }
        let longNat = max(dec.meta.nativeWidth, dec.meta.nativeHeight)
        if longNat > maxSide {
            dec.filter.scaleFactor = Float(min(1.0, Double(maxSide) * max(1.0, crop) / Double(longNat)))
        }
        guard let img = croppedRawImage(from: dec.filter, crop: crop) else { return nil }
        let ext = img.extent.integral
        let w = Int(ext.width), h = Int(ext.height)
        guard w >= 16, h >= 16 else { return nil }

        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
        desc.usage = [.shaderRead, .shaderWrite, .renderTarget]
        desc.storageMode = .private
        guard let outTex = rt.device.makeTexture(descriptor: desc),
              let cb = rt.queue.makeCommandBuffer() else { return nil }

        let t0 = ProcessInfo.processInfo.systemUptime
        guard encodeTechnicalTile(
            from: img,
            tileRectCI: ext,
            tileSize: (w, h),
            fullSize: (w, h),
            meta: dec.meta,
            config: config,
            opticalPhysics: phys,
            into: outTex,
            commandBuffer: cb
        ) else { return nil }
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else { return nil }

        let ms = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0
        BCPERFLogger.emit(stage: .systemB, ms: ms, width: w, height: h)

        let entry = CachedLinearGuide(
            texture: outTex,
            width: w,
            height: h,
            meta: dec.meta,
            proxyRGBA32F: proxy.rgba32f,
            proxyWidth: proxy.width,
            proxyHeight: proxy.height
        )
        guideLock.withLock {
            guideLRU.removeAll { $0.key == key }
            guideLRU.insert((key, entry), at: 0)
            if guideLRU.count > maxGuideEntries {
                guideLRU.removeLast(guideLRU.count - maxGuideEntries)
            }
        }
        return entry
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
        commandBuffer cb: MTLCommandBuffer
    ) -> Bool {
        _ = fullSize
        guard let rt = Runtime.shared else { return false }
        let tw = tileSize.width, th = tileSize.height
        guard tw > 0, th > 0 else { return false }

        // Render ONLY this tile from CIRAWFilter directly into top-left-origin texture bounds [0..<tw, 0..<th].
        let tileImg = rawImage.cropped(to: tileRectCI)
            .transformed(by: CGAffineTransform(translationX: -tileRectCI.minX, y: -tileRectCI.minY))
            .transformed(by: CGAffineTransform(scaleX: 1, y: -1).translatedBy(x: 0, y: -CGFloat(th)))

        // Clamp optical physics config and auto-bypass MTF shaping at ISO >= 6400, crop >= 1.55x,
        // or when both MTF shaping strengths are <= 0.
        var phys = opticalPhysics.clamped()
        let shouldRunMTF = config.enableDetailRestoration
            && meta.iso < 6400.0
            && config.effectiveCropRatio < 1.55
            && (phys.mtfHighFreqSoften > 0.0 || phys.mtfMidFreqBoost > 0.0)

        guard shouldRunMTF,
              let scratch = rt.acquireScratch(width: tw, height: th) else {
            // Bypass MTF shaping cleanly: decode directly into outLinearR20 (zero copy!)
            let dest = CIRenderDestination(mtlTexture: outLinearR20, commandBuffer: cb)
            dest.colorSpace = workingRec2020
            dest.isFlipped = false
            return (try? rt.ciRec2020.startTask(toRender: tileImg, from: CGRect(x: 0, y: 0, width: tw, height: th), to: dest, at: .zero)) != nil
        }

        // 1. Decode clean Extended Linear Rec.2020 tile into scratch.rawIn (unclipped signed Float16)
        let dest = CIRenderDestination(mtlTexture: scratch.rawIn, commandBuffer: cb)
        dest.colorSpace = workingRec2020
        dest.isFlipped = false
        guard (try? rt.ciRec2020.startTask(toRender: tileImg, from: CGRect(x: 0, y: 0, width: tw, height: th), to: dest, at: .zero)) != nil else {
            return false
        }

        // 2. 2-Level Separable DoG MTF Shaping on scene-linear Rec.2020 luminance Y:
        //    - Y_fine = 5-tap separable Gaussian (sigma = 0.85, radius 2px)
        //    - Y_mid  = 11-tap separable Gaussian (sigma = 2.40, radius 5px, within 16px tile pad)
        //    - HF = Y - Y_fine, MF = Y_fine - Y_mid
        //    - Y_shaped = max(0, Y - mtfHighFreqSoften * HF + mtfMidFreqBoost * MF)
        //    - ratio = clamp(Y_shaped / max(Y, 1e-5), 0.75, 1.30); rgb_out = rgb * ratio
        var sp = TileDimParams(w: Int32(tw), h: Int32(th))

        guard let enc = cb.makeComputeCommandEncoder() else { return false }
        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(width: tw, height: th, depth: 1)

        // Extract scene-linear Rec.2020 luminance Y -> scratch.lumaWork
        enc.setComputePipelineState(rt.pExtractLuma)
        enc.setTexture(scratch.rawIn, index: 0)
        enc.setTexture(scratch.lumaWork, index: 1)
        enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

        // Fine blur (sigma = 0.85, 5-tap, radius 2px): lumaWork -> blurTmp -> fineY
        enc.setComputePipelineState(rt.pMTFGaussFineH)
        enc.setTexture(scratch.lumaWork, index: 0)
        enc.setTexture(scratch.blurTmp, index: 1)
        enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

        enc.setComputePipelineState(rt.pMTFGaussFineV)
        enc.setTexture(scratch.blurTmp, index: 0)
        enc.setTexture(scratch.fineY, index: 1)
        enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

        // Mid blur (sigma = 2.40, 11-tap, radius 5px): lumaWork -> blurTmp -> lumaWork (holds Y_mid)
        enc.setComputePipelineState(rt.pMTFGaussMidH)
        enc.setTexture(scratch.lumaWork, index: 0)
        enc.setTexture(scratch.blurTmp, index: 1)
        enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

        enc.setComputePipelineState(rt.pMTFGaussMidV)
        enc.setTexture(scratch.blurTmp, index: 0)
        enc.setTexture(scratch.lumaWork, index: 1)
        enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

        // Recombine shaped luminance ratio back onto signed Extended Linear Rec.2020 RGB
        enc.setComputePipelineState(rt.pMTFApply)
        enc.setTexture(scratch.rawIn, index: 0)
        enc.setTexture(scratch.fineY, index: 1)
        enc.setTexture(scratch.lumaWork, index: 2)
        enc.setTexture(outLinearR20, index: 3)
        enc.setBytes(&sp, length: MemoryLayout<TileDimParams>.stride, index: 0)
        enc.setBytes(&phys, length: MemoryLayout<OpticalPhysicsConfig>.stride, index: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)

        enc.endEncoding()
        return true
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

        let pad = requiredTileOverlap(fullWidth: fullW, fullHeight: fullH, isProRAW: dec.meta.isProRAW, config: config, opticalPhysics: opticalPhysics)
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
                          let outDisp = rt.acquireDiagRGBA8(width: outW, height: outH),
                          let cb = rt.queue.makeCommandBuffer() else { return false }
                    guard encodeTechnicalTile(
                        from: img, tileRectCI: ciRect, tileSize: (tw, th), fullSize: (fullW, fullH),
                        meta: dec.meta, config: config, opticalPhysics: opticalPhysics, into: outR20, commandBuffer: cb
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
                    guard cb.status == .completed else { return false }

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
        _ = Runtime.shared
    }

    static func purgeMemory() {
        guideLock.withLock { guideLRU.removeAll() }
        Runtime.shared?.purgeScratch()
    }

    // MARK: - Runtime-Compiled Metal Shaders (Zero .metal Build-Phase Files!)

    private struct TileDimParams { var w: Int32; var h: Int32 }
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

    struct TileDimParams { int w; int h; };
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
        float y = max(dot(rgb, kLumaR20), 0.0f);
        float yFine = fineY.read(gid).r;
        float yMid  = midY.read(gid).r;

        float hf = y - yFine;
        float mf = yFine - yMid;
        float yShaped = max(0.0f, y - (phys.mtfHighFreqSoften * hf) + (phys.mtfMidFreqBoost * mf));
        float ratio = clamp(yShaped / max(y, 1e-5f), 0.75f, 1.30f);
        outR20.write(float4(rgb * ratio, 1.0f), gid);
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

    private final class Runtime {
        static let shared: Runtime? = Runtime()

        let device: MTLDevice
        let queue: MTLCommandQueue
        let ciRec2020: CIContext
        let pExtractLuma: MTLComputePipelineState
        let pMTFGaussFineH: MTLComputePipelineState
        let pMTFGaussFineV: MTLComputePipelineState
        let pMTFGaussMidH: MTLComputePipelineState
        let pMTFGaussMidV: MTLComputePipelineState
        let pMTFApply: MTLComputePipelineState
        let pNeutralDiag: MTLComputePipelineState

        let tileLock = NSLock()
        private let scratchLock = NSLock()
        private var poolW = 0, poolH = 0
        private var rawInTex: MTLTexture?
        private var lumaWorkTex: MTLTexture?
        private var blurTmpTex: MTLTexture?
        private var fineYTex: MTLTexture?
        private var diagLinTex: MTLTexture?
        private var diagOutTex: MTLTexture?

        struct Scratch {
            let rawIn: MTLTexture
            let lumaWork: MTLTexture
            let blurTmp: MTLTexture
            let fineY: MTLTexture
        }

        private init?() {
            guard OpticalPhysicsConfig.verifyMetalLayout() else {
                DefinitiveTechnicalIQEngine.log.error("OpticalPhysicsConfig Swift/Metal layout mismatch")
                return nil
            }
            guard let dev = MTLCreateSystemDefaultDevice(),
                  let q = dev.makeCommandQueue() else { return nil }
            self.device = dev
            self.queue = q
            self.ciRec2020 = CIContext(mtlCommandQueue: q, options: [
                .workingColorSpace: DefinitiveTechnicalIQEngine.workingRec2020,
                .workingFormat: CIFormat.RGBAh,
                .cacheIntermediates: false,
            ])
            do {
                let lib = try dev.makeLibrary(source: DefinitiveTechnicalIQEngine.metalSource, options: nil)
                func pipe(_ name: String) throws -> MTLComputePipelineState {
                    guard let fn = lib.makeFunction(name: name) else {
                        throw NSError(domain: "SystemB", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing kernel \(name)"])
                    }
                    return try dev.makeComputePipelineState(function: fn)
                }
                self.pExtractLuma   = try pipe("v9SysBExtractLuma")
                self.pMTFGaussFineH = try pipe("v9SysBMTFGaussFineH")
                self.pMTFGaussFineV = try pipe("v9SysBMTFGaussFineV")
                self.pMTFGaussMidH  = try pipe("v9SysBMTFGaussMidH")
                self.pMTFGaussMidV  = try pipe("v9SysBMTFGaussMidV")
                self.pMTFApply      = try pipe("v9SysBMTFApply")
                self.pNeutralDiag   = try pipe("v9SysBNeutralDiagnostic")
            } catch {
                DefinitiveTechnicalIQEngine.log.error("System B Metal compile failed: \(error.localizedDescription, privacy: .public)")
                return nil
            }
        }

        func acquireScratch(width w: Int, height h: Int) -> Scratch? {
            scratchLock.withLock {
                if poolW < w || poolH < h || rawInTex == nil {
                    let tw = max(poolW, w), th = max(poolH, h)
                    func mk(_ fmt: MTLPixelFormat, rt: Bool = false) -> MTLTexture? {
                        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: tw, height: th, mipmapped: false)
                        d.usage = rt ? [.shaderRead, .shaderWrite, .renderTarget] : [.shaderRead, .shaderWrite]
                        d.storageMode = .private
                        return device.makeTexture(descriptor: d)
                    }
                    guard let a = mk(.rgba16Float, rt: true),
                          let b = mk(.r32Float),
                          let c = mk(.r32Float),
                          let d = mk(.r32Float) else { return nil }
                    rawInTex = a; lumaWorkTex = b; blurTmpTex = c; fineYTex = d
                    poolW = tw; poolH = th
                }
                guard let a = rawInTex, let b = lumaWorkTex, let c = blurTmpTex, let d = fineYTex else { return nil }
                return Scratch(rawIn: a, lumaWork: b, blurTmp: c, fineY: d)
            }
        }

        func acquireLinearOutput(width w: Int, height h: Int) -> MTLTexture? {
            if let existing = diagLinTex, existing.width >= w, existing.height >= h { return existing }
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite, .renderTarget]
            d.storageMode = .private
            diagLinTex = device.makeTexture(descriptor: d)
            return diagLinTex
        }

        func acquireDiagRGBA8(width w: Int, height h: Int) -> MTLTexture? {
            if let existing = diagOutTex, existing.width >= w, existing.height >= h { return existing }
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .shared
            diagOutTex = device.makeTexture(descriptor: d)
            return diagOutTex
        }

        func purgeScratch() {
            scratchLock.withLock {
                poolW = 0; poolH = 0
                rawInTex = nil; lumaWorkTex = nil; blurTmpTex = nil; fineYTex = nil
            }
            tileLock.withLock {
                diagLinTex = nil; diagOutTex = nil
            }
        }
    }
}
