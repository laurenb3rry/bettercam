import CoreVideo
import Foundation
import Metal
import os

// =============================================================================
// BetterCam System A v4 — Pure Uncropped 16-bit Bayer CFA DNG Writer
// =============================================================================
// Writes a standards-compliant flat-IFD0 Little-Endian uncompressed 16-bit
// Bayer CFA DNG (PhotometricInterpretation = 32803, Compression = 1, ~24.4 MB)
// covering ActiveArea (4032x3024) with BlackLevel = 512, WhiteLevel = 65535.
//
// Empirical Apple OpcodeList3 x DefaultCropSize fix (verified MAD = 0.00):
//   - Uncropped stops (24mm, 100mm): preserve Frame 0's OpcodeList3 (and
//     DNGVersion/DNGBackwardVersion) 100% verbatim (Main FixVignetteRadial,
//     Tele 149 KB GainMap).
//   - Cropped stops (16mm 3360x2520, 28mm 3456x2592, 35mm 2764x2074, or any
//     cropSize < ActiveArea):
//       1. Bake FixVignetteRadial (id = 3) analytically in Float32 over true
//          ActiveArea normalized radius and OMIT it from OpcodeList3.
//       2. Scale WarpRectilinear2 (id = 14) radial polynomial coefficients
//          kr[i] *= pow(cropW / aaW, i) for i = 0..<15 and keep it in
//          OpcodeList3 with DNGVersion = 1.6.0.0 / DNGBackwardVersion = 1.3.0.0.
//       3. Preserve any remaining opcodes verbatim (omit tag 51022 if empty).
// =============================================================================

enum BayerDNGWriter {
    private static let log = Logger(subsystem: "bettercam", category: "bayerDNGWriter")
    static let softwareTagValue = "BetterCam SystemA v4 Bayer"
    static let outputBlackLevel: UInt32 = 512
    static let outputWhiteLevel: UInt32 = 65535

    struct WriteResult: Sendable {
        let dngData: Data
        let outputWidth: Int
        let outputHeight: Int
        let cropOriginX: Int
        let cropOriginY: Int
        let cropWidth: Int
        let cropHeight: Int
        let finalBaselineExposureEV: Double
        let linearScale: Float
        let vignetteBaked: Bool
        let warp2Scaled: Bool
        let blackLevel: Double
        let softwareTag: String
        let imageDescription: String
    }

    // MARK: - Canonical Crop Table (4032x3024 & General Even-Aligned Centered Crop)

    static func resolveDefaultCrop(
        activeWidth aaW: Int,
        activeHeight aaH: Int,
        focalLength35mm: Int,
        cropFactor: Double
    ) -> (origin: (x: Int, y: Int), size: (w: Int, h: Int)) {
        let safeCrop = (cropFactor.isFinite && cropFactor > 1.005) ? cropFactor : 1.0
        if aaW == 4032 && aaH == 3024 {
            if focalLength35mm == 16 && abs(safeCrop - 1.20) < 0.02 {
                return (origin: (336, 252), size: (3360, 2520))
            }
            if focalLength35mm == 28 && abs(safeCrop - (28.0 / 24.0)) < 0.015 {
                return (origin: (288, 216), size: (3456, 2592))
            }
            if focalLength35mm == 35 && abs(safeCrop - (35.0 / 24.0)) < 0.015 {
                return (origin: (634, 474), size: (2764, 2074))
            }
            if safeCrop <= 1.005 {
                return (origin: (0, 0), size: (4032, 3024))
            }
        }
        guard safeCrop > 1.005 else {
            return (origin: (0, 0), size: (aaW, aaH))
        }
        let w = max(2, min(aaW, Int((Double(aaW) / safeCrop).rounded()) & ~1))
        let h = max(2, min(aaH, Int((Double(aaH) / safeCrop).rounded()) & ~1))
        let ox = max(0, ((aaW - w) / 2) & ~1)
        let oy = max(0, ((aaH - h) / 2) & ~1)
        return (origin: (ox, oy), size: (w, h))
    }

    // MARK: - Public Entry Points

    /// Writes an uncropped ActiveArea 16-bit Bayer CFA DNG from a shared `.r32Float` `MTLTexture`.
    static func writeBayerDNG(
        linearMosaicTexture: MTLTexture,
        referenceDNG: Data,
        focalLength35mm: Int,
        cropOrigin: (x: Int, y: Int)? = nil,
        cropSize: (w: Int, h: Int)? = nil,
        cropFactor: Double = 1.0,
        desiredExposureDeltaEV: Double = 0.0,
        effectiveFrameCount: Int = 1,
        exposureBiasEV: Double? = nil,
        wbGains: (red: Float, green: Float, blue: Float)? = nil,
        diagnosticDescription: String? = nil
    ) -> WriteResult? {
        let w = linearMosaicTexture.width
        let h = linearMosaicTexture.height
        guard w >= 16, h >= 16 else { return nil }
        var hostMosaic = [Float](repeating: 0.0, count: w * h)
        hostMosaic.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            linearMosaicTexture.getBytes(
                base,
                bytesPerRow: w * MemoryLayout<Float>.stride,
                from: MTLRegionMake2D(0, 0, w, h),
                mipmapLevel: 0
            )
        }
        return hostMosaic.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return nil }
            return writeBayerDNG(
                linearMosaic: base,
                mosaicWidth: w,
                mosaicHeight: h,
                referenceDNG: referenceDNG,
                focalLength35mm: focalLength35mm,
                cropOrigin: cropOrigin,
                cropSize: cropSize,
                cropFactor: cropFactor,
                desiredExposureDeltaEV: desiredExposureDeltaEV,
                effectiveFrameCount: effectiveFrameCount,
                exposureBiasEV: exposureBiasEV,
                wbGains: wbGains,
                diagnosticDescription: diagnosticDescription
            )
        }
    }

    /// Writes an uncropped ActiveArea 16-bit Bayer CFA DNG from a single-frame raw `CVPixelBuffer`
    /// (linearizing Frame 0 per CFA black/white level and optional DNG LinearizationTable).
    static func writeSingleFrameBayerDNG(
        pixelBuffer: CVPixelBuffer,
        referenceDNG: Data,
        rawInfo: BayerBurstEngine.DNGInfo,
        focalLength35mm: Int,
        cropFactor: Double = 1.0,
        desiredExposureDeltaEV: Double = 0.0,
        exposureBiasEV: Double? = nil,
        wbGains: (red: Float, green: Float, blue: Float)? = nil,
        diagnosticDescription: String? = nil
    ) -> WriteResult? {
        let w = rawInfo.width
        let h = rawInfo.height
        guard w >= 16, h >= 16,
              CVPixelBufferGetWidth(pixelBuffer) == w,
              CVPixelBufferGetHeight(pixelBuffer) == h else {
            return nil
        }

        let detectedShift = BayerBurstEngine.detectBitShift(
            pixelBuffer: pixelBuffer,
            w: w,
            h: h,
            blackLevel: rawInfo.blackLevel,
            whiteLevel: rawInfo.whiteLevel
        )
        let lutToApply: [UInt16]? = shouldApplyLinearizationTable(
            table: rawInfo.linearizationTable,
            pixelBuffer: pixelBuffer,
            w: w,
            h: h,
            blackLevel: rawInfo.blackLevel,
            detectedShift: detectedShift
        ) ? rawInfo.linearizationTable : nil
        let rightShift = (lutToApply != nil) ? 0 : detectedShift
        let pbScale = Float(1 << rightShift)

        let b0 = Float(rawInfo.blackLevels.count > 0 ? rawInfo.blackLevels[0] : Double(rawInfo.blackLevel)) * pbScale
        let b1 = Float(rawInfo.blackLevels.count > 1 ? rawInfo.blackLevels[1] : Double(rawInfo.blackLevel)) * pbScale
        let b2 = Float(rawInfo.blackLevels.count > 2 ? rawInfo.blackLevels[2] : Double(rawInfo.blackLevel)) * pbScale
        let b3 = Float(rawInfo.blackLevels.count > 3 ? rawInfo.blackLevels[3] : Double(rawInfo.blackLevel)) * pbScale
        let whitePB = max(Float(rawInfo.whiteLevel) * pbScale, max(max(b0, b1), max(b2, b3)) + 1.0)
        let black4: [Float] = [b0, b1, b2, b3]
        let invSpan4: [Float] = [
            1.0 / max(whitePB - b0, 1.0),
            1.0 / max(whitePB - b1, 1.0),
            1.0 / max(whitePB - b2, 1.0),
            1.0 / max(whitePB - b3, 1.0),
        ]

        var linearMosaic = [Float](repeating: 0.0, count: w * h)
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let baseAddr = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let rowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard rowBytes >= w * 2 else { return nil }

        linearMosaic.withUnsafeMutableBufferPointer { dst in
            guard let dstBase = dst.baseAddress else { return }
            if let lut = lutToApply, !lut.isEmpty {
                let maxIdx = lut.count - 1
                for y in 0..<h {
                    let srcRow = baseAddr.advanced(by: y * rowBytes).assumingMemoryBound(to: UInt16.self)
                    let dstRow = dstBase.advanced(by: y * w)
                    let rowSite = (y & 1) << 1
                    let blEven = black4[rowSite]
                    let blOdd = black4[rowSite | 1]
                    let isEven = invSpan4[rowSite]
                    let isOdd = invSpan4[rowSite | 1]
                    var x = 0
                    while x + 1 < w {
                        let v0 = Float(lut[min(Int(srcRow[x]), maxIdx)])
                        let v1 = Float(lut[min(Int(srcRow[x + 1]), maxIdx)])
                        dstRow[x] = (v0 - blEven) * isEven
                        dstRow[x + 1] = (v1 - blOdd) * isOdd
                        x += 2
                    }
                    if x < w {
                        let v0 = Float(lut[min(Int(srcRow[x]), maxIdx)])
                        dstRow[x] = (v0 - blEven) * isEven
                    }
                }
            } else {
                for y in 0..<h {
                    let srcRow = baseAddr.advanced(by: y * rowBytes).assumingMemoryBound(to: UInt16.self)
                    let dstRow = dstBase.advanced(by: y * w)
                    let rowSite = (y & 1) << 1
                    let blEven = black4[rowSite]
                    let blOdd = black4[rowSite | 1]
                    let isEven = invSpan4[rowSite]
                    let isOdd = invSpan4[rowSite | 1]
                    var x = 0
                    while x + 1 < w {
                        dstRow[x] = (Float(srcRow[x]) - blEven) * isEven
                        dstRow[x + 1] = (Float(srcRow[x + 1]) - blOdd) * isOdd
                        x += 2
                    }
                    if x < w {
                        dstRow[x] = (Float(srcRow[x]) - blEven) * isEven
                    }
                }
            }
        }

        return linearMosaic.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return nil }
            return writeBayerDNG(
                linearMosaic: base,
                mosaicWidth: w,
                mosaicHeight: h,
                referenceDNG: referenceDNG,
                focalLength35mm: focalLength35mm,
                cropFactor: cropFactor,
                desiredExposureDeltaEV: desiredExposureDeltaEV,
                effectiveFrameCount: 1,
                exposureBiasEV: exposureBiasEV,
                wbGains: wbGains,
                diagnosticDescription: diagnosticDescription
            )
        }
    }

    /// Primary writer: accepts a Float32 linear Bayer mosaic (`0 = Frame0 BlackLevel`, `1 = Frame0 WhiteLevel`),
    /// Frame 0's raw Apple DNG template, and framing/exposure parameters, emitting a clean ~24.4 MB flat-IFD0
    /// Little-Endian 16-bit uncompressed Bayer CFA DNG (`32803`, `Compression = 1`).
    static func writeBayerDNG(
        linearMosaic: UnsafePointer<Float>,
        mosaicWidth: Int,
        mosaicHeight: Int,
        referenceDNG: Data,
        focalLength35mm: Int,
        cropOrigin explicitCropOrigin: (x: Int, y: Int)? = nil,
        cropSize explicitCropSize: (w: Int, h: Int)? = nil,
        cropFactor: Double = 1.0,
        desiredExposureDeltaEV: Double = 0.0,
        effectiveFrameCount: Int = 1,
        exposureBiasEV: Double? = nil,
        wbGains: (red: Float, green: Float, blue: Float)? = nil,
        diagnosticDescription: String? = nil
    ) -> WriteResult? {
        guard mosaicWidth >= 16, mosaicHeight >= 16,
              let template = parseReferenceTemplate(referenceDNG) else {
            return nil
        }

        // 1. Resolve ActiveArea slicing and CFA parity.
        let aaTopRef = template.activeArea[0]
        let aaLeftRef = template.activeArea[1]
        let aaBottomRef = template.activeArea[2]
        let aaRightRef = template.activeArea[3]
        let refAAW = max(2, (aaRightRef - aaLeftRef) & ~1)
        let refAAH = max(2, (aaBottomRef - aaTopRef) & ~1)

        let sliceX: Int
        let sliceY: Int
        let aaW: Int
        let aaH: Int
        if mosaicWidth == refAAW && mosaicHeight == refAAH {
            sliceX = 0
            sliceY = 0
            aaW = refAAW
            aaH = refAAH
        } else if aaLeftRef >= 0 && aaTopRef >= 0 &&
                  aaLeftRef + refAAW <= mosaicWidth && aaTopRef + refAAH <= mosaicHeight {
            sliceX = aaLeftRef
            sliceY = aaTopRef
            aaW = refAAW
            aaH = refAAH
        } else {
            sliceX = 0
            sliceY = 0
            aaW = mosaicWidth & ~1
            aaH = mosaicHeight & ~1
        }
        guard aaW >= 16, aaH >= 16 else { return nil }

        // Adjust CFAPattern ONLY if sliceX or sliceY is odd (iPhone 17 Pro UW aaLeft=96 is even -> unchanged).
        let baseCFA = template.cfa.count >= 4 ? template.cfa : [0, 1, 1, 2]
        let cfaSX = sliceX & 1
        let cfaSY = sliceY & 1
        let outCFA: [UInt8] = [
            baseCFA[((0 ^ cfaSY) << 1) | (0 ^ cfaSX)],
            baseCFA[((0 ^ cfaSY) << 1) | (1 ^ cfaSX)],
            baseCFA[((1 ^ cfaSY) << 1) | (0 ^ cfaSX)],
            baseCFA[((1 ^ cfaSY) << 1) | (1 ^ cfaSX)],
        ]

        // 2. Resolve even-aligned DefaultCropOrigin / DefaultCropSize.
        let resolvedCrop: (origin: (x: Int, y: Int), size: (w: Int, h: Int))
        if let co = explicitCropOrigin, let cs = explicitCropSize {
            let cw = max(2, min(aaW, cs.w & ~1))
            let ch = max(2, min(aaH, cs.h & ~1))
            let cx = max(0, min(aaW - cw, co.x & ~1))
            let cy = max(0, min(aaH - ch, co.y & ~1))
            resolvedCrop = (origin: (cx, cy), size: (cw, ch))
        } else {
            resolvedCrop = resolveDefaultCrop(
                activeWidth: aaW,
                activeHeight: aaH,
                focalLength35mm: focalLength35mm,
                cropFactor: cropFactor
            )
        }
        let cropX = resolvedCrop.origin.x
        let cropY = resolvedCrop.origin.y
        let cropW = resolvedCrop.size.w
        let cropH = resolvedCrop.size.h
        let isCropped = (cropW < aaW || cropH < aaH)

        // 3. Process OpcodeList3 (51022):
        //    - Uncropped (24mm/100mm): preserve Frame 0's OpcodeList3 100% verbatim.
        //    - Cropped (16mm/28mm/35mm): extract & bake FixVignetteRadial (id=3) in Float32,
        //      scale WarpRectilinear2 (id=14) radial coefficients kr[i] *= (cropW/aaW)^i,
        //      keep all other opcodes verbatim (omit tag 51022 if empty).
        var vignettesToBake: [FixVignetteParams] = []
        var outOpcodeList3: [UInt8]? = nil
        var warp2Scaled = false

        if let origOp3 = template.tag(51022)?.payloadLE, !origOp3.isEmpty {
            if !isCropped {
                outOpcodeList3 = origOp3
            } else {
                let scaleS = Double(cropW) / Double(aaW)
                let processed = processCroppedOpcodeList3(origOp3, radialScale: scaleS)
                vignettesToBake = processed.bakedVignettes
                outOpcodeList3 = processed.rebuiltBlob
                warp2Scaled = processed.warp2Scaled
            }
        }
        let vignetteBaked = !vignettesToBake.isEmpty

        // Precompute per-column squared normalized x-distances for fast analytical FixVignetteRadial evaluation.
        var vigTables: [(k0: Double, k1: Double, k2: Double, k3: Double, k4: Double, cyPx: Double, invM2: Double, dx2: [Double])] = []
        if vignetteBaked {
            vigTables.reserveCapacity(vignettesToBake.count)
            for v in vignettesToBake {
                let cxPx = v.cx * Double(aaW)
                let cyPx = v.cy * Double(aaH)
                let m = hypot(max(cxPx, Double(aaW) - cxPx), max(cyPx, Double(aaH) - cyPx))
                let invM2 = 1.0 / max(m * m, 1e-12)
                var dx2 = [Double](repeating: 0.0, count: aaW)
                for x in 0..<aaW {
                    let dx = Double(x) + 0.5 - cxPx
                    dx2[x] = dx * dx * invM2
                }
                vigTables.append((v.k0, v.k1, v.k2, v.k3, v.k4, cyPx, invM2, dx2))
            }
        }

        @inline(__always)
        func evalVignetteGain(x: Int, dy2List: [Double]) -> Float {
            var g = 1.0
            for idx in 0..<vigTables.count {
                let t = vigTables[idx]
                let r2 = t.dx2[x] + dy2List[idx]
                let v = 1.0 + r2 * (t.k0 + r2 * (t.k1 + r2 * (t.k2 + r2 * (t.k3 + r2 * t.k4))))
                if v.isFinite && v > 0.05 && v < 16.0 {
                    g *= v
                }
            }
            return Float(g)
        }

        // 4. Strided (every 4px) crop statistics for safe linearScale computation.
        var cropMaxRaw: Float = 0.0
        var cropMaxPostVig: Float = 0.0
        let histBins = 2048
        var hist = [Int](repeating: 0, count: histBins)
        var histTotal = 0
        var dy2Scratch = [Double](repeating: 0.0, count: vigTables.count)

        let cropYEnd = cropY + cropH
        let cropXEnd = cropX + cropW
        var sy = cropY
        while sy < cropYEnd {
            let srcRow = linearMosaic.advanced(by: (sliceY + sy) * mosaicWidth + sliceX)
            if vignetteBaked {
                for idx in 0..<vigTables.count {
                    let dy = Double(sy) + 0.5 - vigTables[idx].cyPx
                    dy2Scratch[idx] = dy * dy * vigTables[idx].invM2
                }
            }
            var sx = cropX
            while sx < cropXEnd {
                let rawV = srcRow[sx]
                if rawV.isFinite {
                    if rawV > cropMaxRaw { cropMaxRaw = rawV }
                    let postV = vignetteBaked ? (rawV * evalVignetteGain(x: sx, dy2List: dy2Scratch)) : rawV
                    if postV > cropMaxPostVig { cropMaxPostVig = postV }
                    let clamped01 = max(0.0, min(1.0, postV))
                    let bin = min(histBins - 1, Int(clamped01 * Float(histBins - 1)))
                    hist[bin] += 1
                    histTotal += 1
                }
                sx += 4
            }
            sy += 4
        }

        var cropP99: Float = 0.0
        if histTotal > 0 {
            let target = max(1, Int(Double(histTotal) * 0.99))
            var cum = 0
            for b in 0..<histBins {
                cum += hist[b]
                if cum >= target {
                    cropP99 = Float(b) / Float(histBins - 1)
                    break
                }
            }
        }

        // 5. Compute safe linearScale & final BaselineExposure.
        let safeDeltaEV = desiredExposureDeltaEV.isFinite ? desiredExposureDeltaEV : 0.0
        var linearScale: Float = 1.0
        var scaledDownForCornerHeadroom = false
        if vignetteBaked {
            if cropMaxRaw < 0.98 && cropMaxPostVig > 0.96 {
                linearScale = max(0.45, 0.94 / cropMaxPostVig)
                scaledDownForCornerHeadroom = true
            } else {
                // Clipped speculars stay anchored at WhiteLevel (65535) for highlight reconstruction.
                linearScale = 1.0
            }
        } else {
            linearScale = 1.0
        }

        if !scaledDownForCornerHeadroom && safeDeltaEV > 0.5 && cropP99 < 0.25 && cropMaxRaw < 0.95 {
            let upScale = Float(min(4.0, min(exp2(safeDeltaEV), 0.70 / max(Double(cropP99), 1e-4))))
            if upScale.isFinite && upScale > linearScale {
                linearScale = upScale
            }
        }

        let origBaselineEV = template.origBaselineExposureEV
        let rawOutBaselineEV = origBaselineEV + safeDeltaEV - log2(Double(max(linearScale, 1e-4)))
        let outBaselineEV = max(-2.0, min(4.0, rawOutBaselineEV.isFinite ? rawOutBaselineEV : origBaselineEV))

        // 6. Apply analytical vignette (when cropped) and quantize ActiveArea into LE UInt16 [BL=512, WL=65535].
        let blOut: Float = Float(outputBlackLevel)
        let wlOut: Float = Float(outputWhiteLevel)
        let span: Float = wlOut - blOut
        let scaleSpan: Float = linearScale * span
        var outPixels = [UInt16](repeating: UInt16(outputBlackLevel), count: aaW * aaH)

        outPixels.withUnsafeMutableBufferPointer { dstBuf in
            guard let dstBase = dstBuf.baseAddress else { return }
            if vignetteBaked {
                if vigTables.count == 1 {
                    let t = vigTables[0]
                    let k0 = t.k0, k1 = t.k1, k2 = t.k2, k3 = t.k3, k4 = t.k4
                    let cyPx = t.cyPx, invM2 = t.invM2
                    t.dx2.withUnsafeBufferPointer { dxBuf in
                        guard let dxPtr = dxBuf.baseAddress else { return }
                        for y in 0..<aaH {
                            let srcRow = linearMosaic.advanced(by: (sliceY + y) * mosaicWidth + sliceX)
                            let dstRow = dstBase.advanced(by: y * aaW)
                            let dy = Double(y) + 0.5 - cyPx
                            let dy2 = dy * dy * invM2
                            for x in 0..<aaW {
                                let r2 = dxPtr[x] + dy2
                                let vig = 1.0 + r2 * (k0 + r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4))))
                                let vigF: Float = (vig.isFinite && vig > 0.05 && vig < 16.0) ? Float(vig) : 1.0
                                let v = srcRow[x] * vigF * scaleSpan + blOut
                                let q = v.isFinite ? max(0.0, min(wlOut, v.rounded())) : blOut
                                dstRow[x] = UInt16(q)
                            }
                        }
                    }
                } else {
                    for y in 0..<aaH {
                        let srcRow = linearMosaic.advanced(by: (sliceY + y) * mosaicWidth + sliceX)
                        let dstRow = dstBase.advanced(by: y * aaW)
                        for idx in 0..<vigTables.count {
                            let dy = Double(y) + 0.5 - vigTables[idx].cyPx
                            dy2Scratch[idx] = dy * dy * vigTables[idx].invM2
                        }
                        for x in 0..<aaW {
                            let vigF = evalVignetteGain(x: x, dy2List: dy2Scratch)
                            let v = srcRow[x] * vigF * scaleSpan + blOut
                            let q = v.isFinite ? max(0.0, min(wlOut, v.rounded())) : blOut
                            dstRow[x] = UInt16(q)
                        }
                    }
                }
            } else {
                for y in 0..<aaH {
                    let srcRow = linearMosaic.advanced(by: (sliceY + y) * mosaicWidth + sliceX)
                    let dstRow = dstBase.advanced(by: y * aaW)
                    for x in 0..<aaW {
                        let v = srcRow[x] * scaleSpan + blOut
                        let q = v.isFinite ? max(0.0, min(wlOut, v.rounded())) : blOut
                        dstRow[x] = UInt16(q)
                    }
                }
            }
        }

        // 7. Build ExifIFD (34665) & GPSInfo (34853).
        var exifMap = template.exifTags
        exifMap.removeValue(forKey: 40965) // Avoid dangling InteroperabilityIFD pointer
        let clampedFocal35 = UInt16(max(1, min(65535, focalLength35mm)))
        exifMap[41989] = makeShortTag(tag: 41989, values: [clampedFocal35])
        if let biasEV = exposureBiasEV, biasEV.isFinite {
            let biasNum = Int32(round(max(-20.0, min(20.0, biasEV)) * 100.0))
            exifMap[37380] = makeSRationalTag(tag: 37380, values: [(biasNum, 100)])
        }
        exifMap[40962] = makeLongTag(tag: 40962, values: [UInt32(cropW)])
        exifMap[40963] = makeLongTag(tag: 40963, values: [UInt32(cropH)])
        let exifEntries = exifMap.values.sorted { $0.tag < $1.tag }
        let gpsEntries = template.gpsTags.values.sorted { $0.tag < $1.tag }

        // 8. Build flat IFD0 (strictly ascending tags, all metadata strictly before StripOffsets).
        var ifd0: [UInt16: TagRecord] = [:]
        ifd0[254] = makeLongTag(tag: 254, values: [0])                           // NewSubfileType = 0
        ifd0[256] = makeLongTag(tag: 256, values: [UInt32(aaW)])                 // ImageWidth
        ifd0[257] = makeLongTag(tag: 257, values: [UInt32(aaH)])                 // ImageLength
        ifd0[258] = makeShortTag(tag: 258, values: [16])                         // BitsPerSample = 16
        ifd0[259] = makeShortTag(tag: 259, values: [1])                          // Compression = 1 (None)
        ifd0[262] = makeShortTag(tag: 262, values: [32803])                      // PhotometricInterpretation = CFA
        let finalDesc: String
        if let d = diagnosticDescription, !d.isEmpty {
            finalDesc = d
            ifd0[270] = makeASCIITag(tag: 270, text: d)
        } else {
            finalDesc = ""
        }
        if let make = template.tag(271) { ifd0[271] = make }                     // Make
        if let model = template.tag(272) { ifd0[272] = model }                   // Model
        ifd0[273] = makeLongTag(tag: 273, values: [0])                           // StripOffsets (patched below)
        ifd0[274] = template.ifd0Tags[274] ?? template.rawTags[274] ?? makeShortTag(tag: 274, values: [1]) // Orientation
        ifd0[277] = makeShortTag(tag: 277, values: [1])                          // SamplesPerPixel = 1
        ifd0[278] = makeLongTag(tag: 278, values: [UInt32(aaH)])                 // RowsPerStrip
        ifd0[279] = makeLongTag(tag: 279, values: [UInt32(aaW * aaH * 2)])       // StripByteCounts
        ifd0[284] = makeShortTag(tag: 284, values: [1])                          // PlanarConfiguration = 1
        ifd0[305] = makeASCIITag(tag: 305, text: softwareTagValue)               // Software
        if let dt = template.tag(306) { ifd0[306] = dt }                         // DateTime
        ifd0[33421] = template.tag(33421) ?? makeShortTag(tag: 33421, values: [2, 2]) // CFARepeatPatternDim
        ifd0[33422] = makeByteTag(tag: 33422, values: outCFA)                    // CFAPattern
        if !exifEntries.isEmpty {
            ifd0[34665] = makeLongTag(tag: 34665, values: [0])                   // ExifIFD (patched below)
        }
        if !gpsEntries.isEmpty {
            ifd0[34853] = makeLongTag(tag: 34853, values: [0])                   // GPSInfo (patched below)
        }

        // DNG version tags
        if warp2Scaled {
            ifd0[50706] = makeByteTag(tag: 50706, values: [1, 6, 0, 0])
            ifd0[50707] = makeByteTag(tag: 50707, values: [1, 3, 0, 0])
        } else {
            ifd0[50706] = template.tag(50706) ?? makeByteTag(tag: 50706, values: [1, 4, 0, 0])
            ifd0[50707] = template.tag(50707) ?? makeByteTag(tag: 50707, values: [1, 3, 0, 0])
        }

        // Camera model, CFA plane color, black/white, crop, active area
        if let ucm = template.tag(50708) { ifd0[50708] = ucm }                   // UniqueCameraModel
        if let cpc = template.tag(50710) { ifd0[50710] = cpc }                   // CFAPlaneColor
        if let cl = template.tag(50711) { ifd0[50711] = cl }                     // CFALayout
        ifd0[50713] = makeShortTag(tag: 50713, values: [1, 1])                   // BlackLevelRepeatDim = [1, 1]
        ifd0[50714] = makeLongTag(tag: 50714, values: [outputBlackLevel])        // BlackLevel = 512
        ifd0[50717] = makeLongTag(tag: 50717, values: [outputWhiteLevel])        // WhiteLevel = 65535
        ifd0[50719] = makeLongTag(tag: 50719, values: [UInt32(cropX), UInt32(cropY)]) // DefaultCropOrigin
        ifd0[50720] = makeLongTag(tag: 50720, values: [UInt32(cropW), UInt32(cropH)]) // DefaultCropSize

        // Color & calibration tags copied verbatim from Frame 0
        for calTag: UInt16 in [50721, 50722, 50723, 50724, 50727, 50778, 50779,
                               50931, 50932, 50934, 50936, 50941, 50964, 50965,
                               51008, 51009] {
            if let rec = template.tag(calTag) {
                ifd0[calTag] = rec
            }
        }

        // AsShotNeutral (50728): copy verbatim from Frame 0 if valid; fallback to wbGains only if missing/invalid.
        if let refNeutral = template.tag(50728), isValidAsShotNeutral(refNeutral) {
            ifd0[50728] = refNeutral
        } else if let wb = wbGains {
            let r = Double(wb.red), g = Double(wb.green), b = Double(wb.blue)
            let gr = g / max(r, 1e-6), gb = g / max(b, 1e-6)
            if r.isFinite, g.isFinite, b.isFinite, r >= 1.0, g >= 1.0, b >= 1.0,
               gr.isFinite, gb.isFinite, gr >= 0.15, gr <= 2.5, gb >= 0.15, gb <= 2.5 {
                let den: UInt32 = 100_000
                let rNum = UInt32(max(1, Int((gr * Double(den)).rounded())))
                let bNum = UInt32(max(1, Int((gb * Double(den)).rounded())))
                ifd0[50728] = makeRationalTag(tag: 50728, values: [(rNum, den), (den, den), (bNum, den)])
            }
        }

        // BaselineExposure (50730)
        let blNum = Int32(round(outBaselineEV * 1000.0))
        ifd0[50730] = makeSRationalTag(tag: 50730, values: [(blNum, 1000)])

        // ActiveArea (50829) = [0, 0, aaH, aaW]
        ifd0[50829] = makeLongTag(tag: 50829, values: [0, 0, UInt32(aaH), UInt32(aaW)])

        // OpcodeList3 (51022)
        if let op3 = outOpcodeList3, !op3.isEmpty {
            ifd0[51022] = TagRecord(tag: 51022, type: 7, count: UInt32(op3.count), payloadLE: op3)
        }

        // NoiseProfile (51041): S_out = S * linearScale / nEff, O_out = O * linearScale^2 / nEff
        if let np = template.noiseProfile, np.count >= 2 {
            let pairCount = np.count / 2
            let nEff = max(1.0, min(Double(max(1, effectiveFrameCount)), 2.5))
            let ls = Double(linearScale)
            let ls2 = ls * ls
            var scaledNP: [Double] = []
            scaledNP.reserveCapacity(pairCount * 2)
            var valid = true
            for k in 0..<pairCount {
                let s = np[k * 2]
                let o = np[k * 2 + 1]
                if !s.isFinite || !o.isFinite || s < 0.0 || o < 0.0 {
                    valid = false
                    break
                }
                scaledNP.append(s * ls / nEff)
                scaledNP.append(o * ls2 / nEff)
            }
            if valid && !scaledNP.isEmpty {
                ifd0[51041] = makeDoubleTag(tag: 51041, values: scaledNP)
            }
        }

        // 9. Serialize deterministic flat Little-Endian TIFF/DNG layout:
        //    [Header 8B] [IFD0] [ExifIFD?] [GPSInfo?] [Out-of-line metadata] [16B-aligned pixel strip]
        var ifd0Entries = ifd0.values.sorted { $0.tag < $1.tag }
        let ifd0Offset = 8
        let ifd0Size = 2 + ifd0Entries.count * 12 + 4
        let exifOffset = (ifd0Offset + ifd0Size + 3) & ~3
        let exifSize = exifEntries.isEmpty ? 0 : (2 + exifEntries.count * 12 + 4)
        let gpsOffset = (exifOffset + exifSize + 3) & ~3
        let gpsSize = gpsEntries.isEmpty ? 0 : (2 + gpsEntries.count * 12 + 4)
        let extBase = (gpsOffset + gpsSize + 3) & ~3

        let stripIdx = ifd0Entries.firstIndex { $0.tag == 273 }
        for idx in ifd0Entries.indices {
            if ifd0Entries[idx].tag == 34665 {
                ifd0Entries[idx] = makeLongTag(tag: 34665, values: [UInt32(exifOffset)])
            } else if ifd0Entries[idx].tag == 34853 {
                ifd0Entries[idx] = makeLongTag(tag: 34853, values: [UInt32(gpsOffset)])
            }
        }

        var extData = Data()
        extData.reserveCapacity(16_384)

        func encodeIFD(_ entries: [TagRecord]) -> Data {
            var buf = Data()
            buf.reserveCapacity(2 + entries.count * 12 + 4)
            appendU16LE(&buf, UInt16(entries.count))
            for rec in entries {
                appendU16LE(&buf, rec.tag)
                appendU16LE(&buf, rec.type)
                appendU32LE(&buf, rec.count)
                if rec.payloadLE.count <= 4 {
                    for k in 0..<4 {
                        buf.append(k < rec.payloadLE.count ? rec.payloadLE[k] : 0)
                    }
                } else {
                    let rem = extData.count & 3
                    if rem != 0 { extData.append(Data(count: 4 - rem)) }
                    let valOff = UInt32(extBase + extData.count)
                    extData.append(contentsOf: rec.payloadLE)
                    appendU32LE(&buf, valOff)
                }
            }
            appendU32LE(&buf, 0)
            return buf
        }

        var ifd0Bytes = encodeIFD(ifd0Entries)
        let exifBytes = exifEntries.isEmpty ? Data() : encodeIFD(exifEntries)
        let gpsBytes = gpsEntries.isEmpty ? Data() : encodeIFD(gpsEntries)

        let pixelOffset = (extBase + extData.count + 15) & ~15
        if let stripIdx {
            let valFieldOff = 2 + stripIdx * 12 + 8
            writeU32LE(&ifd0Bytes, offset: valFieldOff, value: UInt32(pixelOffset))
        }

        let pixelByteCount = aaW * aaH * MemoryLayout<UInt16>.stride
        var out = Data()
        out.reserveCapacity(pixelOffset + pixelByteCount)
        out.append(contentsOf: [0x49, 0x49]) // Little-Endian "II"
        appendU16LE(&out, 42)
        appendU32LE(&out, UInt32(ifd0Offset))
        out.append(ifd0Bytes)
        if !exifBytes.isEmpty {
            if out.count < exifOffset { out.append(Data(count: exifOffset - out.count)) }
            out.append(exifBytes)
        }
        if !gpsBytes.isEmpty {
            if out.count < gpsOffset { out.append(Data(count: gpsOffset - out.count)) }
            out.append(gpsBytes)
        }
        if out.count < extBase { out.append(Data(count: extBase - out.count)) }
        out.append(extData)
        if out.count < pixelOffset { out.append(Data(count: pixelOffset - out.count)) }
        outPixels.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                out.append(base.assumingMemoryBound(to: UInt8.self), count: pixelByteCount)
            }
        }

        log.info(
            "BayerDNG written: active=\(aaW)x\(aaH) crop=(\(cropX),\(cropY),\(cropW),\(cropH)) focal=\(focalLength35mm)mm scale=\(String(format: "%.3f", linearScale)) bl=\(String(format: "%+.2f", outBaselineEV))EV vigBake=\(vignetteBaked ? 1 : 0) warp2Scaled=\(warp2Scaled ? 1 : 0) size=\(String(format: "%.2f", Double(out.count) / 1_000_000.0))MB"
        )

        return WriteResult(
            dngData: out,
            outputWidth: aaW,
            outputHeight: aaH,
            cropOriginX: cropX,
            cropOriginY: cropY,
            cropWidth: cropW,
            cropHeight: cropH,
            finalBaselineExposureEV: outBaselineEV,
            linearScale: linearScale,
            vignetteBaked: vignetteBaked,
            warp2Scaled: warp2Scaled,
            blackLevel: Double(outputBlackLevel),
            softwareTag: softwareTagValue,
            imageDescription: finalDesc
        )
    }

    // MARK: - OpcodeList3 Cropped Processor (FixVignetteRadial Bake + WarpRectilinear2 Scale)

    private struct FixVignetteParams {
        let k0: Double
        let k1: Double
        let k2: Double
        let k3: Double
        let k4: Double
        let cx: Double
        let cy: Double
    }

    private static func processCroppedOpcodeList3(
        _ blob: [UInt8],
        radialScale s: Double
    ) -> (bakedVignettes: [FixVignetteParams], rebuiltBlob: [UInt8]?, warp2Scaled: Bool) {
        guard blob.count >= 4 else { return ([], blob, false) }
        let opCount = Int(readBEU32(blob, 0))
        guard opCount >= 0 && opCount <= 128 else { return ([], blob, false) }

        var bakedVignettes: [FixVignetteParams] = []
        var keptChunks: [[UInt8]] = []
        var warp2Scaled = false
        var pos = 4

        for _ in 0..<opCount {
            guard pos + 16 <= blob.count else { return ([], blob, false) }
            let opcodeID = readBEU32(blob, pos)
            let paramBytes = Int(readBEU32(blob, pos + 12))
            guard paramBytes >= 0, pos + 16 + paramBytes <= blob.count else { return ([], blob, false) }
            let chunkStart = pos
            let payStart = pos + 16
            let chunkEnd = payStart + paramBytes
            pos = chunkEnd

            if opcodeID == 3 && paramBytes >= 56 {
                // FixVignetteRadial: extract 7 BE Doubles (k0..k4, cx, cy) to bake in Float32 & OMIT from OpcodeList3.
                let k0 = readBEDouble(blob, payStart + 0)
                let k1 = readBEDouble(blob, payStart + 8)
                let k2 = readBEDouble(blob, payStart + 16)
                let k3 = readBEDouble(blob, payStart + 24)
                let k4 = readBEDouble(blob, payStart + 32)
                let rawCx = readBEDouble(blob, payStart + 40)
                let rawCy = readBEDouble(blob, payStart + 48)
                if k0.isFinite && k1.isFinite && k2.isFinite && k3.isFinite && k4.isFinite {
                    let cx = (rawCx.isFinite && rawCx >= 0.0 && rawCx <= 1.0) ? rawCx : 0.5
                    let cy = (rawCy.isFinite && rawCy >= 0.0 && rawCy <= 1.0) ? rawCy : 0.5
                    bakedVignettes.append(FixVignetteParams(k0: k0, k1: k1, k2: k2, k3: k3, k4: k4, cx: cx, cy: cy))
                    continue // Omit FixVignetteRadial from OpcodeList3
                }
            } else if opcodeID == 14 && paramBytes >= 124 {
                // WarpRectilinear2: scale 15 radial coefficients kr[i] *= pow(s, i) per plane.
                var chunk = Array(blob[chunkStart..<chunkEnd])
                let nPlanes = Int(readBEU32(chunk, 16))
                if nPlanes >= 1 && nPlanes <= 4 {
                    let planeStride: Int?
                    if paramBytes == 4 + nPlanes * 152 + 20 || paramBytes == 4 + nPlanes * 152 + 16 {
                        planeStride = 152
                    } else if paramBytes == 4 + nPlanes * 168 + 4 {
                        planeStride = 168
                    } else if nPlanes == 1 && paramBytes >= 4 + 120 {
                        planeStride = 152
                    } else {
                        planeStride = nil
                    }
                    if let stride = planeStride {
                        var sPow = [Double](repeating: 1.0, count: 15)
                        for i in 1..<15 { sPow[i] = sPow[i - 1] * s }
                        for p in 0..<nPlanes {
                            let planeBase = 16 + 4 + p * stride
                            for i in 0..<15 {
                                let off = planeBase + i * 8
                                guard off + 8 <= chunk.count else { break }
                                let kr = readBEDouble(chunk, off)
                                if kr.isFinite {
                                    writeBEDouble(&chunk, offset: off, value: kr * sPow[i])
                                }
                            }
                        }
                        warp2Scaled = true
                    }
                }
                keptChunks.append(chunk)
                continue
            }

            // Keep any other opcode (e.g. GainMap id=9) verbatim.
            keptChunks.append(Array(blob[chunkStart..<chunkEnd]))
        }

        if keptChunks.isEmpty {
            return (bakedVignettes, nil, warp2Scaled)
        }
        var rebuilt: [UInt8] = []
        let totalBytes = 4 + keptChunks.reduce(0) { $0 + $1.count }
        rebuilt.reserveCapacity(totalBytes)
        let cnt = UInt32(keptChunks.count)
        rebuilt.append(UInt8((cnt >> 24) & 0xFF))
        rebuilt.append(UInt8((cnt >> 16) & 0xFF))
        rebuilt.append(UInt8((cnt >> 8) & 0xFF))
        rebuilt.append(UInt8(cnt & 0xFF))
        for c in keptChunks { rebuilt.append(contentsOf: c) }
        return (bakedVignettes, rebuilt, warp2Scaled)
    }

    // MARK: - Reference DNG Template Parser (MM/II -> Little-Endian TagRecords)

    private struct TagRecord {
        let tag: UInt16
        let type: UInt16
        let count: UInt32
        var payloadLE: [UInt8]
    }

    private struct ReferenceTemplate {
        let ifd0Tags: [UInt16: TagRecord]
        let rawTags: [UInt16: TagRecord]
        let exifTags: [UInt16: TagRecord]
        let gpsTags: [UInt16: TagRecord]
        let activeArea: [Int]
        let cfa: [UInt8]
        let origBaselineExposureEV: Double
        let noiseProfile: [Double]?

        func tag(_ id: UInt16) -> TagRecord? {
            return rawTags[id] ?? ifd0Tags[id]
        }
    }

    private static func parseReferenceTemplate(_ data: Data) -> ReferenceTemplate? {
        guard data.count >= 16 else { return nil }
        let s0 = data.startIndex
        let isBig: Bool
        if data[s0] == 0x4D && data[s0 + 1] == 0x4D { isBig = true }
        else if data[s0] == 0x49 && data[s0 + 1] == 0x49 { isBig = false }
        else { return nil }
        guard readU16(data, 2, isBig) == 42 else { return nil }
        let ifd0Off = Int(readU32(data, 4, isBig))
        guard ifd0Off >= 8, ifd0Off + 2 <= data.count else { return nil }

        func readIFD(at off: Int) -> [UInt16: TagRecord] {
            var map: [UInt16: TagRecord] = [:]
            guard off >= 8, off + 2 <= data.count else { return map }
            let cnt = Int(readU16(data, off, isBig))
            for i in 0..<cnt {
                let e = off + 2 + i * 12
                guard e + 12 <= data.count else { break }
                let tag = readU16(data, e, isBig)
                let typ = readU16(data, e + 2, isBig)
                let valCount = readU32(data, e + 4, isBig)
                if let rec = copyTagToLE(data, entryOffset: e, tag: tag, type: typ, count: valCount, srcIsBig: isBig) {
                    map[tag] = rec
                }
            }
            return map
        }

        let ifd0Tags = readIFD(at: ifd0Off)

        // Locate CFA raw SubIFD if IFD0 isn't itself PhotometricInterpretation == 32803.
        var rawTags: [UInt16: TagRecord] = [:]
        let ifd0Photo = ifd0Tags[262].flatMap { readDoublesLE($0).first }.map { Int($0.rounded()) } ?? 0
        if ifd0Photo != 32803, let subRec = ifd0Tags[330] {
            let subOffsets = readDoublesLE(subRec).map { Int($0.rounded()) }
            for subOff in subOffsets {
                let sub = readIFD(at: subOff)
                let p = sub[262].flatMap { readDoublesLE($0).first }.map { Int($0.rounded()) } ?? 0
                if p == 32803 {
                    rawTags = sub
                    break
                }
            }
        }

        // ExifIFD (34665)
        var exifTags: [UInt16: TagRecord] = [:]
        if let exifPtr = ifd0Tags[34665], exifPtr.payloadLE.count >= 4 {
            let exifOff = Int(readU32LE(exifPtr.payloadLE, 0))
            if exifOff >= 8 && exifOff + 2 <= data.count {
                exifTags = readIFD(at: exifOff)
            }
        }

        // GPSInfo (34853)
        var gpsTags: [UInt16: TagRecord] = [:]
        if let gpsPtr = ifd0Tags[34853], gpsPtr.payloadLE.count >= 4 {
            let gpsOff = Int(readU32LE(gpsPtr.payloadLE, 0))
            if gpsOff >= 8 && gpsOff + 2 <= data.count {
                gpsTags = readIFD(at: gpsOff)
            }
        }

        func merged(_ id: UInt16) -> TagRecord? { rawTags[id] ?? ifd0Tags[id] }

        let srcW = merged(256).flatMap { readDoublesLE($0).first }.map { Int($0.rounded()) } ?? 0
        let srcH = merged(257).flatMap { readDoublesLE($0).first }.map { Int($0.rounded()) } ?? 0
        let activeArea: [Int]
        if let aaRec = merged(50829) {
            let vals = readDoublesLE(aaRec).map { Int($0.rounded()) }
            if vals.count >= 4 && vals[2] > vals[0] && vals[3] > vals[1] {
                activeArea = Array(vals.prefix(4))
            } else {
                activeArea = [0, 0, srcH, srcW]
            }
        } else {
            activeArea = [0, 0, srcH, srcW]
        }

        let cfa: [UInt8]
        if let cfaRec = merged(33422), cfaRec.payloadLE.count >= 4 {
            cfa = Array(cfaRec.payloadLE.prefix(4))
        } else {
            cfa = [0, 1, 1, 2]
        }

        let origBaselineEV: Double = {
            if let blRec = ifd0Tags[50730] ?? rawTags[50730],
               let first = readDoublesLE(blRec).first, first.isFinite {
                return first
            }
            return 0.0
        }()

        let noiseProfile: [Double]? = {
            if let npRec = rawTags[51041] ?? ifd0Tags[51041] {
                let vals = readDoublesLE(npRec)
                if vals.count >= 2 { return vals }
            }
            return nil
        }()

        return ReferenceTemplate(
            ifd0Tags: ifd0Tags,
            rawTags: rawTags,
            exifTags: exifTags,
            gpsTags: gpsTags,
            activeArea: activeArea,
            cfa: cfa,
            origBaselineExposureEV: origBaselineEV,
            noiseProfile: noiseProfile
        )
    }

    private static func isValidAsShotNeutral(_ rec: TagRecord) -> Bool {
        let vals = readDoublesLE(rec)
        guard vals.count >= 3 else { return false }
        return vals.prefix(3).allSatisfy { $0.isFinite && $0 > 0.01 && $0 < 100.0 }
    }

    private static func shouldApplyLinearizationTable(
        table: [UInt16]?,
        pixelBuffer: CVPixelBuffer,
        w: Int,
        h: Int,
        blackLevel: Int,
        detectedShift: Int
    ) -> Bool {
        guard let lut = table, lut.count >= 2, detectedShift == 0 else { return false }
        guard lut.enumerated().contains(where: { Int($0.element) != $0.offset }) else { return false }
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return false }
        let rowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let stepY = max(1, h / 64), stepX = max(1, w / 64)
        var samples: [UInt16] = []
        samples.reserveCapacity(4225)
        var maxVal: UInt16 = 0
        for y in stride(from: 0, to: h, by: stepY) {
            let rowPtr = base.advanced(by: y * rowBytes).assumingMemoryBound(to: UInt16.self)
            for x in stride(from: 0, to: w, by: stepX) {
                let v = rowPtr[x]
                if v > maxVal { maxVal = v }
                if v > 0 { samples.append(v) }
            }
        }
        guard Int(maxVal) < lut.count, !samples.isEmpty else { return false }
        if blackLevel < 16 { return true }
        samples.sort()
        let p01 = Int(samples[min(samples.count - 1, max(0, samples.count / 100))])
        return abs(Int(lut[p01]) - blackLevel) <= abs(p01 - blackLevel) + 16
    }

    // MARK: - Low-Level TIFF / Binary Helpers

    private static func copyTagToLE(
        _ data: Data,
        entryOffset e: Int,
        tag: UInt16,
        type: UInt16,
        count: UInt32,
        srcIsBig: Bool
    ) -> TagRecord? {
        guard count > 0 else { return nil }
        let elemSize: Int
        switch type {
        case 1, 2, 6, 7: elemSize = 1
        case 3, 8:       elemSize = 2
        case 4, 9, 11:   elemSize = 4
        case 5, 10, 12:  elemSize = 8
        default:         return nil
        }
        let totalBytes = Int(count) * elemSize
        guard totalBytes > 0, totalBytes <= data.count else { return nil }
        let srcStart: Int
        if totalBytes <= 4 {
            srcStart = e + 8
        } else {
            srcStart = Int(readU32(data, e + 8, srcIsBig))
        }
        guard srcStart >= 0, srcStart + totalBytes <= data.count else { return nil }

        var bytes = [UInt8](repeating: 0, count: totalBytes)
        let base = data.startIndex
        if !srcIsBig || elemSize == 1 {
            data.copyBytes(to: &bytes, from: (base + srcStart)..<(base + srcStart + totalBytes))
        } else {
            switch type {
            case 3, 8:
                for i in 0..<Int(count) {
                    let s = base + srcStart + i * 2
                    bytes[i * 2 + 0] = data[s + 1]
                    bytes[i * 2 + 1] = data[s + 0]
                }
            case 4, 9, 11:
                for i in 0..<Int(count) {
                    let s = base + srcStart + i * 4
                    bytes[i * 4 + 0] = data[s + 3]
                    bytes[i * 4 + 1] = data[s + 2]
                    bytes[i * 4 + 2] = data[s + 1]
                    bytes[i * 4 + 3] = data[s + 0]
                }
            case 5, 10:
                for i in 0..<Int(count) {
                    let s = base + srcStart + i * 8
                    bytes[i * 8 + 0] = data[s + 3]
                    bytes[i * 8 + 1] = data[s + 2]
                    bytes[i * 8 + 2] = data[s + 1]
                    bytes[i * 8 + 3] = data[s + 0]
                    bytes[i * 8 + 4] = data[s + 7]
                    bytes[i * 8 + 5] = data[s + 6]
                    bytes[i * 8 + 6] = data[s + 5]
                    bytes[i * 8 + 7] = data[s + 4]
                }
            case 12:
                for i in 0..<Int(count) {
                    let s = base + srcStart + i * 8
                    for k in 0..<8 {
                        bytes[i * 8 + k] = data[s + 7 - k]
                    }
                }
            default:
                return nil
            }
        }
        return TagRecord(tag: tag, type: type, count: count, payloadLE: bytes)
    }

    private static func readDoublesLE(_ rec: TagRecord) -> [Double] {
        let b = rec.payloadLE
        let n = Int(rec.count)
        var out: [Double] = []
        out.reserveCapacity(n)
        switch rec.type {
        case 1, 7:
            for i in 0..<min(n, b.count) { out.append(Double(b[i])) }
        case 3:
            for i in 0..<min(n, b.count / 2) {
                let v = UInt16(b[i * 2]) | (UInt16(b[i * 2 + 1]) << 8)
                out.append(Double(v))
            }
        case 4:
            for i in 0..<min(n, b.count / 4) { out.append(Double(readU32LE(b, i * 4))) }
        case 9:
            for i in 0..<min(n, b.count / 4) { out.append(Double(Int32(bitPattern: readU32LE(b, i * 4)))) }
        case 5:
            for i in 0..<min(n, b.count / 8) {
                let num = readU32LE(b, i * 8), den = readU32LE(b, i * 8 + 4)
                out.append(den != 0 ? Double(num) / Double(den) : 0.0)
            }
        case 10:
            for i in 0..<min(n, b.count / 8) {
                let num = Int32(bitPattern: readU32LE(b, i * 8))
                let den = Int32(bitPattern: readU32LE(b, i * 8 + 4))
                out.append(den != 0 ? Double(num) / Double(den) : 0.0)
            }
        case 11:
            for i in 0..<min(n, b.count / 4) { out.append(Double(Float(bitPattern: readU32LE(b, i * 4)))) }
        case 12:
            for i in 0..<min(n, b.count / 8) {
                let lo = UInt64(readU32LE(b, i * 8))
                let hi = UInt64(readU32LE(b, i * 8 + 4))
                out.append(Double(bitPattern: (hi << 32) | lo))
            }
        default: break
        }
        return out
    }

    private static func makeByteTag(tag: UInt16, values: [UInt8]) -> TagRecord {
        TagRecord(tag: tag, type: 1, count: UInt32(values.count), payloadLE: values)
    }

    private static func makeASCIITag(tag: UInt16, text: String) -> TagRecord {
        var bytes = Array(text.utf8)
        bytes.append(0)
        return TagRecord(tag: tag, type: 2, count: UInt32(bytes.count), payloadLE: bytes)
    }

    private static func makeShortTag(tag: UInt16, values: [UInt16]) -> TagRecord {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(values.count * 2)
        for v in values {
            bytes.append(UInt8(v & 0xFF))
            bytes.append(UInt8((v >> 8) & 0xFF))
        }
        return TagRecord(tag: tag, type: 3, count: UInt32(values.count), payloadLE: bytes)
    }

    private static func makeLongTag(tag: UInt16, values: [UInt32]) -> TagRecord {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(values.count * 4)
        for v in values {
            bytes.append(UInt8(v & 0xFF))
            bytes.append(UInt8((v >> 8) & 0xFF))
            bytes.append(UInt8((v >> 16) & 0xFF))
            bytes.append(UInt8((v >> 24) & 0xFF))
        }
        return TagRecord(tag: tag, type: 4, count: UInt32(values.count), payloadLE: bytes)
    }

    private static func makeRationalTag(tag: UInt16, values: [(UInt32, UInt32)]) -> TagRecord {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(values.count * 8)
        for (n, d) in values {
            for v in [n, d] {
                bytes.append(UInt8(v & 0xFF))
                bytes.append(UInt8((v >> 8) & 0xFF))
                bytes.append(UInt8((v >> 16) & 0xFF))
                bytes.append(UInt8((v >> 24) & 0xFF))
            }
        }
        return TagRecord(tag: tag, type: 5, count: UInt32(values.count), payloadLE: bytes)
    }

    private static func makeSRationalTag(tag: UInt16, values: [(Int32, Int32)]) -> TagRecord {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(values.count * 8)
        for (n, d) in values {
            for v in [UInt32(bitPattern: n), UInt32(bitPattern: d)] {
                bytes.append(UInt8(v & 0xFF))
                bytes.append(UInt8((v >> 8) & 0xFF))
                bytes.append(UInt8((v >> 16) & 0xFF))
                bytes.append(UInt8((v >> 24) & 0xFF))
            }
        }
        return TagRecord(tag: tag, type: 10, count: UInt32(values.count), payloadLE: bytes)
    }

    private static func makeDoubleTag(tag: UInt16, values: [Double]) -> TagRecord {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(values.count * 8)
        for v in values {
            let bits = v.bitPattern
            for k in 0..<8 { bytes.append(UInt8((bits >> (k * 8)) & 0xFF)) }
        }
        return TagRecord(tag: tag, type: 12, count: UInt32(values.count), payloadLE: bytes)
    }

    @inline(__always)
    private static func readU16(_ d: Data, _ off: Int, _ isBig: Bool) -> UInt16 {
        let i = d.startIndex + off
        let a = UInt16(d[i]), b = UInt16(d[i + 1])
        return isBig ? ((a << 8) | b) : ((b << 8) | a)
    }

    @inline(__always)
    private static func readU32(_ d: Data, _ off: Int, _ isBig: Bool) -> UInt32 {
        let i = d.startIndex + off
        let b0 = UInt32(d[i]), b1 = UInt32(d[i + 1]), b2 = UInt32(d[i + 2]), b3 = UInt32(d[i + 3])
        return isBig ? ((b0 << 24) | (b1 << 16) | (b2 << 8) | b3) : ((b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
    }

    @inline(__always)
    private static func readU32LE(_ b: [UInt8], _ off: Int) -> UInt32 {
        UInt32(b[off]) | (UInt32(b[off + 1]) << 8) | (UInt32(b[off + 2]) << 16) | (UInt32(b[off + 3]) << 24)
    }

    @inline(__always)
    private static func readBEU32(_ b: [UInt8], _ off: Int) -> UInt32 {
        (UInt32(b[off]) << 24) | (UInt32(b[off + 1]) << 16) | (UInt32(b[off + 2]) << 8) | UInt32(b[off + 3])
    }

    @inline(__always)
    private static func readBEDouble(_ b: [UInt8], _ off: Int) -> Double {
        var bits: UInt64 = 0
        for k in 0..<8 { bits = (bits << 8) | UInt64(b[off + k]) }
        return Double(bitPattern: bits)
    }

    @inline(__always)
    private static func writeBEDouble(_ b: inout [UInt8], offset: Int, value: Double) {
        let bits = value.bitPattern
        for k in 0..<8 {
            b[offset + k] = UInt8((bits >> ((7 - k) * 8)) & 0xFF)
        }
    }

    private static func appendU16LE(_ d: inout Data, _ v: UInt16) {
        d.append(UInt8(v & 0xFF))
        d.append(UInt8((v >> 8) & 0xFF))
    }

    private static func appendU32LE(_ d: inout Data, _ v: UInt32) {
        d.append(UInt8(v & 0xFF))
        d.append(UInt8((v >> 8) & 0xFF))
        d.append(UInt8((v >> 16) & 0xFF))
        d.append(UInt8((v >> 24) & 0xFF))
    }

    private static func writeU32LE(_ d: inout Data, offset: Int, value: UInt32) {
        d[offset + 0] = UInt8(value & 0xFF)
        d[offset + 1] = UInt8((value >> 8) & 0xFF)
        d[offset + 2] = UInt8((value >> 16) & 0xFF)
        d[offset + 3] = UInt8((value >> 24) & 0xFF)
    }
}
