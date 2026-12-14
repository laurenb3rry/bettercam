import CoreGraphics
import CoreVideo
import Foundation
import Metal
import os
import simd

// =============================================================================
// BetterCam System A v3 — 16-bit Scene-Referred Linear DNG Optical Encoder
// =============================================================================
// Bakes full-ActiveArea Float32 lens shading (DNG OpcodeList2/3 GainMap &
// FixVignetteRadial), edge-aware highlight-safe 5x5 Malvar-He-Cutler camera-RGB
// demosaic, rectilinear Ultra-Wide geometric undistortion (AVCameraCalibrationData
// LUT / Opcode 14 WarpRectilinear2 / Opcode 1 WarpRectilinear / calibrated fallback)
// with 4x4 anti-ringing Mitchell-Netravali bicubic resampling, centered focal crop,
// and BaselineExposure normalization into a standards-compliant 16-bit uncompressed
// little-endian LinearRaw DNG (PhotometricInterpretation = 34892).
// =============================================================================

enum LinearDNGEncoder {
    private static let log = Logger(subsystem: "bettercam", category: "systemA.linearDNG")
    static let softwareTagValue = "BetterCam SystemA v3.0 Linear16"
    private static let fallbackUltraWideKR: [Double] = [0.98674, 0.03727, -0.04708, -0.01839]
    private static let lutEntryCount = 1024

    struct CalibrationInput: Sendable {
        let lensDistortionLookupTable: Data?
        let lensDistortionCenter: CGPoint?
        let referenceDimensions: CGSize?
    }

    struct EncodeResult: Sendable {
        let dngData: Data
        let outputWidth: Int
        let outputHeight: Int
        let finalBaselineExposureEV: Double
        let bakedGainEV: Double
        let gainMapApplied: Bool
        let shadingMinGain: Float
        let shadingMaxGain: Float
        let dewarpApplied: Bool
        let dewarpSource: String
        let blackLevel: Double
        let softwareTag: String
        let imageDescription: String
    }

    // MARK: - Public Entry Points

    static func encodeLinear16DNG(
        device: MTLDevice,
        commandQueue: MTLCommandQueue,
        mergedLinearBayerTexture: MTLTexture,   // .r32Float, full raw W x H (signed (raw - black) / (white - black))
        referenceDNG: Data,
        rawInfo: BayerBurstEngine.DNGInfo,
        cropFactor: Double,
        effectiveFocalMM: Double,
        targetBaselineExposureEV: Double,
        wbGains: (red: Float, green: Float, blue: Float)?,
        calibration: CalibrationInput?,
        framesCaptured: Int,
        framesMerged: Int,
        framesRejected: Int,
        referenceIndex: Int,
        referenceGyroRadPerSec: Double,
        highlightBiasEV: Double,
        exposureBiasEV: Double?,
        lensTag: String
    ) -> EncodeResult? {
        return autoreleasepool {
            guard let pipelines = loadPipelines(device: device) else {
                log.error("LinearDNGEncoder failed to load Metal compute pipelines")
                return nil
            }

            let texW = mergedLinearBayerTexture.width
            let texH = mergedLinearBayerTexture.height
            let aaLeft = max(0, min(texW - 2, rawInfo.activeAreaLeft))
            let aaTop = max(0, min(texH - 2, rawInfo.activeAreaTop))
            let aaRight = max(aaLeft + 2, min(texW, rawInfo.activeAreaRight))
            let aaBottom = max(aaTop + 2, min(texH, rawInfo.activeAreaBottom))
            let activeW = max(2, (aaRight - aaLeft) & ~1)
            let activeH = max(2, (aaBottom - aaTop) & ~1)
            guard activeW >= 16, activeH >= 16 else { return nil }

            let safeCrop = (cropFactor.isFinite && cropFactor > 1.01) ? cropFactor : 1.0
            let outW: Int
            let outH: Int
            if safeCrop > 1.01 {
                outW = max(2, min(activeW, Int((Double(activeW) / safeCrop).rounded()) & ~1))
                outH = max(2, min(activeH, Int((Double(activeH) / safeCrop).rounded()) & ~1))
            } else {
                outW = activeW
                outH = activeH
            }
            let cropOriginX = Float(activeW - outW) * 0.5
            let cropOriginY = Float(activeH - outH) * 0.5

            // 1. Parse OpcodeList2 (51009) & OpcodeList3 (51022) from referenceDNG
            let parsedOps = parseDNGReferenceOpcodes(referenceDNG, info: rawInfo)
            let rawCFA: [UInt8] = rawInfo.cfa.count >= 4 ? rawInfo.cfa : [0, 1, 1, 2]
            let cfaShiftX = aaLeft & 1
            let cfaShiftY = aaTop & 1
            let cfa: [UInt8] = [
                rawCFA[((0 ^ cfaShiftY) << 1) | (0 ^ cfaShiftX)],
                rawCFA[((0 ^ cfaShiftY) << 1) | (1 ^ cfaShiftX)],
                rawCFA[((1 ^ cfaShiftY) << 1) | (0 ^ cfaShiftX)],
                rawCFA[((1 ^ cfaShiftY) << 1) | (1 ^ cfaShiftX)],
            ]

            // 2. Build unified 4-site GainMap texture & evaluate shading field range (GainMap + FixVignetteRadial)
            let shadingField = buildShadingResources(
                device: device,
                gainMaps: parsedOps.gainMaps,
                vignettes: parsedOps.vignettes,
                cfa: cfa,
                activeW: activeW,
                activeH: activeH
            )
            guard let gainMapTex = shadingField.gainMapTex else { return nil }

            // 3. Build Ultra-Wide 1024-entry inverse radial dewarp LUT (effectiveFocalMM <= 20.5)
            let isUltraWide = effectiveFocalMM.isFinite && effectiveFocalMM <= 20.5
            let dewarp = buildDewarpLUT(
                isUltraWide: isUltraWide,
                calibration: calibration,
                warp2: parsedOps.warpRectilinear2,
                warp1: parsedOps.warpRectilinear1,
                activeW: activeW,
                activeH: activeH
            )
            guard let lutBuffer = device.makeBuffer(
                bytes: dewarp.scaleLUT,
                length: dewarp.scaleLUT.count * MemoryLayout<Float>.stride,
                options: .storageModeShared
            ) else { return nil }

            // 4. Allocate transient GPU textures for Stage 1 (shaded Bayer) and Stage 2 (camera-native linear RGB)
            guard let shadedBayerTex = makeTexture(device, width: activeW, height: activeH, format: .r32Float, usage: [.shaderRead, .shaderWrite], storageMode: .private),
                  let camRGBTex = makeTexture(device, width: activeW, height: activeH, format: .rgba16Float, usage: [.shaderRead, .shaderWrite], storageMode: .private),
                  let peakBuf = device.makeBuffer(length: MemoryLayout<UInt32>.stride, options: .storageModeShared) else {
                return nil
            }
            peakBuf.contents().assumingMemoryBound(to: UInt32.self).pointee = 0

            // Stage 1 + Stage 2 + Peak measurement in Command Buffer 1
            guard let cb1 = commandQueue.makeCommandBuffer() else { return nil }

            var shadeP = ShadingParams(
                activeLeft: UInt32(aaLeft),
                activeTop: UInt32(aaTop),
                activeW: UInt32(activeW),
                activeH: UInt32(activeH),
                gridW: UInt32(shadingField.gridW),
                gridH: UInt32(shadingField.gridH),
                hasGainMap: shadingField.hasGainMapTexture ? 1 : 0,
                hasFixVignette: shadingField.primaryVignette != nil ? 1 : 0,
                vigK0: Float(shadingField.primaryVignette?.k0 ?? 0.0),
                vigK1: Float(shadingField.primaryVignette?.k1 ?? 0.0),
                vigK2: Float(shadingField.primaryVignette?.k2 ?? 0.0),
                vigK3: Float(shadingField.primaryVignette?.k3 ?? 0.0),
                vigK4: Float(shadingField.primaryVignette?.k4 ?? 0.0),
                vigCx: Float(shadingField.primaryVignette?.cx ?? 0.5),
                vigCy: Float(shadingField.primaryVignette?.cy ?? 0.5),
                vigInvMaxDistSq: shadingField.primaryVignetteInvMaxDistSq
            )
            dispatch2D(cb1, pipelines.applyShading, width: activeW, height: activeH) { enc in
                enc.setTexture(mergedLinearBayerTexture, index: 0)
                enc.setTexture(gainMapTex, index: 1)
                enc.setTexture(shadedBayerTex, index: 2)
                enc.setBytes(&shadeP, length: MemoryLayout<ShadingParams>.stride, index: 0)
            }

            var demoP = DemosaicParams(
                width: UInt32(activeW),
                height: UInt32(activeH),
                cfa00: UInt32(cfa[0]),
                cfa10: UInt32(cfa[1]),
                cfa01: UInt32(cfa[2]),
                cfa11: UInt32(cfa[3]),
                satBlendLo: 0.92,
                satBlendHi: 1.02
            )
            dispatch2D(cb1, pipelines.malvarDemosaic, width: activeW, height: activeH) { enc in
                enc.setTexture(shadedBayerTex, index: 0)
                enc.setTexture(camRGBTex, index: 1)
                enc.setBytes(&demoP, length: MemoryLayout<DemosaicParams>.stride, index: 0)
            }

            let sampleGrid = 64
            var peakP = PeakParams(
                activeW: UInt32(activeW),
                activeH: UInt32(activeH),
                cropOriginX: cropOriginX,
                cropOriginY: cropOriginY,
                outW: UInt32(outW),
                outH: UInt32(outH),
                gridDim: UInt32(sampleGrid),
                pad0: 0
            )
            dispatch2D(cb1, pipelines.measurePeak, width: sampleGrid, height: sampleGrid) { enc in
                enc.setTexture(camRGBTex, index: 0)
                enc.setBuffer(peakBuf, offset: 0, index: 0)
                enc.setBytes(&peakP, length: MemoryLayout<PeakParams>.stride, index: 1)
            }

            cb1.commit()
            cb1.waitUntilCompleted()
            guard cb1.status == .completed, cb1.error == nil else {
                log.error("LinearDNGEncoder GPU stage1/2 failed: \(cb1.error?.localizedDescription ?? "status=\(cb1.status.rawValue)", privacy: .public)")
                return nil
            }

            // 5. Compute BaselineExposure normalization (strictly bound finalBaselineExposureEV in [-0.5, +0.5])
            let peakBits = peakBuf.contents().assumingMemoryBound(to: UInt32.self).pointee
            let measuredPeak = Float(bitPattern: peakBits)
            let safePeak = (measuredPeak.isFinite && measuredPeak > 0.0) ? Double(measuredPeak) : 1.0
            let safeTargetEV = targetBaselineExposureEV.isFinite
                ? max(-3.0, min(6.0, targetBaselineExposureEV))
                : 0.0
            let rawResidualEV: Double
            if safeTargetEV > 0.0 {
                let projectedPeak = safePeak * exp2(safeTargetEV)
                if projectedPeak > 0.98 {
                    let excessEV = log2(projectedPeak / 0.98)
                    rawResidualEV = min(0.5, max(0.0, excessEV))
                } else {
                    rawResidualEV = 0.0
                }
            } else if safeTargetEV < -0.5 {
                rawResidualEV = -0.5
            } else {
                rawResidualEV = 0.0
            }
            let finalBaselineEV = (max(-0.5, min(0.5, rawResidualEV)) * 1000.0).rounded() / 1000.0
            let bakedGainEV = safeTargetEV - finalBaselineEV
            let bakeGain = Float(exp2(bakedGainEV))

            // 6. Stage 3: Rectilinear Dewarp + Centered Crop + Mitchell-Netravali 4x4 Bicubic + 16-bit RGB Interleave
            let pixelByteCount = outW * outH * 6
            guard let outBuf = device.makeBuffer(length: pixelByteCount, options: .storageModeShared),
                  let cb2 = commandQueue.makeCommandBuffer() else {
                return nil
            }

            var stage3P = DewarpQuantizeParams(
                activeW: UInt32(activeW),
                activeH: UInt32(activeH),
                outW: UInt32(outW),
                outH: UInt32(outH),
                cropOriginX: cropOriginX,
                cropOriginY: cropOriginY,
                dewarpCx: Float(dewarp.cx),
                dewarpCy: Float(dewarp.cy),
                dewarpInvMaxDist: dewarp.invMaxDist,
                bakeGain: bakeGain,
                dewarpApplied: dewarp.applied ? 1 : 0,
                lutCountMinus1: UInt32(max(1, dewarp.scaleLUT.count - 1))
            )
            dispatch2D(cb2, pipelines.dewarpCropQuantize, width: outW, height: outH) { enc in
                enc.setTexture(camRGBTex, index: 0)
                enc.setBuffer(lutBuffer, offset: 0, index: 0)
                enc.setBuffer(outBuf, offset: 0, index: 1)
                enc.setBytes(&stage3P, length: MemoryLayout<DewarpQuantizeParams>.stride, index: 2)
            }

            cb2.commit()
            cb2.waitUntilCompleted()
            guard cb2.status == .completed, cb2.error == nil else {
                log.error("LinearDNGEncoder GPU stage3 failed: \(cb2.error?.localizedDescription ?? "status=\(cb2.status.rawValue)", privacy: .public)")
                return nil
            }

            // 7. Serialize standards-compliant little-endian 16-bit LinearRaw DNG (Photometric = 34892)
            let imageDescription = String(
                format: "frames=%d/%d;rej=%d;ref=%d;gyro=%.3f;lens=%@;focal=%.1fmm;crop=%.2f;hiBias=%+.2fEV;bl=%+.2fEV;bake=%+.2fEV;gm=%d(%.2f..%.2f);dewarp=%@;out=%dx%d",
                framesMerged, framesCaptured, framesRejected, referenceIndex,
                referenceGyroRadPerSec, lensTag, effectiveFocalMM, safeCrop,
                highlightBiasEV, finalBaselineEV, bakedGainEV,
                shadingField.applied ? 1 : 0, shadingField.minGain, shadingField.maxGain,
                dewarp.source, outW, outH
            )

            let rawBytes = UnsafeRawBufferPointer(start: outBuf.contents(), count: pixelByteCount)
            guard let dngData = serializeLinear16DNG(
                referenceDNG: referenceDNG,
                rawInfo: rawInfo,
                interleavedRGB16LE: rawBytes,
                outW: outW,
                outH: outH,
                effectiveFocalMM: effectiveFocalMM,
                finalBaselineExposureEV: finalBaselineEV,
                wbGains: wbGains,
                framesMerged: framesMerged,
                highlightBiasEV: highlightBiasEV,
                exposureBiasEV: exposureBiasEV,
                softwareTag: softwareTagValue,
                imageDescription: imageDescription
            ) else {
                log.error("LinearDNGEncoder failed to serialize Linear16 DNG")
                return nil
            }

            log.info(
                "Linear16 DNG encoded: \(outW)x\(outH) (\(dngData.count / 1024) KB) gm=\(shadingField.applied ? 1 : 0)(\(String(format: "%.2f", shadingField.minGain))..\(String(format: "%.2f", shadingField.maxGain))) dewarp=\(dewarp.source, privacy: .public) bl=\(String(format: "%+.2f", finalBaselineEV))EV bake=\(String(format: "%+.2f", bakedGainEV))EV"
            )

            return EncodeResult(
                dngData: dngData,
                outputWidth: outW,
                outputHeight: outH,
                finalBaselineExposureEV: finalBaselineEV,
                bakedGainEV: bakedGainEV,
                gainMapApplied: shadingField.applied,
                shadingMinGain: shadingField.minGain,
                shadingMaxGain: shadingField.maxGain,
                dewarpApplied: dewarp.applied,
                dewarpSource: dewarp.source,
                blackLevel: 0.0,
                softwareTag: softwareTagValue,
                imageDescription: imageDescription
            )
        }
    }

    static func encodeSingleFrameLinear16DNG(
        device: MTLDevice,
        commandQueue: MTLCommandQueue,
        pixelBuffer: CVPixelBuffer?,
        referenceDNG: Data,
        rawInfo: BayerBurstEngine.DNGInfo,
        cropFactor: Double,
        effectiveFocalMM: Double,
        targetBaselineExposureEV: Double,
        wbGains: (red: Float, green: Float, blue: Float)?,
        calibration: CalibrationInput?,
        referenceGyroRadPerSec: Double,
        highlightBiasEV: Double,
        exposureBiasEV: Double?,
        lensTag: String
    ) -> EncodeResult? {
        return autoreleasepool {
            guard let pipelines = loadPipelines(device: device) else { return nil }
            let w = rawInfo.width
            let h = rawInfo.height
            guard w >= 16, h >= 16 else { return nil }

            let bayerU16Tex: MTLTexture
            let rightShift: Int

            if let pb = pixelBuffer {
                guard CVPixelBufferGetWidth(pb) == w, CVPixelBufferGetHeight(pb) == h else {
                    return nil
                }
                let detectedShift = BayerBurstEngine.detectBitShift(
                    pixelBuffer: pb,
                    w: w,
                    h: h,
                    blackLevel: rawInfo.blackLevel,
                    whiteLevel: rawInfo.whiteLevel
                )
                let lutToApply: [UInt16]? = shouldApplyLinearizationTable(
                    table: rawInfo.linearizationTable,
                    pixelBuffer: pb,
                    w: w,
                    h: h,
                    blackLevel: rawInfo.blackLevel,
                    detectedShift: detectedShift
                ) ? rawInfo.linearizationTable : nil
                rightShift = (lutToApply != nil) ? 0 : detectedShift
                guard let tex = uploadPixelBufferU16(device: device, pixelBuffer: pb, w: w, h: h, linearizationTable: lutToApply) else {
                    return nil
                }
                bayerU16Tex = tex
            } else {
                // Attempt fallback extraction from uncompressed 16-bit strip inside referenceDNG
                guard let tex = uploadUncompressedDNGStripU16(device: device, referenceDNG: referenceDNG, info: rawInfo) else {
                    return nil
                }
                bayerU16Tex = tex
                rightShift = 0
            }

            guard let linTex = makeTexture(device, width: w, height: h, format: .r32Float, usage: [.shaderRead, .shaderWrite], storageMode: .private),
                  let cb = commandQueue.makeCommandBuffer() else {
                return nil
            }

            let pbScale = Float(1 << rightShift)
            let b0 = Float(rawInfo.blackLevels.count > 0 ? rawInfo.blackLevels[0] : Double(rawInfo.blackLevel)) * pbScale
            let b1 = Float(rawInfo.blackLevels.count > 1 ? rawInfo.blackLevels[1] : Double(rawInfo.blackLevel)) * pbScale
            let b2 = Float(rawInfo.blackLevels.count > 2 ? rawInfo.blackLevels[2] : Double(rawInfo.blackLevel)) * pbScale
            let b3 = Float(rawInfo.blackLevels.count > 3 ? rawInfo.blackLevels[3] : Double(rawInfo.blackLevel)) * pbScale
            let blackPB = SIMD4<Float>(b0, b1, b2, b3)
            let whitePB = max(Float(rawInfo.whiteLevel) * pbScale, max(max(b0, b1), max(b2, b3)) + 1.0)
            let invSpanPB = SIMD4<Float>(
                1.0 / max(whitePB - b0, 1.0),
                1.0 / max(whitePB - b1, 1.0),
                1.0 / max(whitePB - b2, 1.0),
                1.0 / max(whitePB - b3, 1.0)
            )

            var upP = LinearizeU16Params(
                blackPB: blackPB,
                invSpanPB: invSpanPB,
                width: UInt32(w),
                height: UInt32(h),
                pad0: 0,
                pad1: 0
            )
            dispatch2D(cb, pipelines.u16ToLinearFloat, width: w, height: h) { enc in
                enc.setTexture(bayerU16Tex, index: 0)
                enc.setTexture(linTex, index: 1)
                enc.setBytes(&upP, length: MemoryLayout<LinearizeU16Params>.stride, index: 0)
            }
            cb.commit()
            cb.waitUntilCompleted()
            guard cb.status == .completed, cb.error == nil else {
                return nil
            }

            return encodeLinear16DNG(
                device: device,
                commandQueue: commandQueue,
                mergedLinearBayerTexture: linTex,
                referenceDNG: referenceDNG,
                rawInfo: rawInfo,
                cropFactor: cropFactor,
                effectiveFocalMM: effectiveFocalMM,
                targetBaselineExposureEV: targetBaselineExposureEV,
                wbGains: wbGains,
                calibration: calibration,
                framesCaptured: 1,
                framesMerged: 1,
                framesRejected: 0,
                referenceIndex: 0,
                referenceGyroRadPerSec: referenceGyroRadPerSec,
                highlightBiasEV: highlightBiasEV,
                exposureBiasEV: exposureBiasEV,
                lensTag: lensTag
            )
        }
    }

    // MARK: - DNG Opcode Parsing (OpcodeList2 = 51009, OpcodeList3 = 51022)

    private struct ParsedGainMap {
        let top: Int
        let left: Int
        let bottom: Int
        let right: Int
        let plane: Int
        let planes: Int
        let rowPitch: Int
        let colPitch: Int
        let mapPointsV: Int
        let mapPointsH: Int
        let mapSpacingV: Double
        let mapSpacingH: Double
        let mapOriginV: Double
        let mapOriginH: Double
        let mapPlanes: Int
        let mapGains: [Float]
        let fromOpcodeList3: Bool
    }

    private struct ParsedFixVignetteRadial {
        let k0: Double
        let k1: Double
        let k2: Double
        let k3: Double
        let k4: Double
        let cx: Double
        let cy: Double
    }

    private struct ParsedWarpRectilinear2 {
        let coeffs: [Double] // 15 radial forward coefficients
        let cx: Double
        let cy: Double
    }

    private struct ParsedWarpRectilinear1 {
        let kr: [Double] // 4 radial inverse coefficients
        let cx: Double
        let cy: Double
    }

    private struct ParsedReferenceOpcodes {
        var gainMaps: [ParsedGainMap] = []
        var vignettes: [ParsedFixVignetteRadial] = []
        var warpRectilinear2: ParsedWarpRectilinear2? = nil
        var warpRectilinear1: ParsedWarpRectilinear1? = nil
    }

    private static func parseDNGReferenceOpcodes(_ data: Data, info: BayerBurstEngine.DNGInfo) -> ParsedReferenceOpcodes {
        var result = ParsedReferenceOpcodes()
        let isBig = info.isBigEndian

        var ifdOffsets: [Int] = [info.ifd0Offset]
        if info.rawIFDOffset != info.ifd0Offset {
            ifdOffsets.append(info.rawIFDOffset)
        }

        for ifdOff in ifdOffsets {
            guard ifdOff >= 8, ifdOff + 2 <= data.count else { continue }
            let count = Int(readU16(data, ifdOff, isBig))
            for i in 0..<count {
                let e = ifdOff + 2 + i * 12
                guard e + 12 <= data.count else { break }
                let tag = readU16(data, e, isBig)
                guard tag == 51009 || tag == 51022 else { continue }
                let byteCount = Int(readU32(data, e + 4, isBig))
                guard byteCount >= 4 else { continue }
                let blob: Data
                if byteCount <= 4 {
                    blob = Data(data[(e + 8)..<(e + 8 + byteCount)])
                } else {
                    let off = Int(readU32(data, e + 8, isBig))
                    guard off >= 8, off + byteCount <= data.count else { continue }
                    blob = Data(data[off..<(off + byteCount)])
                }
                parseOpcodeListBlob(blob, fromOpcodeList3: tag == 51022, into: &result)
            }
        }
        return result
    }

    private static func parseOpcodeListBlob(_ blob: Data, fromOpcodeList3: Bool, into out: inout ParsedReferenceOpcodes) {
        guard blob.count >= 4 else { return }
        let opCount = Int(readBEU32(blob, 0))
        guard opCount >= 0 && opCount <= 128 else { return }

        var pos = 4
        for _ in 0..<opCount {
            guard pos + 16 <= blob.count else { break }
            let opcodeID = readBEU32(blob, pos)
            let paramBytes = Int(readBEU32(blob, pos + 12))
            guard paramBytes >= 0, pos + 16 + paramBytes <= blob.count else { break }
            let payStart = blob.startIndex + pos + 16
            let payEnd = payStart + paramBytes
            let payload = Data(blob[payStart..<payEnd])
            pos += 16 + paramBytes

            switch opcodeID {
            case 9: // GainMap
                if let gm = parseGainMapOpcode(payload, fromOpcodeList3: fromOpcodeList3) {
                    out.gainMaps.append(gm)
                }
            case 3: // FixVignetteRadial
                if let vig = parseFixVignetteRadialOpcode(payload) {
                    out.vignettes.append(vig)
                }
            case 14: // WarpRectilinear2
                if out.warpRectilinear2 == nil, let w2 = parseWarpRectilinear2Opcode(payload) {
                    out.warpRectilinear2 = w2
                }
            case 1: // WarpRectilinear
                if out.warpRectilinear1 == nil, let w1 = parseWarpRectilinear1Opcode(payload) {
                    out.warpRectilinear1 = w1
                }
            default:
                break
            }
        }
    }

    private static func parseGainMapOpcode(_ payload: Data, fromOpcodeList3: Bool) -> ParsedGainMap? {
        guard payload.count >= 76 else { return nil }
        let top = Int(readBEU32(payload, 0))
        let left = Int(readBEU32(payload, 4))
        let bottom = Int(readBEU32(payload, 8))
        let right = Int(readBEU32(payload, 12))
        let plane = Int(readBEU32(payload, 16))
        let planes = Int(readBEU32(payload, 20))
        let rowPitch = max(1, Int(readBEU32(payload, 24)))
        let colPitch = max(1, Int(readBEU32(payload, 28)))
        let mapPointsV = Int(readBEU32(payload, 32))
        let mapPointsH = Int(readBEU32(payload, 36))
        let mapSpacingV = readBEDouble(payload, 40)
        let mapSpacingH = readBEDouble(payload, 48)
        let mapOriginV = readBEDouble(payload, 56)
        let mapOriginH = readBEDouble(payload, 64)
        let mapPlanes = Int(readBEU32(payload, 72))

        guard bottom > top, right > left,
              mapPointsV >= 1, mapPointsH >= 1,
              mapPointsV <= 2048, mapPointsH <= 2048,
              mapPlanes >= 1, mapPlanes <= 4,
              mapSpacingV.isFinite, mapSpacingH.isFinite,
              mapOriginV.isFinite, mapOriginH.isFinite else {
            return nil
        }

        let totalFloats = mapPointsV * mapPointsH * mapPlanes
        guard totalFloats > 0, 76 + totalFloats * 4 <= payload.count else { return nil }

        var gains = [Float](repeating: 1.0, count: totalFloats)
        for i in 0..<totalFloats {
            let f = readBEFloat(payload, 76 + i * 4)
            gains[i] = (f.isFinite && f > 0.05 && f < 32.0) ? f : 1.0
        }

        return ParsedGainMap(
            top: top, left: left, bottom: bottom, right: right,
            plane: plane, planes: planes,
            rowPitch: rowPitch, colPitch: colPitch,
            mapPointsV: mapPointsV, mapPointsH: mapPointsH,
            mapSpacingV: mapSpacingV, mapSpacingH: mapSpacingH,
            mapOriginV: mapOriginV, mapOriginH: mapOriginH,
            mapPlanes: mapPlanes,
            mapGains: gains,
            fromOpcodeList3: fromOpcodeList3
        )
    }

    private static func parseFixVignetteRadialOpcode(_ payload: Data) -> ParsedFixVignetteRadial? {
        guard payload.count >= 56 else { return nil }
        let k0 = readBEDouble(payload, 0)
        let k1 = readBEDouble(payload, 8)
        let k2 = readBEDouble(payload, 16)
        let k3 = readBEDouble(payload, 24)
        let k4 = readBEDouble(payload, 32)
        let rawCx = readBEDouble(payload, 40)
        let rawCy = readBEDouble(payload, 48)
        guard k0.isFinite, k1.isFinite, k2.isFinite, k3.isFinite, k4.isFinite else { return nil }
        let cx = (rawCx.isFinite && rawCx >= 0.0 && rawCx <= 1.0) ? rawCx : 0.5
        let cy = (rawCy.isFinite && rawCy >= 0.0 && rawCy <= 1.0) ? rawCy : 0.5
        return ParsedFixVignetteRadial(k0: k0, k1: k1, k2: k2, k3: k3, k4: k4, cx: cx, cy: cy)
    }

    private static func parseWarpRectilinear2Opcode(_ payload: Data) -> ParsedWarpRectilinear2? {
        guard payload.count >= 124 else { return nil }
        let nPlanes = Int(readBEU32(payload, 0))
        guard nPlanes >= 1 && nPlanes <= 4 else { return nil }

        // If 3 planes are present and payload holds all 3, sample plane 1 (Green); otherwise plane 0.
        let planeStride = 152 // 15 radial + 4 tangential doubles
        let planeIndex = (nPlanes >= 3 && payload.count >= 4 + 3 * planeStride) ? 1 : 0
        let planeBase = 4 + planeIndex * planeStride
        guard planeBase + 120 <= payload.count else { return nil }

        var coeffs = [Double](repeating: 0.0, count: 15)
        for k in 0..<15 {
            let v = readBEDouble(payload, planeBase + k * 8)
            guard v.isFinite else { return nil }
            coeffs[k] = v
        }

        var cx = 0.5
        var cy = 0.5
        let centerOff = 4 + nPlanes * planeStride
        if payload.count >= centerOff + 16 {
            let rawCx = readBEDouble(payload, centerOff)
            let rawCy = readBEDouble(payload, centerOff + 8)
            if rawCx.isFinite && rawCx >= 0.25 && rawCx <= 0.75 { cx = rawCx }
            if rawCy.isFinite && rawCy >= 0.25 && rawCy <= 0.75 { cy = rawCy }
        }
        return ParsedWarpRectilinear2(coeffs: coeffs, cx: cx, cy: cy)
    }

    private static func parseWarpRectilinear1Opcode(_ payload: Data) -> ParsedWarpRectilinear1? {
        guard payload.count >= 68 else { return nil }
        let nPlanes = Int(readBEU32(payload, 0))
        guard nPlanes >= 1 && nPlanes <= 4 else { return nil }

        let planeStride = 48 // 4 radial + 2 tangential doubles
        let planeIndex = (nPlanes >= 3 && payload.count >= 4 + 3 * planeStride) ? 1 : 0
        let planeBase = 4 + planeIndex * planeStride
        guard planeBase + 32 <= payload.count else { return nil }

        var kr = [Double](repeating: 0.0, count: 4)
        for k in 0..<4 {
            let v = readBEDouble(payload, planeBase + k * 8)
            guard v.isFinite else { return nil }
            kr[k] = v
        }
        guard kr[0] > 0.25 && kr[0] < 2.0 else { return nil }

        var cx = 0.5
        var cy = 0.5
        let centerOff = 4 + nPlanes * planeStride
        if payload.count >= centerOff + 16 {
            let rawCx = readBEDouble(payload, centerOff)
            let rawCy = readBEDouble(payload, centerOff + 8)
            if rawCx.isFinite && rawCx >= 0.25 && rawCx <= 0.75 { cx = rawCx }
            if rawCy.isFinite && rawCy >= 0.25 && rawCy <= 0.75 { cy = rawCy }
        }
        return ParsedWarpRectilinear1(kr: kr, cx: cx, cy: cy)
    }

    // MARK: - Unified Shading Field Builder (GainMap + FixVignetteRadial)

    private struct ShadingResources {
        let gainMapTex: MTLTexture?
        let gridW: Int
        let gridH: Int
        let hasGainMapTexture: Bool
        let primaryVignette: ParsedFixVignetteRadial?
        let primaryVignetteInvMaxDistSq: Float
        let applied: Bool
        let minGain: Float
        let maxGain: Float
    }

    private static func evalGainMapBilinear(_ gm: ParsedGainMap, ax: Double, ay: Double, planeIdx: Int) -> Float {
        guard ax >= Double(gm.left) && ax <= Double(gm.right) &&
              ay >= Double(gm.top) && ay <= Double(gm.bottom) else {
            return 1.0
        }
        let spanH = Double(max(1, gm.right - gm.left))
        let spanV = Double(max(1, gm.bottom - gm.top))
        let rx = (ax - Double(gm.left)) / spanH
        let ry = (ay - Double(gm.top)) / spanV

        let u: Double = (gm.mapPointsH > 1 && gm.mapSpacingH > 1e-12)
            ? max(0.0, min(Double(gm.mapPointsH - 1), (rx - gm.mapOriginH) / gm.mapSpacingH))
            : 0.0
        let v: Double = (gm.mapPointsV > 1 && gm.mapSpacingV > 1e-12)
            ? max(0.0, min(Double(gm.mapPointsV - 1), (ry - gm.mapOriginV) / gm.mapSpacingV))
            : 0.0

        let x0 = Int(floor(u))
        let y0 = Int(floor(v))
        let x1 = min(gm.mapPointsH - 1, x0 + 1)
        let y1 = min(gm.mapPointsV - 1, y0 + 1)
        let fx = Float(u - Double(x0))
        let fy = Float(v - Double(y0))
        let p = max(0, min(gm.mapPlanes - 1, planeIdx))

        let g00 = gm.mapGains[(y0 * gm.mapPointsH + x0) * gm.mapPlanes + p]
        let g10 = gm.mapGains[(y0 * gm.mapPointsH + x1) * gm.mapPlanes + p]
        let g01 = gm.mapGains[(y1 * gm.mapPointsH + x0) * gm.mapPlanes + p]
        let g11 = gm.mapGains[(y1 * gm.mapPointsH + x1) * gm.mapPlanes + p]

        let top = g00 + (g10 - g00) * fx
        let bot = g01 + (g11 - g01) * fx
        return max(0.1, min(16.0, top + (bot - top) * fy))
    }

    private static func computeMaxCornerDist(cx: Double, cy: Double, w: Double, h: Double) -> Double {
        let ox = cx * w
        let oy = cy * h
        let d0 = hypot(ox, oy)
        let d1 = hypot(w - ox, oy)
        let d2 = hypot(ox, h - oy)
        let d3 = hypot(w - ox, h - oy)
        return max(1.0, max(max(d0, d1), max(d2, d3)))
    }

    private static func evalVignette(_ vig: ParsedFixVignetteRadial, ax: Double, ay: Double, w: Double, h: Double, invMaxDistSq: Double) -> Float {
        let dx = ax - vig.cx * w
        let dy = ay - vig.cy * h
        let r2 = (dx * dx + dy * dy) * invMaxDistSq
        let g = 1.0 + r2 * (vig.k0 + r2 * (vig.k1 + r2 * (vig.k2 + r2 * (vig.k3 + r2 * vig.k4))))
        guard g.isFinite else { return 1.0 }
        return Float(max(0.2, min(8.0, g)))
    }

    private static func buildShadingResources(
        device: MTLDevice,
        gainMaps: [ParsedGainMap],
        vignettes: [ParsedFixVignetteRadial],
        cfa: [UInt8],
        activeW: Int,
        activeH: Int
    ) -> ShadingResources {
        let primaryVig = vignettes.first
        let extraVigs = vignettes.count > 1 ? Array(vignettes.dropFirst()) : []
        let wD = Double(activeW)
        let hD = Double(activeH)

        let primaryInvMaxDistSq: Double = {
            guard let v = primaryVig else { return 1.0 }
            let m = computeMaxCornerDist(cx: v.cx, cy: v.cy, w: wD, h: hD)
            return 1.0 / (m * m)
        }()

        let hasGainMapData = !gainMaps.isEmpty || !extraVigs.isEmpty
        if !hasGainMapData && primaryVig == nil {
            let tex = makeTexture(device, width: 1, height: 1, format: .rgba32Float, usage: [.shaderRead], storageMode: .shared)
            if let tex {
                var one = SIMD4<Float>(1, 1, 1, 1)
                withUnsafeBytes(of: &one) { ptr in
                    tex.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: ptr.baseAddress!, bytesPerRow: 16)
                }
            }
            return ShadingResources(
                gainMapTex: tex,
                gridW: 1,
                gridH: 1,
                hasGainMapTexture: false,
                primaryVignette: nil,
                primaryVignetteInvMaxDistSq: 1.0,
                applied: false,
                minGain: 1.0,
                maxGain: 1.0
            )
        }

        let maxH = gainMaps.map(\.mapPointsH).max() ?? 65
        let maxV = gainMaps.map(\.mapPointsV).max() ?? 65
        let gridW = hasGainMapData ? max(65, min(512, maxH)) : 1
        let gridH = hasGainMapData ? max(65, min(512, maxV)) : 1

        var minGain: Float = Float.greatestFiniteMagnitude
        var maxGain: Float = 0.0

        var tex: MTLTexture?
        if hasGainMapData {
            var pixels = [SIMD4<Float>](repeating: SIMD4<Float>(1, 1, 1, 1), count: gridW * gridH)
            let extraInvSq = extraVigs.map { v -> Double in
                let m = computeMaxCornerDist(cx: v.cx, cy: v.cy, w: wD, h: hD)
                return 1.0 / (m * m)
            }

            for gy in 0..<gridH {
                let yNorm = Double(gy) / Double(max(1, gridH - 1))
                let ay = yNorm * hD
                for gx in 0..<gridW {
                    let xNorm = Double(gx) / Double(max(1, gridW - 1))
                    let ax = xNorm * wD
                    var g4 = SIMD4<Float>(1, 1, 1, 1)

                    for gm in gainMaps {
                        if gm.rowPitch == 2 && gm.colPitch == 2 && gm.mapPlanes == 1 {
                            // 1 of 4 Bayer CFA GainMaps: applies only to site (top%2, left%2)
                            let siteY = gm.top & 1
                            let siteX = gm.left & 1
                            let site = (siteY << 1) | siteX
                            g4[site] *= evalGainMapBilinear(gm, ax: ax, ay: ay, planeIdx: 0)
                        } else if gm.mapPlanes == 4 {
                            // 4-plane Bayer CFA GainMap
                            for s in 0..<4 {
                                g4[s] *= evalGainMapBilinear(gm, ax: ax, ay: ay, planeIdx: s)
                            }
                        } else if gm.mapPlanes == 3 {
                            // 3-plane RGB GainMap (e.g. Telephoto 191x65x3): map onto each Bayer site's RGB color
                            let gR = evalGainMapBilinear(gm, ax: ax, ay: ay, planeIdx: 0)
                            let gG = evalGainMapBilinear(gm, ax: ax, ay: ay, planeIdx: 1)
                            let gB = evalGainMapBilinear(gm, ax: ax, ay: ay, planeIdx: 2)
                            let gRGB = SIMD3<Float>(gR, gG, gB)
                            for s in 0..<4 {
                                let c = min(2, Int(cfa[s]))
                                g4[s] *= gRGB[c]
                            }
                        } else if gm.mapPlanes == 1 {
                            let val = evalGainMapBilinear(gm, ax: ax, ay: ay, planeIdx: 0)
                            if gm.fromOpcodeList3 && gm.planes == 1 && gm.plane >= 0 && gm.plane < 3 {
                                for s in 0..<4 where Int(cfa[s]) == gm.plane {
                                    g4[s] *= val
                                }
                            } else {
                                g4 *= val
                            }
                        }
                    }

                    for (idx, v) in extraVigs.enumerated() {
                        g4 *= evalVignette(v, ax: ax, ay: ay, w: wD, h: hD, invMaxDistSq: extraInvSq[idx])
                    }

                    pixels[gy * gridW + gx] = g4

                    // Track combined GainMap * primaryVignette range
                    let pv: Float = primaryVig.map {
                        evalVignette($0, ax: ax, ay: ay, w: wD, h: hD, invMaxDistSq: primaryInvMaxDistSq)
                    } ?? 1.0
                    let combined = g4 * pv
                    minGain = min(minGain, min(min(combined.x, combined.y), min(combined.z, combined.w)))
                    maxGain = max(maxGain, max(max(combined.x, combined.y), max(combined.z, combined.w)))
                }
            }

            tex = makeTexture(device, width: gridW, height: gridH, format: .rgba32Float, usage: [.shaderRead], storageMode: .shared)
            if let tex {
                pixels.withUnsafeBytes { ptr in
                    tex.replace(
                        region: MTLRegionMake2D(0, 0, gridW, gridH),
                        mipmapLevel: 0,
                        withBytes: ptr.baseAddress!,
                        bytesPerRow: gridW * MemoryLayout<SIMD4<Float>>.stride
                    )
                }
            }
        } else {
            // Only FixVignetteRadial present: 1x1 identity GainMap texture + sample range on 33x33 grid
            tex = makeTexture(device, width: 1, height: 1, format: .rgba32Float, usage: [.shaderRead], storageMode: .shared)
            if let tex {
                var one = SIMD4<Float>(1, 1, 1, 1)
                withUnsafeBytes(of: &one) { ptr in
                    tex.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: ptr.baseAddress!, bytesPerRow: 16)
                }
            }
            if let v = primaryVig {
                for gy in 0..<33 {
                    let ay = (Double(gy) / 32.0) * hD
                    for gx in 0..<33 {
                        let ax = (Double(gx) / 32.0) * wD
                        let g = evalVignette(v, ax: ax, ay: ay, w: wD, h: hD, invMaxDistSq: primaryInvMaxDistSq)
                        minGain = min(minGain, g)
                        maxGain = max(maxGain, g)
                    }
                }
            }
        }

        if !minGain.isFinite || minGain > maxGain {
            minGain = 1.0
            maxGain = 1.0
        }

        return ShadingResources(
            gainMapTex: tex,
            gridW: gridW,
            gridH: gridH,
            hasGainMapTexture: hasGainMapData,
            primaryVignette: primaryVig,
            primaryVignetteInvMaxDistSq: Float(primaryInvMaxDistSq),
            applied: true,
            minGain: minGain,
            maxGain: maxGain
        )
    }

    // MARK: - Ultra-Wide Geometric Distortion Inverse Radial LUT

    private struct DewarpLUTResult {
        let applied: Bool
        let source: String
        let scaleLUT: [Float] // scale(r_dst) = r_src / r_dst for r_dst in [0, 1]
        let cx: Double
        let cy: Double
        let invMaxDist: Float
    }

    private static func buildDewarpLUT(
        isUltraWide: Bool,
        calibration: CalibrationInput?,
        warp2: ParsedWarpRectilinear2?,
        warp1: ParsedWarpRectilinear1?,
        activeW: Int,
        activeH: Int
    ) -> DewarpLUTResult {
        let identity = [Float](repeating: 1.0, count: lutEntryCount)
        guard isUltraWide else {
            return DewarpLUTResult(applied: false, source: "None", scaleLUT: identity, cx: 0.5, cy: 0.5, invMaxDist: 1.0)
        }

        let wD = Double(activeW)
        let hD = Double(activeH)

        // Priority 1: AVCameraCalibrationData lensDistortionLookupTable
        if let cal = calibration,
           let lutData = cal.lensDistortionLookupTable,
           let built = buildLUTFromAVCalibration(lutData: lutData, center: cal.lensDistortionCenter, refDims: cal.referenceDimensions, activeW: activeW, activeH: activeH) {
            let maxD = computeMaxCornerDist(cx: built.cx, cy: built.cy, w: wD, h: hD)
            return DewarpLUTResult(
                applied: true,
                source: "AVCalibrationLUT",
                scaleLUT: built.lut,
                cx: built.cx,
                cy: built.cy,
                invMaxDist: Float(1.0 / maxD)
            )
        }

        // Priority 2: OpcodeList3 WarpRectilinear2 (Opcode 14) exact binary-search inversion
        if let w2 = warp2,
           let built = buildLUTFromWarpRectilinear2(w2) {
            let maxD = computeMaxCornerDist(cx: w2.cx, cy: w2.cy, w: wD, h: hD)
            return DewarpLUTResult(
                applied: true,
                source: "Opcode14_WarpRectilinear2",
                scaleLUT: built,
                cx: w2.cx,
                cy: w2.cy,
                invMaxDist: Float(1.0 / maxD)
            )
        }

        // Priority 3: OpcodeList3 WarpRectilinear (Opcode 1)
        if let w1 = warp1,
           let built = buildLUTFromWarpRectilinear1(kr: w1.kr) {
            let maxD = computeMaxCornerDist(cx: w1.cx, cy: w1.cy, w: wD, h: hD)
            return DewarpLUTResult(
                applied: true,
                source: "Opcode1_WarpRectilinear",
                scaleLUT: built,
                cx: w1.cx,
                cy: w1.cy,
                invMaxDist: Float(1.0 / maxD)
            )
        }

        // Priority 4: Calibrated iPhone 17 Pro 2.22mm fallback polynomial
        let fallbackLUT = buildLUTFromWarpRectilinear1(kr: fallbackUltraWideKR) ?? identity
        let maxD = computeMaxCornerDist(cx: 0.5, cy: 0.5, w: wD, h: hD)
        return DewarpLUTResult(
            applied: true,
            source: "FallbackPoly",
            scaleLUT: fallbackLUT,
            cx: 0.5,
            cy: 0.5,
            invMaxDist: Float(1.0 / maxD)
        )
    }

    private static func buildLUTFromAVCalibration(
        lutData: Data,
        center: CGPoint?,
        refDims: CGSize?,
        activeW: Int,
        activeH: Int
    ) -> (lut: [Float], cx: Double, cy: Double)? {
        let count = lutData.count / MemoryLayout<Float>.stride
        guard count >= 4 else { return nil }
        var srcLUT = [Float](repeating: 0.0, count: count)
        lutData.withUnsafeBytes { raw in
            guard let base = raw.baseAddress?.assumingMemoryBound(to: Float.self) else { return }
            for i in 0..<count { srcLUT[i] = base[i] }
        }
        for v in srcLUT {
            guard v.isFinite, abs(v) < 0.85, (1.0 + v) > 0.2 else { return nil }
        }

        var cx = 0.5
        var cy = 0.5
        if let c = center, let dims = refDims, dims.width > 16, dims.height > 16 {
            let sameOrientation = (dims.width >= dims.height) == (activeW >= activeH)
            let nx = sameOrientation ? Double(c.x / dims.width) : Double(c.y / dims.height)
            let ny = sameOrientation ? Double(c.y / dims.height) : Double(c.x / dims.width)
            if nx.isFinite && nx >= 0.25 && nx <= 0.75 { cx = nx }
            if ny.isFinite && ny >= 0.25 && ny <= 0.75 { cy = ny }
        }

        // Apple AVCameraCalibrationData: r_src = r_dst * (1.0 + lutValue(r_dst))
        var out = [Float](repeating: 1.0, count: lutEntryCount)
        var maxRSrc: Double = 0.0
        for i in 0..<lutEntryCount {
            let rDst = Double(i) / Double(lutEntryCount - 1)
            let pos = rDst * Double(count - 1)
            let i0 = min(count - 1, Int(floor(pos)))
            let i1 = min(count - 1, i0 + 1)
            let f = Float(pos - Double(i0))
            let mag = srcLUT[i0] + (srcLUT[i1] - srcLUT[i0]) * f
            let scale = Double(1.0 + mag)
            out[i] = Float(scale)
            maxRSrc = max(maxRSrc, rDst * scale)
        }
        // Clamp r_src(1.0) <= 1.0 strictly for zero black borders
        if maxRSrc > 1.0 {
            let inv = Float(1.0 / maxRSrc)
            for i in 0..<lutEntryCount { out[i] *= inv }
        }
        return (out, cx, cy)
    }

    private static func buildLUTFromWarpRectilinear2(_ w2: ParsedWarpRectilinear2) -> [Float]? {
        let c = w2.coeffs
        guard c.count == 15, c[0] > 0.2, c[0] < 5.0 else { return nil }

        func evalForward(_ rSrc: Double) -> Double {
            var rPow = rSrc
            var sum = 0.0
            for k in 0..<15 {
                sum += c[k] * rPow
                rPow *= rSrc
            }
            return sum
        }

        // Verify strict monotonicity on [0, 1]
        var prev = -1.0
        for i in 0...200 {
            let r = Double(i) / 200.0
            let rd = evalForward(r)
            guard rd.isFinite else { return nil }
            if i == 0 {
                if abs(rd) > 1e-6 { return nil }
            } else if rd <= prev {
                return nil
            }
            prev = rd
        }
        let maxRDst = evalForward(1.0)
        guard maxRDst.isFinite, maxRDst > 0.2, maxRDst < 5.0 else { return nil }

        // If forward polynomial reaches maxRDst < 1.0 at r_src = 1.0, normalize destination radius
        // by normFactor = min(1.0, maxRDst) so r_src(1.0) <= 1.0 strictly (zero black borders).
        let normFactor = min(1.0, maxRDst)
        var out = [Float](repeating: 1.0, count: lutEntryCount)
        out[0] = Float(normFactor / c[0])

        for i in 1..<lutEntryCount {
            let rDst = Double(i) / Double(lutEntryCount - 1)
            let target = rDst * normFactor
            var lo = 0.0
            var hi = 1.0
            for _ in 0..<42 {
                let mid = 0.5 * (lo + hi)
                if evalForward(mid) < target {
                    lo = mid
                } else {
                    hi = mid
                }
            }
            let rSrc = 0.5 * (lo + hi)
            let scale = rSrc / rDst
            guard scale.isFinite, scale > 0.2, scale < 3.0 else { return nil }
            out[i] = Float(scale)
        }
        return out
    }

    private static func buildLUTFromWarpRectilinear1(kr: [Double]) -> [Float]? {
        guard kr.count >= 4, kr[0] > 0.25, kr[0] < 2.0 else { return nil }
        var out = [Float](repeating: 1.0, count: lutEntryCount)
        var maxRSrc = 0.0
        for i in 0..<lutEntryCount {
            let r = Double(i) / Double(lutEntryCount - 1)
            let r2 = r * r
            let scale = kr[0] + r2 * (kr[1] + r2 * (kr[2] + r2 * kr[3]))
            guard scale.isFinite, scale > 0.2, scale < 3.0 else { return nil }
            out[i] = Float(scale)
            maxRSrc = max(maxRSrc, r * scale)
        }
        if maxRSrc > 1.0 {
            let inv = Float(1.0 / maxRSrc)
            for i in 0..<lutEntryCount { out[i] *= inv }
        }
        return out
    }

    // MARK: - Single-Frame Upload Helpers

    private static func shouldApplyLinearizationTable(
        table: [UInt16]?,
        pixelBuffer: CVPixelBuffer,
        w: Int,
        h: Int,
        blackLevel: Int,
        detectedShift: Int
    ) -> Bool {
        guard let lut = table, lut.count >= 2, detectedShift == 0 else { return false }
        var isNonIdentity = false
        for i in 0..<lut.count {
            if Int(lut[i]) != i { isNonIdentity = true; break }
        }
        guard isNonIdentity else { return false }

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return false }
        let rowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let stepY = max(1, h / 64)
        let stepX = max(1, w / 64)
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
        let p01 = Int(samples[min(samples.count - 1, max(0, (samples.count * 1) / 100))])
        let mappedP01 = Int(lut[p01])
        return abs(mappedP01 - blackLevel) <= abs(p01 - blackLevel) + 16
    }

    private static func uploadPixelBufferU16(
        device: MTLDevice,
        pixelBuffer: CVPixelBuffer,
        w: Int,
        h: Int,
        linearizationTable: [UInt16]?
    ) -> MTLTexture? {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let rowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard rowBytes >= w * 2,
              let tex = makeTexture(device, width: w, height: h, format: .r16Uint, usage: [.shaderRead], storageMode: .shared) else {
            return nil
        }
        if let lut = linearizationTable, !lut.isEmpty {
            let maxIdx = lut.count - 1
            var linear = [UInt16](repeating: 0, count: w * h)
            linear.withUnsafeMutableBufferPointer { dst in
                guard let dstBase = dst.baseAddress else { return }
                for y in 0..<h {
                    let srcRow = base.advanced(by: y * rowBytes).assumingMemoryBound(to: UInt16.self)
                    let dstRow = dstBase.advanced(by: y * w)
                    for x in 0..<w {
                        dstRow[x] = lut[min(Int(srcRow[x]), maxIdx)]
                    }
                }
            }
            linear.withUnsafeBytes { ptr in
                guard let p = ptr.baseAddress else { return }
                tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: p, bytesPerRow: w * 2)
            }
        } else {
            tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: base, bytesPerRow: rowBytes)
        }
        return tex
    }

    private static func uploadUncompressedDNGStripU16(
        device: MTLDevice,
        referenceDNG: Data,
        info: BayerBurstEngine.DNGInfo
    ) -> MTLTexture? {
        let isBig = info.isBigEndian
        let rawOff = info.rawIFDOffset
        guard rawOff >= 8, rawOff + 2 <= referenceDNG.count else { return nil }
        let count = Int(readU16(referenceDNG, rawOff, isBig))
        var compression = 0
        var bitsPerSample = 0
        var stripOffset = -1
        var stripBytes = 0
        for i in 0..<count {
            let e = rawOff + 2 + i * 12
            guard e + 12 <= referenceDNG.count else { break }
            let tag = readU16(referenceDNG, e, isBig)
            let typ = readU16(referenceDNG, e + 2, isBig)
            let cnt = Int(readU32(referenceDNG, e + 4, isBig))
            switch tag {
            case 258: bitsPerSample = Int(readScalar(referenceDNG, e + 8, typ: typ, isBig: isBig))
            case 259: compression = Int(readScalar(referenceDNG, e + 8, typ: typ, isBig: isBig))
            case 273: if cnt == 1 { stripOffset = Int(readScalar(referenceDNG, e + 8, typ: typ, isBig: isBig)) }
            case 279: if cnt == 1 { stripBytes = Int(readScalar(referenceDNG, e + 8, typ: typ, isBig: isBig)) }
            default: break
            }
        }
        let w = info.width
        let h = info.height
        let expectedBytes = w * h * 2
        guard compression == 1, bitsPerSample == 16,
              stripOffset >= 8, stripBytes >= expectedBytes,
              stripOffset + expectedBytes <= referenceDNG.count,
              let tex = makeTexture(device, width: w, height: h, format: .r16Uint, usage: [.shaderRead], storageMode: .shared) else {
            return nil
        }

        let lut = info.linearizationTable
        let needsLUT = (lut != nil && !(lut!.isEmpty))
        if isBig || needsLUT {
            var words = [UInt16](repeating: 0, count: w * h)
            referenceDNG.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                let src = base.advanced(by: stripOffset).assumingMemoryBound(to: UInt16.self)
                if let lut, !lut.isEmpty {
                    let maxIdx = lut.count - 1
                    for i in 0..<(w * h) {
                        let v = isBig ? UInt16(bigEndian: src[i]) : src[i]
                        words[i] = lut[min(Int(v), maxIdx)]
                    }
                } else {
                    for i in 0..<(w * h) {
                        words[i] = UInt16(bigEndian: src[i])
                    }
                }
            }
            words.withUnsafeBytes { ptr in
                guard let p = ptr.baseAddress else { return }
                tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: p, bytesPerRow: w * 2)
            }
        } else {
            referenceDNG.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: base.advanced(by: stripOffset), bytesPerRow: w * 2)
            }
        }
        return tex
    }

    // MARK: - Standards-Compliant 16-bit Little-Endian LinearRaw DNG Serializer

    private struct TagRecord {
        let tag: UInt16
        let type: UInt16
        let count: UInt32
        var payloadLE: [UInt8] // exact element bytes in Little-Endian order
    }

    private static func serializeLinear16DNG(
        referenceDNG: Data,
        rawInfo: BayerBurstEngine.DNGInfo,
        interleavedRGB16LE: UnsafeRawBufferPointer,
        outW: Int,
        outH: Int,
        effectiveFocalMM: Double,
        finalBaselineExposureEV: Double,
        wbGains: (red: Float, green: Float, blue: Float)?,
        framesMerged: Int,
        highlightBiasEV: Double,
        exposureBiasEV: Double?,
        softwareTag: String,
        imageDescription: String
    ) -> Data? {
        let srcIsBig = rawInfo.isBigEndian
        let ifd0Off = rawInfo.ifd0Offset
        guard ifd0Off >= 8, ifd0Off + 2 <= referenceDNG.count else { return nil }

        // Helper to read all tags from a source IFD (converting every value cleanly to Little-Endian)
        func readIFDTags(at off: Int) -> [UInt16: TagRecord] {
            var dict: [UInt16: TagRecord] = [:]
            guard off >= 8, off + 2 <= referenceDNG.count else { return dict }
            let cnt = Int(readU16(referenceDNG, off, srcIsBig))
            for i in 0..<cnt {
                let e = off + 2 + i * 12
                guard e + 12 <= referenceDNG.count else { break }
                let tag = readU16(referenceDNG, e, srcIsBig)
                let typ = readU16(referenceDNG, e + 2, srcIsBig)
                let valCount = readU32(referenceDNG, e + 4, srcIsBig)
                if let rec = copyTagToLE(referenceDNG, entryOffset: e, tag: tag, type: typ, count: valCount, srcIsBig: srcIsBig) {
                    dict[tag] = rec
                }
            }
            return dict
        }

        let srcIFD0 = readIFDTags(at: ifd0Off)
        let srcRawIFD: [UInt16: TagRecord] = (rawInfo.rawIFDOffset != ifd0Off) ? readIFDTags(at: rawInfo.rawIFDOffset) : [:]

        // Helper to find a preserved tag from IFD0 first, then Raw SubIFD
        func copiedTag(_ tag: UInt16) -> TagRecord? {
            return srcIFD0[tag] ?? srcRawIFD[tag]
        }

        // 1. Build Exif SubIFD (relocated cleanly to Little-Endian, updating FocalLenIn35mmFilm, ExposureBiasValue, PixelX/YDimension)
        var exifTags: [UInt16: TagRecord] = [:]
        if let exifOff = rawInfo.exifIFDOffset {
            let srcExif = readIFDTags(at: exifOff)
            for (tag, rec) in srcExif {
                // Skip sub-IFD pointers that would dangle in our new layout
                if tag == 40965 /* InteroperabilityIFD */ { continue }
                if tag == 37380 || tag == 41989 || tag == 40962 || tag == 40963 { continue }
                exifTags[tag] = rec
            }
        }
        let biasEV = (exposureBiasEV?.isFinite == true) ? exposureBiasEV! : highlightBiasEV
        let biasNum = Int32(round(max(-20.0, min(20.0, biasEV)) * 100.0))
        exifTags[37380] = makeSRationalTag(tag: 37380, values: [(biasNum, 100)])
        let focal35 = UInt16(max(1, min(65535, Int(effectiveFocalMM.rounded()))))
        exifTags[41989] = makeShortTag(tag: 41989, values: [focal35])
        exifTags[40962] = makeLongTag(tag: 40962, values: [UInt32(outW)])
        exifTags[40963] = makeLongTag(tag: 40963, values: [UInt32(outH)])
        let exifEntries = exifTags.values.sorted { $0.tag < $1.tag }

        // 2. Build GPS SubIFD if present in referenceDNG
        var gpsEntries: [TagRecord] = []
        if let gpsPtrRec = srcIFD0[34853], gpsPtrRec.payloadLE.count >= 4 {
            let gpsOff = Int(readU32LE(gpsPtrRec.payloadLE, 0))
            if gpsOff >= 8, gpsOff + 2 <= referenceDNG.count {
                let srcGPS = readIFDTags(at: gpsOff)
                gpsEntries = srcGPS.values.sorted { $0.tag < $1.tag }
            }
        }

        // 3. Build IFD0 strictly from DNG 1.4 LinearRaw allowlist (NEVER emits CFA, LinearizationTable, OpcodeList1/2/3, ProfileGainTableMap)
        var ifd0Map: [UInt16: TagRecord] = [:]

        ifd0Map[254] = makeLongTag(tag: 254, values: [0])                          // NewSubfileType = 0 (Full-res)
        ifd0Map[256] = makeLongTag(tag: 256, values: [UInt32(outW)])               // ImageWidth
        ifd0Map[257] = makeLongTag(tag: 257, values: [UInt32(outH)])               // ImageLength
        ifd0Map[258] = makeShortTag(tag: 258, values: [16, 16, 16])                // BitsPerSample
        ifd0Map[259] = makeShortTag(tag: 259, values: [1])                         // Compression = Uncompressed
        ifd0Map[262] = makeShortTag(tag: 262, values: [34892])                     // PhotometricInterpretation = LinearRaw
        ifd0Map[270] = makeASCIITag(tag: 270, text: imageDescription)              // ImageDescription
        if let make = copiedTag(271) { ifd0Map[271] = make }                       // Make
        if let model = copiedTag(272) { ifd0Map[272] = model }                     // Model
        ifd0Map[273] = makeLongTag(tag: 273, values: [0])                          // StripOffsets (patched below)
        ifd0Map[274] = copiedTag(274) ?? makeShortTag(tag: 274, values: [1])       // Orientation
        ifd0Map[277] = makeShortTag(tag: 277, values: [3])                         // SamplesPerPixel = 3
        ifd0Map[278] = makeLongTag(tag: 278, values: [UInt32(outH)])               // RowsPerStrip
        ifd0Map[279] = makeLongTag(tag: 279, values: [UInt32(outW * outH * 6)])    // StripByteCounts
        ifd0Map[284] = makeShortTag(tag: 284, values: [1])                         // PlanarConfiguration = Chunky
        ifd0Map[305] = makeASCIITag(tag: 305, text: softwareTag)                   // Software
        if let dt = copiedTag(306) { ifd0Map[306] = dt }                           // DateTime
        ifd0Map[34665] = makeLongTag(tag: 34665, values: [0])                      // ExifIFD (patched below)
        if !gpsEntries.isEmpty {
            ifd0Map[34853] = makeLongTag(tag: 34853, values: [0])                  // GPSInfo (patched below)
        }

        // DNG 1.4 Core Tags
        ifd0Map[50706] = makeByteTag(tag: 50706, values: [1, 4, 0, 0])             // DNGVersion = 1.4.0.0
        ifd0Map[50707] = makeByteTag(tag: 50707, values: [1, 4, 0, 0])             // DNGBackwardVersion = 1.4.0.0
        if let ucm = copiedTag(50708) { ifd0Map[50708] = ucm }                     // UniqueCameraModel
        ifd0Map[50713] = makeShortTag(tag: 50713, values: [1, 1])                  // BlackLevelRepeatDim = [1, 1]
        ifd0Map[50714] = makeLongTag(tag: 50714, values: [0, 0, 0])                // BlackLevel = [0, 0, 0]
        ifd0Map[50717] = makeLongTag(tag: 50717, values: [65535, 65535, 65535])    // WhiteLevel = [65535, 65535, 65535]
        ifd0Map[50719] = makeLongTag(tag: 50719, values: [0, 0])                   // DefaultCropOrigin = [0, 0]
        ifd0Map[50720] = makeLongTag(tag: 50720, values: [UInt32(outW), UInt32(outH)]) // DefaultCropSize
        if let cm1 = copiedTag(50721) { ifd0Map[50721] = cm1 }                     // ColorMatrix1
        if let cm2 = copiedTag(50722) { ifd0Map[50722] = cm2 }                     // ColorMatrix2
        if let cc1 = copiedTag(50723) { ifd0Map[50723] = cc1 }                     // CameraCalibration1
        if let cc2 = copiedTag(50724) { ifd0Map[50724] = cc2 }                     // CameraCalibration2
        if let ab = copiedTag(50727) { ifd0Map[50727] = ab }                       // AnalogBalance

        // AsShotNeutral (50728): prefer validated locked wbGains, fallback to referenceDNG
        if let wb = wbGains {
            let r = Double(wb.red)
            let g = Double(wb.green)
            let b = Double(wb.blue)
            let gr = g / max(r, 1e-6)
            let gb = g / max(b, 1e-6)
            if r.isFinite, g.isFinite, b.isFinite, r >= 1.0, g >= 1.0, b >= 1.0,
               gr.isFinite, gb.isFinite, gr >= 0.15, gr <= 2.5, gb >= 0.15, gb <= 2.5 {
                let den: UInt32 = 100_000
                let rNum = UInt32(max(1, Int((gr * Double(den)).rounded())))
                let bNum = UInt32(max(1, Int((gb * Double(den)).rounded())))
                ifd0Map[50728] = makeRationalTag(tag: 50728, values: [(rNum, den), (den, den), (bNum, den)])
            } else if let refNeutral = copiedTag(50728) {
                ifd0Map[50728] = refNeutral
            }
        } else if let refNeutral = copiedTag(50728) {
            ifd0Map[50728] = refNeutral
        }

        // BaselineExposure (50730) strictly in [-0.5, +0.5]
        let blNum = Int32(round(max(-0.5, min(0.5, finalBaselineExposureEV)) * 1000.0))
        ifd0Map[50730] = makeSRationalTag(tag: 50730, values: [(blNum, 1000)])

        if let ill1 = copiedTag(50778) { ifd0Map[50778] = ill1 }                   // CalibrationIlluminant1
        if let ill2 = copiedTag(50779) { ifd0Map[50779] = ill2 }                   // CalibrationIlluminant2
        ifd0Map[50829] = makeLongTag(tag: 50829, values: [0, 0, UInt32(outH), UInt32(outW)]) // ActiveArea
        if let fm1 = copiedTag(50964) { ifd0Map[50964] = fm1 }                     // ForwardMatrix1
        if let fm2 = copiedTag(50965) { ifd0Map[50965] = fm2 }                     // ForwardMatrix2

        // NoiseProfile (51041): scaled by 1 / framesMerged and expanded to 6 doubles for 3-channel LinearRaw
        if let np = rawInfo.noiseProfile, np.count >= 2 {
            let invN = 1.0 / Double(max(1, framesMerged))
            let valid = np.allSatisfy { $0.isFinite && $0 >= 0.0 }
            if valid {
                let expanded: [Double]
                if np.count >= 6 {
                    expanded = Array(np.prefix(6)).map { $0 * invN }
                } else {
                    let s = np[0] * invN
                    let o = np[1] * invN
                    expanded = [s, o, s, o, s, o]
                }
                ifd0Map[51041] = makeDoubleTag(tag: 51041, values: expanded)
            }
        }

        var ifd0Entries = ifd0Map.values.sorted { $0.tag < $1.tag }

        // 4. Compute exact deterministic layout:
        //    [Header 8B] [IFD0] [ExifIFD] [GPSIFD?] [Out-of-line tag payloads] [16B-aligned RGB16 pixel strip]
        let ifd0Offset = 8
        let ifd0Size = 2 + ifd0Entries.count * 12 + 4
        let exifOffset = (ifd0Offset + ifd0Size + 3) & ~3
        let exifSize = 2 + exifEntries.count * 12 + 4
        let gpsOffset = (exifOffset + exifSize + 3) & ~3
        let gpsSize = gpsEntries.isEmpty ? 0 : (2 + gpsEntries.count * 12 + 4)
        let extBase = (gpsOffset + gpsSize + 3) & ~3

        // Serialize out-of-line values for all IFDs into extData first so we know exact pixelOffset
        var extData = Data()
        extData.reserveCapacity(4096)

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
            appendU32LE(&buf, 0) // next IFD = 0
            return buf
        }

        // Pre-patch ExifIFD and GPSInfo pointers in ifd0Entries (StripOffsets patched once extData finishes)
        let stripIdx = ifd0Entries.firstIndex { $0.tag == 273 }
        for idx in ifd0Entries.indices {
            if ifd0Entries[idx].tag == 34665 {
                ifd0Entries[idx] = makeLongTag(tag: 34665, values: [UInt32(exifOffset)])
            } else if ifd0Entries[idx].tag == 34853 {
                ifd0Entries[idx] = makeLongTag(tag: 34853, values: [UInt32(gpsOffset)])
            }
        }

        var ifd0Bytes = encodeIFD(ifd0Entries)
        let exifBytes = encodeIFD(exifEntries)
        let gpsBytes = gpsEntries.isEmpty ? Data() : encodeIFD(gpsEntries)

        let pixelOffset = (extBase + extData.count + 15) & ~15

        // Patch StripOffsets (273) inline inside ifd0Bytes
        if let stripIdx {
            let valFieldOff = 2 + stripIdx * 12 + 8
            writeU32LE(&ifd0Bytes, offset: valFieldOff, value: UInt32(pixelOffset))
        }

        // 5. Assemble final DNG with ONE single memcpy for the RGB16LE pixel strip
        let pixelByteCount = outW * outH * 6
        guard interleavedRGB16LE.count >= pixelByteCount, let pixelBase = interleavedRGB16LE.baseAddress else {
            return nil
        }

        var out = Data()
        out.reserveCapacity(pixelOffset + pixelByteCount)

        // Little-Endian TIFF Header
        out.append(contentsOf: [0x49, 0x49]) // "II"
        appendU16LE(&out, 42)
        appendU32LE(&out, UInt32(ifd0Offset))

        // IFD0
        out.append(ifd0Bytes)
        if out.count < exifOffset { out.append(Data(count: exifOffset - out.count)) }
        // Exif SubIFD
        out.append(exifBytes)
        if !gpsBytes.isEmpty {
            if out.count < gpsOffset { out.append(Data(count: gpsOffset - out.count)) }
            out.append(gpsBytes)
        }
        // Out-of-line metadata payloads
        if out.count < extBase { out.append(Data(count: extBase - out.count)) }
        out.append(extData)
        // 16-byte alignment before pixel strip
        if out.count < pixelOffset { out.append(Data(count: pixelOffset - out.count)) }
        // Single memcpy of interleaved 16-bit RGB LE pixels
        out.append(pixelBase.assumingMemoryBound(to: UInt8.self), count: pixelByteCount)

        return out
    }

    // MARK: - Tag Construction & Endianness Conversion Helpers

    private static func copyTagToLE(
        _ data: Data,
        entryOffset e: Int,
        tag: UInt16,
        type: UInt16,
        count: UInt32,
        srcIsBig: Bool
    ) -> TagRecord? {
        let elemSize: Int
        switch type {
        case 1, 2, 6, 7: elemSize = 1
        case 3, 8: elemSize = 2
        case 4, 9, 11: elemSize = 4
        case 5, 10, 12: elemSize = 8
        default: return nil
        }
        let totalBytes = Int(count) * elemSize
        guard totalBytes > 0, totalBytes <= 1_048_576 else { return nil }

        let srcStart: Int
        if totalBytes <= 4 {
            srcStart = e + 8
        } else {
            let off = Int(readU32(data, e + 8, srcIsBig))
            guard off >= 8, off + totalBytes <= data.count else { return nil }
            srcStart = off
        }
        guard srcStart + totalBytes <= data.count else { return nil }

        var bytes = [UInt8](repeating: 0, count: totalBytes)
        if !srcIsBig || elemSize == 1 {
            data.copyBytes(to: &bytes, from: srcStart..<(srcStart + totalBytes))
        } else {
            switch type {
            case 3, 8: // 16-bit
                for i in 0..<Int(count) {
                    let s = srcStart + i * 2
                    bytes[i * 2 + 0] = data[s + 1]
                    bytes[i * 2 + 1] = data[s + 0]
                }
            case 4, 9, 11: // 32-bit
                for i in 0..<Int(count) {
                    let s = srcStart + i * 4
                    bytes[i * 4 + 0] = data[s + 3]
                    bytes[i * 4 + 1] = data[s + 2]
                    bytes[i * 4 + 2] = data[s + 1]
                    bytes[i * 4 + 3] = data[s + 0]
                }
            case 5, 10: // RATIONAL / SRATIONAL (two 32-bit ints)
                for i in 0..<Int(count) {
                    let s = srcStart + i * 8
                    bytes[i * 8 + 0] = data[s + 3]
                    bytes[i * 8 + 1] = data[s + 2]
                    bytes[i * 8 + 2] = data[s + 1]
                    bytes[i * 8 + 3] = data[s + 0]
                    bytes[i * 8 + 4] = data[s + 7]
                    bytes[i * 8 + 5] = data[s + 6]
                    bytes[i * 8 + 6] = data[s + 5]
                    bytes[i * 8 + 7] = data[s + 4]
                }
            case 12: // DOUBLE (64-bit)
                for i in 0..<Int(count) {
                    let s = srcStart + i * 8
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

    private static func makeByteTag(tag: UInt16, values: [UInt8]) -> TagRecord {
        return TagRecord(tag: tag, type: 1, count: UInt32(values.count), payloadLE: values)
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
            for k in 0..<8 {
                bytes.append(UInt8((bits >> (k * 8)) & 0xFF))
            }
        }
        return TagRecord(tag: tag, type: 12, count: UInt32(values.count), payloadLE: bytes)
    }

    // MARK: - Binary Read/Write Helpers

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
    private static func readU32LE(_ bytes: [UInt8], _ off: Int) -> UInt32 {
        return UInt32(bytes[off]) |
               (UInt32(bytes[off + 1]) << 8) |
               (UInt32(bytes[off + 2]) << 16) |
               (UInt32(bytes[off + 3]) << 24)
    }

    @inline(__always)
    private static func readScalar(_ d: Data, _ off: Int, typ: UInt16, isBig: Bool) -> UInt32 {
        if typ == 3 { return UInt32(readU16(d, off, isBig)) }
        return readU32(d, off, isBig)
    }

    @inline(__always)
    private static func readBEU32(_ d: Data, _ off: Int) -> UInt32 {
        let i = d.startIndex + off
        return (UInt32(d[i]) << 24) | (UInt32(d[i + 1]) << 16) | (UInt32(d[i + 2]) << 8) | UInt32(d[i + 3])
    }

    @inline(__always)
    private static func readBEFloat(_ d: Data, _ off: Int) -> Float {
        return Float(bitPattern: readBEU32(d, off))
    }

    @inline(__always)
    private static func readBEDouble(_ d: Data, _ off: Int) -> Double {
        let i = d.startIndex + off
        var bits: UInt64 = 0
        for k in 0..<8 {
            bits = (bits << 8) | UInt64(d[i + k])
        }
        return Double(bitPattern: bits)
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

    // MARK: - Metal Compute Infrastructure & Shaders

    private struct LinearizeU16Params {
        var blackPB: SIMD4<Float>
        var invSpanPB: SIMD4<Float>
        var width: UInt32
        var height: UInt32
        var pad0: UInt32
        var pad1: UInt32
    }

    private struct ShadingParams {
        var activeLeft: UInt32
        var activeTop: UInt32
        var activeW: UInt32
        var activeH: UInt32
        var gridW: UInt32
        var gridH: UInt32
        var hasGainMap: UInt32
        var hasFixVignette: UInt32
        var vigK0: Float
        var vigK1: Float
        var vigK2: Float
        var vigK3: Float
        var vigK4: Float
        var vigCx: Float
        var vigCy: Float
        var vigInvMaxDistSq: Float
    }

    private struct DemosaicParams {
        var width: UInt32
        var height: UInt32
        var cfa00: UInt32
        var cfa10: UInt32
        var cfa01: UInt32
        var cfa11: UInt32
        var satBlendLo: Float
        var satBlendHi: Float
    }

    private struct PeakParams {
        var activeW: UInt32
        var activeH: UInt32
        var cropOriginX: Float
        var cropOriginY: Float
        var outW: UInt32
        var outH: UInt32
        var gridDim: UInt32
        var pad0: UInt32
    }

    private struct DewarpQuantizeParams {
        var activeW: UInt32
        var activeH: UInt32
        var outW: UInt32
        var outH: UInt32
        var cropOriginX: Float
        var cropOriginY: Float
        var dewarpCx: Float
        var dewarpCy: Float
        var dewarpInvMaxDist: Float
        var bakeGain: Float
        var dewarpApplied: UInt32
        var lutCountMinus1: UInt32
    }

    private final class CachedPipelines: @unchecked Sendable {
        let deviceRegistryID: UInt64
        let u16ToLinearFloat: MTLComputePipelineState
        let applyShading: MTLComputePipelineState
        let malvarDemosaic: MTLComputePipelineState
        let measurePeak: MTLComputePipelineState
        let dewarpCropQuantize: MTLComputePipelineState

        init(
            deviceRegistryID: UInt64,
            u16ToLinearFloat: MTLComputePipelineState,
            applyShading: MTLComputePipelineState,
            malvarDemosaic: MTLComputePipelineState,
            measurePeak: MTLComputePipelineState,
            dewarpCropQuantize: MTLComputePipelineState
        ) {
            self.deviceRegistryID = deviceRegistryID
            self.u16ToLinearFloat = u16ToLinearFloat
            self.applyShading = applyShading
            self.malvarDemosaic = malvarDemosaic
            self.measurePeak = measurePeak
            self.dewarpCropQuantize = dewarpCropQuantize
        }
    }

    private static let pipelineLock = NSLock()
    private nonisolated(unsafe) static var cachedPipelines: CachedPipelines?

    private static func loadPipelines(device: MTLDevice) -> CachedPipelines? {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        if let cached = cachedPipelines, cached.deviceRegistryID == device.registryID {
            return cached
        }
        let names = [
            "linDNG_u16ToLinearFloat",
            "linDNG_applyShading",
            "linDNG_malvarDemosaic",
            "linDNG_measurePeak",
            "linDNG_dewarpCropQuantize",
        ]
        guard let map = MetalPipelineCache.loadComputePipelines(
            device: device,
            engineID: "LinearDNGEncoderV3",
            mslSource: metalSource,
            functionNames: names
        ),
              let p0 = map["linDNG_u16ToLinearFloat"],
              let p1 = map["linDNG_applyShading"],
              let p2 = map["linDNG_malvarDemosaic"],
              let p3 = map["linDNG_measurePeak"],
              let p4 = map["linDNG_dewarpCropQuantize"] else {
            return nil
        }
        let built = CachedPipelines(
            deviceRegistryID: device.registryID,
            u16ToLinearFloat: p0,
            applyShading: p1,
            malvarDemosaic: p2,
            measurePeak: p3,
            dewarpCropQuantize: p4
        )
        cachedPipelines = built
        return built
    }

    private static func makeTexture(
        _ device: MTLDevice,
        width: Int,
        height: Int,
        format: MTLPixelFormat,
        usage: MTLTextureUsage,
        storageMode: MTLStorageMode
    ) -> MTLTexture? {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format,
            width: width,
            height: height,
            mipmapped: false
        )
        desc.usage = usage
        desc.storageMode = storageMode
        return device.makeTexture(descriptor: desc)
    }

    private static func dispatch2D(
        _ cb: MTLCommandBuffer,
        _ pso: MTLComputePipelineState,
        width: Int,
        height: Int,
        bind: (MTLComputeCommandEncoder) -> Void
    ) {
        guard width > 0, height > 0, let enc = cb.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pso)
        bind(enc)
        let tw = min(16, pso.threadExecutionWidth)
        let th = max(1, min(16, pso.maxTotalThreadsPerThreadgroup / tw))
        enc.dispatchThreads(
            MTLSize(width: width, height: height, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1)
        )
        enc.endEncoding()
    }

    private static let metalSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct LinearizeU16Params {
        float4 blackPB;
        float4 invSpanPB;
        uint width;
        uint height;
        uint pad0;
        uint pad1;
    };

    struct ShadingParams {
        uint activeLeft;
        uint activeTop;
        uint activeW;
        uint activeH;
        uint gridW;
        uint gridH;
        uint hasGainMap;
        uint hasFixVignette;
        float vigK0;
        float vigK1;
        float vigK2;
        float vigK3;
        float vigK4;
        float vigCx;
        float vigCy;
        float vigInvMaxDistSq;
    };

    struct DemosaicParams {
        uint width;
        uint height;
        uint cfa00;
        uint cfa10;
        uint cfa01;
        uint cfa11;
        float satBlendLo;
        float satBlendHi;
    };

    struct PeakParams {
        uint activeW;
        uint activeH;
        float cropOriginX;
        float cropOriginY;
        uint outW;
        uint outH;
        uint gridDim;
        uint pad0;
    };

    struct DewarpQuantizeParams {
        uint activeW;
        uint activeH;
        uint outW;
        uint outH;
        float cropOriginX;
        float cropOriginY;
        float dewarpCx;
        float dewarpCy;
        float dewarpInvMaxDist;
        float bakeGain;
        uint dewarpApplied;
        uint lutCountMinus1;
    };

    kernel void linDNG_u16ToLinearFloat(
        texture2d<uint, access::read>   inU16   [[texture(0)]],
        texture2d<float, access::write> outLin  [[texture(1)]],
        constant LinearizeU16Params&    p       [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.width || gid.y >= p.height) return;
        uint cfaIdx = ((gid.y & 1u) << 1u) | (gid.x & 1u);
        uint rawV = inU16.read(gid).r;
        float lin = (float(rawV) - p.blackPB[cfaIdx]) * p.invSpanPB[cfaIdx];
        outLin.write(float4(lin, 0.0f, 0.0f, 1.0f), gid);
    }

    kernel void linDNG_applyShading(
        texture2d<float, access::read>  rawLin     [[texture(0)]],
        texture2d<float, access::read>  gainMapTex [[texture(1)]],
        texture2d<float, access::write> outShaded  [[texture(2)]],
        constant ShadingParams&         p          [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.activeW || gid.y >= p.activeH) return;

        float val = rawLin.read(uint2(p.activeLeft + gid.x, p.activeTop + gid.y)).r;
        if (!isfinite(val)) val = 0.0f;

        float gain = 1.0f;
        if (p.hasGainMap != 0u && p.gridW > 0u && p.gridH > 0u) {
            float u = (float(gid.x) / max(1.0f, float(p.activeW - 1u))) * float(p.gridW - 1u);
            float v = (float(gid.y) / max(1.0f, float(p.activeH - 1u))) * float(p.gridH - 1u);
            uint x0 = min(p.gridW - 1u, uint(floor(u)));
            uint y0 = min(p.gridH - 1u, uint(floor(v)));
            uint x1 = min(p.gridW - 1u, x0 + 1u);
            uint y1 = min(p.gridH - 1u, y0 + 1u);
            float fx = u - float(x0);
            float fy = v - float(y0);

            float4 g00 = gainMapTex.read(uint2(x0, y0));
            float4 g10 = gainMapTex.read(uint2(x1, y0));
            float4 g01 = gainMapTex.read(uint2(x0, y1));
            float4 g11 = gainMapTex.read(uint2(x1, y1));
            float4 g4 = mix(mix(g00, g10, fx), mix(g01, g11, fx), fy);
            uint site = ((gid.y & 1u) << 1u) | (gid.x & 1u);
            gain *= clamp(g4[site], 0.1f, 16.0f);
        }

        if (p.hasFixVignette != 0u) {
            float dx = (float(gid.x) + 0.5f) - p.vigCx * float(p.activeW);
            float dy = (float(gid.y) + 0.5f) - p.vigCy * float(p.activeH);
            float r2 = (dx * dx + dy * dy) * p.vigInvMaxDistSq;
            float vig = 1.0f + r2 * (p.vigK0 + r2 * (p.vigK1 + r2 * (p.vigK2 + r2 * (p.vigK3 + r2 * p.vigK4))));
            if (isfinite(vig)) {
                gain *= clamp(vig, 0.2f, 8.0f);
            }
        }

        outShaded.write(float4(val * gain, 0.0f, 0.0f, 1.0f), gid);
    }

    inline float readClamped(texture2d<float, access::read> tex, int x, int y, int w1, int h1) {
        return tex.read(uint2(uint(clamp(x, 0, w1)), uint(clamp(y, 0, h1)))).r;
    }

    /// Stage 2: Highlight-safe Edge-Aware 5x5 Malvar-He-Cutler / Hamilton-Adams Linear Camera-RGB Demosaic
    kernel void linDNG_malvarDemosaic(
        texture2d<float, access::read> shadedBayer [[texture(0)]],
        texture2d<half, access::write> outCamRGB   [[texture(1)]],
        constant DemosaicParams&       p           [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.width || gid.y >= p.height) return;
        int x = int(gid.x), y = int(gid.y);
        int w1 = int(p.width) - 1, h1 = int(p.height) - 1;

        float c00 = readClamped(shadedBayer, x,     y,     w1, h1);
        float cN1 = readClamped(shadedBayer, x,     y - 1, w1, h1);
        float cS1 = readClamped(shadedBayer, x,     y + 1, w1, h1);
        float cW1 = readClamped(shadedBayer, x - 1, y,     w1, h1);
        float cE1 = readClamped(shadedBayer, x + 1, y,     w1, h1);
        float cNW = readClamped(shadedBayer, x - 1, y - 1, w1, h1);
        float cNE = readClamped(shadedBayer, x + 1, y - 1, w1, h1);
        float cSW = readClamped(shadedBayer, x - 1, y + 1, w1, h1);
        float cSE = readClamped(shadedBayer, x + 1, y + 1, w1, h1);
        float cN2 = readClamped(shadedBayer, x,     y - 2, w1, h1);
        float cS2 = readClamped(shadedBayer, x,     y + 2, w1, h1);
        float cW2 = readClamped(shadedBayer, x - 2, y,     w1, h1);
        float cE2 = readClamped(shadedBayer, x + 2, y,     w1, h1);

        // Highlight saturation blend factor: prevents cross-channel Laplacian magenta/green ringing near clipping
        float localMax = max(c00, max(max(max(cN1, cS1), max(cW1, cE1)), max(max(cNW, cNE), max(cSW, cSE))));
        float satT = clamp((localMax - p.satBlendLo) / max(1e-4f, p.satBlendHi - p.satBlendLo), 0.0f, 1.0f);

        uint px = gid.x & 1u, py = gid.y & 1u;
        uint color = (py == 0u) ? ((px == 0u) ? p.cfa00 : p.cfa10)
                                : ((px == 0u) ? p.cfa01 : p.cfa11);
        uint rowOther = (py == 0u) ? ((px == 0u) ? p.cfa10 : p.cfa00)
                                   : ((px == 0u) ? p.cfa11 : p.cfa01);

        float diagSum = cNW + cNE + cSW + cSE;
        float card2   = cN2 + cS2 + cW2 + cE2;
        float r, g, b;

        if (color == 0u || color == 2u) {
            // Edge-aware directional Hamilton-Adams green + Malvar-He-Cutler blend
            float dh = abs(cW1 - cE1) + abs(2.0f * c00 - cW2 - cE2);
            float dv = abs(cN1 - cS1) + abs(2.0f * c00 - cN2 - cS2);
            float wH = (dv + 1e-4f) / (dh + dv + 2e-4f);
            float gH = 0.5f * (cW1 + cE1) + 0.25f * (2.0f * c00 - cW2 - cE2);
            float gV = 0.5f * (cN1 + cS1) + 0.25f * (2.0f * c00 - cN2 - cS2);
            float gDir = mix(gV, gH, wH);
            float gBil = 0.25f * (cN1 + cS1 + cW1 + cE1);
            float gEst = mix(gDir, gBil, satT);

            float oMHC = (6.0f * c00 + 2.0f * diagSum - 1.5f * card2) * 0.125f;
            float oBil = 0.25f * diagSum;
            float oEst = mix(oMHC, oBil, satT);

            if (color == 0u) {
                r = c00;
                g = gEst;
                b = oEst;
            } else {
                r = oEst;
                g = gEst;
                b = c00;
            }
        } else {
            g = c00;
            float hMHC = (5.0f * c00 + 4.0f * (cW1 + cE1) - (cW2 + cE2) + 0.5f * (cN2 + cS2) - diagSum) * 0.125f;
            float vMHC = (5.0f * c00 + 4.0f * (cN1 + cS1) - (cN2 + cS2) + 0.5f * (cW2 + cE2) - diagSum) * 0.125f;
            float hBil = 0.5f * (cW1 + cE1);
            float vBil = 0.5f * (cN1 + cS1);
            float hEst = mix(hMHC, hBil, satT);
            float vEst = mix(vMHC, vBil, satT);
            if (rowOther == 0u) {
                r = hEst;
                b = vEst;
            } else {
                r = vEst;
                b = hEst;
            }
        }

        float3 cam = float3(isfinite(r) ? r : 0.0f,
                            isfinite(g) ? g : 0.0f,
                            isfinite(b) ? b : 0.0f);
        cam = clamp(cam, float3(-1.0f), float3(64.0f));
        outCamRGB.write(half4(half3(cam), half(1.0h)), gid);
    }

    /// Lightweight 64x64 strided peak check inside framed crop for BaselineExposure normalization
    kernel void linDNG_measurePeak(
        texture2d<half, access::read> camRGB  [[texture(0)]],
        device atomic_uint*           peakOut [[buffer(0)]],
        constant PeakParams&          p       [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.gridDim || gid.y >= p.gridDim) return;
        float u = (float(gid.x) + 0.5f) / float(p.gridDim);
        float v = (float(gid.y) + 0.5f) / float(p.gridDim);
        int ax = clamp(int(floor(p.cropOriginX + u * float(p.outW))), 0, int(p.activeW) - 1);
        int ay = clamp(int(floor(p.cropOriginY + v * float(p.outH))), 0, int(p.activeH) - 1);
        float3 c = float3(camRGB.read(uint2(uint(ax), uint(ay))).rgb);
        float m = max(0.0f, max(c.r, max(c.g, c.b)));
        if (isfinite(m) && m > 0.0f) {
            uint bits = as_type<uint>(m); // Positive IEEE-754 floats preserve unsigned integer ordering
            atomic_fetch_max_explicit(peakOut, bits, memory_order_relaxed);
        }
    }

    inline float mitchellWeight(float x) {
        float ax = abs(x);
        if (ax < 1.0f) {
            return (21.0f * ax * ax * ax - 36.0f * ax * ax + 16.0f) * (1.0f / 18.0f);
        } else if (ax < 2.0f) {
            return (-7.0f * ax * ax * ax + 36.0f * ax * ax - 60.0f * ax + 32.0f) * (1.0f / 18.0f);
        }
        return 0.0f;
    }

    /// Stage 3: Rectilinear Undistortion + Centered Crop + Anti-Ringing 4x4 Mitchell-Netravali + 16-bit RGB Interleave
    kernel void linDNG_dewarpCropQuantize(
        texture2d<half, access::read>   camRGB   [[texture(0)]],
        device const float*             scaleLUT [[buffer(0)]],
        device ushort*                  outRGB16 [[buffer(1)]],
        constant DewarpQuantizeParams&  p        [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.outW || gid.y >= p.outH) return;

        float ax = p.cropOriginX + float(gid.x) + 0.5f;
        float ay = p.cropOriginY + float(gid.y) + 0.5f;
        float sx = ax;
        float sy = ay;

        if (p.dewarpApplied != 0u) {
            float ocx = p.dewarpCx * float(p.activeW);
            float ocy = p.dewarpCy * float(p.activeH);
            float dx = ax - ocx;
            float dy = ay - ocy;
            float rDst = sqrt(dx * dx + dy * dy) * p.dewarpInvMaxDist;
            float idxF = clamp(rDst, 0.0f, 1.0f) * float(p.lutCountMinus1);
            uint i0 = min(p.lutCountMinus1, uint(floor(idxF)));
            uint i1 = min(p.lutCountMinus1, i0 + 1u);
            float frac = idxF - float(i0);
            float scale = mix(scaleLUT[i0], scaleLUT[i1], frac);
            sx = ocx + dx * scale;
            sy = ocy + dy * scale;
        }

        int w1 = int(p.activeW) - 1;
        int h1 = int(p.activeH) - 1;
        float fcX = sx - 0.5f;
        float fcY = sy - 0.5f;
        int ix = int(floor(fcX));
        int iy = int(floor(fcY));
        float fx = fcX - float(ix);
        float fy = fcY - float(iy);

        float3 rgb;
        if (p.dewarpApplied == 0u && abs(fx) < 1e-4f && abs(fy) < 1e-4f) {
            rgb = float3(camRGB.read(uint2(uint(clamp(ix, 0, w1)), uint(clamp(iy, 0, h1)))).rgb);
        } else {
            float wx[4] = {
                mitchellWeight(fx + 1.0f),
                mitchellWeight(fx),
                mitchellWeight(1.0f - fx),
                mitchellWeight(2.0f - fx)
            };
            float wy[4] = {
                mitchellWeight(fy + 1.0f),
                mitchellWeight(fy),
                mitchellWeight(1.0f - fy),
                mitchellWeight(2.0f - fy)
            };

            float3 acc = float3(0.0f);
            float3 min2x2 = float3(1e9f);
            float3 max2x2 = float3(-1e9f);

            for (int j = 0; j < 4; ++j) {
                int syIdx = clamp(iy + j - 1, 0, h1);
                float3 rowSum = float3(0.0f);
                for (int i = 0; i < 4; ++i) {
                    int sxIdx = clamp(ix + i - 1, 0, w1);
                    float3 tap = float3(camRGB.read(uint2(uint(sxIdx), uint(syIdx))).rgb);
                    rowSum += tap * wx[i];
                    if ((j == 1 || j == 2) && (i == 1 || i == 2)) {
                        min2x2 = min(min2x2, tap);
                        max2x2 = max(max2x2, tap);
                    }
                }
                acc += rowSum * wy[j];
            }
            rgb = clamp(acc, min2x2, max2x2);
        }

        rgb = clamp(rgb * p.bakeGain, float3(0.0f), float3(1.0f));
        uint outIdx = (gid.y * p.outW + gid.x) * 3u;
        outRGB16[outIdx + 0u] = ushort(round(rgb.r * 65535.0f));
        outRGB16[outIdx + 1u] = ushort(round(rgb.g * 65535.0f));
        outRGB16[outIdx + 2u] = ushort(round(rgb.b * 65535.0f));
    }
    """
}
