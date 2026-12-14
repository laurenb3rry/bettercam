import CoreImage
import CoreVideo
import Foundation
import Metal
import simd
import os

/// BetterCam System A v2 — Leica / Project Indigo / Hasinoff HDR+ Multi-Frame Bayer RAW Engine:
///   - Bypasses Apple Deep Fusion, Smart HDR, and baked high-frequency sharpening 100%.
///   - Sharpest-frame reference selection via GPU green-channel normalized Laplacian energy + gyro penalty
///     with automatic rejection of severely motion-blurred outlier frames.
///   - Per-CFA-channel BlackLevel subtraction & signed linear [0, 1] normalization (zero veiling pedestal).
///   - 3-level green-only luminance pyramid (Q0 -> Q1 -> Q2 -> Q3) + 16x16 coarse-to-fine tile alignment
///     + parabolic sub-pixel refinement (up to ±120 full-res Bayer px handheld shake).
///   - Same-CFA-channel anti-ringing Catmull-Rom sub-pixel sampling (zero chroma crosstalk, zero halos)
///     + 4x4 orthonormal 2D DCT frequency-domain Hasinoff Wiener shrinkage + 50% overlapping Hann windows.
///   - Noise-model calibration from DNG `NoiseProfile` (51041) or ISO-calibrated sensor physics.
///   - Writes merged linear [0, 1] photosites back into the reference DNG's native BlackLevel/WhiteLevel
///     domain (preserving BlackLevel, BlackLevelRepeatDim, WhiteLevel, and OpcodeList1/2/3 verbatim, stripping
///     any LinearizationTable) with scaled NoiseProfile, even-aligned digital crop tags
///     (`DefaultCropOrigin`/`DefaultCropSize`), clamped `BaselineExposure`, EXIF `ExposureBiasValue`,
///     `FocalLenIn35mmFilm`, `Software`, `ImageDescription`, and mandatory runtime CIRAWFilter parity verification.
enum BayerBurstEngine {
    /// Canonical default frame count for 1x static/handheld Bayer RAW burst capture.
    static let defaultBurstFrameCount: Int = 6
    static let softwareTagValue: String = "BetterCam SystemA v3.0 Linear16"

    struct RawFrame {
        let pixelBuffer: CVPixelBuffer
        let dngData: Data?
        let gyroRadPerSec: Double
        let exposureDurationSec: Double
        let iso: Float
        let timestamp: TimeInterval

        init(
            pixelBuffer: CVPixelBuffer,
            dngData: Data?,
            gyroRadPerSec: Double = 0.0,
            exposureDurationSec: Double = 0.0,
            iso: Float = 0.0,
            timestamp: TimeInterval = 0.0
        ) {
            self.pixelBuffer = pixelBuffer
            self.dngData = dngData
            self.gyroRadPerSec = gyroRadPerSec
            self.exposureDurationSec = exposureDurationSec
            self.iso = iso
            self.timestamp = timestamp
        }
    }

    struct MergeMetadata: Sendable {
        let effectiveFocalMM: Double
        let lensTag: String
        let cropFactor: Double            // 1.0, 1.17, 1.46, 2.0 -> applied via LinearDNGEncoder / DefaultCrop
        let highlightBiasEV: Double       // in [-1.8, +0.9] -> stamped to EXIF ExposureBiasValue & ImageDescription
        let baselineExposureEV: Double    // up to 2.50 EV radiometric delta -> baked cleanly in Float32 by LinearDNGEncoder
        let iso: Float?
        let exposureDurationSec: Double?
        let isDarkSurroundHighlightProtection: Bool
        let wbGains: (red: Float, green: Float, blue: Float)?
        let bv: Double?
        let lensDistortionLookupTable: Data?
        let lensDistortionCenter: CGPoint?
        let calibrationReferenceDimensions: CGSize?

        init(
            effectiveFocalMM: Double = 24.0,
            lensTag: String = "24mm",
            cropFactor: Double = 1.0,
            highlightBiasEV: Double = 0.0,
            baselineExposureEV: Double = 0.0,
            iso: Float? = nil,
            exposureDurationSec: Double? = nil,
            isDarkSurroundHighlightProtection: Bool = false,
            wbGains: (red: Float, green: Float, blue: Float)? = nil,
            bv: Double? = nil,
            lensDistortionLookupTable: Data? = nil,
            lensDistortionCenter: CGPoint? = nil,
            calibrationReferenceDimensions: CGSize? = nil
        ) {
            self.effectiveFocalMM = effectiveFocalMM
            self.lensTag = lensTag
            self.cropFactor = cropFactor
            self.highlightBiasEV = highlightBiasEV
            self.baselineExposureEV = baselineExposureEV
            self.iso = iso
            self.exposureDurationSec = exposureDurationSec
            self.isDarkSurroundHighlightProtection = isDarkSurroundHighlightProtection
            self.wbGains = wbGains
            self.bv = bv
            self.lensDistortionLookupTable = lensDistortionLookupTable
            self.lensDistortionCenter = lensDistortionCenter
            self.calibrationReferenceDimensions = calibrationReferenceDimensions
        }
    }

    struct MergeResult: Sendable {
        let dngData: Data
        let framesCaptured: Int
        let framesMerged: Int
        let referenceIndex: Int
        let referenceGyroRadPerSec: Double
        let referenceSharpness: Double
        let baselineExposureEV: Double
        let elapsedMs: Double
        let softwareTag: String           // "BetterCam SystemA v3.0 Linear16"
        let imageDescription: String
        let outputFormat: String          // "Linear16" | "BayerCFA"
        let gainMapApplied: Bool
        let shadingMinGain: Float
        let shadingMaxGain: Float
        let dewarpApplied: Bool
        let dewarpSource: String
        let framesRejected: Int
        let blackLevel: Double
        let bakedGainEV: Double
        let outputWidth: Int
        let outputHeight: Int

        init(
            dngData: Data,
            framesCaptured: Int,
            framesMerged: Int,
            referenceIndex: Int,
            referenceGyroRadPerSec: Double,
            referenceSharpness: Double,
            baselineExposureEV: Double,
            elapsedMs: Double,
            softwareTag: String,
            imageDescription: String,
            outputFormat: String = "BayerCFA",
            gainMapApplied: Bool = false,
            shadingMinGain: Float = 1.0,
            shadingMaxGain: Float = 1.0,
            dewarpApplied: Bool = false,
            dewarpSource: String = "none",
            framesRejected: Int = 0,
            blackLevel: Double = 0.0,
            bakedGainEV: Double = 0.0,
            outputWidth: Int = 0,
            outputHeight: Int = 0
        ) {
            self.dngData = dngData
            self.framesCaptured = framesCaptured
            self.framesMerged = framesMerged
            self.referenceIndex = referenceIndex
            self.referenceGyroRadPerSec = referenceGyroRadPerSec
            self.referenceSharpness = referenceSharpness
            self.baselineExposureEV = baselineExposureEV
            self.elapsedMs = elapsedMs
            self.softwareTag = softwareTag
            self.imageDescription = imageDescription
            self.outputFormat = outputFormat
            self.gainMapApplied = gainMapApplied
            self.shadingMinGain = shadingMinGain
            self.shadingMaxGain = shadingMaxGain
            self.dewarpApplied = dewarpApplied
            self.dewarpSource = dewarpSource
            self.framesRejected = framesRejected
            self.blackLevel = blackLevel
            self.bakedGainEV = bakedGainEV
            self.outputWidth = outputWidth
            self.outputHeight = outputHeight
        }
    }

    private static let log = Logger(subsystem: "bettercam", category: "bayerburst")

    // MARK: - Metal Uniform Parameter Structs (16-byte aligned for SIMD4 matching MSL)

    private struct SharpnessParams {
        var blackPB: SIMD4<Float>
        var roiX0: UInt32
        var roiY0: UInt32
        var roiW: UInt32
        var roiH: UInt32
        var bayerW: UInt32
        var bayerH: UInt32
        var g0x: UInt32
        var g0y: UInt32
        var g1x: UInt32
        var g1y: UInt32
        var meanFloor: Float
        var satLimit: Float
    }

    private struct QuadParams {
        var blackPB: SIMD4<Float>
        var invSpanPB: SIMD4<Float>
        var quadW: UInt32
        var quadH: UInt32
        var g0x: UInt32
        var g0y: UInt32
        var g1x: UInt32
        var g1y: UInt32
        var pad0: UInt32 = 0
        var pad1: UInt32 = 0
    }

    private struct AlignParams {
        var width: UInt32
        var height: UInt32
        var tilesX: UInt32
        var tilesY: UInt32
        var hasPrev: Int32
        var prevTilesX: UInt32
        var prevTilesY: UInt32
        var scaleX: Int32
        var scaleY: Int32
        var step: Int32
    }

    private struct AccumInitParams {
        var blackPB: SIMD4<Float>
        var invSpanPB: SIMD4<Float>
        var bayerW: UInt32
        var bayerH: UInt32
        var pad0: UInt32 = 0
        var pad1: UInt32 = 0
    }

    private struct DCTMergeParams {
        var blackPB: SIMD4<Float>
        var invSpanPB: SIMD4<Float>
        var noiseAlpha: SIMD4<Float>
        var noiseBeta: SIMD4<Float>
        var quadW: UInt32
        var quadH: UInt32
        var tilesX: UInt32
        var tilesY: UInt32
        var blocksX: UInt32
        var blocksY: UInt32
        var offsetX: Int32
        var offsetY: Int32
    }

    private struct FinalizeParams {
        var outBlack: SIMD4<Float>
        var outSpan: SIMD4<Float>
        var bayerW: UInt32
        var bayerH: UInt32
        var outWhite: Float
        var outputBigEndian: UInt32
    }

    private struct ParityParams {
        var refBlack: SIMD4<Float>
        var refInvSpan: SIMD4<Float>
        var outBlack: SIMD4<Float>
        var outInvSpan: SIMD4<Float>
        var roiQX0: UInt32
        var roiQY0: UInt32
        var roiQW: UInt32
        var roiQH: UInt32
        var bayerW: UInt32
        var bayerH: UInt32
        var outWhite: UInt32
        var mergedBigEndian: UInt32
        var sumScale: Float
        var pad0: UInt32 = 0
        var pad1: UInt32 = 0
        var pad2: UInt32 = 0
    }

    private static let parityStatsUInt32Count: Int = 522
    private static let parityStatsByteLength: Int = parityStatsUInt32Count * MemoryLayout<UInt32>.stride

    struct ParityCheckResult: Sendable {
        let passed: Bool
        let mergedChannelMeans: SIMD4<Double> // (R, Gr, Gb, B)
        let refChannelMeans: SIMD4<Double>    // (R, Gr, Gb, B)
        let mergedP05: Double
        let refP05: Double
        let nanInfCount: Int
        let elapsedMs: Double
        let summary: String
    }

    private struct DemosaicParams {
        var blackLevels: SIMD4<Float>
        var invSpans: SIMD4<Float>
        var m0: SIMD4<Float>
        var m1: SIMD4<Float>
        var m2: SIMD4<Float>
        var width: UInt32
        var height: UInt32
        var cfa00: UInt32
        var cfa10: UInt32
        var cfa01: UInt32
        var cfa11: UInt32
        var pad0: UInt32 = 0
        var pad1: UInt32 = 0
    }

    private final class MetalState: @unchecked Sendable {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let psoSharpness: MTLComputePipelineState
        let psoQuadGreenLuma: MTLComputePipelineState
        let psoDown2x: MTLComputePipelineState
        let psoAlignCoarse: MTLComputePipelineState
        let psoAlignFineSubpixel: MTLComputePipelineState
        let psoSmoothTileShifts: MTLComputePipelineState
        let psoAccumInit: MTLComputePipelineState
        let psoMergeDCT4x4: MTLComputePipelineState
        let psoMergeJointQuadDCT4x4: MTLComputePipelineState
        let psoFinalizeLinearF32: MTLComputePipelineState
        let psoFinalize: MTLComputePipelineState
        let psoParityStats: MTLComputePipelineState
        let psoMalvarDemosaic: MTLComputePipelineState

        init?() {
            guard let device = MTLCreateSystemDefaultDevice(),
                  let queue = device.makeCommandQueue() else {
                BayerBurstEngine.log.error("Metal unavailable for BayerBurstEngine")
                return nil
            }
            let functionNames = [
                "bayerGreenLaplacianEnergy",
                "bayerQuadGreenLuma",
                "bayerDownsample2x",
                "bayerTileAlignCoarse",
                "bayerTileAlignFineSubpixel",
                "bayerSmoothTileShifts",
                "bayerAccumInitLinear",
                "bayerMergeDCT4x4",
                "bayerMergeJointQuadDCT4x4",
                "bayerFinalizeLinearF32",
                "bayerFinalizeU16",
                "bayerParityStats",
                "bayerMalvarDemosaicRec2020",
            ]
            guard let pipelines = MetalPipelineCache.loadComputePipelines(
                device: device,
                engineID: "BayerBurst",
                mslSource: BayerBurstEngine.metalSource,
                functionNames: functionNames
            ),
            let p0 = pipelines["bayerGreenLaplacianEnergy"],
            let p1 = pipelines["bayerQuadGreenLuma"],
            let p2 = pipelines["bayerDownsample2x"],
            let p3 = pipelines["bayerTileAlignCoarse"],
            let p4 = pipelines["bayerTileAlignFineSubpixel"],
            let p4s = pipelines["bayerSmoothTileShifts"],
            let p5 = pipelines["bayerAccumInitLinear"],
            let p6 = pipelines["bayerMergeDCT4x4"],
            let p6j = pipelines["bayerMergeJointQuadDCT4x4"],
            let p7f = pipelines["bayerFinalizeLinearF32"],
            let p7 = pipelines["bayerFinalizeU16"],
            let p8 = pipelines["bayerParityStats"],
            let p9 = pipelines["bayerMalvarDemosaicRec2020"] else {
                BayerBurstEngine.log.error("BayerBurstEngine failed to build one or more Metal pipelines")
                return nil
            }
            self.device = device
            self.queue = queue
            self.psoSharpness = p0
            self.psoQuadGreenLuma = p1
            self.psoDown2x = p2
            self.psoAlignCoarse = p3
            self.psoAlignFineSubpixel = p4
            self.psoSmoothTileShifts = p4s
            self.psoAccumInit = p5
            self.psoMergeDCT4x4 = p6
            self.psoMergeJointQuadDCT4x4 = p6j
            self.psoFinalizeLinearF32 = p7f
            self.psoFinalize = p7
            self.psoParityStats = p8
            self.psoMalvarDemosaic = p9
        }
    }

    private static let metalState: MetalState? = MetalState()
    private static let mergeLock = NSLock()

    /// Pre-warms `BayerBurstEngine`'s Metal compute pipelines in the background after viewfinder startup.
    static func warmAsync() {
        DispatchQueue.global(qos: .background).asyncAfter(deadline: .now() + 0.9) {
            _ = metalState
        }
    }

    // MARK: - Public Merge Entry Points

    /// Backward-compatible entry point delegating to `mergeV2` with neutral defaults.
    static func merge(frames: [RawFrame], iso: Float? = nil) -> Data? {
        let meta = MergeMetadata(
            effectiveFocalMM: 24.0,
            lensTag: "24mm",
            cropFactor: 1.0,
            highlightBiasEV: 0.0,
            baselineExposureEV: 0.0,
            iso: iso,
            exposureDurationSec: nil
        )
        return mergeV2(frames: frames, metadata: meta)?.dngData
    }

    private static func makeCalibrationInput(from metadata: MergeMetadata) -> LinearDNGEncoder.CalibrationInput? {
        guard metadata.lensDistortionLookupTable != nil
           || metadata.lensDistortionCenter != nil
           || metadata.calibrationReferenceDimensions != nil else {
            return nil
        }
        return LinearDNGEncoder.CalibrationInput(
            lensDistortionLookupTable: metadata.lensDistortionLookupTable,
            lensDistortionCenter: metadata.lensDistortionCenter,
            referenceDimensions: metadata.calibrationReferenceDimensions
        )
    }

    private static func sanitizeBaselineExposureEV(_ rawEV: Double, metadata: MergeMetadata) -> Double {
        if metadata.isDarkSurroundHighlightProtection && metadata.highlightBiasEV < -0.1 {
            return 0.0
        }
        let safe = rawEV.isFinite ? rawEV : 0.0
        let maxCap: Double
        if metadata.highlightBiasEV >= -0.1 {
            maxCap = 2.50
        } else if (metadata.iso ?? 0) < 800 {
            maxCap = 0.50
        } else {
            maxCap = 1.25
        }
        return min(maxCap, max(0.0, safe))
    }

    /// Combines the reference DNG's per-lens factory `BaselineExposure` anchor (IFD0 Tag `50730`)
    /// with System A's sanitized incremental metering compensation delta, clamped safely to `[-4.0, +4.0] EV`.
    /// Note: `LinearDNGEncoder` bakes excess target EV cleanly in Float32 linear space and bounds the
    /// written DNG `BaselineExposure` tag strictly to `[-0.5, +0.5]`.
    static func effectiveBaselineExposureEV(
        factoryEV: Double,
        deltaCompensationEV: Double,
        metadata: MergeMetadata
    ) -> Double {
        let safeFactory = factoryEV.isFinite ? factoryEV : 0.0
        let safeDelta = sanitizeBaselineExposureEV(deltaCompensationEV, metadata: metadata)
        return max(-4.0, min(4.0, safeFactory + safeDelta))
    }

    /// Computes sharpness-score and gyro outlier rejection thresholds for multi-frame merge.
    ///   - Non-OIS Ultra-Wide (`effectiveFocalMM <= 20.5`): tighter `0.75 * bestScore` sharpness gate
    ///     and `0.20 rad/s` gyro ceiling so handheld micro-shake never dilutes the sharpest reference.
    ///   - OIS Main/Tele (`effectiveFocalMM > 20.5`): `0.65 * bestScore` sharpness gate and
    ///     focal-length-scaled gyro ceiling `clamp(0.35 * 24 / max(24, focalMM), 0.12, 0.35)`.
    static func outlierCutoffs(
        effectiveFocalMM: Double,
        bestScore: Double,
        bestGyro: Double
    ) -> (scoreCutoff: Double, gyroCutoff: Double) {
        let safeFocal = (effectiveFocalMM.isFinite && effectiveFocalMM > 0.0) ? effectiveFocalMM : 24.0
        let safeBestScore = bestScore.isFinite ? max(0.0, bestScore) : 0.0
        let safeBestGyro = bestGyro.isFinite ? max(0.0, bestGyro) : 0.0
        let isUltraWide = safeFocal <= 20.5
        let focalGyroLimit = isUltraWide
            ? 0.20
            : max(0.12, min(0.35, 0.35 * (24.0 / max(24.0, safeFocal))))
        let gyroCutoff = max(focalGyroLimit, 2.5 * safeBestGyro)
        let scoreCutoff = (isUltraWide ? 0.75 : 0.65) * safeBestScore
        return (scoreCutoff, gyroCutoff)
    }

    /// Single-frame System A v3 encoder: routes through `LinearDNGEncoder.encodeSingleFrameLinear16DNG`
    /// when GPU + DNG inspection are available so single-frame daylight captures receive identical
    /// baked flat-field shading, rectilinear dewarp, focal crop, and Linear16 DNG parity as multi-frame
    /// `mergeV2`. Falls back cleanly to zero-GPU metadata-only Bayer CFA patching if unavailable.
    static func patchDNGMetadataOnly(
        referenceDNG: Data,
        metadata: MergeMetadata,
        referenceGyroRadPerSec: Double = 0.0,
        pixelBuffer: CVPixelBuffer? = nil
    ) -> MergeResult {
        let start = ProcessInfo.processInfo.systemUptime
        let deltaBaselineEV = sanitizeBaselineExposureEV(metadata.baselineExposureEV, metadata: metadata)
        let info = inspectDNG(referenceDNG)
        let factoryEV = info?.factoryBaselineExposureEV ?? 0.0
        let finalBaselineEV = effectiveBaselineExposureEV(
            factoryEV: factoryEV,
            deltaCompensationEV: deltaBaselineEV,
            metadata: metadata
        )

        if let mtl = metalState, let info {
            if let encoded = LinearDNGEncoder.encodeSingleFrameLinear16DNG(
                device: mtl.device,
                commandQueue: mtl.queue,
                pixelBuffer: pixelBuffer,
                referenceDNG: referenceDNG,
                rawInfo: info,
                cropFactor: metadata.cropFactor,
                effectiveFocalMM: metadata.effectiveFocalMM,
                targetBaselineExposureEV: finalBaselineEV,
                wbGains: metadata.wbGains,
                calibration: makeCalibrationInput(from: metadata),
                referenceGyroRadPerSec: referenceGyroRadPerSec,
                highlightBiasEV: metadata.highlightBiasEV,
                exposureBiasEV: metadata.highlightBiasEV,
                lensTag: metadata.lensTag
            ) {
                let elapsed = (ProcessInfo.processInfo.systemUptime - start) * 1000.0
                return MergeResult(
                    dngData: encoded.dngData,
                    framesCaptured: 1,
                    framesMerged: 1,
                    referenceIndex: 0,
                    referenceGyroRadPerSec: referenceGyroRadPerSec,
                    referenceSharpness: 0.0,
                    baselineExposureEV: encoded.finalBaselineExposureEV,
                    elapsedMs: elapsed,
                    softwareTag: encoded.softwareTag,
                    imageDescription: encoded.imageDescription,
                    outputFormat: "Linear16",
                    gainMapApplied: encoded.gainMapApplied,
                    shadingMinGain: encoded.shadingMinGain,
                    shadingMaxGain: encoded.shadingMaxGain,
                    dewarpApplied: encoded.dewarpApplied,
                    dewarpSource: encoded.dewarpSource,
                    framesRejected: 0,
                    blackLevel: encoded.blackLevel,
                    bakedGainEV: encoded.bakedGainEV,
                    outputWidth: encoded.outputWidth,
                    outputHeight: encoded.outputHeight
                )
            }
        }

        let focalInt = max(1, Int(metadata.effectiveFocalMM.rounded()))
        let desc = "frames=1/1;ref=0;gyro=\(String(format: "%.3f", referenceGyroRadPerSec));lens=\(focalInt)mm;crop=\(String(format: "%.2f", metadata.cropFactor));hiBias=\(String(format: "%+.2f", metadata.highlightBiasEV))EV;bl=\(String(format: "%+.2f", finalBaselineEV))EV"
        let patched = patchDNGMetadataOnly(
            referenceDNG: referenceDNG,
            metadata: metadata,
            clampedBaselineEV: deltaBaselineEV,
            imageDescription: desc,
            framesMerged: 1
        ) ?? referenceDNG
        let elapsed = (ProcessInfo.processInfo.systemUptime - start) * 1000.0
        return MergeResult(
            dngData: patched,
            framesCaptured: 1,
            framesMerged: 1,
            referenceIndex: 0,
            referenceGyroRadPerSec: referenceGyroRadPerSec,
            referenceSharpness: 0.0,
            baselineExposureEV: finalBaselineEV,
            elapsedMs: elapsed,
            softwareTag: softwareTagValue,
            imageDescription: desc,
            outputFormat: "BayerCFA",
            framesRejected: 0,
            blackLevel: Double(info?.blackLevel ?? 0),
            outputWidth: info?.width ?? 0,
            outputHeight: info?.height ?? 0
        )
    }

    /// System A v3 memory-safe O(1)-RAM streaming multi-frame Bayer RAW merger (supports up to 24 frames),
    /// HDR+ joint-quad DCT Wiener & saturation-guarded ghost rejection, signed Float32 accumulation,
    /// and Linear16 DNG encoding via `LinearDNGEncoder`.
    static func mergeV2(frames: [RawFrame], metadata: MergeMetadata) -> MergeResult? {
        guard !frames.isEmpty else { return nil }
        guard let fallbackDNG = frames.first(where: { $0.dngData != nil })?.dngData else { return nil }
        if frames.count == 1 {
            return patchDNGMetadataOnly(
                referenceDNG: fallbackDNG,
                metadata: metadata,
                referenceGyroRadPerSec: max(0.0, frames[0].gyroRadPerSec),
                pixelBuffer: frames[0].pixelBuffer
            )
        }

        let start = ProcessInfo.processInfo.systemUptime
        let deltaBaselineEV = sanitizeBaselineExposureEV(metadata.baselineExposureEV, metadata: metadata)
        let totalCaptured = frames.count

        func formatDescription(merged: Int, refIdx: Int, refGyro: Double, finalBaselineEV: Double) -> String {
            let focalInt = max(1, Int(metadata.effectiveFocalMM.rounded()))
            return "frames=\(merged)/\(totalCaptured);ref=\(refIdx);gyro=\(String(format: "%.3f", refGyro));lens=\(focalInt)mm;crop=\(String(format: "%.2f", metadata.cropFactor));hiBias=\(String(format: "%+.2f", metadata.highlightBiasEV))EV;bl=\(String(format: "%+.2f", finalBaselineEV))EV"
        }

        func makeMetadataOnlyFallback(refIdx: Int, refGyro: Double, sharpness: Double) -> MergeResult {
            let containerDNG = frames[refIdx].dngData ?? fallbackDNG
            let fallbackInfo = inspectDNG(containerDNG)
            let factoryEV = fallbackInfo?.factoryBaselineExposureEV ?? 0.0
            let finalBaselineEV = effectiveBaselineExposureEV(
                factoryEV: factoryEV,
                deltaCompensationEV: deltaBaselineEV,
                metadata: metadata
            )
            let desc = formatDescription(merged: 1, refIdx: refIdx, refGyro: refGyro, finalBaselineEV: finalBaselineEV)
            let patched = patchDNGMetadataOnly(
                referenceDNG: containerDNG,
                metadata: metadata,
                clampedBaselineEV: deltaBaselineEV,
                imageDescription: desc,
                framesMerged: 1
            ) ?? containerDNG
            let elapsed = (ProcessInfo.processInfo.systemUptime - start) * 1000.0
            return MergeResult(
                dngData: patched,
                framesCaptured: totalCaptured,
                framesMerged: 1,
                referenceIndex: refIdx,
                referenceGyroRadPerSec: refGyro,
                referenceSharpness: sharpness,
                baselineExposureEV: finalBaselineEV,
                elapsedMs: elapsed,
                softwareTag: softwareTagValue,
                imageDescription: desc,
                outputFormat: "BayerCFA",
                framesRejected: max(0, totalCaptured - 1),
                blackLevel: Double(fallbackInfo?.blackLevel ?? 0),
                outputWidth: fallbackInfo?.width ?? 0,
                outputHeight: fallbackInfo?.height ?? 0
            )
        }

        guard let baseInfo = inspectDNG(fallbackDNG) else {
            log.info("BayerBurst DNG header unreadable; returning metadata fallback")
            return makeMetadataOnlyFallback(refIdx: 0, refGyro: frames[0].gyroRadPerSec, sharpness: 0.0)
        }

        let w = baseInfo.width
        let h = baseInfo.height
        guard w >= 64, h >= 64, w % 2 == 0, h % 2 == 0 else {
            return makeMetadataOnlyFallback(refIdx: 0, refGyro: frames[0].gyroRadPerSec, sharpness: 0.0)
        }

        // Filter frames matching the reference DNG sensor dimensions
        let validIndices = frames.indices.filter { idx in
            let pb = frames[idx].pixelBuffer
            return CVPixelBufferGetWidth(pb) == w && CVPixelBufferGetHeight(pb) == h
        }
        guard let firstValidIdx = validIndices.first else {
            log.info("BayerBurst pixelBuffer/DNG geometry mismatch; returning metadata fallback")
            return makeMetadataOnlyFallback(refIdx: 0, refGyro: frames[0].gyroRadPerSec, sharpness: 0.0)
        }

        guard let mtl = metalState else {
            return makeMetadataOnlyFallback(
                refIdx: firstValidIdx,
                refGyro: frames[firstValidIdx].gyroRadPerSec,
                sharpness: 0.0
            )
        }

        mergeLock.lock()
        defer { mergeLock.unlock() }

        return autoreleasepool {
            // Check whether input CVPixelBuffer holds pre-LUT codes requiring DNG LinearizationTable lookup
            let firstBuf = frames[firstValidIdx].pixelBuffer
            let initialShift = detectBitShift(
                pixelBuffer: firstBuf,
                w: w,
                h: h,
                blackLevel: baseInfo.blackLevel,
                whiteLevel: baseInfo.whiteLevel
            )
            let lutToApply: [UInt16]? = shouldApplyLinearizationTable(
                table: baseInfo.linearizationTable,
                pixelBuffer: firstBuf,
                w: w,
                h: h,
                blackLevel: baseInfo.blackLevel,
                detectedShift: initialShift
            ) ? baseInfo.linearizationTable : nil

            // Allocate ONLY TWO full-res .r16Uint textures for the entire burst (constant O(1) GPU RAM up to 24 frames!)
            guard let refTex     = makeTex(mtl.device, w: w, h: h, fmt: .r16Uint, usage: [.shaderRead]),
                  let stagingTex = makeTex(mtl.device, w: w, h: h, fmt: .r16Uint, usage: [.shaderRead]) else {
                return makeMetadataOnlyFallback(
                    refIdx: firstValidIdx,
                    refGyro: frames[firstValidIdx].gyroRadPerSec,
                    sharpness: 0.0
                )
            }
            var lutScratch: [UInt16] = []

            let qw = w / 2
            let qh = h / 2
            let greenSites = detectGreenSites(cfa: baseInfo.cfa)

            let rightShift = (lutToApply != nil) ? 0 : initialShift
            let pbScale = Float(1 << rightShift)
            let initBlackPB = SIMD4<Float>(
                Float(baseInfo.blackLevels[0]) * pbScale,
                Float(baseInfo.blackLevels[1]) * pbScale,
                Float(baseInfo.blackLevels[2]) * pbScale,
                Float(baseInfo.blackLevels[3]) * pbScale
            )
            let maxInitBlack = max(max(initBlackPB.x, initBlackPB.y), max(initBlackPB.z, initBlackPB.w))
            let initWhitePB = max(Float(baseInfo.whiteLevel) * pbScale, maxInitBlack + 256.0)
            let initSpanPB = max(initWhitePB - maxInitBlack, 256.0)

            // Step 1: Streaming Sharpest-Frame Reference Selection over first min(3, validIndices.count) frames
            // using ONE reused staging texture (`stagingTex`) and ONE reused tile score buffer.
            let activeCrop = metadata.cropFactor > 1.01 ? max(1.0, metadata.cropFactor) : 1.0
            let framedQW = Double(qw) / activeCrop
            let framedQH = Double(qh) / activeCrop
            let cropOriginQX = 0.5 * (Double(qw) - framedQW)
            let cropOriginQY = 0.5 * (Double(qh) - framedQH)
            let roiX0 = max(1, min(qw - 2, Int(floor(cropOriginQX + 0.15 * framedQW))))
            let roiX1 = max(roiX0 + 1, min(qw - 1, Int(ceil(cropOriginQX + 0.85 * framedQW))))
            let roiY0 = max(1, min(qh - 2, Int(floor(cropOriginQY + 0.15 * framedQH))))
            let roiY1 = max(roiY0 + 1, min(qh - 1, Int(ceil(cropOriginQY + 0.85 * framedQH))))
            let roiW = max(1, roiX1 - roiX0)
            let roiH = max(1, roiY1 - roiY0)
            let tgX = (roiW + 15) / 16
            let tgY = (roiH + 15) / 16
            let tilesPerFrame = max(1, tgX * tgY)

            let scoreBuf = mtl.device.makeBuffer(
                length: tilesPerFrame * MemoryLayout<SIMD2<Float>>.stride,
                options: .storageModeShared
            )

            var sharpParams = SharpnessParams(
                blackPB: initBlackPB,
                roiX0: UInt32(roiX0),
                roiY0: UInt32(roiY0),
                roiW: UInt32(roiW),
                roiH: UInt32(roiH),
                bayerW: UInt32(w),
                bayerH: UInt32(h),
                g0x: greenSites.g0x,
                g0y: greenSites.g0y,
                g1x: greenSites.g1x,
                g1y: greenSites.g1y,
                meanFloor: 0.02 * initSpanPB,
                satLimit: 0.98 * initSpanPB
            )

            func scoreTextureOnGPU(_ tex: MTLTexture, gyro: Double) -> Double {
                guard let scoreBuf, let cb = mtl.queue.makeCommandBuffer(),
                      let enc = cb.makeComputeCommandEncoder() else {
                    return 0.0
                }
                var sp = sharpParams
                enc.setComputePipelineState(mtl.psoSharpness)
                enc.setTexture(tex, index: 0)
                enc.setBuffer(scoreBuf, offset: 0, index: 0)
                enc.setBytes(&sp, length: MemoryLayout<SharpnessParams>.size, index: 1)
                enc.dispatchThreadgroups(
                    MTLSize(width: tgX, height: tgY, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
                )
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                guard cb.status == .completed, cb.error == nil else { return 0.0 }
                let ptr = scoreBuf.contents().bindMemory(to: SIMD2<Float>.self, capacity: tilesPerFrame)
                var sumE: Double = 0.0
                var sumC: Double = 0.0
                for t in 0..<tilesPerFrame {
                    let v = ptr[t]
                    sumE += Double(v.x)
                    sumC += Double(v.y)
                }
                let energy = (sumC > 0.0) ? (sumE / sumC) : 0.0
                return energy / (1.0 + 4.5 * max(0.0, gyro))
            }

            let candidateCount = min(3, validIndices.count)
            var cachedScores: [Int: Double] = [:]
            cachedScores.reserveCapacity(candidateCount)
            var refOrigIdx = firstValidIdx
            var bestScore: Double = -1.0

            for c in 0..<candidateCount {
                let idx = validIndices[c]
                guard uploadBayerU16Into(
                    stagingTex,
                    pixelBuffer: frames[idx].pixelBuffer,
                    w: w,
                    h: h,
                    linearizationTable: lutToApply,
                    scratchBuffer: &lutScratch
                ) else { continue }
                let score = scoreTextureOnGPU(stagingTex, gyro: frames[idx].gyroRadPerSec)
                cachedScores[idx] = score
                if score > bestScore {
                    bestScore = score
                    refOrigIdx = idx
                }
            }
            if bestScore < 0.0 { bestScore = 0.0 }

            guard uploadBayerU16Into(
                refTex,
                pixelBuffer: frames[refOrigIdx].pixelBuffer,
                w: w,
                h: h,
                linearizationTable: lutToApply,
                scratchBuffer: &lutScratch
            ) else {
                return makeMetadataOnlyFallback(
                    refIdx: refOrigIdx,
                    refGyro: max(0.0, frames[refOrigIdx].gyroRadPerSec),
                    sharpness: bestScore
                )
            }

            let bestGyro = max(0.0, frames[refOrigIdx].gyroRadPerSec)

            // Choose winning reference frame's DNG container (clean fallback if nil)
            let refDNG = frames[refOrigIdx].dngData ?? fallbackDNG
            let info = inspectDNG(refDNG) ?? baseInfo
            let refGreenSites = detectGreenSites(cfa: info.cfa)

            // Recompute exact bit-shift and per-CFA-channel black/white for the winning reference frame
            let refRightShift: Int
            if lutToApply != nil {
                refRightShift = 0
            } else if refOrigIdx == firstValidIdx {
                refRightShift = initialShift
            } else {
                refRightShift = detectBitShift(
                    pixelBuffer: frames[refOrigIdx].pixelBuffer,
                    w: w,
                    h: h,
                    blackLevel: info.blackLevel,
                    whiteLevel: info.whiteLevel
                )
            }
            let refPBScale = Float(1 << refRightShift)
            let blackPB = SIMD4<Float>(
                Float(info.blackLevels[0]) * refPBScale,
                Float(info.blackLevels[1]) * refPBScale,
                Float(info.blackLevels[2]) * refPBScale,
                Float(info.blackLevels[3]) * refPBScale
            )
            let maxBlackPB = max(max(blackPB.x, blackPB.y), max(blackPB.z, blackPB.w))
            let whitePB = max(Float(info.whiteLevel) * refPBScale, maxBlackPB + 256.0)
            let invSpanPB = SIMD4<Float>(
                1.0 / max(whitePB - blackPB.x, 1.0),
                1.0 / max(whitePB - blackPB.y, 1.0),
                1.0 / max(whitePB - blackPB.z, 1.0),
                1.0 / max(whitePB - blackPB.w, 1.0)
            )
            sharpParams.blackPB = blackPB
            sharpParams.g0x = refGreenSites.g0x
            sharpParams.g0y = refGreenSites.g0y
            sharpParams.g1x = refGreenSites.g1x
            sharpParams.g1y = refGreenSites.g1y

            let (scoreCutoff, gyroCutoff) = Self.outlierCutoffs(
                effectiveFocalMM: metadata.effectiveFocalMM,
                bestScore: bestScore,
                bestGyro: bestGyro
            )

            // Allocate GPU-private linear accumulators (signed Float32), merged linear F32 handoff texture,
            // and small atomic stats buffer.
            guard let accumSum        = makeTex(mtl.device, w: w, h: h, fmt: .r32Float, usage: [.shaderRead, .shaderWrite], storageMode: .private),
                  let accumW          = makeTex(mtl.device, w: w, h: h, fmt: .r32Float, usage: [.shaderRead, .shaderWrite], storageMode: .private),
                  let mergedLinearTex = makeTex(mtl.device, w: w, h: h, fmt: .r32Float, usage: [.shaderRead, .shaderWrite], storageMode: .shared),
                  let statsBuf        = mtl.device.makeBuffer(length: parityStatsByteLength, options: .storageModeShared) else {
                return makeMetadataOnlyFallback(refIdx: refOrigIdx, refGyro: bestGyro, sharpness: bestScore)
            }
            memset(statsBuf.contents(), 0, parityStatsByteLength)

            let w1 = max(16, qw / 2), h1 = max(16, qh / 2)
            let w2 = max(16, w1 / 2), h2 = max(16, h1 / 2)
            let w3 = max(16, w2 / 2), h3 = max(16, h2 / 2)

            let tX3 = max(1, (w3 + 15) / 16), tY3 = max(1, (h3 + 15) / 16)
            let tX2 = max(1, (w2 + 15) / 16), tY2 = max(1, (h2 + 15) / 16)
            let tX1 = max(1, (w1 + 15) / 16), tY1 = max(1, (h1 + 15) / 16)
            let tX0 = max(1, (qw + 15) / 16), tY0 = max(1, (qh + 15) / 16)

            let hasAltCandidates = validIndices.count > 1
            var refQ0: MTLTexture?, refQ1: MTLTexture?, refQ2: MTLTexture?, refQ3: MTLTexture?
            var altQ0: MTLTexture?, altQ1: MTLTexture?, altQ2: MTLTexture?, altQ3: MTLTexture?
            var shift3: MTLTexture?, shift2: MTLTexture?, shift1: MTLTexture?, shift0Raw: MTLTexture?, shift0Smooth: MTLTexture?
            if hasAltCandidates {
                guard let r0  = makeTex(mtl.device, w: qw,  h: qh,  fmt: .r16Float,  usage: [.shaderRead, .shaderWrite], storageMode: .private),
                      let r1  = makeTex(mtl.device, w: w1,  h: h1,  fmt: .r16Float,  usage: [.shaderRead, .shaderWrite], storageMode: .private),
                      let r2  = makeTex(mtl.device, w: w2,  h: h2,  fmt: .r16Float,  usage: [.shaderRead, .shaderWrite], storageMode: .private),
                      let r3  = makeTex(mtl.device, w: w3,  h: h3,  fmt: .r16Float,  usage: [.shaderRead, .shaderWrite], storageMode: .private),
                      let a0  = makeTex(mtl.device, w: qw,  h: qh,  fmt: .r16Float,  usage: [.shaderRead, .shaderWrite], storageMode: .private),
                      let a1  = makeTex(mtl.device, w: w1,  h: h1,  fmt: .r16Float,  usage: [.shaderRead, .shaderWrite], storageMode: .private),
                      let a2  = makeTex(mtl.device, w: w2,  h: h2,  fmt: .r16Float,  usage: [.shaderRead, .shaderWrite], storageMode: .private),
                      let a3  = makeTex(mtl.device, w: w3,  h: h3,  fmt: .r16Float,  usage: [.shaderRead, .shaderWrite], storageMode: .private),
                      let s3  = makeTex(mtl.device, w: tX3, h: tY3, fmt: .rg16Sint,  usage: [.shaderRead, .shaderWrite], storageMode: .private),
                      let s2  = makeTex(mtl.device, w: tX2, h: tY2, fmt: .rg16Sint,  usage: [.shaderRead, .shaderWrite], storageMode: .private),
                      let s1  = makeTex(mtl.device, w: tX1, h: tY1, fmt: .rg16Sint,  usage: [.shaderRead, .shaderWrite], storageMode: .private),
                      let s0r = makeTex(mtl.device, w: tX0, h: tY0, fmt: .rg32Float, usage: [.shaderRead, .shaderWrite], storageMode: .private),
                      let s0s = makeTex(mtl.device, w: tX0, h: tY0, fmt: .rg32Float, usage: [.shaderRead, .shaderWrite], storageMode: .private) else {
                    return makeMetadataOnlyFallback(refIdx: refOrigIdx, refGyro: bestGyro, sharpness: bestScore)
                }
                refQ0 = r0; refQ1 = r1; refQ2 = r2; refQ3 = r3
                altQ0 = a0; altQ1 = a1; altQ2 = a2; altQ3 = a3
                shift3 = s3; shift2 = s2; shift1 = s1; shift0Raw = s0r; shift0Smooth = s0s
            }

            var qp = QuadParams(
                blackPB: blackPB,
                invSpanPB: invSpanPB,
                quadW: UInt32(qw),
                quadH: UInt32(qh),
                g0x: refGreenSites.g0x,
                g0y: refGreenSites.g0y,
                g1x: refGreenSites.g1x,
                g1y: refGreenSites.g1y
            )

            // Stage 1 (cbRef): Initialize signed unclamped Float32 accumulators + build 4-level reference pyramid
            guard let cbRef = mtl.queue.makeCommandBuffer() else {
                return makeMetadataOnlyFallback(refIdx: refOrigIdx, refGyro: bestGyro, sharpness: bestScore)
            }
            var initP = AccumInitParams(
                blackPB: blackPB,
                invSpanPB: invSpanPB,
                bayerW: UInt32(w),
                bayerH: UInt32(h)
            )
            dispatch(cbRef, mtl.psoAccumInit, w: w, h: h) { enc in
                enc.setTexture(refTex, index: 0)
                enc.setTexture(accumSum, index: 1)
                enc.setTexture(accumW, index: 2)
                enc.setBytes(&initP, length: MemoryLayout<AccumInitParams>.size, index: 0)
            }
            if let r0 = refQ0, let r1 = refQ1, let r2 = refQ2, let r3 = refQ3 {
                dispatch(cbRef, mtl.psoQuadGreenLuma, w: qw, h: qh) { enc in
                    enc.setTexture(refTex, index: 0)
                    enc.setTexture(r0, index: 1)
                    enc.setBytes(&qp, length: MemoryLayout<QuadParams>.size, index: 0)
                }
                dispatch(cbRef, mtl.psoDown2x, w: w1, h: h1) { enc in
                    enc.setTexture(r0, index: 0)
                    enc.setTexture(r1, index: 1)
                }
                dispatch(cbRef, mtl.psoDown2x, w: w2, h: h2) { enc in
                    enc.setTexture(r1, index: 0)
                    enc.setTexture(r2, index: 1)
                }
                dispatch(cbRef, mtl.psoDown2x, w: w3, h: h3) { enc in
                    enc.setTexture(r2, index: 0)
                    enc.setTexture(r3, index: 1)
                }
            }
            cbRef.commit()
            cbRef.waitUntilCompleted()
            guard cbRef.status == .completed, cbRef.error == nil else {
                log.error("BayerBurst GPU cbRef failed (\(cbRef.error?.localizedDescription ?? "status=\(cbRef.status.rawValue)", privacy: .public)); returning metadata fallback")
                return makeMetadataOnlyFallback(refIdx: refOrigIdx, refGyro: bestGyro, sharpness: bestScore)
            }

            // Stage 2: Streaming Per-Alt-Frame Rejection, Coarse-to-Fine Alignment, Shift Smoothing &
            // HDR+ Joint-Quad DCT Wiener Merge in ONE batched MTLCommandBuffer per frame (zero usleep stalls!).
            var framesMerged = 1
            var framesRejected = totalCaptured - validIndices.count

            if hasAltCandidates,
               let r0 = refQ0, let r1 = refQ1, let r2 = refQ2, let r3 = refQ3,
               let a0 = altQ0, let a1 = altQ1, let a2 = altQ2, let a3 = altQ3,
               let s3 = shift3, let s2 = shift2, let s1 = shift1,
               let s0Raw = shift0Raw, let s0Smooth = shift0Smooth {
                let effectiveISO: Float? = {
                    if let mISO = metadata.iso, mISO > 0 { return mISO }
                    if frames[refOrigIdx].iso > 0 { return frames[refOrigIdx].iso }
                    return frames.first(where: { $0.iso > 0 })?.iso
                }()
                let (noiseAlpha, noiseBeta) = resolveLinearNoiseModel(
                    noiseProfile: info.noiseProfile,
                    cfa: info.cfa,
                    iso: effectiveISO
                )

                let s2X: Int32 = (w2 > w3) ? 2 : 1
                let s2Y: Int32 = (h2 > h3) ? 2 : 1
                let s1X: Int32 = (w1 > w2) ? 2 : 1
                let s1Y: Int32 = (h1 > h2) ? 2 : 1
                let s0X: Int32 = (qw > w1) ? 2 : 1
                let s0Y: Int32 = (qh > h1) ? 2 : 1

                let hannPasses: [(Int32, Int32)] = [(0, 0), (-2, 0), (0, -2), (-2, -2)]

                for idx in validIndices where idx != refOrigIdx {
                    let g = max(0.0, frames[idx].gyroRadPerSec)
                    if g > gyroCutoff {
                        framesRejected += 1
                        continue
                    }

                    guard uploadBayerU16Into(
                        stagingTex,
                        pixelBuffer: frames[idx].pixelBuffer,
                        w: w,
                        h: h,
                        linearizationTable: lutToApply,
                        scratchBuffer: &lutScratch
                    ) else {
                        framesRejected += 1
                        continue
                    }

                    let score = cachedScores[idx] ?? scoreTextureOnGPU(stagingTex, gyro: g)
                    if bestScore > 1e-6 && score < scoreCutoff {
                        framesRejected += 1
                        continue
                    }

                    guard let cbFrame = mtl.queue.makeCommandBuffer() else {
                        return makeMetadataOnlyFallback(refIdx: refOrigIdx, refGyro: bestGyro, sharpness: bestScore)
                    }

                    // 2a: 4-level alt green pyramid + coarse-to-fine Q3->Q2->Q1->Q0 saturation-masked alignment
                    dispatch(cbFrame, mtl.psoQuadGreenLuma, w: qw, h: qh) { enc in
                        enc.setTexture(stagingTex, index: 0)
                        enc.setTexture(a0, index: 1)
                        enc.setBytes(&qp, length: MemoryLayout<QuadParams>.size, index: 0)
                    }
                    dispatch(cbFrame, mtl.psoDown2x, w: w1, h: h1) { enc in
                        enc.setTexture(a0, index: 0)
                        enc.setTexture(a1, index: 1)
                    }
                    dispatch(cbFrame, mtl.psoDown2x, w: w2, h: h2) { enc in
                        enc.setTexture(a1, index: 0)
                        enc.setTexture(a2, index: 1)
                    }
                    dispatch(cbFrame, mtl.psoDown2x, w: w3, h: h3) { enc in
                        enc.setTexture(a2, index: 0)
                        enc.setTexture(a3, index: 1)
                    }

                    var ap3 = AlignParams(
                        width: UInt32(w3), height: UInt32(h3),
                        tilesX: UInt32(tX3), tilesY: UInt32(tY3),
                        hasPrev: 0, prevTilesX: 1, prevTilesY: 1,
                        scaleX: 1, scaleY: 1, step: 1
                    )
                    dispatch(cbFrame, mtl.psoAlignCoarse, w: tX3, h: tY3) { enc in
                        enc.setTexture(r3, index: 0)
                        enc.setTexture(a3, index: 1)
                        enc.setTexture(s2, index: 2)
                        enc.setTexture(s3, index: 3)
                        enc.setBytes(&ap3, length: MemoryLayout<AlignParams>.size, index: 0)
                    }

                    var ap2 = AlignParams(
                        width: UInt32(w2), height: UInt32(h2),
                        tilesX: UInt32(tX2), tilesY: UInt32(tY2),
                        hasPrev: 1, prevTilesX: UInt32(tX3), prevTilesY: UInt32(tY3),
                        scaleX: s2X, scaleY: s2Y, step: 2
                    )
                    dispatch(cbFrame, mtl.psoAlignCoarse, w: tX2, h: tY2) { enc in
                        enc.setTexture(r2, index: 0)
                        enc.setTexture(a2, index: 1)
                        enc.setTexture(s3, index: 2)
                        enc.setTexture(s2, index: 3)
                        enc.setBytes(&ap2, length: MemoryLayout<AlignParams>.size, index: 0)
                    }

                    var ap1 = AlignParams(
                        width: UInt32(w1), height: UInt32(h1),
                        tilesX: UInt32(tX1), tilesY: UInt32(tY1),
                        hasPrev: 1, prevTilesX: UInt32(tX2), prevTilesY: UInt32(tY2),
                        scaleX: s1X, scaleY: s1Y, step: 2
                    )
                    dispatch(cbFrame, mtl.psoAlignCoarse, w: tX1, h: tY1) { enc in
                        enc.setTexture(r1, index: 0)
                        enc.setTexture(a1, index: 1)
                        enc.setTexture(s2, index: 2)
                        enc.setTexture(s1, index: 3)
                        enc.setBytes(&ap1, length: MemoryLayout<AlignParams>.size, index: 0)
                    }

                    var ap0 = AlignParams(
                        width: UInt32(qw), height: UInt32(qh),
                        tilesX: UInt32(tX0), tilesY: UInt32(tY0),
                        hasPrev: 1, prevTilesX: UInt32(tX1), prevTilesY: UInt32(tY1),
                        scaleX: s0X, scaleY: s0Y, step: 2
                    )
                    dispatch(cbFrame, mtl.psoAlignFineSubpixel, w: tX0, h: tY0) { enc in
                        enc.setTexture(r0, index: 0)
                        enc.setTexture(a0, index: 1)
                        enc.setTexture(s1, index: 2)
                        enc.setTexture(s0Raw, index: 3)
                        enc.setBytes(&ap0, length: MemoryLayout<AlignParams>.size, index: 0)
                    }

                    // 2b: 3x3 median outlier clamp on tile shift field
                    dispatch(cbFrame, mtl.psoSmoothTileShifts, w: tX0, h: tY0) { enc in
                        enc.setTexture(s0Raw, index: 0)
                        enc.setTexture(s0Smooth, index: 1)
                    }

                    // 2c: 4-pass 50% overlapping Hann + Joint-Quad 4-Channel 2D DCT Wiener & Saturation Guard Merge
                    for (ox, oy) in hannPasses {
                        let bX = (ox == 0) ? ((qw + 3) / 4) : ((qw + 5) / 4)
                        let bY = (oy == 0) ? ((qh + 3) / 4) : ((qh + 5) / 4)
                        var mp = DCTMergeParams(
                            blackPB: blackPB,
                            invSpanPB: invSpanPB,
                            noiseAlpha: noiseAlpha,
                            noiseBeta: noiseBeta,
                            quadW: UInt32(qw),
                            quadH: UInt32(qh),
                            tilesX: UInt32(tX0),
                            tilesY: UInt32(tY0),
                            blocksX: UInt32(bX),
                            blocksY: UInt32(bY),
                            offsetX: ox,
                            offsetY: oy
                        )
                        dispatch(cbFrame, mtl.psoMergeJointQuadDCT4x4, w: bX, h: bY) { enc in
                            enc.setTexture(refTex, index: 0)
                            enc.setTexture(stagingTex, index: 1)
                            enc.setTexture(s0Smooth, index: 2)
                            enc.setTexture(accumSum, index: 3)
                            enc.setTexture(accumW, index: 4)
                            enc.setBytes(&mp, length: MemoryLayout<DCTMergeParams>.size, index: 0)
                        }
                    }

                    cbFrame.commit()
                    cbFrame.waitUntilCompleted()
                    guard cbFrame.status == .completed, cbFrame.error == nil else {
                        log.error("BayerBurst GPU cbFrame failed (\(cbFrame.error?.localizedDescription ?? "status=\(cbFrame.status.rawValue)", privacy: .public)); returning metadata fallback")
                        return makeMetadataOnlyFallback(refIdx: refOrigIdx, refGyro: bestGyro, sharpness: bestScore)
                    }
                    framesMerged += 1
                }
            }

            // Stage 3 (cbFinalF32): Divide signed Float32 linear accumulators into mergedLinearTex (.r32Float)
            guard let cbFinalF32 = mtl.queue.makeCommandBuffer() else {
                return makeMetadataOnlyFallback(refIdx: refOrigIdx, refGyro: bestGyro, sharpness: bestScore)
            }
            var dims = SIMD2<UInt32>(UInt32(w), UInt32(h))
            dispatch(cbFinalF32, mtl.psoFinalizeLinearF32, w: w, h: h) { enc in
                enc.setTexture(accumSum, index: 0)
                enc.setTexture(accumW, index: 1)
                enc.setTexture(mergedLinearTex, index: 2)
                enc.setBuffer(statsBuf, offset: 0, index: 0)
                enc.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 1)
            }
            cbFinalF32.commit()
            cbFinalF32.waitUntilCompleted()
            guard cbFinalF32.status == .completed, cbFinalF32.error == nil else {
                log.error("BayerBurst GPU cbFinalF32 failed (\(cbFinalF32.error?.localizedDescription ?? "status=\(cbFinalF32.status.rawValue)", privacy: .public)); returning metadata fallback")
                return makeMetadataOnlyFallback(refIdx: refOrigIdx, refGyro: bestGyro, sharpness: bestScore)
            }

            let f32BadCount = Int(statsBuf.contents().bindMemory(to: UInt32.self, capacity: parityStatsUInt32Count)[9])
            let targetBaselineEV = effectiveBaselineExposureEV(
                factoryEV: info.factoryBaselineExposureEV,
                deltaCompensationEV: deltaBaselineEV,
                metadata: metadata
            )

            // Release alignment pyramids immediately before LinearDNGEncoder allocates demosaic/shading/dewarp buffers
            refQ0 = nil; refQ1 = nil; refQ2 = nil; refQ3 = nil
            altQ0 = nil; altQ1 = nil; altQ2 = nil; altQ3 = nil
            shift3 = nil; shift2 = nil; shift1 = nil; shift0Raw = nil; shift0Smooth = nil

            // Stage 4 (Primary v3 Path): Encode baked Linear16 DNG via LinearDNGEncoder
            if f32BadCount == 0,
               let encoded = LinearDNGEncoder.encodeLinear16DNG(
                device: mtl.device,
                commandQueue: mtl.queue,
                mergedLinearBayerTexture: mergedLinearTex,
                referenceDNG: refDNG,
                rawInfo: info,
                cropFactor: metadata.cropFactor,
                effectiveFocalMM: metadata.effectiveFocalMM,
                targetBaselineExposureEV: targetBaselineEV,
                wbGains: metadata.wbGains,
                calibration: makeCalibrationInput(from: metadata),
                framesCaptured: totalCaptured,
                framesMerged: framesMerged,
                framesRejected: framesRejected,
                referenceIndex: refOrigIdx,
                referenceGyroRadPerSec: bestGyro,
                highlightBiasEV: metadata.highlightBiasEV,
                exposureBiasEV: metadata.highlightBiasEV,
                lensTag: metadata.lensTag
               ) {
                let ms = (ProcessInfo.processInfo.systemUptime - start) * 1000.0
                log.info("BayerBurstV3 Linear16 merged \(framesMerged)/\(totalCaptured) frames (rej=\(framesRejected), ref=\(refOrigIdx), gyro=\(String(format: "%.3f", bestGyro)), sharp=\(String(format: "%.3f", bestScore)), bl=\(String(format: "%+.2f", encoded.finalBaselineExposureEV))EV, baked=\(String(format: "%+.2f", encoded.bakedGainEV))EV, gainMap=\(encoded.gainMapApplied), dewarp=\(encoded.dewarpSource, privacy: .public)) \(encoded.outputWidth)x\(encoded.outputHeight) in \(String(format: "%.0f", ms)) ms (\(encoded.dngData.count / 1_000_000) MB)")
                return MergeResult(
                    dngData: encoded.dngData,
                    framesCaptured: totalCaptured,
                    framesMerged: framesMerged,
                    referenceIndex: refOrigIdx,
                    referenceGyroRadPerSec: bestGyro,
                    referenceSharpness: bestScore,
                    baselineExposureEV: encoded.finalBaselineExposureEV,
                    elapsedMs: ms,
                    softwareTag: encoded.softwareTag,
                    imageDescription: encoded.imageDescription,
                    outputFormat: "Linear16",
                    gainMapApplied: encoded.gainMapApplied,
                    shadingMinGain: encoded.shadingMinGain,
                    shadingMaxGain: encoded.shadingMaxGain,
                    dewarpApplied: encoded.dewarpApplied,
                    dewarpSource: encoded.dewarpSource,
                    framesRejected: framesRejected,
                    blackLevel: encoded.blackLevel,
                    bakedGainEV: encoded.bakedGainEV,
                    outputWidth: encoded.outputWidth,
                    outputHeight: encoded.outputHeight
                )
            }

            if f32BadCount > 0 {
                log.error("BayerBurstV3 Float32 finalize saw \(f32BadCount) bad pixels; falling back to untouched reference DNG")
                return makeMetadataOnlyFallback(refIdx: refOrigIdx, refGyro: bestGyro, sharpness: bestScore)
            }

            // Fallback Path: Native Bayer CFA 16-bit DNG if LinearDNGEncoder returns nil
            let outputScale = 1
            let outBlackD = info.blackLevels
            let outWhiteI = min(65535, info.whiteLevel)
            let outBlackF = SIMD4<Float>(Float(outBlackD[0]), Float(outBlackD[1]), Float(outBlackD[2]), Float(outBlackD[3]))
            let outWhiteF = Float(outWhiteI)
            let outSpanF = SIMD4<Float>(
                max(outWhiteF - outBlackF.x, 1.0),
                max(outWhiteF - outBlackF.y, 1.0),
                max(outWhiteF - outBlackF.z, 1.0),
                max(outWhiteF - outBlackF.w, 1.0)
            )
            let pixelByteCount = w * h * MemoryLayout<UInt16>.stride
            guard let outPixelBuf = mtl.device.makeBuffer(length: pixelByteCount, options: .storageModeShared),
                  let cbFinal = mtl.queue.makeCommandBuffer() else {
                return makeMetadataOnlyFallback(refIdx: refOrigIdx, refGyro: bestGyro, sharpness: bestScore)
            }
            memset(statsBuf.contents(), 0, parityStatsByteLength)

            let outputBigEndian: UInt32 = info.isBigEndian ? 1 : 0
            var finP = FinalizeParams(
                outBlack: outBlackF,
                outSpan: outSpanF,
                bayerW: UInt32(w),
                bayerH: UInt32(h),
                outWhite: outWhiteF,
                outputBigEndian: outputBigEndian
            )
            dispatch(cbFinal, mtl.psoFinalize, w: w, h: h) { enc in
                enc.setTexture(accumSum, index: 0)
                enc.setTexture(accumW, index: 1)
                enc.setBuffer(outPixelBuf, offset: 0, index: 0)
                enc.setBuffer(statsBuf, offset: 0, index: 1)
                enc.setBytes(&finP, length: MemoryLayout<FinalizeParams>.size, index: 2)
            }

            let paritySpec = makeParityParams(
                width: w,
                height: h,
                refBlack: blackPB,
                refInvSpan: invSpanPB,
                outBlack: outBlackF,
                outSpan: outSpanF,
                outWhite: UInt32(outWhiteI),
                mergedBigEndian: info.isBigEndian,
                cropFactor: metadata.cropFactor
            )
            var parityParams = paritySpec.params
            if let enc = cbFinal.makeComputeCommandEncoder() {
                enc.setComputePipelineState(mtl.psoParityStats)
                enc.setTexture(refTex, index: 0)
                enc.setBuffer(outPixelBuf, offset: 0, index: 0)
                enc.setBuffer(statsBuf, offset: 0, index: 1)
                enc.setBytes(&parityParams, length: MemoryLayout<ParityParams>.size, index: 2)
                enc.dispatchThreadgroups(
                    MTLSize(width: paritySpec.tgX, height: paritySpec.tgY, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
                )
                enc.endEncoding()
            }

            cbFinal.commit()
            cbFinal.waitUntilCompleted()

            guard cbFinal.status == .completed, cbFinal.error == nil else {
                log.error("BayerBurst GPU cbFinal fallback failed (\(cbFinal.error?.localizedDescription ?? "status=\(cbFinal.status.rawValue)", privacy: .public)); returning metadata fallback")
                return makeMetadataOnlyFallback(refIdx: refOrigIdx, refGyro: bestGyro, sharpness: bestScore)
            }

            let parityEvalStart = ProcessInfo.processInfo.systemUptime
            let parity = evaluateParityStatsBuffer(
                statsBuf: statsBuf,
                cfa: info.cfa,
                sumScale: parityParams.sumScale,
                elapsedMs: (ProcessInfo.processInfo.systemUptime - parityEvalStart) * 1000.0
            )
            if !parity.passed {
                log.error("BayerBurstV3 BayerCFA fallback parity FAILED; returning untouched reference DNG: \(parity.summary, privacy: .public)")
                return makeMetadataOnlyFallback(refIdx: refOrigIdx, refGyro: bestGyro, sharpness: bestScore)
            }

            let desc = formatDescription(merged: framesMerged, refIdx: refOrigIdx, refGyro: bestGyro, finalBaselineEV: targetBaselineEV)
            let rawPixelBytes = UnsafeRawBufferPointer(start: outPixelBuf.contents(), count: pixelByteCount)
            guard let patched = patchDNGV2(
                referenceDNG: refDNG,
                mergedPixelBytes: rawPixelBytes,
                width: w,
                height: h,
                outputScale: outputScale,
                scaledBlackLevels: outBlackD,
                scaledWhiteLevel: outWhiteI,
                metadata: metadata,
                clampedBaselineEV: deltaBaselineEV,
                imageDescription: desc,
                framesMerged: framesMerged
            ) else {
                log.error("BayerBurst patchDNGV2 fallback failed; returning metadata fallback")
                return makeMetadataOnlyFallback(refIdx: refOrigIdx, refGyro: bestGyro, sharpness: bestScore)
            }

            let sanity = verifyBinaryDNGSanity(patched, expectedWidth: w, expectedHeight: h)
            if !sanity.passed {
                log.error("BayerBurstV3 BayerCFA fallback sanity FAILED; returning untouched reference DNG: \(sanity.summary, privacy: .public)")
                return makeMetadataOnlyFallback(refIdx: refOrigIdx, refGyro: bestGyro, sharpness: bestScore)
            }

            let ms = (ProcessInfo.processInfo.systemUptime - start) * 1000.0
            log.info("BayerBurstV3 BayerCFA fallback merged \(framesMerged)/\(totalCaptured) frames (rej=\(framesRejected), ref=\(refOrigIdx), gyro=\(String(format: "%.3f", bestGyro)), sharp=\(String(format: "%.3f", bestScore))) \(w)x\(h) in \(String(format: "%.0f", ms)) ms")
            return MergeResult(
                dngData: patched,
                framesCaptured: totalCaptured,
                framesMerged: framesMerged,
                referenceIndex: refOrigIdx,
                referenceGyroRadPerSec: bestGyro,
                referenceSharpness: bestScore,
                baselineExposureEV: targetBaselineEV,
                elapsedMs: ms,
                softwareTag: softwareTagValue,
                imageDescription: desc,
                outputFormat: "BayerCFA",
                framesRejected: framesRejected,
                blackLevel: Double(info.blackLevel),
                outputWidth: w,
                outputHeight: h
            )
        }
    }

    // MARK: - < 1ms Metal GPU 4-Channel Bayer Parity Guardrail & < 0.1ms Binary TIFF Sanity Check

    private static func makeParityParams(
        width: Int,
        height: Int,
        refBlack: SIMD4<Float>,
        refInvSpan: SIMD4<Float>,
        outBlack: SIMD4<Float>,
        outSpan: SIMD4<Float>,
        outWhite: UInt32,
        mergedBigEndian: Bool,
        cropFactor: Double
    ) -> (params: ParityParams, tgX: Int, tgY: Int) {
        let qw = max(1, width / 2)
        let qh = max(1, height / 2)
        let activeCrop = cropFactor > 1.01 ? max(1.0, cropFactor) : 1.0
        let roiQW = max(1, min(qw, Int(floor(Double(qw) / activeCrop))))
        let roiQH = max(1, min(qh, Int(floor(Double(qh) / activeCrop))))
        let roiQX0 = max(0, (qw - roiQW) / 2)
        let roiQY0 = max(0, (qh - roiQH) / 2)
        let roiQuads = max(1, roiQW * roiQH)
        // Pick largest power-safe fixed-point scale keeping max sum <= 3.0e9 (< UInt32.max = 4.29e9) at any resolution.
        let sumScale = Float(min(65536.0, max(64.0, floor(3_000_000_000.0 / Double(roiQuads)))))
        let outInvSpan = SIMD4<Float>(
            1.0 / max(outSpan.x, 1.0),
            1.0 / max(outSpan.y, 1.0),
            1.0 / max(outSpan.z, 1.0),
            1.0 / max(outSpan.w, 1.0)
        )
        let params = ParityParams(
            refBlack: refBlack,
            refInvSpan: refInvSpan,
            outBlack: outBlack,
            outInvSpan: outInvSpan,
            roiQX0: UInt32(roiQX0),
            roiQY0: UInt32(roiQY0),
            roiQW: UInt32(roiQW),
            roiQH: UInt32(roiQH),
            bayerW: UInt32(width),
            bayerH: UInt32(height),
            outWhite: outWhite,
            mergedBigEndian: mergedBigEndian ? 1 : 0,
            sumScale: sumScale
        )
        let tgX = (roiQW + 15) / 16
        let tgY = (roiQH + 15) / 16
        return (params, tgX, tgY)
    }

    private static func evaluateParityStatsBuffer(
        statsBuf: MTLBuffer,
        cfa: [UInt8],
        sumScale: Float,
        elapsedMs: Double,
        extraNanInfCount: Int = 0
    ) -> ParityCheckResult {
        let ptr = statsBuf.contents().bindMemory(to: UInt32.self, capacity: parityStatsUInt32Count)
        let quadCount = Int(ptr[8])
        let nanInfCount = Int(ptr[9]) + extraNanInfCount
        let denom = max(1.0, Double(quadCount) * Double(sumScale))

        // Map Bayer quad sites [00, 10, 01, 11] into canonical (R, Gr, Gb, B) order.
        let rIdx = cfa.firstIndex(of: 0) ?? 0
        let bIdx = cfa.firstIndex(of: 2) ?? 3
        let grIdx = rIdx ^ 1
        let gbIdx = bIdx ^ 1

        let mRaw = [
            Double(ptr[0]) / denom,
            Double(ptr[1]) / denom,
            Double(ptr[2]) / denom,
            Double(ptr[3]) / denom,
        ]
        let rRaw = [
            Double(ptr[4]) / denom,
            Double(ptr[5]) / denom,
            Double(ptr[6]) / denom,
            Double(ptr[7]) / denom,
        ]

        let mergedMeans = SIMD4<Double>(mRaw[rIdx], mRaw[grIdx], mRaw[gbIdx], mRaw[bIdx])
        let refMeans = SIMD4<Double>(rRaw[rIdx], rRaw[grIdx], rRaw[gbIdx], rRaw[bIdx])

        func percentile05(baseOffset: Int, total: Int) -> Double {
            guard total > 0 else { return 0.0 }
            let target = max(1, (total * 5) / 100)
            var cum = 0
            for b in 0..<256 {
                cum += Int(ptr[baseOffset + b])
                if cum >= target {
                    return Double(b) * 0.001
                }
            }
            return 0.255
        }

        let mergedP05 = percentile05(baseOffset: 10, total: quadCount)
        let refP05 = percentile05(baseOffset: 266, total: quadCount)
        let p05Lift = mergedP05 - refP05

        var reasons: [String] = []
        if nanInfCount > 0 {
            reasons.append("nanInf=\(nanInfCount)")
        }
        let chNames = ["R", "Gr", "Gb", "B"]
        for c in 0..<4 {
            let m = mergedMeans[c]
            let r = refMeans[c]
            if max(m, r) >= 2e-3 {
                let relDiff = abs(m - r) / max(r, 1e-4)
                if relDiff > 0.15 {
                    reasons.append("\(chNames[c])_dev=\(String(format: "%.1f%%", relDiff * 100.0))")
                }
            }
        }
        if p05Lift > 0.05 {
            reasons.append("p05Lift=\(String(format: "%.3f", p05Lift))")
        }

        let metrics = String(
            format: "M=(%.3f,%.3f,%.3f,%.3f) R=(%.3f,%.3f,%.3f,%.3f) p05=%.3f/%.3f bad=%d",
            mergedMeans.x, mergedMeans.y, mergedMeans.z, mergedMeans.w,
            refMeans.x, refMeans.y, refMeans.z, refMeans.w,
            mergedP05, refP05, nanInfCount
        )
        let passed = reasons.isEmpty
        let summary = passed ? "OK \(metrics)" : "FAIL[\(reasons.joined(separator: ","))] \(metrics)"
        return ParityCheckResult(
            passed: passed,
            mergedChannelMeans: mergedMeans,
            refChannelMeans: refMeans,
            mergedP05: mergedP05,
            refP05: refP05,
            nanInfCount: nanInfCount,
            elapsedMs: elapsedMs,
            summary: summary
        )
    }

    /// Standalone < 1ms GPU Bayer parity check operating directly on a wire-order shared `MTLBuffer`
    /// and a reference `.r16Uint` `MTLTexture` (callable from both iOS runtime and macOS unit tests).
    static func runGPUBayerParityCheck(
        mergedBuffer: MTLBuffer,
        mergedBigEndian: Bool,
        referenceTexture: MTLTexture,
        width: Int,
        height: Int,
        cfa: [UInt8] = [0, 1, 1, 2],
        refBlackLevels: [Double],
        refWhiteLevel: Double,
        outBlackLevels: [Double],
        outWhiteLevel: Double,
        cropFactor: Double = 1.0,
        initialNanInfCount: Int = 0
    ) -> ParityCheckResult? {
        guard let mtl = metalState,
              width >= 2, height >= 2, width % 2 == 0, height % 2 == 0,
              mergedBuffer.length >= width * height * MemoryLayout<UInt16>.stride,
              referenceTexture.width == width, referenceTexture.height == height,
              refBlackLevels.count >= 4, outBlackLevels.count >= 4,
              let statsBuf = mtl.device.makeBuffer(length: parityStatsByteLength, options: .storageModeShared),
              let cb = mtl.queue.makeCommandBuffer() else {
            return nil
        }
        memset(statsBuf.contents(), 0, parityStatsByteLength)

        let refBl = SIMD4<Float>(Float(refBlackLevels[0]), Float(refBlackLevels[1]), Float(refBlackLevels[2]), Float(refBlackLevels[3]))
        let refW = Float(refWhiteLevel)
        let refInvSpan = SIMD4<Float>(
            1.0 / max(refW - refBl.x, 1.0),
            1.0 / max(refW - refBl.y, 1.0),
            1.0 / max(refW - refBl.z, 1.0),
            1.0 / max(refW - refBl.w, 1.0)
        )
        let outBl = SIMD4<Float>(Float(outBlackLevels[0]), Float(outBlackLevels[1]), Float(outBlackLevels[2]), Float(outBlackLevels[3]))
        let outW = Float(outWhiteLevel)
        let outSpan = SIMD4<Float>(
            max(outW - outBl.x, 1.0),
            max(outW - outBl.y, 1.0),
            max(outW - outBl.z, 1.0),
            max(outW - outBl.w, 1.0)
        )
        let spec = makeParityParams(
            width: width,
            height: height,
            refBlack: refBl,
            refInvSpan: refInvSpan,
            outBlack: outBl,
            outSpan: outSpan,
            outWhite: UInt32(max(1, min(65535, Int(round(outWhiteLevel))))),
            mergedBigEndian: mergedBigEndian,
            cropFactor: cropFactor
        )
        var params = spec.params

        let start = ProcessInfo.processInfo.systemUptime
        guard let enc = cb.makeComputeCommandEncoder() else { return nil }
        enc.setComputePipelineState(mtl.psoParityStats)
        enc.setTexture(referenceTexture, index: 0)
        enc.setBuffer(mergedBuffer, offset: 0, index: 0)
        enc.setBuffer(statsBuf, offset: 0, index: 1)
        enc.setBytes(&params, length: MemoryLayout<ParityParams>.size, index: 2)
        enc.dispatchThreadgroups(
            MTLSize(width: spec.tgX, height: spec.tgY, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed, cb.error == nil else { return nil }
        let elapsedMs = (ProcessInfo.processInfo.systemUptime - start) * 1000.0
        return evaluateParityStatsBuffer(
            statsBuf: statsBuf,
            cfa: cfa,
            sumScale: params.sumScale,
            elapsedMs: elapsedMs,
            extraNanInfCount: initialNanInfCount
        )
    }

    /// Convenience overload running the production GPU parity kernel on two `.r16Uint` Bayer `MTLTexture`s.
    static func runGPUBayerParityCheck(
        mergedTexture: MTLTexture,
        referenceTexture: MTLTexture,
        cfa: [UInt8] = [0, 1, 1, 2],
        refBlackLevels: [Double],
        refWhiteLevel: Double,
        outBlackLevels: [Double],
        outWhiteLevel: Double,
        cropFactor: Double = 1.0
    ) -> ParityCheckResult? {
        guard let mtl = metalState else { return nil }
        let w = mergedTexture.width, h = mergedTexture.height
        let byteLen = w * h * MemoryLayout<UInt16>.stride
        guard byteLen > 0, let buf = mtl.device.makeBuffer(length: byteLen, options: .storageModeShared) else { return nil }
        mergedTexture.getBytes(buf.contents(), bytesPerRow: w * 2, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        return runGPUBayerParityCheck(
            mergedBuffer: buf,
            mergedBigEndian: false,
            referenceTexture: referenceTexture,
            width: w,
            height: h,
            cfa: cfa,
            refBlackLevels: refBlackLevels,
            refWhiteLevel: refWhiteLevel,
            outBlackLevels: outBlackLevels,
            outWhiteLevel: outWhiteLevel,
            cropFactor: cropFactor
        )
    }

    /// < 0.1ms binary TIFF/DNG container sanity check: verifies magic bytes, IFD0 bounds, Software tag,
    /// CFA PhotometricInterpretation (32803), exact Width/Length, StripOffsets/StripByteCounts within bounds,
    /// and non-zero pixel payload without invoking CIRAWFilter.
    static func verifyBinaryDNGSanity(
        _ dngData: Data,
        expectedWidth: Int,
        expectedHeight: Int
    ) -> (passed: Bool, summary: String) {
        guard dngData.count >= 16 else {
            return (false, "truncated header (\(dngData.count)B)")
        }
        let isBig: Bool
        if dngData[0] == 0x4D && dngData[1] == 0x4D { isBig = true }
        else if dngData[0] == 0x49 && dngData[1] == 0x49 { isBig = false }
        else { return (false, "invalid TIFF magic") }

        guard readU16(dngData, 2, isBig) == 42 else {
            return (false, "invalid TIFF version != 42")
        }
        let ifd0 = Int(readU32(dngData, 4, isBig))
        guard ifd0 >= 8, ifd0 + 2 <= dngData.count else {
            return (false, "IFD0 offset out of bounds (\(ifd0))")
        }
        let ifd0Count = Int(readU16(dngData, ifd0, isBig))
        guard ifd0Count > 0, ifd0 + 2 + ifd0Count * 12 + 4 <= dngData.count else {
            return (false, "IFD0 entry table out of bounds (count=\(ifd0Count))")
        }

        var hasSoftware = false
        var subIFDOffsets: [Int] = []
        for i in 0..<ifd0Count {
            let e = ifd0 + 2 + i * 12
            let tag = readU16(dngData, e, isBig)
            let cnt = Int(readU32(dngData, e + 4, isBig))
            if tag == 305 && cnt > 0 {
                if cnt <= 4 {
                    hasSoftware = true
                } else {
                    let sOff = Int(readU32(dngData, e + 8, isBig))
                    if sOff >= 8 && sOff + cnt <= dngData.count { hasSoftware = true }
                }
            } else if tag == 330 && cnt > 0 {
                if cnt == 1 {
                    subIFDOffsets.append(Int(readU32(dngData, e + 8, isBig)))
                } else {
                    let arrOff = Int(readU32(dngData, e + 8, isBig))
                    for k in 0..<cnt where arrOff + k * 4 + 4 <= dngData.count {
                        subIFDOffsets.append(Int(readU32(dngData, arrOff + k * 4, isBig)))
                    }
                }
            }
        }
        guard hasSoftware else {
            return (false, "missing Software tag in IFD0")
        }

        let expectedBytes = expectedWidth * expectedHeight * 2
        func validateRawIFD(_ off: Int) -> (matchedCFA: Bool, error: String?, stripOffset: Int, stripBytes: Int) {
            guard off >= 8, off + 2 <= dngData.count else { return (false, nil, 0, 0) }
            let cnt = Int(readU16(dngData, off, isBig))
            guard cnt > 0, off + 2 + cnt * 12 + 4 <= dngData.count else { return (false, nil, 0, 0) }
            var photometric = 0, w = 0, h = 0
            var stripOffset = -1, stripBytes = -1
            for i in 0..<cnt {
                let e = off + 2 + i * 12
                let tag = readU16(dngData, e, isBig)
                let typ = readU16(dngData, e + 2, isBig)
                let count = Int(readU32(dngData, e + 4, isBig))
                switch tag {
                case 256: w = Int(readScalar(dngData, e + 8, typ: typ, isBig: isBig))
                case 257: h = Int(readScalar(dngData, e + 8, typ: typ, isBig: isBig))
                case 262: photometric = Int(readScalar(dngData, e + 8, typ: typ, isBig: isBig))
                case 273:
                    if count == 1 { stripOffset = Int(readScalar(dngData, e + 8, typ: typ, isBig: isBig)) }
                case 279:
                    if count == 1 { stripBytes = Int(readScalar(dngData, e + 8, typ: typ, isBig: isBig)) }
                default: break
                }
            }
            guard photometric == 32803 else { return (false, nil, 0, 0) }
            if w != expectedWidth || h != expectedHeight {
                return (true, "dims mismatch \(w)x\(h) != \(expectedWidth)x\(expectedHeight)", 0, 0)
            }
            if stripBytes != expectedBytes {
                return (true, "StripByteCounts mismatch \(stripBytes) != \(expectedBytes)", 0, 0)
            }
            if stripOffset < 8 || stripOffset + stripBytes > dngData.count {
                return (true, "StripOffsets out of bounds (\(stripOffset)+\(stripBytes) > \(dngData.count))", 0, 0)
            }
            return (true, nil, stripOffset, stripBytes)
        }

        var matchedRaw: (stripOffset: Int, stripBytes: Int)? = nil
        for candidate in [ifd0] + subIFDOffsets {
            let res = validateRawIFD(candidate)
            if res.matchedCFA {
                if let err = res.error {
                    return (false, err)
                }
                matchedRaw = (res.stripOffset, res.stripBytes)
                break
            }
        }
        guard let rawStrip = matchedRaw else {
            return (false, "no CFA (32803) raw IFD found")
        }

        // Spot-check pixel payload at start, quarters, center (2x2), and end for non-zero words.
        let totalWords = expectedWidth * expectedHeight
        let centerWord = (expectedHeight / 2) * expectedWidth + (expectedWidth / 2)
        let sampleWords = [
            0,
            totalWords / 8,
            totalWords / 4,
            max(0, centerWord - expectedWidth),
            max(0, centerWord - 1),
            min(totalWords - 1, centerWord),
            min(totalWords - 1, centerWord + 1),
            min(totalWords - 1, centerWord + expectedWidth),
            (totalWords * 3) / 4,
            max(0, totalWords - 1),
        ]
        var anyNonZero = false
        for idx in sampleWords {
            let off = rawStrip.stripOffset + idx * 2
            if off + 2 <= dngData.count && readU16(dngData, off, isBig) != 0 {
                anyNonZero = true
                break
            }
        }
        guard anyNonZero else {
            return (false, "pixel strip spot-check all zeros")
        }
        return (true, "OK(\(isBig ? "MM" : "II"),\(expectedWidth)x\(expectedHeight),strip@\(rawStrip.stripOffset))")
    }

    private static func detectGreenSites(cfa: [UInt8]) -> (g0x: UInt32, g0y: UInt32, g1x: UInt32, g1y: UInt32) {
        // cfa layout: [00, 10, 01, 11], where 0=R, 1=G, 2=B
        if cfa.count >= 4 && cfa[0] == 1 && cfa[3] == 1 {
            // GRBG or GBRG
            return (0, 0, 1, 1)
        }
        // RGGB or BGGR (default)
        return (1, 0, 0, 1)
    }

    /// Resolves per-CFA-channel linear [0, 1] noise model `var(lin) = alpha * max(0, lin) + beta`
    /// from DNG `NoiseProfile` (51041) when present, otherwise ISO-calibrated `NoiseModel`.
    private static func resolveLinearNoiseModel(
        noiseProfile: [Double]?,
        cfa: [UInt8],
        iso: Float?
    ) -> (alpha: SIMD4<Float>, beta: SIMD4<Float>) {
        if let np = noiseProfile, np.count >= 2 {
            let pairCount = np.count / 2
            var valid = true
            for k in 0..<pairCount {
                let s = np[k * 2]
                let o = np[k * 2 + 1]
                if !s.isFinite || !o.isFinite || s <= 0.0 || o < 0.0 {
                    valid = false
                    break
                }
            }
            if valid {
                if pairCount >= 3 {
                    // 3-plane RGB [Sr, Or, Sg, Og, Sb, Ob] mapped via CFA colors [00, 10, 01, 11]
                    var a = SIMD4<Float>(repeating: 1e-4)
                    var b = SIMD4<Float>(repeating: 1e-6)
                    for idx in 0..<4 {
                        let colorIdx = min(2, Int(cfa[idx]))
                        a[idx] = max(1e-7, Float(np[colorIdx * 2]))
                        b[idx] = max(1e-9, Float(np[colorIdx * 2 + 1]))
                    }
                    return (a, b)
                } else {
                    let s = max(1e-7, Float(np[0]))
                    let o = max(1e-9, Float(np[1]))
                    return (SIMD4<Float>(repeating: s), SIMD4<Float>(repeating: o))
                }
            }
        }

        // ISO-calibrated fallback in normalized linear [0, 1] space
        if let iso, iso > 0 {
            let cal = NoiseModel.bayerBurstWienerNoise(iso: iso, dnSpan: 1.0)
            let a = max(1e-7, cal.noiseShot)
            let b = max(1e-9, cal.noiseRead * cal.noiseRead)
            return (SIMD4<Float>(repeating: a), SIMD4<Float>(repeating: b))
        }
        return (SIMD4<Float>(repeating: 0.00055), SIMD4<Float>(repeating: 4.0e-6))
    }

    // MARK: - Pure-Metal 5x5 Malvar-He-Cutler Demosaic (Zero Apple ISP)

    /// Pure-Metal 100% Apple-Free 5x5 Malvar-He-Cutler Gradient-Corrected Demosaic + Dual-Illuminant
    /// DNG `ForwardMatrix1/2` Sensor-to-Rec.2020 Linear Converter for uncompressed 16-bit Bayer DNGs.
    static func demosaicBayerDNG(url: URL) -> CIImage? {
        guard let mtl = metalState,
              let data = try? Data(contentsOf: url, options: .mappedIfSafe),
              let cal = parseDNGCalibration(data),
              cal.compression == 1, cal.bitsPerSample == 16,
              cal.stripOffset > 0, cal.stripOffset + cal.width * cal.height * 2 <= data.count else {
            return nil
        }

        let w = cal.width, h = cal.height
        guard let bayerTex = makeTex(mtl.device, w: w, h: h, fmt: .r16Uint, usage: [.shaderRead]),
              let outTex = makeTex(mtl.device, w: w, h: h, fmt: .rgba16Float, usage: [.shaderRead, .shaderWrite]) else {
            return nil
        }

        if cal.isBigEndian {
            var swapped = [UInt16](repeating: 0, count: w * h)
            data.withUnsafeBytes { raw in
                let src = raw.baseAddress!.advanced(by: cal.stripOffset).assumingMemoryBound(to: UInt16.self)
                for i in 0..<(w * h) { swapped[i] = UInt16(bigEndian: src[i]) }
            }
            swapped.withUnsafeBytes { ptr in
                bayerTex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0,
                                 withBytes: ptr.baseAddress!, bytesPerRow: w * 2)
            }
        } else {
            data.withUnsafeBytes { raw in
                bayerTex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0,
                                 withBytes: raw.baseAddress!.advanced(by: cal.stripOffset), bytesPerRow: w * 2)
            }
        }

        let mat = buildSensorToRec2020(cal: cal)
        let bl = SIMD4<Float>(
            Float(cal.blackLevels[0]), Float(cal.blackLevels[1]),
            Float(cal.blackLevels[2]), Float(cal.blackLevels[3])
        )
        let wf = Float(cal.whiteLevel)
        let invS = SIMD4<Float>(
            1.0 / max(wf - bl.x, 1.0),
            1.0 / max(wf - bl.y, 1.0),
            1.0 / max(wf - bl.z, 1.0),
            1.0 / max(wf - bl.w, 1.0)
        )
        var dp = DemosaicParams(
            blackLevels: bl,
            invSpans: invS,
            m0: SIMD4(mat.columns.0.x, mat.columns.1.x, mat.columns.2.x, 0),
            m1: SIMD4(mat.columns.0.y, mat.columns.1.y, mat.columns.2.y, 0),
            m2: SIMD4(mat.columns.0.z, mat.columns.1.z, mat.columns.2.z, 0),
            width: UInt32(w), height: UInt32(h),
            cfa00: UInt32(cal.cfa[0]), cfa10: UInt32(cal.cfa[1]),
            cfa01: UInt32(cal.cfa[2]), cfa11: UInt32(cal.cfa[3])
        )

        guard let cb = mtl.queue.makeCommandBuffer() else { return nil }
        dispatch(cb, mtl.psoMalvarDemosaic, w: w, h: h) { enc in
            enc.setTexture(bayerTex, index: 0)
            enc.setTexture(outTex, index: 1)
            enc.setBytes(&dp, length: MemoryLayout<DemosaicParams>.size, index: 0)
        }
        cb.commit()
        cb.waitUntilCompleted()

        guard let rec2020 = CGColorSpace(name: CGColorSpace.extendedLinearITUR_2020),
              let ci = CIImage(mtlTexture: outTex, options: [.colorSpace: rec2020]) else {
            return nil
        }
        var flipped = ci.transformed(by: CGAffineTransform(scaleX: 1, y: -1)
            .translatedBy(x: 0, y: -CGFloat(h)))
        if cal.orientation > 1, cal.orientation <= 8 {
            flipped = flipped.oriented(forExifOrientation: Int32(cal.orientation))
            flipped = flipped.transformed(by: CGAffineTransform(translationX: -flipped.extent.minX, y: -flipped.extent.minY))
        }
        return flipped
    }

    private struct DNGCalibration {
        let isBigEndian: Bool
        let width: Int
        let height: Int
        let blackLevel: Int
        let blackLevels: [Double]
        let whiteLevel: Int
        let bitsPerSample: Int
        let compression: Int
        let stripOffset: Int
        let orientation: Int
        let cfa: [UInt8]
        let asShotNeutral: SIMD3<Double>
        let forwardMatrix1: simd_double3x3?
        let forwardMatrix2: simd_double3x3?
        let colorMatrix1: simd_double3x3?
        let colorMatrix2: simd_double3x3?
        let illuminant1: Int
        let illuminant2: Int
    }

    private static func readRational(_ d: Data, _ off: Int, signed: Bool, isBig: Bool) -> Double {
        guard off >= 0, off + 8 <= d.count else { return 0 }
        if signed {
            let num = Int32(bitPattern: readU32(d, off, isBig))
            let den = Int32(bitPattern: readU32(d, off + 4, isBig))
            return den != 0 ? Double(num) / Double(den) : 0
        } else {
            let num = readU32(d, off, isBig)
            let den = readU32(d, off + 4, isBig)
            return den != 0 ? Double(num) / Double(den) : 0
        }
    }

    private static func readDouble(_ d: Data, _ off: Int, isBig: Bool) -> Double {
        guard off >= 0, off + 8 <= d.count else { return 0 }
        let hi = UInt64(readU32(d, off, isBig))
        let lo = UInt64(readU32(d, off + 4, isBig))
        let bits: UInt64 = isBig ? ((hi << 32) | lo) : ((lo << 32) | hi)
        return Double(bitPattern: bits)
    }

    private static func readNumericArray(_ d: Data, entryOffset e: Int, type typ: UInt16, count: Int, isBig: Bool) -> [Double] {
        guard count > 0, e + 12 <= d.count else { return [] }
        let elemSize: Int
        switch typ {
        case 1, 2, 6, 7: elemSize = 1
        case 3, 8:       elemSize = 2
        case 4, 9, 11:   elemSize = 4
        case 5, 10, 12:  elemSize = 8
        default:         return []
        }
        let totalBytes = count * elemSize
        let baseOff: Int
        if totalBytes <= 4 {
            baseOff = e + 8
        } else {
            baseOff = Int(readU32(d, e + 8, isBig))
        }
        guard baseOff >= 0, baseOff + totalBytes <= d.count else { return [] }

        var out: [Double] = []
        out.reserveCapacity(count)
        for i in 0..<count {
            let off = baseOff + i * elemSize
            switch typ {
            case 1, 7: out.append(Double(d[off]))
            case 6:    out.append(Double(Int8(bitPattern: d[off])))
            case 3:    out.append(Double(readU16(d, off, isBig)))
            case 8:    out.append(Double(Int16(bitPattern: readU16(d, off, isBig))))
            case 4:    out.append(Double(readU32(d, off, isBig)))
            case 9:    out.append(Double(Int32(bitPattern: readU32(d, off, isBig))))
            case 11:   out.append(Double(Float(bitPattern: readU32(d, off, isBig))))
            case 5:    out.append(readRational(d, off, signed: false, isBig: isBig))
            case 10:   out.append(readRational(d, off, signed: true, isBig: isBig))
            case 12:   out.append(readDouble(d, off, isBig: isBig))
            default:   break
            }
        }
        return out
    }

    private static func readMatrix3x3(_ d: Data, _ off: Int, signed: Bool, isBig: Bool) -> simd_double3x3? {
        guard off >= 8, off + 72 <= d.count else { return nil }
        var v = [Double](repeating: 0, count: 9)
        for i in 0..<9 { v[i] = readRational(d, off + i * 8, signed: signed, isBig: isBig) }
        return simd_double3x3(
            SIMD3(v[0], v[3], v[6]),
            SIMD3(v[1], v[4], v[7]),
            SIMD3(v[2], v[5], v[8])
        )
    }

    private static func parseDNGCalibration(_ data: Data) -> DNGCalibration? {
        guard let info = inspectDNG(data) else { return nil }
        let isBig = info.isBigEndian
        let ifd0 = Int(readU32(data, 4, isBig))

        var orientation = 1
        var asShot = SIMD3<Double>(0.5, 1.0, 0.5)
        var fm1: simd_double3x3?, fm2: simd_double3x3?
        var cm1: simd_double3x3?, cm2: simd_double3x3?
        var ill1 = 17, ill2 = 21
        var cfa: [UInt8] = info.cfa
        var bps = 16, comp = 1, stripOff = 0

        func scanIFD(_ ifd: Int) {
            guard ifd >= 8, ifd + 2 <= data.count else { return }
            let cnt = Int(readU16(data, ifd, isBig))
            for i in 0..<cnt {
                let e = ifd + 2 + i * 12
                guard e + 12 <= data.count else { break }
                let tag = readU16(data, e, isBig)
                let typ = readU16(data, e + 2, isBig)
                let count = Int(readU32(data, e + 4, isBig))
                switch tag {
                case 258: bps = Int(readScalar(data, e + 8, typ: typ, isBig: isBig))
                case 259: comp = Int(readScalar(data, e + 8, typ: typ, isBig: isBig))
                case 273:
                    if count == 1 { stripOff = Int(readScalar(data, e + 8, typ: typ, isBig: isBig)) }
                case 274: orientation = Int(readScalar(data, e + 8, typ: typ, isBig: isBig))
                case 33422:
                    if count >= 4 {
                        cfa = [data[e + 8], data[e + 9], data[e + 10], data[e + 11]]
                    }
                case 50721: cm1 = readMatrix3x3(data, Int(readU32(data, e + 8, isBig)), signed: typ == 10, isBig: isBig)
                case 50722: cm2 = readMatrix3x3(data, Int(readU32(data, e + 8, isBig)), signed: typ == 10, isBig: isBig)
                case 50728:
                    let off = Int(readU32(data, e + 8, isBig))
                    if count >= 3, off + 24 <= data.count {
                        let r = readRational(data, off, signed: typ == 10, isBig: isBig)
                        let g = readRational(data, off + 8, signed: typ == 10, isBig: isBig)
                        let b = readRational(data, off + 16, signed: typ == 10, isBig: isBig)
                        if r > 0 && g > 0 && b > 0 { asShot = SIMD3(r, g, b) }
                    }
                case 50778: ill1 = Int(readScalar(data, e + 8, typ: typ, isBig: isBig))
                case 50779: ill2 = Int(readScalar(data, e + 8, typ: typ, isBig: isBig))
                case 50964: fm1 = readMatrix3x3(data, Int(readU32(data, e + 8, isBig)), signed: typ == 10, isBig: isBig)
                case 50965: fm2 = readMatrix3x3(data, Int(readU32(data, e + 8, isBig)), signed: typ == 10, isBig: isBig)
                default: break
                }
            }
        }

        scanIFD(ifd0)
        if info.rawIFDOffset != ifd0 { scanIFD(info.rawIFDOffset) }
        return DNGCalibration(
            isBigEndian: isBig, width: info.width, height: info.height,
            blackLevel: info.blackLevel, blackLevels: info.blackLevels, whiteLevel: info.whiteLevel,
            bitsPerSample: bps, compression: comp, stripOffset: stripOff,
            orientation: orientation, cfa: cfa, asShotNeutral: asShot,
            forwardMatrix1: fm1, forwardMatrix2: fm2,
            colorMatrix1: cm1, colorMatrix2: cm2,
            illuminant1: ill1, illuminant2: ill2
        )
    }

    private static func illuminantKelvin(_ code: Int) -> Double {
        switch code {
        case 17: return 2856.0
        case 18: return 4874.0
        case 19: return 6774.0
        case 20: return 5500.0
        case 21: return 6504.0
        case 22: return 7500.0
        case 23: return 5000.0
        default: return 5500.0
        }
    }

    private static func buildSensorToRec2020(cal: DNGCalibration) -> simd_float3x3 {
        var t = 0.5
        if let c1 = cal.colorMatrix1, let c2 = cal.colorMatrix2 {
            let k1 = illuminantKelvin(cal.illuminant1)
            let k2 = illuminantKelvin(cal.illuminant2)
            let invM1 = c1.inverse, invM2 = c2.inverse
            for _ in 0..<3 {
                let invM = (1.0 - t) * invM1 + t * invM2
                let xyz = invM * cal.asShotNeutral
                let s = max(xyz.x + xyz.y + xyz.z, 1e-6)
                let x = xyz.x / s, y = xyz.y / s
                let n = (x - 0.3320) / max(0.1858 - y, 1e-4)
                let cct = max(2000.0, min(12000.0, 449.0 * n * n * n + 3525.0 * n * n + 6823.3 * n + 5520.33))
                let invK = 1.0 / cct
                let inv1 = 1.0 / k1, inv2 = 1.0 / k2
                if abs(inv2 - inv1) > 1e-7 {
                    t = min(1.0, max(0.0, (invK - inv1) / (inv2 - inv1)))
                }
            }
        }

        let fm: simd_double3x3
        if let f1 = cal.forwardMatrix1, let f2 = cal.forwardMatrix2 {
            fm = (1.0 - t) * f1 + t * f2
        } else if let f1 = cal.forwardMatrix1 ?? cal.forwardMatrix2 {
            fm = f1
        } else if let c1 = cal.colorMatrix1 {
            let cm = (cal.colorMatrix2 != nil) ? ((1.0 - t) * c1 + t * cal.colorMatrix2!) : c1
            fm = cm.inverse
        } else {
            fm = matrix_identity_double3x3
        }

        let wb = simd_double3x3(diagonal: SIMD3(1.0 / cal.asShotNeutral.x,
                                                1.0 / cal.asShotNeutral.y,
                                                1.0 / cal.asShotNeutral.z))

        let bradfordD50ToD65 = simd_double3x3(
            SIMD3( 0.9555766, -0.0282895,  0.0122982),
            SIMD3(-0.0230393,  1.0099416, -0.0204830),
            SIMD3( 0.0631636,  0.0210077,  1.3299098)
        )
        let xyzD65ToRec2020 = simd_double3x3(
            SIMD3( 1.71665119, -0.66668435,  0.01763986),
            SIMD3(-0.35567078,  1.61648124, -0.04277061),
            SIMD3(-0.25336628,  0.01576855,  0.94210312)
        )

        let rawMat = xyzD65ToRec2020 * bradfordD50ToD65 * fm * wb
        let refWhite = rawMat * cal.asShotNeutral
        let normScale = min(cal.asShotNeutral.x, min(cal.asShotNeutral.y, cal.asShotNeutral.z)) / max(refWhite.y, 1e-5)
        let m = rawMat * normScale
        return simd_float3x3(
            SIMD3(Float(m.columns.0.x), Float(m.columns.0.y), Float(m.columns.0.z)),
            SIMD3(Float(m.columns.1.x), Float(m.columns.1.y), Float(m.columns.1.z)),
            SIMD3(Float(m.columns.2.x), Float(m.columns.2.y), Float(m.columns.2.z))
        )
    }

    // MARK: - Pure Swift Standards-Compliant 16-bit Adobe DNG Inspector & Writer

    struct DNGInfo: Sendable {
        let isBigEndian: Bool
        let ifd0Offset: Int
        let rawIFDOffset: Int
        let rawIFDPointerOffset: Int
        let exifIFDOffset: Int?
        let width: Int
        let height: Int
        let blackLevel: Int
        let blackLevels: [Double]        // 4 per-CFA-site black levels [00, 10, 01, 11]
        let blackLevelRepeatDim: [Int]   // DNG tag 50713 [rows, cols], default [1, 1]
        let blackLevelOrigCount: Int     // Original BlackLevel tag entry count
        let linearizationTable: [UInt16]? // DNG tag 50712 LUT if present
        let whiteLevel: Int
        let cfa: [UInt8]                 // 4 CFA colors [00, 10, 01, 11] (0=R, 1=G, 2=B)
        let noiseProfile: [Double]?      // DNG tag 51041 [S0, O0, ...]
        let factoryBaselineExposureEV: Double // DNG tag 50730 (IFD0 SRATIONAL) factory per-lens EV anchor
        let activeAreaTop: Int
        let activeAreaLeft: Int
        let activeAreaBottom: Int
        let activeAreaRight: Int
    }

    static func inspectDNG(_ data: Data) -> DNGInfo? {
        guard data.count >= 16 else { return nil }
        let isBig: Bool
        if data[0] == 0x4D && data[1] == 0x4D { isBig = true }        // "MM"
        else if data[0] == 0x49 && data[1] == 0x49 { isBig = false }  // "II"
        else { return nil }

        guard readU16(data, 2, isBig) == 42 else { return nil }
        let ifd0 = Int(readU32(data, 4, isBig))
        guard ifd0 >= 8, ifd0 + 2 <= data.count else { return nil }

        // Scan IFD0 for ExifIFD pointer and optional IFD0-level NoiseProfile / BaselineExposure
        var exifOff: Int?
        var ifd0Noise: [Double]?
        var ifd0BaselineEV: Double?
        let count0 = Int(readU16(data, ifd0, isBig))
        for i in 0..<count0 {
            let e = ifd0 + 2 + i * 12
            guard e + 12 <= data.count else { break }
            let tag = readU16(data, e, isBig)
            let typ = readU16(data, e + 2, isBig)
            let cnt = Int(readU32(data, e + 4, isBig))
            if tag == 34665 {
                let off = Int(readU32(data, e + 8, isBig))
                if off >= 8 && off + 2 <= data.count { exifOff = off }
            } else if tag == 50730 && cnt >= 1 {
                let arr = readNumericArray(data, entryOffset: e, type: typ, count: cnt, isBig: isBig)
                if let first = arr.first, first.isFinite { ifd0BaselineEV = first }
            } else if tag == 51041 && cnt >= 2 {
                let arr = readNumericArray(data, entryOffset: e, type: typ, count: cnt, isBig: isBig)
                if arr.count >= 2 { ifd0Noise = arr }
            }
        }

        // Check if IFD0 itself holds the CFA raw image (PhotometricInterpretation == 32803)
        if let info = parseRawIFD(
            data,
            ifd0Offset: ifd0,
            ifdOffset: ifd0,
            pointerOffset: 4,
            exifIFDOffset: exifOff,
            fallbackNoise: ifd0Noise,
            fallbackBaselineEV: ifd0BaselineEV,
            isBig: isBig
        ) {
            return info
        }

        // Otherwise check SubIFDs (tag 330)
        for i in 0..<count0 {
            let e = ifd0 + 2 + i * 12
            guard e + 12 <= data.count else { break }
            let tag = readU16(data, e, isBig)
            guard tag == 330 else { continue }
            let cnt = Int(readU32(data, e + 4, isBig))
            if cnt == 1 {
                let subOff = Int(readU32(data, e + 8, isBig))
                if let info = parseRawIFD(
                    data,
                    ifd0Offset: ifd0,
                    ifdOffset: subOff,
                    pointerOffset: e + 8,
                    exifIFDOffset: exifOff,
                    fallbackNoise: ifd0Noise,
                    fallbackBaselineEV: ifd0BaselineEV,
                    isBig: isBig
                ) {
                    return info
                }
            } else if cnt > 1 {
                let arrOff = Int(readU32(data, e + 8, isBig))
                for k in 0..<cnt {
                    let pOff = arrOff + k * 4
                    guard pOff + 4 <= data.count else { break }
                    let subOff = Int(readU32(data, pOff, isBig))
                    if let info = parseRawIFD(
                        data,
                        ifd0Offset: ifd0,
                        ifdOffset: subOff,
                        pointerOffset: pOff,
                        exifIFDOffset: exifOff,
                        fallbackNoise: ifd0Noise,
                        fallbackBaselineEV: ifd0BaselineEV,
                        isBig: isBig
                    ) {
                        return info
                    }
                }
            }
        }
        return nil
    }

    private static func parseRawIFD(
        _ data: Data,
        ifd0Offset: Int,
        ifdOffset: Int,
        pointerOffset: Int,
        exifIFDOffset: Int?,
        fallbackNoise: [Double]?,
        fallbackBaselineEV: Double?,
        isBig: Bool
    ) -> DNGInfo? {
        guard ifdOffset >= 8, ifdOffset + 2 <= data.count else { return nil }
        let cnt = Int(readU16(data, ifdOffset, isBig))
        var width = 0, height = 0, photometric = 0
        var blackLevels: [Double] = [0, 0, 0, 0]
        var blackLevelRepeatDim: [Int] = [1, 1]
        var blackLevelOrigCount: Int = 1
        var linearizationTable: [UInt16]? = nil
        var white = 4095
        var cfa: [UInt8] = [0, 1, 1, 2] // RGGB default
        var noiseProfile: [Double]? = fallbackNoise
        var factoryBaselineEV: Double? = fallbackBaselineEV
        var activeArea: [Int]?

        for i in 0..<cnt {
            let e = ifdOffset + 2 + i * 12
            guard e + 12 <= data.count else { return nil }
            let tag = readU16(data, e, isBig)
            let typ = readU16(data, e + 2, isBig)
            let count = Int(readU32(data, e + 4, isBig))
            switch tag {
            case 256: width = Int(readScalar(data, e + 8, typ: typ, isBig: isBig))
            case 257: height = Int(readScalar(data, e + 8, typ: typ, isBig: isBig))
            case 262: photometric = Int(readScalar(data, e + 8, typ: typ, isBig: isBig))
            case 33422: // CFAPattern (4 bytes inline)
                if count >= 4 {
                    cfa = [data[e + 8], data[e + 9], data[e + 10], data[e + 11]]
                }
            case 50712: // LinearizationTable (SHORT array)
                let vals = readNumericArray(data, entryOffset: e, type: typ, count: count, isBig: isBig)
                if !vals.isEmpty {
                    linearizationTable = vals.map { UInt16(max(0, min(65535, Int(round($0))))) }
                }
            case 50713: // BlackLevelRepeatDim [rows, cols]
                let vals = readNumericArray(data, entryOffset: e, type: typ, count: count, isBig: isBig)
                if vals.count >= 2 {
                    blackLevelRepeatDim = [max(1, Int(round(vals[0]))), max(1, Int(round(vals[1])))]
                }
            case 50714: // BlackLevel (1 or 4 entries: SHORT/LONG/RATIONAL)
                let vals = readNumericArray(data, entryOffset: e, type: typ, count: count, isBig: isBig)
                if !vals.isEmpty {
                    blackLevelOrigCount = vals.count
                }
                if vals.count >= 4 {
                    blackLevels = [vals[0], vals[1], vals[2], vals[3]]
                } else if vals.count == 2 {
                    blackLevels = [vals[0], vals[1], vals[0], vals[1]]
                } else if let first = vals.first {
                    blackLevels = [first, first, first, first]
                }
            case 50717: // WhiteLevel
                let vals = readNumericArray(data, entryOffset: e, type: typ, count: count, isBig: isBig)
                if let first = vals.first, first > 0 {
                    white = Int(round(first))
                }
            case 50730: // BaselineExposure (SRATIONAL; normally in IFD0, fallback to rawIFD if absent in IFD0)
                if factoryBaselineEV == nil {
                    let vals = readNumericArray(data, entryOffset: e, type: typ, count: count, isBig: isBig)
                    if let first = vals.first, first.isFinite {
                        factoryBaselineEV = first
                    }
                }
            case 50829: // ActiveArea [top, left, bottom, right]
                let vals = readNumericArray(data, entryOffset: e, type: typ, count: count, isBig: isBig)
                if vals.count >= 4 {
                    activeArea = vals.prefix(4).map { Int(round($0)) }
                }
            case 51041: // NoiseProfile (DOUBLEs)
                let vals = readNumericArray(data, entryOffset: e, type: typ, count: count, isBig: isBig)
                if vals.count >= 2 { noiseProfile = vals }
            default: break
            }
        }
        guard photometric == 32803, width > 0, height > 0 else { return nil }
        let avgBlack = Int(round((blackLevels[0] + blackLevels[1] + blackLevels[2] + blackLevels[3]) * 0.25))
        let aaTop = max(0, min(height - 2, activeArea?[0] ?? 0))
        let aaLeft = max(0, min(width - 2, activeArea?[1] ?? 0))
        let aaBottom = max(aaTop + 2, min(height, activeArea?[2] ?? height))
        let aaRight = max(aaLeft + 2, min(width, activeArea?[3] ?? width))
        let resolvedFactoryBaselineEV = (factoryBaselineEV?.isFinite == true) ? (factoryBaselineEV ?? 0.0) : 0.0

        return DNGInfo(
            isBigEndian: isBig,
            ifd0Offset: ifd0Offset,
            rawIFDOffset: ifdOffset,
            rawIFDPointerOffset: pointerOffset,
            exifIFDOffset: exifIFDOffset,
            width: width,
            height: height,
            blackLevel: avgBlack,
            blackLevels: blackLevels,
            blackLevelRepeatDim: blackLevelRepeatDim,
            blackLevelOrigCount: blackLevelOrigCount,
            linearizationTable: linearizationTable,
            whiteLevel: white,
            cfa: cfa,
            noiseProfile: noiseProfile,
            factoryBaselineExposureEV: resolvedFactoryBaselineEV,
            activeAreaTop: aaTop,
            activeAreaLeft: aaLeft,
            activeAreaBottom: aaBottom,
            activeAreaRight: aaRight
        )
    }

    private struct IFDEntry {
        let tag: UInt16
        let bytes: [UInt8] // exactly 12 bytes
    }

    /// Zero-loop single-memcpy 16-bit Bayer CFA DNG writer (System A v2):
    ///   - Accepts `mergedPixelBytes` already packed in target DNG endianness (`II` or `MM`) directly from
    ///     a `.storageModeShared` `MTLBuffer`, appending the full pixel strip in ONE single `memcpy`.
    ///   - Rewrites Raw SubIFD, Exif SubIFD, and IFD0 while preserving 100% of Apple's calibration, MakerNotes, and GPS.
    static func patchDNGV2(
        referenceDNG: Data,
        mergedPixelBytes: UnsafeRawBufferPointer,
        width: Int,
        height: Int,
        outputScale: Int,
        scaledBlackLevels: [Double],
        scaledWhiteLevel: Int,
        metadata: MergeMetadata,
        clampedBaselineEV: Double,
        imageDescription: String,
        framesMerged: Int
    ) -> Data? {
        guard mergedPixelBytes.count == width * height * MemoryLayout<UInt16>.stride,
              let info = inspectDNG(referenceDNG) else { return nil }
        return buildPatchedDNG(
            referenceDNG: referenceDNG,
            info: info,
            mergedPixelBytes: mergedPixelBytes,
            mergedPixelsHostOrder: nil,
            width: width,
            height: height,
            outputScale: outputScale,
            scaledBlackLevels: scaledBlackLevels,
            scaledWhiteLevel: scaledWhiteLevel,
            metadata: metadata,
            clampedBaselineEV: clampedBaselineEV,
            imageDescription: imageDescription,
            framesMerged: framesMerged
        )
    }

    /// Convenience overload accepting host-order `[UInt16]` merged pixels for tests & legacy callers.
    static func patchDNGV2(
        referenceDNG: Data,
        mergedPixels: [UInt16],
        width: Int,
        height: Int,
        outputScale: Int,
        scaledBlackLevels: [Double],
        scaledWhiteLevel: Int,
        metadata: MergeMetadata,
        clampedBaselineEV: Double,
        imageDescription: String,
        framesMerged: Int
    ) -> Data? {
        guard mergedPixels.count == width * height,
              let info = inspectDNG(referenceDNG) else { return nil }
        if !info.isBigEndian {
            return mergedPixels.withUnsafeBytes { rawBuf in
                buildPatchedDNG(
                    referenceDNG: referenceDNG,
                    info: info,
                    mergedPixelBytes: rawBuf,
                    mergedPixelsHostOrder: nil,
                    width: width,
                    height: height,
                    outputScale: outputScale,
                    scaledBlackLevels: scaledBlackLevels,
                    scaledWhiteLevel: scaledWhiteLevel,
                    metadata: metadata,
                    clampedBaselineEV: clampedBaselineEV,
                    imageDescription: imageDescription,
                    framesMerged: framesMerged
                )
            }
        }
        return buildPatchedDNG(
            referenceDNG: referenceDNG,
            info: info,
            mergedPixelBytes: nil,
            mergedPixelsHostOrder: mergedPixels,
            width: width,
            height: height,
            outputScale: outputScale,
            scaledBlackLevels: scaledBlackLevels,
            scaledWhiteLevel: scaledWhiteLevel,
            metadata: metadata,
            clampedBaselineEV: clampedBaselineEV,
            imageDescription: imageDescription,
            framesMerged: framesMerged
        )
    }

    /// Patches only IFD0 / Exif / Crop / BaselineExposure tags when pixel merge falls back to untouched single frame.
    private static func patchDNGMetadataOnly(
        referenceDNG: Data,
        metadata: MergeMetadata,
        clampedBaselineEV: Double,
        imageDescription: String,
        framesMerged: Int
    ) -> Data? {
        guard let info = inspectDNG(referenceDNG) else { return nil }
        return buildPatchedDNG(
            referenceDNG: referenceDNG,
            info: info,
            mergedPixelBytes: nil,
            mergedPixelsHostOrder: nil,
            width: info.width,
            height: info.height,
            outputScale: 1,
            scaledBlackLevels: info.blackLevels,
            scaledWhiteLevel: info.whiteLevel,
            metadata: metadata,
            clampedBaselineEV: clampedBaselineEV,
            imageDescription: imageDescription,
            framesMerged: framesMerged
        )
    }

    private static func buildPatchedDNG(
        referenceDNG: Data,
        info: DNGInfo,
        mergedPixelBytes: UnsafeRawBufferPointer?,
        mergedPixelsHostOrder: [UInt16]?,
        width: Int,
        height: Int,
        outputScale: Int,
        scaledBlackLevels: [Double],
        scaledWhiteLevel: Int,
        metadata: MergeMetadata,
        clampedBaselineEV: Double,
        imageDescription: String,
        framesMerged: Int
    ) -> Data? {
        let hasMergedPixels = (mergedPixelBytes != nil || mergedPixelsHostOrder != nil)
        let isBig = info.isBigEndian
        let ifd0Off = info.ifd0Offset
        let rawOff = info.rawIFDOffset
        let rawIsIFD0 = (rawOff == ifd0Off)

        guard ifd0Off >= 8, ifd0Off + 2 <= referenceDNG.count,
              rawOff >= 8, rawOff + 2 <= referenceDNG.count else { return nil }

        let ifd0Count = Int(readU16(referenceDNG, ifd0Off, isBig))
        let ifd0End = ifd0Off + 2 + ifd0Count * 12
        guard ifd0End + 4 <= referenceDNG.count else { return nil }
        let ifd0Next = readU32(referenceDNG, ifd0End, isBig)

        let rawCount = Int(readU16(referenceDNG, rawOff, isBig))
        let rawEndIFD = rawOff + 2 + rawCount * 12
        guard rawEndIFD + 4 <= referenceDNG.count else { return nil }
        let rawNext = readU32(referenceDNG, rawEndIFD, isBig)

        var maxMetaEnd = max(ifd0End + 4, rawEndIFD + 4)
        var exifNext: UInt32 = 0
        if let eOff = info.exifIFDOffset, eOff + 2 <= referenceDNG.count {
            let eCnt = Int(readU16(referenceDNG, eOff, isBig))
            let eEnd = eOff + 2 + eCnt * 12
            if eEnd + 4 <= referenceDNG.count {
                exifNext = readU32(referenceDNG, eEnd, isBig)
                maxMetaEnd = max(maxMetaEnd, eEnd + 4)
            }
        }

        // Determine safe truncation boundary when replacing raw pixel payload
        let prefixEnd: Int
        if hasMergedPixels {
            var minTileStart = Int.max
            var maxTileEnd = 0
            var totalTileBytes = 0
            var tileOffsets: [Int] = []
            var tileSizes: [Int] = []
            for i in 0..<rawCount {
                let e = rawOff + 2 + i * 12
                let tag = readU16(referenceDNG, e, isBig)
                let typ = readU16(referenceDNG, e + 2, isBig)
                let cnt = Int(readU32(referenceDNG, e + 4, isBig))
                if tag == 324 || tag == 273 {
                    let vals = readNumericArray(referenceDNG, entryOffset: e, type: typ, count: cnt, isBig: isBig)
                    tileOffsets = vals.map { Int($0) }
                } else if tag == 325 || tag == 279 {
                    let vals = readNumericArray(referenceDNG, entryOffset: e, type: typ, count: cnt, isBig: isBig)
                    tileSizes = vals.map { Int($0) }
                }
            }
            if !tileOffsets.isEmpty && tileOffsets.count == tileSizes.count {
                for k in 0..<tileOffsets.count {
                    let s = tileOffsets[k]
                    let len = tileSizes[k]
                    minTileStart = min(minTileStart, s)
                    maxTileEnd = max(maxTileEnd, s + len)
                    totalTileBytes += len
                }
            }
            // Only truncate trailing raw tiles if they sit contiguously at [minTileStart .. EOF] after metadata IFDs
            if minTileStart < Int.max &&
               minTileStart >= maxMetaEnd &&
               maxTileEnd == referenceDNG.count &&
               totalTileBytes == (maxTileEnd - minTileStart) {
                prefixEnd = (minTileStart + 3) & ~3
            } else {
                prefixEnd = (referenceDNG.count + 3) & ~3
            }
        } else {
            prefixEnd = (referenceDNG.count + 3) & ~3
        }

        // External payload staging area starting right at payloadBase (4-byte aligned)
        let payloadBase = prefixEnd
        var extData = Data()
        extData.reserveCapacity(1024)
        var inPlacePatches: [(offset: Int, bytes: [UInt8])] = []
        let isUltraWide = metadata.effectiveFocalMM <= 20.5

        func alignExt(_ align: Int = 4) {
            let rem = extData.count % align
            if rem != 0 { extData.append(Data(count: align - rem)) }
        }

        func appendExtBytes(_ bytes: [UInt8], align: Int = 4) -> UInt32 {
            alignExt(align)
            let off = payloadBase + extData.count
            extData.append(contentsOf: bytes)
            return UInt32(off)
        }

        func makeASCIIEntry(tag: UInt16, text: String) -> IFDEntry {
            var bytes = Array(text.utf8)
            bytes.append(0) // NUL-terminated per TIFF spec
            let count = UInt32(bytes.count)
            var d = Data()
            appendU16(&d, tag, isBig: isBig)
            appendU16(&d, 2, isBig: isBig) // ASCII
            appendU32(&d, count, isBig: isBig)
            if bytes.count <= 4 {
                for i in 0..<4 { d.append(i < bytes.count ? bytes[i] : 0) }
            } else {
                let off = appendExtBytes(bytes, align: 2)
                appendU32(&d, off, isBig: isBig)
            }
            return IFDEntry(tag: tag, bytes: Array(d))
        }

        func makeSRationalEntry(tag: UInt16, num: Int32, den: Int32) -> IFDEntry {
            var payload = Data()
            appendU32(&payload, UInt32(bitPattern: num), isBig: isBig)
            appendU32(&payload, UInt32(bitPattern: den), isBig: isBig)
            let off = appendExtBytes(Array(payload), align: 4)
            return IFDEntry(tag: tag, bytes: makeEntry(tag: tag, type: 10, count: 1, longValue: off, isBig: isBig))
        }

        func makeRationalArrayEntry(tag: UInt16, values: [(num: UInt32, den: UInt32)]) -> IFDEntry {
            var payload = Data()
            payload.reserveCapacity(values.count * 8)
            for v in values {
                appendU32(&payload, v.num, isBig: isBig)
                appendU32(&payload, v.den, isBig: isBig)
            }
            let off = appendExtBytes(Array(payload), align: 4)
            return IFDEntry(tag: tag, bytes: makeEntry(tag: tag, type: 5, count: UInt32(values.count), longValue: off, isBig: isBig))
        }

        // Validate locked metadata.wbGains for AsShotNeutral (IFD0 Tag 50728):
        // when valid, stamp [g/r, 1.0, g/b] cleanly so the DNG always matches exact locked WB gains;
        // when nil or invalid, preserve referenceDNG's Tag 50728 verbatim.
        let validatedAsShotNeutral: (gr: Double, gb: Double)? = {
            guard let wb = metadata.wbGains else { return nil }
            let r = Double(wb.red)
            let g = Double(wb.green)
            let b = Double(wb.blue)
            guard r.isFinite, g.isFinite, b.isFinite,
                  r >= 1.0, g >= 1.0, b >= 1.0 else {
                return nil
            }
            let gr = g / r
            let gb = g / b
            guard gr.isFinite, gb.isFinite,
                  gr >= 0.15, gr <= 2.5,
                  gb >= 0.15, gb <= 2.5 else {
                return nil
            }
            return (gr, gb)
        }()

        func makeLongPairEntry(tag: UInt16, v0: UInt32, v1: UInt32) -> IFDEntry {
            var payload = Data()
            appendU32(&payload, v0, isBig: isBig)
            appendU32(&payload, v1, isBig: isBig)
            let off = appendExtBytes(Array(payload), align: 4)
            return IFDEntry(tag: tag, bytes: makeEntry(tag: tag, type: 4, count: 2, longValue: off, isBig: isBig))
        }

        func makeDoubleArrayEntry(tag: UInt16, values: [Double]) -> IFDEntry {
            var payload = Data()
            payload.reserveCapacity(values.count * 8)
            for v in values {
                let bits = v.bitPattern
                let hi = UInt32((bits >> 32) & 0xFFFF_FFFF)
                let lo = UInt32(bits & 0xFFFF_FFFF)
                if isBig {
                    appendU32(&payload, hi, isBig: true)
                    appendU32(&payload, lo, isBig: true)
                } else {
                    appendU32(&payload, lo, isBig: false)
                    appendU32(&payload, hi, isBig: false)
                }
            }
            let off = appendExtBytes(Array(payload), align: 4)
            return IFDEntry(tag: tag, bytes: makeEntry(tag: tag, type: 12, count: UInt32(values.count), longValue: off, isBig: isBig))
        }

        // NOTE: BlackLevel (50714), BlackLevelRepeatDim (50713), WhiteLevel (50717),
        // OpcodeList1/2 (51008/51009), ColorMatrix1/2, ForwardMatrix1/2,
        // CFAPattern, CFARepeatPatternDim, and CFAPlaneColor are ALWAYS preserved verbatim from referenceDNG.
        // OpcodeList3 (51022) upgrades DNG 1.6 Opcode 14 (WarpRectilinear2) to universal DNG 1.3 Opcode 1
        // (WarpRectilinear) while preserving FixVignetteRadial / GainMap verbatim and keeping its offset
        // strictly BEFORE StripOffsets so Apple's CIRAWFilter, RawTherapee, Lightroom, and Darktable all
        // rectify Ultra-Wide cleanly with zero double-warp.
        _ = (outputScale, scaledBlackLevels, scaledWhiteLevel)

        func buildRewrittenOpcodeList3Entry(existingEntryOffset e: Int, count cnt: Int) -> IFDEntry? {
            let existingData: Data?
            let origOffset: Int
            if cnt <= 4 {
                origOffset = -1
                existingData = cnt > 0 ? Data(referenceDNG[(e + 8)..<(e + 8 + cnt)]) : nil
            } else {
                origOffset = Int(readU32(referenceDNG, e + 8, isBig))
                guard origOffset >= 8, origOffset + cnt <= referenceDNG.count else { return nil }
                existingData = Data(referenceDNG[origOffset..<(origOffset + cnt)])
            }
            guard let rebuilt = Self.rewriteOpcodeList3ForRectilinear(existingData, isUltraWide: isUltraWide) else {
                return nil
            }
            if hasMergedPixels {
                // extData (payloadBase) is strictly BEFORE pixelOffset (StripOffsets).
                let off = appendExtBytes(Array(rebuilt), align: 4)
                return IFDEntry(tag: 51022, bytes: makeEntry(tag: 51022, type: 7, count: UInt32(rebuilt.count), longValue: off, isBig: isBig))
            } else {
                // Single-frame metadata-only patch: extData sits AFTER StripOffsets (EOF), which CIRAWFilter rejects!
                // Write IN-PLACE at Apple's original OpcodeList3 offset (before StripOffsets) with zero-padding.
                let safePrefixLimit = min(prefixEnd, referenceDNG.count)
                guard cnt > 4,
                      origOffset >= 8,
                      origOffset + cnt <= safePrefixLimit,
                      rebuilt.count <= cnt else {
                    return nil
                }
                var padded = Array(rebuilt)
                if padded.count < cnt {
                    padded.append(contentsOf: repeatElement(UInt8(0), count: cnt - padded.count))
                }
                inPlacePatches.append((offset: origOffset, bytes: padded))
                return IFDEntry(tag: 51022, bytes: makeEntry(tag: 51022, type: 7, count: UInt32(rebuilt.count), longValue: UInt32(origOffset), isBig: isBig))
            }
        }

        // 1. Build Exif SubIFD entries
        var exifEntries: [IFDEntry] = []
        if let eOff = info.exifIFDOffset, eOff + 2 <= referenceDNG.count {
            let eCnt = Int(readU16(referenceDNG, eOff, isBig))
            exifEntries.reserveCapacity(eCnt + 2)
            for i in 0..<eCnt {
                let e = eOff + 2 + i * 12
                guard e + 12 <= referenceDNG.count else { break }
                let tag = readU16(referenceDNG, e, isBig)
                if tag == 37380 || tag == 41989 { continue }
                exifEntries.append(IFDEntry(tag: tag, bytes: Array(referenceDNG[e..<(e + 12)])))
            }
        }
        let biasNum = Int32(round(metadata.highlightBiasEV * 100.0))
        exifEntries.append(makeSRationalEntry(tag: 37380, num: biasNum, den: 100))
        let focal35 = UInt16(max(1, min(65535, Int(metadata.effectiveFocalMM.rounded()))))
        exifEntries.append(IFDEntry(tag: 41989, bytes: makeEntry(tag: 41989, type: 3, count: 1, shortValue: focal35, isBig: isBig)))
        exifEntries.sort { $0.tag < $1.tag }

        // Helper to build Raw IFD tag updates (crop, black/white, noiseProfile, and pixel strip placeholder)
        let applyCrop = metadata.cropFactor > 1.01
        let activeW = max(2, (info.activeAreaRight - info.activeAreaLeft) & ~1)
        let activeH = max(2, (info.activeAreaBottom - info.activeAreaTop) & ~1)
        let rawCropW = Int(floor(Double(activeW) / max(1.0, metadata.cropFactor))) & ~1
        let rawCropH = Int(floor(Double(activeH) / max(1.0, metadata.cropFactor))) & ~1
        let cropW = max(2, min(activeW, rawCropW))
        let cropH = max(2, min(activeH, rawCropH))
        let cropOriginX = max(0, ((activeW - cropW) / 2) & ~1)
        let cropOriginY = max(0, ((activeH - cropH) / 2) & ~1)

        // 2. Build Raw SubIFD entries (when separate from IFD0)
        var rawEntries: [IFDEntry] = []
        if !rawIsIFD0 {
            rawEntries.reserveCapacity(rawCount + 8)
            var sawRawOpcodeList3 = false
            for i in 0..<rawCount {
                let e = rawOff + 2 + i * 12
                let tag = readU16(referenceDNG, e, isBig)
                let typ = readU16(referenceDNG, e + 2, isBig)
                let cnt = Int(readU32(referenceDNG, e + 4, isBig))

                if hasMergedPixels && (tag == 322 || tag == 323 || tag == 324 || tag == 325 ||
                                       tag == 273 || tag == 278 || tag == 279 || tag == 258 || tag == 259 ||
                                       tag == 50712 /* Strip LinearizationTable for linear merged pixels */) {
                    continue
                }
                if applyCrop && (tag == 50719 || tag == 50720) {
                    continue
                }
                if tag == 51022 {
                    sawRawOpcodeList3 = true
                    if let rewritten = buildRewrittenOpcodeList3Entry(existingEntryOffset: e, count: cnt) {
                        rawEntries.append(rewritten)
                        continue
                    }
                }
                if framesMerged > 1 && tag == 51041 {
                    let vals = readNumericArray(referenceDNG, entryOffset: e, type: typ, count: cnt, isBig: isBig)
                    if vals.count >= 2 {
                        let scale = 1.0 / sqrt(Double(max(1, framesMerged)))
                        rawEntries.append(makeDoubleArrayEntry(tag: 51041, values: vals.map { $0 * scale }))
                        continue
                    }
                }
                rawEntries.append(IFDEntry(tag: tag, bytes: Array(referenceDNG[e..<(e + 12)])))
            }
            if !sawRawOpcodeList3 && isUltraWide && hasMergedPixels,
               let fallback = Self.rewriteOpcodeList3ForRectilinear(nil, isUltraWide: true) {
                let off = appendExtBytes(Array(fallback), align: 4)
                rawEntries.append(IFDEntry(tag: 51022, bytes: makeEntry(tag: 51022, type: 7, count: UInt32(fallback.count), longValue: off, isBig: isBig)))
            }
            if applyCrop {
                rawEntries.append(makeLongPairEntry(tag: 50719, v0: UInt32(cropOriginX), v1: UInt32(cropOriginY)))
                rawEntries.append(makeLongPairEntry(tag: 50720, v0: UInt32(cropW), v1: UInt32(cropH)))
            }
            if hasMergedPixels {
                rawEntries.append(IFDEntry(tag: 258, bytes: makeEntry(tag: 258, type: 3, count: 1, shortValue: 16, isBig: isBig)))
                rawEntries.append(IFDEntry(tag: 259, bytes: makeEntry(tag: 259, type: 3, count: 1, shortValue: 1, isBig: isBig)))
                // Tag 273 StripOffsets inserted once final pixelOffset is known
                rawEntries.append(IFDEntry(tag: 278, bytes: makeEntry(tag: 278, type: 4, count: 1, longValue: UInt32(height), isBig: isBig)))
                rawEntries.append(IFDEntry(tag: 279, bytes: makeEntry(tag: 279, type: 4, count: 1, longValue: UInt32(width * height * 2), isBig: isBig)))
            }
        }

        // 3. Build IFD0 entries (preserving all other tags & SubIFD siblings)
        var ifd0Entries: [IFDEntry] = []
        ifd0Entries.reserveCapacity(ifd0Count + 10)
        var subIFDList: [UInt32] = []
        var subIFDReplaceIdx: Int? = nil
        var sawIFD0OpcodeList3 = false

        for i in 0..<ifd0Count {
            let e = ifd0Off + 2 + i * 12
            let tag = readU16(referenceDNG, e, isBig)
            let typ = readU16(referenceDNG, e + 2, isBig)
            let cnt = Int(readU32(referenceDNG, e + 4, isBig))

            if tag == 270 || tag == 305 || tag == 50730 || tag == 34665 {
                continue // Replaced cleanly below
            }
            if validatedAsShotNeutral != nil && tag == 50728 {
                continue // Replaced cleanly below with exact locked WB AsShotNeutral
            }
            if !rawIsIFD0 && tag == 330 {
                if cnt == 1 {
                    let off = readU32(referenceDNG, e + 8, isBig)
                    subIFDList = [off]
                    if Int(off) == rawOff { subIFDReplaceIdx = 0 }
                } else if cnt > 1 {
                    let arrOff = Int(readU32(referenceDNG, e + 8, isBig))
                    for k in 0..<cnt where arrOff + k * 4 + 4 <= referenceDNG.count {
                        let off = readU32(referenceDNG, arrOff + k * 4, isBig)
                        if Int(off) == rawOff { subIFDReplaceIdx = k }
                        subIFDList.append(off)
                    }
                }
                continue
            }
            if framesMerged > 1 && tag == 51041 {
                let vals = readNumericArray(referenceDNG, entryOffset: e, type: typ, count: cnt, isBig: isBig)
                if vals.count >= 2 {
                    let scale = 1.0 / sqrt(Double(max(1, framesMerged)))
                    ifd0Entries.append(makeDoubleArrayEntry(tag: 51041, values: vals.map { $0 * scale }))
                    continue
                }
            }
            if hasMergedPixels && tag == 50712 {
                continue // Strip LinearizationTable for linear merged pixels
            }
            if rawIsIFD0 {
                if hasMergedPixels && (tag == 322 || tag == 323 || tag == 324 || tag == 325 ||
                                       tag == 273 || tag == 278 || tag == 279 || tag == 258 || tag == 259) {
                    continue
                }
                if applyCrop && (tag == 50719 || tag == 50720) { continue }
                if tag == 51022 {
                    sawIFD0OpcodeList3 = true
                    if let rewritten = buildRewrittenOpcodeList3Entry(existingEntryOffset: e, count: cnt) {
                        ifd0Entries.append(rewritten)
                        continue
                    }
                }
            }
            ifd0Entries.append(IFDEntry(tag: tag, bytes: Array(referenceDNG[e..<(e + 12)])))
        }

        if rawIsIFD0 {
            if !sawIFD0OpcodeList3 && isUltraWide && hasMergedPixels,
               let fallback = Self.rewriteOpcodeList3ForRectilinear(nil, isUltraWide: true) {
                let off = appendExtBytes(Array(fallback), align: 4)
                ifd0Entries.append(IFDEntry(tag: 51022, bytes: makeEntry(tag: 51022, type: 7, count: UInt32(fallback.count), longValue: off, isBig: isBig)))
            }
            if applyCrop {
                ifd0Entries.append(makeLongPairEntry(tag: 50719, v0: UInt32(cropOriginX), v1: UInt32(cropOriginY)))
                ifd0Entries.append(makeLongPairEntry(tag: 50720, v0: UInt32(cropW), v1: UInt32(cropH)))
            }
            if hasMergedPixels {
                ifd0Entries.append(IFDEntry(tag: 258, bytes: makeEntry(tag: 258, type: 3, count: 1, shortValue: 16, isBig: isBig)))
                ifd0Entries.append(IFDEntry(tag: 259, bytes: makeEntry(tag: 259, type: 3, count: 1, shortValue: 1, isBig: isBig)))
                // Tag 273 StripOffsets inserted once final pixelOffset is known
                ifd0Entries.append(IFDEntry(tag: 278, bytes: makeEntry(tag: 278, type: 4, count: 1, longValue: UInt32(height), isBig: isBig)))
                ifd0Entries.append(IFDEntry(tag: 279, bytes: makeEntry(tag: 279, type: 4, count: 1, longValue: UInt32(width * height * 2), isBig: isBig)))
            }
        }

        // Standard System A v2 IFD0 tags
        ifd0Entries.append(makeASCIIEntry(tag: 270, text: imageDescription))
        ifd0Entries.append(makeASCIIEntry(tag: 305, text: softwareTagValue))
        let finalBaselineEV = effectiveBaselineExposureEV(
            factoryEV: info.factoryBaselineExposureEV,
            deltaCompensationEV: clampedBaselineEV,
            metadata: metadata
        )
        let blNum = Int32(round(finalBaselineEV * 1000.0))
        ifd0Entries.append(makeSRationalEntry(tag: 50730, num: blNum, den: 1000))
        if let neutral = validatedAsShotNeutral {
            let den: UInt32 = 100_000
            let rNum = UInt32(max(1, Int((neutral.gr * Double(den)).rounded())))
            let bNum = UInt32(max(1, Int((neutral.gb * Double(den)).rounded())))
            ifd0Entries.append(makeRationalArrayEntry(
                tag: 50728,
                values: [(rNum, den), (den, den), (bNum, den)]
            ))
        }

        // Reserve external SubIFD offset array if count > 1 (patched once newRawIFDOffset is known)
        var subIFDArrayExtOffset: Int? = nil
        if !rawIsIFD0 && subIFDList.count > 1 {
            alignExt(4)
            subIFDArrayExtOffset = extData.count
            let arrayFileOffset = UInt32(payloadBase + extData.count)
            for off in subIFDList { appendU32(&extData, off, isBig: isBig) }
            ifd0Entries.append(IFDEntry(tag: 330, bytes: makeEntry(tag: 330, type: 4, count: UInt32(subIFDList.count), longValue: arrayFileOffset, isBig: isBig)))
        }

        // Compute deterministic 4-byte-aligned IFD offsets and 16-byte-aligned pixel offset
        let newExifIFDOffset = (payloadBase + extData.count + 3) & ~3
        let newExifIFDSize = 2 + exifEntries.count * 12 + 4

        let finalRawEntryCount = rawEntries.count + ((!rawIsIFD0 && hasMergedPixels) ? 1 : 0)
        let newRawIFDOffset = (newExifIFDOffset + newExifIFDSize + 3) & ~3
        let newRawIFDSize = rawIsIFD0 ? 0 : (2 + finalRawEntryCount * 12 + 4)

        let extraSubIFDEntry = (!rawIsIFD0 && subIFDList.count == 1) ? 1 : 0
        let extraRawStripEntryInIFD0 = (rawIsIFD0 && hasMergedPixels) ? 1 : 0
        let finalIFD0Count = ifd0Entries.count + 1 /* ExifIFD 34665 */ + extraSubIFDEntry + extraRawStripEntryInIFD0
        let newIFD0Offset = (newRawIFDOffset + newRawIFDSize + 3) & ~3
        let newIFD0Size = 2 + finalIFD0Count * 12 + 4

        let pixelOffset = (newIFD0Offset + newIFD0Size + 15) & ~15

        // Finalize pointers now that every IFD offset and pixelOffset is exact
        if !rawIsIFD0 {
            if hasMergedPixels {
                rawEntries.append(IFDEntry(tag: 273, bytes: makeEntry(tag: 273, type: 4, count: 1, longValue: UInt32(pixelOffset), isBig: isBig)))
            }
            rawEntries.sort { $0.tag < $1.tag }

            if subIFDList.count == 1 {
                ifd0Entries.append(IFDEntry(tag: 330, bytes: makeEntry(tag: 330, type: 4, count: 1, longValue: UInt32(newRawIFDOffset), isBig: isBig)))
            } else if let arrExtOff = subIFDArrayExtOffset, let repIdx = subIFDReplaceIdx {
                writeU32(&extData, offset: arrExtOff + repIdx * 4, value: UInt32(newRawIFDOffset), isBig: isBig)
            }
        } else if hasMergedPixels {
            ifd0Entries.append(IFDEntry(tag: 273, bytes: makeEntry(tag: 273, type: 4, count: 1, longValue: UInt32(pixelOffset), isBig: isBig)))
        }

        ifd0Entries.append(IFDEntry(tag: 34665, bytes: makeEntry(tag: 34665, type: 4, count: 1, longValue: UInt32(newExifIFDOffset), isBig: isBig)))
        ifd0Entries.sort { $0.tag < $1.tag }

        // Assemble output DNG with pre-reserved exact capacity and ONE single memcpy for the pixel strip!
        let pixelByteCount = hasMergedPixels ? (width * height * 2) : 0
        var out = Data()
        out.reserveCapacity(pixelOffset + pixelByteCount)
        out.append(referenceDNG.prefix(min(prefixEnd, referenceDNG.count)))
        if out.count < payloadBase {
            out.append(Data(count: payloadBase - out.count))
        }
        for patch in inPlacePatches {
            if patch.offset >= 0 && patch.offset + patch.bytes.count <= out.count {
                out.replaceSubrange(patch.offset..<(patch.offset + patch.bytes.count), with: patch.bytes)
            }
        }

        // Redirect TIFF header IFD0 pointer (bytes 4..8) to our new sorted IFD0
        writeU32(&out, offset: 4, value: UInt32(newIFD0Offset), isBig: isBig)

        // Append external payload block
        out.append(extData)

        // Append new sorted Exif SubIFD
        if out.count < newExifIFDOffset { out.append(Data(count: newExifIFDOffset - out.count)) }
        appendU16(&out, UInt16(exifEntries.count), isBig: isBig)
        for entry in exifEntries { out.append(contentsOf: entry.bytes) }
        appendU32(&out, exifNext, isBig: isBig)

        // Append new sorted Raw SubIFD (if separate from IFD0)
        if !rawIsIFD0 {
            if out.count < newRawIFDOffset { out.append(Data(count: newRawIFDOffset - out.count)) }
            appendU16(&out, UInt16(rawEntries.count), isBig: isBig)
            for entry in rawEntries { out.append(contentsOf: entry.bytes) }
            appendU32(&out, rawNext, isBig: isBig)
        }

        // Append new sorted IFD0
        if out.count < newIFD0Offset { out.append(Data(count: newIFD0Offset - out.count)) }
        appendU16(&out, UInt16(ifd0Entries.count), isBig: isBig)
        for entry in ifd0Entries { out.append(contentsOf: entry.bytes) }
        appendU32(&out, ifd0Next, isBig: isBig)

        // Append uncompressed 16-bit Bayer pixels matching DNG byte order
        if let mergedPixelBytes {
            if out.count < pixelOffset { out.append(Data(count: pixelOffset - out.count)) }
            if let base = mergedPixelBytes.baseAddress {
                out.append(base.assumingMemoryBound(to: UInt8.self), count: pixelByteCount)
            }
        } else if let mergedPixelsHostOrder {
            if out.count < pixelOffset { out.append(Data(count: pixelOffset - out.count)) }
            if isBig {
                var swapped = [UInt16](repeating: 0, count: mergedPixelsHostOrder.count)
                for i in 0..<mergedPixelsHostOrder.count { swapped[i] = mergedPixelsHostOrder[i].bigEndian }
                swapped.withUnsafeBytes { out.append($0.bindMemory(to: UInt8.self)) }
            } else {
                mergedPixelsHostOrder.withUnsafeBytes { out.append($0.bindMemory(to: UInt8.self)) }
            }
        }
        return out
    }

    /// Legacy DNG pixel patcher preserved for full backward compatibility.
    static func patchDNG(referenceDNG: Data, mergedPixels: [UInt16], width: Int, height: Int) -> Data? {
        guard let info = inspectDNG(referenceDNG) else { return nil }
        let meta = MergeMetadata()
        let finalBaselineEV = effectiveBaselineExposureEV(
            factoryEV: info.factoryBaselineExposureEV,
            deltaCompensationEV: 0.0,
            metadata: meta
        )
        return patchDNGV2(
            referenceDNG: referenceDNG,
            mergedPixels: mergedPixels,
            width: width,
            height: height,
            outputScale: 1,
            scaledBlackLevels: info.blackLevels,
            scaledWhiteLevel: info.whiteLevel,
            metadata: meta,
            clampedBaselineEV: 0.0,
            imageDescription: "frames=1/1;ref=0;gyro=0.000;lens=24mm;crop=1.00;hiBias=+0.00EV;bl=\(String(format: "%+.2f", finalBaselineEV))EV",
            framesMerged: 1
        )
    }

    // MARK: - Universal DNG 1.3 WarpRectilinear (Opcode 1) Helpers

    /// Empirically calibrated iPhone 17 Pro Ultra-Wide inverse radial polynomial (`sum(kr) = 0.9585 <= 1.0`).
    static let iPhone17ProUltraWideFallbackWarpKR: [Double] = [0.98674, 0.03727, -0.04708, -0.01839]

    @inline(__always)
    private static func readBEU32(_ d: Data, _ off: Int) -> UInt32 {
        let i = d.startIndex + off
        return (UInt32(d[i]) << 24) | (UInt32(d[i + 1]) << 16) | (UInt32(d[i + 2]) << 8) | UInt32(d[i + 3])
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

    private static func appendBEDouble(_ d: inout Data, _ v: Double) {
        let bits = v.bitPattern
        appendU32(&d, UInt32((bits >> 32) & 0xFFFF_FFFF), isBig: true)
        appendU32(&d, UInt32(bits & 0xFFFF_FFFF), isBig: true)
    }

    /// Fits DNG 1.3 Opcode 1 (`WarpRectilinear`) inverse polynomial
    /// `r_src ≈ r_dst * (kr0 + kr1*r_dst^2 + kr2*r_dst^4 + kr3*r_dst^6)`
    /// against Apple's DNG 1.6 Opcode 14 (`WarpRectilinear2`) 15-term forward radial polynomial.
    static func fitInverseWarpRectilinear(fromWarpRectilinear2Payload payload: Data) -> (kr: [Double], cx: Double, cy: Double)? {
        guard payload.count >= 124 else { return nil }
        let nPlanes = readBEU32(payload, 0)
        guard nPlanes >= 1 && nPlanes <= 4 else { return nil }

        var c = [Double](repeating: 0.0, count: 15)
        for k in 0..<15 {
            let v = readBEDouble(payload, 4 + k * 8)
            guard v.isFinite else { return nil }
            c[k] = v
        }

        var cx = 0.5
        var cy = 0.5
        if payload.count >= 172 {
            let rawCx = readBEDouble(payload, 156)
            let rawCy = readBEDouble(payload, 164)
            if rawCx.isFinite && rawCx >= 0.25 && rawCx <= 0.75 { cx = rawCx }
            if rawCy.isFinite && rawCy >= 0.25 && rawCy <= 0.75 { cy = rawCy }
        }

        // Sample 201 radii r_src in [0.0, 1.0], evaluate forward polynomial, verify strict monotonicity.
        let sampleCount = 201
        var rSrcSamples = [Double]()
        var rDstSamples = [Double]()
        rSrcSamples.reserveCapacity(sampleCount)
        rDstSamples.reserveCapacity(sampleCount)

        var prevRDst = -1.0
        for i in 0..<sampleCount {
            let rSrc = Double(i) / Double(sampleCount - 1)
            var rPow = rSrc
            var rDst = 0.0
            for k in 0..<15 {
                rDst += c[k] * rPow
                rPow *= rSrc
            }
            guard rDst.isFinite else { return nil }
            if i == 0 {
                if abs(rDst) > 1e-6 { return nil }
            } else if rDst <= prevRDst {
                return nil
            }
            prevRDst = rDst
            rSrcSamples.append(rSrc)
            rDstSamples.append(rDst)
        }
        guard let maxRDst = rDstSamples.last, maxRDst > 0.2 && maxRDst < 5.0 else { return nil }

        // Build 4x4 normal equations A^T A x = A^T b for basis [r_dst, r_dst^3, r_dst^5, r_dst^7].
        var mat = [[Double]](repeating: [Double](repeating: 0.0, count: 5), count: 4)
        for idx in 1..<sampleCount {
            let rd = rDstSamples[idx]
            let rs = rSrcSamples[idx]
            let rd2 = rd * rd
            let rd3 = rd * rd2
            let rd5 = rd3 * rd2
            let rd7 = rd5 * rd2
            let row = [rd, rd3, rd5, rd7]
            for r in 0..<4 {
                mat[r][4] += row[r] * rs
                for col in 0..<4 {
                    mat[r][col] += row[r] * row[col]
                }
            }
        }

        // Gaussian elimination with partial pivoting.
        for col in 0..<4 {
            var pivotRow = col
            var maxAbs = abs(mat[col][col])
            for r in (col + 1)..<4 {
                let candidate = abs(mat[r][col])
                if candidate > maxAbs {
                    maxAbs = candidate
                    pivotRow = r
                }
            }
            guard maxAbs > 1e-12 else { return nil }
            if pivotRow != col {
                mat.swapAt(col, pivotRow)
            }
            let pivotVal = mat[col][col]
            for r in (col + 1)..<4 {
                let factor = mat[r][col] / pivotVal
                for j in col..<5 {
                    mat[r][j] -= factor * mat[col][j]
                }
            }
        }

        var kr = [Double](repeating: 0.0, count: 4)
        for i in stride(from: 3, through: 0, by: -1) {
            var sum = mat[i][4]
            for j in (i + 1)..<4 {
                sum -= mat[i][j] * kr[j]
            }
            let val = sum / mat[i][i]
            guard val.isFinite else { return nil }
            kr[i] = val
        }
        guard kr[0] > 0.5 && kr[0] < 1.5 else { return nil }

        // Clamp scale strictly so r_src(1.0) = kr0 + kr1 + kr2 + kr3 <= 1.0 (zero border smearing).
        let krSum = kr[0] + kr[1] + kr[2] + kr[3]
        guard krSum > 0.25 else { return nil }
        if krSum > 1.0 {
            let inv = 1.0 / krSum
            for i in 0..<4 { kr[i] *= inv }
        }
        return (kr: kr, cx: cx, cy: cy)
    }

    /// Encodes a single standard DNG 1.3 Opcode 1 (`WarpRectilinear`, 84 bytes total: 16B header + 68B payload).
    static func makeWarpRectilinearOpcode1(kr: [Double], cx: Double = 0.5, cy: Double = 0.5) -> Data {
        let k0 = kr.count > 0 && kr[0].isFinite ? kr[0] : 1.0
        let k1 = kr.count > 1 && kr[1].isFinite ? kr[1] : 0.0
        let k2 = kr.count > 2 && kr[2].isFinite ? kr[2] : 0.0
        let k3 = kr.count > 3 && kr[3].isFinite ? kr[3] : 0.0
        let safeCx = (cx.isFinite && cx >= 0.0 && cx <= 1.0) ? cx : 0.5
        let safeCy = (cy.isFinite && cy >= 0.0 && cy <= 1.0) ? cy : 0.5

        var d = Data()
        d.reserveCapacity(84)
        appendU32(&d, 1, isBig: true)           // Opcode ID = 1 (WarpRectilinear)
        appendU32(&d, 0x0103_0000, isBig: true) // DNG spec version 1.3.0.0
        appendU32(&d, 0, isBig: true)           // Flags = 0 (mandatory)
        appendU32(&d, 68, isBig: true)          // ParamBytes = 4 + 6*8 + 2*8 = 68
        appendU32(&d, 1, isBig: true)           // nPlanes = 1
        appendBEDouble(&d, k0)
        appendBEDouble(&d, k1)
        appendBEDouble(&d, k2)
        appendBEDouble(&d, k3)
        appendBEDouble(&d, 0.0)                 // kt0 = 0.0
        appendBEDouble(&d, 0.0)                 // kt1 = 0.0
        appendBEDouble(&d, safeCx)
        appendBEDouble(&d, safeCy)
        return d
    }

    /// Rewrites DNG `OpcodeList3` (Tag 51022) so universal DNG 1.3 `WarpRectilinear` (Opcode 1) replaces
    /// DNG 1.6 `WarpRectilinear2` (Opcode 14) with zero double-warp while preserving all non-warp opcodes
    /// (`FixVignetteRadial` id=3, `GainMap` id=9, etc.) verbatim **BEFORE** geometric `WarpRectilinear` (Opcode 1)
    /// per Adobe DNG Spec 1.3–1.6.
    /// Returns `nil` when the existing `OpcodeList3` should be kept verbatim.
    static func rewriteOpcodeList3ForRectilinear(_ existing: Data?, isUltraWide: Bool) -> Data? {
        if let existing, !existing.isEmpty {
            guard existing.count >= 4 else { return nil }
            let opCount = Int(readBEU32(existing, 0))
            guard opCount >= 0 && opCount <= 64 else { return nil }

            struct ParsedOpcode {
                let id: UInt32
                let raw: Data
                let payload: Data
            }
            var parsed: [ParsedOpcode] = []
            parsed.reserveCapacity(opCount)
            var pos = 4
            for _ in 0..<opCount {
                guard pos + 16 <= existing.count else { return nil }
                let id = readBEU32(existing, pos)
                let size = Int(readBEU32(existing, pos + 12))
                guard size >= 0, pos + 16 + size <= existing.count else { return nil }
                let rawStart = existing.startIndex + pos
                let payStart = rawStart + 16
                let rawEnd = payStart + size
                parsed.append(ParsedOpcode(
                    id: id,
                    raw: Data(existing[rawStart..<rawEnd]),
                    payload: Data(existing[payStart..<rawEnd])
                ))
                pos += 16 + size
            }

            let hasOpcode14 = parsed.contains { $0.id == 14 }
            let hasOpcode1 = parsed.contains { $0.id == 1 }

            if hasOpcode14 {
                // Emit all non-warp opcodes (FixVignetteRadial id=3, GainMap id=9, etc.) FIRST in original order,
                // then append a single universal DNG 1.3 WarpRectilinear (id=1) LAST.
                var warpOp1: Data? = nil
                for op in parsed where op.id == 14 {
                    if let fit = fitInverseWarpRectilinear(fromWarpRectilinear2Payload: op.payload) {
                        warpOp1 = makeWarpRectilinearOpcode1(kr: fit.kr, cx: fit.cx, cy: fit.cy)
                        break
                    } else if isUltraWide {
                        warpOp1 = makeWarpRectilinearOpcode1(kr: iPhone17ProUltraWideFallbackWarpKR)
                        break
                    } else {
                        return nil
                    }
                }
                guard let finalWarp = warpOp1 else { return nil }
                let preWarpOps = parsed.filter { $0.id != 14 && $0.id != 1 }.map { $0.raw }
                var out = Data()
                appendU32(&out, UInt32(preWarpOps.count + 1), isBig: true)
                for chunk in preWarpOps { out.append(chunk) }
                out.append(finalWarp)
                return out
            } else if hasOpcode1 {
                // If any photometric/vignetting opcode (FixVignetteRadial id=3 or GainMap id=9) appears AFTER
                // WarpRectilinear (id=1), reorder so all non-warp opcodes execute BEFORE WarpRectilinear (id=1).
                let firstWarpIdx = parsed.firstIndex { $0.id == 1 } ?? parsed.count
                let hasMisorderedPhotometric = parsed.indices.contains { idx in
                    idx > firstWarpIdx && (parsed[idx].id == 3 || parsed[idx].id == 9)
                }
                guard hasMisorderedPhotometric,
                      let warpOp1 = parsed.first(where: { $0.id == 1 })?.raw else {
                    // Already in spec order — keep verbatim.
                    return nil
                }
                let preWarpOps = parsed.filter { $0.id != 1 }.map { $0.raw }
                var out = Data()
                appendU32(&out, UInt32(preWarpOps.count + 1), isBig: true)
                for chunk in preWarpOps { out.append(chunk) }
                out.append(warpOp1)
                return out
            } else if isUltraWide {
                // Emit all existing non-warp opcodes (e.g. GainMap/FixVignetteRadial) FIRST,
                // then append fallback Ultra-Wide WarpRectilinear (id=1) LAST.
                var out = Data()
                appendU32(&out, UInt32(parsed.count + 1), isBig: true)
                for op in parsed { out.append(op.raw) }
                out.append(makeWarpRectilinearOpcode1(kr: iPhone17ProUltraWideFallbackWarpKR))
                return out
            } else {
                return nil
            }
        } else if isUltraWide {
            var out = Data()
            appendU32(&out, 1, isBig: true)
            out.append(makeWarpRectilinearOpcode1(kr: iPhone17ProUltraWideFallbackWarpKR))
            return out
        } else {
            return nil
        }
    }

    // MARK: - Binary TIFF Helpers

    @inline(__always)
    private static func readU16(_ d: Data, _ off: Int, _ isBig: Bool) -> UInt16 {
        let a = UInt16(d[off]), b = UInt16(d[off + 1])
        return isBig ? ((a << 8) | b) : ((b << 8) | a)
    }

    @inline(__always)
    private static func readU32(_ d: Data, _ off: Int, _ isBig: Bool) -> UInt32 {
        let b0 = UInt32(d[off]), b1 = UInt32(d[off + 1]), b2 = UInt32(d[off + 2]), b3 = UInt32(d[off + 3])
        return isBig ? ((b0 << 24) | (b1 << 16) | (b2 << 8) | b3) : ((b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
    }

    @inline(__always)
    private static func readScalar(_ d: Data, _ off: Int, typ: UInt16, isBig: Bool) -> UInt32 {
        if typ == 3 { return UInt32(readU16(d, off, isBig)) }
        return readU32(d, off, isBig)
    }

    private static func writeU32(_ d: inout Data, offset: Int, value: UInt32, isBig: Bool) {
        if isBig {
            d[offset]     = UInt8((value >> 24) & 0xFF)
            d[offset + 1] = UInt8((value >> 16) & 0xFF)
            d[offset + 2] = UInt8((value >> 8) & 0xFF)
            d[offset + 3] = UInt8(value & 0xFF)
        } else {
            d[offset]     = UInt8(value & 0xFF)
            d[offset + 1] = UInt8((value >> 8) & 0xFF)
            d[offset + 2] = UInt8((value >> 16) & 0xFF)
            d[offset + 3] = UInt8((value >> 24) & 0xFF)
        }
    }

    private static func appendU16(_ d: inout Data, _ v: UInt16, isBig: Bool) {
        if isBig { d.append(UInt8(v >> 8)); d.append(UInt8(v & 0xFF)) }
        else { d.append(UInt8(v & 0xFF)); d.append(UInt8(v >> 8)) }
    }

    private static func appendU32(_ d: inout Data, _ v: UInt32, isBig: Bool) {
        if isBig {
            d.append(UInt8((v >> 24) & 0xFF)); d.append(UInt8((v >> 16) & 0xFF))
            d.append(UInt8((v >> 8) & 0xFF)); d.append(UInt8(v & 0xFF))
        } else {
            d.append(UInt8(v & 0xFF)); d.append(UInt8((v >> 8) & 0xFF))
            d.append(UInt8((v >> 16) & 0xFF)); d.append(UInt8((v >> 24) & 0xFF))
        }
    }

    private static func makeEntry(tag: UInt16, type: UInt16, count: UInt32, shortValue: UInt16, isBig: Bool) -> [UInt8] {
        var d = Data()
        appendU16(&d, tag, isBig: isBig)
        appendU16(&d, type, isBig: isBig)
        appendU32(&d, count, isBig: isBig)
        appendU16(&d, shortValue, isBig: isBig)
        appendU16(&d, 0, isBig: isBig)
        return Array(d)
    }

    private static func makeEntry(tag: UInt16, type: UInt16, count: UInt32, longValue: UInt32, isBig: Bool) -> [UInt8] {
        var d = Data()
        appendU16(&d, tag, isBig: isBig)
        appendU16(&d, type, isBig: isBig)
        appendU32(&d, count, isBig: isBig)
        appendU32(&d, longValue, isBig: isBig)
        return Array(d)
    }

    // MARK: - Metal Helpers

    /// Computes exact power-of-two bit shift between `CVPixelBuffer` (e.g. 14-bit left-aligned 0..16380)
    /// and the DNG header's `BlackLevel`/`WhiteLevel` (e.g. 12-bit 528..4095) using a 64x64 grid dark-floor
    /// `p01` and `p995`/`maxVal` match — never mis-detecting dim indoor/highlight-biased scenes as shift=0.
    static func detectBitShift(pixelBuffer: CVPixelBuffer, w: Int, h: Int, blackLevel: Int, whiteLevel: Int) -> Int {
        let fmt = CVPixelBufferGetPixelFormatType(pixelBuffer)
        let pbBits: Int
        switch fmt {
        case kCVPixelFormatType_14Bayer_GRBG, kCVPixelFormatType_14Bayer_RGGB,
             kCVPixelFormatType_14Bayer_BGGR, kCVPixelFormatType_14Bayer_GBRG:
            pbBits = 14
        default:
            pbBits = 16
        }
        let dngBits = Int(round(log2(Double(max(whiteLevel, 255) + 1))))
        let formatGuess = max(0, min(4, pbBits - dngBits))

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return formatGuess }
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
        guard !samples.isEmpty else {
            log.info("BayerBurst detectBitShift: empty samples dngBlack=\(blackLevel) dngWhite=\(whiteLevel) -> shift=\(formatGuess)")
            return formatGuess
        }
        samples.sort()
        let p01 = Double(samples[min(samples.count - 1, max(0, (samples.count * 1) / 100))])
        let p995 = Double(samples[min(samples.count - 1, max(0, (samples.count * 995) / 1000))])
        let maxD = Double(maxVal)

        let chosenShift: Int
        if blackLevel >= 16 {
            let fgBlack = Double(blackLevel) * Double(1 << formatGuess)
            let fgWhite = Double(whiteLevel) * Double(1 << formatGuess)
            if maxD <= fgWhite * 1.08 && p01 >= fgBlack * 0.72 {
                chosenShift = formatGuess
            } else {
                var bestShift: Int? = nil
                var bestDist = Double.infinity
                for s in 0...4 {
                    let scaledBlack = Double(blackLevel) * Double(1 << s)
                    let scaledWhite = Double(whiteLevel) * Double(1 << s)
                    guard maxD <= scaledWhite * 1.08, p01 >= scaledBlack * 0.70 else { continue }
                    let dist = abs(log2(max(p01, 1.0) / max(scaledBlack, 1.0)))
                    if dist < bestDist - 1e-6 || (abs(dist - bestDist) <= 1e-6 && s == formatGuess) {
                        bestDist = dist
                        bestShift = s
                    }
                }
                if let bestShift {
                    chosenShift = bestShift
                } else {
                    // Fallback: smallest shift containing maxVal (preferring formatGuess if valid)
                    if maxD <= fgWhite * 1.08 {
                        chosenShift = formatGuess
                    } else {
                        chosenShift = (0...4).first { maxD <= Double(whiteLevel) * Double(1 << $0) * 1.08 } ?? formatGuess
                    }
                }
            }
        } else {
            // BlackLevel < 16: pick smallest shift fitting maxVal within whiteLevel * 1.08
            chosenShift = (0...4).first { maxD <= Double(whiteLevel) * Double(1 << $0) * 1.08 } ?? formatGuess
        }

        log.info("BayerBurst detectBitShift: p01=\(Int(p01.rounded())) p995=\(Int(p995.rounded())) max=\(maxVal) dngBlack=\(blackLevel) dngWhite=\(whiteLevel) fmtGuess=\(formatGuess) -> shift=\(chosenShift)")
        return chosenShift
    }

    /// Checks whether a DNG `LinearizationTable` (tag 50712) is non-identity and matches raw pre-LUT
    /// pixel values in `CVPixelBuffer` (as opposed to already-linear `14Bayer` buffers).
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
            if Int(lut[i]) != i {
                isNonIdentity = true
                break
            }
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

    private static func uploadBayerU16Into(
        _ tex: MTLTexture,
        pixelBuffer: CVPixelBuffer,
        w: Int,
        h: Int,
        linearizationTable: [UInt16]? = nil,
        scratchBuffer: inout [UInt16]
    ) -> Bool {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return false }
        let rowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard rowBytes >= w * 2, tex.width == w, tex.height == h else { return false }
        if let lut = linearizationTable, !lut.isEmpty {
            let maxIdx = lut.count - 1
            let needed = w * h
            if scratchBuffer.count != needed {
                scratchBuffer = [UInt16](repeating: 0, count: needed)
            }
            scratchBuffer.withUnsafeMutableBufferPointer { dst in
                guard let dstBase = dst.baseAddress else { return }
                for y in 0..<h {
                    let srcRow = base.advanced(by: y * rowBytes).assumingMemoryBound(to: UInt16.self)
                    let dstRow = dstBase.advanced(by: y * w)
                    for x in 0..<w {
                        let rawIdx = min(Int(srcRow[x]), maxIdx)
                        dstRow[x] = lut[rawIdx]
                    }
                }
            }
            scratchBuffer.withUnsafeBytes { ptr in
                guard let ptrBase = ptr.baseAddress else { return }
                tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: ptrBase, bytesPerRow: w * 2)
            }
        } else {
            tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: base, bytesPerRow: rowBytes)
        }
        return true
    }

    private static func uploadBayerU16(
        _ device: MTLDevice,
        pixelBuffer: CVPixelBuffer,
        w: Int,
        h: Int,
        linearizationTable: [UInt16]? = nil
    ) -> MTLTexture? {
        guard let tex = makeTex(device, w: w, h: h, fmt: .r16Uint, usage: [.shaderRead]) else { return nil }
        var scratch: [UInt16] = []
        guard uploadBayerU16Into(
            tex,
            pixelBuffer: pixelBuffer,
            w: w,
            h: h,
            linearizationTable: linearizationTable,
            scratchBuffer: &scratch
        ) else { return nil }
        return tex
    }

    private static func makeTex(
        _ device: MTLDevice,
        w: Int,
        h: Int,
        fmt: MTLPixelFormat,
        usage: MTLTextureUsage,
        storageMode: MTLStorageMode = .shared
    ) -> MTLTexture? {
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: w, height: h, mipmapped: false)
        desc.usage = usage
        desc.storageMode = storageMode
        return device.makeTexture(descriptor: desc)
    }

    private static func dispatch(_ cb: MTLCommandBuffer, _ pso: MTLComputePipelineState, w: Int, h: Int,
                                 bind: (MTLComputeCommandEncoder) -> Void) {
        guard w > 0, h > 0, let enc = cb.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pso)
        bind(enc)
        let tw = min(16, pso.threadExecutionWidth)
        let th = max(1, min(16, pso.maxTotalThreadsPerThreadgroup / tw))
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
        enc.endEncoding()
    }

    private static func dispatch3D(_ cb: MTLCommandBuffer, _ pso: MTLComputePipelineState, w: Int, h: Int, d: Int,
                                   bind: (MTLComputeCommandEncoder) -> Void) {
        guard w > 0, h > 0, d > 0, let enc = cb.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pso)
        bind(enc)
        let tw = min(16, pso.threadExecutionWidth)
        let th = max(1, min(16, pso.maxTotalThreadsPerThreadgroup / tw))
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: d),
                            threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
        enc.endEncoding()
    }

    // MARK: - Embedded Metal Compute Kernels (Hasinoff HDR+ / Project Indigo System A v2)

    private static let metalSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct SharpnessParams {
        float4 blackPB;
        uint roiX0;
        uint roiY0;
        uint roiW;
        uint roiH;
        uint bayerW;
        uint bayerH;
        uint g0x;
        uint g0y;
        uint g1x;
        uint g1y;
        float meanFloor;
        float satLimit;
    };

    struct QuadParams {
        float4 blackPB;
        float4 invSpanPB;
        uint quadW;
        uint quadH;
        uint g0x;
        uint g0y;
        uint g1x;
        uint g1y;
        uint pad0;
        uint pad1;
    };

    struct AlignParams {
        uint width;
        uint height;
        uint tilesX;
        uint tilesY;
        int hasPrev;
        uint prevTilesX;
        uint prevTilesY;
        int scaleX;
        int scaleY;
        int step;
    };

    struct AccumInitParams {
        float4 blackPB;
        float4 invSpanPB;
        uint bayerW;
        uint bayerH;
        uint pad0;
        uint pad1;
    };

    struct DCTMergeParams {
        float4 blackPB;
        float4 invSpanPB;
        float4 noiseAlpha;
        float4 noiseBeta;
        uint quadW;
        uint quadH;
        uint tilesX;
        uint tilesY;
        uint blocksX;
        uint blocksY;
        int offsetX;
        int offsetY;
    };

    struct FinalizeParams {
        float4 outBlack;
        float4 outSpan;
        uint bayerW;
        uint bayerH;
        float outWhite;
        uint outputBigEndian;
    };

    struct ParityParams {
        float4 refBlack;
        float4 refInvSpan;
        float4 outBlack;
        float4 outInvSpan;
        uint roiQX0;
        uint roiQY0;
        uint roiQW;
        uint roiQH;
        uint bayerW;
        uint bayerH;
        uint outWhite;
        uint mergedBigEndian;
        float sumScale;
        uint pad0;
        uint pad1;
        uint pad2;
    };

    struct DemosaicParams {
        float4 blackLevels;
        float4 invSpans;
        float4 m0;
        float4 m1;
        float4 m2;
        uint width;
        uint height;
        uint cfa00;
        uint cfa10;
        uint cfa01;
        uint cfa11;
        uint pad0;
        uint pad1;
    };

    /// Sharpest-frame scoring kernel: computes local-mean-normalized same-channel green Laplacian energy
    /// over the central 70% ROI (15%..85%) using deterministic threadgroup reduction.
    kernel void bayerGreenLaplacianEnergy(
        texture2d<uint, access::read> bayer [[texture(0)]],
        device float2* tileSums             [[buffer(0)]],
        constant SharpnessParams& p         [[buffer(1)]],
        uint2 gid  [[thread_position_in_grid]],
        uint2 tid  [[thread_position_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint2 tgsz [[threads_per_threadgroup]],
        uint2 ntg  [[threadgroups_per_grid]]
    ) {
        threadgroup float tgEnergy[256];
        threadgroup float tgCount[256];
        uint lid = tid.y * tgsz.x + tid.x;

        float eSum = 0.0f;
        float cSum = 0.0f;
        if (gid.x < p.roiW && gid.y < p.roiH) {
            int qx = int(p.roiX0 + gid.x);
            int qy = int(p.roiY0 + gid.y);
            int w1 = int(p.bayerW) - 1;
            int h1 = int(p.bayerH) - 1;

            uint2 gOff[2] = { uint2(p.g0x, p.g0y), uint2(p.g1x, p.g1y) };
            for (int k = 0; k < 2; ++k) {
                int gx = qx * 2 + int(gOff[k].x);
                int gy = qy * 2 + int(gOff[k].y);
                if (gx >= 2 && gx <= w1 - 2 && gy >= 2 && gy <= h1 - 2) {
                    uint cfaIdx = (gOff[k].y << 1u) | gOff[k].x;
                    float bl = p.blackPB[cfaIdx];
                    float gC = max(0.0f, float(bayer.read(uint2(uint(gx), uint(gy))).r) - bl);
                    if (gC < p.satLimit) {
                        float gL = max(0.0f, float(bayer.read(uint2(uint(gx - 2), uint(gy))).r) - bl);
                        float gR = max(0.0f, float(bayer.read(uint2(uint(gx + 2), uint(gy))).r) - bl);
                        float gU = max(0.0f, float(bayer.read(uint2(uint(gx), uint(gy - 2))).r) - bl);
                        float gD = max(0.0f, float(bayer.read(uint2(uint(gx), uint(gy + 2))).r) - bl);
                        float lap = abs(4.0f * gC - gL - gR - gU - gD);
                        float locMean = 0.2f * (gC + gL + gR + gU + gD);
                        eSum += lap / max(locMean, p.meanFloor);
                        cSum += 1.0f;
                    }
                }
            }
        }

        tgEnergy[lid] = eSum;
        tgCount[lid]  = cSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint total = tgsz.x * tgsz.y;
        for (uint stride = total >> 1u; stride > 0u; stride >>= 1u) {
            if (lid < stride) {
                tgEnergy[lid] += tgEnergy[lid + stride];
                tgCount[lid]  += tgCount[lid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lid == 0u) {
            uint tgIdx = tgid.y * ntg.x + tgid.x;
            tileSums[tgIdx] = float2(tgEnergy[0], tgCount[0]);
        }
    }

    /// Green-only quad luminance pyramid base Q0 (w/2 x h/2) averaging the two green photosites
    /// per 2x2 Bayer quad for zero chromatic aliasing.
    kernel void bayerQuadGreenLuma(
        texture2d<uint, access::read>  bayer [[texture(0)]],
        texture2d<half, access::write> quad  [[texture(1)]],
        constant QuadParams& p               [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.quadW || gid.y >= p.quadH) return;
        uint bx = gid.x * 2u;
        uint by = gid.y * 2u;
        uint c0 = (p.g0y << 1u) | p.g0x;
        uint c1 = (p.g1y << 1u) | p.g1x;
        float g0 = max(0.0f, (float(bayer.read(uint2(bx + p.g0x, by + p.g0y)).r) - p.blackPB[c0]) * p.invSpanPB[c0]);
        float g1 = max(0.0f, (float(bayer.read(uint2(bx + p.g1x, by + p.g1y)).r) - p.blackPB[c1]) * p.invSpanPB[c1]);
        float y = 0.5f * (g0 + g1);
        quad.write(half4(half(y), 0, 0, 1), gid);
    }

    kernel void bayerDownsample2x(
        texture2d<half, access::read>  src [[texture(0)]],
        texture2d<half, access::write> dst [[texture(1)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint w = dst.get_width(), h = dst.get_height();
        if (gid.x >= w || gid.y >= h) return;
        uint sw = src.get_width(), sh = src.get_height();
        uint sx = min(gid.x * 2u, sw - 1u), sy = min(gid.y * 2u, sh - 1u);
        uint sx1 = min(sx + 1u, sw - 1u), sy1 = min(sy + 1u, sh - 1u);
        float v = 0.25f * (float(src.read(uint2(sx, sy)).r)
                         + float(src.read(uint2(sx1, sy)).r)
                         + float(src.read(uint2(sx, sy1)).r)
                         + float(src.read(uint2(sx1, sy1)).r));
        dst.write(half4(half(v), 0, 0, 1), gid);
    }

    inline float evalTileL1(
        texture2d<half, access::read> refLuma,
        texture2d<half, access::read> altLuma,
        int x0, int y0, int w1, int h1, int2 cand, int step
    ) {
        float cost = 0.0f;
        float wSum = 0.0f;
        for (int j = 0; j < 16; j += step) {
            int ry = min(y0 + j, h1);
            int ay = clamp(ry + cand.y, 0, h1);
            for (int i = 0; i < 16; i += step) {
                int rx = min(x0 + i, w1);
                int ax = clamp(rx + cand.x, 0, w1);
                float rv = float(refLuma.read(uint2(uint(rx), uint(ry))).r);
                float av = float(altLuma.read(uint2(uint(ax), uint(ay))).r);
                // Saturation-masked & Huber-clamped cost: moving headlights (> 0.85) cannot hijack tile alignment
                float satW = (rv > 0.85f || av > 0.85f) ? 0.10f : 1.0f;
                float d = min(abs(rv - av), 0.35f);
                cost += satW * d;
                wSum += satW;
            }
        }
        return (cost / max(wSum, 1.0f)) * 256.0f;
    }

    inline float evalTileL2(
        texture2d<half, access::read> refLuma,
        texture2d<half, access::read> altLuma,
        int x0, int y0, int w1, int h1, int2 cand, int step
    ) {
        float cost = 0.0f;
        float wSum = 0.0f;
        for (int j = 0; j < 16; j += step) {
            int ry = min(y0 + j, h1);
            int ay = clamp(ry + cand.y, 0, h1);
            for (int i = 0; i < 16; i += step) {
                int rx = min(x0 + i, w1);
                int ax = clamp(rx + cand.x, 0, w1);
                float rv = float(refLuma.read(uint2(uint(rx), uint(ry))).r);
                float av = float(altLuma.read(uint2(uint(ax), uint(ay))).r);
                // Saturation-masked & Huber-clamped cost: moving headlights (> 0.85) cannot hijack tile alignment
                float satW = (rv > 0.85f || av > 0.85f) ? 0.10f : 1.0f;
                float d = min(abs(rv - av), 0.35f);
                cost += satW * (d * d);
                wSum += satW;
            }
        }
        return (cost / max(wSum, 1.0f)) * 256.0f;
    }

    /// Coarse pyramid alignment (Q3 -> Q2 -> Q1) with Hasinoff 3-parent candidate initialization.
    kernel void bayerTileAlignCoarse(
        texture2d<half, access::read>  refLuma   [[texture(0)]],
        texture2d<half, access::read>  altLuma   [[texture(1)]],
        texture2d<int,  access::read>  prevShift [[texture(2)]],
        texture2d<int,  access::write> outShift  [[texture(3)]],
        constant AlignParams& p                  [[buffer(0)]],
        uint2 tid [[thread_position_in_grid]]
    ) {
        if (tid.x >= p.tilesX || tid.y >= p.tilesY) return;
        int x0 = int(tid.x) * 16;
        int y0 = int(tid.y) * 16;
        int w1 = int(p.width) - 1;
        int h1 = int(p.height) - 1;
        int st = max(1, p.step);

        int2 base = int2(0, 0);
        if (p.hasPrev != 0) {
            int px = min(int(tid.x) / max(1, p.scaleX), int(p.prevTilesX) - 1);
            int py = min(int(tid.y) / max(1, p.scaleY), int(p.prevTilesY) - 1);
            int hx = clamp(px + (((tid.x & 1u) == 0u) ? -1 : 1), 0, int(p.prevTilesX) - 1);
            int vy = clamp(py + (((tid.y & 1u) == 0u) ? -1 : 1), 0, int(p.prevTilesY) - 1);
            int2 cands[3] = {
                prevShift.read(uint2(uint(px), uint(py))).rg * int2(p.scaleX, p.scaleY),
                prevShift.read(uint2(uint(hx), uint(py))).rg * int2(p.scaleX, p.scaleY),
                prevShift.read(uint2(uint(px), uint(vy))).rg * int2(p.scaleX, p.scaleY)
            };
            float bestBaseCost = evalTileL1(refLuma, altLuma, x0, y0, w1, h1, cands[0], st);
            base = cands[0];
            for (int k = 1; k < 3; ++k) {
                if (cands[k].x == base.x && cands[k].y == base.y) continue;
                float c = evalTileL1(refLuma, altLuma, x0, y0, w1, h1, cands[k], st);
                if (c < bestBaseCost) {
                    bestBaseCost = c;
                    base = cands[k];
                }
            }
        }

        float bestCost = 1e30f;
        int2 best = base;
        for (int dy = -4; dy <= 4; ++dy) {
            for (int dx = -4; dx <= 4; ++dx) {
                int2 cand = base + int2(dx, dy);
                float cost = evalTileL1(refLuma, altLuma, x0, y0, w1, h1, cand, st);
                if (cost < bestCost) {
                    bestCost = cost;
                    best = cand;
                }
            }
        }
        outShift.write(int4(best.x, best.y, 0, 0), tid);
    }

    /// Finest Q0 tile alignment using L2 SSD + full-density 5-point parabolic sub-pixel refinement.
    kernel void bayerTileAlignFineSubpixel(
        texture2d<half,  access::read>  refLuma   [[texture(0)]],
        texture2d<half,  access::read>  altLuma   [[texture(1)]],
        texture2d<int,   access::read>  prevShift [[texture(2)]],
        texture2d<float, access::write> outShift  [[texture(3)]],
        constant AlignParams& p                   [[buffer(0)]],
        uint2 tid [[thread_position_in_grid]]
    ) {
        if (tid.x >= p.tilesX || tid.y >= p.tilesY) return;
        int x0 = int(tid.x) * 16;
        int y0 = int(tid.y) * 16;
        int w1 = int(p.width) - 1;
        int h1 = int(p.height) - 1;
        int st = max(1, p.step);

        int2 base = int2(0, 0);
        if (p.hasPrev != 0) {
            int px = min(int(tid.x) / max(1, p.scaleX), int(p.prevTilesX) - 1);
            int py = min(int(tid.y) / max(1, p.scaleY), int(p.prevTilesY) - 1);
            int hx = clamp(px + (((tid.x & 1u) == 0u) ? -1 : 1), 0, int(p.prevTilesX) - 1);
            int vy = clamp(py + (((tid.y & 1u) == 0u) ? -1 : 1), 0, int(p.prevTilesY) - 1);
            int2 cands[3] = {
                prevShift.read(uint2(uint(px), uint(py))).rg * int2(p.scaleX, p.scaleY),
                prevShift.read(uint2(uint(hx), uint(py))).rg * int2(p.scaleX, p.scaleY),
                prevShift.read(uint2(uint(px), uint(vy))).rg * int2(p.scaleX, p.scaleY)
            };
            float bestBaseCost = evalTileL2(refLuma, altLuma, x0, y0, w1, h1, cands[0], st);
            base = cands[0];
            for (int k = 1; k < 3; ++k) {
                if (cands[k].x == base.x && cands[k].y == base.y) continue;
                float c = evalTileL2(refLuma, altLuma, x0, y0, w1, h1, cands[k], st);
                if (c < bestBaseCost) {
                    bestBaseCost = c;
                    base = cands[k];
                }
            }
        }

        float bestCost = 1e30f;
        int2 best = base;
        for (int dy = -4; dy <= 4; ++dy) {
            for (int dx = -4; dx <= 4; ++dx) {
                int2 cand = base + int2(dx, dy);
                float cost = evalTileL2(refLuma, altLuma, x0, y0, w1, h1, cand, st);
                if (cost < bestCost) {
                    bestCost = cost;
                    best = cand;
                }
            }
        }

        // Full-density (step=1, all 256 samples) 5-point parabolic sub-pixel refinement
        float eC = evalTileL2(refLuma, altLuma, x0, y0, w1, h1, best, 1);
        float eL = evalTileL2(refLuma, altLuma, x0, y0, w1, h1, best + int2(-1, 0), 1);
        float eR = evalTileL2(refLuma, altLuma, x0, y0, w1, h1, best + int2( 1, 0), 1);
        float eU = evalTileL2(refLuma, altLuma, x0, y0, w1, h1, best + int2(0, -1), 1);
        float eD = evalTileL2(refLuma, altLuma, x0, y0, w1, h1, best + int2(0,  1), 1);

        float denomX = eL + eR - 2.0f * eC;
        float denomY = eU + eD - 2.0f * eC;
        float subX = (denomX > 1e-6f) ? clamp(0.5f * (eL - eR) / denomX, -0.5f, 0.5f) : 0.0f;
        float subY = (denomY > 1e-6f) ? clamp(0.5f * (eU - eD) / denomY, -0.5f, 0.5f) : 0.0f;

        outShift.write(float4(float(best.x) + subX, float(best.y) + subY, 0.0f, 0.0f), tid);
    }

    /// 3x3 median outlier clamp on Q0 sub-pixel tile shift field: eliminates isolated rogue tiles
    /// hijacked by fast-moving vehicles while preserving exact sub-pixel parallax/rotation on static tiles.
    kernel void bayerSmoothTileShifts(
        texture2d<float, access::read>  inShift  [[texture(0)]],
        texture2d<float, access::write> outShift [[texture(1)]],
        uint2 tid [[thread_position_in_grid]]
    ) {
        uint w = outShift.get_width();
        uint h = outShift.get_height();
        if (tid.x >= w || tid.y >= h) return;

        float xs[9];
        float ys[9];
        int idx = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            int ny = clamp(int(tid.y) + dy, 0, int(h) - 1);
            for (int dx = -1; dx <= 1; ++dx) {
                int nx = clamp(int(tid.x) + dx, 0, int(w) - 1);
                float2 s = inShift.read(uint2(uint(nx), uint(ny))).rg;
                xs[idx] = s.x;
                ys[idx] = s.y;
                idx += 1;
            }
        }
        for (int i = 1; i < 9; ++i) {
            float kx = xs[i];
            int j = i - 1;
            while (j >= 0 && xs[j] > kx) { xs[j + 1] = xs[j]; j -= 1; }
            xs[j + 1] = kx;

            float ky = ys[i];
            int k = i - 1;
            while (k >= 0 && ys[k] > ky) { ys[k + 1] = ys[k]; k -= 1; }
            ys[k + 1] = ky;
        }
        float2 med = float2(xs[4], ys[4]);
        float2 cur = inShift.read(tid).rg;
        float dist = length(cur - med);
        float2 cleaned = (dist > 2.0f) ? med : cur;
        outShift.write(float4(cleaned.x, cleaned.y, 0.0f, 0.0f), tid);
    }

    /// Initializes accumulator with signed linear [0, 1] reference photosites (per-CFA BlackLevel subtracted;
    /// signed so zero-mean dark read noise averages cleanly toward 0.0 with zero veiling pedestal!).
    kernel void bayerAccumInitLinear(
        texture2d<uint,  access::read>  refTex   [[texture(0)]],
        texture2d<float, access::write> accumSum [[texture(1)]],
        texture2d<float, access::write> accumW   [[texture(2)]],
        constant AccumInitParams& p              [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.bayerW || gid.y >= p.bayerH) return;
        uint cfaIdx = ((gid.y & 1u) << 1u) | (gid.x & 1u);
        float lin = (float(refTex.read(gid).r) - p.blackPB[cfaIdx]) * p.invSpanPB[cfaIdx];
        if (!isfinite(lin)) lin = 0.0f;
        accumSum.write(float4(lin, 0.0f, 0.0f, 0.0f), gid);
        accumW.write(float4(1.0f, 0.0f, 0.0f, 0.0f), gid);
    }

    // Orthonormal 4-point DCT-II forward & inverse (Parseval-exact: spatial noise sigma^2 == DCT sigma^2)
    inline float4 dct4_fwd(float4 x) {
        const float a = 0.5f;
        const float b = 0.65328148f;
        const float c = 0.27059805f;
        float s03 = x.x + x.w;
        float d03 = x.x - x.w;
        float s12 = x.y + x.z;
        float d12 = x.y - x.z;
        return float4(
            a * (s03 + s12),
            b * d03 + c * d12,
            a * (s03 - s12),
            c * d03 - b * d12
        );
    }

    inline float4 dct4_inv(float4 y) {
        const float a = 0.5f;
        const float b = 0.65328148f;
        const float c = 0.27059805f;
        float e0 = a * (y.x + y.z);
        float e1 = a * (y.x - y.z);
        float o0 = b * y.y + c * y.w;
        float o1 = c * y.y - b * y.w;
        return float4(e0 + o0, e1 + o1, e1 - o1, e0 - o0);
    }

    inline void transpose4x4(thread float4* m) {
        float4 r0 = float4(m[0].x, m[1].x, m[2].x, m[3].x);
        float4 r1 = float4(m[0].y, m[1].y, m[2].y, m[3].y);
        float4 r2 = float4(m[0].z, m[1].z, m[2].z, m[3].z);
        float4 r3 = float4(m[0].w, m[1].w, m[2].w, m[3].w);
        m[0] = r0; m[1] = r1; m[2] = r2; m[3] = r3;
    }

    /// Hasinoff SIGGRAPH 2016 / Project Indigo 4x4 Same-CFA-Channel 2D DCT Wiener Merge:
    ///   - True sub-pixel 4-tap Catmull-Rom bicubic resampling strictly on matching CFA photosites
    ///     (R->R, Gr->Gr, Gb->Gb, B->B; zero color crosstalk) with strict 2x2 inner-neighborhood
    ///     anti-ringing overshoot clamping (full sub-pixel edge acutance, zero halos) and direct
    ///     single-read fast path when aligned on integer quad coordinates.
    ///   - 2x2 raised-cosine Hann tile-shift interpolation with edge-preserving motion-discontinuity guard.
    ///   - 4x4 orthonormal separable 2D DCT frequency-domain Wiener shrinkage with strict DC/low-frequency
    ///     ghost rejection (ratio > 4.0 -> clean reference fallback) and sub-pixel-aware HF Wiener weighting
    ///     for smooth ~1/sqrt(N) noise averaging across 4..16 frames.
    ///   - Dispatched in 4 disjoint 50%-overlapping raised-cosine Hann passes whose weights sum identically to 1.0.
    kernel void bayerMergeDCT4x4(
        texture2d<uint,  access::read>       refTex   [[texture(0)]],
        texture2d<uint,  access::read>       altTex   [[texture(1)]],
        texture2d<float, access::read>       shiftTex [[texture(2)]],
        texture2d<float, access::read_write> accumSum [[texture(3)]],
        texture2d<float, access::read_write> accumW   [[texture(4)]],
        constant DCTMergeParams& p                    [[buffer(0)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.blocksX || gid.y >= p.blocksY || gid.z >= 4u) return;

        uint cfaIdx = gid.z;
        int px = int(cfaIdx & 1u);
        int py = int(cfaIdx >> 1u);
        int qw = int(p.quadW);
        int qh = int(p.quadH);
        int qx0 = int(gid.x) * 4 + p.offsetX;
        int qy0 = int(gid.y) * 4 + p.offsetY;

        float cx = clamp(float(qx0) + 1.5f, 0.0f, float(qw - 1));
        float cy = clamp(float(qy0) + 1.5f, 0.0f, float(qh - 1));

        // Sample continuous sub-pixel shift via 2x2 overlapping raised-cosine Hann tile weights
        float fxT = cx / 16.0f - 0.5f;
        float fyT = cy / 16.0f - 0.5f;
        int tx0 = clamp(int(floor(fxT)), 0, int(p.tilesX) - 1);
        int ty0 = clamp(int(floor(fyT)), 0, int(p.tilesY) - 1);
        int tx1 = min(tx0 + 1, int(p.tilesX) - 1);
        int ty1 = min(ty0 + 1, int(p.tilesY) - 1);
        float uT = clamp(fxT - float(tx0), 0.0f, 1.0f);
        float vT = clamp(fyT - float(ty0), 0.0f, 1.0f);
        float wxT = 0.5f - 0.5f * cos(3.14159265f * uT);
        float wyT = 0.5f - 0.5f * cos(3.14159265f * vT);

        float2 s00 = shiftTex.read(uint2(uint(tx0), uint(ty0))).rg;
        float2 s10 = shiftTex.read(uint2(uint(tx1), uint(ty0))).rg;
        float2 s01 = shiftTex.read(uint2(uint(tx0), uint(ty1))).rg;
        float2 s11 = shiftTex.read(uint2(uint(tx1), uint(ty1))).rg;

        float2 sMin = min(min(s00, s10), min(s01, s11));
        float2 sMax = max(max(s00, s10), max(s01, s11));
        float2 sSpan = sMax - sMin;
        float2 shift;
        if (max(sSpan.x, sSpan.y) <= 1.0f) {
            float2 sTop = mix(s00, s10, wxT);
            float2 sBot = mix(s01, s11, wxT);
            shift = mix(sTop, sBot, wyT);
        } else {
            int ntx = (uT < 0.5f) ? tx0 : tx1;
            int nty = (vT < 0.5f) ? ty0 : ty1;
            shift = shiftTex.read(uint2(uint(ntx), uint(nty))).rg;
        }

        // Skip patches shifted outside the alternate sensor frame
        float scx = cx + shift.x;
        float scy = cy + shift.y;
        if (scx < -0.5f || scy < -0.5f || scx > float(qw) - 0.5f || scy > float(qh) - 0.5f) {
            return;
        }

        float bl = p.blackPB[cfaIdx];
        float invS = p.invSpanPB[cfaIdx];

        // Patch-level floor & fractional quad-space shift (qxF = float(qx0 + i) + shift.x has exact
        // integer part (qx0 + i + isx) and constant fractional part fx across the 4x4 patch).
        int isx = int(floor(shift.x));
        int isy = int(floor(shift.y));
        float fx = clamp(shift.x - float(isx), 0.0f, 1.0f);
        float fy = clamp(shift.y - float(isy), 0.0f, 1.0f);
        if (fx >= 1.0f - 1e-4f) { isx += 1; fx = 0.0f; }
        if (fy >= 1.0f - 1e-4f) { isy += 1; fy = 0.0f; }
        float fracQuad = max(min(fx, 1.0f - fx), min(fy, 1.0f - fy));
        bool exactQuad = (fx < 1e-4f && fy < 1e-4f);

        float4 refP[4];
        float4 diffP[4];
        float refMeanSum = 0.0f;

        if (exactQuad) {
            // Fast path: direct single same-CFA photosite read at integer quad alignment
            for (int j = 0; j < 4; ++j) {
                int rqy = clamp(qy0 + j, 0, qh - 1);
                int aqy = clamp(qy0 + j + isy, 0, qh - 1);
                uint ry = uint(rqy * 2 + py);
                uint ay = uint(aqy * 2 + py);

                float rRow[4];
                float dRow[4];
                for (int i = 0; i < 4; ++i) {
                    int rqx = clamp(qx0 + i, 0, qw - 1);
                    int aqx = clamp(qx0 + i + isx, 0, qw - 1);
                    uint rx = uint(rqx * 2 + px);
                    uint ax = uint(aqx * 2 + px);

                    float refLin = (float(refTex.read(uint2(rx, ry)).r) - bl) * invS;
                    float altLin = (float(altTex.read(uint2(ax, ay)).r) - bl) * invS;

                    rRow[i] = refLin;
                    dRow[i] = altLin - refLin;
                    refMeanSum += refLin;
                }
                refP[j]  = float4(rRow[0], rRow[1], rRow[2], rRow[3]);
                diffP[j] = float4(dRow[0], dRow[1], dRow[2], dRow[3]);
            }
        } else {
            // 4-tap Catmull-Rom bicubic weights for fx and fy
            float fx2 = fx * fx;
            float fx3 = fx2 * fx;
            float wx0 = -0.5f * fx + fx2 - 0.5f * fx3;
            float wx1 =  1.0f - 2.5f * fx2 + 1.5f * fx3;
            float wx2 =  0.5f * fx + 2.0f * fx2 - 1.5f * fx3;
            float wx3 = -0.5f * fx2 + 0.5f * fx3;

            float fy2 = fy * fy;
            float fy3 = fy2 * fy;
            float wy0 = -0.5f * fy + fy2 - 0.5f * fy3;
            float wy1 =  1.0f - 2.5f * fy2 + 1.5f * fy3;
            float wy2 =  0.5f * fy + 2.0f * fy2 - 1.5f * fy3;
            float wy3 = -0.5f * fy2 + 0.5f * fy3;

            // Load 7x7 same-CFA alternate neighborhood covering k, l in -1..2 for all i, j in 0..3
            float altGrid[7][7];
            for (int gy = 0; gy < 7; ++gy) {
                int aqy = clamp(qy0 + isy + gy - 1, 0, qh - 1);
                uint ay = uint(aqy * 2 + py);
                for (int gx = 0; gx < 7; ++gx) {
                    int aqx = clamp(qx0 + isx + gx - 1, 0, qw - 1);
                    uint ax = uint(aqx * 2 + px);
                    altGrid[gy][gx] = (float(altTex.read(uint2(ax, ay)).r) - bl) * invS;
                }
            }

            for (int j = 0; j < 4; ++j) {
                int rqy = clamp(qy0 + j, 0, qh - 1);
                uint ry = uint(rqy * 2 + py);

                float rRow[4];
                float dRow[4];
                for (int i = 0; i < 4; ++i) {
                    int rqx = clamp(qx0 + i, 0, qw - 1);
                    uint rx = uint(rqx * 2 + px);

                    float refLin = (float(refTex.read(uint2(rx, ry)).r) - bl) * invS;

                    // Separable 4x4 Catmull-Rom same-CFA interpolation
                    float row0 = wx0 * altGrid[j + 0][i + 0] + wx1 * altGrid[j + 0][i + 1]
                               + wx2 * altGrid[j + 0][i + 2] + wx3 * altGrid[j + 0][i + 3];
                    float row1 = wx0 * altGrid[j + 1][i + 0] + wx1 * altGrid[j + 1][i + 1]
                               + wx2 * altGrid[j + 1][i + 2] + wx3 * altGrid[j + 1][i + 3];
                    float row2 = wx0 * altGrid[j + 2][i + 0] + wx1 * altGrid[j + 2][i + 1]
                               + wx2 * altGrid[j + 2][i + 2] + wx3 * altGrid[j + 2][i + 3];
                    float row3 = wx0 * altGrid[j + 3][i + 0] + wx1 * altGrid[j + 3][i + 1]
                               + wx2 * altGrid[j + 3][i + 2] + wx3 * altGrid[j + 3][i + 3];
                    float catmullVal = wy0 * row0 + wy1 * row1 + wy2 * row2 + wy3 * row3;

                    // Anti-ringing overshoot clamp strictly to inner 2x2 same-CFA neighbors (k, l in 0..1)
                    float c00 = altGrid[j + 1][i + 1];
                    float c10 = altGrid[j + 1][i + 2];
                    float c01 = altGrid[j + 2][i + 1];
                    float c11 = altGrid[j + 2][i + 2];
                    float min2x2 = min(min(c00, c10), min(c01, c11));
                    float max2x2 = max(max(c00, c10), max(c01, c11));
                    float altLin = clamp(catmullVal, min2x2, max2x2);

                    rRow[i] = refLin;
                    dRow[i] = altLin - refLin;
                    refMeanSum += refLin;
                }
                refP[j]  = float4(rRow[0], rRow[1], rRow[2], rRow[3]);
                diffP[j] = float4(dRow[0], dRow[1], dRow[2], dRow[3]);
            }
        }

        // Physical shot + read noise variance in linear [0, 1]
        float meanLin = max(0.0f, refMeanSum * 0.0625f);
        float sig2 = max(1e-9f, p.noiseAlpha[cfaIdx] * meanLin + p.noiseBeta[cfaIdx]);
        float diffVar = 2.0f * sig2;

        // Forward separable 2D orthonormal 4x4 DCT of (Alt - Ref)
        float4 D[4];
        D[0] = dct4_fwd(diffP[0]);
        D[1] = dct4_fwd(diffP[1]);
        D[2] = dct4_fwd(diffP[2]);
        D[3] = dct4_fwd(diffP[3]);
        transpose4x4(D);
        D[0] = dct4_fwd(D[0]);
        D[1] = dct4_fwd(D[1]);
        D[2] = dct4_fwd(D[2]);
        D[3] = dct4_fwd(D[3]);
        transpose4x4(D);

        // Strict DC / low-frequency (u + v <= 1) ghost rejection gate
        float r00 = (D[0].x * D[0].x) / diffVar;
        float r10 = (D[0].y * D[0].y) / diffVar;
        float r01 = (D[1].x * D[1].x) / diffVar;
        float lfAvg = (r00 + r10 + r01) * (1.0f / 3.0f);
        float lfMax = max(r00, max(r10, r01));
        float patchGate = (1.0f - smoothstep(2.0f, 4.0f, max(r00, lfAvg)))
                        * (1.0f - smoothstep(3.5f, 6.0f, lfMax));

        float4 delta[4];
        if (patchGate <= 1e-4f) {
            delta[0] = float4(0.0f);
            delta[1] = float4(0.0f);
            delta[2] = float4(0.0f);
            delta[3] = float4(0.0f);
        } else {
            float kHF = mix(6.0f, 2.5f, smoothstep(0.18f, 0.45f, fracQuad));
            for (int v = 0; v < 4; ++v) {
                float4 row = D[v];
                float vals[4] = { row.x, row.y, row.z, row.w };
                for (int u = 0; u < 4; ++u) {
                    float coeff = vals[u];
                    float ratio = (coeff * coeff) / diffVar;
                    float w;
                    if (u + v <= 1) {
                        // Strict low-frequency Wiener + hard ghost rejection above ratio = 4.0
                        w = patchGate * (1.0f / (1.0f + 0.25f * ratio)) * (1.0f - smoothstep(2.0f, 4.0f, ratio));
                    } else {
                        // Smooth Hasinoff mid/high-frequency Wiener shrinkage; scales down gently with sub-quad fracQuad
                        w = patchGate * (kHF / (kHF + ratio)) * (1.0f - smoothstep(6.0f, 16.0f, ratio));
                    }
                    vals[u] = coeff * w;
                }
                D[v] = float4(vals[0], vals[1], vals[2], vals[3]);
            }

            // Inverse separable 2D orthonormal 4x4 DCT
            delta[0] = dct4_inv(D[0]);
            delta[1] = dct4_inv(D[1]);
            delta[2] = dct4_inv(D[2]);
            delta[3] = dct4_inv(D[3]);
            transpose4x4(delta);
            delta[0] = dct4_inv(delta[0]);
            delta[1] = dct4_inv(delta[1]);
            delta[2] = dct4_inv(delta[2]);
            delta[3] = dct4_inv(delta[3]);
            transpose4x4(delta);
        }

        // Raised-cosine Hann overlap-add (h(0)+h(2) == 1.0, h(1)+h(3) == 1.0 across 50% overlapping passes)
        const float hann1D[4] = { 0.14644661f, 0.85355339f, 0.85355339f, 0.14644661f };
        for (int j = 0; j < 4; ++j) {
            int qy = qy0 + j;
            if (qy < 0 || qy >= qh) continue;
            uint by = uint(qy * 2 + py);
            float hy = hann1D[j];
            float rVals[4] = { refP[j].x, refP[j].y, refP[j].z, refP[j].w };
            float dVals[4] = { delta[j].x, delta[j].y, delta[j].z, delta[j].w };
            for (int i = 0; i < 4; ++i) {
                int qx = qx0 + i;
                if (qx < 0 || qx >= qw) continue;
                uint2 coord = uint2(uint(qx * 2 + px), by);
                float hw = hann1D[i] * hy;
                float mergedVal = rVals[i] + dVals[i];
                if (!isfinite(mergedVal)) mergedVal = isfinite(rVals[i]) ? rVals[i] : 0.0f;
                float prevS = accumSum.read(coord).r;
                float prevW = accumW.read(coord).r;
                accumSum.write(float4(prevS + hw * mergedVal, 0.0f, 0.0f, 0.0f), coord);
                accumW.write(float4(prevW + hw, 0.0f, 0.0f, 0.0f), coord);
            }
        }
    }

    /// System A v3 HDR+ Joint-Quad 4-Channel 2D DCT Wiener Merge with Saturation-Aware Highlight Guard:
    ///   - Processes all 4 CFA sites (R, Gr, Gb, B) of each 4x4 Bayer quad block jointly in one thread.
    ///   - Per-quad Saturation-Aware Highlight Guard: whenever max_c(ref, alt) >= 0.90 (smooth taper 0.84..0.90),
    ///     quadWeight drops strictly to 0.0 for ALL 4 CFA sites simultaneously (pure reference preservation ->
    ///     zero misaligned headlight/taillight blending, zero pink/salmon chromatic blobs!).
    ///   - Min-mean shot+read noise variance (`min(meanRef, meanAlt)`) prevents bright moving headlights from
    ///     inflating sig2 400x and hiding dark-asphalt motion mismatches.
    ///   - Joint 4-channel DCT motion gate + shared per-frequency Wiener shrinkage weight `w(u,v)` +
    ///     per-quad Tukey/Huber robust pixel check (`max_c(|alt-ref|/sqrt(2*sig2)) > 3.5 -> drop to 0`)
    ///     applied identically to (R, Gr, Gb, B) -> mathematically eliminates Gr != Gb splits and ghosting!
    kernel void bayerMergeJointQuadDCT4x4(
        texture2d<uint,  access::read>       refTex   [[texture(0)]],
        texture2d<uint,  access::read>       altTex   [[texture(1)]],
        texture2d<float, access::read>       shiftTex [[texture(2)]],
        texture2d<float, access::read_write> accumSum [[texture(3)]],
        texture2d<float, access::read_write> accumW   [[texture(4)]],
        constant DCTMergeParams& p                    [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.blocksX || gid.y >= p.blocksY) return;

        int qw = int(p.quadW);
        int qh = int(p.quadH);
        int qx0 = int(gid.x) * 4 + p.offsetX;
        int qy0 = int(gid.y) * 4 + p.offsetY;

        float cx = clamp(float(qx0) + 1.5f, 0.0f, float(qw - 1));
        float cy = clamp(float(qy0) + 1.5f, 0.0f, float(qh - 1));

        // Sample continuous sub-pixel shift via 2x2 overlapping raised-cosine Hann tile weights
        float fxT = cx / 16.0f - 0.5f;
        float fyT = cy / 16.0f - 0.5f;
        int tx0 = clamp(int(floor(fxT)), 0, int(p.tilesX) - 1);
        int ty0 = clamp(int(floor(fyT)), 0, int(p.tilesY) - 1);
        int tx1 = min(tx0 + 1, int(p.tilesX) - 1);
        int ty1 = min(ty0 + 1, int(p.tilesY) - 1);
        float uT = clamp(fxT - float(tx0), 0.0f, 1.0f);
        float vT = clamp(fyT - float(ty0), 0.0f, 1.0f);
        float wxT = 0.5f - 0.5f * cos(3.14159265f * uT);
        float wyT = 0.5f - 0.5f * cos(3.14159265f * vT);

        float2 s00 = shiftTex.read(uint2(uint(tx0), uint(ty0))).rg;
        float2 s10 = shiftTex.read(uint2(uint(tx1), uint(ty0))).rg;
        float2 s01 = shiftTex.read(uint2(uint(tx0), uint(ty1))).rg;
        float2 s11 = shiftTex.read(uint2(uint(tx1), uint(ty1))).rg;

        float2 sMin = min(min(s00, s10), min(s01, s11));
        float2 sMax = max(max(s00, s10), max(s01, s11));
        float2 sSpan = sMax - sMin;
        float2 shift;
        if (max(sSpan.x, sSpan.y) <= 1.0f) {
            float2 sTop = mix(s00, s10, wxT);
            float2 sBot = mix(s01, s11, wxT);
            shift = mix(sTop, sBot, wyT);
        } else {
            int ntx = (uT < 0.5f) ? tx0 : tx1;
            int nty = (vT < 0.5f) ? ty0 : ty1;
            shift = shiftTex.read(uint2(uint(ntx), uint(nty))).rg;
        }

        // Skip patches shifted outside the alternate sensor frame
        float scx = cx + shift.x;
        float scy = cy + shift.y;
        if (scx < -0.5f || scy < -0.5f || scx > float(qw) - 0.5f || scy > float(qh) - 0.5f) {
            return;
        }

        int isx = int(floor(shift.x));
        int isy = int(floor(shift.y));
        float fx = clamp(shift.x - float(isx), 0.0f, 1.0f);
        float fy = clamp(shift.y - float(isy), 0.0f, 1.0f);
        if (fx >= 1.0f - 1e-4f) { isx += 1; fx = 0.0f; }
        if (fy >= 1.0f - 1e-4f) { isy += 1; fy = 0.0f; }
        float fracQuad = max(min(fx, 1.0f - fx), min(fy, 1.0f - fy));
        bool exactQuad = (fx < 1e-4f && fy < 1e-4f);

        float fx2 = fx * fx, fx3 = fx2 * fx;
        float wx0 = -0.5f * fx + fx2 - 0.5f * fx3;
        float wx1 =  1.0f - 2.5f * fx2 + 1.5f * fx3;
        float wx2 =  0.5f * fx + 2.0f * fx2 - 1.5f * fx3;
        float wx3 = -0.5f * fx2 + 0.5f * fx3;

        float fy2 = fy * fy, fy3 = fy2 * fy;
        float wy0 = -0.5f * fy + fy2 - 0.5f * fy3;
        float wy1 =  1.0f - 2.5f * fy2 + 1.5f * fy3;
        float wy2 =  0.5f * fy + 2.0f * fy2 - 1.5f * fy3;
        float wy3 = -0.5f * fy2 + 0.5f * fy3;

        float4 refP[4][4];
        float4 work[4][4];
        float refMeanSum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float altMeanSum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float quadPeak[16];
        for (int q = 0; q < 16; ++q) { quadPeak[q] = 0.0f; }

        // Load all 4 CFA channels (00, 10, 01, 11) with identical sub-pixel shift and anti-ringing Catmull-Rom
        for (int c = 0; c < 4; ++c) {
            int px = c & 1;
            int py = c >> 1;
            float bl = p.blackPB[c];
            float invS = p.invSpanPB[c];
            float rSum = 0.0f;
            float aSum = 0.0f;

            if (exactQuad) {
                for (int j = 0; j < 4; ++j) {
                    int rqy = clamp(qy0 + j, 0, qh - 1);
                    int aqy = clamp(qy0 + j + isy, 0, qh - 1);
                    uint ry = uint(rqy * 2 + py);
                    uint ay = uint(aqy * 2 + py);
                    float rRow[4];
                    float dRow[4];
                    for (int i = 0; i < 4; ++i) {
                        int rqx = clamp(qx0 + i, 0, qw - 1);
                        int aqx = clamp(qx0 + i + isx, 0, qw - 1);
                        uint rx = uint(rqx * 2 + px);
                        uint ax = uint(aqx * 2 + px);
                        float refLin = (float(refTex.read(uint2(rx, ry)).r) - bl) * invS;
                        float altLin = (float(altTex.read(uint2(ax, ay)).r) - bl) * invS;
                        rRow[i] = refLin;
                        dRow[i] = altLin - refLin;
                        rSum += refLin;
                        aSum += altLin;
                        int qIdx = j * 4 + i;
                        quadPeak[qIdx] = max(quadPeak[qIdx], max(refLin, altLin));
                    }
                    refP[c][j] = float4(rRow[0], rRow[1], rRow[2], rRow[3]);
                    work[c][j] = float4(dRow[0], dRow[1], dRow[2], dRow[3]);
                }
            } else {
                float altGrid[7][7];
                for (int gy = 0; gy < 7; ++gy) {
                    int aqy = clamp(qy0 + isy + gy - 1, 0, qh - 1);
                    uint ay = uint(aqy * 2 + py);
                    for (int gx = 0; gx < 7; ++gx) {
                        int aqx = clamp(qx0 + isx + gx - 1, 0, qw - 1);
                        uint ax = uint(aqx * 2 + px);
                        altGrid[gy][gx] = (float(altTex.read(uint2(ax, ay)).r) - bl) * invS;
                    }
                }
                for (int j = 0; j < 4; ++j) {
                    int rqy = clamp(qy0 + j, 0, qh - 1);
                    uint ry = uint(rqy * 2 + py);
                    float rRow[4];
                    float dRow[4];
                    for (int i = 0; i < 4; ++i) {
                        int rqx = clamp(qx0 + i, 0, qw - 1);
                        uint rx = uint(rqx * 2 + px);
                        float refLin = (float(refTex.read(uint2(rx, ry)).r) - bl) * invS;

                        float row0 = wx0 * altGrid[j + 0][i + 0] + wx1 * altGrid[j + 0][i + 1]
                                   + wx2 * altGrid[j + 0][i + 2] + wx3 * altGrid[j + 0][i + 3];
                        float row1 = wx0 * altGrid[j + 1][i + 0] + wx1 * altGrid[j + 1][i + 1]
                                   + wx2 * altGrid[j + 1][i + 2] + wx3 * altGrid[j + 1][i + 3];
                        float row2 = wx0 * altGrid[j + 2][i + 0] + wx1 * altGrid[j + 2][i + 1]
                                   + wx2 * altGrid[j + 2][i + 2] + wx3 * altGrid[j + 2][i + 3];
                        float row3 = wx0 * altGrid[j + 3][i + 0] + wx1 * altGrid[j + 3][i + 1]
                                   + wx2 * altGrid[j + 3][i + 2] + wx3 * altGrid[j + 3][i + 3];
                        float catmullVal = wy0 * row0 + wy1 * row1 + wy2 * row2 + wy3 * row3;

                        float c00 = altGrid[j + 1][i + 1];
                        float c10 = altGrid[j + 1][i + 2];
                        float c01 = altGrid[j + 2][i + 1];
                        float c11 = altGrid[j + 2][i + 2];
                        float min2x2 = min(min(c00, c10), min(c01, c11));
                        float max2x2 = max(max(c00, c10), max(c01, c11));
                        float altLin = clamp(catmullVal, min2x2, max2x2);

                        rRow[i] = refLin;
                        dRow[i] = altLin - refLin;
                        rSum += refLin;
                        aSum += altLin;
                        int qIdx = j * 4 + i;
                        quadPeak[qIdx] = max(quadPeak[qIdx], max(refLin, max2x2));
                    }
                    refP[c][j] = float4(rRow[0], rRow[1], rRow[2], rRow[3]);
                    work[c][j] = float4(dRow[0], dRow[1], dRow[2], dRow[3]);
                }
            }
            refMeanSum[c] = rSum;
            altMeanSum[c] = aSum;
        }

        // Calibrated min-mean shot + read noise variance per CFA site
        float diffVar[4];
        float invDiffStd[4];
        for (int c = 0; c < 4; ++c) {
            float meanRef = max(0.0f, refMeanSum[c] * 0.0625f);
            float meanAlt = max(0.0f, altMeanSum[c] * 0.0625f);
            float meanMin = min(meanRef, meanAlt);
            float sig2 = max(1e-9f, p.noiseAlpha[c] * meanMin + p.noiseBeta[c]);
            diffVar[c] = 2.0f * sig2;
            invDiffStd[c] = rsqrt(diffVar[c]);
        }

        // Per-quad Saturation-Aware Highlight Guard + Tukey/Huber Robust Pixel Gate (shared by all 4 CFA sites)
        float quadWeight[16];
        for (int j = 0; j < 4; ++j) {
            float4 maxZ4 = max(
                max(abs(work[0][j]) * invDiffStd[0], abs(work[1][j]) * invDiffStd[1]),
                max(abs(work[2][j]) * invDiffStd[2], abs(work[3][j]) * invDiffStd[3])
            );
            float zRow[4] = { maxZ4.x, maxZ4.y, maxZ4.z, maxZ4.w };
            for (int i = 0; i < 4; ++i) {
                int qIdx = j * 4 + i;
                float satGate = 1.0f - smoothstep(0.84f, 0.90f, quadPeak[qIdx]);
                float pixGate = 1.0f - smoothstep(3.5f, 5.2f, zRow[i]);
                quadWeight[qIdx] = satGate * pixGate;
            }
        }

        // Forward separable 2D orthonormal 4x4 DCT of (Alt - Ref) for all 4 CFA sites
        for (int c = 0; c < 4; ++c) {
            work[c][0] = dct4_fwd(work[c][0]);
            work[c][1] = dct4_fwd(work[c][1]);
            work[c][2] = dct4_fwd(work[c][2]);
            work[c][3] = dct4_fwd(work[c][3]);
            transpose4x4(work[c]);
            work[c][0] = dct4_fwd(work[c][0]);
            work[c][1] = dct4_fwd(work[c][1]);
            work[c][2] = dct4_fwd(work[c][2]);
            work[c][3] = dct4_fwd(work[c][3]);
            transpose4x4(work[c]);
        }

        // Joint 4-channel DC / low-frequency ghost rejection gate
        float jointDC = 0.0f;
        float jointLF = 0.0f;
        float jointMaxLF = 0.0f;
        float sumLF = 0.0f;
        for (int c = 0; c < 4; ++c) {
            float invV = 1.0f / diffVar[c];
            float r00 = (work[c][0].x * work[c][0].x) * invV;
            float r10 = (work[c][0].y * work[c][0].y) * invV;
            float r01 = (work[c][1].x * work[c][1].x) * invV;
            float lfAvg = (r00 + r10 + r01) * (1.0f / 3.0f);
            float lfMax = max(r00, max(r10, r01));
            jointDC = max(jointDC, r00);
            jointLF = max(jointLF, lfAvg);
            jointMaxLF = max(jointMaxLF, lfMax);
            sumLF += lfAvg;
        }
        float meanLF = sumLF * 0.25f;
        float jointPatchGate = (1.0f - smoothstep(1.5f, 3.2f, meanLF))
                             * (1.0f - smoothstep(1.8f, 3.6f, jointLF))
                             * (1.0f - smoothstep(2.5f, 5.0f, jointDC))
                             * (1.0f - smoothstep(3.2f, 6.0f, jointMaxLF));

        if (jointPatchGate <= 1e-4f) {
            for (int c = 0; c < 4; ++c) {
                work[c][0] = float4(0.0f);
                work[c][1] = float4(0.0f);
                work[c][2] = float4(0.0f);
                work[c][3] = float4(0.0f);
            }
        } else {
            float kHF = mix(5.0f, 2.2f, smoothstep(0.18f, 0.45f, fracQuad));
            for (int v = 0; v < 4; ++v) {
                float4 jr4 = max(
                    max((work[0][v] * work[0][v]) / diffVar[0], (work[1][v] * work[1][v]) / diffVar[1]),
                    max((work[2][v] * work[2][v]) / diffVar[2], (work[3][v] * work[3][v]) / diffVar[3])
                );
                float jrVals[4] = { jr4.x, jr4.y, jr4.z, jr4.w };
                float wVals[4];
                for (int u = 0; u < 4; ++u) {
                    float jr = jrVals[u];
                    if (u + v <= 1) {
                        wVals[u] = jointPatchGate * (1.0f / (1.0f + 0.25f * jr)) * (1.0f - smoothstep(2.0f, 4.2f, jr));
                    } else {
                        wVals[u] = jointPatchGate * (kHF / (kHF + jr)) * (1.0f - smoothstep(3.5f, 9.0f, jr));
                    }
                }
                float4 wVec = float4(wVals[0], wVals[1], wVals[2], wVals[3]);
                for (int c = 0; c < 4; ++c) {
                    work[c][v] *= wVec;
                }
            }

            // Inverse separable 2D orthonormal 4x4 DCT for all 4 CFA sites
            for (int c = 0; c < 4; ++c) {
                work[c][0] = dct4_inv(work[c][0]);
                work[c][1] = dct4_inv(work[c][1]);
                work[c][2] = dct4_inv(work[c][2]);
                work[c][3] = dct4_inv(work[c][3]);
                transpose4x4(work[c]);
                work[c][0] = dct4_inv(work[c][0]);
                work[c][1] = dct4_inv(work[c][1]);
                work[c][2] = dct4_inv(work[c][2]);
                work[c][3] = dct4_inv(work[c][3]);
                transpose4x4(work[c]);
            }
        }

        // Raised-cosine Hann overlap-add with shared per-quad saturation & outlier gate across all 4 CFA sites
        const float hann1D[4] = { 0.14644661f, 0.85355339f, 0.85355339f, 0.14644661f };
        for (int j = 0; j < 4; ++j) {
            int qy = qy0 + j;
            if (qy < 0 || qy >= qh) continue;
            float hy = hann1D[j];
            for (int c = 0; c < 4; ++c) {
                int px = c & 1;
                int py = c >> 1;
                uint by = uint(qy * 2 + py);
                float rVals[4] = { refP[c][j].x, refP[c][j].y, refP[c][j].z, refP[c][j].w };
                float dVals[4] = { work[c][j].x, work[c][j].y, work[c][j].z, work[c][j].w };
                for (int i = 0; i < 4; ++i) {
                    int qx = qx0 + i;
                    if (qx < 0 || qx >= qw) continue;
                    float qwGate = quadWeight[j * 4 + i];
                    float hw = hann1D[i] * hy;
                    float mergedVal = rVals[i] + qwGate * dVals[i];
                    if (!isfinite(mergedVal)) mergedVal = isfinite(rVals[i]) ? rVals[i] : 0.0f;
                    uint2 coord = uint2(uint(qx * 2 + px), by);
                    float prevS = accumSum.read(coord).r;
                    float prevW = accumW.read(coord).r;
                    accumSum.write(float4(prevS + hw * mergedVal, 0.0f, 0.0f, 0.0f), coord);
                    accumW.write(float4(prevW + hw, 0.0f, 0.0f, 0.0f), coord);
                }
            }
        }
    }

    /// Signed Float32 linear finalization into .r32Float texture for direct LinearDNGEncoder handoff:
    /// preserves unclamped signed `(raw - black) / (white - black)` precision (no zero-clipping bias!)
    /// while detecting any NaN/Inf/absurd values into stats[9].
    kernel void bayerFinalizeLinearF32(
        texture2d<float, access::read>  accumSum  [[texture(0)]],
        texture2d<float, access::read>  accumW    [[texture(1)]],
        texture2d<float, access::write> outLinear [[texture(2)]],
        device atomic_uint*             stats     [[buffer(0)]],
        constant uint2&                 dims      [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= dims.x || gid.y >= dims.y) return;
        float wSum = accumW.read(gid).r;
        float sVal = accumSum.read(gid).r;
        bool bad = (!isfinite(wSum) || wSum <= 0.0f || !isfinite(sVal));
        float mergedLin = bad ? 0.0f : (sVal / max(wSum, 1.0f));
        if (!bad && (!isfinite(mergedLin) || mergedLin < -2.0f || mergedLin > 2.5f)) {
            bad = true;
        }
        if (bad) {
            atomic_fetch_add_explicit(&stats[9], 1u, memory_order_relaxed);
            mergedLin = 0.0f;
        }
        outLinear.write(float4(mergedLin, 0.0f, 0.0f, 0.0f), gid);
    }

    /// Anti-veiling-glare dark-floor finalize directly into wire-order shared MTLBuffer:
    /// divides linear accumulator, clamps negative excursions cleanly to 0.0 linear (zero veiling pedestal),
    /// counts any NaN/Inf/out-of-range accumulators into stats[9], maps to native 14/16-bit DN, and
    /// optionally byte-swaps in 1 instruction for big-endian ("MM") Apple DNGs.
    kernel void bayerFinalizeU16(
        texture2d<float, access::read>  accumSum  [[texture(0)]],
        texture2d<float, access::read>  accumW    [[texture(1)]],
        device ushort*                  outPixels [[buffer(0)]],
        device atomic_uint*             stats     [[buffer(1)]],
        constant FinalizeParams&        p         [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.bayerW || gid.y >= p.bayerH) return;
        uint cfaIdx = ((gid.y & 1u) << 1u) | (gid.x & 1u);
        float wSum = accumW.read(gid).r;
        float sVal = accumSum.read(gid).r;
        bool bad = (!isfinite(wSum) || wSum <= 0.0f || !isfinite(sVal));
        float mergedLin = bad ? 0.0f : (sVal / max(wSum, 1.0f));
        if (!bad && (!isfinite(mergedLin) || mergedLin < -1.0f || mergedLin > 2.0f)) {
            bad = true;
        }
        if (bad) {
            atomic_fetch_add_explicit(&stats[9], 1u, memory_order_relaxed);
        }
        float cleanLin = (!bad && isfinite(mergedLin)) ? clamp(mergedLin, 0.0f, 1.0f) : 0.0f;
        float outDN = p.outBlack[cfaIdx] + cleanLin * p.outSpan[cfaIdx];
        uint u = uint(clamp(round(outDN), 0.0f, p.outWhite));
        ushort val = ushort(u);
        if (p.outputBigEndian != 0u) {
            val = ushort(((u & 0xFFu) << 8u) | ((u >> 8u) & 0xFFu));
        }
        outPixels[gid.y * p.bayerW + gid.x] = val;
    }

    /// < 1ms GPU 4-Channel (CFA 00/10/01/11 -> R/Gr/Gb/B) + 256-Bin Linear Black-Floor (P05) Parity Kernel:
    /// compares the wire-order merged MTLBuffer directly against the sharpest reference Bayer texture
    /// using threadgroup-local histogram & float4 sum reduction (zero per-pixel global atomics!).
    /// Buffer layout (522 uint32s):
    ///   [0..3]   sumMergedFixed (cfaIdx 0..3)
    ///   [4..7]   sumRefFixed    (cfaIdx 0..3)
    ///   [8]      quadCount
    ///   [9]      nanInfCount (incremented by both bayerFinalizeU16 and out-of-range DN check here)
    ///   [10..265]  histMerged[256] (0.001 resolution over [0.0, 0.254], bin 255 = overflow >= 0.255)
    ///   [266..521] histRef[256]
    kernel void bayerParityStats(
        texture2d<uint, access::read> refTex       [[texture(0)]],
        device const ushort*          mergedPixels [[buffer(0)]],
        device atomic_uint*           stats        [[buffer(1)]],
        constant ParityParams&        p            [[buffer(2)]],
        uint2 gid  [[thread_position_in_grid]],
        uint2 tid  [[thread_position_in_threadgroup]],
        uint2 tgsz [[threads_per_threadgroup]]
    ) {
        threadgroup atomic_uint tgHistM[256];
        threadgroup atomic_uint tgHistR[256];
        threadgroup float4      tgSumM[256];
        threadgroup float4      tgSumR[256];
        threadgroup uint        tgCount[256];
        threadgroup uint        tgBad[256];

        uint lid = tid.y * tgsz.x + tid.x;
        if (lid < 256u) {
            atomic_store_explicit(&tgHistM[lid], 0u, memory_order_relaxed);
            atomic_store_explicit(&tgHistR[lid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 mLin = float4(0.0f);
        float4 rLin = float4(0.0f);
        uint localCount = 0u;
        uint localBad = 0u;

        if (gid.x < p.roiQW && gid.y < p.roiQH) {
            uint bx = (p.roiQX0 + gid.x) * 2u;
            uint by = (p.roiQY0 + gid.y) * 2u;
            uint row0 = by * p.bayerW + bx;
            uint row1 = (by + 1u) * p.bayerW + bx;

            uint m0 = uint(mergedPixels[row0]);
            uint m1 = uint(mergedPixels[row0 + 1u]);
            uint m2 = uint(mergedPixels[row1]);
            uint m3 = uint(mergedPixels[row1 + 1u]);
            if (p.mergedBigEndian != 0u) {
                m0 = ((m0 & 0xFFu) << 8u) | ((m0 >> 8u) & 0xFFu);
                m1 = ((m1 & 0xFFu) << 8u) | ((m1 >> 8u) & 0xFFu);
                m2 = ((m2 & 0xFFu) << 8u) | ((m2 >> 8u) & 0xFFu);
                m3 = ((m3 & 0xFFu) << 8u) | ((m3 >> 8u) & 0xFFu);
            }
            if (m0 > p.outWhite) localBad += 1u;
            if (m1 > p.outWhite) localBad += 1u;
            if (m2 > p.outWhite) localBad += 1u;
            if (m3 > p.outWhite) localBad += 1u;

            uint r0 = refTex.read(uint2(bx,      by)).r;
            uint r1 = refTex.read(uint2(bx + 1u, by)).r;
            uint r2 = refTex.read(uint2(bx,      by + 1u)).r;
            uint r3 = refTex.read(uint2(bx + 1u, by + 1u)).r;

            mLin = clamp((float4(float(m0), float(m1), float(m2), float(m3)) - p.outBlack) * p.outInvSpan, 0.0f, 1.0f);
            rLin = clamp((float4(float(r0), float(r1), float(r2), float(r3)) - p.refBlack) * p.refInvSpan, 0.0f, 1.0f);

            float mY = 0.25f * (mLin.x + mLin.y + mLin.z + mLin.w);
            float rY = 0.25f * (rLin.x + rLin.y + rLin.z + rLin.w);
            uint mBin = (mY >= 0.255f) ? 255u : min(255u, uint(floor(mY * 1000.0f)));
            uint rBin = (rY >= 0.255f) ? 255u : min(255u, uint(floor(rY * 1000.0f)));
            atomic_fetch_add_explicit(&tgHistM[mBin], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&tgHistR[rBin], 1u, memory_order_relaxed);
            localCount = 1u;
        }

        tgSumM[lid]  = mLin;
        tgSumR[lid]  = rLin;
        tgCount[lid] = localCount;
        tgBad[lid]   = localBad;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint total = tgsz.x * tgsz.y;
        for (uint stride = total >> 1u; stride > 0u; stride >>= 1u) {
            if (lid < stride) {
                tgSumM[lid]  += tgSumM[lid + stride];
                tgSumR[lid]  += tgSumR[lid + stride];
                tgCount[lid] += tgCount[lid + stride];
                tgBad[lid]   += tgBad[lid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lid < 256u) {
            uint hm = atomic_load_explicit(&tgHistM[lid], memory_order_relaxed);
            if (hm > 0u) {
                atomic_fetch_add_explicit(&stats[10u + lid], hm, memory_order_relaxed);
            }
            uint hr = atomic_load_explicit(&tgHistR[lid], memory_order_relaxed);
            if (hr > 0u) {
                atomic_fetch_add_explicit(&stats[266u + lid], hr, memory_order_relaxed);
            }
        }

        if (lid == 0u) {
            float4 sm = tgSumM[0] * p.sumScale;
            float4 sr = tgSumR[0] * p.sumScale;
            atomic_fetch_add_explicit(&stats[0], uint(round(sm.x)), memory_order_relaxed);
            atomic_fetch_add_explicit(&stats[1], uint(round(sm.y)), memory_order_relaxed);
            atomic_fetch_add_explicit(&stats[2], uint(round(sm.z)), memory_order_relaxed);
            atomic_fetch_add_explicit(&stats[3], uint(round(sm.w)), memory_order_relaxed);
            atomic_fetch_add_explicit(&stats[4], uint(round(sr.x)), memory_order_relaxed);
            atomic_fetch_add_explicit(&stats[5], uint(round(sr.y)), memory_order_relaxed);
            atomic_fetch_add_explicit(&stats[6], uint(round(sr.z)), memory_order_relaxed);
            atomic_fetch_add_explicit(&stats[7], uint(round(sr.w)), memory_order_relaxed);
            if (tgCount[0] > 0u) {
                atomic_fetch_add_explicit(&stats[8], tgCount[0], memory_order_relaxed);
            }
            if (tgBad[0] > 0u) {
                atomic_fetch_add_explicit(&stats[9], tgBad[0], memory_order_relaxed);
            }
        }
    }

    /// 5x5 Malvar-He-Cutler (ICASSP 2004) Gradient-Corrected Linear CFA Demosaic
    /// + Dual-Illuminant DNG ForwardMatrix1/2 -> Linear Rec.2020 (zero sharpening, zero gamut distortion).
    inline float sampleNormBayer(texture2d<uint, access::read> tex, int x, int y, int w1, int h1,
                                 float4 blackLevels, float4 invSpans) {
        int cx = clamp(x, 0, w1);
        int cy = clamp(y, 0, h1);
        uint idx = ((uint(cy) & 1u) << 1u) | (uint(cx) & 1u);
        uint v = tex.read(uint2(uint(cx), uint(cy))).r;
        return max(0.0f, (float(v) - blackLevels[idx]) * invSpans[idx]);
    }

    kernel void bayerMalvarDemosaicRec2020(
        texture2d<uint, access::read>  bayer [[texture(0)]],
        texture2d<half, access::write> out   [[texture(1)]],
        constant DemosaicParams& p           [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.width || gid.y >= p.height) return;
        int x = int(gid.x), y = int(gid.y);
        int w1 = int(p.width) - 1, h1 = int(p.height) - 1;

        float c00 = sampleNormBayer(bayer, x,     y,     w1, h1, p.blackLevels, p.invSpans);
        float cN1 = sampleNormBayer(bayer, x,     y - 1, w1, h1, p.blackLevels, p.invSpans);
        float cS1 = sampleNormBayer(bayer, x,     y + 1, w1, h1, p.blackLevels, p.invSpans);
        float cW1 = sampleNormBayer(bayer, x - 1, y,     w1, h1, p.blackLevels, p.invSpans);
        float cE1 = sampleNormBayer(bayer, x + 1, y,     w1, h1, p.blackLevels, p.invSpans);
        float cNW = sampleNormBayer(bayer, x - 1, y - 1, w1, h1, p.blackLevels, p.invSpans);
        float cNE = sampleNormBayer(bayer, x + 1, y - 1, w1, h1, p.blackLevels, p.invSpans);
        float cSW = sampleNormBayer(bayer, x - 1, y + 1, w1, h1, p.blackLevels, p.invSpans);
        float cSE = sampleNormBayer(bayer, x + 1, y + 1, w1, h1, p.blackLevels, p.invSpans);
        float cN2 = sampleNormBayer(bayer, x,     y - 2, w1, h1, p.blackLevels, p.invSpans);
        float cS2 = sampleNormBayer(bayer, x,     y + 2, w1, h1, p.blackLevels, p.invSpans);
        float cW2 = sampleNormBayer(bayer, x - 2, y,     w1, h1, p.blackLevels, p.invSpans);
        float cE2 = sampleNormBayer(bayer, x + 2, y,     w1, h1, p.blackLevels, p.invSpans);

        uint px = gid.x & 1u, py = gid.y & 1u;
        uint color = (py == 0u) ? ((px == 0u) ? p.cfa00 : p.cfa10)
                                : ((px == 0u) ? p.cfa01 : p.cfa11);
        uint rowOther = (py == 0u) ? ((px == 0u) ? p.cfa10 : p.cfa00)
                                   : ((px == 0u) ? p.cfa11 : p.cfa01);

        float r, g, b;
        float diagSum = cNW + cNE + cSW + cSE;
        float card2   = cN2 + cS2 + cW2 + cE2;

        if (color == 0u) {
            r = c00;
            g = (4.0f * c00 + 2.0f * (cN1 + cS1 + cW1 + cE1) - card2) * 0.125f;
            b = (6.0f * c00 + 2.0f * diagSum - 1.5f * card2) * 0.125f;
        } else if (color == 2u) {
            b = c00;
            g = (4.0f * c00 + 2.0f * (cN1 + cS1 + cW1 + cE1) - card2) * 0.125f;
            r = (6.0f * c00 + 2.0f * diagSum - 1.5f * card2) * 0.125f;
        } else {
            g = c00;
            float horiz = (5.0f * c00 + 4.0f * (cW1 + cE1) - (cW2 + cE2) + 0.5f * (cN2 + cS2) - diagSum) * 0.125f;
            float vert  = (5.0f * c00 + 4.0f * (cN1 + cS1) - (cN2 + cS2) + 0.5f * (cW2 + cE2) - diagSum) * 0.125f;
            if (rowOther == 0u) {
                r = horiz;
                b = vert;
            } else {
                r = vert;
                b = horiz;
            }
        }

        float3 cam = max(float3(r, g, b), float3(0.0f));
        float3 rec2020 = max(float3(
            dot(p.m0.xyz, cam),
            dot(p.m1.xyz, cam),
            dot(p.m2.xyz, cam)
        ), float3(0.0f));
        out.write(half4(half3(rec2020), half(1.0h)), gid);
    }
    """
}
