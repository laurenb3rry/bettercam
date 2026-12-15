import CoreGraphics
import CoreImage
@preconcurrency import CoreVideo
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers
import os
import simd
#if canImport(QuartzCore)
import QuartzCore
#endif

// =============================================================================
// BetterCam Definitive — Pure-Metal v18 Cinema Drama Grading Engine (System C)
// =============================================================================
// Architecture:
//   - Consumes System B's unclipped Scene-Linear Extended Rec.2020 (zero-copy bypass).
//   - Zero Core ML bilateral grids, zero 3D LUTs, zero .metal build-phase files:
//     all v18 Cinema Drama kernels are runtime-compiled from MSL source with exact
//     16-byte-aligned V18StockUniforms (544B) & V18FrameUniforms (160B) static_asserts.
//   - Phase 1a (Full-Frame 1/8-Res Pre-Pass <= 512px, .rgba16Float):
//       * v18GlobalMapsTex: R = blurred Y1 (scale=10), G = blurred L_mid (scale=14),
//         B = feathered sculpt_ev (skyND + depthNF + subjWin + twiArchEV + fgKeyEV),
//         A = feathered per_soft (sigma ~ 0.016 * W).
//       * v18BloomHalTex: dual-scale separable Gaussian bloom + warm film halation.
//   - Phase 1b (Main Grading Kernel — 13-Step v18 Pipeline):
//       * Shares unified v18GradePixel(...) across still tiles, 60fps T1/T2 viewfinder,
//         720px shutter snapshot, and Display P3 CIImage fallback.
//       * Tile overlap ALWAYS pad = max(sysBOverlap, 16) so 3x3 Local Laplacian has zero seams.
//       * Output converted sRGB -> Linear sRGB -> Linear Display P3 -> sRGB OETF.
//   - Phase 1 -> Phase 2 Export Hygiene (writeTiledHEIF10 & writeTiledJPEG):
//       * All CIRAWFilter, CIImage, proxy buffers, mask textures, v18GlobalMapsTex,
//         v18BloomHalTex, and GPU tile pools are strictly scoped inside Phase 1 and
//         released BEFORE Phase 2 pure-CPU provideImageData / CGDataProvider.
// =============================================================================

enum DefinitiveGradingEngine {
    static let workingRec2020 = DefinitiveTechnicalIQEngine.workingRec2020
    static let outputDisplayP3 = DefinitiveTechnicalIQEngine.outputDisplayP3
    private static let log = Logger(subsystem: "bettercam", category: "systemC.v18")

    /// Retained for source compatibility with legacy CLI/diagnostic harnesses (unused in pure-Metal v18).
    static var externalLUTSearchDir: URL? = nil

    struct RenderTelemetry {
        let lookID: DefinitiveLookID
        let plan: GradingPlanV10
        let v18State: V18GradingState
        let lutSource: String
        let tilesRendered: Int
        let renderSeconds: Double
    }

    private static let telemetryLock = NSLock()
    private static var _lastTelemetry: RenderTelemetry?
    static var lastRenderTelemetry: RenderTelemetry? { telemetryLock.withLock { _lastTelemetry } }

    enum LivePreviewMode: Sendable {
        case neutralPassthrough
        case liveColorist
    }
    static var livePreviewMode: LivePreviewMode = .neutralPassthrough
    static var isLiveColorGradingEnabled: Bool = false

    private static var isNeutralPassthroughActive: Bool {
        !isLiveColorGradingEnabled || livePreviewMode == .neutralPassthrough
    }

    /// Shared unified async v18 grading planner (inactive in neutral passthrough mode).
    static let sharedPlanner = LiveGradingPlanner()

    static func warm() {
        DispatchQueue.global(qos: .userInitiated).async {
            if !isNeutralPassthroughActive {
                _ = sharedPlanner
            }
            guard MetalRuntime.shared != nil else { return }
            Task { @MainActor in
                DefinitiveEngineStatus.shared.updateLUTSource("V18 METAL")
                DefinitiveEngineStatus.shared.clearError()
            }
        }
    }

    static func decodeMode(for look: DefinitiveLookID) -> RawDecodeMode {
        look.isNeutral ? .neutralDisplay : .linearV18
    }

    static func purgeMemory() {
        stillMaskLock.withLock { stillMaskLRU.removeAll() }
        MetalRuntime.shared?.purgeTilePool()
    }

    static func notifyLookChange(to look: DefinitiveLookID) {
        guard !isNeutralPassthroughActive else { return }
        sharedPlanner.resetForLookChange(to: look)
    }

    static func setZoomActive(_ active: Bool, now: CFTimeInterval = ProcessInfo.processInfo.systemUptime) {
        guard !isNeutralPassthroughActive else { return }
        sharedPlanner.setZoomActive(active, now: now)
    }

    static func noteZoomScrub(now: CFTimeInterval = ProcessInfo.processInfo.systemUptime) {
        guard !isNeutralPassthroughActive else { return }
        sharedPlanner.noteZoomScrub(now: now)
    }

    // MARK: - Color-Space Conversion Helpers (CPU <-> GPU Parity)

    /// Converts an Extended Linear Rec.2020 RGBA32F proxy buffer to constant-luminance-contained
    /// Linear sRGB RGBA32F using the exact 3x3 matrix shared with the Metal shaders.
    private static func convertLinearRec2020ProxyToLinearSRGB(
        _ r20: [Float],
        width: Int,
        height: Int
    ) -> [Float] {
        let count = width * height
        guard count > 0, r20.count >= count * 4 else { return [] }
        var out = [Float](repeating: 0.0, count: count * 4)
        for i in 0..<count {
            let b = i * 4
            let rr = r20[b]
            let rg = r20[b + 1]
            let rb = r20[b + 2]
            var sr =  1.66049100 * rr - 0.58764114 * rg - 0.07284986 * rb
            var sg = -0.12455047 * rr + 1.13289990 * rg - 0.00834942 * rb
            var sb = -0.01815076 * rr - 0.10057890 * rg + 1.11872966 * rb
            let y = max(0.2126 * sr + 0.7152 * sg + 0.0722 * sb, 0.0)
            let mn = min(sr, min(sg, sb))
            if mn < 0.0 {
                if y > 1e-7 {
                    let t = y / (y - mn)
                    sr = max(0.0, y + t * (sr - y))
                    sg = max(0.0, y + t * (sg - y))
                    sb = max(0.0, y + t * (sb - y))
                } else {
                    sr = 0.0; sg = 0.0; sb = 0.0
                }
            }
            out[b]     = sr.isFinite ? sr : 0.0
            out[b + 1] = sg.isFinite ? sg : 0.0
            out[b + 2] = sb.isFinite ? sb : 0.0
            out[b + 3] = 1.0
        }
        return out
    }

    /// Synthesizes a legacy `GradingPlanV10` summary from `V18GradingState` so callers that inspect
    /// `res.plan` (e.g. `Library.swift` & `Diagnostics.swift`) remain 100% compatible.
    private static func makeCompatPlan(from state: V18GradingState) -> GradingPlanV10 {
        var plan = GradingPlanV10(lookID: state.lookID.rawValue)
        plan.sceneRegime = state.diagnosticTag
        plan.exposureEV = state.resolvedKnobs.ev
        plan.contrastScale = state.resolvedKnobs.contrast
        plan.localShadowOpenEV = state.resolvedKnobs.shLift
        plan.skyDensityEV = state.resolvedKnobs.skyND
        plan.halationStrength = state.halBoost
        return plan
    }

    // MARK: - Still Mask Cache (2-Entry LRU for Instant < 6ms Darkroom Pad / Slider Drags)

    private struct StillMaskCacheKey: Hashable {
        let path: String
        let cropBits: UInt64
        let biasBits: UInt64
        let depthTexID: UInt
        let accurate: Bool
    }

    private static let stillMaskLock = NSLock()
    private static var stillMaskLRU: [(key: StillMaskCacheKey, linearSRGB: [Float], width: Int, height: Int, masks: V18ProxyMasks)] = []
    private static let maxStillMaskEntries = 2

    private static func resolveStillLinearSRGBAndMasks(
        url: URL,
        crop: Double,
        captureBias: Double,
        proxyR20: [Float],
        proxyW: Int,
        proxyH: Int,
        depthTexture: MTLTexture?,
        accurate: Bool,
        allowCache: Bool
    ) -> (linearSRGB: [Float], width: Int, height: Int, masks: V18ProxyMasks) {
        let depthID: UInt = depthTexture.map { UInt(bitPattern: ObjectIdentifier($0 as AnyObject)) } ?? 0
        let key = StillMaskCacheKey(
            path: url.path,
            cropBits: crop.bitPattern,
            biasBits: captureBias.bitPattern,
            depthTexID: depthID,
            accurate: accurate
        )
        if allowCache,
           let hit = stillMaskLock.withLock({ stillMaskLRU.first(where: { $0.key == key }) }) {
            return (hit.linearSRGB, hit.width, hit.height, hit.masks)
        }

        let linSRGB = convertLinearRec2020ProxyToLinearSRGB(proxyR20, width: proxyW, height: proxyH)
        let sky = SkySegmentationEngine.shared.predictSkyMask(
            fromLinearSRGBRGBA32F: linSRGB, width: proxyW, height: proxyH
        )
        let per = PersonSegmentationEngine.predictPersonMask(
            fromLinearSRGBRGBA32F: linSRGB, width: proxyW, height: proxyH, accurate: accurate
        )
        let disp: (values: [Float], width: Int, height: Int)?
        if let depthTex = depthTexture {
            disp = V18ProxyMasks.extractDisparity(
                fromDepthTexture: depthTex,
                targetWidth: min(proxyW, 128),
                targetHeight: min(proxyH, 128)
            )
        } else {
            disp = nil
        }

        let masks = V18ProxyMasks(
            skyMask: sky.mask, skyWidth: sky.width, skyHeight: sky.height,
            personMask: per.mask, personWidth: per.width, personHeight: per.height,
            depthDisparity: disp?.values ?? [], depthWidth: disp?.width ?? 0, depthHeight: disp?.height ?? 0
        )

        if allowCache {
            stillMaskLock.withLock {
                stillMaskLRU.removeAll { $0.key == key }
                stillMaskLRU.insert((key, linSRGB, proxyW, proxyH, masks), at: 0)
                if stillMaskLRU.count > maxStillMaskEntries {
                    stillMaskLRU.removeLast(stillMaskLRU.count - maxStillMaskEntries)
                }
            }
        }
        return (linSRGB, proxyW, proxyH, masks)
    }

    // MARK: - Phase 1a Pre-Pass Dimensions & Mask Texture Upload

    static func prepassDimensions(
        forWidth w: Int,
        height h: Int,
        isAlreadyProxy: Bool = false
    ) -> (width: Int, height: Int) {
        let longEdge = max(w, h)
        guard longEdge > 0 else { return (16, 16) }
        let targetLong: Int
        if isAlreadyProxy {
            targetLong = min(512, max(16, longEdge))
        } else {
            targetLong = min(512, max(16, min(longEdge, (longEdge + 7) / 8)))
        }
        let scale = Double(targetLong) / Double(longEdge)
        let bw = max(8, Int((Double(w) * scale).rounded()))
        let bh = max(8, Int((Double(h) * scale).rounded()))
        return (bw, bh)
    }

    private static func uploadMaskR16Float(
        values: [Float],
        width: Int,
        height: Int,
        device: MTLDevice
    ) -> MTLTexture? {
        guard width >= 2, height >= 2, values.count >= width * height else { return nil }
        let n = width * height
        var f16 = [UInt16](repeating: 0, count: n)
        for i in 0..<n {
            let v = values[i]
            let c = v.isFinite ? max(0.0, min(1.0, v)) : 0.0
            f16[i] = Float16(c).bitPattern
        }
        let d = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float, width: width, height: height, mipmapped: false
        )
        d.usage = [.shaderRead]
        d.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: d) else { return nil }
        f16.withUnsafeBytes { ptr in
            tex.replace(
                region: MTLRegionMake2D(0, 0, width, height),
                mipmapLevel: 0,
                withBytes: ptr.baseAddress!,
                bytesPerRow: width * 2
            )
        }
        return tex
    }

    private static func uploadLinearProxyRGBA16F(
        fromRGBA32F rgba: [Float],
        width: Int,
        height: Int,
        device: MTLDevice
    ) -> MTLTexture? {
        guard width >= 4, height >= 4, rgba.count >= width * height * 4 else { return nil }
        let count = width * height * 4
        var f16 = [UInt16](repeating: 0, count: count)
        for i in 0..<count {
            let v = rgba[i]
            let c = v.isFinite ? max(-65000.0, min(65000.0, v)) : 0.0
            f16[i] = Float16(c).bitPattern
        }
        let d = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false
        )
        d.usage = [.shaderRead]
        d.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: d) else { return nil }
        f16.withUnsafeBytes { ptr in
            tex.replace(
                region: MTLRegionMake2D(0, 0, width, height),
                mipmapLevel: 0,
                withBytes: ptr.baseAddress!,
                bytesPerRow: width * 8
            )
        }
        return tex
    }

    private static func makeNeutralGradingState(
        padTone: Float,
        padColor: Float,
        userEV: Double,
        userWarmth: Double,
        userContrast: Double,
        userShadows: Double,
        userSky: Double,
        hasDepthMap: Bool
    ) -> V18GradingState {
        let tone = clamp(padTone.isFinite ? padTone : 0.0, -1.0, 1.0)
        let color = clamp(padColor.isFinite ? padColor : 0.0, -1.0, 1.0)
        let evDelta = userEV.isFinite ? Float(userEV) : 0.0
        let warmthDelta = userWarmth.isFinite ? Float(userWarmth) : 0.0
        let contrastDelta = userContrast.isFinite ? Float(userContrast) : 0.0
        let shadowDelta = userShadows.isFinite ? Float(userShadows) : 0.0
        let skyDelta = userSky.isFinite ? Float(userSky) : 0.0

        var k = V18ControllerKnobs.neutral
        k.ev = clamp(evDelta + tone * 0.34, -3.5, 3.5)
        k.wbTemp = clamp(warmthDelta * 0.14, -0.35, 0.35)
        k.contrast = clamp(1.0 + contrastDelta * 0.28 - tone * 0.14, 0.65, 1.65)
        k.shLift = clamp(shadowDelta * 0.55 + tone * 0.25, -0.55, 1.35)
        k.skyND = clamp(skyDelta * 0.45, -1.60, 0.60)
        return V18GradingState(
            lookID: .neutral,
            rawKnobs: .neutral,
            resolvedKnobs: k,
            nightCleanMud: 0.0,
            halBoost: 0.0,
            twiArchEV: 0.0,
            fgKeyEV: 0.0,
            darkK: 0.0,
            p20L: 0.18,
            p55L: 0.50,
            padTone: tone,
            padColor: color,
            skyFrac: 0.0,
            perFrac: 0.0,
            diagnosticTag: "neutral-p3",
            schemaVersion: BetterCamV18Weights.schemaVersion,
            hasDepthMap: hasDepthMap
        )
    }

    private static func makeFrameUniforms(
        state: V18GradingState,
        fullW: Int,
        fullH: Int,
        tileOriginX: Int,
        tileOriginY: Int,
        tileCropX0: Int,
        tileCropY0: Int,
        outW: Int,
        outH: Int,
        userSaturation: Double,
        userHighlights: Double,
        grainSeed: UInt32,
        hasSkyMask: Bool,
        hasDepthMap: Bool,
        hasPersonMask: Bool,
        enableGrain: Bool,
        enableClarityAcutance: Bool,
        isViewfinder: Bool,
        viewfinderContrastScale: Float = 1.0,
        cropFactor: Float = 1.0,
        srcW: Float = 0.0,
        srcH: Float = 0.0,
        videoEncoding: VideoColorEncodingV9? = nil
    ) -> V18FrameUniforms {
        let k = state.resolvedKnobs
        var flags: UInt32 = 0
        if enableGrain && !isViewfinder { flags |= V18FrameUniforms.flagEnableGrain }
        if hasSkyMask { flags |= V18FrameUniforms.flagHasSkyMask }
        if hasDepthMap { flags |= V18FrameUniforms.flagHasDepthMap }
        if hasPersonMask { flags |= V18FrameUniforms.flagHasPersonMask }
        if isViewfinder { flags |= V18FrameUniforms.flagIsViewfinder }
        if videoEncoding?.tier == .tier1HighLatitudeHLG { flags |= V18FrameUniforms.flagIsHLG10 }
        if enableClarityAcutance { flags |= V18FrameUniforms.flagEnableClarityAcutance }
        if state.lookID.isNeutral { flags |= V18FrameUniforms.flagIsNeutral }

        let enc = videoEncoding
        let safeCrop: Float = cropFactor.isFinite ? max(1.0, cropFactor) : 1.0
        return V18FrameUniforms(
            resolved0: SIMD4<Float>(k.ev, k.contrast, k.pivot, k.shLift),
            resolved1: SIMD4<Float>(k.wbTemp, k.skyND, k.depthNF, k.subjWin),
            resolved2: SIMD4<Float>(k.midVib, k.subDens, state.nightCleanMud, state.halBoost),
            resolved3: SIMD4<Float>(state.twiArchEV, state.fgKeyEV, state.darkK, state.padColor),
            userAdjust: SIMD4<Float>(Float(userSaturation), Float(userHighlights), state.padTone, viewfinderContrastScale),
            vfTransform: SIMD4<Float>(safeCrop, srcW, srcH, 0.0),
            tileGeom: SIMD4<UInt32>(UInt32(max(1, fullW)), UInt32(max(1, fullH)), UInt32(max(0, tileOriginX)), UInt32(max(0, tileOriginY))),
            tileCrop: SIMD4<UInt32>(UInt32(max(0, tileCropX0)), UInt32(max(0, tileCropY0)), UInt32(max(1, outW)), UInt32(max(1, outH))),
            flagsAndSeed: SIMD4<UInt32>(
                grainSeed,
                flags,
                UInt32(max(0, enc?.isBiPlanarYUV ?? 0)),
                UInt32(max(0, enc?.matrix.rawValue ?? 0))
            ),
            videoEncoding: SIMD4<UInt32>(
                UInt32(max(0, enc?.range.rawValue ?? 0)),
                UInt32(max(0, enc?.primaries.rawValue ?? 1)),
                UInt32(max(0, enc?.transfer.rawValue ?? 0)),
                UInt32(max(0, enc?.tier.rawValue ?? 2))
            )
        )
    }

    // MARK: - Phase 1a GPU Pre-Pass Encoder (Stills & Viewfinder)

    private struct PrepassTextures {
        let globalMaps: MTLTexture
        let bloomHal: MTLTexture
        let scratchRetain: [MTLTexture]
    }

    /// Encodes Phase 1a (`v18GlobalMapsTex` + `v18BloomHalTex`) at `1/8`-res (`<= 512px`, `.rgba16Float`)
    /// from a linear Rec.2020 source texture (`isAlreadyLinearSRGB == false`) or linear sRGB proxy (`true`).
    private static func encodeStillPrepass(
        srcTexture: MTLTexture,
        isAlreadyProxy: Bool,
        isAlreadyLinearSRGB: Bool,
        frameUniforms: V18FrameUniforms,
        stockUniforms: V18StockUniforms,
        masks: V18ProxyMasks,
        commandBuffer cb: MTLCommandBuffer,
        runtime rt: MetalRuntime
    ) -> PrepassTextures? {
        let dims = prepassDimensions(forWidth: srcTexture.width, height: srcTexture.height, isAlreadyProxy: isAlreadyProxy)
        let pw = dims.width, ph = dims.height
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: pw, height: ph, mipmapped: false
        )
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .private
        guard let workA = rt.device.makeTexture(descriptor: desc),
              let workB = rt.device.makeTexture(descriptor: desc),
              let globalMaps = rt.device.makeTexture(descriptor: desc),
              let bloomSrc = rt.device.makeTexture(descriptor: desc),
              let bloomNarrowH = rt.device.makeTexture(descriptor: desc),
              let bloomWideH = rt.device.makeTexture(descriptor: desc),
              let bloomHal = rt.device.makeTexture(descriptor: desc) else { return nil }

        let skyTex = uploadMaskR16Float(values: masks.skyMask, width: masks.skyWidth, height: masks.skyHeight, device: rt.device)
        let perTex = uploadMaskR16Float(values: masks.personMask, width: masks.personWidth, height: masks.personHeight, device: rt.device)
        let dispTex = uploadMaskR16Float(values: masks.depthDisparity, width: masks.depthWidth, height: masks.depthHeight, device: rt.device)

        var frame = frameUniforms
        var stock = stockUniforms
        var pp = PrepassParams(
            preW: Int32(pw), preH: Int32(ph),
            isLinearSRGB: isAlreadyLinearSRGB ? 1 : 0,
            _pad0: 0
        )

        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(width: pw, height: ph, depth: 1)
        let maxDim = Float(max(pw, ph))

        // Pass 1: Base Y1, raw sculpt_ev, raw per_soft -> workA
        guard let enc1 = cb.makeComputeCommandEncoder() else { return nil }
        enc1.setComputePipelineState(rt.pPrepassBase)
        enc1.setTexture(srcTexture, index: 0)
        enc1.setTexture(skyTex ?? rt.dummyMaskR16, index: 1)
        enc1.setTexture(perTex ?? rt.dummyMaskR16, index: 2)
        enc1.setTexture(dispTex ?? rt.dummyMaskR16, index: 3)
        enc1.setTexture(workA, index: 4)
        enc1.setBytes(&frame, length: MemoryLayout<V18FrameUniforms>.stride, index: 0)
        enc1.setBytes(&pp, length: MemoryLayout<PrepassParams>.stride, index: 1)
        enc1.dispatchThreads(grid, threadsPerThreadgroup: tg)
        enc1.endEncoding()

        // Pass 2: Separable Gaussian Blur H & V for R (Y1, scale=10), B (sculpt_ev), A (per_soft, 0.016*W)
        let sigY1 = max(1.5, min(14.0, maxDim * 0.014))
        let sigSculpt = max(2.0, min(18.0, maxDim * 0.022))
        let sigPer = max(1.5, min(16.0, Float(pw) * 0.016))
        let rad1 = Int32(max(4, min(24, Int(ceilf(max(sigY1, max(sigSculpt, sigPer)) * 2.2)))))
        var blur1H = Blur4Params(
            width: Int32(pw), height: Int32(ph), dirX: 1, dirY: 0, radius: rad1, channelMask: 0x0D, // R, B, A
            sigma: SIMD4<Float>(sigY1, 1.0, sigSculpt, sigPer)
        )
        var blur1V = Blur4Params(
            width: Int32(pw), height: Int32(ph), dirX: 0, dirY: 1, radius: rad1, channelMask: 0x0D,
            sigma: SIMD4<Float>(sigY1, 1.0, sigSculpt, sigPer)
        )
        encodeBlur4(cb: cb, rt: rt, src: workA, preserve: workA, dst: workB, params: &blur1H, grid: grid, tg: tg)
        encodeBlur4(cb: cb, rt: rt, src: workB, preserve: workB, dst: globalMaps, params: &blur1V, grid: grid, tg: tg)

        // Pass 3: Post-sculpt OKLab L_mid_raw (-> workA.g) + hi_ex (-> bloomSrc.rgb)
        guard let enc3 = cb.makeComputeCommandEncoder() else { return nil }
        enc3.setComputePipelineState(rt.pPrepassPostSculpt)
        enc3.setTexture(srcTexture, index: 0)
        enc3.setTexture(globalMaps, index: 1)
        enc3.setTexture(workA, index: 2)
        enc3.setTexture(bloomSrc, index: 3)
        enc3.setBytes(&frame, length: MemoryLayout<V18FrameUniforms>.stride, index: 0)
        enc3.setBytes(&stock, length: MemoryLayout<V18StockUniforms>.stride, index: 1)
        enc3.setBytes(&pp, length: MemoryLayout<PrepassParams>.stride, index: 2)
        enc3.dispatchThreads(grid, threadsPerThreadgroup: tg)
        enc3.endEncoding()

        // Pass 4a: Separable Gaussian Blur H & V for G (L_mid, scale=14), preserving R, B, A in globalMaps
        let sigLmid = max(1.8, min(18.0, maxDim * 0.019))
        let radLmid = Int32(max(4, min(24, Int(ceilf(sigLmid * 2.2)))))
        var blurLMH = Blur4Params(
            width: Int32(pw), height: Int32(ph), dirX: 1, dirY: 0, radius: radLmid, channelMask: 0x02, // G only
            sigma: SIMD4<Float>(1.0, sigLmid, 1.0, 1.0)
        )
        var blurLMV = Blur4Params(
            width: Int32(pw), height: Int32(ph), dirX: 0, dirY: 1, radius: radLmid, channelMask: 0x02,
            sigma: SIMD4<Float>(1.0, sigLmid, 1.0, 1.0)
        )
        encodeBlur4(cb: cb, rt: rt, src: workA, preserve: globalMaps, dst: workB, params: &blurLMH, grid: grid, tg: tg)
        encodeBlur4(cb: cb, rt: rt, src: workB, preserve: globalMaps, dst: globalMaps, params: &blurLMV, grid: grid, tg: tg)

        // Pass 4b: Dual-scale bloom & warm halation separable blur -> bloomHal
        encodeDualBloom(
            cb: cb, rt: rt,
            bloomSrc: bloomSrc, narrowH: bloomNarrowH, wideH: bloomWideH, bloomHal: bloomHal,
            pw: pw, ph: ph, halBoost: frame.resolved2.w, grid: grid, tg: tg
        )

        var retained: [MTLTexture] = [workA, workB, bloomSrc, bloomNarrowH, bloomWideH]
        if let skyTex { retained.append(skyTex) }
        if let perTex { retained.append(perTex) }
        if let dispTex { retained.append(dispTex) }
        return PrepassTextures(globalMaps: globalMaps, bloomHal: bloomHal, scratchRetain: retained)
    }

    private static func encodeBlur4(
        cb: MTLCommandBuffer,
        rt: MetalRuntime,
        src: MTLTexture,
        preserve: MTLTexture,
        dst: MTLTexture,
        params: inout Blur4Params,
        grid: MTLSize,
        tg: MTLSize
    ) {
        guard let enc = cb.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(rt.pSeparableBlur4)
        enc.setTexture(src, index: 0)
        enc.setTexture(preserve, index: 1)
        enc.setTexture(dst, index: 2)
        enc.setBytes(&params, length: MemoryLayout<Blur4Params>.stride, index: 0)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
        enc.endEncoding()
    }

    private static func encodeDualBloom(
        cb: MTLCommandBuffer,
        rt: MetalRuntime,
        bloomSrc: MTLTexture,
        narrowH: MTLTexture,
        wideH: MTLTexture,
        bloomHal: MTLTexture,
        pw: Int,
        ph: Int,
        halBoost: Float,
        grid: MTLSize,
        tg: MTLSize
    ) {
        let maxDim = Float(max(pw, ph))
        let sigNarrow = max(1.5, min(10.0, maxDim * 0.012))
        let sigWide = max(4.0, min(22.0, maxDim * 0.040))
        let radNarrow = Int32(max(4, min(16, Int(ceilf(sigNarrow * 2.3)))))
        let radWide = Int32(max(8, min(24, Int(ceilf(sigWide * 2.2)))))
        var bp = DualBloomParams(
            width: Int32(pw), height: Int32(ph),
            radNarrow: radNarrow, radWide: radWide,
            sigNarrow: sigNarrow, sigWide: sigWide,
            halBoost: halBoost, _pad0: 0.0
        )
        if let encH = cb.makeComputeCommandEncoder() {
            encH.setComputePipelineState(rt.pDualBloomBlurH)
            encH.setTexture(bloomSrc, index: 0)
            encH.setTexture(narrowH, index: 1)
            encH.setTexture(wideH, index: 2)
            encH.setBytes(&bp, length: MemoryLayout<DualBloomParams>.stride, index: 0)
            encH.dispatchThreads(grid, threadsPerThreadgroup: tg)
            encH.endEncoding()
        }
        if let encV = cb.makeComputeCommandEncoder() {
            encV.setComputePipelineState(rt.pDualBloomBlurVCombine)
            encV.setTexture(narrowH, index: 0)
            encV.setTexture(wideH, index: 1)
            encV.setTexture(bloomHal, index: 2)
            encV.setBytes(&bp, length: MemoryLayout<DualBloomParams>.stride, index: 0)
            encV.dispatchThreads(grid, threadsPerThreadgroup: tg)
            encV.endEncoding()
        }
    }

    // MARK: - Live 120Hz Neutral Passthrough Metal Viewfinder (Zero waitUntilCompleted!)

    private struct PreviewFrameHold: @unchecked Sendable {
        let buffer: CVPixelBuffer
        var lumaTex: CVMetalTexture?
        var chromaTex: CVMetalTexture?
    }

    #if canImport(QuartzCore)
    static func renderViewfinderAsync(
        pixelBuffer: CVPixelBuffer,
        into layer: CAMetalLayer,
        look: DefinitiveLookID,
        encoding: VideoColorEncodingV9,
        exposureEV: Float,
        captureBiasEV: Float,
        padTone: Float,
        padColor: Float,
        cropFactor: Float,
        displayAlpha: Float = 1.0,
        onComplete: @escaping @Sendable () -> Void
    ) {
        let t0 = ProcessInfo.processInfo.systemUptime
        guard let rt = MetalRuntime.shared, rt.vfInFlight.wait(timeout: .now()) == .success else {
            onComplete()
            return
        }

        let safeCrop: Float = cropFactor.isFinite ? max(1.0, cropFactor) : 1.0
        _ = (look, exposureEV, captureBiasEV, padTone, padColor, displayAlpha)
        renderNeutralViewfinderAsync(
            pixelBuffer: pixelBuffer,
            into: layer,
            encoding: encoding,
            cropFactor: safeCrop,
            runtime: rt,
            startTime: t0,
            onComplete: onComplete
        )
    }

    private static func renderNeutralViewfinderAsync(
        pixelBuffer: CVPixelBuffer,
        into layer: CAMetalLayer,
        encoding: VideoColorEncodingV9,
        cropFactor: Float,
        runtime rt: MetalRuntime,
        startTime t0: TimeInterval,
        onComplete: @escaping @Sendable () -> Void
    ) {
        let safeCrop: Float = cropFactor.isFinite ? max(1.0, cropFactor) : 1.0
        guard let drawable = layer.nextDrawable(),
              let cb = makeNeutralViewfinderCommandBuffer(
                pixelBuffer: pixelBuffer,
                outTexture: drawable.texture,
                encoding: encoding,
                cropFactor: safeCrop,
                runtime: rt,
                forSnapshot: false
              ) else {
            rt.vfInFlight.signal()
            onComplete()
            return
        }
        let outW = drawable.texture.width, outH = drawable.texture.height
        cb.present(drawable)
        cb.addCompletedHandler { _ in
            rt.vfInFlight.signal()
            let ms = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0
            BCPERFLogger.emit(stage: .vfFrame, ms: ms, width: outW, height: outH, sampleEvery: 30)
            onComplete()
        }
        cb.commit()
    }
    #endif

    /// Crisp 720px shutter snapshot via the single-pass neutral viewfinder Metal shader.
    static func renderViewfinderSnapshot(
        _ buffer: CVPixelBuffer,
        look: DefinitiveLookID,
        crop: Double,
        exposureEV: Double,
        captureBiasEV: Double = 0.0,
        maxSide: Int = 720,
        padTone: Float = 0.0,
        padColor: Float = 0.0
    ) -> CGImage? {
        _ = (look, exposureEV, captureBiasEV, padTone, padColor)
        guard let rt = MetalRuntime.shared else { return nil }
        let srcW = CVPixelBufferGetWidth(buffer), srcH = CVPixelBufferGetHeight(buffer)
        let h = min(maxSide, max(srcW, srcH))
        guard h > 0 else { return nil }
        let w = max(1, Int((Double(h) * Double(min(srcW, srcH)) / Double(max(srcW, srcH))).rounded()))
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false)
        desc.usage = [.shaderWrite]
        desc.storageMode = .shared
        let encoding = VideoColorEncodingV9(pixelBuffer: buffer)
        guard let outTex = rt.device.makeTexture(descriptor: desc),
              let cb = makeNeutralViewfinderCommandBuffer(
                pixelBuffer: buffer,
                outTexture: outTex,
                encoding: encoding,
                cropFactor: Float(max(1.0, crop)),
                runtime: rt,
                forSnapshot: true
              ) else { return nil }
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else { return nil }
        return cgImageRGBA8(from: outTex)
    }

    private static func makeNeutralViewfinderCommandBuffer(
        pixelBuffer: CVPixelBuffer,
        outTexture: MTLTexture,
        encoding enc: VideoColorEncodingV9,
        cropFactor: Float,
        runtime rt: MetalRuntime,
        forSnapshot: Bool = false
    ) -> MTLCommandBuffer? {
        guard let tc = rt.textureCache else { return nil }
        let outW = outTexture.width, outH = outTexture.height
        guard outW > 0, outH > 0 else { return nil }
        rt.flushTextureCachePeriodicallyIfNeeded()

        let srcW = CVPixelBufferGetWidth(pixelBuffer), srcH = CVPixelBufferGetHeight(pixelBuffer)
        let isBiPlanar = (enc.isBiPlanarYUV == 1) && (CVPixelBufferGetPlaneCount(pixelBuffer) >= 2)

        var cvTex0: CVMetalTexture?, cvTex1: CVMetalTexture?
        rt.textureCacheLock.withLock {
            if isBiPlanar {
                let yFmt: MTLPixelFormat = (enc.bitDepth == 10) ? .r16Unorm : .r8Unorm
                let cFmt: MTLPixelFormat = (enc.bitDepth == 10) ? .rg16Unorm : .rg8Unorm
                CVMetalTextureCacheCreateTextureFromImage(
                    kCFAllocatorDefault, tc, pixelBuffer, nil, yFmt,
                    CVPixelBufferGetWidthOfPlane(pixelBuffer, 0),
                    CVPixelBufferGetHeightOfPlane(pixelBuffer, 0), 0, &cvTex0
                )
                CVMetalTextureCacheCreateTextureFromImage(
                    kCFAllocatorDefault, tc, pixelBuffer, nil, cFmt,
                    CVPixelBufferGetWidthOfPlane(pixelBuffer, 1),
                    CVPixelBufferGetHeightOfPlane(pixelBuffer, 1), 1, &cvTex1
                )
            } else {
                CVMetalTextureCacheCreateTextureFromImage(
                    kCFAllocatorDefault, tc, pixelBuffer, nil, .bgra8Unorm, srcW, srcH, 0, &cvTex0
                )
            }
        }
        guard let ct0 = cvTex0, let t0 = CVMetalTextureGetTexture(ct0) else { return nil }
        let t1 = cvTex1.flatMap { CVMetalTextureGetTexture($0) } ?? t0

        let cmdQueue = forSnapshot ? rt.snapshotQueue : rt.previewQueue
        guard let cb = cmdQueue.makeCommandBuffer(),
              let comp = cb.makeComputeCommandEncoder() else { return nil }

        let safeCrop: Float = cropFactor.isFinite ? max(1.0, cropFactor) : 1.0
        var params = NeutralViewfinderParams(
            cropFactor: safeCrop,
            displayAlpha: 1.0,
            srcW: Float(srcW),
            srcH: Float(srcH),
            outW: UInt32(outW),
            outH: UInt32(outH),
            isBiPlanarYUV: isBiPlanar ? 1 : 0,
            is10Bit: (enc.bitDepth == 10) ? 1 : 0,
            videoRange: UInt32(max(0, enc.range.rawValue)),
            videoMatrix: UInt32(max(0, enc.matrix.rawValue)),
            videoPrimaries: UInt32(max(0, enc.primaries.rawValue)),
            videoTransfer: UInt32(max(0, enc.transfer.rawValue))
        )

        comp.setComputePipelineState(rt.pNeutralViewfinder)
        comp.setTexture(t0, index: 0)
        comp.setTexture(t1, index: 1)
        comp.setTexture(outTexture, index: 2)
        comp.setBytes(&params, length: MemoryLayout<NeutralViewfinderParams>.stride, index: 0)
        comp.dispatchThreads(
            MTLSize(width: outW, height: outH, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
        )
        comp.endEncoding()

        let retain = PreviewFrameHold(buffer: pixelBuffer, lumaTex: ct0, chromaTex: cvTex1)
        cb.addCompletedHandler { _ in withExtendedLifetime(retain) {} }
        return cb
    }

    // MARK: - Instant 1600px Editor / Gallery Guide Render (Zero RAW Re-Decode on Drags!)

    static func renderGuideCGImage(
        url: URL,
        look: DefinitiveLookID,
        captureBias: Double = 0.0,
        crop: Double = 1.0,
        maxSide: Int = 1600,
        effectiveCropRatio: Double = 1.0,
        userEV: Double = 0.0,
        userWarmth: Double = 0.0,
        userContrast: Double = 0.0,
        userSaturation: Double = 1.0,
        userHighlights: Double = 0.0,
        userShadows: Double = 0.0,
        userSky: Double = 0.0,
        padTone: Float = 0.0,
        padColor: Float = 0.0,
        grainSeed: UInt32 = 1337,
        savedPlan: GradingPlanV10? = nil,
        savedV18State: V18GradingState? = nil,
        enableDetail: Bool = true,
        isSliderEdit: Bool = false,
        opticalPhysics: OpticalPhysicsConfig? = nil,
        depthTexture: MTLTexture? = nil
    ) -> (image: CGImage, plan: GradingPlanV10, v18State: V18GradingState, lutSource: String)? {
        _ = savedPlan
        let t0 = ProcessInfo.processInfo.systemUptime
        guard let rt = MetalRuntime.shared else { return nil }
        let opt = (opticalPhysics ?? .v18Bypass).clamped()
        let techCfg = TechnicalIQConfig(
            enableTechnicalNR: true,
            enableDetailRestoration: enableDetail,
            effectiveCropRatio: effectiveCropRatio,
            isEditorInteractive: isSliderEdit
        )
        guard let guide = DefinitiveTechnicalIQEngine.cachedOrDecodeLinearGuide(
            url: url, crop: crop, captureBias: captureBias, maxSide: maxSide, config: techCfg, opticalPhysics: opt,
            decodeMode: decodeMode(for: look)
        ) else { return nil }

        let isTinyPreview = (maxSide <= 256 && !enableDetail)
        let skipNeutralPrepass = look.isNeutral
            && abs(userSky) < 1e-4
            && abs(userHighlights) < 1e-4
            && abs(userShadows) < 1e-4
            && abs(padTone) < 1e-4

        let masks: V18ProxyMasks
        let v18State: V18GradingState
        if skipNeutralPrepass {
            masks = V18ProxyMasks(
                skyMask: [], skyWidth: 0, skyHeight: 0,
                personMask: [], personWidth: 0, personHeight: 0,
                depthDisparity: [], depthWidth: 0, depthHeight: 0
            )
            v18State = makeNeutralGradingState(
                padTone: padTone,
                padColor: padColor,
                userEV: userEV,
                userWarmth: userWarmth,
                userContrast: userContrast,
                userShadows: userShadows,
                userSky: userSky,
                hasDepthMap: false
            )
        } else {
            let resolvedMasks = resolveStillLinearSRGBAndMasks(
                url: url,
                crop: crop,
                captureBias: captureBias,
                proxyR20: guide.proxyRGBA32F,
                proxyW: guide.proxyWidth,
                proxyH: guide.proxyHeight,
                depthTexture: depthTexture,
                accurate: !isTinyPreview,
                allowCache: true
            )
            masks = resolvedMasks.masks
            if look.isNeutral {
                v18State = makeNeutralGradingState(
                    padTone: padTone,
                    padColor: padColor,
                    userEV: userEV,
                    userWarmth: userWarmth,
                    userContrast: userContrast,
                    userShadows: userShadows,
                    userSky: userSky,
                    hasDepthMap: masks.hasDepthDisparity
                )
            } else if let saved = savedV18State,
                      saved.matchesStillCache(
                          look: look,
                          padTone: padTone,
                          padColor: padColor,
                          hasDepthMap: masks.hasDepthDisparity,
                          userEV: userEV,
                          userWarmth: userWarmth,
                          userContrast: userContrast,
                          userSaturation: userSaturation,
                          userHighlights: userHighlights,
                          userShadows: userShadows,
                          userSky: userSky
                      ) {
                v18State = saved
            } else {
                v18State = V18SceneAnalyzer.solveFrameState(
                    linearSRGBRGBA32F: resolvedMasks.linearSRGB,
                    width: resolvedMasks.width,
                    height: resolvedMasks.height,
                    look: look,
                    masks: masks,
                    padTone: padTone,
                    padColor: padColor,
                    userEV: Float(userEV),
                    userWarmth: Float(userWarmth),
                    userContrast: Float(userContrast),
                    userSaturation: Float(userSaturation - 1.0),
                    userHighlights: Float(userHighlights),
                    userShadows: Float(userShadows),
                    userSky: Float(userSky),
                    isViewfinder: false
                )
            }
        }

        let w = guide.width, h = guide.height
        let hasSky = !skipNeutralPrepass && masks.skyWidth >= 2 && masks.skyHeight >= 2 && masks.skyMask.count >= masks.skyWidth * masks.skyHeight
        let hasPer = !skipNeutralPrepass && masks.personWidth >= 2 && masks.personHeight >= 2 && masks.personMask.count >= masks.personWidth * masks.personHeight
        let hasDepth = !skipNeutralPrepass && masks.depthWidth >= 2 && masks.depthHeight >= 2 && masks.depthDisparity.count >= masks.depthWidth * masks.depthHeight

        var stock = look.stockUniforms
        var frame = makeFrameUniforms(
            state: v18State,
            fullW: w, fullH: h,
            tileOriginX: 0, tileOriginY: 0,
            tileCropX0: 0, tileCropY0: 0,
            outW: w, outH: h,
            userSaturation: userSaturation,
            userHighlights: userHighlights,
            grainSeed: grainSeed,
            hasSkyMask: hasSky,
            hasDepthMap: hasDepth,
            hasPersonMask: hasPer,
            enableGrain: !isTinyPreview && !look.isNeutral,
            enableClarityAcutance: enableDetail && !look.isNeutral,
            isViewfinder: false
        )

        let outCG: CGImage? = rt.stillLock.withLock {
            guard let outTex = rt.acquireOutRGBA8(width: w, height: h),
                  let cb = rt.queue.makeCommandBuffer() else { return nil }

            let prepass: PrepassTextures?
            if skipNeutralPrepass {
                prepass = nil
            } else {
                guard let pp = encodeStillPrepass(
                    srcTexture: guide.texture,
                    isAlreadyProxy: false,
                    isAlreadyLinearSRGB: false,
                    frameUniforms: frame,
                    stockUniforms: stock,
                    masks: masks,
                    commandBuffer: cb,
                    runtime: rt
                ) else { return nil }
                prepass = pp
            }

            guard let enc = cb.makeComputeCommandEncoder() else { return nil }
            enc.setComputePipelineState(rt.pSystemC)
            enc.setTexture(guide.texture, index: 0)
            enc.setTexture(prepass?.globalMaps ?? rt.dummyGlobalMaps, index: 1)
            enc.setTexture(prepass?.bloomHal ?? rt.dummyTexture2D, index: 2)
            enc.setTexture(outTex, index: 3)
            enc.setBytes(&frame, length: MemoryLayout<V18FrameUniforms>.stride, index: 0)
            enc.setBytes(&stock, length: MemoryLayout<V18StockUniforms>.stride, index: 1)
            enc.dispatchThreads(
                MTLSize(width: w, height: h, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
            )
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            withExtendedLifetime(prepass) {}
            guard cb.status == .completed else { return nil }
            return cgImageRGBA8(from: outTex, width: w, height: h)
        }

        guard let cg = outCG else { return nil }
        let dt = ProcessInfo.processInfo.systemUptime - t0
        let compatPlan = makeCompatPlan(from: v18State)
        let lutTag = "v18-pure-metal:\(look.shortKey)"
        BCPERFLogger.emit(stage: isSliderEdit ? .editorSlider : .systemC, ms: dt * 1000.0, width: w, height: h)
        recordTelemetry(look: look, plan: compatPlan, v18State: v18State, lutSource: lutTag, tiles: 1, seconds: dt)
        return (cg, compatPlan, v18State, lutTag)
    }

    // MARK: - Isolated Single-Decode Batched Look Strip Tile Renderer (Zero stillLock Contention!)

    private static func readbackLinearRGBA16FToRGBA32F(
        texture src: MTLTexture,
        width w: Int,
        height h: Int,
        queue: MTLCommandQueue,
        device: MTLDevice
    ) -> [Float]? {
        guard w >= 2, h >= 2 else { return nil }
        let d = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false
        )
        d.usage = [.shaderRead]
        d.storageMode = .shared
        guard let staging = device.makeTexture(descriptor: d),
              let cb = queue.makeCommandBuffer(),
              let blit = cb.makeBlitCommandEncoder() else { return nil }
        blit.copy(
            from: src, sourceSlice: 0, sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: w, height: h, depth: 1),
            to: staging, destinationSlice: 0, destinationLevel: 0,
            destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
        )
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else { return nil }
        let count = w * h * 4
        var f16 = [UInt16](repeating: 0, count: count)
        f16.withUnsafeMutableBytes { ptr in
            staging.getBytes(
                ptr.baseAddress!,
                bytesPerRow: w * 8,
                from: MTLRegionMake2D(0, 0, w, h),
                mipmapLevel: 0
            )
        }
        var out = [Float](repeating: 0.0, count: count)
        for i in 0..<count {
            let v = Float(Float16(bitPattern: f16[i]))
            out[i] = v.isFinite ? v : 0.0
        }
        return out
    }

    static func renderLookStripTiles(
        url: URL,
        crop: CGFloat,
        captureBias: Float = 0,
        looks: [DefinitiveLookID],
        maxSide: CGFloat = 220,
        effectiveCropRatio: Float = 1.0,
        opticalPhysics: OpticalPhysicsConfig? = nil,
        depthTexture: MTLTexture? = nil,
        isCancelled: @escaping () -> Bool = { false }
    ) -> [String: CGImage] {
        _ = opticalPhysics
        guard !isCancelled(), !looks.isEmpty, let rt = MetalRuntime.shared else { return [:] }

        let techCfg = TechnicalIQConfig(
            enableTechnicalNR: true,
            enableDetailRestoration: false,
            effectiveCropRatio: Double(effectiveCropRatio),
            isEditorInteractive: true
        )
        let clampedMaxSide = max(32, Int(maxSide.rounded()))
        let wantsNeutral = looks.contains(where: { $0.isNeutral })
        let wantsNonNeutral = looks.contains(where: { !$0.isNeutral })

        let neutralDecoded = wantsNeutral
            ? DefinitiveTechnicalIQEngine.decodeLookStripLinearTexture(
                url: url,
                crop: Double(crop),
                captureBias: Double(captureBias),
                maxSide: clampedMaxSide,
                config: techCfg,
                decodeMode: .neutralDisplay
            )
            : nil
        guard !isCancelled() else { return [:] }

        let v18Decoded = wantsNonNeutral
            ? DefinitiveTechnicalIQEngine.decodeLookStripLinearTexture(
                url: url,
                crop: Double(crop),
                captureBias: Double(captureBias),
                maxSide: clampedMaxSide,
                config: techCfg,
                decodeMode: .linearV18
            )
            : nil
        guard !isCancelled() else { return [:] }

        let resolvedMasks: (linearSRGB: [Float], width: Int, height: Int, masks: V18ProxyMasks)?
        if let v18 = v18Decoded,
           let proxyR20 = readbackLinearRGBA16FToRGBA32F(
               texture: v18.texture,
               width: v18.width,
               height: v18.height,
               queue: rt.stripQueue,
               device: rt.device
           ) {
            resolvedMasks = resolveStillLinearSRGBAndMasks(
                url: url,
                crop: Double(crop),
                captureBias: Double(captureBias),
                proxyR20: proxyR20,
                proxyW: v18.width,
                proxyH: v18.height,
                depthTexture: depthTexture,
                accurate: false,
                allowCache: true
            )
        } else {
            resolvedMasks = nil
        }
        guard !isCancelled() else { return [:] }

        let sharedMasks = resolvedMasks?.masks
        let sharedHasSky = (sharedMasks.map { $0.skyWidth >= 2 && $0.skyHeight >= 2 && $0.skyMask.count >= $0.skyWidth * $0.skyHeight }) ?? false
        let sharedHasPer = (sharedMasks.map { $0.personWidth >= 2 && $0.personHeight >= 2 && $0.personMask.count >= $0.personWidth * $0.personHeight }) ?? false
        let sharedHasDepth = (sharedMasks.map { $0.depthWidth >= 2 && $0.depthHeight >= 2 && $0.depthDisparity.count >= $0.depthWidth * $0.depthHeight }) ?? false

        // Dedicated local exact-size .rgba8Unorm .shared output texture(s) per call (ZERO stillLock / outRGBA8Tex contention!)
        var localOutTex: MTLTexture? = nil
        func ensureLocalOutTexture(width w: Int, height h: Int) -> MTLTexture? {
            if let existing = localOutTex, existing.width == w, existing.height == h {
                return existing
            }
            let d = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false
            )
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .shared
            localOutTex = rt.device.makeTexture(descriptor: d)
            return localOutTex
        }

        var results: [String: CGImage] = [:]
        results.reserveCapacity(looks.count)

        for look in looks {
            if isCancelled() { break }

            let srcDecoded = look.isNeutral ? neutralDecoded : v18Decoded
            guard let src = srcDecoded else { continue }
            let w = src.width, h = src.height

            let v18State: V18GradingState
            if look.isNeutral {
                v18State = makeNeutralGradingState(
                    padTone: 0.0,
                    padColor: 0.0,
                    userEV: 0.0,
                    userWarmth: 0.0,
                    userContrast: 0.0,
                    userShadows: 0.0,
                    userSky: 0.0,
                    hasDepthMap: false
                )
            } else if let resolved = resolvedMasks {
                v18State = V18SceneAnalyzer.solveFrameState(
                    linearSRGBRGBA32F: resolved.linearSRGB,
                    width: resolved.width,
                    height: resolved.height,
                    look: look,
                    masks: resolved.masks,
                    padTone: 0.0,
                    padColor: 0.0,
                    userEV: 0.0,
                    userWarmth: 0.0,
                    userContrast: 0.0,
                    userSaturation: 0.0,
                    userHighlights: 0.0,
                    userShadows: 0.0,
                    userSky: 0.0,
                    isViewfinder: false
                )
            } else {
                continue
            }

            if isCancelled() { break }

            var stock = look.stockUniforms
            var frame = makeFrameUniforms(
                state: v18State,
                fullW: w, fullH: h,
                tileOriginX: 0, tileOriginY: 0,
                tileCropX0: 0, tileCropY0: 0,
                outW: w, outH: h,
                userSaturation: 1.0,
                userHighlights: 0.0,
                grainSeed: 1337,
                hasSkyMask: !look.isNeutral && sharedHasSky,
                hasDepthMap: !look.isNeutral && sharedHasDepth,
                hasPersonMask: !look.isNeutral && sharedHasPer,
                enableGrain: false,
                enableClarityAcutance: false,
                isViewfinder: false
            )

            let cg: CGImage? = autoreleasepool {
                guard let outTex = ensureLocalOutTexture(width: w, height: h),
                      let cb = rt.stripQueue.makeCommandBuffer() else { return nil }

                let prepass: PrepassTextures?
                if look.isNeutral {
                    prepass = nil
                } else if let masks = sharedMasks {
                    guard let pp = encodeStillPrepass(
                        srcTexture: src.texture,
                        isAlreadyProxy: false,
                        isAlreadyLinearSRGB: false,
                        frameUniforms: frame,
                        stockUniforms: stock,
                        masks: masks,
                        commandBuffer: cb,
                        runtime: rt
                    ) else { return nil }
                    prepass = pp
                } else {
                    return nil
                }

                guard let enc = cb.makeComputeCommandEncoder() else { return nil }
                enc.setComputePipelineState(rt.pSystemC)
                enc.setTexture(src.texture, index: 0)
                enc.setTexture(prepass?.globalMaps ?? rt.dummyGlobalMaps, index: 1)
                enc.setTexture(prepass?.bloomHal ?? rt.dummyTexture2D, index: 2)
                enc.setTexture(outTex, index: 3)
                enc.setBytes(&frame, length: MemoryLayout<V18FrameUniforms>.stride, index: 0)
                enc.setBytes(&stock, length: MemoryLayout<V18StockUniforms>.stride, index: 1)
                enc.dispatchThreads(
                    MTLSize(width: w, height: h, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
                )
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                withExtendedLifetime(prepass) {}
                guard cb.status == .completed else { return nil }
                return cgImageRGBA8(from: outTex, width: w, height: h)
            }

            if let cg {
                results[look.rawValue] = cg
            }
        }

        return results
    }

    // MARK: - Tile-Local 1:1 Zoom Detail Render (Zero Full-48MP Decode!)

    static func renderDetailTile(
        url: URL,
        look: DefinitiveLookID,
        captureBias: Double = 0.0,
        crop: Double = 1.0,
        effectiveCropRatio: Double = 1.0,
        rectCI: CGRect,
        scale: CGFloat,
        userEV: Double = 0.0,
        userWarmth: Double = 0.0,
        userContrast: Double = 0.0,
        userSaturation: Double = 1.0,
        userHighlights: Double = 0.0,
        userShadows: Double = 0.0,
        userSky: Double = 0.0,
        padTone: Float = 0.0,
        padColor: Float = 0.0,
        grainSeed: UInt32 = 1337,
        savedPlan: GradingPlanV10? = nil,
        savedV18State: V18GradingState? = nil,
        opticalPhysics: OpticalPhysicsConfig? = nil,
        depthTexture: MTLTexture? = nil
    ) -> CGImage? {
        _ = savedPlan
        let t0 = ProcessInfo.processInfo.systemUptime
        guard let rt = MetalRuntime.shared else { return nil }
        let opt = (opticalPhysics ?? .v18Bypass).clamped()
        let techCfg = TechnicalIQConfig(
            enableTechnicalNR: true,
            enableDetailRestoration: true,
            effectiveCropRatio: effectiveCropRatio
        )

        let mode = decodeMode(for: look)
        var outW = 0, outH = 0
        let tileCG: CGImage? = autoreleasepool {
            guard let dec = DefinitiveTechnicalIQEngine.makeCleanDecoder(
                    url: url, captureBias: captureBias, scaleFactor: 1.0, config: techCfg, decodeMode: mode
                  ),
                  let rawImg = DefinitiveTechnicalIQEngine.croppedRawImage(from: dec.filter, crop: crop) else {
                return nil
            }
            let fullExt = rawImg.extent.integral
            let fullW = Int(fullExt.width), fullH = Int(fullExt.height)
            let region = rectCI.intersection(fullExt).integral
            guard !region.isEmpty, fullW >= 8, fullH >= 8 else { return nil }

            let skipNeutralPrepass = look.isNeutral
                && abs(userSky) < 1e-4
                && abs(userHighlights) < 1e-4
                && abs(userShadows) < 1e-4
                && abs(padTone) < 1e-4

            let masks: V18ProxyMasks
            let v18State: V18GradingState
            let proxyTex: MTLTexture?
            if skipNeutralPrepass {
                masks = V18ProxyMasks(
                    skyMask: [], skyWidth: 0, skyHeight: 0,
                    personMask: [], personWidth: 0, personHeight: 0,
                    depthDisparity: [], depthWidth: 0, depthHeight: 0
                )
                v18State = makeNeutralGradingState(
                    padTone: padTone,
                    padColor: padColor,
                    userEV: userEV,
                    userWarmth: userWarmth,
                    userContrast: userContrast,
                    userShadows: userShadows,
                    userSky: userSky,
                    hasDepthMap: false
                )
                proxyTex = nil
            } else {
                guard let proxy = DefinitiveTechnicalIQEngine.decodeLinearProxy(
                    url: url, crop: crop, captureBias: captureBias, maxSide: 512, config: techCfg, decodeMode: mode
                ) else { return nil }

                let resolved = resolveStillLinearSRGBAndMasks(
                    url: url, crop: crop, captureBias: captureBias,
                    proxyR20: proxy.rgba32f, proxyW: proxy.width, proxyH: proxy.height,
                    depthTexture: depthTexture, accurate: true, allowCache: true
                )
                masks = resolved.masks
                if look.isNeutral {
                    v18State = makeNeutralGradingState(
                        padTone: padTone,
                        padColor: padColor,
                        userEV: userEV,
                        userWarmth: userWarmth,
                        userContrast: userContrast,
                        userShadows: userShadows,
                        userSky: userSky,
                        hasDepthMap: masks.hasDepthDisparity
                    )
                } else if let saved = savedV18State,
                          saved.matchesStillCache(
                              look: look,
                              padTone: padTone,
                              padColor: padColor,
                              hasDepthMap: masks.hasDepthDisparity,
                              userEV: userEV,
                              userWarmth: userWarmth,
                              userContrast: userContrast,
                              userSaturation: userSaturation,
                              userHighlights: userHighlights,
                              userShadows: userShadows,
                              userSky: userSky
                          ) {
                    v18State = saved
                } else {
                    v18State = V18SceneAnalyzer.solveFrameState(
                        linearSRGBRGBA32F: resolved.linearSRGB,
                        width: resolved.width,
                        height: resolved.height,
                        look: look,
                        masks: masks,
                        padTone: padTone,
                        padColor: padColor,
                        userEV: Float(userEV),
                        userWarmth: Float(userWarmth),
                        userContrast: Float(userContrast),
                        userSaturation: Float(userSaturation - 1.0),
                        userHighlights: Float(userHighlights),
                        userShadows: Float(userShadows),
                        userSky: Float(userSky),
                        isViewfinder: false
                    )
                }
                guard let uploadedProxy = uploadLinearProxyRGBA16F(
                    fromRGBA32F: resolved.linearSRGB, width: resolved.width, height: resolved.height, device: rt.device
                ) else { return nil }
                proxyTex = uploadedProxy
            }

            let hasSky = !skipNeutralPrepass && masks.skyWidth >= 2 && masks.skyHeight >= 2 && masks.skyMask.count >= masks.skyWidth * masks.skyHeight
            let hasPer = !skipNeutralPrepass && masks.personWidth >= 2 && masks.personHeight >= 2 && masks.personMask.count >= masks.personWidth * masks.personHeight
            let hasDepth = !skipNeutralPrepass && masks.depthWidth >= 2 && masks.depthHeight >= 2 && masks.depthDisparity.count >= masks.depthWidth * masks.depthHeight

            let tx = Int((region.minX - fullExt.minX).rounded())
            let ty = Int((fullExt.maxY - region.maxY).rounded())
            outW = Int(region.width)
            outH = Int(region.height)
            let sysBOverlap = DefinitiveTechnicalIQEngine.requiredTileOverlap(
                fullWidth: fullW, fullHeight: fullH, isProRAW: dec.meta.isProRAW, config: techCfg, opticalPhysics: opt
            )
            // ALWAYS >= 16px overlap so 3x3 Local Laplacian fine kernel has zero tile seams even on System B bypass!
            let pad = max(sysBOverlap, 16)
            let x0 = max(0, tx - pad), y0 = max(0, ty - pad)
            let x1 = min(fullW, tx + outW + pad), y1 = min(fullH, ty + outH + pad)
            let tw = x1 - x0, th = y1 - y0
            let paddedCI = CGRect(
                x: fullExt.minX + CGFloat(x0),
                y: fullExt.minY + CGFloat(fullH - y1),
                width: CGFloat(tw),
                height: CGFloat(th)
            )

            var stock = look.stockUniforms
            var frame = makeFrameUniforms(
                state: v18State,
                fullW: fullW, fullH: fullH,
                tileOriginX: tx, tileOriginY: ty,
                tileCropX0: tx - x0, tileCropY0: ty - y0,
                outW: outW, outH: outH,
                userSaturation: userSaturation,
                userHighlights: userHighlights,
                grainSeed: grainSeed,
                hasSkyMask: hasSky,
                hasDepthMap: hasDepth,
                hasPersonMask: hasPer,
                enableGrain: !look.isNeutral,
                enableClarityAcutance: !look.isNeutral,
                isViewfinder: false
            )

            return rt.stillLock.withLock {
                guard let linTex = rt.acquireLinearTile(width: tw, height: th),
                      let outTex = rt.acquireOutRGBA8(width: outW, height: outH),
                      let cb = rt.queue.makeCommandBuffer() else { return nil }

                let prepass: PrepassTextures?
                if skipNeutralPrepass {
                    prepass = nil
                } else {
                    guard let pTex = proxyTex,
                          let pp = encodeStillPrepass(
                            srcTexture: pTex,
                            isAlreadyProxy: true,
                            isAlreadyLinearSRGB: true,
                            frameUniforms: frame,
                            stockUniforms: stock,
                            masks: masks,
                            commandBuffer: cb,
                            runtime: rt
                          ) else { return nil }
                    prepass = pp
                }

                guard DefinitiveTechnicalIQEngine.encodeTechnicalTile(
                    from: rawImg, tileRectCI: paddedCI, tileSize: (tw, th), fullSize: (fullW, fullH),
                    meta: dec.meta, config: techCfg, opticalPhysics: opt, into: linTex, commandBuffer: cb
                ) else { return nil }

                guard let enc = cb.makeComputeCommandEncoder() else { return nil }
                enc.setComputePipelineState(rt.pSystemC)
                enc.setTexture(linTex, index: 0)
                enc.setTexture(prepass?.globalMaps ?? rt.dummyGlobalMaps, index: 1)
                enc.setTexture(prepass?.bloomHal ?? rt.dummyTexture2D, index: 2)
                enc.setTexture(outTex, index: 3)
                enc.setBytes(&frame, length: MemoryLayout<V18FrameUniforms>.stride, index: 0)
                enc.setBytes(&stock, length: MemoryLayout<V18StockUniforms>.stride, index: 1)
                enc.dispatchThreads(
                    MTLSize(width: outW, height: outH, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
                )
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                withExtendedLifetime(prepass) {}
                guard cb.status == .completed else { return nil }
                return cgImageRGBA8(from: outTex, width: outW, height: outH)
            }
        }

        guard let cg = tileCG else { return nil }
        let finalCG: CGImage?
        if scale < 0.995 {
            let scaled = CIImage(cgImage: cg)
                .applyingFilter("CILanczosScaleTransform", parameters: ["inputScale": max(0.05, min(1.0, scale))])
            finalCG = rt.ciExportHEIF10.createCGImage(scaled, from: scaled.extent.integral, format: .RGBA8, colorSpace: outputDisplayP3)
        } else {
            finalCG = cg
        }
        let ms = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0
        BCPERFLogger.emit(stage: .galleryDetail, ms: ms, width: outW, height: outH)
        return finalCG
    }

    // MARK: - True 10-Bit Display P3 HEIF Export (Strict Two-Phase Memory Hygiene)

    /// Pure-CPU `CIImageProvider` backed by RAM (<=16MP) or strip-written POSIX temp file (>16MP).
    /// Performs ZERO Metal / CIContext / CIRAWFilter calls inside `provideImageData`.
    private final class HEIF10TileProvider: NSObject {
        let fullW: Int
        let fullH: Int
        let fullRowBytes: Int
        let ramData: Data?
        let fileDescriptor: Int32

        init(fullW: Int, fullH: Int, ramData: Data?, fileDescriptor: Int32) {
            self.fullW = fullW
            self.fullH = fullH
            self.fullRowBytes = fullW * 8
            self.ramData = ramData
            self.fileDescriptor = fileDescriptor
        }

        override func provideImageData(
            _ data: UnsafeMutableRawPointer,
            bytesPerRow rowBytes: Int,
            origin x: Int,
            _ y: Int,
            size width: Int,
            _ height: Int,
            userInfo: Any?
        ) {
            guard width > 0, height > 0 else { return }
            let copyW = max(0, min(width, fullW - x))
            let copyH = max(0, min(height, fullH - y))
            let copyBytes = copyW * 8

            if copyW < width || copyH < height {
                memset(data, 0, height * rowBytes)
            }
            guard copyBytes > 0, copyH > 0, x >= 0, y >= 0 else { return }

            if let ramData {
                ramData.withUnsafeBytes { srcBuf in
                    guard let srcBase = srcBuf.baseAddress else { return }
                    for row in 0..<copyH {
                        let srcOff = (y + row) * fullRowBytes + x * 8
                        memcpy(data.advanced(by: row * rowBytes), srcBase.advanced(by: srcOff), copyBytes)
                    }
                }
            } else if fileDescriptor >= 0 {
                for row in 0..<copyH {
                    let dstRow = data.advanced(by: row * rowBytes)
                    var remaining = copyBytes
                    var done = 0
                    let baseOff = off_t((y + row) * fullRowBytes + x * 8)
                    while remaining > 0 {
                        let n = pread(fileDescriptor, dstRow.advanced(by: done), remaining, baseOff + off_t(done))
                        if n <= 0 { break }
                        done += n
                        remaining -= n
                    }
                }
            }
        }
    }

    private static func writeAllPWrite(fd: Int32, buffer: UnsafeRawPointer, count: Int, offset: off_t) -> Bool {
        var remaining = count
        var done = 0
        while remaining > 0 {
            let n = pwrite(fd, buffer.advanced(by: done), remaining, offset + off_t(done))
            if n <= 0 { return false }
            done += n
            remaining -= n
        }
        return true
    }

    static func writeTiledHEIF10(
        url: URL,
        to destination: URL,
        look: DefinitiveLookID,
        captureBias: Double = 0.0,
        crop: Double = 1.0,
        effectiveCropRatio: Double = 1.0,
        userEV: Double = 0.0,
        userWarmth: Double = 0.0,
        userContrast: Double = 0.0,
        userSaturation: Double = 1.0,
        userHighlights: Double = 0.0,
        userShadows: Double = 0.0,
        userSky: Double = 0.0,
        padTone: Float = 0.0,
        padColor: Float = 0.0,
        grainSeed: UInt32 = 1337,
        savedPlan: GradingPlanV10? = nil,
        savedV18State: V18GradingState? = nil,
        metadata: [String: Any] = [:],
        quality: CGFloat = 0.94,
        opticalPhysics: OpticalPhysicsConfig? = nil,
        depthTexture: MTLTexture? = nil
    ) -> Bool {
        _ = savedPlan
        let t0 = ProcessInfo.processInfo.systemUptime
        guard let rt = MetalRuntime.shared else { return false }
        let opt = (opticalPhysics ?? .v18Bypass).clamped()
        let techCfg = TechnicalIQConfig(
            enableTechnicalNR: true,
            enableDetailRestoration: true,
            effectiveCropRatio: effectiveCropRatio
        )

        // Pure-CPU backing outputs populated during Phase 1 and consumed by Phase 2.
        var fullW = 0, fullH = 0
        var tilesRendered = 0
        var finalState = V18GradingState.neutral(for: look, padTone: padTone, padColor: padColor)
        var ramBacking: Data? = nil
        var tempURL: URL? = nil
        var fd: Int32 = -1

        defer {
            if fd >= 0 { close(fd) }
            if let tempURL { try? FileManager.default.removeItem(at: tempURL) }
            rt.purgeTilePool()
            DefinitiveTechnicalIQEngine.purgeMemory()
        }

        // =====================================================================
        // PHASE 1 (Strictly Scoped): CIRAWFilter, rawImg, proxy, masks,
        // v18GlobalMapsTex, v18BloomHalTex, and all GPU tile resources live
        // EXCLUSIVELY inside this autoreleasepool and are completely released
        // before Phase 2 HEIF10 encoding allocates Apple's HEVC buffers!
        // =====================================================================
        let mode = decodeMode(for: look)
        let phase1OK: Bool = autoreleasepool {
            var dec: (filter: CIRAWFilter, meta: TechnicalDecodeMetadata)? = DefinitiveTechnicalIQEngine.makeCleanDecoder(
                url: url, captureBias: captureBias, scaleFactor: 1.0, config: techCfg, decodeMode: mode
            )
            var rawImg: CIImage? = dec.flatMap { DefinitiveTechnicalIQEngine.croppedRawImage(from: $0.filter, crop: crop) }
            guard let activeDec = dec, let activeRawImg = rawImg else { return false }

            let fullExt = activeRawImg.extent.integral
            fullW = Int(fullExt.width)
            fullH = Int(fullExt.height)
            guard fullW >= 8, fullH >= 8 else { return false }

            // Phase 1a: Decode 512px proxy -> masks -> solveFrameState -> 1/8-res GPU pre-pass
            // (Skipped completely for Neutral when local sliders are zero for instant export!)
            let skipNeutralPrepass = look.isNeutral
                && abs(userSky) < 1e-4
                && abs(userHighlights) < 1e-4
                && abs(userShadows) < 1e-4
                && abs(padTone) < 1e-4

            let v18State: V18GradingState
            var stock = look.stockUniforms
            let baseFrame: V18FrameUniforms
            var v18GlobalMapsTex: MTLTexture? = nil
            var v18BloomHalTex: MTLTexture? = nil

            if skipNeutralPrepass {
                v18State = makeNeutralGradingState(
                    padTone: padTone,
                    padColor: padColor,
                    userEV: userEV,
                    userWarmth: userWarmth,
                    userContrast: userContrast,
                    userShadows: userShadows,
                    userSky: userSky,
                    hasDepthMap: false
                )
                finalState = v18State
                baseFrame = makeFrameUniforms(
                    state: v18State,
                    fullW: fullW, fullH: fullH,
                    tileOriginX: 0, tileOriginY: 0,
                    tileCropX0: 0, tileCropY0: 0,
                    outW: fullW, outH: fullH,
                    userSaturation: userSaturation,
                    userHighlights: userHighlights,
                    grainSeed: grainSeed,
                    hasSkyMask: false,
                    hasDepthMap: false,
                    hasPersonMask: false,
                    enableGrain: false,
                    enableClarityAcutance: false,
                    isViewfinder: false
                )
                v18GlobalMapsTex = rt.dummyGlobalMaps
                v18BloomHalTex = rt.dummyTexture2D
            } else {
                var decodedProxy = DefinitiveTechnicalIQEngine.decodeLinearProxy(
                    url: url, crop: crop, captureBias: captureBias, maxSide: 512, config: techCfg, decodeMode: mode
                )
                guard let proxy = decodedProxy else { return false }
                let resolved = resolveStillLinearSRGBAndMasks(
                    url: url, crop: crop, captureBias: captureBias,
                    proxyR20: proxy.rgba32f, proxyW: proxy.width, proxyH: proxy.height,
                    depthTexture: depthTexture, accurate: true, allowCache: false
                )
                decodedProxy = nil

                if look.isNeutral {
                    v18State = makeNeutralGradingState(
                        padTone: padTone,
                        padColor: padColor,
                        userEV: userEV,
                        userWarmth: userWarmth,
                        userContrast: userContrast,
                        userShadows: userShadows,
                        userSky: userSky,
                        hasDepthMap: resolved.masks.hasDepthDisparity
                    )
                } else if let saved = savedV18State,
                          saved.matchesStillCache(
                              look: look,
                              padTone: padTone,
                              padColor: padColor,
                              hasDepthMap: resolved.masks.hasDepthDisparity,
                              userEV: userEV,
                              userWarmth: userWarmth,
                              userContrast: userContrast,
                              userSaturation: userSaturation,
                              userHighlights: userHighlights,
                              userShadows: userShadows,
                              userSky: userSky
                          ) {
                    v18State = saved
                } else {
                    v18State = V18SceneAnalyzer.solveFrameState(
                        linearSRGBRGBA32F: resolved.linearSRGB,
                        width: resolved.width,
                        height: resolved.height,
                        look: look,
                        masks: resolved.masks,
                        padTone: padTone,
                        padColor: padColor,
                        userEV: Float(userEV),
                        userWarmth: Float(userWarmth),
                        userContrast: Float(userContrast),
                        userSaturation: Float(userSaturation - 1.0),
                        userHighlights: Float(userHighlights),
                        userShadows: Float(userShadows),
                        userSky: Float(userSky),
                        isViewfinder: false
                    )
                }
                finalState = v18State

                let masks = resolved.masks
                let hasSky = masks.skyWidth >= 2 && masks.skyHeight >= 2 && masks.skyMask.count >= masks.skyWidth * masks.skyHeight
                let hasPer = masks.personWidth >= 2 && masks.personHeight >= 2 && masks.personMask.count >= masks.personWidth * masks.personHeight
                let hasDepth = masks.depthWidth >= 2 && masks.depthHeight >= 2 && masks.depthDisparity.count >= masks.depthWidth * masks.depthHeight

                baseFrame = makeFrameUniforms(
                    state: v18State,
                    fullW: fullW, fullH: fullH,
                    tileOriginX: 0, tileOriginY: 0,
                    tileCropX0: 0, tileCropY0: 0,
                    outW: fullW, outH: fullH,
                    userSaturation: userSaturation,
                    userHighlights: userHighlights,
                    grainSeed: grainSeed,
                    hasSkyMask: hasSky,
                    hasDepthMap: hasDepth,
                    hasPersonMask: hasPer,
                    enableGrain: !look.isNeutral,
                    enableClarityAcutance: !look.isNeutral,
                    isViewfinder: false
                )

                let prepassOK: Bool = rt.stillLock.withLock {
                    autoreleasepool {
                        guard let proxyTex = uploadLinearProxyRGBA16F(
                                fromRGBA32F: resolved.linearSRGB, width: resolved.width, height: resolved.height, device: rt.device
                              ),
                              let cb = rt.queue.makeCommandBuffer(),
                              let pre = encodeStillPrepass(
                                srcTexture: proxyTex,
                                isAlreadyProxy: true,
                                isAlreadyLinearSRGB: true,
                                frameUniforms: baseFrame,
                                stockUniforms: stock,
                                masks: masks,
                                commandBuffer: cb,
                                runtime: rt
                              ) else { return false }
                        cb.commit()
                        cb.waitUntilCompleted()
                        withExtendedLifetime(pre.scratchRetain) {}
                        guard cb.status == .completed else { return false }
                        v18GlobalMapsTex = pre.globalMaps
                        v18BloomHalTex = pre.bloomHal
                        return true
                    }
                }
                guard prepassOK else { return false }
            }
            guard let globalMapsTex = v18GlobalMapsTex, let bloomHalTex = v18BloomHalTex else {
                return false
            }

            // Allocate backing store (<=16MP RAM; >16MP strip-streamed POSIX temp file)
            let ts = 1024
            let fullRowBytes = fullW * 8
            let useDiskBacking = (fullW * fullH) > 16_000_000
            if useDiskBacking {
                let tmp = FileManager.default.temporaryDirectory
                    .appendingPathComponent("bettercam-v18-heif10-\(UUID().uuidString).rgba16")
                fd = open(tmp.path, O_RDWR | O_CREAT | O_TRUNC, S_IRUSR | S_IWUSR)
                guard fd >= 0 else {
                    log.error("HEIF10 temp backing open failed")
                    return false
                }
                tempURL = tmp
            } else {
                ramBacking = Data(count: fullH * fullRowBytes)
            }

            // Phase 1b: Render 1024x1024 tiles with pad = max(sysBOverlap, 16)
            let sysBOverlap = DefinitiveTechnicalIQEngine.requiredTileOverlap(
                fullWidth: fullW, fullHeight: fullH, isProRAW: activeDec.meta.isProRAW, config: techCfg, opticalPhysics: opt
            )
            let pad = max(sysBOverlap, 16)
            var reusableTileTmp = [UInt8](repeating: 0, count: ts * ts * 8)
            var stripBuf = useDiskBacking ? [UInt8](repeating: 0, count: fullRowBytes * min(ts, fullH)) : []

            var ty = 0
            while ty < fullH {
                let outH = min(ts, fullH - ty)
                var tx = 0
                while tx < fullW {
                    let outW = min(ts, fullW - tx)
                    let x0 = max(0, tx - pad), y0 = max(0, ty - pad)
                    let x1 = min(fullW, tx + outW + pad), y1 = min(fullH, ty + outH + pad)
                    let tw = x1 - x0, th = y1 - y0
                    let ciRect = CGRect(
                        x: fullExt.minX + CGFloat(x0),
                        y: fullExt.minY + CGFloat(fullH - y1),
                        width: CGFloat(tw),
                        height: CGFloat(th)
                    )

                    let tileOK: Bool = rt.stillLock.withLock {
                        autoreleasepool {
                            guard let linTex = rt.acquireLinearTile(width: tw, height: th),
                                  let outTex = rt.acquireOutRGBA16(width: outW, height: outH),
                                  let cb = rt.queue.makeCommandBuffer() else { return false }
                            guard DefinitiveTechnicalIQEngine.encodeTechnicalTile(
                                from: activeRawImg, tileRectCI: ciRect, tileSize: (tw, th), fullSize: (fullW, fullH),
                                meta: activeDec.meta, config: techCfg, opticalPhysics: opt, into: linTex, commandBuffer: cb
                            ) else { return false }

                            var tileFrame = baseFrame
                            tileFrame.tileGeom = SIMD4<UInt32>(UInt32(fullW), UInt32(fullH), UInt32(tx), UInt32(ty))
                            tileFrame.tileCrop = SIMD4<UInt32>(UInt32(tx - x0), UInt32(ty - y0), UInt32(outW), UInt32(outH))

                            guard let enc = cb.makeComputeCommandEncoder() else { return false }
                            enc.setComputePipelineState(rt.pSystemC)
                            enc.setTexture(linTex, index: 0)
                            enc.setTexture(globalMapsTex, index: 1)
                            enc.setTexture(bloomHalTex, index: 2)
                            enc.setTexture(outTex, index: 3)
                            enc.setBytes(&tileFrame, length: MemoryLayout<V18FrameUniforms>.stride, index: 0)
                            enc.setBytes(&stock, length: MemoryLayout<V18StockUniforms>.stride, index: 1)
                            enc.dispatchThreads(
                                MTLSize(width: outW, height: outH, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
                            )
                            enc.endEncoding()
                            cb.commit()
                            cb.waitUntilCompleted()
                            guard cb.status == .completed else { return false }

                            let tileRowBytes = outW * 8
                            reusableTileTmp.withUnsafeMutableBytes { tmpPtr in
                                outTex.getBytes(
                                    tmpPtr.baseAddress!,
                                    bytesPerRow: tileRowBytes,
                                    from: MTLRegionMake2D(0, 0, outW, outH),
                                    mipmapLevel: 0
                                )
                                if useDiskBacking {
                                    stripBuf.withUnsafeMutableBytes { stripPtr in
                                        for row in 0..<outH {
                                            memcpy(
                                                stripPtr.baseAddress!.advanced(by: row * fullRowBytes + tx * 8),
                                                tmpPtr.baseAddress!.advanced(by: row * tileRowBytes),
                                                tileRowBytes
                                            )
                                        }
                                    }
                                } else {
                                    ramBacking?.withUnsafeMutableBytes { dstPtr in
                                        for row in 0..<outH {
                                            memcpy(
                                                dstPtr.baseAddress!.advanced(by: (ty + row) * fullRowBytes + tx * 8),
                                                tmpPtr.baseAddress!.advanced(by: row * tileRowBytes),
                                                tileRowBytes
                                            )
                                        }
                                    }
                                }
                            }
                            return true
                        }
                    }
                    guard tileOK else { return false }
                    tilesRendered += 1
                    tx += ts
                }

                if useDiskBacking {
                    let stripBytes = outH * fullRowBytes
                    let stripOffset = off_t(ty) * off_t(fullRowBytes)
                    let wrote = stripBuf.withUnsafeBytes { ptr in
                        writeAllPWrite(fd: fd, buffer: ptr.baseAddress!, count: stripBytes, offset: stripOffset)
                    }
                    guard wrote else { return false }
                }
                ty += ts
            }

            // Explicit Phase 1 resource teardown inside autoreleasepool before returning
            v18GlobalMapsTex = nil
            v18BloomHalTex = nil
            rawImg = nil
            dec = nil
            return true
        }
        guard phase1OK else { return false }

        // Purge ALL System B & System C GPU tile pools + cached guides BEFORE Phase 2 HEIF10 encoder runs!
        rt.purgeTilePool()
        DefinitiveTechnicalIQEngine.purgeMemory()

        // =====================================================================
        // PHASE 2 (Pure CPU Tile Provider -> .RGBAh CIContext -> 10-bit P3 HEIF)
        // ZERO CIRAWFilter, ZERO Metal compute, ZERO System B/C textures live!
        // =====================================================================
        let provider = HEIF10TileProvider(fullW: fullW, fullH: fullH, ramData: ramBacking, fileDescriptor: fd)
        let streamed = CIImage(
            imageProvider: provider,
            size: fullW,
            fullH,
            format: .RGBA16,
            colorSpace: outputDisplayP3,
            options: [.providerTileSize: 1024]
        )
        let compatPlan = makeCompatPlan(from: finalState)
        let lutTag = "v18-pure-metal:\(look.shortKey)"
        let meta = enrichedMetadata(metadata, look: look, state: finalState, lutTag: lutTag)
        let tagged = streamed.settingProperties(meta)

        do {
            try rt.ciExportHEIF10.writeHEIF10Representation(
                of: tagged,
                to: destination,
                colorSpace: outputDisplayP3,
                options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): quality]
            )
            let dt = ProcessInfo.processInfo.systemUptime - t0
            BCPERFLogger.emit(stage: .exportHEIF10, ms: dt * 1000.0, width: fullW, height: fullH)
            recordTelemetry(look: look, plan: compatPlan, v18State: finalState, lutSource: lutTag, tiles: tilesRendered, seconds: dt)
            return true
        } catch {
            log.error("HEIF10 export failed: \(error.localizedDescription, privacy: .public)")
            return false
        }
    }

    // MARK: - Strip-Streamed Display P3 JPEG Export (Strict Two-Phase Memory Hygiene)

    static func writeTiledJPEG(
        url: URL,
        to destination: URL,
        look: DefinitiveLookID,
        captureBias: Double = 0.0,
        crop: Double = 1.0,
        effectiveCropRatio: Double = 1.0,
        userEV: Double = 0.0,
        userWarmth: Double = 0.0,
        userContrast: Double = 0.0,
        userSaturation: Double = 1.0,
        userHighlights: Double = 0.0,
        userShadows: Double = 0.0,
        userSky: Double = 0.0,
        padTone: Float = 0.0,
        padColor: Float = 0.0,
        grainSeed: UInt32 = 1337,
        savedPlan: GradingPlanV10? = nil,
        savedV18State: V18GradingState? = nil,
        metadata: [String: Any] = [:],
        quality: CGFloat = 0.95,
        tileSize: Int = 1024,
        opticalPhysics: OpticalPhysicsConfig? = nil,
        depthTexture: MTLTexture? = nil
    ) -> Bool {
        _ = savedPlan
        let t0 = ProcessInfo.processInfo.systemUptime
        guard let rt = MetalRuntime.shared else { return false }
        let opt = (opticalPhysics ?? .v18Bypass).clamped()
        let techCfg = TechnicalIQConfig(
            enableTechnicalNR: true,
            enableDetailRestoration: true,
            effectiveCropRatio: effectiveCropRatio
        )

        var fullW = 0, fullH = 0
        var rowBytes = 0
        var tilesRendered = 0
        var finalState = V18GradingState.neutral(for: look, padTone: padTone, padColor: padColor)
        var outBytes = Data()

        defer {
            rt.purgeTilePool()
            DefinitiveTechnicalIQEngine.purgeMemory()
        }

        // Phase 1 (Strictly Scoped): CIRAWFilter, rawImg, proxy, masks, v18GlobalMapsTex, v18BloomHalTex
        let mode = decodeMode(for: look)
        let phase1OK: Bool = autoreleasepool {
            var dec: (filter: CIRAWFilter, meta: TechnicalDecodeMetadata)? = DefinitiveTechnicalIQEngine.makeCleanDecoder(
                url: url, captureBias: captureBias, scaleFactor: 1.0, config: techCfg, decodeMode: mode
            )
            var rawImg: CIImage? = dec.flatMap { DefinitiveTechnicalIQEngine.croppedRawImage(from: $0.filter, crop: crop) }
            guard let activeDec = dec, let activeRawImg = rawImg else { return false }

            let fullExt = activeRawImg.extent.integral
            fullW = Int(fullExt.width)
            fullH = Int(fullExt.height)
            guard fullW >= 8, fullH >= 8 else { return false }
            rowBytes = fullW * 4

            let skipNeutralPrepass = look.isNeutral
                && abs(userSky) < 1e-4
                && abs(userHighlights) < 1e-4
                && abs(userShadows) < 1e-4
                && abs(padTone) < 1e-4

            let v18State: V18GradingState
            var stock = look.stockUniforms
            let baseFrame: V18FrameUniforms
            var v18GlobalMapsTex: MTLTexture? = nil
            var v18BloomHalTex: MTLTexture? = nil

            if skipNeutralPrepass {
                v18State = makeNeutralGradingState(
                    padTone: padTone,
                    padColor: padColor,
                    userEV: userEV,
                    userWarmth: userWarmth,
                    userContrast: userContrast,
                    userShadows: userShadows,
                    userSky: userSky,
                    hasDepthMap: false
                )
                finalState = v18State
                baseFrame = makeFrameUniforms(
                    state: v18State,
                    fullW: fullW, fullH: fullH,
                    tileOriginX: 0, tileOriginY: 0,
                    tileCropX0: 0, tileCropY0: 0,
                    outW: fullW, outH: fullH,
                    userSaturation: userSaturation,
                    userHighlights: userHighlights,
                    grainSeed: grainSeed,
                    hasSkyMask: false,
                    hasDepthMap: false,
                    hasPersonMask: false,
                    enableGrain: false,
                    enableClarityAcutance: false,
                    isViewfinder: false
                )
                v18GlobalMapsTex = rt.dummyGlobalMaps
                v18BloomHalTex = rt.dummyTexture2D
            } else {
                var decodedProxy = DefinitiveTechnicalIQEngine.decodeLinearProxy(
                    url: url, crop: crop, captureBias: captureBias, maxSide: 512, config: techCfg, decodeMode: mode
                )
                guard let proxy = decodedProxy else { return false }
                let resolved = resolveStillLinearSRGBAndMasks(
                    url: url, crop: crop, captureBias: captureBias,
                    proxyR20: proxy.rgba32f, proxyW: proxy.width, proxyH: proxy.height,
                    depthTexture: depthTexture, accurate: true, allowCache: false
                )
                decodedProxy = nil

                if look.isNeutral {
                    v18State = makeNeutralGradingState(
                        padTone: padTone,
                        padColor: padColor,
                        userEV: userEV,
                        userWarmth: userWarmth,
                        userContrast: userContrast,
                        userShadows: userShadows,
                        userSky: userSky,
                        hasDepthMap: resolved.masks.hasDepthDisparity
                    )
                } else if let saved = savedV18State,
                          saved.matchesStillCache(
                              look: look,
                              padTone: padTone,
                              padColor: padColor,
                              hasDepthMap: resolved.masks.hasDepthDisparity,
                              userEV: userEV,
                              userWarmth: userWarmth,
                              userContrast: userContrast,
                              userSaturation: userSaturation,
                              userHighlights: userHighlights,
                              userShadows: userShadows,
                              userSky: userSky
                          ) {
                    v18State = saved
                } else {
                    v18State = V18SceneAnalyzer.solveFrameState(
                        linearSRGBRGBA32F: resolved.linearSRGB,
                        width: resolved.width,
                        height: resolved.height,
                        look: look,
                        masks: resolved.masks,
                        padTone: padTone,
                        padColor: padColor,
                        userEV: Float(userEV),
                        userWarmth: Float(userWarmth),
                        userContrast: Float(userContrast),
                        userSaturation: Float(userSaturation - 1.0),
                        userHighlights: Float(userHighlights),
                        userShadows: Float(userShadows),
                        userSky: Float(userSky),
                        isViewfinder: false
                    )
                }
                finalState = v18State

                let masks = resolved.masks
                let hasSky = masks.skyWidth >= 2 && masks.skyHeight >= 2 && masks.skyMask.count >= masks.skyWidth * masks.skyHeight
                let hasPer = masks.personWidth >= 2 && masks.personHeight >= 2 && masks.personMask.count >= masks.personWidth * masks.personHeight
                let hasDepth = masks.depthWidth >= 2 && masks.depthHeight >= 2 && masks.depthDisparity.count >= masks.depthWidth * masks.depthHeight

                baseFrame = makeFrameUniforms(
                    state: v18State,
                    fullW: fullW, fullH: fullH,
                    tileOriginX: 0, tileOriginY: 0,
                    tileCropX0: 0, tileCropY0: 0,
                    outW: fullW, outH: fullH,
                    userSaturation: userSaturation,
                    userHighlights: userHighlights,
                    grainSeed: grainSeed,
                    hasSkyMask: hasSky,
                    hasDepthMap: hasDepth,
                    hasPersonMask: hasPer,
                    enableGrain: !look.isNeutral,
                    enableClarityAcutance: !look.isNeutral,
                    isViewfinder: false
                )

                let prepassOK: Bool = rt.stillLock.withLock {
                    autoreleasepool {
                        guard let proxyTex = uploadLinearProxyRGBA16F(
                                fromRGBA32F: resolved.linearSRGB, width: resolved.width, height: resolved.height, device: rt.device
                              ),
                              let cb = rt.queue.makeCommandBuffer(),
                              let pre = encodeStillPrepass(
                                srcTexture: proxyTex,
                                isAlreadyProxy: true,
                                isAlreadyLinearSRGB: true,
                                frameUniforms: baseFrame,
                                stockUniforms: stock,
                                masks: masks,
                                commandBuffer: cb,
                                runtime: rt
                              ) else { return false }
                        cb.commit()
                        cb.waitUntilCompleted()
                        withExtendedLifetime(pre.scratchRetain) {}
                        guard cb.status == .completed else { return false }
                        v18GlobalMapsTex = pre.globalMaps
                        v18BloomHalTex = pre.bloomHal
                        return true
                    }
                }
                guard prepassOK else { return false }
            }
            guard let globalMapsTex = v18GlobalMapsTex, let bloomHalTex = v18BloomHalTex else {
                return false
            }

            outBytes = Data(count: fullH * rowBytes)
            let ts = max(256, tileSize)
            let sysBOverlap = DefinitiveTechnicalIQEngine.requiredTileOverlap(
                fullWidth: fullW, fullHeight: fullH, isProRAW: activeDec.meta.isProRAW, config: techCfg, opticalPhysics: opt
            )
            let pad = max(sysBOverlap, 16)
            var reusableTileTmp = [UInt8](repeating: 0, count: ts * ts * 4)

            var ty = 0
            while ty < fullH {
                let outH = min(ts, fullH - ty)
                var tx = 0
                while tx < fullW {
                    let outW = min(ts, fullW - tx)
                    let x0 = max(0, tx - pad), y0 = max(0, ty - pad)
                    let x1 = min(fullW, tx + outW + pad), y1 = min(fullH, ty + outH + pad)
                    let tw = x1 - x0, th = y1 - y0
                    let ciRect = CGRect(
                        x: fullExt.minX + CGFloat(x0),
                        y: fullExt.minY + CGFloat(fullH - y1),
                        width: CGFloat(tw),
                        height: CGFloat(th)
                    )

                    let ok: Bool = rt.stillLock.withLock {
                        autoreleasepool {
                            guard let linTex = rt.acquireLinearTile(width: tw, height: th),
                                  let outTex = rt.acquireOutRGBA8(width: outW, height: outH),
                                  let cb = rt.queue.makeCommandBuffer() else { return false }
                            guard DefinitiveTechnicalIQEngine.encodeTechnicalTile(
                                from: activeRawImg, tileRectCI: ciRect, tileSize: (tw, th), fullSize: (fullW, fullH),
                                meta: activeDec.meta, config: techCfg, opticalPhysics: opt, into: linTex, commandBuffer: cb
                            ) else { return false }

                            var tileFrame = baseFrame
                            tileFrame.tileGeom = SIMD4<UInt32>(UInt32(fullW), UInt32(fullH), UInt32(tx), UInt32(ty))
                            tileFrame.tileCrop = SIMD4<UInt32>(UInt32(tx - x0), UInt32(ty - y0), UInt32(outW), UInt32(outH))

                            guard let enc = cb.makeComputeCommandEncoder() else { return false }
                            enc.setComputePipelineState(rt.pSystemC)
                            enc.setTexture(linTex, index: 0)
                            enc.setTexture(globalMapsTex, index: 1)
                            enc.setTexture(bloomHalTex, index: 2)
                            enc.setTexture(outTex, index: 3)
                            enc.setBytes(&tileFrame, length: MemoryLayout<V18FrameUniforms>.stride, index: 0)
                            enc.setBytes(&stock, length: MemoryLayout<V18StockUniforms>.stride, index: 1)
                            enc.dispatchThreads(
                                MTLSize(width: outW, height: outH, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
                            )
                            enc.endEncoding()
                            cb.commit()
                            cb.waitUntilCompleted()
                            guard cb.status == .completed else { return false }

                            let tileRowBytes = outW * 4
                            reusableTileTmp.withUnsafeMutableBytes { tmpPtr in
                                outTex.getBytes(
                                    tmpPtr.baseAddress!,
                                    bytesPerRow: tileRowBytes,
                                    from: MTLRegionMake2D(0, 0, outW, outH),
                                    mipmapLevel: 0
                                )
                                outBytes.withUnsafeMutableBytes { dstPtr in
                                    for row in 0..<outH {
                                        memcpy(
                                            dstPtr.baseAddress!.advanced(by: (ty + row) * rowBytes + tx * 4),
                                            tmpPtr.baseAddress!.advanced(by: row * tileRowBytes),
                                            tileRowBytes
                                        )
                                    }
                                }
                            }
                            return true
                        }
                    }
                    guard ok else { return false }
                    tilesRendered += 1
                    tx += ts
                }
                ty += ts
            }

            v18GlobalMapsTex = nil
            v18BloomHalTex = nil
            rawImg = nil
            dec = nil
            return true
        }
        guard phase1OK else { return false }

        // Release ALL System B & System C GPU pools BEFORE Phase 2 CGDataProvider / JPEG encode!
        rt.purgeTilePool()
        DefinitiveTechnicalIQEngine.purgeMemory()

        // Phase 2: Pure-CPU CGDataProvider -> CGImageDestinationFinalize
        guard let provider = CGDataProvider(data: outBytes as CFData),
              let cg = CGImage(
                width: fullW, height: fullH, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: rowBytes, space: outputDisplayP3,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
              ) else { return false }

        let compatPlan = makeCompatPlan(from: finalState)
        let lutTag = "v18-pure-metal:\(look.shortKey)"
        let meta = enrichedMetadata(metadata, look: look, state: finalState, lutTag: lutTag)
        let ok = writeCGImageAtomically(cg, to: destination, uti: UTType.jpeg.identifier, metadata: meta, quality: quality)
        if ok {
            let dt = ProcessInfo.processInfo.systemUptime - t0
            BCPERFLogger.emit(stage: .exportJPEG, ms: dt * 1000.0, width: fullW, height: fullH)
            recordTelemetry(look: look, plan: compatPlan, v18State: finalState, lutSource: lutTag, tiles: tilesRendered, seconds: dt)
        }
        return ok
    }

    // MARK: - Display-Referred CIImage Adapter (Non-RAW / Video / Fallback)

    static func renderDisplayP3CIImage(
        _ input: CIImage,
        look: DefinitiveLookID,
        exposureEV: Double = 0.0,
        warmth: Double = 0.0,
        contrast: Double = 0.0,
        saturation: Double = 1.0,
        padTone: Float = 0.0,
        padColor: Float = 0.0
    ) -> CIImage? {
        guard let rt = MetalRuntime.shared else { return nil }
        let ext = input.extent.integral
        let w = Int(ext.width), h = Int(ext.height)
        guard w >= 4, h >= 4 else { return nil }

        let dIn = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false)
        dIn.usage = [.shaderRead, .shaderWrite, .renderTarget]; dIn.storageMode = .private
        let dOut = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false)
        dOut.usage = [.shaderRead, .shaderWrite]; dOut.storageMode = .shared
        guard let inTex = rt.device.makeTexture(descriptor: dIn),
              let outTex = rt.device.makeTexture(descriptor: dOut) else { return nil }

        let state: V18GradingState
        if look.isNeutral {
            state = makeNeutralGradingState(
                padTone: padTone,
                padColor: padColor,
                userEV: exposureEV,
                userWarmth: warmth,
                userContrast: contrast,
                userShadows: 0.0,
                userSky: 0.0,
                hasDepthMap: false
            )
        } else {
            var s = V18GradingState.neutral(for: look, padTone: padTone, padColor: padColor)
            s.resolvedKnobs.ev += Float(exposureEV)
            s.resolvedKnobs.wbTemp = clamp(Float(warmth) * 0.055, -0.18, 0.18)
            s.resolvedKnobs.contrast = clamp(s.resolvedKnobs.contrast * exp2f(0.28 * Float(contrast)), 0.78, 1.48)
            state = s
        }

        var stock = look.stockUniforms
        var frame = makeFrameUniforms(
            state: state,
            fullW: w, fullH: h,
            tileOriginX: 0, tileOriginY: 0,
            tileCropX0: 0, tileCropY0: 0,
            outW: w, outH: h,
            userSaturation: saturation,
            userHighlights: 0.0,
            grainSeed: 1337,
            hasSkyMask: false,
            hasDepthMap: false,
            hasPersonMask: false,
            enableGrain: false,
            enableClarityAcutance: !look.isNeutral,
            isViewfinder: false
        )

        let shifted = input.transformed(by: CGAffineTransform(translationX: -ext.minX, y: -ext.minY))
        // Dedicated queue-matched CIContext + lock across startTask -> compute -> commit -> waitUntilCompleted
        // eliminates cross-queue races & uninitialized .private textures on concurrent non-RAW renders!
        let cg: CGImage? = rt.displayCILock.withLock {
            guard let cb = rt.displayCIQueue.makeCommandBuffer() else { return nil }
            let dest = CIRenderDestination(mtlTexture: inTex, commandBuffer: cb)
            dest.colorSpace = outputDisplayP3
            dest.isFlipped = true
            guard (try? rt.ciDisplayP3.startTask(
                toRender: shifted, from: CGRect(x: 0, y: 0, width: w, height: h), to: dest, at: .zero
            )) != nil else { return nil }

            guard let enc = cb.makeComputeCommandEncoder() else { return nil }
            enc.setComputePipelineState(rt.pDisplayRGBA)
            enc.setTexture(inTex, index: 0)
            enc.setTexture(rt.dummyGlobalMaps, index: 1)
            enc.setTexture(rt.dummyTexture2D, index: 2)
            enc.setTexture(outTex, index: 3)
            enc.setBytes(&frame, length: MemoryLayout<V18FrameUniforms>.stride, index: 0)
            enc.setBytes(&stock, length: MemoryLayout<V18StockUniforms>.stride, index: 1)
            enc.dispatchThreads(
                MTLSize(width: w, height: h, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
            )
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            guard cb.status == .completed else { return nil }
            return cgImageRGBA8(from: outTex, width: w, height: h)
        }
        guard let cg else { return nil }
        return CIImage(cgImage: cg)
    }

    // MARK: - GPU Print-Engine Parity Helper (For Unit & Parity Verification)

    /// Evaluates the exact Metal `v18ApplyPrintEngine` shader on an array of display sRGB `[0, 1]`
    /// colors for direct GPU-vs-JSON parity checks against `BetterCamV18ParityVectors.json`.
    static func evaluatePrintEngineMetal(
        srgbColors: [SIMD3<Float>],
        look: DefinitiveLookID
    ) -> [SIMD3<Float>]? {
        guard !srgbColors.isEmpty, let rt = MetalRuntime.shared else { return nil }
        let n = srgbColors.count
        let inVecs = srgbColors.map { SIMD4<Float>($0.x, $0.y, $0.z, 1.0) }
        let byteLen = n * MemoryLayout<SIMD4<Float>>.stride
        guard let inBuf = rt.device.makeBuffer(bytes: inVecs, length: byteLen, options: .storageModeShared),
              let outBuf = rt.device.makeBuffer(length: byteLen, options: .storageModeShared),
              let cb = rt.queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else { return nil }
        var stock = look.stockUniforms
        var countU = UInt32(n)
        enc.setComputePipelineState(rt.pPrintUnitTest)
        enc.setBuffer(inBuf, offset: 0, index: 0)
        enc.setBuffer(outBuf, offset: 0, index: 1)
        enc.setBytes(&stock, length: MemoryLayout<V18StockUniforms>.stride, index: 2)
        enc.setBytes(&countU, length: MemoryLayout<UInt32>.stride, index: 3)
        enc.dispatchThreads(
            MTLSize(width: n, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(n, 64), height: 1, depth: 1)
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else { return nil }
        let ptr = outBuf.contents().bindMemory(to: SIMD4<Float>.self, capacity: n)
        return (0..<n).map { SIMD3<Float>(ptr[$0].x, ptr[$0].y, ptr[$0].z) }
    }

    // MARK: - Helpers & Metadata

    private static func recordTelemetry(
        look: DefinitiveLookID,
        plan: GradingPlanV10,
        v18State: V18GradingState,
        lutSource: String,
        tiles: Int,
        seconds: Double
    ) {
        let tel = RenderTelemetry(
            lookID: look, plan: plan, v18State: v18State,
            lutSource: lutSource, tilesRendered: tiles, renderSeconds: seconds
        )
        telemetryLock.withLock { _lastTelemetry = tel }
        Task { @MainActor in
            DefinitiveEngineStatus.shared.updateLUTSource("V18 METAL")
            DefinitiveEngineStatus.shared.clearError()
            DefinitiveEngineStatus.shared.recordRender("V18 \(look.name) [\(v18State.diagnosticTag)] \(tiles)t \(Int(seconds * 1000))ms")
        }
    }

    private static func enrichedMetadata(
        _ base: [String: Any],
        look: DefinitiveLookID,
        state: V18GradingState,
        lutTag: String
    ) -> [String: Any] {
        var meta = base
        var tiff = (meta[kCGImagePropertyTIFFDictionary as String] as? [String: Any]) ?? [:]
        tiff[kCGImagePropertyTIFFSoftware as String] = "bettercam \(DefinitiveEngine.version) v18"
        let prev = (tiff[kCGImagePropertyTIFFImageDescription as String] as? String) ?? ""
        let tag = "engine=v18-drama look=\(look.rawValue) metal=\(lutTag) diag=\(state.diagnosticTag) ev=\(String(format: "%.2f", state.resolvedKnobs.ev)) darkK=\(String(format: "%.2f", state.darkK)) padT=\(String(format: "%.2f", state.padTone)) padC=\(String(format: "%.2f", state.padColor)) icc=DisplayP3"
        tiff[kCGImagePropertyTIFFImageDescription as String] = prev.isEmpty ? tag : "\(prev) | \(tag)"
        meta[kCGImagePropertyTIFFDictionary as String] = tiff
        meta[kCGImagePropertyOrientation as String] = 1
        return meta
    }

    private static func writeCGImageAtomically(
        _ cg: CGImage,
        to dst: URL,
        uti: String,
        metadata: [String: Any],
        quality: CGFloat
    ) -> Bool {
        let tmp = dst.appendingPathExtension("tmp")
        try? FileManager.default.removeItem(at: tmp)
        guard let dest = CGImageDestinationCreateWithURL(tmp as CFURL, uti as CFString, 1, nil) else { return false }
        var opts = metadata
        opts[kCGImageDestinationLossyCompressionQuality as String] = quality
        CGImageDestinationAddImage(dest, cg, opts as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { try? FileManager.default.removeItem(at: tmp); return false }
        do {
            if FileManager.default.fileExists(atPath: dst.path) {
                _ = try FileManager.default.replaceItemAt(dst, withItemAt: tmp)
            } else {
                try FileManager.default.moveItem(at: tmp, to: dst)
            }
            return true
        } catch {
            try? FileManager.default.removeItem(at: tmp)
            return false
        }
    }

    private static func cgImageRGBA8(from tex: MTLTexture, width: Int? = nil, height: Int? = nil) -> CGImage? {
        let w = width ?? tex.width, h = height ?? tex.height
        var bytes = Data(count: w * h * 4)
        bytes.withUnsafeMutableBytes {
            tex.getBytes($0.baseAddress!, bytesPerRow: w * 4, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        }
        guard let prov = CGDataProvider(data: bytes as CFData) else { return nil }
        return CGImage(
            width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
            space: outputDisplayP3, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
            provider: prov, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        )
    }

    @inline(__always) private static func clamp(_ x: Float, _ lo: Float, _ hi: Float) -> Float { max(lo, min(hi, x)) }

    static func srgbOETFScalar(_ x: Float) -> Float {
        let c = max(0.0, min(1.0, x))
        return c <= 0.0031308 ? (12.92 * c) : (1.055 * powf(c, 1.0 / 2.4) - 0.055)
    }

    // MARK: - Auxiliary Pre-Pass Parameter Structs (16-Byte Aligned)

    private struct PrepassParams {
        var preW: Int32
        var preH: Int32
        var isLinearSRGB: Int32
        var _pad0: Int32
    }

    private struct Blur4Params {
        var width: Int32
        var height: Int32
        var dirX: Int32
        var dirY: Int32
        var radius: Int32
        var channelMask: UInt32
        var _pad0: Int32 = 0
        var _pad1: Int32 = 0
        var sigma: SIMD4<Float>
    }

    private struct DualBloomParams {
        var width: Int32
        var height: Int32
        var radNarrow: Int32
        var radWide: Int32
        var sigNarrow: Float
        var sigWide: Float
        var halBoost: Float
        var _pad0: Float
    }

    // Exact 48-byte / 16-byte-aligned layout matching MSL NeutralViewfinderParams verbatim
    private struct NeutralViewfinderParams {
        var cropFactor: Float
        var displayAlpha: Float
        var srcW: Float
        var srcH: Float
        var outW: UInt32
        var outH: UInt32
        var isBiPlanarYUV: UInt32
        var is10Bit: UInt32
        var videoRange: UInt32
        var videoMatrix: UInt32
        var videoPrimaries: UInt32
        var videoTransfer: UInt32

        static func verifyMetalLayout() -> Bool {
            MemoryLayout<NeutralViewfinderParams>.size == 48
                && MemoryLayout<NeutralViewfinderParams>.stride == 48
                && MemoryLayout<NeutralViewfinderParams>.offset(of: \.videoTransfer) == 44
        }
    }

    // MARK: - Runtime-Compiled Pure-Metal v18 Cinema Drama Shaders (ZERO double literals!)

    private static let metalSource: String = """
    #include <metal_stdlib>
    using namespace metal;

    constant float3 kLuma709 = float3(0.2126f, 0.7152f, 0.0722f);
    constant float3 kLumaP3  = float3(0.22897456f, 0.69173852f, 0.07928691f);
    constant float kHueCenters6[6] = { 29.0f, 56.0f, 102.0f, 132.0f, 194.0f, 248.0f };
    constant float kHueWidths6[6]  = { 18.0f, 18.0f, 18.0f, 20.0f, 22.0f, 26.0f };

    constant uint kFlagEnableGrain           = 1u << 0u;
    constant uint kFlagHasSkyMask            = 1u << 1u;
    constant uint kFlagHasDepthMap           = 1u << 2u;
    constant uint kFlagHasPersonMask         = 1u << 3u;
    constant uint kFlagIsViewfinder          = 1u << 4u;
    constant uint kFlagIsHLG10               = 1u << 5u;
    constant uint kFlagEnableClarityAcutance = 1u << 6u;
    constant uint kFlagBypassUserPad         = 1u << 7u;
    constant uint kFlagIsNeutral             = 1u << 8u;

    // Exact 544-byte / 16-byte-aligned layout matching Swift V18StockUniforms verbatim
    struct V18StockUniforms {
        uint   isMono;              // offset   0
        float  evBias;              // offset   4
        float  darkKMax;            // offset   8
        float  hiPopStrength;       // offset  12
        float  splitToneScale;      // offset  16
        float  subtractiveDensity;  // offset  20
        float  satKnee;             // offset  24
        float  satSpan;             // offset  28
        float  blueSkyDensity;      // offset  32
        float  blueSkyHueRad;       // offset  36
        float  midClarity;          // offset  40
        float  fineAcutance;        // offset  44
        float  grainStrength;       // offset  48
        float  satBoostFactor;      // offset  52
        float  subDensityCoeff;     // offset  56
        float  hiDesatCoeff;        // offset  60
        float4 bwRGBMix;            // offset  64
        float4 colorSlice[6];       // offset  80  (.x=dL, .y=cMult, .z=dHRad)
        float4 tetraVertices[6];    // offset 176  (.xyz=R,G,B,C,M,Y)
        float4 knotsRGBA[17];       // offset 272  (.x=R, .y=G, .z=B, .w=BW)
    };
    static_assert(sizeof(V18StockUniforms) == 544, "V18StockUniforms must be 544 bytes");
    static_assert(alignof(V18StockUniforms) == 16, "V18StockUniforms must be 16-byte aligned");

    // Exact 160-byte / 16-byte-aligned layout matching Swift V18FrameUniforms verbatim
    struct V18FrameUniforms {
        float4 resolved0;     // offset   0: (ev, contrast, pivot, shLift)
        float4 resolved1;     // offset  16: (wbTemp, skyND, depthNF, subjWin)
        float4 resolved2;     // offset  32: (midVib, subDens, nightCleanMud, halBoost)
        float4 resolved3;     // offset  48: (twiArchEV, fgKeyEV, darkK, padColor)
        float4 userAdjust;    // offset  64: (userSaturation, userHighlights, padTone, viewfinderContrastScale)
        float4 vfTransform;   // offset  80: (cropFactor, srcWidth, srcHeight, aspectScaleHint)
        uint4  tileGeom;      // offset  96: (fullWidth, fullHeight, tileOriginX, tileOriginY)
        uint4  tileCrop;      // offset 112: (tileCropX0, tileCropY0, outWidth, outHeight)
        uint4  flagsAndSeed;  // offset 128: (grainSeed, flagsBitmask, isBiPlanarYUV, videoMatrix)
        uint4  videoEncoding; // offset 144: (videoRange, videoPrimaries, videoTransfer, adapterTier)
    };
    static_assert(sizeof(V18FrameUniforms) == 160, "V18FrameUniforms must be 160 bytes");
    static_assert(alignof(V18FrameUniforms) == 16, "V18FrameUniforms must be 16-byte aligned");

    struct PrepassParams {
        int preW;
        int preH;
        int isLinearSRGB;
        int _pad0;
    };

    struct Blur4Params {
        int width;
        int height;
        int dirX;
        int dirY;
        int radius;
        uint channelMask;
        int _pad0;
        int _pad1;
        float4 sigma;
    };

    struct DualBloomParams {
        int width;
        int height;
        int radNarrow;
        int radWide;
        float sigNarrow;
        float sigWide;
        float halBoost;
        float _pad0;
    };

    struct NeutralViewfinderParams {
        float cropFactor;       // offset  0
        float displayAlpha;     // offset  4 (reserved, always 1.0)
        float srcW;             // offset  8
        float srcH;             // offset 12
        uint  outW;             // offset 16
        uint  outH;             // offset 20
        uint  isBiPlanarYUV;    // offset 24
        uint  is10Bit;          // offset 28
        uint  videoRange;       // offset 32 (0=full, 1=video)
        uint  videoMatrix;      // offset 36 (0=bt709, 1=bt601, 2=bt2020)
        uint  videoPrimaries;   // offset 40 (0=rec709, 1=displayP3, 2=rec2020)
        uint  videoTransfer;    // offset 44 (0=sRGB, 1=rec709, 2=hlg, 3=linear)
    };
    static_assert(sizeof(NeutralViewfinderParams) == 48, "NeutralViewfinderParams must be 48 bytes");

    inline float sstep(float e0, float e1, float x) {
        float t = clamp((x - e0) / max(e1 - e0, 1e-6f), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    inline float3 srgbEOTF(float3 x) {
        float3 c = clamp(x, 0.0f, 1.0f);
        return select(pow((c + 0.055f) / 1.055f, 2.4f), c / 12.92f, c <= 0.04045f);
    }

    inline float3 srgbOETF(float3 x) {
        float3 c = clamp(x, 0.0f, 1.0f);
        return select(1.055f * pow(c, 1.0f / 2.4f) - 0.055f, 12.92f * c, c <= 0.0031308f);
    }

    inline float srgbOETF1(float x) {
        float c = clamp(x, 0.0f, 1.0f);
        return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * pow(c, 1.0f / 2.4f) - 0.055f);
    }

    inline float transferToLinear1(float e, uint transfer) {
        float x = max(e, 0.0f);
        if (transfer == 3u) return x; // linear
        if (transfer == 1u) { // rec709
            return (x < 0.081f) ? (x / 4.5f) : pow((x + 0.099f) / 1.099f, 1.0f / 0.45f);
        }
        if (transfer == 2u) { // HLG BT.2100 inverse OETF
            float a = 0.17883277f;
            float b = 0.28466892f;
            float c = 0.55991073f;
            float s = (x <= 0.5f) ? ((x * x) / 3.0f) : ((exp((x - c) / a) + b) / 12.0f);
            return s * 1.2f;
        }
        return (x <= 0.04045f) ? (x / 12.92f) : pow((x + 0.055f) / 1.055f, 2.4f);
    }

    inline float3 transferToLinear3(float3 rgb, uint transfer) {
        return float3(
            transferToLinear1(rgb.r, transfer),
            transferToLinear1(rgb.g, transfer),
            transferToLinear1(rgb.b, transfer)
        );
    }

    // Exact Rec.2020 Linear -> Linear sRGB (D65)
    inline float3 rec2020ToLinearSRGB(float3 c) {
        return float3(
             1.66049100f * c.r - 0.58764114f * c.g - 0.07284986f * c.b,
            -0.12455047f * c.r + 1.13289990f * c.g - 0.00834942f * c.b,
            -0.01815076f * c.r - 0.10057890f * c.g + 1.11872966f * c.b
        );
    }

    // Exact Linear Display P3 -> Linear sRGB (D65)
    inline float3 linearP3ToLinearSRGB(float3 c) {
        return float3(
             1.22494018f * c.r - 0.22494018f * c.g,
            -0.04205695f * c.r + 1.04205695f * c.g,
            -0.01963755f * c.r - 0.07863604f * c.g + 1.09827359f * c.b
        );
    }

    // Exact Linear sRGB -> Linear Display P3 (D65)
    inline float3 linearSRGBToLinearP3(float3 c) {
        return float3(
            0.82246197f * c.r + 0.17753803f * c.g,
            0.03319420f * c.r + 0.96680580f * c.g,
            0.01708263f * c.r + 0.07239744f * c.g + 0.91051993f * c.b
        );
    }

    // Exact Linear Rec.2020 -> Linear Display P3 (D65)
    inline float3 rec2020ToLinearP3(float3 c) {
        return float3(
             1.34357825f * c.r - 0.28217967f * c.g - 0.06139858f * c.b,
            -0.06529745f * c.r + 1.07578792f * c.g - 0.01049046f * c.b,
             0.00282179f * c.r - 0.01959850f * c.g + 1.01677671f * c.b
        );
    }

    // Replace non-finite (NaN/Inf) components with 0.0 and safely cap extreme EDR spikes
    inline float3 sanitizeLinearRGB(float3 c) {
        float3 f = select(float3(0.0f), c, isfinite(c));
        return clamp(f, float3(-4.0f), float3(16.0f));
    }

    // Constant-luminance negative gamut containment in Linear sRGB
    inline float3 containLinearSRGB(float3 c) {
        float y = max(dot(c, kLuma709), 0.0f);
        float mn = min(c.r, min(c.g, c.b));
        if (mn < 0.0f) {
            if (y > 1e-7f) {
                float t = y / (y - mn);
                c = max(float3(0.0f), float3(y) + t * (c - float3(y)));
            } else {
                c = float3(0.0f);
            }
        }
        return c;
    }

    // Constant-luminance negative gamut containment in Linear Display P3
    inline float3 containLinearP3(float3 c) {
        float y = max(dot(c, kLumaP3), 0.0f);
        float mn = min(c.r, min(c.g, c.b));
        if (mn < 0.0f) {
            if (y > 1e-7f) {
                float t = y / (y - mn);
                c = max(float3(0.0f), float3(y) + t * (c - float3(y)));
            } else {
                c = float3(0.0f);
            }
        }
        return c;
    }

    // Native Display P3 Neutral fast-path (zero shadow crush, zero sRGB clip, zero double-knee)
    inline float3 v18NeutralDisplayP3(
        float3 linP3,
        float4 globalMaps,
        constant V18FrameUniforms& frame
    ) {
        uint flags = frame.flagsAndSeed.y;
        float3 c = containLinearP3(sanitizeLinearRGB(linP3));

        // Optional user EV gain
        float ev = frame.resolved0.x;
        if (abs(ev) > 1e-4f) {
            c *= exp2(ev);
        }

        // Optional user Shadows / Tone-pad shadow adjustment
        float shLift = frame.resolved0.w;
        if (abs(shLift) > 1e-4f) {
            float ySh = max(dot(c, kLumaP3), 0.0f);
            float yLocal = (globalMaps.r > 1e-5f) ? (0.55f * ySh + 0.45f * globalMaps.r) : ySh;
            c *= exp2(shLift * exp(-yLocal / 0.15f));
        }

        // Optional luminance-locked Contrast around pivot (default 0.18)
        float contrast = frame.resolved0.y;
        if (abs(contrast - 1.0f) > 1e-4f) {
            float pivot = max(frame.resolved0.z, 0.05f);
            float yC = max(dot(c, kLumaP3), 1e-6f);
            float yOut = pivot * pow(yC / pivot, contrast);
            float3 cLuma = c * (yOut / yC);
            float3 cRGB = pivot * pow(max(c, float3(1e-6f)) / pivot, float3(contrast));
            c = mix(cRGB, cLuma, 0.92f);
        }

        // Optional Warmth trim
        float wbTemp = frame.resolved1.x;
        if (abs(wbTemp) > 1e-4f) {
            c *= float3(1.0f + wbTemp, 1.0f, 1.0f - wbTemp);
        }

        // Optional Sky density sculpting (only when sky mask & prepass active)
        if ((flags & kFlagHasSkyMask) != 0u && abs(globalMaps.b) > 1e-4f) {
            c *= exp2(globalMaps.b);
        }

        // Optional Highlights adjustment (zero double-knee when slider is 0)
        float hiAdj = frame.userAdjust.y;
        if (abs(hiAdj) > 1e-4f) {
            float yH = max(dot(c, kLumaP3), 0.0f);
            float hiMask = sstep(0.42f, 0.95f, yH);
            c *= exp2(hiAdj * 0.55f * hiMask);
        }

        // Optional Saturation + 2D Pad Color
        float padColor = ((flags & kFlagBypassUserPad) != 0u) ? 0.0f : frame.resolved3.w;
        float satMult = max(0.0f, frame.userAdjust.x * (1.0f + padColor * 0.24f));
        if (abs(satMult - 1.0f) > 1e-4f) {
            float yS = max(dot(c, kLumaP3), 0.0f);
            c = max(float3(0.0f), float3(yS) + (c - float3(yS)) * satMult);
        }

        c = select(float3(0.0f), c, isfinite(c));
        return srgbOETF(clamp(c, 0.0f, 1.0f));
    }

    inline float3 linearSRGBToOKLab(float3 c) {
        float3 rgb = max(c, float3(0.0f));
        float l = 0.4122214708f * rgb.r + 0.5363325363f * rgb.g + 0.0514459929f * rgb.b;
        float m = 0.2119034982f * rgb.r + 0.6806995451f * rgb.g + 0.1073969566f * rgb.b;
        float s = 0.0883024619f * rgb.r + 0.2817188376f * rgb.g + 0.6299787005f * rgb.b;
        float l_ = pow(max(l, 0.0f), 1.0f / 3.0f);
        float m_ = pow(max(m, 0.0f), 1.0f / 3.0f);
        float s_ = pow(max(s, 0.0f), 1.0f / 3.0f);
        return float3(
            0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
            1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
            0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_
        );
    }

    inline float3 oklabToLinearSRGB(float3 lab) {
        float l_ = lab.x + 0.3963377774f * lab.y + 0.2158037573f * lab.z;
        float m_ = lab.x - 0.1055613458f * lab.y - 0.0638541728f * lab.z;
        float s_ = lab.x - 0.0894841775f * lab.y - 1.2914855480f * lab.z;
        float l = l_ * l_ * l_;
        float m = m_ * m_ * m_;
        float s = s_ * s_ * s_;
        return float3(
             4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s,
            -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s,
            -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s
        );
    }

    // 17-knot piecewise-linear curve lookup
    inline float evalKnot17(float x, constant float4 knots[17], int ch) {
        float t = clamp(x, 0.0f, 1.0f) * 16.0f;
        int idx = min(15, int(floor(t)));
        float f = t - float(idx);
        float v0 = knots[idx][ch];
        float v1 = knots[idx + 1][ch];
        return v0 + f * (v1 - v0);
    }

    // 6-tetrahedron Yedlin primary warp (vertices: 0=R, 1=G, 2=B, 3=C, 4=M, 5=Y; K=0, W=1)
    inline float3 v18TetraWarp(float3 rgb, constant float4 verts[6]) {
        float3 R = verts[0].xyz;
        float3 G = verts[1].xyz;
        float3 B = verts[2].xyz;
        float3 C = verts[3].xyz;
        float3 M = verts[4].xyz;
        float3 Y = verts[5].xyz;
        float3 W = float3(1.0f, 1.0f, 1.0f);
        float r = rgb.r;
        float g = rgb.g;
        float b = rgb.b;
        if (r >= g) {
            if (g >= b) {
                return (r - g) * R + (g - b) * Y + b * W;
            } else if (r >= b) {
                return (r - b) * R + (b - g) * M + g * W;
            } else {
                return (b - r) * B + (r - g) * M + g * W;
            }
        } else {
            if (b > g) {
                return (b - g) * B + (g - r) * C + r * W;
            } else if (b > r) {
                return (g - b) * G + (b - r) * C + r * W;
            } else {
                return (g - r) * G + (r - b) * Y + b * W;
            }
        }
    }

    // Exact Baked v18 Print Engine (verified < 1e-7 against BetterCamV18ParityVectors.json)
    inline float3 v18ApplyPrintEngine(float3 srgb, constant V18StockUniforms& stock) {
        float3 c = clamp(srgb, 0.0f, 1.0f);
        if (stock.isMono != 0u) {
            float lum = clamp(dot(c, stock.bwRGBMix.xyz), 0.0f, 1.0f);
            float bw = evalKnot17(lum, stock.knotsRGBA, 3);
            return float3(bw, bw, bw);
        }
        float3 lin = srgbEOTF(c);
        float y = dot(lin, kLuma709);
        float mx = max(lin.r, max(lin.g, lin.b));
        float mn = min(lin.r, min(lin.g, lin.b));
        float sat = (mx - mn) / (mx + 1e-4f);
        float3 linBoost = max(float3(0.0f), float3(y) + (lin - float3(y)) * stock.satBoostFactor);
        float dens = 1.0f - stock.subDensityCoeff * pow(max(sat, 0.0f), 1.5f);
        float3 t = srgbOETF(max(linBoost * dens, float3(0.0f)));
        t = clamp(v18TetraWarp(t, stock.tetraVertices), 0.0f, 1.0f);
        float3 k = float3(
            evalKnot17(t.r, stock.knotsRGBA, 0),
            evalKnot17(t.g, stock.knotsRGBA, 1),
            evalKnot17(t.b, stock.knotsRGBA, 2)
        );
        float yk = dot(k, kLuma709);
        float wHi = stock.hiDesatCoeff * pow(clamp((yk - 0.70f) / 0.30f, 0.0f, 1.0f), 1.6f);
        return clamp(mix(k, float3(yk), wHi), 0.0f, 1.0f);
    }

    // Viewfinder aspect-fill + crop + rotation UV mapper (cropFactor clamped >= 1.0)
    inline float2 vfOutputToSrcUV(
        float2 outUV,
        float srcW,
        float srcH,
        uint outW,
        uint outH,
        float cropFactor
    ) {
        float sW = max(srcW, 1.0f);
        float sH = max(srcH, 1.0f);
        bool rotateRight = (sW > sH);
        float rotW = rotateRight ? sH : sW;
        float rotH = rotateRight ? sW : sH;
        float srcAspect = rotW / max(rotH, 1.0f);
        float dstAspect = float(max(outW, 1u)) / float(max(outH, 1u));
        float scaleX = (srcAspect > dstAspect) ? (dstAspect / srcAspect) : 1.0f;
        float scaleY = (srcAspect < dstAspect) ? (srcAspect / dstAspect) : 1.0f;
        float invCrop = 1.0f / max(1.0f, cropFactor);
        float2 cUV = (outUV - 0.5f) * float2(scaleX, scaleY) * invCrop + 0.5f;
        if (rotateRight) {
            return clamp(float2(cUV.y, 1.0f - cUV.x), 0.0f, 1.0f);
        }
        return clamp(cUV, 0.0f, 1.0f);
    }

    // Steps 1..5 sculpted Linear sRGB (shared between Phase 1a post-sculpt and Phase 1b main kernel)
    inline float3 v18UpstreamSculpted(
        float3 linSRGB,
        float4 globalMaps,
        constant V18FrameUniforms& frame
    ) {
        // Step 1: Exposure
        float3 x = linSRGB * exp2(frame.resolved0.x);

        // Step 2: Shadow safety lift
        float Y1 = max(dot(x, kLuma709), 0.0f);
        float shLift = frame.resolved0.w;
        x *= exp2(shLift * exp(-(0.55f * Y1 + 0.45f * globalMaps.r) / 0.15f));

        // Step 3: Luminance-locked contrast (92% luma / 8% RGB) around pivot
        uint flags = frame.flagsAndSeed.y;
        float contrast = frame.resolved0.y;
        if ((flags & kFlagIsViewfinder) != 0u) {
            contrast = 1.0f + (contrast - 1.0f) * frame.userAdjust.w;
        }
        float pivot = max(frame.resolved0.z, 0.05f);
        float Y2 = max(dot(x, kLuma709), 1e-6f);
        float Yc = pivot * pow(Y2 / pivot, contrast);
        float3 xLuma = x * (Yc / Y2);
        float3 xRGB = pivot * pow(max(x, float3(1e-6f)) / pivot, float3(contrast));
        x = mix(xRGB, xLuma, 0.92f);

        // Step 4: Neutral WB trim + optional Night shadow-mud cleanup
        float wbTemp = frame.resolved1.x;
        x *= float3(1.0f + wbTemp, 1.0f, 1.0f - wbTemp);
        float nc = frame.resolved2.z;
        if (nc > 1e-4f) {
            float Yn = max(dot(x, kLuma709), 0.0f);
            float3 coolGain = float3(1.0f - 0.19f * nc, 1.0f - 0.02f * nc, 1.0f + 0.34f * nc);
            float mudW = exp(-Yn / 0.24f);
            x *= mix(float3(1.0f), coolGain, mudW);
        }

        // Step 5: Light sculpting (feathered sculpt_ev from globalMaps.b)
        x *= exp2(globalMaps.b);
        return x;
    }

    // Step 6: Highlight roll-off knee
    inline float3 v18HighlightKnee(float3 x, float userHighlights) {
        float Y5 = max(dot(x, kLuma709), 0.0f);
        float kneeStart = clamp(0.72f + userHighlights * 0.12f, 0.52f, 0.90f);
        float kneeHeadroom = max(1.0f - kneeStart, 0.10f);
        float Y6 = (Y5 <= kneeStart) ? Y5 : (kneeStart + kneeHeadroom * (1.0f - exp(-(Y5 - kneeStart) / 0.75f)));
        return (Y5 > 1e-6f) ? (x * (Y6 / Y5)) : float3(0.0f);
    }

    // Fast scalar OKLab-L proxy for 3x3 fine Gaussian Local Laplacian (flat-region bias == 0)
    inline float v18FineLumaProxy(
        float3 linSRGB,
        float4 globalMaps,
        constant V18FrameUniforms& frame
    ) {
        float Y = max(dot(linSRGB, kLuma709), 0.0f) * exp2(frame.resolved0.x);
        Y *= exp2(frame.resolved0.w * exp(-(0.55f * Y + 0.45f * globalMaps.r) / 0.15f));
        uint flags = frame.flagsAndSeed.y;
        float contrast = frame.resolved0.y;
        if ((flags & kFlagIsViewfinder) != 0u) {
            contrast = 1.0f + (contrast - 1.0f) * frame.userAdjust.w;
        }
        float pivot = max(frame.resolved0.z, 0.05f);
        Y = pivot * pow(max(Y, 1e-6f) / pivot, contrast);
        Y *= exp2(globalMaps.b);
        float kneeStart = clamp(0.72f + frame.userAdjust.y * 0.12f, 0.52f, 0.90f);
        float kneeHeadroom = max(1.0f - kneeStart, 0.10f);
        float Y6 = (Y <= kneeStart) ? Y : (kneeStart + kneeHeadroom * (1.0f - exp(-(Y - kneeStart) / 0.75f)));
        return pow(max(Y6, 0.0f), 1.0f / 3.0f);
    }

    // Step 7: Upstream OKLab midtone vibrance + hot-wall subtractive density + chroma ceiling
    inline float3 v18UpstreamOKLab(
        float3 xKnee,
        constant V18FrameUniforms& frame,
        constant V18StockUniforms& stock
    ) {
        float3 lab = linearSRGBToOKLab(max(xKnee, float3(0.0f)));
        float C = length(lab.yz);
        if (stock.isMono == 0u && C > 1e-6f) {
            float midEnv = exp(-pow((lab.x - 0.50f) / 0.28f, 2.0f));
            float cNew = C * (1.0f + 0.45f * frame.resolved2.x * midEnv);
            lab.x = max(0.0f, lab.x - frame.resolved2.y * 0.85f * max(C - 0.102f, 0.0f) * max(lab.x - 0.52f, 0.0f));
            if (cNew > 0.132f) {
                cNew = 0.132f + 0.042f * tanh((cNew - 0.132f) / 0.042f);
            }
            lab.yz *= (cNew / C);
        }
        return lab;
    }

    inline float v18SkinWeight(float3 lab, float perSoft) {
        float C = length(lab.yz);
        float hDeg = atan2(lab.z, lab.y) * 57.2957795f;
        if (hDeg < 0.0f) hDeg += 360.0f;
        float dh = abs(fmod(hDeg - 48.0f + 540.0f, 360.0f) - 180.0f);
        float hW = exp(-pow(dh / 18.0f, 2.0f));
        float cW = sstep(0.018f, 0.042f, C) * (1.0f - sstep(0.115f, 0.175f, C));
        float lW = sstep(0.20f, 0.36f, lab.x) * (1.0f - sstep(0.84f, 0.96f, lab.x));
        return clamp(hW * cW * lW * (0.45f + 0.55f * clamp(perSoft, 0.0f, 1.0f)), 0.0f, 1.0f);
    }

    inline uint pcgHash(uint v) {
        uint state = v * 747796405u + 2891336453u;
        uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return (word >> 22u) ^ word;
    }

    inline float hashUniform01(uint gx, uint gy, uint seed, uint salt) {
        uint h = pcgHash(gx ^ pcgHash(gy + salt * 1597334677u) ^ (seed * 3812015801u));
        return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    }

    // Shared 13-Step BetterCam v18 Cinema Drama Grading Core -> Display P3 sRGB-OETF output
    inline float3 v18GradePixel(
        float3 linSRGB,
        float dFine,
        float4 globalMaps,
        float3 bloomHal,
        uint gx,
        uint gy,
        constant V18FrameUniforms& frame,
        constant V18StockUniforms& stock
    ) {
        uint flags = frame.flagsAndSeed.y;
        linSRGB = containLinearSRGB(sanitizeLinearRGB(linSRGB));
        // Guarantee warm orange/red film halation can NEVER tint Silver monochrome
        bloomHal = (stock.isMono != 0u) ? float3(0.0f) : max(sanitizeLinearRGB(bloomHal), float3(0.0f));

        // Steps 1..5: Exposure, shadow safety lift, 92/8 contrast, WB + night mud, light sculpting
        float3 x = v18UpstreamSculpted(linSRGB, globalMaps, frame);

        // Step 6: Highlight roll-off knee
        x = v18HighlightKnee(x, frame.userAdjust.y);

        // Step 7: Upstream OKLab midtone vibrance + hot-wall subtractive density + chroma ceiling
        float3 lab = v18UpstreamOKLab(x, frame, stock);

        // Step 8: Local Laplacian crispness + skin-protected coring
        float perSoft = clamp(globalMaps.a, 0.0f, 1.0f);
        if ((flags & kFlagEnableClarityAcutance) != 0u) {
            float skinW = v18SkinWeight(lab, perSoft);
            float fineCore = sstep(0.005f, 0.018f, abs(dFine)) * exp(-pow(dFine / 0.070f, 2.0f));
            float fineTerm = stock.fineAcutance * dFine * fineCore * (1.0f - 0.74f * skinW);
            float dMid = lab.x - globalMaps.g;
            float midTerm = stock.midClarity * dMid * exp(-pow(dMid / 0.115f, 2.0f));
            float env = exp(-pow((lab.x - 0.48f) / 0.32f, 2.0f));
            float lCrisp = clamp(lab.x + (fineTerm + midTerm) * env, 0.0f, 1.0f);
            float cPres = clamp(1.0f + (lCrisp / max(lab.x, 1e-4f) - 1.0f) * 0.40f, 0.90f, 1.12f);
            lab.x = lCrisp;
            lab.yz *= cPres;
        }

        // Step 9: Pre-Print ColorSlice + live padColor + Blue-sky cobalt + Sat-vs-Sat + Sat-vs-Lum
        if (stock.isMono == 0u) {
            float L = lab.x;
            float C = length(lab.yz);
            float H = atan2(lab.z, lab.y);
            float hDeg = H * 57.2957795f;
            if (hDeg < 0.0f) hDeg += 360.0f;
            float neutLock = 1.0f / (1.0f + exp(-(C - 0.024f) * 110.0f));

            float dL = 0.0f;
            float cMult = 1.0f;
            float dH = 0.0f;

            for (int bi = 0; bi < 6; ++bi) {
                float dh = abs(fmod(hDeg - kHueCenters6[bi] + 540.0f, 360.0f) - 180.0f);
                float w = exp(-0.5f * pow(dh / kHueWidths6[bi], 2.0f)) * neutLock;
                dL += stock.colorSlice[bi].x * w;
                cMult *= mix(1.0f, stock.colorSlice[bi].y, w);
                dH += stock.colorSlice[bi].z * w;
            }

            // Live 2D Pad Color (padColor in [-1, +1]) + userSaturation slider
            float padColor = ((flags & kFlagBypassUserPad) != 0u) ? 0.0f : frame.resolved3.w;
            float midEnvPad = exp(-pow((L - 0.46f) / 0.26f, 2.0f));
            cMult *= (1.0f + padColor * 0.24f * midEnvPad * neutLock);
            dL -= max(padColor, 0.0f) * 0.42f * max(C - 0.065f, 0.0f) * clamp(L / 0.50f, 0.3f, 1.2f);
            cMult *= max(frame.userAdjust.x, 0.0f);

            // Blue-sky cobalt density (H=236 deg, W=26 deg)
            float dhSky = abs(fmod(hDeg - 236.0f + 540.0f, 360.0f) - 180.0f);
            float wSky = exp(-0.5f * pow(dhSky / 26.0f, 2.0f)) * neutLock;
            dL -= stock.blueSkyDensity * wSky;
            dH += stock.blueSkyHueRad * wSky;

            // Soft Sat-vs-Sat (satKnee / satSpan)
            C = max(0.0f, C * cMult);
            if (C > stock.satKnee && stock.satSpan > 1e-4f) {
                C = stock.satKnee + stock.satSpan * tanh((C - stock.satKnee) / stock.satSpan);
            }

            // Subtractive Sat-vs-Lum
            dL -= stock.subtractiveDensity * 1.15f * pow(max(C - 0.042f, 0.0f), 1.25f) * clamp(L / 0.48f, 0.20f, 1.25f);

            L = clamp(L + dL, 0.0f, 1.0f);
            H += dH;
            lab = float3(L, C * cos(H), C * sin(H));
        }

        // Step 10: OKLab -> Linear sRGB + Bloom/Halation + clamp [0, 1] -> Display sRGB
        float3 linPre = containLinearSRGB(oklabToLinearSRGB(lab));
        linPre = clamp(linPre + bloomHal, 0.0f, 1.0f);
        float3 prePrintSRGB = srgbOETF(linPre);

        // Step 11: Exact Baked Print Engine (or Silver 17-knot B&W)
        float3 printedSRGB = v18ApplyPrintEngine(prePrintSRGB, stock);

        // Step 12: Post-Print v18 Adaptive Cinema Finish (OKLab)
        float3 postLab = linearSRGBToOKLab(srgbEOTF(printedSRGB));
        float skinShd = (stock.isMono == 0u) ? (v18SkinWeight(postLab, perSoft) * (1.0f - sstep(0.62f, 0.90f, postLab.x))) : 0.0f;

        // Open-toe moody curve (darkK) + highlight pop (hiPopStrength)
        float toeOpen = sstep(0.06f, 0.24f, postLab.x);
        float midBelly = pow(clamp(postLab.x, 0.0f, 1.0f), 1.2f) * pow(clamp(1.0f - postLab.x, 0.0f, 1.0f), 1.6f) * 4.0f;
        float darkDrop = frame.resolved3.z * 0.28f * toeOpen * midBelly * (1.0f - 0.55f * skinShd);
        float hiPop = stock.hiPopStrength * sstep(0.54f, 0.84f, postLab.x) * (1.0f - sstep(0.88f, 1.0f, postLab.x));
        postLab.x = clamp(postLab.x - darkDrop + hiPop, 0.0f, 1.0f);

        if (stock.isMono == 0u) {
            // Skin-protected ARRI Luma-vs-Sat
            float shDesat = 1.0f - 0.22f * (1.0f - sstep(0.08f, 0.26f, postLab.x)) * (1.0f - 0.65f * skinShd);
            float hiDesat = 1.0f - 0.18f * sstep(0.78f, 0.96f, postLab.x) * (1.0f - 0.50f * skinShd);
            postLab.yz *= (shDesat * hiDesat);

            // Subtle OKLab Cinema Split-Tone
            float st = stock.splitToneScale;
            if (st > 1e-4f) {
                float shW = sstep(0.05f, 0.18f, postLab.x) * (1.0f - sstep(0.24f, 0.48f, postLab.x)) * (1.0f - 0.70f * skinShd) * st;
                float hiW = sstep(0.58f, 0.82f, postLab.x) * (1.0f - sstep(0.92f, 1.0f, postLab.x)) * st;
                postLab.y += (-0.0028f * shW + 0.0022f * hiW);
                postLab.z += (-0.0052f * shW + 0.0046f * hiW);
            }
        } else {
            postLab.yz = float2(0.0f, 0.0f);
        }

        float3 finishSRGB = srgbOETF(containLinearSRGB(oklabToLinearSRGB(postLab)));

        // Step 13: World-coordinate organic 35mm grain (disabled in viewfinder) -> Display P3 output
        if ((flags & kFlagEnableGrain) != 0u && (flags & kFlagIsViewfinder) == 0u && stock.grainStrength > 1e-5f) {
            uint seed = frame.flagsAndSeed.x;
            float n1 = hashUniform01(gx, gy, seed, 1u) + hashUniform01(gx, gy, seed, 2u) - 1.0f;
            float n2 = hashUniform01(gx >> 1u, gy >> 1u, seed, 3u) + hashUniform01(gx >> 1u, gy >> 1u, seed, 4u) - 1.0f;
            float gLuma = 0.68f * n1 + 0.32f * n2;
            float3 grainVec;
            if (stock.isMono != 0u) {
                grainVec = float3(gLuma, gLuma, gLuma);
            } else {
                float cR = hashUniform01(gx, gy, seed, 5u) - 0.5f;
                float cB = hashUniform01(gx, gy, seed, 6u) - 0.5f;
                grainVec = float3(gLuma + 0.16f * cR, gLuma - 0.08f * (cR + cB), gLuma + 0.16f * cB);
            }
            float yOut = dot(finishSRGB, kLuma709);
            float gEnv = pow(clamp(4.0f * yOut * (1.0f - yOut), 0.0f, 1.0f), 0.75f);
            finishSRGB = clamp(finishSRGB + grainVec * stock.grainStrength * gEnv, 0.0f, 1.0f);
        }

        finishSRGB = select(float3(0.0f), finishSRGB, isfinite(finishSRGB));
        if (stock.isMono != 0u) {
            float yMono = clamp(dot(finishSRGB, kLuma709), 0.0f, 1.0f);
            finishSRGB = float3(yMono, yMono, yMono);
        }

        // Final Output -> Display P3: sRGB -> Linear sRGB -> Linear Display P3 -> sRGB OETF
        float3 linP3 = clamp(linearSRGBToLinearP3(srgbEOTF(finishSRGB)), 0.0f, 1.0f);
        float3 outP3 = srgbOETF(linP3);
        if (stock.isMono != 0u) {
            float yP3 = clamp(outP3.g, 0.0f, 1.0f);
            return float3(yP3, yP3, yP3);
        }
        return outP3;
    }

    // =========================================================================
    // Phase 1a Kernels (1/8-Res <= 512px Pre-Pass)
    // =========================================================================

    inline float4 computePrepassBaseRGBA(
        float3 linSRGB,
        float2 uv,
        texture2d<float, access::sample> skyTex,
        texture2d<float, access::sample> perTex,
        texture2d<float, access::sample> dispTex,
        sampler s,
        constant V18FrameUniforms& frame
    ) {
        uint flags = frame.flagsAndSeed.y;
        float3 x1 = linSRGB * exp2(frame.resolved0.x);
        float Y1 = max(dot(x1, kLuma709), 0.0f);

        float skyRaw = ((flags & kFlagHasSkyMask) != 0u) ? clamp(skyTex.sample(s, uv).r, 0.0f, 1.0f) : 0.0f;
        float perRaw = ((flags & kFlagHasPersonMask) != 0u) ? clamp(perTex.sample(s, uv).r, 0.0f, 1.0f) : 0.0f;
        bool hasDepth = ((flags & kFlagHasDepthMap) != 0u);
        float disp = hasDepth ? clamp(dispTex.sample(s, uv).r, 0.0f, 1.0f) : 0.5f;

        float skyNDMask = skyRaw;
        float bgNFMask;
        if (hasDepth) {
            bgNFMask = (1.0f - disp) * (1.0f - skyRaw) * (1.0f - perRaw);
        } else {
            float rad = length((uv - 0.5f) * 2.0f);
            bgNFMask = 0.35f * sstep(0.35f, 0.95f, rad) * (1.0f - skyRaw) * (1.0f - perRaw);
        }
        float subjMask = perRaw;
        float gndMask = (1.0f - skyRaw);
        float fgMask = hasDepth ? (sstep(0.52f, 0.85f, disp) * (1.0f - skyRaw)) : perRaw;

        float sculptEV = frame.resolved1.y * skyNDMask
                       + frame.resolved1.z * bgNFMask
                       + frame.resolved1.w * subjMask
                       + frame.resolved3.x * gndMask
                       + frame.resolved3.y * fgMask;

        return float4(Y1, 0.0f, sculptEV, perRaw);
    }

    kernel void v18PrepassBase(
        texture2d<float, access::sample> srcTex  [[texture(0)]],
        texture2d<float, access::sample> skyTex  [[texture(1)]],
        texture2d<float, access::sample> perTex  [[texture(2)]],
        texture2d<float, access::sample> dispTex [[texture(3)]],
        texture2d<float, access::write>  outTex  [[texture(4)]],
        constant V18FrameUniforms& frame         [[buffer(0)]],
        constant PrepassParams& pp               [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= pp.preW || int(gid.y) >= pp.preH) return;
        constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 uv = (float2(gid) + 0.5f) / float2(float(pp.preW), float(pp.preH));
        float3 raw = sanitizeLinearRGB(srcTex.sample(s, uv).rgb);
        float3 linSRGB = (pp.isLinearSRGB != 0)
            ? containLinearSRGB(raw)
            : containLinearSRGB(sanitizeLinearRGB(rec2020ToLinearSRGB(raw)));
        outTex.write(computePrepassBaseRGBA(linSRGB, uv, skyTex, perTex, dispTex, s, frame), gid);
    }

    kernel void v18SeparableBlur4(
        texture2d<float, access::read>  srcTex      [[texture(0)]],
        texture2d<float, access::read>  preserveTex [[texture(1)]],
        texture2d<float, access::write> dstTex      [[texture(2)]],
        constant Blur4Params& p                     [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.width || int(gid.y) >= p.height) return;
        float4 inv2Sig2 = 0.5f / max(p.sigma * p.sigma, float4(1e-4f));
        float4 acc = float4(0.0f);
        float4 wSum = float4(0.0f);
        int rMax = clamp(p.radius, 1, 24);
        int maxX = p.width - 1;
        int maxY = p.height - 1;
        int cx = int(gid.x);
        int cy = int(gid.y);

        for (int k = -rMax; k <= rMax; ++k) {
            float fk = float(k);
            float4 w = exp(-(fk * fk) * inv2Sig2);
            uint2 c = uint2(uint(clamp(cx + k * p.dirX, 0, maxX)), uint(clamp(cy + k * p.dirY, 0, maxY)));
            acc += srcTex.read(c) * w;
            wSum += w;
        }
        float4 blurred = acc / max(wSum, float4(1e-6f));
        float4 prev = preserveTex.read(gid);
        float4 outV = float4(
            ((p.channelMask & 1u) != 0u) ? blurred.r : prev.r,
            ((p.channelMask & 2u) != 0u) ? blurred.g : prev.g,
            ((p.channelMask & 4u) != 0u) ? blurred.b : prev.b,
            ((p.channelMask & 8u) != 0u) ? blurred.a : prev.a
        );
        dstTex.write(outV, gid);
    }

    kernel void v18PrepassPostSculpt(
        texture2d<float, access::sample> srcTex       [[texture(0)]],
        texture2d<float, access::read>   globalMapsIn [[texture(1)]],
        texture2d<float, access::write>  lMidOut      [[texture(2)]],
        texture2d<float, access::write>  bloomSrcOut  [[texture(3)]],
        constant V18FrameUniforms& frame              [[buffer(0)]],
        constant V18StockUniforms& stock              [[buffer(1)]],
        constant PrepassParams& pp                    [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= pp.preW || int(gid.y) >= pp.preH) return;
        constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 uv = (float2(gid) + 0.5f) / float2(float(pp.preW), float(pp.preH));
        float3 raw = sanitizeLinearRGB(srcTex.sample(s, uv).rgb);
        float3 linSRGB = (pp.isLinearSRGB != 0)
            ? containLinearSRGB(raw)
            : containLinearSRGB(sanitizeLinearRGB(rec2020ToLinearSRGB(raw)));
        float4 gm = globalMapsIn.read(gid);
        float3 xSculpted = v18UpstreamSculpted(linSRGB, gm, frame);
        float3 hiEx = max(min(xSculpted, float3(1.0f)) - float3(0.74f), float3(0.0f));
        float3 lab = v18UpstreamOKLab(v18HighlightKnee(xSculpted, frame.userAdjust.y), frame, stock);
        lMidOut.write(float4(gm.r, lab.x, gm.b, gm.a), gid);
        bloomSrcOut.write(float4(hiEx, 1.0f), gid);
    }

    kernel void v18DualBloomBlurH(
        texture2d<float, access::read>  srcTex     [[texture(0)]],
        texture2d<float, access::write> narrowHOut [[texture(1)]],
        texture2d<float, access::write> wideHOut   [[texture(2)]],
        constant DualBloomParams& p                [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.width || int(gid.y) >= p.height) return;
        int maxX = p.width - 1;
        int cx = int(gid.x);
        int rN = clamp(p.radNarrow, 1, 16);
        int rW = clamp(p.radWide, 1, 24);
        float invN = 0.5f / max(p.sigNarrow * p.sigNarrow, 1e-4f);
        float invW = 0.5f / max(p.sigWide * p.sigWide, 1e-4f);

        float3 accN = float3(0.0f);
        float wSumN = 0.0f;
        float3 accW = float3(0.0f);
        float wSumW = 0.0f;

        for (int k = -rW; k <= rW; ++k) {
            float fk = float(k);
            float fk2 = fk * fk;
            uint2 c = uint2(uint(clamp(cx + k, 0, maxX)), gid.y);
            float3 v = srcTex.read(c).rgb;
            float ww = exp(-fk2 * invW);
            accW += v * ww;
            wSumW += ww;
            if (abs(k) <= rN) {
                float wn = exp(-fk2 * invN);
                accN += v * wn;
                wSumN += wn;
            }
        }
        narrowHOut.write(float4(accN / max(wSumN, 1e-6f), 1.0f), gid);
        wideHOut.write(float4(accW / max(wSumW, 1e-6f), 1.0f), gid);
    }

    kernel void v18DualBloomBlurVCombine(
        texture2d<float, access::read>  narrowHIn   [[texture(0)]],
        texture2d<float, access::read>  wideHIn     [[texture(1)]],
        texture2d<float, access::write> bloomHalOut [[texture(2)]],
        constant DualBloomParams& p                 [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= p.width || int(gid.y) >= p.height) return;
        int maxY = p.height - 1;
        int cy = int(gid.y);
        int rN = clamp(p.radNarrow, 1, 16);
        int rW = clamp(p.radWide, 1, 24);
        float invN = 0.5f / max(p.sigNarrow * p.sigNarrow, 1e-4f);
        float invW = 0.5f / max(p.sigWide * p.sigWide, 1e-4f);

        float3 accN = float3(0.0f);
        float wSumN = 0.0f;
        float3 accW = float3(0.0f);
        float wSumW = 0.0f;

        for (int k = -rW; k <= rW; ++k) {
            float fk = float(k);
            float fk2 = fk * fk;
            uint2 c = uint2(gid.x, uint(clamp(cy + k, 0, maxY)));
            float ww = exp(-fk2 * invW);
            accW += wideHIn.read(c).rgb * ww;
            wSumW += ww;
            if (abs(k) <= rN) {
                float wn = exp(-fk2 * invN);
                accN += narrowHIn.read(c).rgb * wn;
                wSumN += wn;
            }
        }
        float3 narrow = accN / max(wSumN, 1e-6f);
        float3 wide = accW / max(wSumW, 1e-6f);
        float hb = p.halBoost;
        float3 hal = float3(1.0f, 0.28f, 0.05f) * (0.085f * wide + 0.042f * narrow) * hb + 0.025f * narrow * hb;
        bloomHalOut.write(float4(hal, 1.0f), gid);
    }

    // =========================================================================
    // Phase 1b Main Grading Kernels
    // =========================================================================

    kernel void v18SystemCGradeTile(
        texture2d<float, access::read>   inR20         [[texture(0)]],
        texture2d<float, access::sample> globalMapsTex [[texture(1)]],
        texture2d<float, access::sample> bloomHalTex   [[texture(2)]],
        texture2d<float, access::write>  outDispP3     [[texture(3)]],
        constant V18FrameUniforms& frame               [[buffer(0)]],
        constant V18StockUniforms& stock               [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= frame.tileCrop.z || gid.y >= frame.tileCrop.w) return;
        constexpr sampler linSamp(coord::normalized, address::clamp_to_edge, filter::linear);

        uint gx = frame.tileGeom.z + gid.x;
        uint gy = frame.tileGeom.w + gid.y;
        float2 globalUV = (float2(float(gx), float(gy)) + 0.5f) / float2(float(max(frame.tileGeom.x, 1u)), float(max(frame.tileGeom.y, 1u)));

        int cx = int(frame.tileCrop.x + gid.x);
        int cy = int(frame.tileCrop.y + gid.y);
        int maxX = int(inR20.get_width()) - 1;
        int maxY = int(inR20.get_height()) - 1;

        float3 rawCenter = sanitizeLinearRGB(inR20.read(uint2(uint(clamp(cx, 0, maxX)), uint(clamp(cy, 0, maxY)))).rgb);

        // Native Display P3 Neutral fast-path: direct Rec.2020 -> Linear Display P3 -> Display P3 OETF
        // (zero sRGB clip, zero shadow crush, zero Print Engine/OKLab/halation/grain/double-knee)
        if ((frame.flagsAndSeed.y & kFlagIsNeutral) != 0u) {
            bool needsLocalMaps = (abs(frame.resolved0.w) > 1e-4f) || ((frame.flagsAndSeed.y & kFlagHasSkyMask) != 0u);
            float4 gmNeutral = needsLocalMaps ? globalMapsTex.sample(linSamp, globalUV) : float4(0.0f);
            float3 linP3 = rec2020ToLinearP3(rawCenter);
            float3 dispP3 = v18NeutralDisplayP3(linP3, gmNeutral, frame);
            outDispP3.write(float4(dispP3, 1.0f), gid);
            return;
        }

        float4 gm = globalMapsTex.sample(linSamp, globalUV);
        float3 bloomHal = bloomHalTex.sample(linSamp, globalUV).rgb;
        float3 centerLin = containLinearSRGB(sanitizeLinearRGB(rec2020ToLinearSRGB(rawCenter)));

        float dFine = 0.0f;
        if ((frame.flagsAndSeed.y & kFlagEnableClarityAcutance) != 0u) {
            float lCenter = v18FineLumaProxy(centerLin, gm, frame);
            float lBlur = 0.0f;
            const float kW[3] = { 1.0f, 2.0f, 1.0f };
            for (int dy = -1; dy <= 1; ++dy) {
                int sy = clamp(cy + dy, 0, maxY);
                float wy = kW[dy + 1];
                for (int dx = -1; dx <= 1; ++dx) {
                    float w = wy * kW[dx + 1];
                    float lVal;
                    if (dx == 0 && dy == 0) {
                        lVal = lCenter;
                    } else {
                        int sx = clamp(cx + dx, 0, maxX);
                        float3 rawNb = sanitizeLinearRGB(inR20.read(uint2(uint(sx), uint(sy))).rgb);
                        float3 nbLin = containLinearSRGB(sanitizeLinearRGB(rec2020ToLinearSRGB(rawNb)));
                        lVal = v18FineLumaProxy(nbLin, gm, frame);
                    }
                    lBlur += w * lVal;
                }
            }
            lBlur *= (1.0f / 16.0f);
            dFine = lCenter - lBlur;
        }

        float3 dispP3 = v18GradePixel(centerLin, dFine, gm, bloomHal, gx, gy, frame, stock);
        outDispP3.write(float4(dispP3, 1.0f), gid);
    }

    // Single-pass stateless 120Hz Neutral Passthrough Metal Viewfinder -> Display P3
    // - Anti-ringing 4x4 Catmull-Rom (B=0, C=0.5, clamped to local 2x2 [min, max]) on luma when
    //   cropFactor > 1.02 or oriented source luma resolution differs from output drawable by >2%.
    // - Hardware bilinear on half-res 4:2:0 chroma (avoids chroma ringing, < 0.6ms @ 120Hz).
    // - Subtle zero-halo preview-only optical micro-acutance match (amount = 0.12) on Display P3
    //   preview luma/RGB when sharp sampling is active, smoothly gated off in near-black shadows.
    kernel void vfNeutralPassthrough(
        texture2d<float, access::sample> vfTex0       [[texture(0)]],
        texture2d<float, access::sample> vfTex1       [[texture(1)]],
        texture2d<float, access::write>  outDrawable  [[texture(2)]],
        constant NeutralViewfinderParams& p           [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.outW || gid.y >= p.outH) return;
        constexpr sampler linSamp(coord::normalized, address::clamp_to_edge, filter::linear);
        constexpr sampler ptSamp(coord::pixel, address::clamp_to_edge, filter::nearest);

        float2 outSize = float2(float(max(p.outW, 1u)), float(max(p.outH, 1u)));
        float2 outUV = (float2(gid) + 0.5f) / outSize;
        float safeCrop = max(1.0f, p.cropFactor);
        float2 srcUV = vfOutputToSrcUV(outUV, p.srcW, p.srcH, p.outW, p.outH, safeCrop);

        float2 texSize = float2(float(max(vfTex0.get_width(), 1u)), float(max(vfTex0.get_height(), 1u)));
        bool rotateRight = (texSize.x > texSize.y);
        float rotW = rotateRight ? texSize.y : texSize.x;
        float rotH = rotateRight ? texSize.x : texSize.y;
        bool resDiffers = (abs(rotW - outSize.x) > 0.02f * outSize.x) ||
                          (abs(rotH - outSize.y) > 0.02f * outSize.y);
        bool needsSharpSampling = (safeCrop > 1.02f) || resDiffers;

        float3 sig;
        float ySharpNorm = 0.0f;
        float yBlurNorm = 0.0f;
        bool hasSharpLumaDetail = false;

        if (p.isBiPlanarYUV != 0u) {
            float y;
            float yBlur = 0.0f;
            if (needsSharpSampling) {
                // Anti-ringing 4x4 Catmull-Rom (B=0, C=0.5) with exact pixel-center coordinates
                float2 pos = srcUV * texSize - 0.5f;
                float2 fPos = floor(pos);
                float2 f = pos - fPos;
                float fx = f.x, fy = f.y;
                float fx2 = fx * fx, fx3 = fx2 * fx;
                float fy2 = fy * fy, fy3 = fy2 * fy;

                float wx[4] = {
                    -0.5f * fx + fx2 - 0.5f * fx3,
                     1.0f - 2.5f * fx2 + 1.5f * fx3,
                     0.5f * fx + 2.0f * fx2 - 1.5f * fx3,
                    -0.5f * fx2 + 0.5f * fx3
                };
                float wy[4] = {
                    -0.5f * fy + fy2 - 0.5f * fy3,
                     1.0f - 2.5f * fy2 + 1.5f * fy3,
                     0.5f * fy + 2.0f * fy2 - 1.5f * fy3,
                    -0.5f * fy2 + 0.5f * fy3
                };

                // Shift-invariant sigma=1.0 Gaussian weights over the same 4x4 taps (zero extra fetches).
                // Factoring out exp(-0.5 * f^2) (cancels on normalization) cuts 8 exp() calls to 2 per pixel.
                float ex = exp(fx);
                float ey = exp(fy);
                float gx[4] = {
                    0.60653066f / ex,
                    1.0f,
                    0.60653066f * ex,
                    0.13533528f * ex * ex
                };
                float gy[4] = {
                    0.60653066f / ey,
                    1.0f,
                    0.60653066f * ey,
                    0.13533528f * ey * ey
                };
                float sumGx = gx[0] + gx[1] + gx[2] + gx[3];
                float sumGy = gy[0] + gy[1] + gy[2] + gy[3];
                float invSumG = 1.0f / max(sumGx * sumGy, 1e-6f);

                float acc = 0.0f;
                float blurAcc = 0.0f;
                float min2x2 = 1e9f;
                float max2x2 = -1e9f;
                for (int j = 0; j < 4; ++j) {
                    float py = fPos.y + float(j - 1) + 0.5f;
                    float rowAcc = 0.0f;
                    float rowBlur = 0.0f;
                    for (int i = 0; i < 4; ++i) {
                        float px = fPos.x + float(i - 1) + 0.5f;
                        float s = vfTex0.sample(ptSamp, float2(px, py)).r;
                        rowAcc += s * wx[i];
                        rowBlur += s * gx[i];
                        if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
                            min2x2 = min(min2x2, s);
                            max2x2 = max(max2x2, s);
                        }
                    }
                    acc += rowAcc * wy[j];
                    blurAcc += rowBlur * gy[j];
                }
                y = clamp(acc, min2x2, max2x2);
                yBlur = blurAcc * invSumG;
                hasSharpLumaDetail = true;
            } else {
                y = vfTex0.sample(linSamp, srcUV).r;
                yBlur = y;
            }

            float2 cbcr = vfTex1.sample(linSamp, srcUV).rg - 0.5f;
            if (p.videoRange == 1u) {
                if (p.is10Bit != 0u) {
                    y     = max(0.0f, (y     - (64.0f / 1023.0f)) * (1023.0f / 876.0f));
                    yBlur = max(0.0f, (yBlur - (64.0f / 1023.0f)) * (1023.0f / 876.0f));
                    cbcr *= (1023.0f / 896.0f);
                } else {
                    y     = max(0.0f, (y     - (16.0f / 255.0f)) * (255.0f / 219.0f));
                    yBlur = max(0.0f, (yBlur - (16.0f / 255.0f)) * (255.0f / 219.0f));
                    cbcr *= (255.0f / 224.0f);
                }
            }
            ySharpNorm = y;
            yBlurNorm = yBlur;

            uint mat = p.videoMatrix;
            float kr = (mat == 1u) ? 0.299f : ((mat == 2u) ? 0.2627f : 0.2126f);
            float kb = (mat == 1u) ? 0.114f : ((mat == 2u) ? 0.0593f : 0.0722f);
            float kg = max(1e-4f, 1.0f - kr - kb);
            float r = y + 2.0f * (1.0f - kr) * cbcr.y;
            float b = y + 2.0f * (1.0f - kb) * cbcr.x;
            float g = (y - kr * r - kb * b) / kg;
            sig = float3(r, g, b);
        } else {
            if (needsSharpSampling) {
                float2 pos = srcUV * texSize - 0.5f;
                float2 fPos = floor(pos);
                float2 f = pos - fPos;
                float fx = f.x, fy = f.y;
                float fx2 = fx * fx, fx3 = fx2 * fx;
                float fy2 = fy * fy, fy3 = fy2 * fy;

                float wx[4] = {
                    -0.5f * fx + fx2 - 0.5f * fx3,
                     1.0f - 2.5f * fx2 + 1.5f * fx3,
                     0.5f * fx + 2.0f * fx2 - 1.5f * fx3,
                    -0.5f * fx2 + 0.5f * fx3
                };
                float wy[4] = {
                    -0.5f * fy + fy2 - 0.5f * fy3,
                     1.0f - 2.5f * fy2 + 1.5f * fy3,
                     0.5f * fy + 2.0f * fy2 - 1.5f * fy3,
                    -0.5f * fy2 + 0.5f * fy3
                };

                float ex = exp(fx);
                float ey = exp(fy);
                float gx[4] = {
                    0.60653066f / ex,
                    1.0f,
                    0.60653066f * ex,
                    0.13533528f * ex * ex
                };
                float gy[4] = {
                    0.60653066f / ey,
                    1.0f,
                    0.60653066f * ey,
                    0.13533528f * ey * ey
                };
                float sumGx = gx[0] + gx[1] + gx[2] + gx[3];
                float sumGy = gy[0] + gy[1] + gy[2] + gy[3];
                float invSumG = 1.0f / max(sumGx * sumGy, 1e-6f);

                float3 acc = float3(0.0f);
                float3 blurAcc = float3(0.0f);
                float3 min2x2 = float3(1e9f);
                float3 max2x2 = float3(-1e9f);
                for (int j = 0; j < 4; ++j) {
                    float py = fPos.y + float(j - 1) + 0.5f;
                    float3 rowAcc = float3(0.0f);
                    float3 rowBlur = float3(0.0f);
                    for (int i = 0; i < 4; ++i) {
                        float px = fPos.x + float(i - 1) + 0.5f;
                        float3 s = vfTex0.sample(ptSamp, float2(px, py)).rgb;
                        rowAcc += s * wx[i];
                        rowBlur += s * gx[i];
                        if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
                            min2x2 = min(min2x2, s);
                            max2x2 = max(max2x2, s);
                        }
                    }
                    acc += rowAcc * wy[j];
                    blurAcc += rowBlur * gy[j];
                }
                sig = clamp(acc, min2x2, max2x2);
                float3 sigBlur = blurAcc * invSumG;
                ySharpNorm = dot(sig, kLuma709);
                yBlurNorm = dot(sigBlur, kLuma709);
                hasSharpLumaDetail = true;
            } else {
                sig = vfTex0.sample(linSamp, srcUV).rgb;
            }
        }

        float3 outRGB;
        uint prim = p.videoPrimaries;
        uint xfer = p.videoTransfer;
        if (prim == 1u && xfer == 0u) {
            // Display P3 + sRGB transfer: direct passthrough without sRGB gamut clipping
            outRGB = clamp(sig, 0.0f, 1.0f);
        } else if (prim == 1u) {
            float3 linP3 = transferToLinear3(sig, xfer);
            outRGB = srgbOETF(clamp(linP3, 0.0f, 1.0f));
        } else if (prim == 2u) {
            float3 lin2020 = transferToLinear3(sig, xfer);
            float3 linP3 = rec2020ToLinearP3(lin2020);
            outRGB = srgbOETF(clamp(linP3, 0.0f, 1.0f));
        } else {
            float3 lin709 = transferToLinear3(sig, xfer);
            float3 linP3 = linearSRGBToLinearP3(lin709);
            outRGB = srgbOETF(clamp(linP3, 0.0f, 1.0f));
        }

        // Subtle, zero-halo preview-only optical micro-acutance match (Display P3 only; never RAW)
        if (hasSharpLumaDetail) {
            float dSharp;
            float dBlur;
            if (prim == 1u && xfer == 0u) {
                dSharp = clamp(ySharpNorm, 0.0f, 1.0f);
                dBlur  = clamp(yBlurNorm,  0.0f, 1.0f);
            } else {
                dSharp = srgbOETF1(clamp(transferToLinear1(ySharpNorm, xfer), 0.0f, 1.0f));
                dBlur  = srgbOETF1(clamp(transferToLinear1(yBlurNorm,  xfer), 0.0f, 1.0f));
            }
            float dispLuma = dot(outRGB, float3(0.22897f, 0.69174f, 0.07929f));
            float shadowGate = smoothstep(0.04f, 0.16f, dispLuma);
            float hiGate = 1.0f - smoothstep(0.88f, 0.99f, dispLuma);
            float rawDelta = 0.12f * (dSharp - dBlur);
            const float kMaxUsmHalo = 0.035f;
            float usm = (rawDelta / (1.0f + abs(rawDelta) / kMaxUsmHalo)) * (shadowGate * hiGate);
            outRGB = clamp(outRGB + float3(usm), 0.0f, 1.0f);
        }

        outRGB = select(float3(0.0f), outRGB, isfinite(outRGB));
        outDrawable.write(float4(outRGB, 1.0f), gid);
    }

    kernel void v18DisplayP3GradeRGBA(
        texture2d<float, access::read>   inTex         [[texture(0)]],
        texture2d<float, access::sample> globalMapsTex [[texture(1)]],
        texture2d<float, access::sample> bloomHalTex   [[texture(2)]],
        texture2d<float, access::write>  outTex        [[texture(3)]],
        constant V18FrameUniforms& frame               [[buffer(0)]],
        constant V18StockUniforms& stock               [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= frame.tileCrop.z || gid.y >= frame.tileCrop.w) return;
        constexpr sampler linSamp(coord::normalized, address::clamp_to_edge, filter::linear);

        float2 outSize = float2(float(max(frame.tileCrop.z, 1u)), float(max(frame.tileCrop.w, 1u)));
        float2 uv = (float2(gid) + 0.5f) / outSize;
        int maxX = int(inTex.get_width()) - 1;
        int maxY = int(inTex.get_height()) - 1;
        int cx = clamp(int(gid.x), 0, maxX);
        int cy = clamp(int(gid.y), 0, maxY);

        float3 rawP3 = srgbEOTF(clamp(inTex.read(uint2(uint(cx), uint(cy))).rgb, 0.0f, 1.0f));
        if ((frame.flagsAndSeed.y & kFlagIsNeutral) != 0u) {
            float3 dispP3 = v18NeutralDisplayP3(rawP3, float4(0.0f), frame);
            outTex.write(float4(dispP3, 1.0f), gid);
            return;
        }

        float4 gm = globalMapsTex.sample(linSamp, uv);
        float3 bloomHal = bloomHalTex.sample(linSamp, uv).rgb;
        float3 centerLin = containLinearSRGB(linearP3ToLinearSRGB(rawP3));
        float dFine = 0.0f;
        if ((frame.flagsAndSeed.y & kFlagEnableClarityAcutance) != 0u) {
            float lCenter = v18FineLumaProxy(centerLin, gm, frame);
            float lBlur = 0.0f;
            const float kW[3] = { 1.0f, 2.0f, 1.0f };
            for (int dy = -1; dy <= 1; ++dy) {
                int sy = clamp(cy + dy, 0, maxY);
                float wy = kW[dy + 1];
                for (int dx = -1; dx <= 1; ++dx) {
                    float w = wy * kW[dx + 1];
                    float lVal;
                    if (dx == 0 && dy == 0) {
                        lVal = lCenter;
                    } else {
                        int sx = clamp(cx + dx, 0, maxX);
                        float3 nbLin = containLinearSRGB(linearP3ToLinearSRGB(srgbEOTF(clamp(inTex.read(uint2(uint(sx), uint(sy))).rgb, 0.0f, 1.0f))));
                        lVal = v18FineLumaProxy(nbLin, gm, frame);
                    }
                    lBlur += w * lVal;
                }
            }
            lBlur *= (1.0f / 16.0f);
            dFine = lCenter - lBlur;
        }

        // Override globalMaps.g with local L when running fallback without Phase 1a pre-pass
        float4 gmFallback = float4(gm.r, linearSRGBToOKLab(v18HighlightKnee(v18UpstreamSculpted(centerLin, gm, frame), frame.userAdjust.y)).x, gm.b, gm.a);
        float3 dispP3 = v18GradePixel(centerLin, dFine, gmFallback, bloomHal, gid.x, gid.y, frame, stock);
        outTex.write(float4(dispP3, 1.0f), gid);
    }

    kernel void v18PrintEngineUnitTest(
        device const float4* inSRGB   [[buffer(0)]],
        device float4*       outSRGB  [[buffer(1)]],
        constant V18StockUniforms& stock [[buffer(2)]],
        constant uint&       count    [[buffer(3)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid >= count) return;
        float3 res = v18ApplyPrintEngine(inSRGB[gid].rgb, stock);
        outSRGB[gid] = float4(res, 1.0f);
    }
    """

    // MARK: - Pure-Metal Runtime & Bounded Texture Pools

    private final class MetalRuntime {
        static let shared: MetalRuntime? = MetalRuntime()

        let device: MTLDevice
        let queue: MTLCommandQueue
        let previewQueue: MTLCommandQueue
        let snapshotQueue: MTLCommandQueue
        let stripQueue: MTLCommandQueue
        let displayCIQueue: MTLCommandQueue
        /// Dedicated `.RGBAh` CIContext exclusively for Phase 2 true 10-bit Display P3 HEIF export.
        let ciExportHEIF10: CIContext
        /// Dedicated Display P3 CIContext bound strictly to `displayCIQueue` (zero cross-queue race!).
        let ciDisplayP3: CIContext
        let displayCILock = NSLock()

        let pPrepassBase: MTLComputePipelineState
        let pSeparableBlur4: MTLComputePipelineState
        let pPrepassPostSculpt: MTLComputePipelineState
        let pDualBloomBlurH: MTLComputePipelineState
        let pDualBloomBlurVCombine: MTLComputePipelineState
        let pSystemC: MTLComputePipelineState
        let pNeutralViewfinder: MTLComputePipelineState
        let pDisplayRGBA: MTLComputePipelineState
        let pPrintUnitTest: MTLComputePipelineState

        let dummyTexture2D: MTLTexture
        let dummyGlobalMaps: MTLTexture
        let dummyMaskR16: MTLTexture
        let textureCache: CVMetalTextureCache?
        let textureCacheLock = NSLock()
        let vfInFlight = DispatchSemaphore(value: 3)
        let stillLock = NSLock()

        private let vfFrameCountLock = NSLock()
        private var vfFrameCount: UInt64 = 0

        private let tileLock = NSLock()
        private var linearTileTex: MTLTexture?
        private var outRGBA8Tex: MTLTexture?
        private var outRGBA16Tex: MTLTexture?

        private init?() {
            guard V18StockUniforms.verifyMetalLayout(),
                  V18FrameUniforms.verifyMetalLayout(),
                  OpticalPhysicsConfig.verifyMetalLayout(),
                  NeutralViewfinderParams.verifyMetalLayout() else {
                DefinitiveGradingEngine.log.error("V18 Swift/Metal uniform layout verification failed")
                return nil
            }
            guard let dev = DefinitiveTechnicalIQEngine.sharedDevice ?? MTLCreateSystemDefaultDevice(),
                  let q = DefinitiveTechnicalIQEngine.sharedCommandQueue ?? dev.makeCommandQueue(),
                  let pq = dev.makeCommandQueue(),
                  let sq = dev.makeCommandQueue(),
                  let stq = dev.makeCommandQueue(),
                  let dcq = dev.makeCommandQueue(),
                  let eq = dev.makeCommandQueue() else { return nil }
            self.device = dev
            self.queue = q
            self.previewQueue = pq
            self.snapshotQueue = sq
            self.stripQueue = stq
            self.displayCIQueue = dcq
            self.ciExportHEIF10 = CIContext(mtlCommandQueue: eq, options: [
                .workingColorSpace: DefinitiveGradingEngine.outputDisplayP3,
                .workingFormat: CIFormat.RGBAh,
                .cacheIntermediates: false,
            ])
            self.ciDisplayP3 = CIContext(mtlCommandQueue: dcq, options: [
                .workingColorSpace: DefinitiveGradingEngine.outputDisplayP3,
                .cacheIntermediates: false,
            ])

            let functionNames = [
                "v18PrepassBase",
                "v18SeparableBlur4",
                "v18PrepassPostSculpt",
                "v18DualBloomBlurH",
                "v18DualBloomBlurVCombine",
                "v18SystemCGradeTile",
                "vfNeutralPassthrough",
                "v18DisplayP3GradeRGBA",
                "v18PrintEngineUnitTest",
            ]
            guard let pipelines = MetalPipelineCache.loadComputePipelines(
                device: dev,
                engineID: "SysCGrading",
                mslSource: DefinitiveGradingEngine.metalSource,
                functionNames: functionNames
            ),
            let pPrepassBase                 = pipelines["v18PrepassBase"],
            let pSeparableBlur4              = pipelines["v18SeparableBlur4"],
            let pPrepassPostSculpt           = pipelines["v18PrepassPostSculpt"],
            let pDualBloomBlurH              = pipelines["v18DualBloomBlurH"],
            let pDualBloomBlurVCombine       = pipelines["v18DualBloomBlurVCombine"],
            let pSystemC                     = pipelines["v18SystemCGradeTile"],
            let pNeutralViewfinder           = pipelines["vfNeutralPassthrough"],
            let pDisplayRGBA                 = pipelines["v18DisplayP3GradeRGBA"],
            let pPrintUnitTest               = pipelines["v18PrintEngineUnitTest"] else {
                DefinitiveGradingEngine.log.error("V18 System C Metal pipeline cache load failed")
                Task { @MainActor in DefinitiveEngineStatus.shared.reportError("V18 Metal compile failed") }
                return nil
            }
            self.pPrepassBase                 = pPrepassBase
            self.pSeparableBlur4              = pSeparableBlur4
            self.pPrepassPostSculpt           = pPrepassPostSculpt
            self.pDualBloomBlurH              = pDualBloomBlurH
            self.pDualBloomBlurVCombine       = pDualBloomBlurVCombine
            self.pSystemC                     = pSystemC
            self.pNeutralViewfinder           = pNeutralViewfinder
            self.pDisplayRGBA                 = pDisplayRGBA
            self.pPrintUnitTest               = pPrintUnitTest

            let d2 = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: 1, height: 1, mipmapped: false)
            d2.usage = [.shaderRead]; d2.storageMode = .shared
            guard let dummy2D = dev.makeTexture(descriptor: d2),
                  let dummyGM = dev.makeTexture(descriptor: d2) else { return nil }
            let zeroRGBA: [UInt16] = [0, 0, 0, 0]
            zeroRGBA.withUnsafeBytes { ptr in
                dummy2D.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: ptr.baseAddress!, bytesPerRow: 8)
            }
            let neutralGM: [UInt16] = [
                Float16(0.18).bitPattern,
                Float16(0.50).bitPattern,
                Float16(0.0).bitPattern,
                Float16(0.0).bitPattern,
            ]
            neutralGM.withUnsafeBytes { ptr in
                dummyGM.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: ptr.baseAddress!, bytesPerRow: 8)
            }
            self.dummyTexture2D = dummy2D
            self.dummyGlobalMaps = dummyGM

            let dm = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float, width: 1, height: 1, mipmapped: false)
            dm.usage = [.shaderRead]; dm.storageMode = .shared
            guard let dummyR16 = dev.makeTexture(descriptor: dm) else { return nil }
            let zeroR16: [UInt16] = [0]
            zeroR16.withUnsafeBytes { ptr in
                dummyR16.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: ptr.baseAddress!, bytesPerRow: 2)
            }
            self.dummyMaskR16 = dummyR16

            var tc: CVMetalTextureCache?
            CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, dev, nil, &tc)
            self.textureCache = tc
        }

        func acquireLinearTile(width w: Int, height h: Int) -> MTLTexture? {
            tileLock.withLock {
                if let t = linearTileTex, t.width == w, t.height == h { return t }
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
                d.usage = [.shaderRead, .shaderWrite, .renderTarget]; d.storageMode = .private
                linearTileTex = device.makeTexture(descriptor: d)
                return linearTileTex
            }
        }

        func acquireOutRGBA8(width w: Int, height h: Int) -> MTLTexture? {
            tileLock.withLock {
                if let t = outRGBA8Tex, t.width >= w, t.height >= h { return t }
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false)
                d.usage = [.shaderRead, .shaderWrite]; d.storageMode = .shared
                outRGBA8Tex = device.makeTexture(descriptor: d)
                return outRGBA8Tex
            }
        }

        func acquireOutRGBA16(width w: Int, height h: Int) -> MTLTexture? {
            tileLock.withLock {
                if let t = outRGBA16Tex, t.width >= w, t.height >= h { return t }
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Unorm, width: w, height: h, mipmapped: false)
                d.usage = [.shaderRead, .shaderWrite]; d.storageMode = .shared
                outRGBA16Tex = device.makeTexture(descriptor: d)
                return outRGBA16Tex
            }
        }

        func flushTextureCachePeriodicallyIfNeeded() {
            guard let tc = textureCache else { return }
            let shouldFlush: Bool = vfFrameCountLock.withLock {
                vfFrameCount &+= 1
                return (vfFrameCount & 15) == 0
            }
            if shouldFlush {
                textureCacheLock.withLock {
                    CVMetalTextureCacheFlush(tc, 0)
                }
            }
        }

        func purgeTilePool() {
            tileLock.withLock {
                linearTileTex = nil
                outRGBA8Tex = nil
                outRGBA16Tex = nil
            }
            if let tc = textureCache {
                textureCacheLock.withLock {
                    CVMetalTextureCacheFlush(tc, 0)
                }
            }
        }
    }
}
