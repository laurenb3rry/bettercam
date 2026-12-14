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

    /// Shared unified 12 Hz async v18 grading planner driving the live viewfinder.
    static let sharedPlanner = LiveGradingPlanner()

    static func warm() {
        DispatchQueue.global(qos: .userInitiated).async {
            _ = sharedPlanner
            guard MetalRuntime.shared != nil else { return }
            Task { @MainActor in
                DefinitiveEngineStatus.shared.updateLUTSource("V18 METAL")
                DefinitiveEngineStatus.shared.clearError()
            }
        }
    }

    static func purgeMemory() {
        stillMaskLock.withLock { stillMaskLRU.removeAll() }
        MetalRuntime.shared?.purgeTilePool()
    }

    static func notifyLensOrGenerationChange(newGeneration: Int, look: DefinitiveLookID) {
        sharedPlanner.onLensOrGenerationChange(newGeneration: newGeneration, look: look)
        MetalRuntime.shared?.invalidateGradedRing()
    }

    static func notifyLookChange(to look: DefinitiveLookID) {
        sharedPlanner.resetForLookChange(to: look)
    }

    static func setZoomActive(_ active: Bool, now: CFTimeInterval = ProcessInfo.processInfo.systemUptime) {
        sharedPlanner.setZoomActive(active, now: now)
    }

    static func noteZoomScrub(now: CFTimeInterval = ProcessInfo.processInfo.systemUptime) {
        sharedPlanner.noteZoomScrub(now: now)
    }

    static func setLensSwitchFrozen(_ frozen: Bool, now: CFTimeInterval = ProcessInfo.processInfo.systemUptime) {
        sharedPlanner.setLensSwitchFrozen(frozen, now: now)
    }

    /// Zero-copy pin of the latest completed graded viewfinder ring texture as the outgoing
    /// lens-switch zoom-bridge source (zero extra GPU copy; stays alive across generation change).
    @discardableResult
    static func captureOutgoingViewfinderBridgeFrame() -> Bool {
        MetalRuntime.shared?.captureOutgoingBridgeFrame() ?? false
    }

    /// Releases the pinned outgoing lens-switch zoom-bridge texture back to the graded ring pool.
    static func clearOutgoingViewfinderBridgeFrame() {
        MetalRuntime.shared?.clearOutgoingBridgeFrame()
    }

    static func hasOutgoingViewfinderBridgeFrame() -> Bool {
        MetalRuntime.shared?.hasOutgoingBridgeFrame() ?? false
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

        let enc = videoEncoding
        return V18FrameUniforms(
            resolved0: SIMD4<Float>(k.ev, k.contrast, k.pivot, k.shLift),
            resolved1: SIMD4<Float>(k.wbTemp, k.skyND, k.depthNF, k.subjWin),
            resolved2: SIMD4<Float>(k.midVib, k.subDens, state.nightCleanMud, state.halBoost),
            resolved3: SIMD4<Float>(state.twiArchEV, state.fgKeyEV, state.darkK, state.padColor),
            userAdjust: SIMD4<Float>(Float(userSaturation), Float(userHighlights), state.padTone, viewfinderContrastScale),
            vfTransform: SIMD4<Float>(cropFactor, srcW, srcH, 0.0),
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

    // MARK: - Live Viewfinder Frame Bridge (12 Hz Async via Shared LiveGradingPlanner)

    private struct PreviewFrameHold: @unchecked Sendable {
        let buffer: CVPixelBuffer
        var lumaTex: CVMetalTexture?
        var chromaTex: CVMetalTexture?
        var extraTextures: [MTLTexture]
    }

    private final class ViewfinderFrameBridge {
        private let lock = NSLock()
        private let queue = DispatchQueue(label: "bettercam.v18.vf.planner", qos: .utility)
        private let planner: LiveGradingPlanner
        private var busy = false
        private var lastDispatch: TimeInterval = 0
        private var hasSampled = false
        private var lastLookID: String = ""
        private var lastObservedUnfreezeEpoch: UInt64 = 0

        init(planner: LiveGradingPlanner) {
            self.planner = planner
            self.lastObservedUnfreezeEpoch = planner.currentLensSwitchUnfreezeEpoch()
        }

        func snapshotState(for look: DefinitiveLookID) -> (state: V18GradingState, solvedUserEV: Float, masks: V18ProxyMasks, maskEpoch: UInt64) {
            planner.snapshotState(for: look)
        }

        func needsSyncIngest(for look: DefinitiveLookID) -> Bool {
            lock.withLock { !hasSampled || lastLookID != look.rawValue }
        }

        func ingestSynchronously(
            pixelBuffer: CVPixelBuffer,
            crop: Double,
            look: DefinitiveLookID,
            padTone: Float,
            padColor: Float,
            userEV: Double = 0.0,
            captureBiasEV: Double = 0.0
        ) {
            processFrame(
                pixelBuffer: pixelBuffer,
                crop: crop,
                look: look,
                padTone: padTone,
                padColor: padColor,
                userEV: userEV,
                captureBiasEV: captureBiasEV,
                forceImmediate: true
            )
        }

        func ingestIfDue(
            pixelBuffer: CVPixelBuffer,
            crop: Double,
            look: DefinitiveLookID,
            padTone: Float,
            padColor: Float,
            userEV: Double = 0.0,
            captureBiasEV: Double = 0.0
        ) {
            let now = ProcessInfo.processInfo.systemUptime
            let interval = 1.0 / LiveGradingPlanner.defaultTargetHz
            let lensSwitchFrozen = planner.isLensSwitchFreezeActive()
            if lensSwitchFrozen { return }
            let unfreezeEpoch = planner.currentLensSwitchUnfreezeEpoch()
            let zoomFrozen = planner.isZoomFrozen(now: now)
            let (run, lookChanged): (Bool, Bool) = lock.withLock {
                let changed = !hasSampled || lastLookID != look.rawValue
                let justUnfroze = (unfreezeEpoch != lastObservedUnfreezeEpoch)
                if !changed && !justUnfroze && zoomFrozen { return (false, false) }
                guard !busy, changed || justUnfroze || (now - lastDispatch >= interval) else { return (false, false) }
                busy = true
                lastDispatch = now
                lastObservedUnfreezeEpoch = unfreezeEpoch
                return (true, changed)
            }
            guard run else { return }
            let hold = PreviewFrameHold(buffer: pixelBuffer, lumaTex: nil, chromaTex: nil, extraTextures: [])
            queue.async { [weak self] in
                guard let self else { return }
                defer { self.lock.withLock { self.busy = false } }
                self.processFrame(
                    pixelBuffer: hold.buffer,
                    crop: crop,
                    look: look,
                    padTone: padTone,
                    padColor: padColor,
                    userEV: userEV,
                    captureBiasEV: captureBiasEV,
                    forceImmediate: lookChanged
                )
            }
        }

        private static func decodePixelToLinearSRGB(
            sigR: Float, sigG: Float, sigB: Float, enc: VideoColorEncodingV9
        ) -> (r: Float, g: Float, b: Float) {
            let lr = DefinitiveGradingEngine.transferToLinearScalar(max(0, sigR), transfer: enc.transfer)
            let lg = DefinitiveGradingEngine.transferToLinearScalar(max(0, sigG), transfer: enc.transfer)
            let lb = DefinitiveGradingEngine.transferToLinearScalar(max(0, sigB), transfer: enc.transfer)
            var sr: Float, sg: Float, sb: Float
            switch enc.primaries {
            case .rec2020:
                sr =  1.66049100 * lr - 0.58764114 * lg - 0.07284986 * lb
                sg = -0.12455047 * lr + 1.13289990 * lg - 0.00834942 * lb
                sb = -0.01815076 * lr - 0.10057890 * lg + 1.11872966 * lb
            case .displayP3:
                sr =  1.22494018 * lr - 0.22494018 * lg
                sg = -0.04205695 * lr + 1.04205695 * lg
                sb = -0.01963755 * lr - 0.07863604 * lg + 1.09827359 * lb
            case .rec709:
                sr = lr; sg = lg; sb = lb
            }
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
            return (sr, sg, sb)
        }

        private func processFrame(
            pixelBuffer pb: CVPixelBuffer,
            crop: Double,
            look: DefinitiveLookID,
            padTone: Float,
            padColor: Float,
            userEV: Double,
            captureBiasEV: Double,
            forceImmediate: Bool
        ) {
            guard !planner.isLensSwitchFreezeActive() else { return }
            let t0 = ProcessInfo.processInfo.systemUptime
            let enc = VideoColorEncodingV9(pixelBuffer: pb)
            guard CVPixelBufferLockBaseAddress(pb, .readOnly) == kCVReturnSuccess else { return }
            defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }

            let planar = enc.isBiPlanarYUV == 1 && CVPixelBufferGetPlaneCount(pb) >= 2
            let w = planar ? CVPixelBufferGetWidthOfPlane(pb, 0) : CVPixelBufferGetWidth(pb)
            let h = planar ? CVPixelBufferGetHeightOfPlane(pb, 0) : CVPixelBufferGetHeight(pb)
            guard w >= 32, h >= 24,
                  let base0 = planar ? CVPixelBufferGetBaseAddressOfPlane(pb, 0) : CVPixelBufferGetBaseAddress(pb) else { return }
            let bpr0 = planar ? CVPixelBufferGetBytesPerRowOfPlane(pb, 0) : CVPixelBufferGetBytesPerRow(pb)
            let base1 = planar ? CVPixelBufferGetBaseAddressOfPlane(pb, 1) : nil
            let bpr1 = planar ? CVPixelBufferGetBytesPerRowOfPlane(pb, 1) : 0
            let w1 = planar ? CVPixelBufferGetWidthOfPlane(pb, 1) : 0
            let h1 = planar ? CVPixelBufferGetHeightOfPlane(pb, 1) : 0

            let rotateRight = w > h
            let pw = 96
            let ph = 128
            let invCrop = 1.0 / max(1.0, crop)
            let kr: Float = (enc.matrix == .bt601) ? 0.299 : ((enc.matrix == .bt2020) ? 0.2627 : 0.2126)
            let kb: Float = (enc.matrix == .bt601) ? 0.114 : ((enc.matrix == .bt2020) ? 0.0593 : 0.0722)
            let kg: Float = max(1e-4, 1.0 - kr - kb)

            let biasGain: Float = (captureBiasEV.isFinite && abs(captureBiasEV) > 1e-5) ? exp2f(Float(captureBiasEV)) : 1.0
            let safeUserEV: Float = userEV.isFinite ? Float(userEV) : 0.0

            var proxyLinearSRGB = [Float](repeating: 0, count: pw * ph * 4)
            for py in 0..<ph {
                let v = (Double(py) + 0.5) / Double(ph)
                for px in 0..<pw {
                    let u = (Double(px) + 0.5) / Double(pw)
                    let cu = (u - 0.5) * invCrop + 0.5
                    let cv = (v - 0.5) * invCrop + 0.5
                    let su = rotateRight ? cv : cu
                    let sv = rotateRight ? (1.0 - cu) : cv
                    let sx = max(0, min(w - 1, Int(su * Double(w))))
                    let sy = max(0, min(h - 1, Int(sv * Double(h))))

                    let sigR: Float, sigG: Float, sigB: Float
                    if planar, let base1, w1 > 0, h1 > 0 {
                        let cx = max(0, min(w1 - 1, sx / 2))
                        let cy = max(0, min(h1 - 1, sy / 2))
                        var yv: Float, cb: Float, cr: Float
                        if enc.bitDepth == 10 {
                            let yRow = base0.advanced(by: sy * bpr0).assumingMemoryBound(to: UInt16.self)
                            let cRow = base1.advanced(by: cy * bpr1).assumingMemoryBound(to: UInt16.self)
                            yv = Float(yRow[sx]) / 65535.0
                            cb = Float(cRow[cx * 2]) / 65535.0 - 0.5
                            cr = Float(cRow[cx * 2 + 1]) / 65535.0 - 0.5
                            if enc.range == .video {
                                yv = max(0, (yv - 64.0 / 1023.0) * (1023.0 / 876.0))
                                cb *= (1023.0 / 896.0)
                                cr *= (1023.0 / 896.0)
                            }
                        } else {
                            let yRow = base0.advanced(by: sy * bpr0).assumingMemoryBound(to: UInt8.self)
                            let cRow = base1.advanced(by: cy * bpr1).assumingMemoryBound(to: UInt8.self)
                            yv = Float(yRow[sx]) / 255.0
                            cb = Float(cRow[cx * 2]) / 255.0 - 0.5
                            cr = Float(cRow[cx * 2 + 1]) / 255.0 - 0.5
                            if enc.range == .video {
                                yv = max(0, (yv - 16.0 / 255.0) * (255.0 / 219.0))
                                cb *= (255.0 / 224.0)
                                cr *= (255.0 / 224.0)
                            }
                        }
                        sigR = yv + 2.0 * (1.0 - kr) * cr
                        sigB = yv + 2.0 * (1.0 - kb) * cb
                        sigG = (yv - kr * sigR - kb * sigB) / kg
                    } else {
                        let row = base0.advanced(by: sy * bpr0).assumingMemoryBound(to: UInt8.self)
                        let i = sx * 4
                        sigB = Float(row[i]) / 255.0
                        sigG = Float(row[i + 1]) / 255.0
                        sigR = Float(row[i + 2]) / 255.0
                    }

                    let lin = Self.decodePixelToLinearSRGB(sigR: sigR, sigG: sigG, sigB: sigB, enc: enc)
                    let outIdx = (py * pw + px) * 4
                    proxyLinearSRGB[outIdx]     = lin.r * biasGain
                    proxyLinearSRGB[outIdx + 1] = lin.g * biasGain
                    proxyLinearSRGB[outIdx + 2] = lin.b * biasGain
                    proxyLinearSRGB[outIdx + 3] = 1.0
                }
            }

            _ = planner.ingestViewfinderFrameIfDue(
                linearSRGBProxy: proxyLinearSRGB,
                width: pw,
                height: ph,
                pixelBuffer: pb,
                look: look,
                padTone: padTone,
                padColor: padColor,
                userEV: safeUserEV,
                timestamp: t0,
                forceImmediate: forceImmediate
            )

            lock.withLock {
                self.hasSampled = true
                self.lastLookID = look.rawValue
            }
            let ms = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0
            BCPERFLogger.emit(stage: .vfPlanUpdate, ms: ms, width: w, height: h, sampleEvery: 12)
        }
    }

    // MARK: - Live 60fps Async Viewfinder Rendering (Zero waitUntilCompleted!)

    enum SnapshotOrientation: Int32 {
        case portrait = 0       // identity
        case rotate90CW = 1     // landscapeRight (90° CW)
        case rotate180 = 2      // portraitUpsideDown (180°)
        case rotate90CCW = 3    // landscapeLeft (90° CCW)
    }

    #if canImport(QuartzCore)
    static func renderViewfinderAsync(
        pixelBuffer: CVPixelBuffer,
        pts: Double,
        into layer: CAMetalLayer,
        look: DefinitiveLookID,
        cropFactor: Double,
        exposureEV: Double,
        captureBiasEV: Double = 0.0,
        physicalEV100: Float,
        generation: Int = 0,
        padTone: Float = 0.0,
        padColor: Float = 0.0,
        bridgeScale: Float = 1.0,
        crossfadeAlpha: Float = 1.0,
        onFrameTimeMs: ((Double) -> Void)? = nil,
        onComplete: @escaping (Bool) -> Void = { _ in }
    ) {
        _ = pts
        _ = physicalEV100
        let t0 = ProcessInfo.processInfo.systemUptime
        guard let rt = MetalRuntime.shared, rt.vfInFlight.wait(timeout: .now()) == .success else {
            onComplete(false)
            return
        }
        rt.vfBridge.ingestIfDue(
            pixelBuffer: pixelBuffer,
            crop: cropFactor,
            look: look,
            padTone: padTone,
            padColor: padColor,
            userEV: exposureEV,
            captureBiasEV: captureBiasEV
        )
        let snap = rt.vfBridge.snapshotState(for: look)
        let outgoingBridgeTex: MTLTexture? = (crossfadeAlpha < 0.999) ? rt.currentOutgoingBridgeTexture() : nil
        guard let drawable = layer.nextDrawable(),
              let cb = makeViewfinderCommandBuffer(
                pixelBuffer: pixelBuffer,
                outTexture: drawable.texture,
                look: look,
                crop: cropFactor,
                exposureEV: exposureEV,
                captureBiasEV: captureBiasEV,
                padTone: padTone,
                padColor: padColor,
                state: snap.state,
                solvedUserEV: snap.solvedUserEV,
                masks: snap.masks,
                maskEpoch: snap.maskEpoch,
                runtime: rt,
                forSnapshot: false,
                outgoingBridgeTex: outgoingBridgeTex,
                bridgeScale: bridgeScale,
                crossfadeAlpha: crossfadeAlpha
              ) else {
            rt.vfInFlight.signal()
            onComplete(false)
            return
        }
        let outW = drawable.texture.width, outH = drawable.texture.height
        // Zero-cost (< 0.2 ms) GPU blit copy of the already-graded drawable into the 3-slot .private ring buffer
        // BEFORE cb.present(drawable) so shutter press can extract a <=1024px oriented P3 snapshot in < 2 ms
        // and lens switches can zero-copy pin the outgoing graded frame for 120Hz zoom-bridge crossfading!
        var ringWrite: (slot: Int, texture: MTLTexture, epoch: UInt64)? = rt.beginGradedRingWrite(matching: drawable.texture)
        if let rw = ringWrite {
            if let blit = cb.makeBlitCommandEncoder() {
                blit.copy(
                    from: drawable.texture,
                    sourceSlice: 0,
                    sourceLevel: 0,
                    sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                    sourceSize: MTLSize(width: outW, height: outH, depth: 1),
                    to: rw.texture,
                    destinationSlice: 0,
                    destinationLevel: 0,
                    destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
                )
                blit.endEncoding()
            } else {
                rt.finishGradedRingWrite(slot: rw.slot, epoch: rw.epoch, generation: generation, succeeded: false)
                ringWrite = nil
            }
        }
        let committedRingWrite = ringWrite
        cb.present(drawable)
        cb.addCompletedHandler { completedCB in
            let presented = (completedCB.status == .completed)
            if presented {
                SkySegmentationEngine.shared.markFirstViewfinderFrameRendered()
            }
            if let rw = committedRingWrite {
                rt.finishGradedRingWrite(
                    slot: rw.slot,
                    epoch: rw.epoch,
                    generation: generation,
                    succeeded: presented
                )
            }
            rt.vfInFlight.signal()
            let ms = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0
            onFrameTimeMs?(ms)
            BCPERFLogger.emit(stage: .vfFrame, ms: ms, width: outW, height: outH, sampleEvery: 30)
            onComplete(presented)
        }
        cb.commit()
    }

    /// Ultra-lightweight (< 0.25 ms) 120Hz GPU zoom-bridge render of the pinned outgoing graded frame
    /// while a physical camera switch reconfigures `AVCaptureSession` on the background camera queue.
    static func renderViewfinderBridgeOnlyAsync(
        into layer: CAMetalLayer,
        bridgeScale: Float,
        onComplete: @escaping (Bool, Double) -> Void = { _, _ in }
    ) {
        let t0 = ProcessInfo.processInfo.systemUptime
        guard let rt = MetalRuntime.shared,
              let bridgeTex = rt.currentOutgoingBridgeTexture(),
              rt.vfInFlight.wait(timeout: .now()) == .success else {
            onComplete(false, 0.0)
            return
        }
        guard let drawable = layer.nextDrawable(),
              let cb = rt.previewQueue.makeCommandBuffer(),
              let comp = cb.makeComputeCommandEncoder() else {
            rt.vfInFlight.signal()
            onComplete(false, 0.0)
            return
        }
        let outW = drawable.texture.width
        let outH = drawable.texture.height
        var bp = ViewfinderBridgeParams(
            bridgeScale: max(0.35, bridgeScale),
            crossfadeAlpha: 0.0,
            hasBridge: 1
        )
        comp.setComputePipelineState(rt.pViewfinderBridgeZoom)
        comp.setTexture(bridgeTex, index: 0)
        comp.setTexture(drawable.texture, index: 1)
        comp.setBytes(&bp, length: MemoryLayout<ViewfinderBridgeParams>.stride, index: 0)
        comp.dispatchThreads(
            MTLSize(width: outW, height: outH, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
        )
        comp.endEncoding()
        cb.present(drawable)
        cb.addCompletedHandler { completedCB in
            withExtendedLifetime(bridgeTex) {}
            rt.vfInFlight.signal()
            let ms = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0
            onComplete(completedCB.status == .completed, ms)
        }
        cb.commit()
    }
    #endif

    /// Non-blocking `< 2 ms` graded viewfinder snapshot directly from the 2-slot `.bgr10a2Unorm` `.private`
    /// ring buffer via a single-pass bilinear downsample + UV-space rotation compute kernel with
    /// `cb.addCompletedHandler` (ZERO `waitUntilCompleted()`, ZERO `CIContext`, ZERO `sessionQueue` contention).
    static func captureInstantGradedViewfinderSnapshotAsync(
        maxSide: Int = 1024,
        orientation: SnapshotOrientation = .portrait,
        expectedGeneration: Int? = nil,
        maxAgeSeconds: TimeInterval = 1.5,
        completion: @escaping (CGImage?) -> Void
    ) {
        guard maxSide > 0, let rt = MetalRuntime.shared else {
            completion(nil)
            return
        }
        guard let ring = rt.acquireGradedRingRead(expectedGeneration: expectedGeneration, maxAgeSeconds: maxAgeSeconds) else {
            completion(nil)
            return
        }

        let inW = ring.texture.width
        let inH = ring.texture.height
        let longEdge = max(inW, inH)
        guard longEdge > 0 else {
            rt.releaseGradedRingRead(slot: ring.slot)
            completion(nil)
            return
        }

        let scale = min(1.0, Double(maxSide) / Double(longEdge))
        let swapsAxes = (orientation == .rotate90CW || orientation == .rotate90CCW)
        let outW = max(1, Int((Double(swapsAxes ? inH : inW) * scale).rounded()))
        let outH = max(1, Int((Double(swapsAxes ? inW : inH) * scale).rounded()))

        let outDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: outW, height: outH, mipmapped: false
        )
        outDesc.usage = [.shaderWrite]
        outDesc.storageMode = .shared
        guard let outTex = rt.device.makeTexture(descriptor: outDesc),
              let cb = rt.snapshotQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else {
            rt.releaseGradedRingRead(slot: ring.slot)
            completion(nil)
            return
        }

        var params = DownsampleSnapshotParams(
            outW: UInt32(outW),
            outH: UInt32(outH),
            orientationMode: orientation.rawValue
        )
        enc.setComputePipelineState(rt.pDownsampleSnapshot)
        enc.setTexture(ring.texture, index: 0)
        enc.setTexture(outTex, index: 1)
        enc.setBytes(&params, length: MemoryLayout<DownsampleSnapshotParams>.stride, index: 0)
        enc.dispatchThreads(
            MTLSize(width: outW, height: outH, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
        )
        enc.endEncoding()

        cb.addCompletedHandler { completedCB in
            rt.releaseGradedRingRead(slot: ring.slot)
            guard completedCB.status == .completed else {
                completion(nil)
                return
            }
            completion(cgImageRGBA8(from: outTex, width: outW, height: outH))
        }
        cb.commit()
    }

    /// Instant `< 2 ms` graded viewfinder snapshot directly from the 2-slot `.bgr10a2Unorm` `.private`
    /// ring buffer via a single-pass bilinear downsample + UV-space rotation compute kernel.
    /// Zero 8-pass re-grade, zero `CIContext` for any device orientation, zero `sessionQueue` contention!
    static func captureInstantGradedViewfinderSnapshot(
        maxSide: Int = 1024,
        orientation: SnapshotOrientation = .portrait,
        expectedGeneration: Int? = nil,
        maxAgeSeconds: TimeInterval = 1.5
    ) -> CGImage? {
        guard maxSide > 0, let rt = MetalRuntime.shared else { return nil }
        guard let ring = rt.acquireGradedRingRead(expectedGeneration: expectedGeneration, maxAgeSeconds: maxAgeSeconds) else {
            return nil
        }
        defer { rt.releaseGradedRingRead(slot: ring.slot) }

        let inW = ring.texture.width
        let inH = ring.texture.height
        let longEdge = max(inW, inH)
        guard longEdge > 0 else { return nil }

        let scale = min(1.0, Double(maxSide) / Double(longEdge))
        let swapsAxes = (orientation == .rotate90CW || orientation == .rotate90CCW)
        let outW = max(1, Int((Double(swapsAxes ? inH : inW) * scale).rounded()))
        let outH = max(1, Int((Double(swapsAxes ? inW : inH) * scale).rounded()))

        return rt.snapshotOutLock.withLock {
            guard let outTex = rt.acquireSnapshotOutRGBA8Locked(width: outW, height: outH),
                  let cb = rt.snapshotQueue.makeCommandBuffer(),
                  let enc = cb.makeComputeCommandEncoder() else { return nil }
            var params = DownsampleSnapshotParams(
                outW: UInt32(outW),
                outH: UInt32(outH),
                orientationMode: orientation.rawValue
            )
            enc.setComputePipelineState(rt.pDownsampleSnapshot)
            enc.setTexture(ring.texture, index: 0)
            enc.setTexture(outTex, index: 1)
            enc.setBytes(&params, length: MemoryLayout<DownsampleSnapshotParams>.stride, index: 0)
            enc.dispatchThreads(
                MTLSize(width: outW, height: outH, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
            )
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            guard cb.status == .completed else { return nil }
            return cgImageRGBA8(from: outTex, width: outW, height: outH)
        }
    }

    /// Crisp 720px shutter snapshot from the exact same v18 viewfinder Metal shader.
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
        guard let rt = MetalRuntime.shared else { return nil }
        let srcW = CVPixelBufferGetWidth(buffer), srcH = CVPixelBufferGetHeight(buffer)
        let h = min(maxSide, max(srcW, srcH))
        guard h > 0 else { return nil }
        let w = max(1, Int((Double(h) * Double(min(srcW, srcH)) / Double(max(srcW, srcH))).rounded()))
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false)
        desc.usage = [.shaderWrite]
        desc.storageMode = .shared
        let snap = rt.vfBridge.snapshotState(for: look)
        guard let outTex = rt.device.makeTexture(descriptor: desc),
              let cb = makeViewfinderCommandBuffer(
                pixelBuffer: buffer,
                outTexture: outTex,
                look: look,
                crop: crop,
                exposureEV: exposureEV,
                captureBiasEV: captureBiasEV,
                padTone: padTone,
                padColor: padColor,
                state: snap.state,
                solvedUserEV: snap.solvedUserEV,
                masks: snap.masks,
                maskEpoch: snap.maskEpoch,
                runtime: rt,
                forSnapshot: true
              ) else { return nil }
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else { return nil }
        return cgImageRGBA8(from: outTex)
    }

    private static func makeViewfinderCommandBuffer(
        pixelBuffer: CVPixelBuffer,
        outTexture: MTLTexture,
        look: DefinitiveLookID,
        crop: Double,
        exposureEV: Double,
        captureBiasEV: Double,
        padTone: Float,
        padColor: Float,
        state liveState: V18GradingState,
        solvedUserEV: Float,
        masks: V18ProxyMasks,
        maskEpoch: UInt64,
        runtime rt: MetalRuntime,
        forSnapshot: Bool = false,
        outgoingBridgeTex: MTLTexture? = nil,
        bridgeScale: Float = 1.0,
        crossfadeAlpha: Float = 1.0
    ) -> MTLCommandBuffer? {
        guard let tc = rt.textureCache else { return nil }
        let outW = outTexture.width, outH = outTexture.height
        guard outW > 0, outH > 0 else { return nil }
        rt.flushTextureCachePeriodicallyIfNeeded()

        let enc = VideoColorEncodingV9(pixelBuffer: pixelBuffer)
        let srcW = CVPixelBufferGetWidth(pixelBuffer), srcH = CVPixelBufferGetHeight(pixelBuffer)

        var cvTex0: CVMetalTexture?, cvTex1: CVMetalTexture?
        rt.textureCacheLock.withLock {
            if enc.isBiPlanarYUV == 1 {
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
        guard let cb = cmdQueue.makeCommandBuffer() else { return nil }

        // Apply single-pass captureBiasEV + live EV dial delta + immediate 2D pad offsets
        // on top of EMA-smoothed planner state (which already incorporates solvedUserEV).
        var vfState = liveState
        let dTone = padTone - vfState.padTone
        let safeUserEV: Float = exposureEV.isFinite ? Float(exposureEV) : 0.0
        let safeBiasEV: Float = captureBiasEV.isFinite ? Float(captureBiasEV) : 0.0
        let dEV = safeUserEV - solvedUserEV
        vfState.resolvedKnobs.ev += safeBiasEV + dEV + dTone * 0.34
        vfState.resolvedKnobs.contrast = clamp(vfState.resolvedKnobs.contrast - dTone * 0.14, 0.92, 1.42)
        vfState.resolvedKnobs.shLift = clamp(vfState.resolvedKnobs.shLift + dTone * 0.25, 0.0, 0.95)
        vfState.padTone = padTone
        vfState.padColor = padColor

        var stock = look.stockUniforms
        let hasSky = masks.skyWidth >= 2 && masks.skyHeight >= 2 && masks.skyMask.count >= masks.skyWidth * masks.skyHeight
        let hasPer = masks.personWidth >= 2 && masks.personHeight >= 2 && masks.personMask.count >= masks.personWidth * masks.personHeight
        let hasDepth = masks.depthWidth >= 2 && masks.depthHeight >= 2 && masks.depthDisparity.count >= masks.depthWidth * masks.depthHeight

        var frame = makeFrameUniforms(
            state: vfState,
            fullW: outW, fullH: outH,
            tileOriginX: 0, tileOriginY: 0,
            tileCropX0: 0, tileCropY0: 0,
            outW: outW, outH: outH,
            userSaturation: 1.0,
            userHighlights: 0.0,
            grainSeed: 0,
            hasSkyMask: hasSky,
            hasDepthMap: hasDepth,
            hasPersonMask: hasPer,
            enableGrain: false,
            enableClarityAcutance: false,
            isViewfinder: true,
            viewfinderContrastScale: 0.85,
            cropFactor: Float(max(1.0, crop)),
            srcW: Float(srcW),
            srcH: Float(srcH),
            videoEncoding: enc
        )

        // Phase 1a at 1/8-res (pooled viewfinder pre-pass textures — zero per-frame heap churn!)
        let preDims = prepassDimensions(forWidth: outW, height: outH, isAlreadyProxy: false)
        let pw = preDims.width, ph = preDims.height
        var activeGlobalMaps: MTLTexture = rt.dummyGlobalMaps
        var activeBloomHal: MTLTexture = rt.dummyTexture2D
        var extraRetain: [MTLTexture] = []

        if let pool = rt.acquireViewfinderPrepassPool(width: pw, height: ph, forSnapshot: forSnapshot) {
            let cachedMasks = rt.cachedViewfinderMasks(
                masks: masks,
                maskEpoch: maskEpoch,
                hasSky: hasSky,
                hasPerson: hasPer,
                hasDepth: hasDepth
            )
            let skyTex = cachedMasks.sky
            let perTex = cachedMasks.person
            let dispTex = cachedMasks.depth
            if let skyTex { extraRetain.append(skyTex) }
            if let perTex { extraRetain.append(perTex) }
            if let dispTex { extraRetain.append(dispTex) }

            var pp = PrepassParams(preW: Int32(pw), preH: Int32(ph), isLinearSRGB: 0, _pad0: 0)
            let tg = MTLSize(width: 16, height: 16, depth: 1)
            let pGrid = MTLSize(width: pw, height: ph, depth: 1)
            let maxDim = Float(max(pw, ph))

            if let enc1 = cb.makeComputeCommandEncoder() {
                enc1.setComputePipelineState(rt.pViewfinderPrepassBase)
                enc1.setTexture(t0, index: 0)
                enc1.setTexture(t1, index: 1)
                enc1.setTexture(skyTex ?? rt.dummyMaskR16, index: 2)
                enc1.setTexture(perTex ?? rt.dummyMaskR16, index: 3)
                enc1.setTexture(dispTex ?? rt.dummyMaskR16, index: 4)
                enc1.setTexture(pool.workA, index: 5)
                enc1.setBytes(&frame, length: MemoryLayout<V18FrameUniforms>.stride, index: 0)
                enc1.setBytes(&pp, length: MemoryLayout<PrepassParams>.stride, index: 1)
                enc1.dispatchThreads(pGrid, threadsPerThreadgroup: tg)
                enc1.endEncoding()
            }

            let sigY1 = max(1.5, min(12.0, maxDim * 0.014))
            let sigSculpt = max(2.0, min(16.0, maxDim * 0.022))
            let sigPer = max(1.5, min(14.0, Float(pw) * 0.016))
            let rad1 = Int32(max(4, min(20, Int(ceilf(max(sigY1, max(sigSculpt, sigPer)) * 2.1)))))
            var blur1H = Blur4Params(
                width: Int32(pw), height: Int32(ph), dirX: 1, dirY: 0, radius: rad1, channelMask: 0x0D,
                sigma: SIMD4<Float>(sigY1, 1.0, sigSculpt, sigPer)
            )
            var blur1V = Blur4Params(
                width: Int32(pw), height: Int32(ph), dirX: 0, dirY: 1, radius: rad1, channelMask: 0x0D,
                sigma: SIMD4<Float>(sigY1, 1.0, sigSculpt, sigPer)
            )
            encodeBlur4(cb: cb, rt: rt, src: pool.workA, preserve: pool.workA, dst: pool.workB, params: &blur1H, grid: pGrid, tg: tg)
            encodeBlur4(cb: cb, rt: rt, src: pool.workB, preserve: pool.workB, dst: pool.globalMaps, params: &blur1V, grid: pGrid, tg: tg)

            if let enc3 = cb.makeComputeCommandEncoder() {
                enc3.setComputePipelineState(rt.pViewfinderPrepassPostSculpt)
                enc3.setTexture(t0, index: 0)
                enc3.setTexture(t1, index: 1)
                enc3.setTexture(pool.globalMaps, index: 2)
                enc3.setTexture(pool.workA, index: 3)
                enc3.setTexture(pool.bloomSrc, index: 4)
                enc3.setBytes(&frame, length: MemoryLayout<V18FrameUniforms>.stride, index: 0)
                enc3.setBytes(&stock, length: MemoryLayout<V18StockUniforms>.stride, index: 1)
                enc3.setBytes(&pp, length: MemoryLayout<PrepassParams>.stride, index: 2)
                enc3.dispatchThreads(pGrid, threadsPerThreadgroup: tg)
                enc3.endEncoding()
            }

            let sigLmid = max(1.8, min(16.0, maxDim * 0.019))
            let radLmid = Int32(max(4, min(20, Int(ceilf(sigLmid * 2.1)))))
            var blurLMH = Blur4Params(
                width: Int32(pw), height: Int32(ph), dirX: 1, dirY: 0, radius: radLmid, channelMask: 0x02,
                sigma: SIMD4<Float>(1.0, sigLmid, 1.0, 1.0)
            )
            var blurLMV = Blur4Params(
                width: Int32(pw), height: Int32(ph), dirX: 0, dirY: 1, radius: radLmid, channelMask: 0x02,
                sigma: SIMD4<Float>(1.0, sigLmid, 1.0, 1.0)
            )
            encodeBlur4(cb: cb, rt: rt, src: pool.workA, preserve: pool.globalMaps, dst: pool.workB, params: &blurLMH, grid: pGrid, tg: tg)
            encodeBlur4(cb: cb, rt: rt, src: pool.workB, preserve: pool.globalMaps, dst: pool.globalMaps, params: &blurLMV, grid: pGrid, tg: tg)

            encodeDualBloom(
                cb: cb, rt: rt,
                bloomSrc: pool.bloomSrc, narrowH: pool.bloomNarrowH, wideH: pool.bloomWideH, bloomHal: pool.bloomHal,
                pw: pw, ph: ph, halBoost: frame.resolved2.w, grid: pGrid, tg: tg
            )

            activeGlobalMaps = pool.globalMaps
            activeBloomHal = pool.bloomHal
            extraRetain.append(contentsOf: [pool.workA, pool.workB, pool.globalMaps, pool.bloomSrc, pool.bloomNarrowH, pool.bloomWideH, pool.bloomHal])
        }

        // Phase 1b: Main Viewfinder Render (13-step v18 Cinema Drama -> Display P3 .bgr10a2Unorm / .rgba8Unorm)
        // Includes optional 100ms GPU shader crossfade against pinned outgoingBridgeTex for zero-hitch lens switching.
        let useBridgeCrossfade = !forSnapshot && (outgoingBridgeTex != nil) && (crossfadeAlpha < 0.999)
        if useBridgeCrossfade, let bTex = outgoingBridgeTex {
            extraRetain.append(bTex)
        }
        var bridgeParams = ViewfinderBridgeParams(
            bridgeScale: max(0.35, bridgeScale),
            crossfadeAlpha: max(0.0, min(1.0, crossfadeAlpha)),
            hasBridge: useBridgeCrossfade ? 1 : 0
        )
        guard let comp = cb.makeComputeCommandEncoder() else { return nil }
        comp.setComputePipelineState(rt.pViewfinder)
        comp.setTexture(t0, index: 0)
        comp.setTexture(t1, index: 1)
        comp.setTexture(activeGlobalMaps, index: 2)
        comp.setTexture(activeBloomHal, index: 3)
        comp.setTexture(outTexture, index: 4)
        comp.setTexture(useBridgeCrossfade ? (outgoingBridgeTex ?? rt.dummyTexture2D) : rt.dummyTexture2D, index: 5)
        comp.setBytes(&frame, length: MemoryLayout<V18FrameUniforms>.stride, index: 0)
        comp.setBytes(&stock, length: MemoryLayout<V18StockUniforms>.stride, index: 1)
        comp.setBytes(&bridgeParams, length: MemoryLayout<ViewfinderBridgeParams>.stride, index: 2)
        comp.dispatchThreads(
            MTLSize(width: outW, height: outH, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
        )
        comp.endEncoding()

        let retain = PreviewFrameHold(buffer: pixelBuffer, lumaTex: ct0, chromaTex: cvTex1, extraTextures: extraRetain)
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
            url: url, crop: crop, captureBias: captureBias, maxSide: maxSide, config: techCfg, opticalPhysics: opt
        ) else { return nil }

        let isTinyPreview = (maxSide <= 256 && !enableDetail)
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

        let v18State: V18GradingState
        if let saved = savedV18State,
           saved.matchesStillCache(
               look: look,
               padTone: padTone,
               padColor: padColor,
               hasDepthMap: resolvedMasks.masks.hasDepthDisparity,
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
                masks: resolvedMasks.masks,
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

        let w = guide.width, h = guide.height
        let masks = resolvedMasks.masks
        let hasSky = masks.skyWidth >= 2 && masks.skyHeight >= 2 && masks.skyMask.count >= masks.skyWidth * masks.skyHeight
        let hasPer = masks.personWidth >= 2 && masks.personHeight >= 2 && masks.personMask.count >= masks.personWidth * masks.personHeight
        let hasDepth = masks.depthWidth >= 2 && masks.depthHeight >= 2 && masks.depthDisparity.count >= masks.depthWidth * masks.depthHeight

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
            enableGrain: !isTinyPreview,
            enableClarityAcutance: enableDetail,
            isViewfinder: false
        )

        let outCG: CGImage? = rt.stillLock.withLock {
            guard let outTex = rt.acquireOutRGBA8(width: w, height: h),
                  let cb = rt.queue.makeCommandBuffer(),
                  let prepass = encodeStillPrepass(
                    srcTexture: guide.texture,
                    isAlreadyProxy: false,
                    isAlreadyLinearSRGB: false,
                    frameUniforms: frame,
                    stockUniforms: stock,
                    masks: masks,
                    commandBuffer: cb,
                    runtime: rt
                  ),
                  let enc = cb.makeComputeCommandEncoder() else { return nil }

            enc.setComputePipelineState(rt.pSystemC)
            enc.setTexture(guide.texture, index: 0)
            enc.setTexture(prepass.globalMaps, index: 1)
            enc.setTexture(prepass.bloomHal, index: 2)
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

        var outW = 0, outH = 0
        let tileCG: CGImage? = autoreleasepool {
            guard let dec = DefinitiveTechnicalIQEngine.makeCleanDecoder(
                    url: url, captureBias: captureBias, scaleFactor: 1.0, config: techCfg
                  ),
                  let rawImg = DefinitiveTechnicalIQEngine.croppedRawImage(from: dec.filter, crop: crop) else {
                return nil
            }
            let fullExt = rawImg.extent.integral
            let fullW = Int(fullExt.width), fullH = Int(fullExt.height)
            let region = rectCI.intersection(fullExt).integral
            guard !region.isEmpty, fullW >= 8, fullH >= 8 else { return nil }

            guard let proxy = DefinitiveTechnicalIQEngine.decodeLinearProxy(
                url: url, crop: crop, captureBias: captureBias, maxSide: 512, config: techCfg
            ) else { return nil }

            let resolved = resolveStillLinearSRGBAndMasks(
                url: url, crop: crop, captureBias: captureBias,
                proxyR20: proxy.rgba32f, proxyW: proxy.width, proxyH: proxy.height,
                depthTexture: depthTexture, accurate: true, allowCache: true
            )
            let v18State: V18GradingState
            if let saved = savedV18State,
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

            let masks = resolved.masks
            let hasSky = masks.skyWidth >= 2 && masks.skyHeight >= 2 && masks.skyMask.count >= masks.skyWidth * masks.skyHeight
            let hasPer = masks.personWidth >= 2 && masks.personHeight >= 2 && masks.personMask.count >= masks.personWidth * masks.personHeight
            let hasDepth = masks.depthWidth >= 2 && masks.depthHeight >= 2 && masks.depthDisparity.count >= masks.depthWidth * masks.depthHeight

            guard let proxyTex = uploadLinearProxyRGBA16F(
                fromRGBA32F: resolved.linearSRGB, width: resolved.width, height: resolved.height, device: rt.device
            ) else { return nil }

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
                enableGrain: true,
                enableClarityAcutance: true,
                isViewfinder: false
            )

            return rt.stillLock.withLock {
                guard let linTex = rt.acquireLinearTile(width: tw, height: th),
                      let outTex = rt.acquireOutRGBA8(width: outW, height: outH),
                      let cb = rt.queue.makeCommandBuffer(),
                      let prepass = encodeStillPrepass(
                        srcTexture: proxyTex,
                        isAlreadyProxy: true,
                        isAlreadyLinearSRGB: true,
                        frameUniforms: frame,
                        stockUniforms: stock,
                        masks: masks,
                        commandBuffer: cb,
                        runtime: rt
                      ) else { return nil }

                guard DefinitiveTechnicalIQEngine.encodeTechnicalTile(
                    from: rawImg, tileRectCI: paddedCI, tileSize: (tw, th), fullSize: (fullW, fullH),
                    meta: dec.meta, config: techCfg, opticalPhysics: opt, into: linTex, commandBuffer: cb
                ) else { return nil }

                guard let enc = cb.makeComputeCommandEncoder() else { return nil }
                enc.setComputePipelineState(rt.pSystemC)
                enc.setTexture(linTex, index: 0)
                enc.setTexture(prepass.globalMaps, index: 1)
                enc.setTexture(prepass.bloomHal, index: 2)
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
        let phase1OK: Bool = autoreleasepool {
            var dec: (filter: CIRAWFilter, meta: TechnicalDecodeMetadata)? = DefinitiveTechnicalIQEngine.makeCleanDecoder(
                url: url, captureBias: captureBias, scaleFactor: 1.0, config: techCfg
            )
            var rawImg: CIImage? = dec.flatMap { DefinitiveTechnicalIQEngine.croppedRawImage(from: $0.filter, crop: crop) }
            guard let activeDec = dec, let activeRawImg = rawImg else { return false }

            let fullExt = activeRawImg.extent.integral
            fullW = Int(fullExt.width)
            fullH = Int(fullExt.height)
            guard fullW >= 8, fullH >= 8 else { return false }

            // Phase 1a: Decode 512px proxy -> masks -> solveFrameState -> 1/8-res GPU pre-pass
            var decodedProxy = DefinitiveTechnicalIQEngine.decodeLinearProxy(
                url: url, crop: crop, captureBias: captureBias, maxSide: 512, config: techCfg
            )
            guard let proxy = decodedProxy else { return false }
            let resolved = resolveStillLinearSRGBAndMasks(
                url: url, crop: crop, captureBias: captureBias,
                proxyR20: proxy.rgba32f, proxyW: proxy.width, proxyH: proxy.height,
                depthTexture: depthTexture, accurate: true, allowCache: false
            )
            decodedProxy = nil

            let v18State: V18GradingState
            if let saved = savedV18State,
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

            var stock = look.stockUniforms
            let baseFrame = makeFrameUniforms(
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
                enableGrain: true,
                enableClarityAcutance: true,
                isViewfinder: false
            )

            var v18GlobalMapsTex: MTLTexture? = nil
            var v18BloomHalTex: MTLTexture? = nil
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
            guard prepassOK, let globalMapsTex = v18GlobalMapsTex, let bloomHalTex = v18BloomHalTex else {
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
        let phase1OK: Bool = autoreleasepool {
            var dec: (filter: CIRAWFilter, meta: TechnicalDecodeMetadata)? = DefinitiveTechnicalIQEngine.makeCleanDecoder(
                url: url, captureBias: captureBias, scaleFactor: 1.0, config: techCfg
            )
            var rawImg: CIImage? = dec.flatMap { DefinitiveTechnicalIQEngine.croppedRawImage(from: $0.filter, crop: crop) }
            guard let activeDec = dec, let activeRawImg = rawImg else { return false }

            let fullExt = activeRawImg.extent.integral
            fullW = Int(fullExt.width)
            fullH = Int(fullExt.height)
            guard fullW >= 8, fullH >= 8 else { return false }
            rowBytes = fullW * 4

            var decodedProxy = DefinitiveTechnicalIQEngine.decodeLinearProxy(
                url: url, crop: crop, captureBias: captureBias, maxSide: 512, config: techCfg
            )
            guard let proxy = decodedProxy else { return false }
            let resolved = resolveStillLinearSRGBAndMasks(
                url: url, crop: crop, captureBias: captureBias,
                proxyR20: proxy.rgba32f, proxyW: proxy.width, proxyH: proxy.height,
                depthTexture: depthTexture, accurate: true, allowCache: false
            )
            decodedProxy = nil

            let v18State: V18GradingState
            if let saved = savedV18State,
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

            var stock = look.stockUniforms
            let baseFrame = makeFrameUniforms(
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
                enableGrain: true,
                enableClarityAcutance: true,
                isViewfinder: false
            )

            var v18GlobalMapsTex: MTLTexture? = nil
            var v18BloomHalTex: MTLTexture? = nil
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
            guard prepassOK, let globalMapsTex = v18GlobalMapsTex, let bloomHalTex = v18BloomHalTex else {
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
              let outTex = rt.device.makeTexture(descriptor: dOut),
              let cb = rt.queue.makeCommandBuffer() else { return nil }

        let shifted = input.transformed(by: CGAffineTransform(translationX: -ext.minX, y: -ext.minY))
        let dest = CIRenderDestination(mtlTexture: inTex, commandBuffer: cb)
        dest.colorSpace = outputDisplayP3
        dest.isFlipped = true
        guard (try? rt.ciExportHEIF10.startTask(
            toRender: shifted, from: CGRect(x: 0, y: 0, width: w, height: h), to: dest, at: .zero
        )) != nil else { return nil }

        var state = V18GradingState.neutral(for: look, padTone: padTone, padColor: padColor)
        state.resolvedKnobs.ev += Float(exposureEV)
        state.resolvedKnobs.wbTemp = clamp(Float(warmth) * 0.055, -0.18, 0.18)
        state.resolvedKnobs.contrast = clamp(state.resolvedKnobs.contrast * exp2f(0.28 * Float(contrast)), 0.78, 1.48)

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
            enableClarityAcutance: true,
            isViewfinder: false
        )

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
        guard cb.status == .completed, let cg = cgImageRGBA8(from: outTex, width: w, height: h) else { return nil }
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

    private static func transferToLinearScalar(_ e: Float, transfer: VideoColorEncodingV9.Transfer) -> Float {
        let x = max(0, e)
        switch transfer {
        case .linear: return x
        case .rec709: return x < 0.081 ? x / 4.5 : powf((x + 0.099) / 1.099, 1.0 / 0.45)
        case .hlg:
            let a: Float = 0.17883277, b: Float = 0.28466892, c: Float = 0.55991073
            let s = x <= 0.5 ? (x * x) / 3.0 : (expf((x - c) / a) + b) / 12.0
            return s * 1.2
        case .sRGB: return x <= 0.04045 ? x / 12.92 : powf((x + 0.055) / 1.055, 2.4)
        }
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

    private struct DownsampleSnapshotParams {
        var outW: UInt32
        var outH: UInt32
        var orientationMode: Int32
        var _pad0: Int32 = 0
    }

    private struct ViewfinderBridgeParams {
        var bridgeScale: Float
        var crossfadeAlpha: Float
        var hasBridge: UInt32
        var _pad0: UInt32 = 0
    }

    // MARK: - Runtime-Compiled Pure-Metal v18 Cinema Drama Shaders (ZERO double literals!)

    private static let metalSource: String = """
    #include <metal_stdlib>
    using namespace metal;

    constant float3 kLuma709 = float3(0.2126f, 0.7152f, 0.0722f);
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

    struct ViewfinderBridgeParams {
        float bridgeScale;
        float crossfadeAlpha;
        uint  hasBridge;
        uint  _pad0;
    };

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

    // Viewfinder aspect-fill + crop + rotation UV mapper
    inline float2 vfOutputToSrcUV(float2 outUV, constant V18FrameUniforms& frame) {
        float srcW = max(frame.vfTransform.y, 1.0f);
        float srcH = max(frame.vfTransform.z, 1.0f);
        bool rotateRight = (srcW > srcH);
        float rotW = rotateRight ? srcH : srcW;
        float rotH = rotateRight ? srcW : srcH;
        float srcAspect = rotW / max(rotH, 1.0f);
        float dstAspect = float(max(frame.tileCrop.z, 1u)) / float(max(frame.tileCrop.w, 1u));
        float scaleX = (srcAspect > dstAspect) ? (dstAspect / srcAspect) : 1.0f;
        float scaleY = (srcAspect < dstAspect) ? (srcAspect / dstAspect) : 1.0f;
        float invCrop = 1.0f / max(frame.vfTransform.x, 1.0f);
        float2 cUV = (outUV - 0.5f) * float2(scaleX, scaleY) * invCrop + 0.5f;
        if (rotateRight) {
            return clamp(float2(cUV.y, 1.0f - cUV.x), 0.0f, 1.0f);
        }
        return clamp(cUV, 0.0f, 1.0f);
    }

    // Viewfinder YUV / BGRA sample -> Linear sRGB (T1 HLG BT.2020 or T2 SDR Display P3 / Rec.709)
    inline float3 sampleViewfinderLinearSRGB(
        texture2d<float, access::sample> tex0,
        texture2d<float, access::sample> tex1,
        sampler s,
        float2 srcUV,
        constant V18FrameUniforms& frame
    ) {
        float3 sig;
        if (frame.flagsAndSeed.z != 0u) {
            float y = tex0.sample(s, srcUV).r;
            float2 cbcr = tex1.sample(s, srcUV).rg - 0.5f;
            if (frame.videoEncoding.x == 1u) { // video range
                y = max(0.0f, (y - 16.0f / 255.0f) * (255.0f / 219.0f));
                cbcr *= (255.0f / 224.0f);
            }
            uint mat = frame.flagsAndSeed.w;
            float kr = (mat == 1u) ? 0.299f : ((mat == 2u) ? 0.2627f : 0.2126f);
            float kb = (mat == 1u) ? 0.114f : ((mat == 2u) ? 0.0593f : 0.0722f);
            float kg = max(1e-4f, 1.0f - kr - kb);
            float r = y + 2.0f * (1.0f - kr) * cbcr.y;
            float b = y + 2.0f * (1.0f - kb) * cbcr.x;
            float g = (y - kr * r - kb * b) / kg;
            sig = float3(r, g, b);
        } else {
            sig = tex0.sample(s, srcUV).rgb;
        }
        float3 lin = transferToLinear3(sig, frame.videoEncoding.z);
        uint prim = frame.videoEncoding.y;
        float3 linSRGB;
        if (prim == 2u) {
            linSRGB = rec2020ToLinearSRGB(lin);
        } else if (prim == 1u) {
            linSRGB = linearP3ToLinearSRGB(lin);
        } else {
            linSRGB = lin;
        }
        return containLinearSRGB(sanitizeLinearRGB(linSRGB));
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

    kernel void v18ViewfinderPrepassBase(
        texture2d<float, access::sample> vfTex0  [[texture(0)]],
        texture2d<float, access::sample> vfTex1  [[texture(1)]],
        texture2d<float, access::sample> skyTex  [[texture(2)]],
        texture2d<float, access::sample> perTex  [[texture(3)]],
        texture2d<float, access::sample> dispTex [[texture(4)]],
        texture2d<float, access::write>  outTex  [[texture(5)]],
        constant V18FrameUniforms& frame         [[buffer(0)]],
        constant PrepassParams& pp               [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= pp.preW || int(gid.y) >= pp.preH) return;
        constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 uv = (float2(gid) + 0.5f) / float2(float(pp.preW), float(pp.preH));
        float2 srcUV = vfOutputToSrcUV(uv, frame);
        float3 linSRGB = sampleViewfinderLinearSRGB(vfTex0, vfTex1, s, srcUV, frame);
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

    kernel void v18ViewfinderPrepassPostSculpt(
        texture2d<float, access::sample> vfTex0       [[texture(0)]],
        texture2d<float, access::sample> vfTex1       [[texture(1)]],
        texture2d<float, access::read>   globalMapsIn [[texture(2)]],
        texture2d<float, access::write>  lMidOut      [[texture(3)]],
        texture2d<float, access::write>  bloomSrcOut  [[texture(4)]],
        constant V18FrameUniforms& frame              [[buffer(0)]],
        constant V18StockUniforms& stock              [[buffer(1)]],
        constant PrepassParams& pp                    [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (int(gid.x) >= pp.preW || int(gid.y) >= pp.preH) return;
        constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 uv = (float2(gid) + 0.5f) / float2(float(pp.preW), float(pp.preH));
        float2 srcUV = vfOutputToSrcUV(uv, frame);
        float3 linSRGB = sampleViewfinderLinearSRGB(vfTex0, vfTex1, s, srcUV, frame);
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

        float4 gm = globalMapsTex.sample(linSamp, globalUV);
        float3 bloomHal = bloomHalTex.sample(linSamp, globalUV).rgb;

        int cx = int(frame.tileCrop.x + gid.x);
        int cy = int(frame.tileCrop.y + gid.y);
        int maxX = int(inR20.get_width()) - 1;
        int maxY = int(inR20.get_height()) - 1;

        float3 rawCenter = sanitizeLinearRGB(inR20.read(uint2(uint(clamp(cx, 0, maxX)), uint(clamp(cy, 0, maxY)))).rgb);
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

    inline float3 sampleOutgoingBridgeP3(
        texture2d<float, access::sample> outgoingBridgeTex,
        sampler linSamp,
        float2 outUV,
        float bridgeScale
    ) {
        float scale = max(bridgeScale, 0.35f);
        float2 bUV = (outUV - 0.5f) / scale + 0.5f;
        float3 col = outgoingBridgeTex.sample(linSamp, clamp(bUV, 0.0f, 1.0f)).rgb;
        if (scale < 0.999f) {
            float2 d = max(float2(0.0f) - bUV, bUV - float2(1.0f));
            float edge = max(d.x, d.y);
            float fade = 1.0f - sstep(0.0f, 0.025f, edge);
            col = mix(float3(0.031f, 0.031f, 0.035f), col, fade);
        }
        return col;
    }

    kernel void v18ViewfinderBridgeZoom(
        texture2d<float, access::sample> outgoingBridgeTex [[texture(0)]],
        texture2d<float, access::write>  outDrawable       [[texture(1)]],
        constant ViewfinderBridgeParams& bp                [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint outW = outDrawable.get_width();
        uint outH = outDrawable.get_height();
        if (gid.x >= outW || gid.y >= outH) return;
        constexpr sampler linSamp(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 outUV = (float2(gid) + 0.5f) / float2(float(max(outW, 1u)), float(max(outH, 1u)));
        float3 col = sampleOutgoingBridgeP3(outgoingBridgeTex, linSamp, outUV, bp.bridgeScale);
        outDrawable.write(float4(col, 1.0f), gid);
    }

    kernel void v18ViewfinderRender(
        texture2d<float, access::sample> vfTex0            [[texture(0)]],
        texture2d<float, access::sample> vfTex1            [[texture(1)]],
        texture2d<float, access::sample> globalMapsTex     [[texture(2)]],
        texture2d<float, access::sample> bloomHalTex       [[texture(3)]],
        texture2d<float, access::write>  outDrawable       [[texture(4)]],
        texture2d<float, access::sample> outgoingBridgeTex [[texture(5)]],
        constant V18FrameUniforms& frame                   [[buffer(0)]],
        constant V18StockUniforms& stock                   [[buffer(1)]],
        constant ViewfinderBridgeParams& bp                [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= frame.tileCrop.z || gid.y >= frame.tileCrop.w) return;
        constexpr sampler linSamp(coord::normalized, address::clamp_to_edge, filter::linear);

        float2 outSize = float2(float(max(frame.tileCrop.z, 1u)), float(max(frame.tileCrop.w, 1u)));
        float2 outUV = (float2(gid) + 0.5f) / outSize;
        float2 srcUV = vfOutputToSrcUV(outUV, frame);

        float4 gm = globalMapsTex.sample(linSamp, outUV);
        float3 bloomHal = bloomHalTex.sample(linSamp, outUV).rgb;
        float3 centerLin = sampleViewfinderLinearSRGB(vfTex0, vfTex1, linSamp, srcUV, frame);

        float dFine = 0.0f;
        if ((frame.flagsAndSeed.y & kFlagEnableClarityAcutance) != 0u) {
            float lCenter = v18FineLumaProxy(centerLin, gm, frame);
            float2 stepUV = float2(1.0f) / outSize;
            float lBlur = 0.0f;
            const float kW[3] = { 1.0f, 2.0f, 1.0f };
            for (int dy = -1; dy <= 1; ++dy) {
                float wy = kW[dy + 1];
                for (int dx = -1; dx <= 1; ++dx) {
                    float w = wy * kW[dx + 1];
                    float lVal;
                    if (dx == 0 && dy == 0) {
                        lVal = lCenter;
                    } else {
                        float2 nbUV = vfOutputToSrcUV(clamp(outUV + float2(float(dx), float(dy)) * stepUV, 0.0f, 1.0f), frame);
                        float3 nbLin = sampleViewfinderLinearSRGB(vfTex0, vfTex1, linSamp, nbUV, frame);
                        lVal = v18FineLumaProxy(nbLin, gm, frame);
                    }
                    lBlur += w * lVal;
                }
            }
            lBlur *= (1.0f / 16.0f);
            dFine = lCenter - lBlur;
        }

        float3 dispP3 = v18GradePixel(centerLin, dFine, gm, bloomHal, gid.x, gid.y, frame, stock);
        if (bp.hasBridge != 0u && bp.crossfadeAlpha < 0.999f) {
            float3 outgoingP3 = sampleOutgoingBridgeP3(outgoingBridgeTex, linSamp, outUV, bp.bridgeScale);
            float t = sstep(0.0f, 1.0f, clamp(bp.crossfadeAlpha, 0.0f, 1.0f));
            dispP3 = mix(outgoingP3, dispP3, t);
        }
        outDrawable.write(float4(dispP3, 1.0f), gid);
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
        float4 gm = globalMapsTex.sample(linSamp, uv);
        float3 bloomHal = bloomHalTex.sample(linSamp, uv).rgb;

        int maxX = int(inTex.get_width()) - 1;
        int maxY = int(inTex.get_height()) - 1;
        int cx = clamp(int(gid.x), 0, maxX);
        int cy = clamp(int(gid.y), 0, maxY);

        float3 centerLin = containLinearSRGB(linearP3ToLinearSRGB(srgbEOTF(clamp(inTex.read(uint2(uint(cx), uint(cy))).rgb, 0.0f, 1.0f))));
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

    struct DownsampleSnapshotParams {
        uint outW;
        uint outH;
        int  orientationMode;
        int  _pad0;
    };

    kernel void v18DownsampleGradedSnapshot(
        texture2d<float, access::sample> inTex  [[texture(0)]],
        texture2d<float, access::write>  outTex [[texture(1)]],
        constant DownsampleSnapshotParams& p    [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= p.outW || gid.y >= p.outH) return;
        constexpr sampler linSamp(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 outUV = (float2(gid) + 0.5f) / float2(float(max(p.outW, 1u)), float(max(p.outH, 1u)));
        float2 srcUV;
        if (p.orientationMode == 1) {
            srcUV = float2(outUV.y, 1.0f - outUV.x);
        } else if (p.orientationMode == 2) {
            srcUV = float2(1.0f - outUV.x, 1.0f - outUV.y);
        } else if (p.orientationMode == 3) {
            srcUV = float2(1.0f - outUV.y, outUV.x);
        } else {
            srcUV = outUV;
        }
        float3 rgb = clamp(inTex.sample(linSamp, srcUV).rgb, 0.0f, 1.0f);
        outTex.write(float4(rgb, 1.0f), gid);
    }
    """

    // MARK: - Pure-Metal Runtime & Bounded Texture Pools

    private final class MetalRuntime {
        static let shared: MetalRuntime? = MetalRuntime()

        let device: MTLDevice
        let queue: MTLCommandQueue
        let previewQueue: MTLCommandQueue
        let snapshotQueue: MTLCommandQueue
        /// Dedicated `.RGBAh` CIContext exclusively for Phase 2 true 10-bit Display P3 HEIF export.
        let ciExportHEIF10: CIContext

        let pPrepassBase: MTLComputePipelineState
        let pViewfinderPrepassBase: MTLComputePipelineState
        let pSeparableBlur4: MTLComputePipelineState
        let pPrepassPostSculpt: MTLComputePipelineState
        let pViewfinderPrepassPostSculpt: MTLComputePipelineState
        let pDualBloomBlurH: MTLComputePipelineState
        let pDualBloomBlurVCombine: MTLComputePipelineState
        let pSystemC: MTLComputePipelineState
        let pViewfinder: MTLComputePipelineState
        let pViewfinderBridgeZoom: MTLComputePipelineState
        let pDisplayRGBA: MTLComputePipelineState
        let pPrintUnitTest: MTLComputePipelineState
        let pDownsampleSnapshot: MTLComputePipelineState

        let dummyTexture2D: MTLTexture
        let dummyGlobalMaps: MTLTexture
        let dummyMaskR16: MTLTexture
        let textureCache: CVMetalTextureCache?
        let textureCacheLock = NSLock()
        let vfInFlight = DispatchSemaphore(value: 3)
        let vfBridge: ViewfinderFrameBridge
        let stillLock = NSLock()

        private let vfGradedLock = NSLock()
        /// 3-slot .private graded viewfinder ring so 1 slot can be zero-copy pinned as the outgoing
        /// lens-switch bridge texture while the remaining 2 slots continue ping-pong writing & snapshots.
        private var vfGradedRing: [MTLTexture?] = [nil, nil, nil]
        private var vfGradedWritingCount: [Int] = [0, 0, 0]
        private var vfGradedReadingCount: [Int] = [0, 0, 0]
        private var vfGradedReadyIndex: Int = -1
        private var vfGradedGeneration: UInt64 = 0
        private var vfGradedUptime: TimeInterval = 0
        private var vfGradedInvalidatedEpoch: UInt64 = 0
        private var vfOutgoingBridgeSlot: Int = -1
        private var vfOutgoingBridgeTex: MTLTexture? = nil

        let snapshotOutLock = NSLock()
        private var snapshotOutTex: MTLTexture?

        struct ViewfinderPrepassPool {
            let width: Int
            let height: Int
            let workA: MTLTexture
            let workB: MTLTexture
            let globalMaps: MTLTexture
            let bloomSrc: MTLTexture
            let bloomNarrowH: MTLTexture
            let bloomWideH: MTLTexture
            let bloomHal: MTLTexture
        }

        private let vfPoolLock = NSLock()
        /// Triple-buffered viewfinder pre-pass texture ring (`vfPools[0..2]`) indexed by frame counter % 3
        /// so 120Hz triple-buffered GPU frames never serialize on shared intermediate pre-pass textures.
        private var vfPools: [ViewfinderPrepassPool?] = [nil, nil, nil]
        private var vfPoolSlotCounter: UInt64 = 0
        private var snapshotPool: ViewfinderPrepassPool?
        private var vfFrameCount: UInt64 = 0

        private let vfMaskCacheLock = NSLock()
        private var cachedSkyMaskEpoch: UInt64 = 0
        private var cachedSkyTex: MTLTexture?
        private var cachedPersonMaskEpoch: UInt64 = 0
        private var cachedPersonTex: MTLTexture?
        private var cachedDepthMaskEpoch: UInt64 = 0
        private var cachedDepthTex: MTLTexture?

        private let tileLock = NSLock()
        private var linearTileTex: MTLTexture?
        private var outRGBA8Tex: MTLTexture?
        private var outRGBA16Tex: MTLTexture?

        private init?() {
            guard V18StockUniforms.verifyMetalLayout(),
                  V18FrameUniforms.verifyMetalLayout(),
                  OpticalPhysicsConfig.verifyMetalLayout() else {
                DefinitiveGradingEngine.log.error("V18 Swift/Metal uniform layout verification failed")
                return nil
            }
            guard let dev = DefinitiveTechnicalIQEngine.sharedDevice ?? MTLCreateSystemDefaultDevice(),
                  let q = DefinitiveTechnicalIQEngine.sharedCommandQueue ?? dev.makeCommandQueue(),
                  let pq = dev.makeCommandQueue(),
                  let sq = dev.makeCommandQueue(),
                  let eq = dev.makeCommandQueue() else { return nil }
            self.device = dev
            self.queue = q
            self.previewQueue = pq
            self.snapshotQueue = sq
            self.vfBridge = ViewfinderFrameBridge(planner: DefinitiveGradingEngine.sharedPlanner)
            self.ciExportHEIF10 = CIContext(mtlCommandQueue: eq, options: [
                .workingColorSpace: DefinitiveGradingEngine.outputDisplayP3,
                .workingFormat: CIFormat.RGBAh,
                .cacheIntermediates: false,
            ])

            let functionNames = [
                "v18PrepassBase",
                "v18ViewfinderPrepassBase",
                "v18SeparableBlur4",
                "v18PrepassPostSculpt",
                "v18ViewfinderPrepassPostSculpt",
                "v18DualBloomBlurH",
                "v18DualBloomBlurVCombine",
                "v18SystemCGradeTile",
                "v18ViewfinderRender",
                "v18ViewfinderBridgeZoom",
                "v18DisplayP3GradeRGBA",
                "v18PrintEngineUnitTest",
                "v18DownsampleGradedSnapshot",
            ]
            guard let pipelines = MetalPipelineCache.loadComputePipelines(
                device: dev,
                engineID: "SysCGrading",
                mslSource: DefinitiveGradingEngine.metalSource,
                functionNames: functionNames
            ),
            let pPrepassBase                 = pipelines["v18PrepassBase"],
            let pViewfinderPrepassBase       = pipelines["v18ViewfinderPrepassBase"],
            let pSeparableBlur4              = pipelines["v18SeparableBlur4"],
            let pPrepassPostSculpt           = pipelines["v18PrepassPostSculpt"],
            let pViewfinderPrepassPostSculpt = pipelines["v18ViewfinderPrepassPostSculpt"],
            let pDualBloomBlurH              = pipelines["v18DualBloomBlurH"],
            let pDualBloomBlurVCombine       = pipelines["v18DualBloomBlurVCombine"],
            let pSystemC                     = pipelines["v18SystemCGradeTile"],
            let pViewfinder                  = pipelines["v18ViewfinderRender"],
            let pViewfinderBridgeZoom        = pipelines["v18ViewfinderBridgeZoom"],
            let pDisplayRGBA                 = pipelines["v18DisplayP3GradeRGBA"],
            let pPrintUnitTest               = pipelines["v18PrintEngineUnitTest"],
            let pDownsampleSnapshot          = pipelines["v18DownsampleGradedSnapshot"] else {
                DefinitiveGradingEngine.log.error("V18 System C Metal pipeline cache load failed")
                Task { @MainActor in DefinitiveEngineStatus.shared.reportError("V18 Metal compile failed") }
                return nil
            }
            self.pPrepassBase                 = pPrepassBase
            self.pViewfinderPrepassBase       = pViewfinderPrepassBase
            self.pSeparableBlur4              = pSeparableBlur4
            self.pPrepassPostSculpt           = pPrepassPostSculpt
            self.pViewfinderPrepassPostSculpt = pViewfinderPrepassPostSculpt
            self.pDualBloomBlurH              = pDualBloomBlurH
            self.pDualBloomBlurVCombine       = pDualBloomBlurVCombine
            self.pSystemC                     = pSystemC
            self.pViewfinder                  = pViewfinder
            self.pViewfinderBridgeZoom        = pViewfinderBridgeZoom
            self.pDisplayRGBA                 = pDisplayRGBA
            self.pPrintUnitTest               = pPrintUnitTest
            self.pDownsampleSnapshot          = pDownsampleSnapshot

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

        func acquireViewfinderPrepassPool(width w: Int, height h: Int, forSnapshot: Bool = false) -> ViewfinderPrepassPool? {
            vfPoolLock.withLock {
                let slot: Int
                if forSnapshot {
                    if let p = snapshotPool, p.width == w, p.height == h { return p }
                    slot = -1
                } else {
                    slot = Int(vfPoolSlotCounter % 3)
                    vfPoolSlotCounter &+= 1
                    if let p = vfPools[slot], p.width == w, p.height == h { return p }
                }
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: w, height: h, mipmapped: false)
                d.usage = [.shaderRead, .shaderWrite]
                d.storageMode = .private
                guard let t0 = device.makeTexture(descriptor: d),
                      let t1 = device.makeTexture(descriptor: d),
                      let t2 = device.makeTexture(descriptor: d),
                      let t3 = device.makeTexture(descriptor: d),
                      let t4 = device.makeTexture(descriptor: d),
                      let t5 = device.makeTexture(descriptor: d),
                      let t6 = device.makeTexture(descriptor: d) else { return nil }
                let created = ViewfinderPrepassPool(
                    width: w, height: h,
                    workA: t0, workB: t1, globalMaps: t2,
                    bloomSrc: t3, bloomNarrowH: t4, bloomWideH: t5, bloomHal: t6
                )
                if forSnapshot {
                    snapshotPool = created
                } else {
                    vfPools[slot] = created
                }
                return created
            }
        }

        func acquireLinearTile(width w: Int, height h: Int) -> MTLTexture? {
            tileLock.withLock {
                if let t = linearTileTex, t.width >= w, t.height >= h { return t }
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

        func beginGradedRingWrite(matching drawableTexture: MTLTexture) -> (slot: Int, texture: MTLTexture, epoch: UInt64)? {
            let w = drawableTexture.width, h = drawableTexture.height
            guard w > 0, h > 0 else { return nil }
            let fmt = drawableTexture.pixelFormat
            return vfGradedLock.withLock {
                var chosen = -1
                for i in 0..<vfGradedRing.count {
                    if i != vfGradedReadyIndex && i != vfOutgoingBridgeSlot
                        && vfGradedWritingCount[i] == 0 && vfGradedReadingCount[i] == 0 {
                        chosen = i
                        break
                    }
                }
                guard chosen >= 0 else { return nil }
                let target: MTLTexture
                if let existing = vfGradedRing[chosen],
                   existing.width == w, existing.height == h, existing.pixelFormat == fmt {
                    target = existing
                } else {
                    let d = MTLTextureDescriptor.texture2DDescriptor(
                        pixelFormat: fmt, width: w, height: h, mipmapped: false
                    )
                    d.usage = [.shaderRead]
                    d.storageMode = .private
                    guard let created = device.makeTexture(descriptor: d) else { return nil }
                    vfGradedRing[chosen] = created
                    target = created
                }
                vfGradedWritingCount[chosen] += 1
                return (chosen, target, vfGradedInvalidatedEpoch)
            }
        }

        func captureOutgoingBridgeFrame() -> Bool {
            vfGradedLock.withLock {
                let idx = vfGradedReadyIndex
                if idx >= 0, idx < vfGradedRing.count,
                   let tex = vfGradedRing[idx],
                   vfGradedWritingCount[idx] == 0 {
                    if vfOutgoingBridgeSlot >= 0 && vfOutgoingBridgeSlot != idx {
                        vfGradedReadingCount[vfOutgoingBridgeSlot] = max(0, vfGradedReadingCount[vfOutgoingBridgeSlot] - 1)
                    }
                    if vfOutgoingBridgeSlot != idx {
                        vfGradedReadingCount[idx] += 1
                        vfOutgoingBridgeSlot = idx
                    }
                    vfOutgoingBridgeTex = tex
                    return true
                }
                return vfOutgoingBridgeTex != nil
            }
        }

        func clearOutgoingBridgeFrame() {
            vfGradedLock.withLock {
                if vfOutgoingBridgeSlot >= 0 && vfOutgoingBridgeSlot < vfGradedReadingCount.count {
                    vfGradedReadingCount[vfOutgoingBridgeSlot] = max(0, vfGradedReadingCount[vfOutgoingBridgeSlot] - 1)
                }
                vfOutgoingBridgeSlot = -1
                vfOutgoingBridgeTex = nil
            }
        }

        func hasOutgoingBridgeFrame() -> Bool {
            vfGradedLock.withLock { vfOutgoingBridgeTex != nil }
        }

        func currentOutgoingBridgeTexture() -> MTLTexture? {
            vfGradedLock.withLock { vfOutgoingBridgeTex }
        }

        func finishGradedRingWrite(slot: Int, epoch: UInt64, generation: Int, succeeded: Bool) {
            vfGradedLock.withLock {
                guard slot >= 0 && slot < vfGradedWritingCount.count else { return }
                vfGradedWritingCount[slot] = max(0, vfGradedWritingCount[slot] - 1)
                if succeeded && epoch == vfGradedInvalidatedEpoch {
                    vfGradedReadyIndex = slot
                    vfGradedGeneration = UInt64(max(0, generation))
                    vfGradedUptime = ProcessInfo.processInfo.systemUptime
                }
            }
        }

        func invalidateGradedRing() {
            vfGradedLock.withLock {
                vfGradedInvalidatedEpoch &+= 1
                vfGradedReadyIndex = -1
                vfGradedUptime = 0
            }
        }

        func acquireGradedRingRead(expectedGeneration: Int?, maxAgeSeconds: TimeInterval) -> (slot: Int, texture: MTLTexture)? {
            let now = ProcessInfo.processInfo.systemUptime
            return vfGradedLock.withLock {
                let idx = vfGradedReadyIndex
                guard idx >= 0, idx < vfGradedRing.count,
                      let tex = vfGradedRing[idx],
                      vfGradedWritingCount[idx] == 0,
                      vfGradedUptime > 0,
                      (now - vfGradedUptime) <= maxAgeSeconds else { return nil }
                if let expectedGeneration, vfGradedGeneration != UInt64(max(0, expectedGeneration)) {
                    return nil
                }
                vfGradedReadingCount[idx] += 1
                return (idx, tex)
            }
        }

        func releaseGradedRingRead(slot: Int) {
            vfGradedLock.withLock {
                guard slot >= 0 && slot < vfGradedReadingCount.count else { return }
                vfGradedReadingCount[slot] = max(0, vfGradedReadingCount[slot] - 1)
            }
        }

        func acquireSnapshotOutRGBA8Locked(width w: Int, height h: Int) -> MTLTexture? {
            if let t = snapshotOutTex, t.width == w, t.height == h { return t }
            let d = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false
            )
            d.usage = [.shaderWrite]
            d.storageMode = .shared
            snapshotOutTex = device.makeTexture(descriptor: d)
            return snapshotOutTex
        }

        func flushTextureCachePeriodicallyIfNeeded() {
            guard let tc = textureCache else { return }
            let shouldFlush: Bool = vfPoolLock.withLock {
                vfFrameCount &+= 1
                return (vfFrameCount & 15) == 0
            }
            if shouldFlush {
                textureCacheLock.withLock {
                    CVMetalTextureCacheFlush(tc, 0)
                }
            }
        }

        func cachedViewfinderMasks(
            masks: V18ProxyMasks,
            maskEpoch: UInt64,
            hasSky: Bool,
            hasPerson: Bool,
            hasDepth: Bool
        ) -> (sky: MTLTexture?, person: MTLTexture?, depth: MTLTexture?) {
            guard maskEpoch != 0 else { return (nil, nil, nil) }

            let (hitSky, hitPer, hitDepth): (MTLTexture?, MTLTexture?, MTLTexture?) = vfMaskCacheLock.withLock {
                let s = (cachedSkyMaskEpoch == maskEpoch) ? cachedSkyTex : nil
                let p = (cachedPersonMaskEpoch == maskEpoch) ? cachedPersonTex : nil
                let d = (cachedDepthMaskEpoch == maskEpoch) ? cachedDepthTex : nil
                return (s, p, d)
            }

            let needSky = hasSky && hitSky == nil
            let needPer = hasPerson && hitPer == nil
            let needDepth = hasDepth && hitDepth == nil

            let resolvedSky: MTLTexture? = needSky
                ? DefinitiveGradingEngine.uploadMaskR16Float(
                    values: masks.skyMask, width: masks.skyWidth, height: masks.skyHeight, device: device
                )
                : (hasSky ? hitSky : nil)
            let resolvedPer: MTLTexture? = needPer
                ? DefinitiveGradingEngine.uploadMaskR16Float(
                    values: masks.personMask, width: masks.personWidth, height: masks.personHeight, device: device
                )
                : (hasPerson ? hitPer : nil)
            let resolvedDepth: MTLTexture? = needDepth
                ? DefinitiveGradingEngine.uploadMaskR16Float(
                    values: masks.depthDisparity, width: masks.depthWidth, height: masks.depthHeight, device: device
                )
                : (hasDepth ? hitDepth : nil)

            if needSky || needPer || needDepth {
                vfMaskCacheLock.withLock {
                    if needSky {
                        cachedSkyMaskEpoch = maskEpoch
                        cachedSkyTex = resolvedSky
                    }
                    if needPer {
                        cachedPersonMaskEpoch = maskEpoch
                        cachedPersonTex = resolvedPer
                    }
                    if needDepth {
                        cachedDepthMaskEpoch = maskEpoch
                        cachedDepthTex = resolvedDepth
                    }
                }
            }

            return (resolvedSky, resolvedPer, resolvedDepth)
        }

        func purgeTilePool() {
            tileLock.withLock {
                linearTileTex = nil
                outRGBA8Tex = nil
                outRGBA16Tex = nil
            }
            vfPoolLock.withLock {
                vfPools = [nil, nil, nil]
                snapshotPool = nil
            }
            vfMaskCacheLock.withLock {
                cachedSkyMaskEpoch = 0
                cachedSkyTex = nil
                cachedPersonMaskEpoch = 0
                cachedPersonTex = nil
                cachedDepthMaskEpoch = 0
                cachedDepthTex = nil
            }
            vfGradedLock.withLock {
                vfGradedInvalidatedEpoch &+= 1
                vfGradedReadyIndex = -1
                vfGradedUptime = 0
                for i in 0..<vfGradedRing.count {
                    if i != vfOutgoingBridgeSlot && vfGradedWritingCount[i] == 0 && vfGradedReadingCount[i] == 0 {
                        vfGradedRing[i] = nil
                    }
                }
            }
            snapshotOutLock.withLock {
                snapshotOutTex = nil
            }
            if let tc = textureCache {
                textureCacheLock.withLock {
                    CVMetalTextureCacheFlush(tc, 0)
                }
            }
        }
    }
}
