import AVFoundation
import CoreImage
import Foundation
import ImageIO
import Metal
import os
import UIKit
import UniformTypeIdentifiers

/// The in-app gallery: originals (DNG, RAW, HEIC, or live-graded MOV videos) + recipe + rendered thumbnail,
/// stored in Documents/Shots. Engineered for instant launch & 120fps scrolling even with 500+ RAWs.
@MainActor
final class Library: ObservableObject {
    struct Shot: Identifiable, Hashable {
        let id: String
        let version: Date
        let isVideo: Bool
        let duration: Double?
        let isFinalizing: Bool

        init(id: String, version: Date, isVideo: Bool = false, duration: Double? = nil, isFinalizing: Bool = false) {
            self.id = id
            self.version = version
            self.isVideo = isVideo
            self.duration = duration
            self.isFinalizing = isFinalizing
        }
    }

    struct VideoMeta: Codable {
        let duration: Double
        let filter: String
        let width: Int
        let height: Int
    }

    @Published private(set) var processingCaptures = 0
    @Published private(set) var shots: [Shot] = []
    /// Bumped whenever an off-main provisional corner thumbnail refinement completes so `CornerGalleryButton`
    /// refreshes immediately if it previously rendered an earlier placeholder.
    @Published private(set) var provisionalThumbTick: Int = 0
    /// Maintained synchronously right before `shots` mutations so `shots` + `videoCount` never trigger
    /// double `@Published` invalidations on `@MainActor`.
    private(set) var videoCount = 0
    @Published var message: String?
    private let dir = URL.documentsDirectory.appending(path: "Shots")
    nonisolated private static let log = Logger(subsystem: "bettercam", category: "library")
    nonisolated private static let thumbnailContext = CIContext(options: [
        .workingColorSpace: Look.workingSpace,
        .cacheIntermediates: false,
    ])
    /// Serial queue guaranteeing at most one `MoGe2ViTS` CoreML depth inference runs at a time.
    nonisolated private static let mogeSerialQueue = DispatchQueue(label: "bettercam.depth.moge", qos: .utility)

    /// O(1) in-memory caches so 120fps scrolling NEVER hits FileManager or JSONDecoder on the main thread!
    private var rawURLCache: [String: URL] = [:]
    private var thumbMap: [String: URL] = [:]
    private var videoIDs: Set<String> = []
    private var recipeCache: [String: Recipe] = [:]
    private var recipeUpdatedAt: [String: Date] = [:]
    private var recipeDiskMtimes: [String: Date] = [:]
    private var recipeTokens: [String: Int] = [:]
    private var thumbTokens: [String: Int] = [:]
    private var exportTokens: [String: Int] = [:]
    private var currentThumbMtimes: [String: Date] = [:]
    private var exportMtimes: [String: Date] = [:]
    private var videoMetaCache: [String: VideoMeta] = [:]

    struct ShotHeaderMeta: Equatable, Sendable {
        let outputSize: CGSize?
        let focal35: Int?
    }

    private struct ShotHeaderMetaKey: Hashable {
        let id: String
        let cropKey: Int
    }

    private var shotHeaderMetaCache: [ShotHeaderMetaKey: ShotHeaderMeta] = [:]
    private var headerMetaInFlight: [ShotHeaderMetaKey: Task<ShotHeaderMeta, Never>] = [:]
    /// Bounded in-memory depth map cache per photo ID (`MTLTexture` `.r16Float`, NOT persisted in JSON `Recipe`).
    private var depthTextureCache: [String: MTLTexture] = [:]
    private var depthTextureOrder: [String] = []
    /// Coalesced in-flight async MoGe-2 depth fallback tasks keyed by photo ID (runs at most once per shot).
    private var depthFallbackTasks: [String: Task<SendableTextureBox, Never>] = [:]
    private static let maxCachedDepthTextures = 16

    private struct SendableTextureBox: @unchecked Sendable {
        let texture: MTLTexture?
    }

    func depthTexture(for id: String) -> MTLTexture? {
        depthTextureCache[id]
    }

    func storeDepthTexture(_ texture: MTLTexture?, for id: String) {
        depthTextureOrder.removeAll { $0 == id }
        guard let texture else {
            depthTextureCache.removeValue(forKey: id)
            return
        }
        depthTextureCache[id] = texture
        depthTextureOrder.insert(id, at: 0)
        if depthTextureOrder.count > Self.maxCachedDepthTextures {
            for evicted in depthTextureOrder.dropFirst(Self.maxCachedDepthTextures) {
                depthTextureCache.removeValue(forKey: evicted)
            }
            depthTextureOrder = Array(depthTextureOrder.prefix(Self.maxCachedDepthTextures))
        }
    }

    /// Thermal-gated async MoGe-2 depth fallback for 1x `bayerBurst` / 48MP / reopened stills
    /// where live `AVDepthData` (`depthTextureCache[id]`) is unavailable.
    /// 1. Returns `depthTextureCache[id]` immediately if present.
    /// 2. Checks `< 1ms` disk sidecar `DepthEngine.loadCached(for: rawURL)` -> `.r16Float` `MTLTexture`.
    /// 3. Checks `ProcessInfo.processInfo.thermalState`: skips MoGe-2 under `.serious` / `.critical`.
    /// 4. Coalesces concurrent requests per `id` so MoGe-2 runs at most once per shot off the main actor.
    func ensureDepthTextureFallback(
        for id: String,
        rawURL: URL,
        proxyImage: CGImage? = nil
    ) async -> MTLTexture? {
        guard !isVideo(id) else { return nil }
        if let cached = depthTextureCache[id] {
            return cached
        }
        if let inFlight = depthFallbackTasks[id] {
            return await inFlight.value.texture
        }
        let thumbURL = thumb(id)
        let currentThumbURL = currentThumb(id)
        let shotRecipe = recipe(id)
        let crop = shotRecipe.crop
        let baseExposure = shotRecipe.baseExposure
        let task = Task<SendableTextureBox, Never> { @MainActor [weak self] in
            let box = await Task.detached(priority: .utility) { () -> SendableTextureBox in
                autoreleasepool {
                    guard let device = DefinitiveTechnicalIQEngine.sharedDevice else {
                        return SendableTextureBox(texture: nil)
                    }
                    // Step 2: Fast <1ms disk sidecar check (works even under thermal throttling — zero ML work).
                    if let cachedMap = DepthEngine.loadCached(for: rawURL),
                       let tex = cachedMap.makeNormalizedMTLTexture(device: device) {
                        return SendableTextureBox(texture: tex)
                    }
                    guard !Task.isCancelled else { return SendableTextureBox(texture: nil) }
                    // Step 3: Thermal & memory footprint guard before invoking MoGe-2 ViT-S CoreML inference.
                    let thermal = ProcessInfo.processInfo.thermalState
                    if thermal == .serious || thermal == .critical {
                        Self.log.info("Skipping MoGe-2 depth fallback for \(id, privacy: .public) (thermal=\(thermal.rawValue))")
                        return SendableTextureBox(texture: nil)
                    }
                    let memMB = Look.footprintMB()
                    if memMB >= 550.0 {
                        Self.log.info("Skipping MoGe-2 depth fallback for \(id, privacy: .public) (mem=\(Int(memMB))MB >= 550MB)")
                        return SendableTextureBox(texture: nil)
                    }
                    // Step 4: Serialize MoGe-2 CoreML inference so 2 shots can never run simultaneously.
                    return Self.mogeSerialQueue.sync {
                        autoreleasepool {
                            guard !Task.isCancelled else { return SendableTextureBox(texture: nil) }
                            if let cachedMap = DepthEngine.loadCached(for: rawURL),
                               let tex = cachedMap.makeNormalizedMTLTexture(device: device) {
                                return SendableTextureBox(texture: tex)
                            }
                            let curMemMB = Look.footprintMB()
                            if curMemMB >= 550.0 {
                                Self.log.info("Skipping serialized MoGe-2 depth fallback for \(id, privacy: .public) (mem=\(Int(curMemMB))MB >= 550MB)")
                                return SendableTextureBox(texture: nil)
                            }
                            guard let proxyCI = Self.resolveDepthProxyCIImage(
                                proxyImage: proxyImage,
                                currentThumbURL: currentThumbURL,
                                thumbURL: thumbURL,
                                rawURL: rawURL,
                                crop: crop,
                                baseExposure: baseExposure
                            ) else {
                                return SendableTextureBox(texture: nil)
                            }
                            guard !Task.isCancelled else { return SendableTextureBox(texture: nil) }
                            guard let map = DepthEngine.ensureDepth(for: rawURL, rgbImage: proxyCI),
                                  let tex = map.makeNormalizedMTLTexture(device: device) else {
                                return SendableTextureBox(texture: nil)
                            }
                            return SendableTextureBox(texture: tex)
                        }
                    }
                }
            }.value
            if let self {
                self.depthFallbackTasks.removeValue(forKey: id)
                if let tex = box.texture, !self.deletedInFlightIDs.contains(id), self.rawURLCache[id] != nil {
                    self.storeDepthTexture(tex, for: id)
                }
            }
            return box
        }
        depthFallbackTasks[id] = task
        return await task.value.texture
    }

    nonisolated private static func resolveDepthProxyCIImage(
        proxyImage: CGImage?,
        currentThumbURL: URL,
        thumbURL: URL,
        rawURL: URL,
        crop: Double,
        baseExposure: Double
    ) -> CIImage? {
        if let proxyImage {
            return CIImage(cgImage: proxyImage)
        }
        let fm = FileManager.default
        for candidate in [currentThumbURL, thumbURL] {
            guard fm.fileExists(atPath: candidate.path),
                  let src = CGImageSourceCreateWithURL(candidate as CFURL, nil) else { continue }
            let opts: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceThumbnailMaxPixelSize: 768,
            ]
            if let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) {
                return CIImage(cgImage: cg)
            }
        }
        guard fm.fileExists(atPath: rawURL.path) else { return nil }
        return Look.developBase(rawURL, crop: crop, exposure: baseExposure, maxSide: 768)
    }

    /// Crisp 2400px screen-native Display P3 RAM cache (~14 shots) fed by <3ms hardware ImageIO decodes
    /// from `<id>.v<N>.jpg` (2400px) or `<id>.export.v<N>.jpg` — makes gallery opens & swipes 0ms razor-sharp!
    private static let displayCache: NSCache<NSString, UIImage> = {
        let c = NSCache<NSString, UIImage>()
        c.countLimit = 14
        c.totalCostLimit = 140 * 1024 * 1024
        return c
    }()
    private static let displayDecodeQueue: OperationQueue = {
        let q = OperationQueue()
        q.name = "bettercam.library.display"
        q.maxConcurrentOperationCount = 2
        q.qualityOfService = .userInitiated
        return q
    }()
    private var displayInFlight: Set<String> = []

    /// 3-shot LRU decoded guide cache so swiping between photos in the editor is 0 ms instant.
    private var recentBases: [(key: DevelopmentKey, image: CIImage)] = []
    /// 3-shot LRU pre-optics scene-linear RAW cache so changing aperture or tapping to refocus skips CIRAWFilter (~50ms)!
    private var recentRawBases: [(key: RawBaseKey, image: CIImage)] = []
    private static let maxCachedBases = 3

    private struct RawBaseKey: Hashable {
        let url: URL
        let crop: Double
        let exposure: Double
        let family: Int
        let outputSource: String?
        init(_ url: URL, _ r: Recipe) {
            self.url = url
            crop = r.crop
            exposure = r.baseExposure
            family = r.developmentFamily
            outputSource = r.outputSource
        }
    }

    private struct DevelopmentKey: Hashable {
        let url: URL
        let crop: Double
        let exposure: Double
        let family: Int
        let outputSource: String?
        let focusXKey: Int
        let focusYKey: Int
        init(_ url: URL, _ r: Recipe) {
            self.url = url; crop = r.crop; exposure = r.baseExposure; family = r.developmentFamily
            outputSource = r.outputSource
            let fp = r.focusPoint ?? [0.5, 0.46]
            focusXKey = Int(((fp.first ?? 0.5) * 1000.0).rounded())
            focusYKey = Int(((fp.count >= 2 ? fp[1] : 0.46) * 1000.0).rounded())
        }
    }
    private var developments: [DevelopmentKey: Task<CIImage?, Never>] = [:]
    private var pendingRecipes: [String: Task<Recipe, Never>] = [:]
    private var normalizationTasks: [String: Task<Recipe, Never>] = [:]
    private var provisionalWaiters: [String: [CheckedContinuation<Void, Never>]] = [:]
    private var provisionalIDs: Set<String> = []
    private var provisionalRawExt: [String: String] = [:]
    private var finalizingStartedIDs: Set<String> = []
    private var deletedInFlightIDs: Set<String> = []
    private var activeProcessingIDs: Set<String> = []
    private var thumbnailsInFlight: Set<String> = []
    private var savingIDs: Set<String> = []
    /// Strong in-memory provisional images (immune to `NSCache` eviction under bracket RAW memory pressure)
    /// so CameraView's corner pill (`<= 320px` square) and GalleryView's viewer (`<= 1024px`) render
    /// synchronously on frame 0 with zero disk/cache miss. Capped at 6 entries and cleared in `commitThumbnail`.
    private var inMemoryProvisionalThumbs: [String: UIImage] = [:]
    private var inMemoryProvisionalPreviews: [String: UIImage] = [:]
    private var inMemoryProvisionalOrder: [String] = []
    private static let maxInMemoryProvisionalEntries = 6
    /// Strong 1-entry cache of the most recently finalized top-shot corner thumbnail (`<= 640px`),
    /// immune to `NSCache` eviction under RAW/bracket memory pressure so CameraView's corner pill
    /// always resolves synchronously with zero black flash.
    private var lastCommittedCornerThumb: (id: String, image: UIImage)?

    func provisionalThumbImage(for id: String) -> UIImage? {
        inMemoryProvisionalThumbs[id]
    }

    func cornerThumbImage(for id: String) -> UIImage? {
        if let provisional = inMemoryProvisionalThumbs[id] {
            return provisional
        }
        if let committed = lastCommittedCornerThumb, committed.id == id {
            return committed.image
        }
        return nil
    }

    func provisionalPreviewImage(for id: String) -> UIImage? {
        inMemoryProvisionalPreviews[id]
    }

    private func storeProvisionalImages(id: String, cornerThumb: UIImage, preview: UIImage) {
        inMemoryProvisionalOrder.removeAll { $0 == id }
        inMemoryProvisionalThumbs[id] = cornerThumb
        inMemoryProvisionalPreviews[id] = preview
        inMemoryProvisionalOrder.insert(id, at: 0)
        if inMemoryProvisionalOrder.count > Self.maxInMemoryProvisionalEntries {
            for evicted in inMemoryProvisionalOrder.dropFirst(Self.maxInMemoryProvisionalEntries) {
                inMemoryProvisionalThumbs.removeValue(forKey: evicted)
                inMemoryProvisionalPreviews.removeValue(forKey: evicted)
            }
            inMemoryProvisionalOrder = Array(inMemoryProvisionalOrder.prefix(Self.maxInMemoryProvisionalEntries))
        }
    }

    private func removeProvisionalImages(for id: String) {
        inMemoryProvisionalThumbs.removeValue(forKey: id)
        inMemoryProvisionalPreviews.removeValue(forKey: id)
        inMemoryProvisionalOrder.removeAll { $0 == id }
    }

    /// Fast `< 1 ms` CPU center-cropped square corner thumbnail (`<= 320px`) in Display P3 RGBA8.
    nonisolated static func makeCornerThumbCGImage(from cg: CGImage, side: Int = 320) -> CGImage? {
        let w = cg.width
        let h = cg.height
        guard w > 0, h > 0, side > 0 else { return nil }
        let cropSide = min(w, h)
        let targetSide = min(side, cropSide)
        let cropX = (w - cropSide) / 2
        let cropY = (h - cropSide) / 2
        let source = (w == h) ? cg : (cg.cropping(to: CGRect(x: cropX, y: cropY, width: cropSide, height: cropSide)) ?? cg)
        if source.width == targetSide && source.height == targetSide {
            return source
        }
        guard let ctx = CGContext(
            data: nil,
            width: targetSide,
            height: targetSide,
            bitsPerComponent: 8,
            bytesPerRow: targetSide * 4,
            space: Look.outputSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else {
            return source
        }
        ctx.interpolationQuality = .medium
        ctx.draw(source, in: CGRect(x: 0, y: 0, width: targetSide, height: targetSide))
        return ctx.makeImage() ?? source
    }

    /// Thread-safe state mirrored off-main so detached `.utility` / `ioQueue` writes never overwrite
    /// finalized thumbnails or recreate files for a shot deleted while finalizing.
    nonisolated private static let inFlightStateLock = NSLock()
    nonisolated(unsafe) private static var deletedInFlightStatic: Set<String> = []
    nonisolated(unsafe) private static var finalizedThumbStatic: Set<String> = []
    nonisolated private static let viewfinderActiveLock = NSLock()
    nonisolated(unsafe) private static var viewfinderActiveStatic: Bool = true
    private var viewfinderActive: Bool = true
    private var backfillResumeWorkItem: DispatchWorkItem?
    private var backfillReadyUptime: TimeInterval = .infinity
    private static let backfillResumeDelaySeconds: TimeInterval = 0.50

    nonisolated static var isViewfinderActive: Bool {
        viewfinderActiveLock.withLock { viewfinderActiveStatic }
    }

    /// Pauses background gallery thumbnail upgrade backfill while the live camera viewfinder is active,
    /// and defers resuming `backfillQueue` by 500ms (>= 450ms) on Gallery open so the spring transition stays 120fps.
    func setViewfinderActive(_ active: Bool) {
        viewfinderActive = active
        Self.viewfinderActiveLock.withLock {
            Self.viewfinderActiveStatic = active
        }
        backfillResumeWorkItem?.cancel()
        backfillResumeWorkItem = nil
        if active {
            backfillReadyUptime = .infinity
            Self.backfillQueue.isSuspended = true
        } else {
            let delay = Self.backfillResumeDelaySeconds
            backfillReadyUptime = ProcessInfo.processInfo.systemUptime + delay
            let work = DispatchWorkItem { [weak self] in
                guard let self, !self.viewfinderActive else { return }
                Self.backfillQueue.isSuspended = false
                self.backfillResumeWorkItem = nil
            }
            backfillResumeWorkItem = work
            DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: work)
        }
    }
    nonisolated private static let idGenLock = NSLock()
    nonisolated(unsafe) private static var lastGeneratedIDBase: String = ""
    nonisolated(unsafe) private static var lastGeneratedIDSeq: Int = 0
    nonisolated private static let idFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss-SSS"
        return f
    }()

    nonisolated private static func markDeletedInFlight(_ id: String) {
        inFlightStateLock.withLock { _ = deletedInFlightStatic.insert(id) }
    }
    nonisolated private static func clearDeletedInFlight(_ id: String) {
        inFlightStateLock.withLock { _ = deletedInFlightStatic.remove(id) }
    }
    nonisolated private static func isDeletedInFlight(_ id: String) -> Bool {
        inFlightStateLock.withLock { deletedInFlightStatic.contains(id) }
    }
    nonisolated private static func markThumbFinalized(_ id: String) {
        inFlightStateLock.withLock { _ = finalizedThumbStatic.insert(id) }
    }
    nonisolated private static func clearThumbFinalized(_ id: String) {
        inFlightStateLock.withLock { _ = finalizedThumbStatic.remove(id) }
    }
    nonisolated private static func isThumbFinalized(_ id: String) -> Bool {
        inFlightStateLock.withLock { finalizedThumbStatic.contains(id) }
    }

    private func setProcessing(_ id: String, active: Bool) {
        if active {
            activeProcessingIDs.insert(id)
        } else {
            activeProcessingIDs.remove(id)
        }
        if processingCaptures != activeProcessingIDs.count {
            processingCaptures = activeProcessingIDs.count
        }
    }

    private func waitForProvisionalResolution(_ id: String) async {
        guard provisionalIDs.contains(id), !finalizingStartedIDs.contains(id), !deletedInFlightIDs.contains(id) else {
            return
        }
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            if !provisionalIDs.contains(id) || finalizingStartedIDs.contains(id) || deletedInFlightIDs.contains(id) {
                cont.resume()
            } else {
                provisionalWaiters[id, default: []].append(cont)
            }
        }
    }

    private func resumeProvisionalWaiters(for id: String) {
        guard let waiters = provisionalWaiters.removeValue(forKey: id) else { return }
        for cont in waiters { cont.resume() }
    }

    /// Generates a collision-free shot ID synchronously from any thread (matching `newID()` format).
    nonisolated static func makeProvisionalID() -> String {
        idGenLock.withLock {
            let base = idFormatter.string(from: .now)
            if base == lastGeneratedIDBase {
                lastGeneratedIDSeq += 1
                return "\(base)-\(lastGeneratedIDSeq)"
            } else {
                lastGeneratedIDBase = base
                lastGeneratedIDSeq = 0
                return base
            }
        }
    }

    /// Generates a collision-free shot ID on MainActor and immediately reserves it in `savingIDs`.
    func reserveShotID() -> String {
        let id = newID()
        savingIDs.insert(id)
        return id
    }

    private static let legacyThumbVersions = [74, 73, 72, 71, 70, 69, 68, 67, 66, 65, 64, 63, 62, 52, 51, 50, 33, 32, 31, 29, 28, 27, 25, 24]

    init() {
        DispatchQueue.global(qos: .background).async { Self.clearExports() }
        reloadAsync()
    }

    /// O(1) cached original URL lookup — ZERO `FileManager.fileExists` syscalls on `@MainActor`!
    func raw(_ id: String) -> URL {
        if let cached = rawURLCache[id] { return cached }
        if videoIDs.contains(id) {
            let u = dir.appending(path: "\(id).mov")
            rawURLCache[id] = u
            return u
        }
        if let ext = provisionalRawExt[id] {
            return dir.appending(path: "\(id).\(ext)")
        }
        return dir.appending(path: "\(id).dng")
    }

    private func hasRawOnDisk(_ id: String) -> Bool {
        !deletedInFlightIDs.contains(id) && rawURLCache[id] != nil
    }

    private func cropCacheKey(_ crop: Double) -> Int {
        Int((crop * 1000.0).rounded())
    }

    /// O(1) synchronous RAM lookup for a shot's `outputSize` & `focalLength35mm` (ZERO `@MainActor` ImageIO!).
    func cachedHeaderMeta(for id: String, crop: Double) -> ShotHeaderMeta? {
        shotHeaderMetaCache[ShotHeaderMetaKey(id: id, cropKey: cropCacheKey(crop))]
    }

    /// Computes & caches `Look.outputSize` and `Look.focalLength35mm` off `@MainActor` (coalesced per shot+crop).
    func loadHeaderMeta(for id: String, crop: Double) async -> ShotHeaderMeta {
        let key = ShotHeaderMetaKey(id: id, cropKey: cropCacheKey(crop))
        if let cached = shotHeaderMetaCache[key] { return cached }
        if let inFlight = headerMetaInFlight[key] { return await inFlight.value }
        let url = raw(id)
        let task = Task<ShotHeaderMeta, Never> { @MainActor [weak self] in
            let meta = await Task.detached(priority: .userInitiated) { () -> ShotHeaderMeta in
                autoreleasepool {
                    ShotHeaderMeta(
                        outputSize: Look.outputSize(url, crop: crop),
                        focal35: Look.focalLength35mm(url, crop: crop)
                    )
                }
            }.value
            if let self {
                self.headerMetaInFlight.removeValue(forKey: key)
                if !self.deletedInFlightIDs.contains(id), (meta.outputSize != nil || meta.focal35 != nil) {
                    self.shotHeaderMetaCache[key] = meta
                }
            }
            return meta
        }
        headerMetaInFlight[key] = task
        return await task.value
    }

    private func clearHeaderMeta(for id: String) {
        for key in shotHeaderMetaCache.keys where key.id == id {
            shotHeaderMetaCache.removeValue(forKey: key)
        }
        for key in headerMetaInFlight.keys where key.id == id {
            headerMetaInFlight.removeValue(forKey: key)?.cancel()
        }
    }

    func isVideo(_ id: String) -> Bool {
        videoIDs.contains(id)
    }

    /// True while background System A burst merge / RAW normalization / 2400px Display P3 development is still running for `id`.
    func isProcessing(_ id: String) -> Bool {
        if provisionalIDs.contains(id) || pendingRecipes[id] != nil || savingIDs.contains(id) {
            return true
        }
        if let shot = shots.first(where: { $0.id == id }) {
            return shot.isFinalizing || shot.version == .distantPast
        }
        return false
    }

    /// O(1) cached video metadata lookup — pre-populated on `ioQueue` (ZERO `@MainActor` disk I/O!).
    func videoMeta(_ id: String) -> VideoMeta? {
        videoMetaCache[id]
    }

    func videoFilterName(_ id: String) -> String? {
        videoMeta(id).map { Filter.named($0.filter).name }
    }

    /// O(1) cached thumbnail URL lookup — zero disk `stat()` syscalls during scrolling!
    func thumb(_ id: String) -> URL {
        if let hit = thumbMap[id] { return hit }
        if videoIDs.contains(id) {
            let u = dir.appending(path: "\(id).poster.jpg")
            thumbMap[id] = u
            return u
        }
        let u = currentThumb(id)
        thumbMap[id] = u
        return u
    }

    private func currentThumb(_ id: String) -> URL {
        dir.appending(path: "\(id).\(Look.cacheVersionTag).jpg")
    }
    func exportCacheURL(_ id: String) -> URL {
        dir.appending(path: "\(id).export.\(Look.cacheVersionTag).jpg")
    }
    func exportHEIFCacheURL(_ id: String) -> URL {
        dir.appending(path: "\(id).export.\(Look.cacheVersionTag).heic")
    }
    private func recipeURL(_ id: String) -> URL { dir.appending(path: "\(id).json") }
    private func videoMetaURL(_ id: String) -> URL { dir.appending(path: "\(id).video.json") }

    private func displayCacheKeyString(for id: String) -> String {
        "\(id)#\(Look.cacheVersionTag)#\(recipeTokens[id] ?? 0)"
    }

    private func displayCacheKey(for id: String) -> NSString {
        displayCacheKeyString(for: id) as NSString
    }

    /// True when an on-disk V2/V1 shot only has an older-version preview (e.g. right after an app update)
    /// and should lazily upgrade to a crisp 1280px `.v<Look.version>.jpg`.
    func needsVersionUpgrade(_ id: String) -> Bool {
        guard !isVideo(id), !savingIDs.contains(id) else { return false }
        guard thumb(id) != currentThumb(id) else { return false }
        return recipe(id).profile != nil
    }

    /// Returns the persistent full-res Display P3 master JPEG if it exists and matches the current recipe.
    /// O(1) RAM lookup — ZERO synchronous `stat()` syscalls on `@MainActor`!
    func freshExportURL(for id: String) -> URL? {
        guard !isVideo(id), !savingIDs.contains(id) else { return nil }
        guard let expDate = exportMtimes[id] else { return nil }
        let url = exportCacheURL(id)
        if let curTok = recipeTokens[id], curTok > 0 {
            return exportTokens[id] == curTok ? url : nil
        }
        if let memDate = recipeUpdatedAt[id], expDate.addingTimeInterval(0.5) < memDate { return nil }
        if let diskDate = recipeDiskMtimes[id], expDate.addingTimeInterval(2.0) < diskDate { return nil }
        return url
    }

    /// Returns the current-version crisp 2400px preview JPEG (`<id>.v<N>.jpg`) if present and up to date.
    /// O(1) RAM lookup — ZERO synchronous `stat()` syscalls on `@MainActor`!
    func freshThumbURL(for id: String) -> URL? {
        guard !isVideo(id), !savingIDs.contains(id) else { return nil }
        guard let thumbDate = currentThumbMtimes[id] else { return nil }
        let url = currentThumb(id)
        if let curTok = recipeTokens[id], curTok > 0 {
            return thumbTokens[id] == curTok ? url : nil
        }
        if let memDate = recipeUpdatedAt[id], thumbDate.addingTimeInterval(0.5) < memDate { return nil }
        if let diskDate = recipeDiskMtimes[id], thumbDate.addingTimeInterval(2.0) < diskDate { return nil }
        return url
    }

    /// Best fresh Display P3 JPEG for instant <3ms full-screen display: full-res export master if saved, else 1280px preview.
    func freshDisplayURL(for id: String) -> URL? {
        freshExportURL(for: id) ?? freshThumbURL(for: id)
    }

    /// O(1) synchronous RAM hit for instant frame-0 PhotoView presentation (0ms, zero disk/RAW I/O).
    func cachedDisplayImage(for id: String) -> UIImage? {
        if let provisional = inMemoryProvisionalPreviews[id] { return provisional }
        return Self.displayCache.object(forKey: displayCacheKey(for: id))
    }

    /// Stores a rendered crisp Display P3 image into the RAM display cache for instant reopen/swipe.
    func cacheDisplayImage(_ image: UIImage, for id: String) {
        let cost = Int(image.size.width * image.size.height * 4)
        Self.displayCache.setObject(image, forKey: displayCacheKey(for: id), cost: cost)
    }

    /// Hardware-accelerated ImageIO 2400px screen-native Display P3 decode (<4ms) from disk JPEG.
    nonisolated static func decodeDisplayJPEG(at url: URL, maxPixelSize: Int = Int(Look.guideSide)) -> UIImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else { return nil }
        let img = UIImage(cgImage: cg)
        return img.preparingForDisplay() ?? img
    }

    /// Hardware-accelerated ImageIO Display P3 decode (<4ms) directly from in-memory JPEG data.
    nonisolated private static func decodeDisplayJPEG(data: Data, maxPixelSize: Int = Int(Look.guideSide)) -> UIImage? {
        guard let src = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else { return nil }
        let img = UIImage(cgImage: cg)
        return img.preparingForDisplay() ?? img
    }

    /// Preheats a shot's crisp 2400px Display P3 image into RAM for zero-lag swiping (ZERO 12MP/48MP background floods!).
    /// When `allowRawBackfill == false`, only decodes already-fresh cached display JPEGs and NEVER spawns competing
    /// `ensureThumbnail` RAW decodes.
    func preheatDisplay(_ id: String, allowRawBackfill: Bool = true) {
        guard !viewfinderActive else { return }
        guard !isVideo(id), !savingIDs.contains(id) else { return }
        let keyStr = displayCacheKeyString(for: id)
        if Self.displayCache.object(forKey: keyStr as NSString) != nil { return }
        guard displayInFlight.insert(id).inserted else { return }
        guard let displayURL = freshDisplayURL(for: id) else {
            displayInFlight.remove(id)
            if allowRawBackfill, needsVersionUpgrade(id) {
                Task { await self.ensureThumbnail(id) }
            }
            return
        }
        Self.displayDecodeQueue.addOperation { [weak self] in
            let decoded = autoreleasepool { Self.decodeDisplayJPEG(at: displayURL, maxPixelSize: Int(Look.guideSide)) }
            DispatchQueue.main.async {
                guard let self else { return }
                self.displayInFlight.remove(id)
                if let decoded,
                   !self.deletedInFlightIDs.contains(id),
                   self.rawURLCache[id] != nil,
                   self.displayCacheKeyString(for: id) == keyStr {
                    let cost = Int(decoded.size.width * decoded.size.height * 4)
                    Self.displayCache.setObject(decoded, forKey: keyStr as NSString, cost: cost)
                }
            }
        }
    }

    /// Loads the crisp 2400px Display P3 image from RAM or fresh disk JPEG (<4ms). Returns nil if uncached/stale.
    func loadDisplayImage(for id: String) async -> UIImage? {
        guard !isVideo(id) else { return nil }
        let key = displayCacheKey(for: id)
        if let hit = Self.displayCache.object(forKey: key) { return hit }
        guard let displayURL = freshDisplayURL(for: id) else { return nil }
        let decoded: UIImage? = await withCheckedContinuation { cont in
            Self.displayDecodeQueue.addOperation {
                cont.resume(returning: autoreleasepool { Self.decodeDisplayJPEG(at: displayURL, maxPixelSize: Int(Look.guideSide)) })
            }
        }
        if let decoded,
           !deletedInFlightIDs.contains(id),
           rawURLCache[id] != nil,
           displayCacheKey(for: id) == key {
            let cost = Int(decoded.size.width * decoded.size.height * 4)
            Self.displayCache.setObject(decoded, forKey: key, cost: cost)
        }
        return decoded
    }

    /// Returns a guaranteed fresh full-res Display P3 JPEG at `<id>.export.v<N>.jpg` on-demand when saving or sharing
    /// (0.1ms if already exported; never runs speculative 12MP/48MP background GPU renders during shooting or browsing).
    func ensureExportFile(for id: String, recipe: Recipe? = nil) async -> (url: URL, rendered: Bool)? {
        guard !isVideo(id) else { return nil }
        let resolvedRecipe: Recipe
        if let recipe {
            resolvedRecipe = recipe
        } else {
            resolvedRecipe = await load(id)
        }
        guard resolvedRecipe.profile != nil else { return nil }
        if let fresh = freshExportURL(for: id), resolvedRecipe == self.recipe(id) {
            return (fresh, false)
        }
        guard hasRawOnDisk(id) else { return nil }
        let src = raw(id)
        let dst = exportCacheURL(id)
        let expectedToken = recipeTokens[id] ?? 0
        var resolvedDepth = depthTexture(for: id)
        if resolvedRecipe.v9Look != nil, resolvedDepth == nil {
            resolvedDepth = await ensureDepthTextureFallback(for: id, rawURL: src)
        }
        let depthBox = SendableTextureBox(texture: resolvedDepth)
        let writtenDate: Date? = await Task.detached(priority: .userInitiated) {
            autoreleasepool { Self.writeExportCacheOffMain(source: src, recipe: resolvedRecipe, depthTexture: depthBox.texture, to: dst) }
        }.value
        guard let writtenDate else { return nil }
        exportMtimes[id] = writtenDate
        if (recipeTokens[id] ?? 0) == expectedToken {
            exportTokens[id] = expectedToken
        }
        return (dst, true)
    }

    /// Returns a guaranteed fresh full-res Display P3 10-bit HEIF master at `<id>.export.<tag>.heic`
    /// for archival Photos / Files export (falls back cleanly to JPEG only if HEIF10 is unavailable).
    func ensureHEIF10ExportFile(for id: String, recipe: Recipe? = nil) async -> (url: URL, rendered: Bool)? {
        guard !isVideo(id) else { return nil }
        let resolvedRecipe: Recipe
        if let recipe {
            resolvedRecipe = recipe
        } else {
            resolvedRecipe = await load(id)
        }
        guard resolvedRecipe.profile != nil else { return nil }
        guard hasRawOnDisk(id) else { return nil }
        let src = raw(id)
        let dst = exportHEIFCacheURL(id)
        var resolvedDepth = depthTexture(for: id)
        if resolvedRecipe.v9Look != nil, resolvedDepth == nil {
            resolvedDepth = await ensureDepthTextureFallback(for: id, rawURL: src)
        }
        let depthBox = SendableTextureBox(texture: resolvedDepth)
        let ok: Bool = await Task.detached(priority: .userInitiated) {
            autoreleasepool { Self.writeHEIF10ExportCacheOffMain(source: src, recipe: resolvedRecipe, depthTexture: depthBox.texture, to: dst) }
        }.value
        guard ok else { return await ensureExportFile(for: id, recipe: resolvedRecipe) }
        return (dst, true)
    }

    nonisolated private static func writeHEIF10ExportCacheOffMain(source: URL, recipe: Recipe, depthTexture: MTLTexture?, to dst: URL) -> Bool {
        let fm = FileManager.default
        guard fm.fileExists(atPath: source.path) else { return false }
        let tmp = dst.deletingLastPathComponent().appending(path: ".\(dst.lastPathComponent).\(UUID().uuidString).tmp")
        defer { try? fm.removeItem(at: tmp) }
        guard Look.writeHEIF10(source, recipe: recipe, to: tmp, depthTexture: depthTexture) else { return false }
        do {
            if fm.fileExists(atPath: dst.path) { try fm.removeItem(at: dst) }
            try fm.moveItem(at: tmp, to: dst)
            return true
        } catch {
            return false
        }
    }

    nonisolated private static func writeExportCacheOffMain(source: URL, recipe: Recipe, depthTexture: MTLTexture?, to dst: URL) -> Date? {
        let fm = FileManager.default
        guard fm.fileExists(atPath: source.path) else { return nil }
        let tmp = dst.deletingLastPathComponent().appending(path: ".\(dst.lastPathComponent).\(UUID().uuidString).tmp")
        defer { try? fm.removeItem(at: tmp) }
        guard Look.writeJPEG(source, recipe: recipe, to: tmp, depthTexture: depthTexture) else { return nil }
        do {
            if fm.fileExists(atPath: dst.path) { try fm.removeItem(at: dst) }
            try fm.moveItem(at: tmp, to: dst)
            return (try? dst.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .now
        } catch {
            return nil
        }
    }

    private func storeCachedBase(_ key: DevelopmentKey, _ image: CIImage) {
        recentBases.removeAll { $0.key == key }
        recentBases.insert((key, image), at: 0)
        if recentBases.count > Self.maxCachedBases {
            recentBases.removeLast(recentBases.count - Self.maxCachedBases)
        }
    }

    private func storeCachedRawBase(_ key: RawBaseKey, _ image: CIImage) {
        recentRawBases.removeAll { $0.key == key }
        recentRawBases.insert((key, image), at: 0)
        if recentRawBases.count > Self.maxCachedBases {
            recentRawBases.removeLast(recentRawBases.count - Self.maxCachedBases)
        }
    }

    func prefetch(_ id: String) {
        guard !isVideo(id) else { return }
        let r = recipe(id)
        guard r.profile != nil else { return }
        let url = raw(id)
        let key = DevelopmentKey(url, r)
        guard !recentBases.contains(where: { $0.key == key }), developments[key] == nil else { return }
        Task { _ = await developed(url, recipe: r, priority: .low) }
    }

    /// Generates the 320px square corner thumbnail off `@MainActor` so rapid back-to-back captures
    /// and immediate Gallery opens never incur synchronous CPU `CGContext` resampling on the main thread.
    private func refineProvisionalCornerThumbOffMain(from preview: CGImage, id: String, thumbURL: URL) {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let refined: UIImage? = autoreleasepool {
                Self.makeCornerThumbCGImage(from: preview, side: 320).map { UIImage(cgImage: $0) }
            }
            guard let refined else { return }
            DispatchQueue.main.async {
                guard let self,
                      self.provisionalIDs.contains(id),
                      !self.deletedInFlightIDs.contains(id),
                      self.inMemoryProvisionalThumbs[id] != nil else { return }
                self.inMemoryProvisionalThumbs[id] = refined
                Thumb.cacheImage(refined, for: thumbURL, version: .distantPast)
                self.provisionalThumbTick &+= 1
            }
        }
    }

    /// Instant `< 50ms` provisional shot insertion immediately on shutter press:
    /// stores strong in-memory `<= 320px` corner thumbnail and `<= 1024px` viewer preview (immune to `NSCache`
    /// eviction under bracket RAW memory pressure), also seeds `Thumb` & `displayCache`, sets up a finalization
    /// gate in `pendingRecipes[id]`, writes provisional JPEG + recipe asynchronously off-main purely for crash
    /// recovery, and publishes `Shot(..., isFinalizing: true)` immediately to CameraView & GalleryView!
    func insertProvisionalShot(
        id: String,
        preview: CGImage,
        cornerThumb: CGImage? = nil,
        recipe: Recipe,
        rawExt: String = "dng"
    ) {
        guard !deletedInFlightIDs.contains(id), !finalizingStartedIDs.contains(id) else { return }
        savingIDs.insert(id)
        provisionalIDs.insert(id)
        provisionalRawExt[id] = rawExt
        rawURLCache[id] = dir.appending(path: "\(id).\(rawExt)")
        setProcessing(id, active: true)

        recipeCache[id] = recipe
        recipeUpdatedAt[id] = .now
        recipeTokens[id, default: 0] += 1

        let tURL = currentThumb(id)
        thumbMap[id] = tURL
        let previewUI = UIImage(cgImage: preview)
        let cornerUI = cornerThumb.map { UIImage(cgImage: $0) } ?? previewUI
        storeProvisionalImages(id: id, cornerThumb: cornerUI, preview: previewUI)
        Thumb.cacheImage(cornerUI, for: tURL, version: .distantPast)
        cacheDisplayImage(previewUI, for: id)
        if cornerThumb == nil {
            refineProvisionalCornerThumbOffMain(from: preview, id: id, thumbURL: tURL)
        }

        if pendingRecipes[id] == nil {
            pendingRecipes[id] = Task<Recipe, Never> { @MainActor [weak self] in
                guard let self else { return recipe }
                await self.waitForProvisionalResolution(id)
                if let normTask = self.normalizationTasks[id] {
                    return await normTask.value
                }
                return self.recipe(id)
            }
        }

        updateShot(Shot(id: id, version: .distantPast, isFinalizing: true))

        // Persist provisional JPEG & recipe completely off-main on ioQueue purely for crash recovery
        // (NEVER encodes JSON or touches disk on MainActor, and never overwrites finalized files).
        let rURL = recipeURL(id)
        Self.ioQueue.async {
            autoreleasepool {
                guard !Self.isDeletedInFlight(id), !Self.isThumbFinalized(id) else { return }
                let ci = CIImage(cgImage: preview)
                let jpegData = Look.jpeg(ci, quality: 0.88, renderer: Self.thumbnailContext)
                let encodedRecipe = try? JSONEncoder().encode(recipe)
                Self.inFlightStateLock.withLock {
                    guard !Self.deletedInFlightStatic.contains(id),
                          !Self.finalizedThumbStatic.contains(id) else { return }
                    if let jpegData {
                        try? jpegData.write(to: tURL, options: .atomic)
                    }
                    if let encodedRecipe {
                        try? encodedRecipe.write(to: rURL, options: .atomic)
                    }
                }
            }
        }
    }

    /// Cancels a provisional shot if capture or burst merge fails before producing final RAW data.
    func cancelProvisionalShot(id: String) {
        provisionalIDs.remove(id)
        provisionalRawExt.removeValue(forKey: id)
        rawURLCache.removeValue(forKey: id)
        finalizingStartedIDs.remove(id)
        deletedInFlightIDs.remove(id)
        Self.clearDeletedInFlight(id)
        Self.clearThumbFinalized(id)
        savingIDs.remove(id)
        pendingRecipes.removeValue(forKey: id)
        normalizationTasks.removeValue(forKey: id)
        setProcessing(id, active: false)
        removeProvisionalImages(for: id)
        clearHeaderMeta(for: id)
        if lastCommittedCornerThumb?.id == id { lastCommittedCornerThumb = nil }
        Self.displayCache.removeObject(forKey: displayCacheKey(for: id))
        recipeCache.removeValue(forKey: id)
        recipeUpdatedAt.removeValue(forKey: id)
        recipeDiskMtimes.removeValue(forKey: id)
        recipeTokens.removeValue(forKey: id)
        thumbTokens.removeValue(forKey: id)
        exportTokens.removeValue(forKey: id)
        currentThumbMtimes.removeValue(forKey: id)
        exportMtimes.removeValue(forKey: id)
        thumbMap.removeValue(forKey: id)
        let filtered = shots.filter { $0.id != id }
        if filtered.count != shots.count {
            videoCount = filtered.reduce(0) { $0 + ($1.isVideo ? 1 : 0) }
            shots = filtered
        }
        resumeProvisionalWaiters(for: id)
        let tURL = currentThumb(id)
        let rURL = recipeURL(id)
        Self.ioQueue.async {
            try? FileManager.default.removeItem(at: tURL)
            try? FileManager.default.removeItem(at: rURL)
        }
    }

    /// Atomically finalizes a provisional shot (or creates a new shot if not yet provisional):
    /// - Stage 1 runs the atomic ~25MB `<id>.dng` + companion write immediately on dedicated `.userInitiated`
    ///   `dngWriteQueue` so back-to-back shutter presses persist DNGs immediately (and free 25MB `Data` buffers)
    ///   without ever stalling behind a prior shot's 2400px RAW guide development!
    /// - Stage 2 runs `Look.normalizeCapture`, 2400px Display P3 guide render (`DefinitiveGradingEngine.renderGuideCGImage`),
    ///   JPEG write, 640px/2400px `UIImage` decodes, and EXIF header metadata read on `backgroundQueue` (serial `.utility`),
    ///   then swaps `Shot(..., version: writtenDate, isFinalizing: false)` atomically on `MainActor`.
    func finalizeProvisionalShot(id: String, shot: Camera.Shot, data: Data) {
        if deletedInFlightIDs.contains(id) {
            provisionalIDs.remove(id)
            provisionalRawExt.removeValue(forKey: id)
            rawURLCache.removeValue(forKey: id)
            finalizingStartedIDs.remove(id)
            savingIDs.remove(id)
            pendingRecipes.removeValue(forKey: id)
            normalizationTasks.removeValue(forKey: id)
            deletedInFlightIDs.remove(id)
            Self.clearDeletedInFlight(id)
            Self.clearThumbFinalized(id)
            removeProvisionalImages(for: id)
            clearHeaderMeta(for: id)
            setProcessing(id, active: false)
            resumeProvisionalWaiters(for: id)
            let tURL = currentThumb(id)
            let rURL = recipeURL(id)
            Self.ioQueue.async {
                try? FileManager.default.removeItem(at: tURL)
                try? FileManager.default.removeItem(at: rURL)
            }
            return
        }

        let isSport = shot.sportMotion != nil
        let dst = dir.appending(path: "\(id).\(isSport ? "heic" : shot.ext)")
        let rawWriteURL = isSport
            ? FileManager.default.temporaryDirectory.appending(path: "sport-\(id).\(shot.ext)")
            : dst
        let companionWriteURL: URL? = shot.companionData != nil
            ? dir.appending(path: "\(id).companion.\(shot.companionExt ?? "heic")")
            : nil
        let companionBytes = shot.companionData
        let fallbackURL = dir.appending(path: "\(id).\(shot.ext)")
        let thumbDst = currentThumb(id)

        let provisional = shot.provisionalRecipe
        let captureRecipe = provisional
        storeDepthTexture(shot.depthTexture, for: id)
        let depthBox = SendableTextureBox(texture: shot.depthTexture)
        let captureID = shot.captureID
        let sportMotion = shot.sportMotion
        let deliveredAt = shot.delivered
        let latencyTelemetry = shot.latencyTelemetry

        savingIDs.insert(id)
        provisionalIDs.insert(id)
        provisionalRawExt[id] = isSport ? "heic" : shot.ext
        rawURLCache[id] = dst
        finalizingStartedIDs.insert(id)
        setProcessing(id, active: true)
        recipeCache[id] = provisional
        recipeUpdatedAt[id] = .now

        if !shots.contains(where: { $0.id == id }) {
            let version = Date.distantPast
            thumbMap[id] = thumbDst
            if let preview = shot.preview {
                let previewUI = UIImage(cgImage: preview)
                storeProvisionalImages(id: id, cornerThumb: previewUI, preview: previewUI)
                Thumb.cacheImage(previewUI, for: thumbDst, version: version)
                cacheDisplayImage(previewUI, for: id)
                updateShot(Shot(id: id, version: version, isFinalizing: true))
                refineProvisionalCornerThumbOffMain(from: preview, id: id, thumbURL: thumbDst)
            }
            // If shot.preview == nil, defer inserting into `shots` until `commitThumbnail`
            // has `result.gridThumb` decoded and cached on MainActor so `shots.first` never
            // points to an imageless provisional shot.
        }

        let normalization = Task<Recipe, Never> { @MainActor [weak self] in
            guard let self else { return provisional }
            defer {
                self.pendingRecipes[id] = nil
                self.normalizationTasks[id] = nil
                self.provisionalIDs.remove(id)
                self.provisionalRawExt.removeValue(forKey: id)
                self.finalizingStartedIDs.remove(id)
                self.savingIDs.remove(id)
                self.setProcessing(id, active: false)
                self.resumeProvisionalWaiters(for: id)
            }

            let diskGuideStart = ProcessInfo.processInfo.systemUptime

            // STAGE 1: Fast atomic ~25MB DNG + companion disk write on dedicated `.userInitiated` `dngWriteQueue`.
            // Completely decoupled from Stage 2 so back-to-back captures persist DNGs immediately and release RAM buffers!
            let writeOutcome: (writeError: Error?, abortedDeleted: Bool, persisted: TimeInterval) = await withCheckedContinuation { cont in
                Self.dngWriteQueue.async {
                    autoreleasepool {
                        if Self.isDeletedInFlight(id) {
                            cont.resume(returning: (nil, true, 0))
                            return
                        }
                        do {
                            try data.write(to: rawWriteURL, options: .atomic)
                            if let cURL = companionWriteURL, let cData = companionBytes {
                                try? cData.write(to: cURL, options: .atomic)
                            }
                        } catch {
                            try? FileManager.default.createDirectory(at: rawWriteURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                            do {
                                try data.write(to: rawWriteURL, options: .atomic)
                                if let cURL = companionWriteURL, let cData = companionBytes {
                                    try? cData.write(to: cURL, options: .atomic)
                                }
                            } catch {
                                cont.resume(returning: (error, false, 0))
                                return
                            }
                        }
                        let persisted = ProcessInfo.processInfo.systemUptime
                        Self.log.info("capture \(captureID) delivery to disk \((persisted - deliveredAt) * 1000) ms sport=\(isSport)")
                        if Self.isDeletedInFlight(id) {
                            try? FileManager.default.removeItem(at: rawWriteURL)
                            if let cURL = companionWriteURL { try? FileManager.default.removeItem(at: cURL) }
                            cont.resume(returning: (nil, true, persisted))
                            return
                        }
                        cont.resume(returning: (nil, false, persisted))
                    }
                }
            }

            if writeOutcome.abortedDeleted || self.deletedInFlightIDs.contains(id) {
                self.deletedInFlightIDs.remove(id)
                self.removeProvisionalImages(for: id)
                self.clearHeaderMeta(for: id)
                self.rawURLCache.removeValue(forKey: id)
                Self.clearDeletedInFlight(id)
                Self.clearThumbFinalized(id)
                let rURL = self.recipeURL(id)
                Self.ioQueue.async {
                    try? FileManager.default.removeItem(at: rawWriteURL)
                    try? FileManager.default.removeItem(at: dst)
                    try? FileManager.default.removeItem(at: thumbDst)
                    try? FileManager.default.removeItem(at: rURL)
                    if let cURL = companionWriteURL { try? FileManager.default.removeItem(at: cURL) }
                }
                return provisional
            }

            if let writeErr = writeOutcome.writeError {
                Self.clearThumbFinalized(id)
                self.removeProvisionalImages(for: id)
                self.clearHeaderMeta(for: id)
                self.rawURLCache.removeValue(forKey: id)
                let filtered = self.shots.filter { $0.id != id }
                if filtered.count != self.shots.count {
                    self.videoCount = filtered.reduce(0) { $0 + ($1.isVideo ? 1 : 0) }
                    self.shots = filtered
                }
                Self.displayCache.removeObject(forKey: self.displayCacheKey(for: id))
                self.thumbMap.removeValue(forKey: id)
                self.recipeCache.removeValue(forKey: id)
                self.recipeUpdatedAt.removeValue(forKey: id)
                self.recipeDiskMtimes.removeValue(forKey: id)
                self.recipeTokens.removeValue(forKey: id)
                self.thumbTokens.removeValue(forKey: id)
                self.exportTokens.removeValue(forKey: id)
                self.currentThumbMtimes.removeValue(forKey: id)
                self.exportMtimes.removeValue(forKey: id)
                self.message = "The photo couldn't be saved: \(writeErr.localizedDescription)"
                return provisional
            }

            let persisted = writeOutcome.persisted
            let needsDiag = Diagnostics.enabled

            // STAGE 2: Heavy 2400px RAW normalization + `DefinitiveGradingEngine.renderGuideCGImage` + JPEG/thumb decode
            // on serial `.utility` `backgroundQueue` (`data` is already persisted & freed!).
            let result = await Self.develop(priority: .normal) {
                () -> (
                    abortedDeleted: Bool,
                    recipe: Recipe,
                    finalSource: URL,
                    finalSourceExists: Bool,
                    headerMeta: ShotHeaderMeta,
                    diagGuide: CIImage?,
                    jpeg: Data?,
                    writtenDate: Date?,
                    gridThumb: UIImage?,
                    displayImg: UIImage?
                ) in
                if Self.isDeletedInFlight(id) {
                    try? FileManager.default.removeItem(at: rawWriteURL)
                    if let cURL = companionWriteURL { try? FileManager.default.removeItem(at: cURL) }
                    return (true, captureRecipe, dst, false, ShotHeaderMeta(outputSize: nil, focal35: nil), nil, nil, nil, nil, nil)
                }

                // Capture normalization + optional Sport synthesis + 2400px Display P3 guide render
                var recipe = Look.normalizeCapture(captureRecipe, source: rawWriteURL)
                var finalSource = dst
                if let sportMotion {
                    defer { try? FileManager.default.removeItem(at: rawWriteURL) }
                    if let heic = SportEngine.synthesize(
                        sourceURL: rawWriteURL,
                        crop: recipe.crop,
                        baseExposure: recipe.baseExposure,
                        motion: sportMotion
                    ), (try? heic.write(to: dst, options: .atomic)) != nil {
                        recipe.crop = 1
                        recipe.baseExposure = 0
                        recipe.pendingCaptureExposure = nil
                        recipe.isSport = true
                    } else {
                        recipe.isSport = true
                        try? FileManager.default.moveItem(at: rawWriteURL, to: fallbackURL)
                        finalSource = fallbackURL
                    }
                }
                var preRenderedV9Full: CGImage? = nil
                if sportMotion == nil, let v9Look = recipe.v9Look,
                   finalSource.pathExtension.lowercased() == "dng" {
                    let effCrop = recipe.captureProvenanceV9?.effectiveCropRatio ?? recipe.crop
                    if let res = DefinitiveGradingEngine.renderGuideCGImage(
                        url: finalSource, look: v9Look,
                        captureBias: recipe.baseExposure, crop: recipe.crop, maxSide: Int(Look.guideSide),
                        effectiveCropRatio: effCrop,
                        userEV: recipe.exposure, userWarmth: recipe.warmth, userContrast: recipe.contrast,
                        userSaturation: recipe.saturation,
                        userHighlights: recipe.skyLight, userShadows: recipe.groundLight, userSky: recipe.subjectLight,
                        padTone: recipe.padTone, padColor: recipe.padColor,
                        grainSeed: recipe.grainSeed ?? 1337,
                        savedPlan: recipe.gradingPlanV10,
                        savedV18State: recipe.v18GradingState,
                        enableDetail: true, isSliderEdit: false,
                        opticalPhysics: recipe.resolvedOpticalPhysics ?? .v18Bypass,
                        depthTexture: depthBox.texture
                    ) {
                        recipe.gradingPlanV10 = res.plan
                        recipe.v18GradingState = res.v18State
                        recipe.outputSource = "bettercamRaw"
                        recipe.captureQuality = recipe.captureProvenanceV9?.captureHealth ?? "ok"
                        recipe.fallbackReason = recipe.captureProvenanceV9?.fallbackReason
                        preRenderedV9Full = res.image
                        BCPERFLogger.emit(
                            stage: .shutterToThumb,
                            ms: (ProcessInfo.processInfo.systemUptime - persisted) * 1000.0,
                            width: res.image.width, height: res.image.height
                        )
                    }
                }

                if Self.isDeletedInFlight(id) {
                    try? FileManager.default.removeItem(at: finalSource)
                    if let cURL = companionWriteURL { try? FileManager.default.removeItem(at: cURL) }
                    return (true, recipe, finalSource, false, ShotHeaderMeta(outputSize: nil, focal35: nil), nil, nil, nil, nil, nil)
                }

                let finalDisplayImage: CIImage?
                if let v9CG = preRenderedV9Full {
                    finalDisplayImage = Look.fit(CIImage(cgImage: v9CG), Look.guideSide)
                } else {
                    let baseOpt: CIImage?
                    if sportMotion == nil {
                        let (updatedRecipe, preparedBase) = Look.prepareCaptureBase(recipe, source: finalSource, maxSide: Look.guideSide)
                        recipe = updatedRecipe
                        baseOpt = preparedBase
                    } else {
                        baseOpt = Look.base(finalSource, recipe, maxSide: Look.guideSide)
                    }
                    finalDisplayImage = baseOpt.flatMap { Look.apply(recipe, to: $0) }
                }
                let jpeg = finalDisplayImage.flatMap { Look.jpeg($0, quality: 0.93, renderer: Self.thumbnailContext) }
                var writtenDate: Date? = nil
                if let jpeg {
                    Self.inFlightStateLock.withLock {
                        if !Self.deletedInFlightStatic.contains(id) {
                            Self.finalizedThumbStatic.insert(id)
                            writtenDate = Self.writeThumbnailOffMain(jpeg, to: thumbDst)
                        }
                    }
                }
                let diskGuideEnd = ProcessInfo.processInfo.systemUptime
                latencyTelemetry?.recordDiskAndGuide(ms: (diskGuideEnd - diskGuideStart) * 1000.0)
                if Self.isDeletedInFlight(id) {
                    try? FileManager.default.removeItem(at: finalSource)
                    try? FileManager.default.removeItem(at: thumbDst)
                    if let cURL = companionWriteURL { try? FileManager.default.removeItem(at: cURL) }
                    return (true, recipe, finalSource, false, ShotHeaderMeta(outputSize: nil, focal35: nil), nil, nil, nil, nil, nil)
                }
                let exists = FileManager.default.fileExists(atPath: finalSource.path)
                let headerMeta = exists
                    ? ShotHeaderMeta(
                        outputSize: Look.outputSize(finalSource, crop: recipe.crop),
                        focal35: Look.focalLength35mm(finalSource, crop: recipe.crop)
                    )
                    : ShotHeaderMeta(outputSize: nil, focal35: nil)
                let diagGuide: CIImage? = needsDiag && jpeg != nil ? Look.photo(finalSource, recipe: recipe) : nil
                let gridThumb = jpeg.flatMap { Thumb.decodeData($0, maxPixelSize: 640) }
                let displayImg = jpeg.flatMap { Self.decodeDisplayJPEG(data: $0, maxPixelSize: Int(Look.guideSide)) }
                return (false, recipe, finalSource, exists, headerMeta, diagGuide, jpeg, writtenDate, gridThumb, displayImg)
            }

            if result.abortedDeleted || self.deletedInFlightIDs.contains(id) {
                self.deletedInFlightIDs.remove(id)
                self.removeProvisionalImages(for: id)
                self.clearHeaderMeta(for: id)
                self.rawURLCache.removeValue(forKey: id)
                Self.clearDeletedInFlight(id)
                Self.clearThumbFinalized(id)
                let finalSrc = result.finalSource
                let rURL = self.recipeURL(id)
                Self.ioQueue.async {
                    try? FileManager.default.removeItem(at: finalSrc)
                    try? FileManager.default.removeItem(at: thumbDst)
                    try? FileManager.default.removeItem(at: rURL)
                    if let cURL = companionWriteURL { try? FileManager.default.removeItem(at: cURL) }
                }
                return provisional
            }

            let recipe = result.recipe
            let finalSource = result.finalSource
            guard result.finalSourceExists else {
                Self.clearThumbFinalized(id)
                return provisional
            }
            self.rawURLCache[id] = finalSource
            if result.headerMeta.outputSize != nil || result.headerMeta.focal35 != nil {
                self.shotHeaderMetaCache[ShotHeaderMetaKey(id: id, cropKey: self.cropCacheKey(recipe.crop))] = result.headerMeta
            }
            guard self.writeRecipe(recipe, id) else {
                Self.clearThumbFinalized(id)
                return provisional
            }
            if let diagnostic = shot.diagnostic, let diagGuide = result.diagGuide, let jpeg = result.jpeg {
                Diagnostics.save(
                    diagnostic, source: finalSource, companionURL: companionWriteURL,
                    libraryID: id, recipe: recipe, guide: diagGuide, thumbnail: jpeg
                )
            }
            if let writtenDate = result.writtenDate {
                // Clear processing state before publishing shot.version so PhotoView immediately sees
                // isProcessing(id) == false, isFinalizing == false, and freshDisplayURL(for: id) != nil on the exact swap frame.
                self.pendingRecipes[id] = nil
                self.normalizationTasks[id] = nil
                self.provisionalIDs.remove(id)
                self.provisionalRawExt.removeValue(forKey: id)
                self.finalizingStartedIDs.remove(id)
                self.savingIDs.remove(id)
                self.setProcessing(id, active: false)
                self.commitThumbnail(at: thumbDst, date: writtenDate, for: id, prepared: result.gridThumb, displayImage: result.displayImg)
                Self.clearThumbFinalized(id)
                latencyTelemetry?.recordFinalizePublishedAndEmit()
                Self.log.info("capture \(captureID) disk to 2400px preview published \((ProcessInfo.processInfo.systemUptime - persisted) * 1000) ms")
            } else {
                Self.clearThumbFinalized(id)
                self.removeProvisionalImages(for: id)
                Self.displayCache.removeObject(forKey: self.displayCacheKey(for: id))
                self.updateShot(Shot(id: id, version: .now, isFinalizing: false))
                latencyTelemetry?.recordFinalizePublishedAndEmit()
                self.message = result.jpeg == nil
                    ? "The original was saved, but the photo couldn’t be rendered."
                    : "The original was saved, but its thumbnail couldn’t be saved."
            }
            return recipe
        }

        normalizationTasks[id] = normalization
        if pendingRecipes[id] == nil {
            pendingRecipes[id] = normalization
        }
        resumeProvisionalWaiters(for: id)
    }

    func add(_ shot: Camera.Shot, data: Data, provisionalID: String? = nil) async {
        let id = provisionalID ?? newID()
        finalizeProvisionalShot(id: id, shot: shot, data: data)
    }

    func addVideo(_ result: VideoRecorder.Result, filter: String) async {
        let id = newID()
        let dst = dir.appending(path: "\(id).mov")
        let posterURL = dir.appending(path: "\(id).poster.jpg")
        let metaURL = videoMetaURL(id)
        let meta = VideoMeta(duration: result.duration, filter: filter, width: result.width, height: result.height)
        let posterData = result.posterData
        savingIDs.insert(id)
        defer { savingIDs.remove(id) }

        let outcome: (error: Error?, date: Date, posterUI: UIImage?) = await Task.detached(priority: .userInitiated) {
            autoreleasepool {
                do {
                    let fm = FileManager.default
                    try fm.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
                    if fm.fileExists(atPath: dst.path) { try fm.removeItem(at: dst) }
                    try fm.moveItem(at: result.url, to: dst)
                    if let posterData {
                        try posterData.write(to: posterURL, options: .atomic)
                    }
                    if let metaBytes = try? JSONEncoder().encode(meta) {
                        try? metaBytes.write(to: metaURL, options: .atomic)
                    }
                    let date = (try? posterURL.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .now
                    let posterUI = posterData.flatMap { UIImage(data: $0)?.preparingForDisplay() }
                    return (nil, date, posterUI)
                } catch {
                    return (error, .now, nil)
                }
            }
        }.value
        if let err = outcome.error {
            message = "The video couldn't be saved: \(err.localizedDescription)"
            return
        }

        rawURLCache[id] = dst
        videoMetaCache[id] = meta
        videoIDs.insert(id)
        thumbMap[id] = posterURL
        if let ui = outcome.posterUI {
            Thumb.cacheImage(ui, for: posterURL, version: outcome.date)
            if shots.first == nil || id >= shots.first!.id {
                lastCommittedCornerThumb = (id: id, image: ui)
            }
        }
        updateShot(Shot(id: id, version: outcome.date, isVideo: true, duration: result.duration))
    }

    func importPhoto(_ data: Data, format: UTType?) async {
        let id = newID()
        savingIDs.insert(id)
        defer { savingIDs.remove(id) }
        let isRaw = format?.conforms(to: .rawImage) == true
        let ext = format?.preferredFilenameExtension == "dng" ? "dng" : (isRaw ? "raw" : "heic")
        let dst = dir.appending(path: "\(id).\(ext)")
        let ok = await Task.detached(priority: .userInitiated) { () -> Bool in
            try? FileManager.default.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
            if isRaw || format?.conforms(to: .heic) == true { return (try? data.write(to: dst, options: .atomic)) != nil }
            guard let img = CIImage(data: data, options: [.applyOrientationProperty: true]), let heic = Look.heif(img) else { return false }
            return (try? heic.write(to: dst, options: .atomic)) != nil
        }.value
        guard ok else { message = "A photo couldn't be imported."; return }
        rawURLCache[id] = dst
        let r = Recipe()
        writeRecipe(r, id)
        thumbMap[id] = currentThumb(id)
        let rendered = await renderThumb(id, r)
        savingIDs.remove(id)
        if !rendered {
            reloadAsync()
            message = "The original was imported, but it couldn't be developed."
        }
    }

    private func newID() -> String {
        var id = Self.makeProvisionalID()
        var n = 1
        while savingIDs.contains(id) || provisionalIDs.contains(id) || rawURLCache[id] != nil || recipeCache[id] != nil || shots.contains(where: { $0.id == id }) {
            id = Self.makeProvisionalID() + "-\(n)"; n += 1
        }
        return id
    }

    func load(_ id: String) async -> Recipe {
        if let pending = pendingRecipes[id] { _ = await pending.value }
        if recipeCache[id] == nil {
            let rURL = recipeURL(id)
            let loaded: Recipe? = await withCheckedContinuation { cont in
                Self.ioQueue.async {
                    let r = (try? Data(contentsOf: rURL)).flatMap { try? JSONDecoder().decode(Recipe.self, from: $0) }
                    cont.resume(returning: r)
                }
            }
            if recipeCache[id] == nil, let loaded {
                recipeCache[id] = loaded
            }
        }
        let recipe = self.recipe(id)
        guard recipe.profile != nil, recipe.pendingCaptureExposure == true else { return recipe }
        let url = raw(id)
        let normalized = await Self.develop { Look.normalizeCapture(recipe, source: url) }
        guard self.recipe(id) == recipe, hasRawOnDisk(id) else { return self.recipe(id) }
        return writeRecipe(normalized, id) ? normalized : recipe
    }

    private static let interactiveQueue: OperationQueue = {
        let queue = OperationQueue()
        queue.name = "bettercam.develop.interactive"
        queue.maxConcurrentOperationCount = 1
        queue.qualityOfService = .userInitiated
        return queue
    }()

    private static let backgroundQueue: OperationQueue = {
        let queue = OperationQueue()
        queue.name = "bettercam.develop.background"
        queue.maxConcurrentOperationCount = 1
        queue.qualityOfService = .utility
        return queue
    }()

    /// Dedicated serial queue for lazy gallery thumbnail upgrade backfill; suspended while viewfinder is active.
    private static let backfillQueue: OperationQueue = {
        let queue = OperationQueue()
        queue.name = "bettercam.develop.backfill"
        queue.maxConcurrentOperationCount = 1
        queue.qualityOfService = .utility
        queue.isSuspended = true
        return queue
    }()

    static func develop<T>(priority: Operation.QueuePriority = .normal, _ work: @escaping () -> T) async -> T {
        let targetQueue = (priority == .high || priority == .veryHigh) ? interactiveQueue : backgroundQueue
        return await withCheckedContinuation { continuation in
            let operation = BlockOperation {
                continuation.resume(returning: autoreleasepool { work() })
            }
            operation.queuePriority = priority
            targetQueue.addOperation(operation)
        }
    }

    static func developBackfill<T>(_ work: @escaping () -> T?) async -> T? {
        guard !Task.isCancelled, !Self.isViewfinderActive else { return nil }
        let gate = BackfillOperationGate<T>()
        return await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                let operation = BlockOperation()
                operation.qualityOfService = .utility
                operation.queuePriority = .low
                operation.addExecutionBlock { [weak operation] in
                    guard let operation, !operation.isCancelled, !gate.isFinished, !Self.isViewfinderActive else {
                        gate.complete(with: nil)
                        return
                    }
                    let value = autoreleasepool { work() }
                    gate.complete(with: value)
                }
                if gate.attach(continuation: continuation, operation: operation) {
                    backfillQueue.addOperation(operation)
                } else {
                    continuation.resume(returning: nil)
                }
            }
        } onCancel: {
            gate.cancel()
        }
    }

    /// O(1) in-memory recipe lookup — pre-warmed on `ioQueue` during `reloadAsync()` (ZERO `@MainActor` disk I/O!).
    func recipe(_ id: String) -> Recipe {
        if let cached = recipeCache[id] { return cached }
        var legacy = Recipe(filter: "editorial")
        legacy.engine = 0
        legacy.lookRevision = 0
        return legacy
    }

    @discardableResult
    private func writeRecipe(_ r: Recipe, _ id: String) -> Bool {
        let previousDisplayKey = displayCacheKey(for: id)
        recipeCache[id] = r
        let now = Date.now
        recipeUpdatedAt[id] = now
        recipeDiskMtimes[id] = now
        recipeTokens[id, default: 0] += 1
        Self.displayCache.removeObject(forKey: previousDisplayKey)
        let url = recipeURL(id)
        Self.ioQueue.async {
            if let encoded = try? JSONEncoder().encode(r) {
                try? encoded.write(to: url, options: .atomic)
            }
        }
        return true
    }

    @discardableResult
    func store(_ r: Recipe, for id: String) -> Bool {
        let previous = recipe(id)
        guard !provisionalIDs.contains(id), r.profile != nil, hasRawOnDisk(id) else { return false }
        guard r != previous else { return true }
        if previous.profile == nil {
            let pairs = [
                (recipeURL(id), dir.appending(path: "\(id).v0.json")),
                (thumb(id), dir.appending(path: "\(id).v0.jpg")),
            ]
            Self.ioQueue.async {
                let fm = FileManager.default
                for (source, backup) in pairs {
                    if fm.fileExists(atPath: source.path), !fm.fileExists(atPath: backup.path) {
                        if let data = try? Data(contentsOf: source) {
                            try? data.write(to: backup, options: .atomic)
                        }
                    }
                }
            }
        }
        return writeRecipe(r, id)
    }

    /// Regenerate the crisp 2400px screen-native preview JPEG after user edits in PhotoView (zero 12MP/48MP background flood!).
    func refreshThumbnail(_ id: String) async {
        guard !Task.isCancelled, !isVideo(id), !savingIDs.contains(id) else { return }
        guard thumbnailNeedsRefresh(id), thumbnailsInFlight.insert(id).inserted else { return }
        defer { thumbnailsInFlight.remove(id) }
        if hasRawOnDisk(id), recipe(id).profile != nil {
            _ = await renderThumb(id, await load(id))
        }
    }

    /// Lazily generates a missing thumbnail for a visible gallery cell (never re-decodes shots that already have one!).
    /// Waits cleanly until the Gallery open spring animation finishes (`>= 0.50s`) before performing any I/O or backfill.
    func ensureThumbnail(_ id: String) async {
        guard !viewfinderActive, !Task.isCancelled, !isVideo(id), !savingIDs.contains(id) else { return }
        let remaining = backfillReadyUptime - ProcessInfo.processInfo.systemUptime
        if remaining > 0.005 {
            guard remaining.isFinite else { return }
            try? await Task.sleep(for: .seconds(remaining))
            guard !Task.isCancelled, !viewfinderActive, !savingIDs.contains(id) else { return }
        }
        guard thumbnailsInFlight.insert(id).inserted else { return }
        defer { thumbnailsInFlight.remove(id) }
        guard hasRawOnDisk(id) else { return }
        let src = raw(id)
        let r = await load(id)
        guard !Task.isCancelled, !viewfinderActive else { return }
        if r.profile != nil {
            _ = await renderThumb(id, r, useBackfillQueue: true)
        } else {
            // Legacy/ungraded original without a thumbnail on disk: extract embedded preview JPEG in ~2ms.
            let thumbDst = currentThumb(id)
            let result: (Date, UIImage?)? = await Self.developBackfill {
                guard !Self.isViewfinderActive else { return nil }
                guard FileManager.default.fileExists(atPath: src.path),
                      let cgSrc = CGImageSourceCreateWithURL(src as CFURL, nil) else { return nil }
                let opts: [CFString: Any] = [
                    kCGImageSourceCreateThumbnailFromImageIfAbsent: true,
                    kCGImageSourceCreateThumbnailFromImageAlways: false,
                    kCGImageSourceThumbnailMaxPixelSize: 640,
                    kCGImageSourceCreateThumbnailWithTransform: true,
                ]
                guard let cg = CGImageSourceCreateThumbnailAtIndex(cgSrc, 0, opts as CFDictionary),
                      let jpeg = UIImage(cgImage: cg).jpegData(compressionQuality: 0.90),
                      let date = Self.writeThumbnailOffMain(jpeg, to: thumbDst) else { return nil }
                return (date, Thumb.decodeData(jpeg, maxPixelSize: 640))
            }
            if let (date, prepared) = result, !Task.isCancelled {
                commitThumbnail(at: thumbDst, date: date, for: id, prepared: prepared)
            }
        }
    }

    private func thumbnailNeedsRefresh(_ id: String) -> Bool {
        if thumb(id) != currentThumb(id), recipe(id).profile != nil { return true }
        return freshThumbURL(for: id) == nil
    }

    /// Instant in-memory deletion on `@MainActor` + asynchronous disk cleanup on `ioQueue` (ZERO main-thread filesystem stalls!).
    func delete(_ ids: Set<String>) -> Set<String> {
        guard !ids.isEmpty else { return [] }
        struct DeleteTarget {
            let id: String
            let original: URL
            let existingThumb: URL?
            let currentThumb: URL
            let exportCache: URL
            let exportHEIF: URL
        }
        var targets: [DeleteTarget] = []
        targets.reserveCapacity(ids.count)

        for id in ids {
            let wasInFlight = provisionalIDs.contains(id) || savingIDs.contains(id) || pendingRecipes[id] != nil || normalizationTasks[id] != nil
            if wasInFlight {
                deletedInFlightIDs.insert(id)
                Self.markDeletedInFlight(id)
                provisionalIDs.remove(id)
                provisionalRawExt.removeValue(forKey: id)
                finalizingStartedIDs.remove(id)
                savingIDs.remove(id)
                pendingRecipes.removeValue(forKey: id)
                normalizationTasks.removeValue(forKey: id)
                setProcessing(id, active: false)
                resumeProvisionalWaiters(for: id)
            }
            let original = raw(id)
            rawURLCache.removeValue(forKey: id)
            recentBases.removeAll { $0.key.url == original }
            recentRawBases.removeAll { $0.key.url == original }
            removeProvisionalImages(for: id)
            clearHeaderMeta(for: id)
            if lastCommittedCornerThumb?.id == id { lastCommittedCornerThumb = nil }
            Self.displayCache.removeObject(forKey: displayCacheKey(for: id))
            recipeCache.removeValue(forKey: id)
            recipeUpdatedAt.removeValue(forKey: id)
            recipeDiskMtimes.removeValue(forKey: id)
            recipeTokens.removeValue(forKey: id)
            thumbTokens.removeValue(forKey: id)
            exportTokens.removeValue(forKey: id)
            currentThumbMtimes.removeValue(forKey: id)
            exportMtimes.removeValue(forKey: id)
            videoMetaCache.removeValue(forKey: id)
            depthFallbackTasks.removeValue(forKey: id)?.cancel()
            storeDepthTexture(nil, for: id)
            let existingThumb = thumbMap.removeValue(forKey: id)
            videoIDs.remove(id)

            targets.append(DeleteTarget(
                id: id,
                original: original,
                existingThumb: existingThumb,
                currentThumb: currentThumb(id),
                exportCache: exportCacheURL(id),
                exportHEIF: exportHEIFCacheURL(id)
            ))
        }

        let filtered = shots.filter { !ids.contains($0.id) }
        if filtered.count != shots.count {
            videoCount = filtered.reduce(0) { $0 + ($1.isVideo ? 1 : 0) }
            shots = filtered
        }

        let directory = self.dir
        let currentVersion = Look.version
        let currentTag = Look.cacheVersionTag
        let legacyVersions = Self.legacyThumbVersions
        let engineCleanupVersions = Array(Set([currentVersion, 85, 84, 83, 82]))

        Self.ioQueue.async {
            autoreleasepool {
                let fm = FileManager.default
                let dirEntries = (try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])) ?? []
                let currentTagSegment = ".\(currentTag)."
                for target in targets {
                    let id = target.id
                    let original = target.original
                    if fm.fileExists(atPath: original.path) {
                        try? fm.removeItem(at: original)
                    }
                    // Also clean any alternate original extensions if present
                    for rawExt in ["dng", "raw", "heic", "mov"] {
                        let candidate = directory.appending(path: "\(id).\(rawExt)")
                        if candidate != original, fm.fileExists(atPath: candidate.path) {
                            try? fm.removeItem(at: candidate)
                        }
                    }
                    if let existingThumb = target.existingThumb {
                        try? fm.removeItem(at: existingThumb)
                    }
                    try? fm.removeItem(at: target.currentThumb)
                    try? fm.removeItem(at: target.exportCache)
                    try? fm.removeItem(at: target.exportHEIF)
                    try? fm.removeItem(at: directory.appending(path: "\(id).companion.heic"))
                    try? fm.removeItem(at: directory.appending(path: "\(id).companion.jpg"))
                    try? fm.removeItem(at: DepthEngine.sidecarURL(for: original))
                    for version in legacyVersions where version != currentVersion {
                        try? fm.removeItem(at: directory.appending(path: "\(id).v\(version).jpg"))
                        try? fm.removeItem(at: directory.appending(path: "\(id).export.v\(version).jpg"))
                    }
                    try? fm.removeItem(at: directory.appending(path: "\(id).v\(currentVersion).jpg"))
                    try? fm.removeItem(at: directory.appending(path: "\(id).export.v\(currentVersion).jpg"))
                    for eng in ["c2", "a42", "a4", "a0", "v5", "v5final", "v6adaptive", "photographic", "studio", "definitive", "v18drama", "sysA2"] {
                        for ver in engineCleanupVersions {
                            try? fm.removeItem(at: directory.appending(path: "\(id).v\(ver)-\(eng).jpg"))
                            try? fm.removeItem(at: directory.appending(path: "\(id).export.v\(ver)-\(eng).jpg"))
                            try? fm.removeItem(at: directory.appending(path: "\(id).export.v\(ver)-\(eng).heic"))
                        }
                    }
                    let idPrefix = "\(id)."
                    for entry in dirEntries {
                        let name = entry.lastPathComponent
                        guard name.hasPrefix(idPrefix) else { continue }
                        let ext = entry.pathExtension.lowercased()
                        guard ext == "jpg" || ext == "heic" else { continue }
                        if name.contains("-definitive.") || name.contains("-v18drama.") || name.contains("-sysA2.") || name.contains(currentTagSegment) {
                            try? fm.removeItem(at: entry)
                        }
                    }
                    try? fm.removeItem(at: directory.appending(path: "\(id).export.jpg"))
                    try? fm.removeItem(at: Look.shutterURL(for: original))
                    try? fm.removeItem(at: Look.previewURL(for: original))
                    for ext in ["jpg", "poster.jpg", "video.json", "json", "engine1.json", "v0.json", "v0.jpg", "photographic-r3.jpg"] {
                        try? fm.removeItem(at: directory.appending(path: "\(id).\(ext)"))
                    }
                }
            }
        }

        return []
    }

    private static let ioQueue = DispatchQueue(label: "bettercam.library.io", qos: .userInitiated)
    /// Dedicated `.userInitiated` disk-write queue so back-to-back shutter DNG writes flush immediately
    /// and never stall behind prior 2400px RAW development on `backgroundQueue`.
    private static let dngWriteQueue = DispatchQueue(label: "bettercam.library.dngWrite", qos: .userInitiated)

    /// Single-syscall O(N) background directory scan on a dedicated GCD queue — zero main-thread or cooperative-pool stall!
    /// Populates `rawURLCache`, `recipeCache`, `currentThumbMtimes`, `exportMtimes`, `recipeDiskMtimes`, and `videoMetaCache`
    /// completely off-main so scrolling, tapping, and exporting perform ZERO synchronous `@MainActor` disk I/O.
    private func reloadAsync() {
        let directory = self.dir
        let currentVersion = Look.version
        let currentTag = Look.cacheVersionTag
        Self.ioQueue.async { [weak self] in
            let fm = FileManager.default
            try? fm.createDirectory(at: directory, withIntermediateDirectories: true)
            guard let urls = try? fm.contentsOfDirectory(
                at: directory,
                includingPropertiesForKeys: [.contentModificationDateKey],
                options: [.skipsHiddenFiles]
            ) else { return }

            var mtimes: [String: Date] = [:]
            mtimes.reserveCapacity(urls.count)
            var originals: [(id: String, isVideo: Bool, url: URL)] = []
            var rawPriority: [String: Int] = [:]
            var builtRawURLs: [String: URL] = [:]
            // Map shot ID -> best existing thumbnail (versionScore, filename)
            // Score: currentVersion -> Int.max, v<N> -> N, plain .jpg -> 0, v0/other -> -1
            var bestThumb: [String: (score: Int, name: String)] = [:]
            bestThumb.reserveCapacity(urls.count / 2)

            for u in urls {
                let name = u.lastPathComponent
                let mtime = (try? u.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                mtimes[name] = mtime
                let ext = u.pathExtension
                if name.contains(".companion.") || name.contains(".export.") {
                    continue
                }
                if ext == "dng" || ext == "raw" || ext == "heic" {
                    let id = u.deletingPathExtension().lastPathComponent
                    let prio = ext == "dng" ? 3 : (ext == "raw" ? 2 : 1)
                    if let existing = rawPriority[id] {
                        if prio > existing {
                            rawPriority[id] = prio
                            builtRawURLs[id] = u
                        }
                    } else {
                        rawPriority[id] = prio
                        builtRawURLs[id] = u
                        originals.append((id, false, u))
                    }
                } else if ext == "mov" {
                    let id = u.deletingPathExtension().lastPathComponent
                    builtRawURLs[id] = u
                    originals.append((id, true, u))
                } else if ext == "jpg", !name.hasSuffix(".poster.jpg") {
                    let stem = String(name.dropLast(4)) // strip ".jpg"
                    let shotID: String
                    let score: Int
                    if stem.hasSuffix(".\(currentTag)") {
                        shotID = String(stem.dropLast(currentTag.count + 1))
                        score = Int.max
                    } else if let dotV = stem.range(of: ".v", options: .backwards) {
                        let suffix = stem[dotV.upperBound...]
                        let digits = suffix.prefix(while: \.isNumber)
                        if let ver = Int(digits) {
                            shotID = String(stem[..<dotV.lowerBound])
                            if ver == currentVersion && suffix == digits && currentTag == "v\(currentVersion)" {
                                score = Int.max
                            } else if ver > 0 {
                                score = ver
                            } else {
                                score = -1 // .v0.jpg backup
                            }
                        } else {
                            shotID = stem
                            score = 0
                        }
                    } else if stem.hasSuffix(".photographic-r3") {
                        shotID = String(stem.dropLast(".photographic-r3".count))
                        score = -2
                    } else {
                        shotID = stem
                        score = 0
                    }
                    if let cur = bestThumb[shotID] {
                        if score > cur.score { bestThumb[shotID] = (score, name) }
                    } else {
                        bestThumb[shotID] = (score, name)
                    }
                }
            }
            originals.sort { $0.id > $1.id }

            var builtShots: [Shot] = []
            builtShots.reserveCapacity(originals.count)
            var builtThumbs: [String: URL] = [:]
            builtThumbs.reserveCapacity(originals.count)
            var builtVideos: Set<String> = []
            var builtVideoMeta: [String: VideoMeta] = [:]
            var builtRecipes: [String: Recipe] = [:]
            builtRecipes.reserveCapacity(originals.count)
            var builtCurrentThumbMtimes: [String: Date] = [:]
            var builtExportMtimes: [String: Date] = [:]
            var builtRecipeDiskMtimes: [String: Date] = [:]
            let decoder = JSONDecoder()

            for item in originals {
                let id = item.id
                if item.isVideo {
                    builtVideos.insert(id)
                    let posterName = "\(id).poster.jpg"
                    builtThumbs[id] = directory.appending(path: posterName)
                    var dur: Double? = nil
                    if let data = try? Data(contentsOf: directory.appending(path: "\(id).video.json")),
                       let meta = try? decoder.decode(VideoMeta.self, from: data) {
                        builtVideoMeta[id] = meta
                        dur = meta.duration
                    }
                    builtShots.append(Shot(id: id, version: mtimes[posterName] ?? .distantPast, isVideo: true, duration: dur))
                } else {
                    let chosenName = bestThumb[id]?.name ?? "\(id).\(currentTag).jpg"
                    builtThumbs[id] = directory.appending(path: chosenName)
                    if let curThumbMtime = mtimes["\(id).\(currentTag).jpg"] {
                        builtCurrentThumbMtimes[id] = curThumbMtime
                    }
                    if let expMtime = mtimes["\(id).export.\(currentTag).jpg"] {
                        builtExportMtimes[id] = expMtime
                    }
                    let recipeName = "\(id).json"
                    if let rMtime = mtimes[recipeName] {
                        builtRecipeDiskMtimes[id] = rMtime
                        if let data = try? Data(contentsOf: directory.appending(path: recipeName)),
                           let r = try? decoder.decode(Recipe.self, from: data) {
                            builtRecipes[id] = r
                        }
                    }
                    if builtRecipes[id] == nil {
                        var legacy = Recipe(filter: "editorial")
                        legacy.engine = 0
                        legacy.lookRevision = 0
                        builtRecipes[id] = legacy
                    }
                    builtShots.append(Shot(id: id, version: mtimes[chosenName] ?? .distantPast, isVideo: false, duration: nil))
                }
            }

            DispatchQueue.main.async {
                guard let self else { return }
                let published = Dictionary(uniqueKeysWithValues: self.shots.map { ($0.id, $0) })
                let isActiveMutation: (String) -> Bool = { id in
                    self.deletedInFlightIDs.contains(id) || self.savingIDs.contains(id) || self.provisionalIDs.contains(id)
                }
                for (id, url) in builtRawURLs where !isActiveMutation(id) {
                    self.rawURLCache[id] = url
                }
                for (id, r) in builtRecipes where !isActiveMutation(id) && (self.recipeTokens[id] ?? 0) == 0 {
                    self.recipeCache[id] = r
                }
                for (id, d) in builtCurrentThumbMtimes where !isActiveMutation(id) && (self.currentThumbMtimes[id] ?? .distantPast) <= d {
                    self.currentThumbMtimes[id] = d
                }
                for (id, d) in builtExportMtimes where !isActiveMutation(id) && (self.exportMtimes[id] ?? .distantPast) <= d {
                    self.exportMtimes[id] = d
                }
                for (id, d) in builtRecipeDiskMtimes where !isActiveMutation(id) && (self.recipeDiskMtimes[id] ?? .distantPast) <= d {
                    self.recipeDiskMtimes[id] = d
                }
                for (id, url) in builtThumbs where !isActiveMutation(id) {
                    if let existing = self.thumbMap[id], existing == self.currentThumb(id), url != existing {
                        continue
                    }
                    self.thumbMap[id] = url
                }
                self.videoIDs.formUnion(builtVideos)
                self.videoMetaCache.merge(builtVideoMeta) { _, new in new }
                var mergedShots = builtShots.compactMap { shot -> Shot? in
                    if self.deletedInFlightIDs.contains(shot.id) { return nil }
                    if self.savingIDs.contains(shot.id) || self.provisionalIDs.contains(shot.id) { return published[shot.id] }
                    if let existing = published[shot.id], !existing.isFinalizing, existing.version > shot.version {
                        return existing
                    }
                    return shot
                }
                // Guard: NEVER drop in-memory provisional/finalizing shots whose <id>.dng has not hit disk yet!
                let builtIDs = Set(mergedShots.map(\.id))
                for live in self.shots where (live.isFinalizing || self.provisionalIDs.contains(live.id)) && !builtIDs.contains(live.id) && !self.deletedInFlightIDs.contains(live.id) {
                    mergedShots.insert(live, at: mergedShots.firstIndex { $0.id < live.id } ?? mergedShots.endIndex)
                }
                if self.shots != mergedShots {
                    self.videoCount = mergedShots.reduce(0) { $0 + ($1.isVideo ? 1 : 0) }
                    self.shots = mergedShots
                }
            }
        }
    }

    func developed(_ url: URL, recipe: Recipe, priority: Operation.QueuePriority = .high) async -> CIImage? {
        guard recipe.profile != nil else { return nil }
        let key = DevelopmentKey(url, recipe)
        if let hit = recentBases.first(where: { $0.key == key }) { return hit.image }
        if let task = developments[key] { return await task.value }
        let rawKey = RawBaseKey(url, recipe)
        let cachedRaw = recentRawBases.first(where: { $0.key == rawKey })?.image
        let task = Task<CIImage?, Never> {
            let pair: (raw: CIImage, final: CIImage)? = await Self.develop(priority: priority) {
                let rawLinear: CIImage
                if let cachedRaw {
                    rawLinear = cachedRaw
                } else {
                    guard let decoded = Look.rawLinearBase(url, recipe, maxSide: Look.guideSide),
                          let matRaw = Look.materialize(decoded) else { return nil }
                    rawLinear = matRaw
                }
                return (rawLinear, rawLinear)
            }
            guard let pair else { return nil }
            await MainActor.run {
                self.storeCachedRawBase(rawKey, pair.raw)
            }
            return pair.final
        }
        developments[key] = task
        let photo = await task.value
        if let photo {
            storeCachedBase(key, photo)
        }
        developments[key] = nil
        return photo
    }

    private func renderThumb(_ id: String, _ recipe: Recipe, useBackfillQueue: Bool = false) async -> Bool {
        guard hasRawOnDisk(id), !Task.isCancelled else { return false }
        let src = raw(id)
        let thumbDst = currentThumb(id)
        let depthBox = SendableTextureBox(texture: depthTexture(for: id))
        let work: () -> (Date, UIImage?, UIImage?)? = {
            if useBackfillQueue && Self.isViewfinderActive { return nil }
            guard FileManager.default.fileExists(atPath: src.path),
                  let base = Look.base(src, recipe, maxSide: Look.guideSide),
                  let graded = Look.apply(recipe, to: base, depthTexture: depthBox.texture),
                  let data = Look.jpeg(graded, quality: 0.93, renderer: Self.thumbnailContext),
                  let date = Self.writeThumbnailOffMain(data, to: thumbDst) else { return nil }
            let gridThumb = Thumb.decodeData(data, maxPixelSize: 640)
            let displayImg = Self.decodeDisplayJPEG(data: data, maxPixelSize: Int(Look.guideSide))
            return (date, gridThumb, displayImg)
        }
        // Fast native 2400px (1:1 3x Retina) decode + atomic disk write off-main (serves BOTH 640px grid & 0ms razor-sharp PhotoView!).
        let result: (Date, UIImage?, UIImage?)? = useBackfillQueue
            ? await Self.developBackfill(work)
            : await Self.develop(priority: .low, work)
        guard let (date, prepared, displayImg) = result, hasRawOnDisk(id), recipe == self.recipe(id) else { return false }
        commitThumbnail(at: thumbDst, date: date, for: id, prepared: prepared, displayImage: displayImg)
        return true
    }

    nonisolated private static func writeThumbnailOffMain(_ data: Data, to dst: URL) -> Date? {
        guard (try? data.write(to: dst, options: .atomic)) != nil else { return nil }
        return (try? dst.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .now
    }

    private func commitThumbnail(at dst: URL, date: Date, for id: String, prepared: UIImage? = nil, displayImage: UIImage? = nil) {
        let existingVersion = shots.first(where: { $0.id == id })?.version
        let committedVersion: Date
        if let existingVersion, existingVersion != .distantPast, date <= existingVersion {
            committedVersion = existingVersion.addingTimeInterval(0.001)
        } else if date == .distantPast {
            committedVersion = .now
        } else {
            committedVersion = date
        }
        thumbMap[id] = dst
        if dst == currentThumb(id) {
            currentThumbMtimes[id] = date
            thumbTokens[id] = recipeTokens[id] ?? 0
        }
        let cornerThumb = prepared ?? inMemoryProvisionalThumbs[id] ?? displayImage
        if let cornerThumb {
            Thumb.cacheImage(cornerThumb, for: dst, version: committedVersion)
            if shots.first == nil || id >= shots.first!.id {
                lastCommittedCornerThumb = (id: id, image: cornerThumb)
            }
        }
        if let displayImage {
            cacheDisplayImage(displayImage, for: id)
        } else {
            Self.displayCache.removeObject(forKey: displayCacheKey(for: id))
        }
        // Evict in-memory provisional images ONLY AFTER the finalized thumbnail & display image are cached
        // and committed on disk, guaranteeing zero blank/flash frame during the provisional -> final swap.
        removeProvisionalImages(for: id)
        updateShot(Shot(id: id, version: committedVersion, isFinalizing: false))
    }

    private func updateShot(_ shot: Shot) {
        if let i = shots.firstIndex(where: { $0.id == shot.id }) {
            guard shots[i] != shot else { return }
            let delta = (shot.isVideo ? 1 : 0) - (shots[i].isVideo ? 1 : 0)
            if delta != 0 { videoCount += delta }
            shots[i] = shot
        } else {
            if shot.isVideo { videoCount += 1 }
            shots.insert(shot, at: shots.firstIndex { $0.id < shot.id } ?? shots.endIndex)
        }
    }

    // MARK: - Export files (share sheet)

    nonisolated static let exportDir = FileManager.default.temporaryDirectory.appending(path: "Exports")
    nonisolated static func clearExports() { try? FileManager.default.removeItem(at: exportDir) }
}

/// Non-isolated, cancel-aware once-resuming gate for serial `.utility` gallery thumbnail backfill operations.
private final class BackfillOperationGate<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<T?, Never>?
    private var operation: BlockOperation?
    private var finished = false

    func attach(continuation: CheckedContinuation<T?, Never>, operation: BlockOperation) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if finished { return false }
        self.continuation = continuation
        self.operation = operation
        return true
    }

    func complete(with value: T?) {
        let cont: CheckedContinuation<T?, Never>?
        lock.lock()
        if finished {
            cont = nil
        } else {
            finished = true
            cont = continuation
            continuation = nil
            operation = nil
        }
        lock.unlock()
        cont?.resume(returning: value)
    }

    func cancel() {
        let cont: CheckedContinuation<T?, Never>?
        let op: BlockOperation?
        lock.lock()
        if finished {
            cont = nil
            op = nil
        } else {
            finished = true
            cont = continuation
            op = operation
            continuation = nil
            operation = nil
        }
        lock.unlock()
        op?.cancel()
        cont?.resume(returning: nil)
    }

    var isFinished: Bool {
        lock.lock()
        defer { lock.unlock() }
        return finished
    }
}
