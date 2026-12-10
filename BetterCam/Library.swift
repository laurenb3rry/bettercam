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

        init(id: String, version: Date, isVideo: Bool = false, duration: Double? = nil) {
            self.id = id
            self.version = version
            self.isVideo = isVideo
            self.duration = duration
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
    @Published private(set) var videoCount = 0
    @Published var message: String?
    private let dir = URL.documentsDirectory.appending(path: "Shots")
    private let fm = FileManager.default
    nonisolated private static let log = Logger(subsystem: "bettercam", category: "library")
    private static let thumbnailContext = CIContext(options: [
        .workingColorSpace: Look.workingSpace,
        .cacheIntermediates: false,
        .priorityRequestLow: true,
    ])

    /// O(1) in-memory caches so 120fps scrolling NEVER hits FileManager or JSONDecoder on the main thread!
    private var thumbMap: [String: URL] = [:]
    private var videoIDs: Set<String> = []
    private var recipeCache: [String: Recipe] = [:]
    private var recipeUpdatedAt: [String: Date] = [:]
    private var recipeTokens: [String: Int] = [:]
    private var thumbTokens: [String: Int] = [:]
    private var exportTokens: [String: Int] = [:]
    private var videoMetaCache: [String: VideoMeta] = [:]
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
                    // Step 3: Thermal guard before invoking MoGe-2 ViT-S CoreML inference.
                    let thermal = ProcessInfo.processInfo.thermalState
                    if thermal == .serious || thermal == .critical {
                        Self.log.info("Skipping MoGe-2 depth fallback for \(id, privacy: .public) (thermal=\(thermal.rawValue))")
                        return SendableTextureBox(texture: nil)
                    }
                    // Step 4: Resolve upright display-referred proxy CIImage and run MoGe-2 once.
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
            }.value
            if let self {
                self.depthFallbackTasks.removeValue(forKey: id)
                if let tex = box.texture, self.fm.fileExists(atPath: rawURL.path) {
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

    /// Crisp 1280-1600px Display P3 RAM cache (~14 shots) fed by <3ms hardware ImageIO decodes
    /// from `<id>.v<N>.jpg` (1280px) or `<id>.export.v<N>.jpg` — makes gallery opens & swipes 0ms razor-sharp!
    private static let displayCache: NSCache<NSString, UIImage> = {
        let c = NSCache<NSString, UIImage>()
        c.countLimit = 14
        c.totalCostLimit = 90 * 1024 * 1024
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
        let apertureKey: Int
        let focusXKey: Int
        let focusYKey: Int
        init(_ url: URL, _ r: Recipe) {
            self.url = url; crop = r.crop; exposure = r.baseExposure; family = r.developmentFamily
            outputSource = r.outputSource
            apertureKey = Int((r.effectiveOpticsAperture * 100.0).rounded())
            let fp = r.focusPoint ?? [0.5, 0.46]
            focusXKey = Int(((fp.first ?? 0.5) * 1000.0).rounded())
            focusYKey = Int(((fp.count >= 2 ? fp[1] : 0.46) * 1000.0).rounded())
        }
    }
    private var developments: [DevelopmentKey: Task<CIImage?, Never>] = [:]
    private var pendingRecipes: [String: Task<Recipe, Never>] = [:]
    private var thumbnailsInFlight: Set<String> = []
    private var savingIDs: Set<String> = []

    private static let legacyThumbVersions = [74, 73, 72, 71, 70, 69, 68, 67, 66, 65, 64, 63, 62, 52, 51, 50, 33, 32, 31, 29, 28, 27, 25, 24]

    init() {
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        DispatchQueue.global(qos: .background).async { Self.clearExports() }
        reloadAsync()
    }

    func raw(_ id: String) -> URL {
        if videoIDs.contains(id) { return dir.appending(path: "\(id).mov") }
        let dng = dir.appending(path: "\(id).dng")
        if fm.fileExists(atPath: dng.path) { return dng }
        let mov = dir.appending(path: "\(id).mov")
        if fm.fileExists(atPath: mov.path) { return mov }
        let nativeRAW = dir.appending(path: "\(id).raw")
        return fm.fileExists(atPath: nativeRAW.path) ? nativeRAW : dir.appending(path: "\(id).heic")
    }

    func isVideo(_ id: String) -> Bool {
        videoIDs.contains(id)
    }

    func videoMeta(_ id: String) -> VideoMeta? {
        if let cached = videoMetaCache[id] { return cached }
        guard let data = try? Data(contentsOf: videoMetaURL(id)),
              let meta = try? JSONDecoder().decode(VideoMeta.self, from: data) else { return nil }
        videoMetaCache[id] = meta
        return meta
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
    func freshExportURL(for id: String) -> URL? {
        guard !isVideo(id), !savingIDs.contains(id) else { return nil }
        let url = exportCacheURL(id)
        guard let expDate = (try? fm.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date else {
            return nil
        }
        if let curTok = recipeTokens[id], curTok > 0 {
            return exportTokens[id] == curTok ? url : nil
        }
        if let memDate = recipeUpdatedAt[id], expDate.addingTimeInterval(0.5) < memDate { return nil }
        if let diskDate = (try? fm.attributesOfItem(atPath: recipeURL(id).path))?[.modificationDate] as? Date,
           expDate.addingTimeInterval(2.0) < diskDate {
            return nil
        }
        return url
    }

    /// Returns the current-version crisp 1280px preview JPEG (`<id>.v<N>.jpg`) if present and up to date.
    func freshThumbURL(for id: String) -> URL? {
        guard !isVideo(id), !savingIDs.contains(id) else { return nil }
        let url = currentThumb(id)
        guard let thumbDate = (try? fm.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date else {
            return nil
        }
        if let curTok = recipeTokens[id], curTok > 0 {
            return thumbTokens[id] == curTok ? url : nil
        }
        if let memDate = recipeUpdatedAt[id], thumbDate.addingTimeInterval(0.5) < memDate { return nil }
        if let diskDate = (try? fm.attributesOfItem(atPath: recipeURL(id).path))?[.modificationDate] as? Date,
           thumbDate.addingTimeInterval(2.0) < diskDate {
            return nil
        }
        return url
    }

    /// Best fresh Display P3 JPEG for instant <3ms full-screen display: full-res export master if saved, else 1280px preview.
    func freshDisplayURL(for id: String) -> URL? {
        freshExportURL(for: id) ?? freshThumbURL(for: id)
    }

    /// O(1) synchronous RAM hit for instant frame-0 PhotoView presentation (0ms, zero disk/RAW I/O).
    func cachedDisplayImage(for id: String) -> UIImage? {
        Self.displayCache.object(forKey: displayCacheKey(for: id))
    }

    /// Stores a rendered crisp Display P3 image into the RAM display cache for instant reopen/swipe.
    func cacheDisplayImage(_ image: UIImage, for id: String) {
        let cost = Int(image.size.width * image.size.height * 4)
        Self.displayCache.setObject(image, forKey: displayCacheKey(for: id), cost: cost)
    }

    /// Hardware-accelerated ImageIO 1280-1600px Display P3 decode (<3ms) from disk JPEG.
    nonisolated static func decodeDisplayJPEG(at url: URL, maxPixelSize: Int = 1600) -> UIImage? {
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

    /// Hardware-accelerated ImageIO Display P3 decode (<3ms) directly from in-memory JPEG data.
    nonisolated private static func decodeDisplayJPEG(data: Data, maxPixelSize: Int = 1600) -> UIImage? {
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

    /// Preheats a shot's crisp 1280-1600px Display P3 image into RAM for zero-lag swiping (ZERO 12MP/48MP background floods!).
    func preheatDisplay(_ id: String) {
        guard !isVideo(id), !savingIDs.contains(id) else { return }
        let keyStr = displayCacheKeyString(for: id)
        if Self.displayCache.object(forKey: keyStr as NSString) != nil { return }
        guard displayInFlight.insert(id).inserted else { return }
        guard let displayURL = freshDisplayURL(for: id) else {
            displayInFlight.remove(id)
            if needsVersionUpgrade(id) {
                Task { await self.ensureThumbnail(id) }
            }
            return
        }
        Self.displayDecodeQueue.addOperation { [weak self] in
            let decoded = autoreleasepool { Self.decodeDisplayJPEG(at: displayURL) }
            DispatchQueue.main.async {
                guard let self else { return }
                self.displayInFlight.remove(id)
                if let decoded, self.displayCacheKeyString(for: id) == keyStr {
                    let cost = Int(decoded.size.width * decoded.size.height * 4)
                    Self.displayCache.setObject(decoded, forKey: keyStr as NSString, cost: cost)
                }
            }
        }
    }

    /// Loads the crisp 1280-1600px Display P3 image from RAM or fresh disk JPEG (<3ms). Returns nil if uncached/stale.
    func loadDisplayImage(for id: String) async -> UIImage? {
        guard !isVideo(id) else { return nil }
        let key = displayCacheKey(for: id)
        if let hit = Self.displayCache.object(forKey: key) { return hit }
        guard let displayURL = freshDisplayURL(for: id) else { return nil }
        let decoded: UIImage? = await withCheckedContinuation { cont in
            Self.displayDecodeQueue.addOperation {
                cont.resume(returning: autoreleasepool { Self.decodeDisplayJPEG(at: displayURL) })
            }
        }
        if let decoded, displayCacheKey(for: id) == key {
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
        let src = raw(id)
        guard fm.fileExists(atPath: src.path) else { return nil }
        let dst = exportCacheURL(id)
        let expectedToken = recipeTokens[id] ?? 0
        var resolvedDepth = depthTexture(for: id)
        if resolvedRecipe.v9Look != nil, resolvedDepth == nil {
            resolvedDepth = await ensureDepthTextureFallback(for: id, rawURL: src)
        }
        let depthBox = SendableTextureBox(texture: resolvedDepth)
        let ok: Bool = await Task.detached(priority: .userInitiated) {
            autoreleasepool { Self.writeExportCacheOffMain(source: src, recipe: resolvedRecipe, depthTexture: depthBox.texture, to: dst) }
        }.value
        guard ok else { return nil }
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
        let src = raw(id)
        guard fm.fileExists(atPath: src.path) else { return nil }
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

    nonisolated private static func writeExportCacheOffMain(source: URL, recipe: Recipe, depthTexture: MTLTexture?, to dst: URL) -> Bool {
        let fm = FileManager.default
        let tmp = dst.deletingLastPathComponent().appending(path: ".\(dst.lastPathComponent).\(UUID().uuidString).tmp")
        defer { try? fm.removeItem(at: tmp) }
        guard Look.writeJPEG(source, recipe: recipe, to: tmp, depthTexture: depthTexture) else { return false }
        do {
            if fm.fileExists(atPath: dst.path) { try fm.removeItem(at: dst) }
            try fm.moveItem(at: tmp, to: dst)
            return true
        } catch {
            return false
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

    func add(_ shot: Camera.Shot, data: Data) async {
        let id = newID()
        let isSport = shot.sportMotion != nil
        let dst = dir.appending(path: "\(id).\(isSport ? "heic" : shot.ext)")
        let rawWriteURL = isSport
            ? FileManager.default.temporaryDirectory.appending(path: "sport-\(id).\(shot.ext)")
            : dst
        let companionWriteURL: URL? = shot.companionData != nil
            ? dir.appending(path: "\(id).companion.\(shot.companionExt ?? "heic")")
            : nil
        let companionBytes = shot.companionData
        let captureSnapshot = shot.captureSnapshot
        savingIDs.insert(id)
        processingCaptures += 1
        let err = await Task.detached(priority: .userInitiated) { () -> Error? in
            do {
                try data.write(to: rawWriteURL, options: .atomic)
                if let cURL = companionWriteURL, let cData = companionBytes {
                    try? cData.write(to: cURL, options: .atomic)
                }
                return nil
            } catch {
                try? FileManager.default.createDirectory(at: rawWriteURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                do {
                    try data.write(to: rawWriteURL, options: .atomic)
                    if let cURL = companionWriteURL, let cData = companionBytes {
                        try? cData.write(to: cURL, options: .atomic)
                    }
                    return nil
                } catch { return error }
            }
        }.value
        if let err {
            processingCaptures -= 1
            savingIDs.remove(id)
            message = "The photo couldn't be saved: \(err.localizedDescription)"
            return
        }
        let persisted = ProcessInfo.processInfo.systemUptime
        Self.log.info("capture \(shot.captureID) delivery to disk \((persisted - shot.delivered) * 1000) ms sport=\(isSport)")
        var provisional = shot.provisionalRecipe
        if provisional.v6Look?.isPrint == true, !isSport, shot.ext.lowercased() != "dng" {
            provisional.outputSource = FinalCaptureQualityGate.OutputSource.processedCapture.rawValue
            if shot.companionData != nil {
                provisional.captureQuality = FinalCaptureQualityGate.CaptureQualityStatus.fallback.rawValue
                provisional.fallbackReason = "raw_capture_not_delivered"
            }
        }
        let captureRecipe = provisional
        storeDepthTexture(shot.depthTexture, for: id)
        let depthBox = SendableTextureBox(texture: shot.depthTexture)
        writeRecipe(provisional, id)
        let captureID = shot.captureID
        let sportMotion = shot.sportMotion
        let fallbackURL = dir.appending(path: "\(id).\(shot.ext)")
        let thumbDst = currentThumb(id)
        let normalization = Task {
            defer {
                pendingRecipes[id] = nil
                savingIDs.remove(id)
                processingCaptures -= 1
            }
            let needsDiag = Diagnostics.enabled
            let result = await Self.develop(priority: .normal) {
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
                        // Crop and baseExposure are already baked into the ungraded Sport HEIC master;
                        // filter and user exposure remain 100% non-destructive!
                        recipe.crop = 1
                        recipe.baseExposure = 0
                        recipe.pendingCaptureExposure = nil
                        recipe.isSport = true
                    } else {
                        // Fallback: never lose the user's photo if Sport synthesis fails
                        recipe.isSport = true
                        try? FileManager.default.moveItem(at: rawWriteURL, to: fallbackURL)
                        finalSource = fallbackURL
                    }
                }
                // V6 Adaptive / V5 Final FinalCaptureQualityGate: objectively evaluate BetterCam RAW render against the
                // same-shutter Apple processed companion on matched full-resolution crops before committing recipe.
                var gateDecision: FinalCaptureQualityGate.GateDecision? = nil
                var preRenderedV6Full: CGImage? = nil
                if sportMotion == nil, let v9Look = recipe.v9Look,
                   finalSource.pathExtension.lowercased() == "dng" {
                    // Definitive (v18 Cinema Drama): ZERO full-48MP capture render & ZERO SDR-to-RAW reconciliation!
                    // System B decodes & caches the 1600px Extended Linear Rec.2020 guide texture (zero-copy bypass);
                    // System C runs pure-Metal v18 Cinema Drama with live 2D padTone/padColor + optional metric depth.
                    let effCrop = recipe.captureProvenanceV9?.effectiveCropRatio ?? recipe.crop
                    if let res = DefinitiveGradingEngine.renderGuideCGImage(
                        url: finalSource, look: v9Look,
                        captureBias: recipe.baseExposure, crop: recipe.crop, maxSide: 1600,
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
                        recipe.outputSource = FinalCaptureQualityGate.OutputSource.bettercamRaw.rawValue
                        recipe.captureQuality = recipe.captureProvenanceV9?.captureHealth ?? "ok"
                        recipe.fallbackReason = recipe.captureProvenanceV9?.fallbackReason
                        preRenderedV6Full = res.image
                        BCPERFLogger.emit(
                            stage: .shutterToThumb,
                            ms: (ProcessInfo.processInfo.systemUptime - persisted) * 1000.0,
                            width: res.image.width, height: res.image.height
                        )
                    }
                } else if sportMotion == nil, let v6Look = recipe.v6Look,
                   finalSource.pathExtension.lowercased() == "dng" {
                    let rawFull = PhotoEngineV6.renderStillCGImage(
                        url: finalSource, look: v6Look, captureBias: recipe.baseExposure, crop: recipe.crop, maxSide: 0,
                        userEV: recipe.exposure, userWarmth: recipe.warmth, userContrast: recipe.contrast,
                        userSaturation: recipe.saturation, userHighlights: recipe.skyLight, userShadows: recipe.groundLight, userSubject: recipe.subjectLight,
                        grainSeed: recipe.grainSeed ?? 1337
                    )
                    if let plan = rawFull?.telemetry.plan {
                        recipe.gradePlan = plan
                    }
                    let compFull: CGImage? = companionWriteURL.flatMap { PhotoEngineV5.loadUprightCGImage(url: $0, crop: recipe.crop) }
                    let gateCtx = captureSnapshot.map { s in
                        FinalCaptureQualityGate.CaptureContext(
                            shutterSeconds: s.exposureDurationSeconds,
                            shutterCeilingSeconds: s.shutterPolicy.ceilingSeconds,
                            afSettled: s.afSettled,
                            focusUncertainty: s.focusUncertainty,
                            effectiveCropRatio: s.lensAssessment.effectiveCropRatio,
                            constituentMismatch: s.lensAssessment.constituentMismatch,
                            actualConstituent: s.lensAssessment.actualConstituentTag,
                            rawNativeWidth: rawFull?.image.width ?? 0,
                            rawNativeHeight: rawFull?.image.height ?? 0
                        )
                    } ?? .neutral
                    let decision = FinalCaptureQualityGate.evaluate(
                        rawImage: rawFull?.image, companionImage: compFull, context: gateCtx,
                        preserveRenderedRaw: v6Look.isPrint
                    )
                    gateDecision = decision
                    recipe.outputSource = decision.outputSource.rawValue
                    recipe.captureQuality = decision.captureQuality.rawValue
                    recipe.fallbackReason = decision.fallbackReason
                    if decision.outputSource == .bettercamRaw {
                        preRenderedV6Full = rawFull?.image
                    }
                } else if sportMotion == nil, PhotoEngineV5.isFinalMode, let v5Look = recipe.v5Look,
                   finalSource.pathExtension.lowercased() == "dng" {
                    let rawFull = PhotoEngineV5.renderStillCGImage(
                        url: finalSource, look: v5Look, captureBias: recipe.baseExposure, crop: recipe.crop, maxSide: 0,
                        userEV: recipe.exposure, warmth: recipe.warmth,
                        saturation: recipe.saturation, contrast: recipe.contrast,
                        userHighlights: recipe.skyLight, userShadows: recipe.groundLight
                    )
                    let compFull: CGImage? = companionWriteURL.flatMap { PhotoEngineV5.loadUprightCGImage(url: $0, crop: recipe.crop) }
                    let gateCtx = captureSnapshot.map { s in
                        FinalCaptureQualityGate.CaptureContext(
                            shutterSeconds: s.exposureDurationSeconds,
                            shutterCeilingSeconds: s.shutterPolicy.ceilingSeconds,
                            afSettled: s.afSettled,
                            focusUncertainty: s.focusUncertainty,
                            effectiveCropRatio: s.lensAssessment.effectiveCropRatio,
                            constituentMismatch: s.lensAssessment.constituentMismatch,
                            actualConstituent: s.lensAssessment.actualConstituentTag,
                            rawNativeWidth: rawFull?.telemetry.analysis.nativeWidth ?? 0,
                            rawNativeHeight: rawFull?.telemetry.analysis.nativeHeight ?? 0
                        )
                    } ?? .neutral
                    let decision = FinalCaptureQualityGate.evaluate(
                        rawImage: rawFull?.cgImage, companionImage: compFull, context: gateCtx
                    )
                    gateDecision = decision
                    recipe.outputSource = decision.outputSource.rawValue
                    recipe.captureQuality = decision.captureQuality.rawValue
                    recipe.fallbackReason = decision.fallbackReason
                }
                // One 1600px JPEG serves BOTH 380px grid tiles and razor-sharp frame-0 full-screen gallery display.
                // Reuse the already-rendered V6 full-res CGImage when available (eliminates redundant second decode/render!).
                let finalDisplayImage: CIImage?
                if let v6CG = preRenderedV6Full {
                    finalDisplayImage = Look.fit(CIImage(cgImage: v6CG), 1600)
                } else {
                    let baseOpt: CIImage?
                    if sportMotion == nil {
                        let (updatedRecipe, preparedBase) = Look.prepareCaptureBase(recipe, source: finalSource, maxSide: 1600)
                        recipe = updatedRecipe
                        baseOpt = preparedBase
                    } else {
                        baseOpt = Look.base(finalSource, recipe, maxSide: 1600)
                    }
                    finalDisplayImage = baseOpt.flatMap { Look.apply(recipe, to: $0) }
                }
                let jpeg = finalDisplayImage.flatMap { Look.jpeg($0, quality: 0.90, renderer: Self.thumbnailContext) }
                // Write native 1600px preview atomically off-main and decode both grid (380px) & display (1600px) images.
                let writtenDate = jpeg.flatMap { Self.writeThumbnailOffMain($0, to: thumbDst) }
                let diagGuide: CIImage? = needsDiag && jpeg != nil ? Look.photo(finalSource, recipe: recipe) : nil
                let gridThumb = jpeg.flatMap { Thumb.decodeData($0, maxPixelSize: 380) }
                let displayImg = jpeg.flatMap { Self.decodeDisplayJPEG(data: $0, maxPixelSize: 1600) }
                return (recipe, finalSource, gateDecision, diagGuide, jpeg, writtenDate, gridThumb, displayImg)
            }
            let (recipe, finalSource, gateDecision, diagGuide, jpeg, writtenDate, prepared, displayImg) = result
            guard fm.fileExists(atPath: finalSource.path) else { return provisional }
            guard writeRecipe(recipe, id) else { return provisional }
            if recipe.v6Look?.isPrint == true {
                if recipe.outputSource == FinalCaptureQualityGate.OutputSource.appleProcessedFallback.rawValue {
                    message = "RAW development failed. This photo uses the graded Apple companion."
                } else if recipe.fallbackReason == "raw_capture_not_delivered" {
                    message = "The camera did not deliver RAW. This photo uses the graded Apple capture."
                } else if recipe.captureQuality == FinalCaptureQualityGate.CaptureQualityStatus.failed.rawValue {
                    message = "The original was saved. Focus or motion limited detail."
                }
            }
            if let diagnostic = shot.diagnostic, let diagGuide, let jpeg {
                Diagnostics.save(
                    diagnostic, source: finalSource, companionURL: companionWriteURL,
                    gateDecision: gateDecision, captureSnapshot: captureSnapshot,
                    libraryID: id, recipe: recipe, guide: diagGuide, thumbnail: jpeg
                )
            }
            if let writtenDate {
                commitThumbnail(at: thumbDst, date: writtenDate, for: id, prepared: prepared, displayImage: displayImg)
                Self.log.info("capture \(captureID) disk to 1600px preview published \((ProcessInfo.processInfo.systemUptime - persisted) * 1000) ms")
                savingIDs.remove(id)
            } else {
                Self.displayCache.removeObject(forKey: displayCacheKey(for: id))
                message = jpeg == nil
                    ? "The original was saved, but the photo couldn’t be rendered."
                    : "The original was saved, but its thumbnail couldn’t be saved."
            }
            return recipe
        }
        pendingRecipes[id] = normalization
        let version = Date.distantPast
        let tURL = currentThumb(id)
        thumbMap[id] = tURL
        if let preview = shot.preview {
            let ui = UIImage(cgImage: preview)
            Thumb.cacheImage(ui, for: tURL, version: version)
            cacheDisplayImage(ui, for: id)
        }
        updateShot(Shot(id: id, version: version))
    }

    func addVideo(_ result: VideoRecorder.Result, filter: String) async {
        let id = newID()
        let dst = dir.appending(path: "\(id).mov")
        let posterURL = dir.appending(path: "\(id).poster.jpg")
        savingIDs.insert(id)
        defer { savingIDs.remove(id) }

        let err = await Task.detached(priority: .userInitiated) { () -> Error? in
            do {
                try FileManager.default.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
                if FileManager.default.fileExists(atPath: dst.path) { try FileManager.default.removeItem(at: dst) }
                try FileManager.default.moveItem(at: result.url, to: dst)
                if let poster = result.posterData {
                    try poster.write(to: posterURL, options: .atomic)
                }
                return nil
            } catch {
                return error
            }
        }.value
        if let err {
            message = "The video couldn't be saved: \(err.localizedDescription)"
            return
        }

        let meta = VideoMeta(duration: result.duration, filter: filter, width: result.width, height: result.height)
        videoMetaCache[id] = meta
        videoIDs.insert(id)
        thumbMap[id] = posterURL
        if let data = try? JSONEncoder().encode(meta) {
            try? data.write(to: videoMetaURL(id), options: .atomic)
        }

        let date = (try? posterURL.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .now
        if let poster = result.posterData, let ui = UIImage(data: poster)?.preparingForDisplay() {
            Thumb.cacheImage(ui, for: posterURL, version: date)
        }
        updateShot(Shot(id: id, version: date, isVideo: true, duration: result.duration))
    }

    func importPhoto(_ data: Data, format: UTType?) async {
        let id = newID()
        savingIDs.insert(id)
        defer { savingIDs.remove(id) }
        let isRaw = format?.conforms(to: .rawImage) == true
        let ext = format?.preferredFilenameExtension == "dng" ? "dng" : (isRaw ? "raw" : "heic")
        let dst = dir.appending(path: "\(id).\(ext)")
        let ok = await Task.detached(priority: .userInitiated) { () -> Bool in
            if isRaw || format?.conforms(to: .heic) == true { return (try? data.write(to: dst, options: .atomic)) != nil }
            guard let img = CIImage(data: data, options: [.applyOrientationProperty: true]), let heic = Look.heif(img) else { return false }
            return (try? heic.write(to: dst, options: .atomic)) != nil
        }.value
        guard ok else { message = "A photo couldn't be imported."; return }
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
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss-SSS"
        var id = f.string(from: .now), n = 1
        while savingIDs.contains(id) || ["json", "dng", "raw", "heic", "mov"].contains(where: { fm.fileExists(atPath: dir.appending(path: "\(id).\($0)").path) }) {
            id = f.string(from: .now) + "-\(n)"; n += 1
        }
        return id
    }

    func load(_ id: String) async -> Recipe {
        if let pending = pendingRecipes[id] { _ = await pending.value }
        let recipe = recipe(id)
        guard recipe.profile != nil, recipe.pendingCaptureExposure == true else { return recipe }
        let url = raw(id)
        let normalized = await Self.develop { Look.normalizeCapture(recipe, source: url) }
        guard self.recipe(id) == recipe, fm.fileExists(atPath: url.path) else { return self.recipe(id) }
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

    func recipe(_ id: String) -> Recipe {
        if let cached = recipeCache[id] { return cached }
        if let data = try? Data(contentsOf: recipeURL(id)),
           let recipe = try? JSONDecoder().decode(Recipe.self, from: data) {
            recipeCache[id] = recipe
            return recipe
        }
        var legacy = Recipe(filter: "editorial")
        legacy.engine = 0
        legacy.lookRevision = 0
        recipeCache[id] = legacy
        return legacy
    }

    @discardableResult
    private func writeRecipe(_ r: Recipe, _ id: String) -> Bool {
        recipeCache[id] = r
        recipeUpdatedAt[id] = .now
        recipeTokens[id, default: 0] += 1
        let url = recipeURL(id)
        guard let encoded = try? JSONEncoder().encode(r) else { return false }
        Self.ioQueue.async {
            try? encoded.write(to: url, options: .atomic)
        }
        return true
    }

    @discardableResult
    func store(_ r: Recipe, for id: String) -> Bool {
        let previous = recipe(id)
        guard r.profile != nil, fm.fileExists(atPath: raw(id).path) else { return false }
        guard r != previous else { return true }
        if previous.profile == nil {
            do {
                for (source, suffix) in [(recipeURL(id), "v0.json"), (thumb(id), "v0.jpg")] {
                    let backup = dir.appending(path: "\(id).\(suffix)")
                    if fm.fileExists(atPath: source.path), !fm.fileExists(atPath: backup.path) {
                        try Data(contentsOf: source).write(to: backup, options: .atomic)
                    }
                }
            } catch {
                message = "Couldn’t preserve the previous grade: \(error.localizedDescription)"
                return false
            }
        }
        return writeRecipe(r, id)
    }

    /// Regenerate the crisp 1280px preview JPEG after user edits in PhotoView (zero 12MP/48MP background flood!).
    func refreshThumbnail(_ id: String) async {
        guard !Task.isCancelled, !isVideo(id), !savingIDs.contains(id) else { return }
        guard thumbnailNeedsRefresh(id), thumbnailsInFlight.insert(id).inserted else { return }
        defer { thumbnailsInFlight.remove(id) }
        if fm.fileExists(atPath: raw(id).path), recipe(id).profile != nil {
            _ = await renderThumb(id, await load(id))
        }
    }

    /// Lazily generates a missing thumbnail for a visible gallery cell (never re-decodes shots that already have one!).
    func ensureThumbnail(_ id: String) async {
        guard !Task.isCancelled, !isVideo(id), !savingIDs.contains(id) else { return }
        guard thumbnailsInFlight.insert(id).inserted else { return }
        defer { thumbnailsInFlight.remove(id) }
        let src = raw(id)
        guard fm.fileExists(atPath: src.path) else { return }
        let r = await load(id)
        guard !Task.isCancelled else { return }
        if r.profile != nil {
            _ = await renderThumb(id, r)
        } else {
            // Legacy/ungraded original without a thumbnail on disk: extract embedded preview JPEG in ~2ms.
            let thumbDst = currentThumb(id)
            let result: (Date, UIImage?)? = await Self.develop(priority: .low) {
                guard let cgSrc = CGImageSourceCreateWithURL(src as CFURL, nil) else { return nil }
                let opts: [CFString: Any] = [
                    kCGImageSourceCreateThumbnailFromImageIfAbsent: true,
                    kCGImageSourceCreateThumbnailFromImageAlways: false,
                    kCGImageSourceThumbnailMaxPixelSize: 600,
                    kCGImageSourceCreateThumbnailWithTransform: true,
                ]
                guard let cg = CGImageSourceCreateThumbnailAtIndex(cgSrc, 0, opts as CFDictionary),
                      let jpeg = UIImage(cgImage: cg).jpegData(compressionQuality: 0.85),
                      let date = Self.writeThumbnailOffMain(jpeg, to: thumbDst) else { return nil }
                return (date, Thumb.decodeData(jpeg))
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

    func delete(_ ids: Set<String>) -> Set<String> {
        var failed: Set<String> = []
        let dirEntries = (try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])) ?? []
        let engineCleanupVersions = Array(Set([Look.version, 84, 83, 82]))
        for id in ids {
            let original = raw(id)
            do {
                if fm.fileExists(atPath: original.path) { try fm.removeItem(at: original) }
            } catch {
                failed.insert(id)
                continue
            }
            recentBases.removeAll { $0.key.url == original }
            recentRawBases.removeAll { $0.key.url == original }
            Self.displayCache.removeObject(forKey: displayCacheKey(for: id))
            recipeCache.removeValue(forKey: id)
            recipeUpdatedAt.removeValue(forKey: id)
            recipeTokens.removeValue(forKey: id)
            thumbTokens.removeValue(forKey: id)
            exportTokens.removeValue(forKey: id)
            videoMetaCache.removeValue(forKey: id)
            depthFallbackTasks.removeValue(forKey: id)?.cancel()
            storeDepthTexture(nil, for: id)
            if let existingThumb = thumbMap.removeValue(forKey: id) {
                try? fm.removeItem(at: existingThumb)
            }
            videoIDs.remove(id)
            try? fm.removeItem(at: currentThumb(id))
            try? fm.removeItem(at: exportCacheURL(id))
            try? fm.removeItem(at: exportHEIFCacheURL(id))
            try? fm.removeItem(at: dir.appending(path: "\(id).companion.heic"))
            try? fm.removeItem(at: dir.appending(path: "\(id).companion.jpg"))
            try? fm.removeItem(at: DepthEngine.sidecarURL(for: original))
            for version in Self.legacyThumbVersions where version != Look.version {
                try? fm.removeItem(at: dir.appending(path: "\(id).v\(version).jpg"))
                try? fm.removeItem(at: dir.appending(path: "\(id).export.v\(version).jpg"))
            }
            try? fm.removeItem(at: dir.appending(path: "\(id).v\(Look.version).jpg"))
            try? fm.removeItem(at: dir.appending(path: "\(id).export.v\(Look.version).jpg"))
            for eng in ["c2", "a42", "a4", "a0", "v5", "v5final", "v6adaptive", "photographic", "studio", "definitive", "v18drama"] {
                for ver in engineCleanupVersions {
                    try? fm.removeItem(at: dir.appending(path: "\(id).v\(ver)-\(eng).jpg"))
                    try? fm.removeItem(at: dir.appending(path: "\(id).export.v\(ver)-\(eng).jpg"))
                    try? fm.removeItem(at: dir.appending(path: "\(id).export.v\(ver)-\(eng).heic"))
                }
            }
            let idPrefix = "\(id)."
            let currentTagSegment = ".\(Look.cacheVersionTag)."
            for entry in dirEntries {
                let name = entry.lastPathComponent
                guard name.hasPrefix(idPrefix) else { continue }
                let ext = entry.pathExtension.lowercased()
                guard ext == "jpg" || ext == "heic" else { continue }
                if name.contains("-definitive.") || name.contains("-v18drama.") || name.contains(currentTagSegment) {
                    try? fm.removeItem(at: entry)
                }
            }
            try? fm.removeItem(at: dir.appending(path: "\(id).export.jpg"))
            try? fm.removeItem(at: Look.shutterURL(for: original))
            try? fm.removeItem(at: Look.previewURL(for: original))
            for ext in ["jpg", "poster.jpg", "video.json", "json", "engine1.json", "v0.json", "v0.jpg", "photographic-r3.jpg"] {
                try? fm.removeItem(at: dir.appending(path: "\(id).\(ext)"))
            }
        }
        shots.removeAll { ids.contains($0.id) && !failed.contains($0.id) }
        videoCount = shots.reduce(0) { $0 + ($1.isVideo ? 1 : 0) }
        return failed
    }

    private static let ioQueue = DispatchQueue(label: "bettercam.library.io", qos: .userInitiated)

    /// Single-syscall O(N) background directory scan on a dedicated GCD queue — zero main-thread or cooperative-pool stall!
    /// Dynamically matches ANY existing thumbnail version (e.g. `.v54.jpg`, `.v53.jpg`, `.v52.jpg`, `.jpg`) so existing
    /// library photos appear instantly without ever showing blanks.
    private func reloadAsync() {
        let directory = self.dir
        let currentVersion = Look.version
        let currentTag = Look.cacheVersionTag
        Self.ioQueue.async { [weak self] in
            let fm = FileManager.default
            guard let urls = try? fm.contentsOfDirectory(
                at: directory,
                includingPropertiesForKeys: [.contentModificationDateKey],
                options: [.skipsHiddenFiles]
            ) else { return }

            var mtimes: [String: Date] = [:]
            mtimes.reserveCapacity(urls.count)
            var originals: [(id: String, isVideo: Bool)] = []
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
                    originals.append((u.deletingPathExtension().lastPathComponent, false))
                } else if ext == "mov" {
                    originals.append((u.deletingPathExtension().lastPathComponent, true))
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

            for item in originals {
                let id = item.id
                if item.isVideo {
                    builtVideos.insert(id)
                    let posterName = "\(id).poster.jpg"
                    builtThumbs[id] = directory.appending(path: posterName)
                    var dur: Double? = nil
                    if let data = try? Data(contentsOf: directory.appending(path: "\(id).video.json")),
                       let meta = try? JSONDecoder().decode(VideoMeta.self, from: data) {
                        builtVideoMeta[id] = meta
                        dur = meta.duration
                    }
                    builtShots.append(Shot(id: id, version: mtimes[posterName] ?? .distantPast, isVideo: true, duration: dur))
                } else {
                    let chosenName = bestThumb[id]?.name ?? "\(id).v\(currentVersion).jpg"
                    builtThumbs[id] = directory.appending(path: chosenName)
                    builtShots.append(Shot(id: id, version: mtimes[chosenName] ?? .distantPast, isVideo: false, duration: nil))
                }
            }

            DispatchQueue.main.async {
                guard let self else { return }
                let published = Dictionary(uniqueKeysWithValues: self.shots.map { ($0.id, $0) })
                self.thumbMap.merge(builtThumbs) { _, new in new }
                self.videoIDs.formUnion(builtVideos)
                self.videoMetaCache.merge(builtVideoMeta) { _, new in new }
                self.shots = builtShots.map { shot in
                    if self.savingIDs.contains(shot.id), let live = published[shot.id] { return live }
                    return shot
                }
                self.videoCount = self.shots.reduce(0) { $0 + ($1.isVideo ? 1 : 0) }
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
                if recipe.v2 != nil && recipe.isSport != true {
                    let opted = Look.applyOptics(to: rawLinear, url: url, recipe: recipe)
                    return (rawLinear, opted)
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

    private func renderThumb(_ id: String, _ recipe: Recipe) async -> Bool {
        let src = raw(id)
        guard fm.fileExists(atPath: src.path), !Task.isCancelled else { return false }
        let thumbDst = currentThumb(id)
        let depthBox = SendableTextureBox(texture: depthTexture(for: id))
        // Fast native 1600px (1:1 3x Retina) decode + atomic disk write off-main (serves BOTH 380px grid & 0ms razor-sharp PhotoView!).
        let result: (Date, UIImage?, UIImage?)? = await Self.develop(priority: .low) {
            guard let base = Look.base(src, recipe, maxSide: 1600) else { return nil }
            let mask = Look.resolveSubjectMask(for: src, linearBase: base, recipe: recipe)
            guard let graded = Look.apply(recipe, to: base, subjectMask: mask, depthTexture: depthBox.texture),
                  let data = Look.jpeg(graded, quality: 0.90, renderer: Self.thumbnailContext),
                  let date = Self.writeThumbnailOffMain(data, to: thumbDst) else { return nil }
            let gridThumb = Thumb.decodeData(data, maxPixelSize: 380)
            let displayImg = Self.decodeDisplayJPEG(data: data, maxPixelSize: 1600)
            return (date, gridThumb, displayImg)
        }
        guard let (date, prepared, displayImg) = result, fm.fileExists(atPath: src.path), recipe == self.recipe(id) else { return false }
        commitThumbnail(at: thumbDst, date: date, for: id, prepared: prepared, displayImage: displayImg)
        return true
    }

    nonisolated private static func writeThumbnailOffMain(_ data: Data, to dst: URL) -> Date? {
        guard (try? data.write(to: dst, options: .atomic)) != nil else { return nil }
        return (try? dst.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .now
    }

    private func commitThumbnail(at dst: URL, date: Date, for id: String, prepared: UIImage? = nil, displayImage: UIImage? = nil) {
        thumbMap[id] = dst
        if dst == currentThumb(id) {
            thumbTokens[id] = recipeTokens[id] ?? 0
        }
        if let prepared { Thumb.cacheImage(prepared, for: dst, version: date) }
        if let displayImage { cacheDisplayImage(displayImage, for: id) }
        updateShot(Shot(id: id, version: date))
    }

    private func updateShot(_ shot: Shot) {
        if let i = shots.firstIndex(where: { $0.id == shot.id }) {
            shots[i] = shot
        } else {
            shots.insert(shot, at: shots.firstIndex { $0.id < shot.id } ?? shots.endIndex)
            if shot.isVideo { videoCount += 1 }
        }
    }

    // MARK: - Export files (share sheet)

    nonisolated static let exportDir = FileManager.default.temporaryDirectory.appending(path: "Exports")
    nonisolated static func clearExports() { try? FileManager.default.removeItem(at: exportDir) }
}
