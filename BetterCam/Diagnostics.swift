import Combine
import CoreImage
import CoreVideo
import Foundation
import ImageIO
import os
#if canImport(UIKit)
import UIKit
#endif

@MainActor
final class DiagnosticsStatus: ObservableObject {
    static let shared = DiagnosticsStatus()
    @Published private(set) var pendingCount: Int = 0
    @Published private(set) var lastCompletedID: String?

    func begin() { pendingCount += 1 }
    func end(completedID: String?) {
        pendingCount = max(0, pendingCount - 1)
        if let completedID { lastCompletedID = completedID }
    }
}

/// Opt-in capture diagnostics for preview/still calibration (research/v1/redevelopment §8).
/// Off by default; enable with the launch argument `-diagnostic-capture YES` (Xcode scheme). Writes only to
/// Documents/Diagnostics/, never read by the gallery, editor or export. Keeps the newest `limit` captures.
enum Diagnostics {
    static let enabled = UserDefaults.standard.bool(forKey: "diagnostic-capture")
    static let limit = 20
    static let minimumFreeMB = 1500
    static let directory = URL.documentsDirectory.appending(path: "Diagnostics")
    private static let log = Logger(subsystem: "bettercam", category: "diagnostics")
    private static let queue = DispatchQueue(label: "diagnostics", qos: .utility)

    /// Everything known at the shutter, before the still is developed.
    struct Capture {
        var frame: Frame?
        var info: [String: Any]         // JSON-safe telemetry
    }

    /// Last viewfinder frame state (video queue).
    struct Frame {
        let ungraded: CGImage, graded: CGImage
        let buffer: CVPixelBuffer
        let preLook: CIImage
        let pts: Double, uptime: TimeInterval
        let generation: Int
        let info: [String: Any]
    }

    /// Plain JSON-safe copy of ImageIO/AVFoundation values.
    static func plain(_ v: Any?) -> Any {
        switch v {
        case let d as [String: Any]: return d.mapValues { plain($0) }
        case let a as [Any]: return a.map { plain($0) }
        case let n as NSNumber: return n.doubleValue.isFinite ? n : "\(n)"
        case let s as String: return s
        case nil: return NSNull()
        default: return String(describing: v!)
        }
    }

    /// Called once the still's recipe is final. Runs off the capture path; failures only log.
    /// Protected by a UIKit background task + atomic staging directory rename so switching apps
    /// immediately after shutter capture never leaves a half-written diagnostic folder.
    static func save(
        _ capture: Capture,
        source: URL,
        companionURL: URL? = nil,
        libraryID: String,
        recipe: Recipe,
        guide: CIImage,
        thumbnail: Data
    ) {
        #if canImport(UIKit)
        Task { @MainActor in
            DiagnosticsStatus.shared.begin()
            var bgID: UIBackgroundTaskIdentifier = .invalid
            bgID = UIApplication.shared.beginBackgroundTask(withName: "Diagnostics.\(libraryID)") {
                if bgID != .invalid {
                    UIApplication.shared.endBackgroundTask(bgID)
                    bgID = .invalid
                }
            }
            queue.async {
                let ok = writeAtomically(
                    capture, source: source, companionURL: companionURL,
                    libraryID: libraryID, recipe: recipe, guide: guide, thumbnail: thumbnail
                )
                Task { @MainActor in
                    DiagnosticsStatus.shared.end(completedID: ok ? libraryID : nil)
                    if bgID != .invalid {
                        UIApplication.shared.endBackgroundTask(bgID)
                        bgID = .invalid
                    }
                }
            }
        }
        #else
        queue.async {
            _ = writeAtomically(
                capture, source: source, companionURL: companionURL,
                libraryID: libraryID, recipe: recipe, guide: guide, thumbnail: thumbnail
            )
        }
        #endif
    }

    private static func writeAtomically(
        _ capture: Capture,
        source: URL,
        companionURL: URL?,
        libraryID: String,
        recipe: Recipe,
        guide: CIImage,
        thumbnail: Data
    ) -> Bool {
        let folder = directory.appending(path: "\(libraryID)")
        let staging = directory.appending(path: ".staging-\(libraryID)")
        let fm = FileManager.default
        guard let free = (try? URL.documentsDirectory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?
                .volumeAvailableCapacityForImportantUsage, free / 1_048_576 > minimumFreeMB else {
            log.error("diagnostic capture skipped: low storage")
            return false
        }
        do {
            try fm.createDirectory(at: directory, withIntermediateDirectories: true)
            if fm.fileExists(atPath: staging.path) { try? fm.removeItem(at: staging) }
            try fm.createDirectory(at: staging, withIntermediateDirectories: true)
            // 1. Retain untouched original RAW/DNG (hard link when possible, copy fallback so originals are never lost).
            let origDest = staging.appending(path: "original.\(source.pathExtension)")
            if (try? fm.linkItem(at: source, to: origDest)) == nil {
                try? fm.copyItem(at: source, to: origDest)
            }
            // 2. Retain same-shutter Apple processed companion when available (or legacy developBase fallback if unpaired).
            var companionProvenance = "unavailable"
            if let compURL = companionURL, fm.fileExists(atPath: compURL.path) {
                let compExt = compURL.pathExtension.isEmpty ? "heic" : compURL.pathExtension
                let compDest = staging.appending(path: "apple-companion.\(compExt)")
                if (try? fm.linkItem(at: compURL, to: compDest)) == nil {
                    try? fm.copyItem(at: compURL, to: compDest)
                }
                companionProvenance = "same_shutter_avfoundation_processed"
            } else if let appleComp = Look.developBase(source, crop: recipe.crop, exposure: recipe.baseExposure, maxSide: 2048),
                      let appleData = Look.jpeg(appleComp, quality: 0.92) {
                try? appleData.write(to: staging.appending(path: "apple-companion.jpg"))
                companionProvenance = "offline_ciraw_developBase_fallback"
            }
            var info = capture.info
            info["libraryID"] = libraryID
            info["recipe"] = (try? JSONSerialization.jsonObject(with: JSONEncoder().encode(recipe)))
            info["outputSource"] = recipe.outputSource ?? "bettercamRaw"
            info["captureQuality"] = recipe.captureQuality ?? "ok"
            info["fallbackReason"] = recipe.fallbackReason ?? NSNull()
            info["companionProvenance"] = companionProvenance
            info["thermalStateAtDiagnostics"] = ThermalCondition.current().rawValue
            info["peakFootprintMB"] = Look.footprintMB()
            info["renderer"] = ["description": Look.rendererDescription, "lookVersion": Look.version,
                                "gradeRevision": 6, "recipeVersion": recipe.version, "engine": recipe.engine]
            info["stillRender"] = ["captureCorrectionEV": recipe.baseExposure, "userEV": recipe.exposure,
                                   "guide": "\(Int(guide.extent.width))x\(Int(guide.extent.height))"]
            if let plan = recipe.gradingPlanV10, let json = try? JSONEncoder().encode(plan) {
                info["gradingPlanV10"] = try? JSONSerialization.jsonObject(with: json)
            }
            if let frozen = recipe.frozenCapturePlan, let json = try? JSONEncoder().encode(frozen) {
                info["frozenCapturePlanV10"] = try? JSONSerialization.jsonObject(with: json)
            }
            if let prov = recipe.captureProvenanceV9, let json = try? JSONEncoder().encode(prov) {
                info["captureProvenanceV9"] = try? JSONSerialization.jsonObject(with: json)
            }
            if let v18State = recipe.v18GradingState, let json = try? JSONEncoder().encode(v18State) {
                info["v18GradingState"] = try? JSONSerialization.jsonObject(with: json)
            }
            if let raw = CIRAWFilter(imageURL: source) {
                info["stillDecode"] = ["nativeSize": "\(Int(raw.nativeSize.width))x\(Int(raw.nativeSize.height))",
                                       "asShotCCT": raw.neutralTemperature, "asShotTint": raw.neutralTint,
                                       "baselineExposure": raw.baselineExposure,
                                       "neutralChromaticity": "\(raw.neutralChromaticity)"]
            }
            let frame = capture.frame
            for (name, image) in [("preview-ungraded", frame?.ungraded), ("preview-graded", frame?.graded)] {
                if let image, let d = CGImageDestinationCreateWithURL(staging.appending(path: "\(name).png") as CFURL,
                                                                       "public.png" as CFString, 1, nil) {
                    CGImageDestinationAddImage(d, image, nil)
                    CGImageDestinationFinalize(d)
                }
            }
            try thumbnail.write(to: staging.appending(path: "gallery-thumbnail.jpg"))
            let gallery = Look.apply(recipe, to: guide)
            if let gallery, let data = Look.jpeg(gallery) {
                try data.write(to: staging.appending(path: "graded-guide.jpg"))
            }
            if let frame {
                info["ispBuffer"] = try saveBuffer(frame.buffer, to: staging.appending(path: "isp-planes.bin"))
                if let v9Look = recipe.v9Look {
                    info["previewAdapter"] = "BetterCam Definitive (\(DefinitiveEngine.version)) two-tier color-managed Metal viewfinder (\(v9Look.rawValue))"
                    info["previewEncoding"] = VideoColorEncodingV9.provenance(frame.buffer)
                }
            }
            if let v9Look = recipe.v9Look {
                var v9Info: [String: Any] = [
                    "engine": DefinitiveEngine.version,
                    "engineID": DefinitiveEngine.engineID,
                    "planVersion": DefinitiveEngine.planVersion,
                    "v18SchemaVersion": BetterCamV18Weights.schemaVersion,
                    "compiledDefinitiveBuild": DefinitiveEngine.compiledDefinitiveBuild,
                    "lookID": v9Look.rawValue,
                    "lookName": v9Look.fullName,
                    "isMono": v9Look.isMono,
                    "padTone": recipe.padTone,
                    "padColor": recipe.padColor,
                    "workingColorSpace": "extendedLinearITUR_2020",
                    "workingPixelFormat": "RGBA16Float",
                    "skySegModelAvailable": SkySegmentationEngine.shared.isModelAvailable,
                    "skySegModelLoaded": SkySegmentationEngine.shared.isModelLoaded,
                    "plannerTargetHz": LiveGradingPlanner.defaultTargetHz,
                    "plannerEMAAlpha": LiveGradingPlanner.defaultEMAAlpha,
                    "bcperfLines": BCPERFLogger.snapshotRecentLines(),
                ]
                if let v18State = recipe.v18GradingState, let json = try? JSONEncoder().encode(v18State) {
                    v9Info["v18GradingState"] = try? JSONSerialization.jsonObject(with: json)
                }
                if let tel = DefinitiveGradingEngine.lastRenderTelemetry {
                    v9Info["lutSource"] = tel.lutSource
                    v9Info["tilesRendered"] = tel.tilesRendered
                    v9Info["renderSeconds"] = tel.renderSeconds
                }
                info["v9Pipeline"] = v9Info
            }
            // 3. The finished full-resolution photograph(s), through the production export path:
            //    - Display P3 JPEG (`bettercam-final.jpg`)
            //    - Display P3 10-bit HEIF (`bettercam-final.heic`)
            let start = ProcessInfo.processInfo.systemUptime
            let exportJPG = staging.appending(path: "bettercam-final.jpg")
            let okJPG = Look.writeJPEG(source, recipe: recipe, to: exportJPG)
            let jpgSeconds = ProcessInfo.processInfo.systemUptime - start

            let hStart = ProcessInfo.processInfo.systemUptime
            let exportHEIF = staging.appending(path: "bettercam-final.heic")
            let okHEIF = Look.writeHEIF10(source, recipe: recipe, to: exportHEIF)
            let heifSeconds = ProcessInfo.processInfo.systemUptime - hStart
            var heifMeta: [String: Any] = [:]
            if let hSrc = CGImageSourceCreateWithURL(exportHEIF as CFURL, nil),
               let hProps = CGImageSourceCopyPropertiesAtIndex(hSrc, 0, nil) as? [String: Any] {
                heifMeta = [
                    "ok": okHEIF, "seconds": heifSeconds,
                    "profileName": plain(hProps[kCGImagePropertyProfileName as String]),
                    "depth": plain(hProps[kCGImagePropertyDepth as String]),
                    "width": plain(hProps[kCGImagePropertyPixelWidth as String]),
                    "height": plain(hProps[kCGImagePropertyPixelHeight as String]),
                ]
            }
            let imageSource = CGImageSourceCreateWithURL(exportJPG as CFURL, nil)
            let properties = imageSource.flatMap { CGImageSourceCopyPropertiesAtIndex($0, 0, nil) as? [String: Any] }
            info["stillExport"] = [
                "ok": okJPG, "seconds": jpgSeconds,
                "footprintMB": Look.footprintMB(),
                "profileName": plain(properties?[kCGImagePropertyProfileName as String]),
                "width": plain(properties?[kCGImagePropertyPixelWidth as String]),
                "height": plain(properties?[kCGImagePropertyPixelHeight as String]),
                "heif10": heifMeta,
            ]
            let json = try JSONSerialization.data(withJSONObject: plain(info), options: [.prettyPrinted, .sortedKeys])
            try json.write(to: staging.appending(path: "capture.json"))
            // Atomic promotion: folder becomes visible in Documents/Diagnostics only when 100% complete!
            if fm.fileExists(atPath: folder.path) { try fm.removeItem(at: folder) }
            try fm.moveItem(at: staging, to: folder)
            prune()
            log.notice("diagnostic capture saved atomically \(libraryID, privacy: .public)")
            return true
        } catch {
            try? fm.removeItem(at: staging)
            log.error("diagnostic capture failed: \(error.localizedDescription, privacy: .public)")
            return false
        }
    }

    private static func saveBuffer(_ buffer: CVPixelBuffer, to url: URL) throws -> [String: Any] {
        let flags = CVPixelBufferLockFlags.readOnly
        guard CVPixelBufferLockBaseAddress(buffer, flags) == kCVReturnSuccess else {
            return ["error": "Could not lock captured video buffer"]
        }
        defer { CVPixelBufferUnlockBaseAddress(buffer, flags) }
        let planeCount = CVPixelBufferGetPlaneCount(buffer)
        var planes: [[String: Int]] = []
        var data = Data()
        for plane in 0..<max(1, planeCount) {
            let stride = planeCount == 0 ? CVPixelBufferGetBytesPerRow(buffer) : CVPixelBufferGetBytesPerRowOfPlane(buffer, plane)
            let width = planeCount == 0 ? CVPixelBufferGetWidth(buffer) : CVPixelBufferGetWidthOfPlane(buffer, plane)
            let height = planeCount == 0 ? CVPixelBufferGetHeight(buffer) : CVPixelBufferGetHeightOfPlane(buffer, plane)
            let base = planeCount == 0 ? CVPixelBufferGetBaseAddress(buffer) : CVPixelBufferGetBaseAddressOfPlane(buffer, plane)
            guard let base else { return ["error": "Missing video plane \(plane)"] }
            planes.append(["offset": data.count, "rowBytes": stride, "width": width, "height": height])
            data.append(base.assumingMemoryBound(to: UInt8.self), count: stride * height)
        }
        try data.write(to: url)
        return ["planes": planes, "pixelFormatCode": CVPixelBufferGetPixelFormatType(buffer)]
    }

    private static func prune() {
        let fm = FileManager.default
        guard let all = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.creationDateKey]) else { return }
        // Clean up any abandoned .staging-* directories older than 1 hour so interrupted writes never leak storage.
        let now = Date()
        for item in all where item.lastPathComponent.hasPrefix(".staging-") {
            let created = (try? item.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? .distantPast
            if now.timeIntervalSince(created) > 3600 {
                try? fm.removeItem(at: item)
            }
        }
        let completed = all.filter { !$0.lastPathComponent.hasPrefix(".") }
        let sorted = completed.sorted {
            let a = (try? $0.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? .distantPast
            let b = (try? $1.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? .distantPast
            return a > b
        }
        for old in sorted.dropFirst(limit) { try? fm.removeItem(at: old) }
    }
}
