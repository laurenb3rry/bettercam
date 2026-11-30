import CoreImage
import CoreVideo
import Foundation
import ImageIO
import os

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
    static func save(_ capture: Capture, source: URL, libraryID: String, recipe: Recipe, guide: CIImage, thumbnail: Data) {
        queue.async {
            let folder = directory.appending(path: "\(libraryID)")
            let fm = FileManager.default
            guard let free = (try? URL.documentsDirectory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?
                    .volumeAvailableCapacityForImportantUsage, free / 1_048_576 > minimumFreeMB else {
                return log.error("diagnostic capture skipped: low storage")
            }
            do {
                try fm.createDirectory(at: folder, withIntermediateDirectories: true)
                // Hard link: the original DNG without a second copy.
                try? fm.linkItem(at: source, to: folder.appending(path: "original.\(source.pathExtension)"))
                var info = capture.info
                info["libraryID"] = libraryID
                info["recipe"] = (try? JSONSerialization.jsonObject(with: JSONEncoder().encode(recipe)))
                info["renderer"] = ["description": Look.rendererDescription, "lookVersion": Look.version,
                                    "gradeRevision": Grade.revision, "recipeVersion": Recipe.current, "engine": Recipe.engine]
                info["stillRender"] = ["captureCorrectionEV": recipe.baseExposure, "userEV": recipe.exposure,
                                       "guide": "\(Int(guide.extent.width))x\(Int(guide.extent.height))"]
                if let raw = CIRAWFilter(imageURL: source) {
                    info["stillDecode"] = ["nativeSize": "\(Int(raw.nativeSize.width))x\(Int(raw.nativeSize.height))",
                                           "asShotCCT": raw.neutralTemperature, "asShotTint": raw.neutralTint,
                                           "neutralChromaticity": "\(raw.neutralChromaticity)"]
                }
                let frame = capture.frame
                for (name, image) in [("preview-ungraded", frame?.ungraded), ("preview-graded", frame?.graded)] {
                    if let image, let d = CGImageDestinationCreateWithURL(folder.appending(path: "\(name).png") as CFURL,
                                                                           "public.png" as CFString, 1, nil) {
                        CGImageDestinationAddImage(d, image, nil)
                        CGImageDestinationFinalize(d)
                    }
                }
                try thumbnail.write(to: folder.appending(path: "gallery-thumbnail.jpg"))
                let gallery = Look.apply(recipe, to: guide)
                if let gallery, let data = Look.jpeg(gallery) {
                    try data.write(to: folder.appending(path: "graded-guide.jpg"))
                }
                if let frame {
                    info["ispBuffer"] = try saveBuffer(frame.buffer, to: folder.appending(path: "isp-planes.bin"))
                    let adapted = recipe.v2 == nil ? Look.adaptPreview(frame.preLook) : V2.diagnosticAdaptedVideo(frame.preLook)
                    if let adapted { info["adaptedVideo"] = try saveLinear(adapted, name: "adapted-video", in: folder) }
                }
                if recipe.v2 != nil, let raw = V2.makeDecoder(source, captureBias: recipe.baseExposure) {
                    raw.scaleFactor = Float(min(1, 1000 / max(raw.nativeSize.width, raw.nativeSize.height)))
                    info["rawPlacementEV"] = V2.analyze(source, captureBias: recipe.baseExposure).exposureEV
                    if let decoded = raw.outputImage {
                        info["decodedRaw"] = try saveLinear(decoded, name: "decoded-raw", in: folder)
                    }
                    info["placedRaw"] = try saveLinear(Look.fit(guide, 1000), name: "placed-raw", in: folder)
                }
                // The finished full-resolution photograph, through the production export path.
                let start = ProcessInfo.processInfo.systemUptime
                let export = folder.appending(path: "still.jpg")
                let ok = Look.writeJPEG(source, recipe: recipe, to: export)
                let imageSource = CGImageSourceCreateWithURL(export as CFURL, nil)
                let properties = imageSource.flatMap { CGImageSourceCopyPropertiesAtIndex($0, 0, nil) as? [String: Any] }
                info["stillExport"] = ["ok": ok, "seconds": ProcessInfo.processInfo.systemUptime - start,
                                       "footprintMB": Look.footprintMB(),
                                       "profileName": plain(properties?[kCGImagePropertyProfileName as String]),
                                       "width": plain(properties?[kCGImagePropertyPixelWidth as String]),
                                       "height": plain(properties?[kCGImagePropertyPixelHeight as String])]
                let json = try JSONSerialization.data(withJSONObject: plain(info), options: [.prettyPrinted, .sortedKeys])
                try json.write(to: folder.appending(path: "capture.json"))
                prune()
                log.notice("diagnostic capture saved \(libraryID, privacy: .public)")
            } catch {
                log.error("diagnostic capture failed: \(error.localizedDescription, privacy: .public)")
            }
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

    private static func saveLinear(_ image: CIImage, name: String, in folder: URL) throws -> [String: Any] {
        let bounds = image.extent.integral
        let width = Int(bounds.width), height = Int(bounds.height)
        var bytes = Data(count: width * height * 16)
        bytes.withUnsafeMutableBytes {
            Look.context.render(image, toBitmap: $0.baseAddress!, rowBytes: width * 16, bounds: bounds,
                                format: .RGBAf, colorSpace: Look.workingSpace)
        }
        try bytes.write(to: folder.appending(path: name + ".rgba32f"))
        return ["width": width, "height": height, "rowBytes": width * 16,
                "format": "little-endian RGBA float32, extended linear sRGB"]
    }

    private static func prune() {
        let fm = FileManager.default
        guard let all = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.creationDateKey]) else { return }
        let sorted = all.sorted {
            let a = (try? $0.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? .distantPast
            let b = (try? $1.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? .distantPast
            return a > b
        }
        for old in sorted.dropFirst(limit) { try? fm.removeItem(at: old) }
    }
}
