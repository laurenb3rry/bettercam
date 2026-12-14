import CryptoKit
import Foundation
import Metal
import os

// =============================================================================
// Shared Persistent Metal Compute Pipeline Cache (`MTLBinaryArchive`)
// =============================================================================
// Eliminates runtime GPU backend machine-code shader compilation stalls across
// System A Metering, System B Technical IQ, System C v18 Grading, and Bayer Burst:
//   1. Prefers precompiled `device.makeDefaultLibrary()` whenever all kernels
//      exist in `default.metallib` (zero runtime MSL compilation).
//   2. Falls back to a deterministic per-engine/device/OS/source `MTLBinaryArchive`
//      persisted atomically in `Library/Caches/BetterCamMetalCache/` so warm
//      launches load all compute pipelines in < 5 ms with zero MainThread stalls.
// =============================================================================

enum MetalPipelineCache {
    private static let log = Logger(subsystem: "bettercam", category: "metalcache")
    private static let ioQueue = DispatchQueue(label: "bettercam.metalcache.io", qos: .background)
    private static let cacheDirName = "BetterCamMetalCache"

    private struct SendableBinaryArchive: @unchecked Sendable {
        let archive: MTLBinaryArchive
    }

    static func loadComputePipelines(
        device: MTLDevice,
        engineID: String,
        mslSource: String,
        functionNames: [String]
    ) -> [String: MTLComputePipelineState]? {
        let t0 = ProcessInfo.processInfo.systemUptime
        guard !functionNames.isEmpty else { return [:] }

        // Step 1: Prefer precompiled default.metallib whenever every requested kernel is present.
        if let defaultLib = device.makeDefaultLibrary() {
            var defaultFunctions: [(String, MTLFunction)] = []
            defaultFunctions.reserveCapacity(functionNames.count)
            var allPresent = true
            for name in functionNames {
                if let fn = defaultLib.makeFunction(name: name) {
                    defaultFunctions.append((name, fn))
                } else {
                    allPresent = false
                    break
                }
            }
            if allPresent {
                var pipelines: [String: MTLComputePipelineState] = [:]
                pipelines.reserveCapacity(functionNames.count)
                do {
                    for (name, fn) in defaultFunctions {
                        pipelines[name] = try device.makeComputePipelineState(function: fn)
                    }
                    let ms = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0
                    log.info("\(engineID, privacy: .public) metalcache defaultLib (\(functionNames.count)/\(functionNames.count)) in \(String(format: "%.1f", ms), privacy: .public) ms")
                    return pipelines
                } catch {
                    log.error("\(engineID, privacy: .public) default.metallib pipeline build failed (falling back to archive cache): \(error.localizedDescription, privacy: .public)")
                }
            }
        }

        // Step 2: Persistent MTLBinaryArchive cache in Library/Caches/BetterCamMetalCache/.
        let keyInput = "\(engineID)|\(device.name)|\(ProcessInfo.processInfo.operatingSystemVersionString)|\(mslSource)"
        let digest = SHA256.hash(data: Data(keyInput.utf8))
        let hashHex = digest.prefix(8).map { String(format: "%02x", $0) }.joined()
        let archiveFileName = "\(engineID)-\(hashHex).metallib"

        let fm = FileManager.default
        let cacheDir = fm.urls(for: .cachesDirectory, in: .userDomainMask).first?
            .appending(path: cacheDirName, directoryHint: .isDirectory)
        let archiveURL = cacheDir?.appending(path: archiveFileName)

        var archive: MTLBinaryArchive?
        var loadedFromDisk = false
        if let archiveURL, fm.fileExists(atPath: archiveURL.path) {
            let desc = MTLBinaryArchiveDescriptor()
            desc.url = archiveURL
            do {
                archive = try device.makeBinaryArchive(descriptor: desc)
                loadedFromDisk = true
            } catch {
                log.info("\(engineID, privacy: .public) discarding stale/corrupt archive \(archiveFileName, privacy: .public): \(error.localizedDescription, privacy: .public)")
                try? fm.removeItem(at: archiveURL)
            }
        }
        if archive == nil {
            let emptyDesc = MTLBinaryArchiveDescriptor()
            archive = try? device.makeBinaryArchive(descriptor: emptyDesc)
        }

        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: mslSource, options: nil)
        } catch {
            log.error("\(engineID, privacy: .public) MSL compile failed: \(error.localizedDescription, privacy: .public)")
            return nil
        }

        var pipelines: [String: MTLComputePipelineState] = [:]
        pipelines.reserveCapacity(functionNames.count)
        var hadCacheMiss = false
        var hitCount = 0

        for name in functionNames {
            guard let fn = library.makeFunction(name: name) else {
                log.error("\(engineID, privacy: .public) missing Metal kernel \(name, privacy: .public)")
                return nil
            }
            let desc = MTLComputePipelineDescriptor()
            desc.computeFunction = fn
            if let archive {
                desc.binaryArchives = [archive]
            }

            if loadedFromDisk, archive != nil {
                if let cached = try? device.makeComputePipelineState(
                    descriptor: desc,
                    options: .failOnBinaryArchiveMiss,
                    reflection: nil
                ) {
                    pipelines[name] = cached
                    hitCount += 1
                    continue
                }
            }

            do {
                let pso = try device.makeComputePipelineState(
                    descriptor: desc,
                    options: [],
                    reflection: nil
                )
                pipelines[name] = pso
                hadCacheMiss = true
                if let archive {
                    let addDesc = MTLComputePipelineDescriptor()
                    addDesc.computeFunction = fn
                    try? archive.addComputePipelineFunctions(descriptor: addDesc)
                }
            } catch {
                log.error("\(engineID, privacy: .public) pipeline build failed for \(name, privacy: .public): \(error.localizedDescription, privacy: .public)")
                return nil
            }
        }

        if hadCacheMiss, let archive, let cacheDir, let archiveURL {
            let archiveBox = SendableBinaryArchive(archive: archive)
            let prefix = "\(engineID)-"
            ioQueue.async {
                let bgFM = FileManager.default
                do {
                    try bgFM.createDirectory(at: cacheDir, withIntermediateDirectories: true)
                    if let entries = try? bgFM.contentsOfDirectory(
                        at: cacheDir,
                        includingPropertiesForKeys: nil,
                        options: [.skipsHiddenFiles]
                    ) {
                        for entry in entries {
                            let fname = entry.lastPathComponent
                            if fname.hasPrefix(prefix), fname.hasSuffix(".metallib"), fname != archiveFileName {
                                try? bgFM.removeItem(at: entry)
                            }
                        }
                    }
                    let tmpURL = cacheDir.appending(path: ".\(archiveFileName).\(UUID().uuidString).tmp")
                    do {
                        try archiveBox.archive.serialize(to: tmpURL)
                        if bgFM.fileExists(atPath: archiveURL.path) {
                            _ = try bgFM.replaceItemAt(archiveURL, withItemAt: tmpURL)
                        } else {
                            try bgFM.moveItem(at: tmpURL, to: archiveURL)
                        }
                    } catch {
                        try? bgFM.removeItem(at: tmpURL)
                        log.error("\(engineID, privacy: .public) failed to persist binary archive: \(error.localizedDescription, privacy: .public)")
                    }
                } catch {
                    log.error("\(engineID, privacy: .public) failed to create cache dir: \(error.localizedDescription, privacy: .public)")
                }
            }
        }

        let ms = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0
        let outcome = hadCacheMiss ? "miss" : "hit"
        log.info("\(engineID, privacy: .public) metalcache \(outcome, privacy: .public) (\(hitCount)/\(functionNames.count)) in \(String(format: "%.1f", ms), privacy: .public) ms")
        return pipelines
    }
}
