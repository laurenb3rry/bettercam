import AVFoundation
import CoreImage
import Metal
import os

/// GPU-accelerated live-graded V2 video recorder (HEVC Display P3 `.mov` + synchronized AAC audio).
/// Consumes the exact same graded `CIImage` frames rendered by the V2 Look engine for the live viewfinder,
/// writing directly into Metal-backed pixel buffers with zero CPU readback.
final class VideoRecorder {
    struct Result {
        let url: URL
        let duration: Double
        let posterData: Data?
        let width: Int
        let height: Int
    }

    private static let log = Logger(subsystem: "bettercam", category: "video")
    private let queue = DispatchQueue(label: "bettercam.video.writer", qos: .userInitiated)
    private let inFlightVideo = DispatchSemaphore(value: 2)
    private let ciContext: CIContext

    private var writer: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var audioInput: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var outputURL: URL?
    private var startPTS: CMTime?
    private var lastPTS: CMTime?
    private var targetSize: CGSize = CGSize(width: 1080, height: 1440)
    private var orientation: OrientationMonitor.DeviceOrientation = .portrait
    private var posterData: Data?
    private var recording = false
    private var hasAudio = false

    init() {
        if let dev = MTLCreateSystemDefaultDevice() {
            ciContext = CIContext(mtlDevice: dev, options: [
                .workingColorSpace: Look.workingSpace,
                .cacheIntermediates: false,
            ])
        } else {
            ciContext = Look.previewContext
        }
    }

    var isRecording: Bool { queue.sync { recording } }

    func start(orientation: OrientationMonitor.DeviceOrientation, includeAudio: Bool) throws {
        try queue.sync {
            guard !recording else { return }
            let url = FileManager.default.temporaryDirectory
                .appending(path: "bettercam-rec-\(UUID().uuidString).mov")
            try? FileManager.default.removeItem(at: url)

            let size = orientation.isLandscape ? CGSize(width: 1440, height: 1080) : CGSize(width: 1080, height: 1440)
            let w = Int(size.width), h = Int(size.height)

            let assetWriter = try AVAssetWriter(outputURL: url, fileType: .mov)
            let videoSettings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.hevc,
                AVVideoWidthKey: w,
                AVVideoHeightKey: h,
                AVVideoCompressionPropertiesKey: [
                    AVVideoAverageBitRateKey: 18_000_000,
                    AVVideoExpectedSourceFrameRateKey: 30,
                ],
                AVVideoColorPropertiesKey: [
                    AVVideoColorPrimariesKey: AVVideoColorPrimaries_P3_D65,
                    AVVideoTransferFunctionKey: AVVideoTransferFunction_IEC_sRGB,
                    AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2,
                ],
            ]
            let vIn = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
            vIn.expectsMediaDataInRealTime = true

            let pbAttrs: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: w,
                kCVPixelBufferHeightKey as String: h,
                kCVPixelBufferMetalCompatibilityKey as String: true,
                kCVPixelBufferIOSurfacePropertiesKey as String: [:],
            ]
            let pxAdaptor = AVAssetWriterInputPixelBufferAdaptor(
                assetWriterInput: vIn,
                sourcePixelBufferAttributes: pbAttrs
            )
            guard assetWriter.canAdd(vIn) else {
                throw NSError(domain: "VideoRecorder", code: 1, userInfo: [NSLocalizedDescriptionKey: "Cannot add video input"])
            }
            assetWriter.add(vIn)

            var aIn: AVAssetWriterInput?
            if includeAudio {
                let audioSettings: [String: Any] = [
                    AVFormatIDKey: kAudioFormatMPEG4AAC,
                    AVNumberOfChannelsKey: 1,
                    AVSampleRateKey: 48_000,
                    AVEncoderBitRateKey: 128_000,
                ]
                let input = AVAssetWriterInput(mediaType: .audio, outputSettings: audioSettings)
                input.expectsMediaDataInRealTime = true
                if assetWriter.canAdd(input) {
                    assetWriter.add(input)
                    aIn = input
                }
            }

            guard assetWriter.startWriting() else {
                throw assetWriter.error ?? NSError(domain: "VideoRecorder", code: 2, userInfo: [NSLocalizedDescriptionKey: "Could not start video writer"])
            }

            self.writer = assetWriter
            self.videoInput = vIn
            self.audioInput = aIn
            self.adaptor = pxAdaptor
            self.outputURL = url
            self.startPTS = nil
            self.lastPTS = nil
            self.targetSize = size
            self.orientation = orientation
            self.posterData = nil
            self.hasAudio = aIn != nil
            self.recording = true
            Self.log.info("video recording started \(w)x\(h) audio=\(self.hasAudio)")
        }
    }

    /// Append a live-graded V2 `CIImage` frame (in upright portrait viewfinder coordinates).
    /// Non-blocking bounded semaphore guarantees the live camera CVPixelBuffer pool can never stall or freeze.
    func appendVideo(image: CIImage, pts: CMTime) {
        guard inFlightVideo.wait(timeout: .now()) == .success else { return }
        let sem = inFlightVideo
        queue.async { [weak self] in
            defer { sem.signal() }
            guard let self else { return }
            guard self.recording,
                  let writer = self.writer, writer.status == .writing,
                  let vIn = self.videoInput, vIn.isReadyForMoreMediaData,
                  let adaptor = self.adaptor, let pool = adaptor.pixelBufferPool else { return }

            if self.startPTS == nil {
                writer.startSession(atSourceTime: pts)
                self.startPTS = pts
            }
            if let last = self.lastPTS, pts <= last { return }

            var oriented = image
            switch self.orientation {
            case .landscapeLeft:
                oriented = image.oriented(.left)
            case .landscapeRight:
                oriented = image.oriented(.right)
            case .portraitUpsideDown:
                oriented = image.oriented(.down)
            case .portrait:
                break
            }
            oriented = oriented.transformed(by: CGAffineTransform(translationX: -oriented.extent.minX, y: -oriented.extent.minY))

            let w = self.targetSize.width, h = self.targetSize.height
            let scale = max(w / max(oriented.extent.width, 1), h / max(oriented.extent.height, 1))
            let sw = oriented.extent.width * scale, sh = oriented.extent.height * scale
            let tx = (w - sw) * 0.5, ty = (h - sh) * 0.5
            let fitted = oriented.transformed(by: CGAffineTransform(a: scale, b: 0, c: 0, d: scale, tx: tx, ty: ty))
                .cropped(to: CGRect(x: 0, y: 0, width: w, height: h))

            var pbOut: CVPixelBuffer?
            guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pbOut) == kCVReturnSuccess, let pb = pbOut else { return }

            // Attach Display P3 (sRGB IEC 61966-2-1 transfer, matching Look.outputSpace & AVVideoTransferFunction_IEC_sRGB)
            // directly to the 32BGRA pixel buffer (no YCbCr matrix on an RGB buffer!).
            CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_P3_D65, .shouldPropagate)
            CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_sRGB, .shouldPropagate)

            self.ciContext.render(fitted, to: pb, bounds: CGRect(x: 0, y: 0, width: w, height: h), colorSpace: Look.outputSpace)
            if adaptor.append(pb, withPresentationTime: pts) {
                self.lastPTS = pts
                if self.posterData == nil {
                    let small = Look.fit(fitted, 600)
                    self.posterData = self.ciContext.jpegRepresentation(
                        of: small,
                        colorSpace: Look.outputSpace,
                        options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.88]
                    )
                }
            }
        }
    }

    func appendAudio(_ sampleBuffer: CMSampleBuffer) {
        queue.async { [weak self] in
            guard let self, self.recording, self.hasAudio,
                  let start = self.startPTS,
                  let writer = self.writer, writer.status == .writing,
                  let aIn = self.audioInput, aIn.isReadyForMoreMediaData else { return }
            let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
            guard pts >= start else { return }
            aIn.append(sampleBuffer)
        }
    }

    func stop(completion: @escaping (Result?) -> Void) {
        queue.async { [weak self] in
            guard let self, self.recording, let writer = self.writer, let url = self.outputURL else {
                DispatchQueue.main.async { completion(nil) }
                return
            }
            self.recording = false
            let duration: Double
            if let s = self.startPTS, let e = self.lastPTS, e > s {
                duration = (e - s).seconds
            } else {
                duration = 0
            }
            let poster = self.posterData
            let w = Int(self.targetSize.width), h = Int(self.targetSize.height)

            self.videoInput?.markAsFinished()
            self.audioInput?.markAsFinished()
            writer.finishWriting {
                let ok = writer.status == .completed && duration > 0.1
                if !ok {
                    Self.log.error("video finish failed status=\(writer.status.rawValue) err=\(writer.error?.localizedDescription ?? "none", privacy: .public)")
                    try? FileManager.default.removeItem(at: url)
                } else {
                    Self.log.info("video saved \(w)x\(h) duration=\(duration, format: .fixed(precision: 2))s")
                }
                self.writer = nil
                self.videoInput = nil
                self.audioInput = nil
                self.adaptor = nil
                self.outputURL = nil
                let result = ok ? Result(url: url, duration: duration, posterData: poster, width: w, height: h) : nil
                DispatchQueue.main.async { completion(result) }
            }
        }
    }
}
