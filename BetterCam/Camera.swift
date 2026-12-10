import AVFoundation
import CoreImage
import CoreMotion
import Metal
import os
import SwiftUI

/// ProRAW by default, with Bayer and HEIC paths according to device capability.
/// The live viewfinder renders zero-copy on Metal (`MTKView`) directly from the V2 Look engine,
/// eliminating GPU-to-CPU readback so live preview stays 60fps and rapid multi-shot bursts stay lag-free.
final class Camera: NSObject, ObservableObject, AVCapturePhotoCaptureDelegate, AVCaptureVideoDataOutputSampleBufferDelegate, AVCaptureAudioDataOutputSampleBufferDelegate, AVCapturePhotoOutputReadinessCoordinatorDelegate {
    /// A 35mm-equivalent photographic focal-length stop (e.g. 28mm, 35mm, 50mm, 100mm).
    struct Stop: Identifiable, Equatable {
        let id: String
        let label: String
        let focalMM: Double
        let device: AVCaptureDevice
        let crop: Double
        var isFront: Bool { device.position == .front }
        static func == (a: Stop, b: Stop) -> Bool { a.id == b.id }
    }

    /// `exposure`: the viewfinder's exposure offset at the press (render-only, becomes the recipe's Exposure slider).
    /// `preview`: crisp 720px snapshot captured once at shutter press for instant corner pill & frame-0 gallery preview.
    struct Shot {
        let ext: String; let crop: Double; let filter: String; let exposure: Double
        let captureID: Int64
        let delivered: TimeInterval
        let preview: CGImage?
        var vfAnchor: [Double]? = nil
        var focusPoint: [Double]? = nil
        var sportMotion: SportEngine.MotionContext? = nil
        var diagnostic: Diagnostics.Capture? = nil
        var companionData: Data? = nil
        var companionExt: String? = nil
        var companionDimensions: String? = nil
        var captureSnapshot: CaptureQualityController.CaptureSnapshot? = nil
        var printCapture: PhotographicPrint.CaptureProvenance? = nil
        var frozenCapturePlan: FrozenCapturePlanV10? = nil
        var captureProvenanceV9: CaptureProvenanceV9? = nil
        /// Normalized `R16Float` Metal depth texture (`0.0 = near`, `1.0 = far`), upright-oriented to match the still.
        /// Populated from crash-safe `AVDepthData` when supported (non-burst, non-48MP); `nil` during `bayerBurst` or 48MP.
        var depthTexture: MTLTexture? = nil
        var padTone: Float = 0
        var padColor: Float = 0
    }

    /// One viewfinder frame sample delivered to `PreviewView.LayerView`.
    /// When `v9Look != nil && pixelBuffer != nil`, `PreviewView` executes System C's two-tier async Metal
    /// viewfinder shader directly into `CAMetalDrawable.texture` with ZERO `waitUntilCompleted()`.
    struct PreviewSample {
        let image: CIImage?
        let pixelBuffer: CVPixelBuffer?
        let v5Look: PhotoEngineV5.LookID?
        let v6Look: PhotoEngineV6.LookID?
        let v9Look: DefinitiveLookID?
        let v9PTS: Double
        let v9EV100: Float
        let v5Crop: Double
        let v5EV: Double
        let v9CaptureBiasEV: Double
        let padTone: Float
        let padColor: Float
        let generation: Int

        init(image: CIImage, generation: Int) {
            self.image = image
            self.pixelBuffer = nil
            self.v5Look = nil
            self.v6Look = nil
            self.v9Look = nil
            self.v9PTS = 0
            self.v9EV100 = 8.0
            self.v5Crop = 1.0
            self.v5EV = 0.0
            self.v9CaptureBiasEV = 0.0
            self.padTone = 0.0
            self.padColor = 0.0
            self.generation = generation
        }

        init(v5PixelBuffer: CVPixelBuffer, look: PhotoEngineV5.LookID, crop: Double, exposureEV: Double, generation: Int) {
            self.image = nil
            self.pixelBuffer = v5PixelBuffer
            self.v5Look = look
            self.v6Look = nil
            self.v9Look = nil
            self.v9PTS = 0
            self.v9EV100 = 8.0
            self.v5Crop = crop
            self.v5EV = exposureEV
            self.v9CaptureBiasEV = 0.0
            self.padTone = 0.0
            self.padColor = 0.0
            self.generation = generation
        }

        init(v6PixelBuffer: CVPixelBuffer, look: PhotoEngineV6.LookID, crop: Double, exposureEV: Double, generation: Int) {
            self.image = nil
            self.pixelBuffer = v6PixelBuffer
            self.v5Look = nil
            self.v6Look = look
            self.v9Look = nil
            self.v9PTS = 0
            self.v9EV100 = 8.0
            self.v5Crop = crop
            self.v5EV = exposureEV
            self.v9CaptureBiasEV = 0.0
            self.padTone = 0.0
            self.padColor = 0.0
            self.generation = generation
        }

        init(v9PixelBuffer: CVPixelBuffer, pts: Double, look: DefinitiveLookID, crop: Double, exposureEV: Double, captureBiasEV: Double = 0.0, physicalEV100: Float, padTone: Float = 0.0, padColor: Float = 0.0, generation: Int) {
            self.image = nil
            self.pixelBuffer = v9PixelBuffer
            self.v5Look = nil
            self.v6Look = nil
            self.v9Look = look
            self.v9PTS = pts
            self.v9EV100 = physicalEV100
            self.v5Crop = crop
            self.v5EV = exposureEV
            self.v9CaptureBiasEV = captureBiasEV
            self.padTone = padTone
            self.padColor = padColor
            self.generation = generation
        }
    }

    enum Mode: String, CaseIterable, Identifiable {
        case proRAW12 = "ProRAW 12MP", proRAW48 = "ProRAW 48MP", pureRAW = "Pure RAW (Burst)"
        var id: String { rawValue }
        var proRAW: Bool { self == .proRAW12 || self == .proRAW48 }
        var bayerBurst: Bool { self == .pureRAW }
        static let standard = Mode.proRAW12
    }

    /// Default 35mm-equivalent focal length: 35mm eliminates iPhone's 24mm wide-angle distortion.
    static let defaultFocalMM: Double = 35.0
    static let wideNativeFocalMM: Double = 24.0

    let session = AVCaptureSession()
    @Published private(set) var stops: [Stop] = []          // 4 pro focal-length presets (e.g. 28, 35, 50, 100)
    @Published private(set) var front: Stop?
    @Published private(set) var current: Stop?
    @Published private(set) var selected: Stop?
    @Published private(set) var focalMM: Double = DefinitiveEngine.isActive ? NativeZoomMapper.defaultFocalMM : Camera.defaultFocalMM
    @Published private(set) var activeLensTag: String = "MAIN"
    @Published private(set) var isDigitalCropZone: Bool = false
    @Published private(set) var minFocalMM: Double = 14.0
    @Published private(set) var maxFocalMM: Double = 200.0
    @Published private(set) var teleFocalMM: Double = 100.0
    @Published private(set) var isFrontActive = false
    @Published private(set) var busy = true
    @Published private(set) var flashAvailable = false
    @Published private(set) var format = ""
    @Published private(set) var shutterCount = 0
    @Published private(set) var isRecording = false
    @Published private(set) var recordingDuration: TimeInterval = 0
    @Published private(set) var sportMode = false
    @Published private(set) var sportCapturing = false
    /// Phase 1 continuous ambient trail window (360° shutter, smooth unbroken light ribbons).
    static let sportTrailDuration: TimeInterval = 0.40
    /// Total Sport shutter ring duration (0.40s trail window + ~0.14s fast-shutter AE settle & rear-curtain freeze).
    static let sportExposureDuration: TimeInterval = 0.54
    private static let sportFreezeBurstCount = 3
    private static let sportFreezeBurstSpacing: TimeInterval = 0.045
    @Published private(set) var permissionDenied = false
    @Published var error: String?
    var onCapture: ((Shot, Data) async -> Void)?
    var onVideoCapture: ((VideoRecorder.Result, String) async -> Void)?
    /// Lazy filtered CIImage frames delivered straight to the zero-copy Metal viewfinder.
    var onFrame: ((PreviewSample) -> Void)?

    var filter: String {
        get { lock.withLock { _filter } }
        set {
            let resolved = DefinitiveEngine.isActive ? Filter.migrated(newValue) : newValue
            let (changedNight, nextV9Look): (Bool, DefinitiveLookID?) = lock.withLock {
                let prevFilter = _filter
                let prevNight = (PhotoEngineV6.LookID(rawValue: prevFilter)?.isNightLook) ?? (PhotoEngineV5.LookID.resolve(prevFilter, strict: false)?.isNightLook ?? false)
                _filter = resolved
                let nextNight = (PhotoEngineV6.LookID(rawValue: resolved)?.isNightLook) ?? (PhotoEngineV5.LookID.resolve(resolved, strict: false)?.isNightLook ?? false)
                let v9Switched: DefinitiveLookID?
                if DefinitiveEngine.isActive, prevFilter != resolved, let nextV9 = DefinitiveLookID.resolve(resolved) {
                    v9Switched = nextV9
                } else {
                    v9Switched = nil
                }
                return (prevNight != nextNight, v9Switched)
            }
            if let nextV9Look {
                DefinitiveGradingEngine.notifyLookChange(to: nextV9Look)
            }
            if changedNight && PhotoEngineV5.isFinalMode {
                queue.async { [weak self] in
                    guard let self, let dev = self.input?.device else { return }
                    let focal = self.lock.withLock { self.lockedFrontActive ? 24.0 : self.lockedFocalMM }
                    self.applyV5ShutterPolicy(on: dev, focalMM: focal, force: true)
                }
            }
        }
    }

    private var currentLookIsNight: Bool {
        let f = lock.withLock { _filter }
        return (PhotoEngineV6.LookID(rawValue: f)?.isNightLook) ?? (PhotoEngineV5.LookID.resolve(f, strict: false)?.isNightLook ?? false)
    }
    var exposure: Double {
        get { lock.withLock { _exposure } }
        set { lock.withLock { _exposure = newValue } }
    }
    var padTone: Float {
        get { lock.withLock { _padTone } }
        set {
            let clamped = min(max(newValue, -1.0), 1.0)
            lock.withLock { _padTone = clamped }
        }
    }
    var padColor: Float {
        get { lock.withLock { _padColor } }
        set {
            let clamped = min(max(newValue, -1.0), 1.0)
            lock.withLock { _padColor = clamped }
        }
    }
    var paused: Bool {
        get { lock.withLock { _paused } }
        set { lock.withLock { _paused = newValue } }
    }
    var mode: Mode {
        get { lock.withLock { _mode } }
        set {
            queue.async {
                self.lock.withLock { self._mode = newValue }
                guard let stop = self.active else { return }
                self.use(stop, formatChanged: true)
            }
        }
    }

    private let output = AVCapturePhotoOutput()
    private let queue = DispatchQueue(label: "camera", qos: .userInitiated)
    private lazy var readiness = AVCapturePhotoOutputReadinessCoordinator(photoOutput: output)
    private var writing: Set<Int64> = []
    private var sensorTimes: [Int64: TimeInterval] = [:]
    private var previewDrops = 0
    private var previewReport = ProcessInfo.processInfo.systemUptime
    private var previewPending = false
    /// On-demand shutter snapshot request (NEVER retains a live CVPixelBuffer during 60fps preview!).
    private var pendingSnapRequest: (id: Int64, orientation: OrientationMonitor.DeviceOrientation)?
    /// Latest 3-Double Rec.2020 radiometric anchor from the live viewfinder (48px, <0.5ms, zero buffer pinning).
    private var lastVFAnchor: (rgb: [Double], time: TimeInterval, generation: Int)?
    /// Latest tap in portrait viewfinder coordinates, normalized from the top left.
    private var lastFocusTap: (point: CGPoint, time: TimeInterval, generation: Int)?
    private var vfAnchorBusy = false
    private var shutterPreviews: [Int64: CGImage] = [:]
    private var printCaptures: [Int64: PhotographicPrint.CaptureProvenance] = [:]
    private static let snapContext = CIContext(options: [
        .workingColorSpace: Look.workingSpace,
        .cacheIntermediates: false,
        .priorityRequestLow: true,
    ])
    private static var cachedFreeSpace: (mb: Int, time: TimeInterval)?
    private static let freeSpaceLock = NSLock()
    private var diagnosticFrame: Diagnostics.Frame?
    private var diagnosticFrames: [Int64: Diagnostics.Frame] = [:]
    private var selection = 0
    private var wideDevice: AVCaptureDevice?
    private var ultraWideDevice: AVCaptureDevice?
    private var teleDevice: AVCaptureDevice?
    private var ultraWideFocalMM: Double = 14.0
    private var teleActualFocalMM: Double = 100.0
    private var virtualRear: AVCaptureDevice?
    private var virtualWideFactor: CGFloat = 2.0
    private var virtualTeleFactor: CGFloat?
    private var usesVirtualRear = false
    private var zoomStarted: TimeInterval?
    #if DEBUG
    private var saveReferenceFrame = ProcessInfo.processInfo.arguments.contains("-color-reference-frame")
    #endif
    private let video = AVCaptureVideoDataOutput()
    private let videoQueue = DispatchQueue(label: "camera.video", qos: .userInteractive)
    private let audioOutput = AVCaptureAudioDataOutput()
    private let audioQueue = DispatchQueue(label: "camera.audio", qos: .userInitiated)
    private let recorder = VideoRecorder()
    private var audioAttached = false
    private var recordingTimer: Timer?
    private var recordingStartedAt: TimeInterval = 0
    private let analysisQueue = DispatchQueue(label: "camera.analysis", qos: .utility)
    private let previewSnapQueue = DispatchQueue(label: "camera.shutterSnap", qos: .userInitiated)
    private let sportBufferQueue = DispatchQueue(label: "camera.sportBuffer", qos: .utility)
    private let sportMotionManager = CMMotionManager()
    private let sportGyroQueue: OperationQueue = {
        let q = OperationQueue()
        q.name = "camera.sportGyro"
        q.maxConcurrentOperationCount = 1
        return q
    }()
    private let lock = NSLock()
    // lock-protected
    private var _filter = Filter.all[0].id
    private var _exposure = 0.0
    private var _padTone: Float = 0.0
    private var _padColor: Float = 0.0
    private var _paused = false
    private var _crop = 1.0
    private var _activeLensNativeMM = Camera.wideNativeFocalMM
    private var lockedFrontActive = false
    private var lockedActiveDevice: AVCaptureDevice?
    private var liveGyroMag: Double = 0.0
    private var v5MotionStarted = false
    private var lastAppliedV5ShutterCap: Double = -1.0
    private var v5DiagSnapBusy = false
    private var _lastZoomActivity: TimeInterval = 0
    private var _usesVirtualRear = false
    private var _mode = Mode.standard
    private var _bias: Float = 0
    private var _analyzeExposure = false
    private var sportActive = false
    private var sportExposureOpen = false
    private var sportExposureFrames: [CGImage] = []
    private var sportExposureGyroSum = (x: 0.0, y: 0.0, z: 0.0)
    private var sportExposureGyroCount = 0
    private var sportBufferBusy = false
    private var sportGyroRate = (x: 0.0, y: 0.0, z: 0.0)
    private var sportFreezePending = false
    private var nextSportGroupID: Int64 = 1
    private var sportHeroGroups: [Int64: SportHeroGroup] = [:]
    private let qualityController = CaptureQualityController()
    private let captureEngineV9 = DefinitiveCaptureEngine()
    private var v9PreviewTier: Int = 2
    private struct V9PendingCaptureMeta {
        let plan: CaptureExecutionPlan
        let world: CaptureWorldState
        let afWaitMs: Double
        let afSettledAtShutter: Bool
    }
    private var v9PendingMeta: [Int64: V9PendingCaptureMeta] = [:]
    private var pairedBuffers: [Int64: PairedCaptureBuffer] = [:]
    private var bayerBurstGroups: [Int64: BayerBurstGroup] = [:]
    private var pulsedShutters: Set<Int64> = []
    private static let sportCaptureContext = CIContext(options: [
        .workingColorSpace: Look.workingSpace,
        .cacheIntermediates: false,
        .priorityRequestLow: true,
    ])
    private var recordingActive = false
    private var lockedFocalMM = DefinitiveEngine.isActive ? NativeZoomMapper.defaultFocalMM : Camera.defaultFocalMM
    private var pendingFocalMM: Double?
    private var pendingFocalImmediate = false
    private var focalDrainScheduled = false
    private var generation = 0
    private var pending: [Int64: Pending] = [:]
    // camera queue
    private var input: AVCaptureDeviceInput?
    private var active: Stop?
    private var lensSwitchWorkItem: DispatchWorkItem?
    private var dims12: CMVideoDimensions?
    private var dims48: CMVideoDimensions?
    private var proRAWActive = false
    private var biasVote = 0, biasStreak = 0
    // video queue
    private var frameCount = 0
    private var analyzing = false
    /// Allow rapid multi-shot bursts (up to 6 overlapping captures in flight without shutter stalls).
    private static let maxInFlight = 6

    private struct SportHeroGroup {
        let expectedCount: Int
        var finishedCount: Int = 0
        var reportedIDs: Set<Int64> = []
        var candidates: [Data] = []
        var firstShot: Shot?
        var motion: SportEngine.MotionContext
    }

    private struct BayerBurstGroup {
        let expectedCount: Int
        var receivedCount: Int = 0
        var frames: [BayerBurstEngine.RawFrame] = []
        var firstShot: Shot?
    }

    private struct PairedCaptureBuffer {
        var rawData: Data?
        var rawDims: CMVideoDimensions?
        var rawExif: [String: Any]?
        var rawDNG: [String: Any]?
        var rawOrientation: Any?
        var rawIsProRAW: Bool = false
        var rawPhotoPTS: Double = 0
        var rawFormatFourCC: String = "?"
        var rawDelivered: TimeInterval = 0
        var rawCallback: TimeInterval = 0
        var rawFlashEnabled: Bool = false
        var rawReceived: Bool = false

        var companionData: Data?
        var companionExt: String?
        var companionDims: CMVideoDimensions?
        var companionReceived: Bool = false

        var preview: CGImage?
        var frame: Diagnostics.Frame?
        var printCapture: PhotographicPrint.CaptureProvenance?
        var depthTexture: MTLTexture? = nil
        var deliveredToLibrary: Bool = false
    }

    private struct Pending {
        let crop: Double, filter: String, exposure: Double, padTone: Float, padColor: Float, mode: Mode, proRAW: Bool, size48: Bool, label: String
        let orientation: OrientationMonitor.DeviceOrientation
        let isSport: Bool
        let sportGroupID: Int64?
        let isSportGroupPrimary: Bool
        let bayerBurstCount: Int
        let expectsPairedCompanion: Bool
        let vfAnchor: [Double]?
        let focusPoint: [Double]?
        let pressed: TimeInterval; let requested: TimeInterval
        let request: String
        let generation: Int
        var device: [String: Any] = [:]
        var captureSnapshot: CaptureQualityController.CaptureSnapshot? = nil
    }

    func isCurrent(_ sample: PreviewSample) -> Bool {
        lock.withLock { sample.generation == generation }
    }

    func finishDisplay() {
        lock.withLock { previewPending = false }
    }

    func start(preferred: String, mode: Mode) {
        lock.withLock { _mode = mode }
        readiness.delegate = self
        DispatchQueue.global(qos: .utility).async { Self.log.notice("\(Look.rendererDescription, privacy: .public)") }
        observeSession()
        AVCaptureDevice.requestAccess(for: .video) { ok in
            guard ok else {
                DispatchQueue.main.async { self.permissionDenied = true }
                return self.fail("Camera access is off. Turn it on in Settings › bettercam.")
            }
            self.queue.async { self.configure(preferred) }
        }
    }

    func resume() {
        queue.async { if self.input != nil, !self.session.isRunning { self.session.startRunning() } }
    }

    /// Select one of the 4 pro focal-length preset buttons (or front camera).
    func select(_ stop: Stop) {
        selected = stop
        if !stop.isFront {
            focalMM = stop.focalMM
            activeLensTag = Self.lensTag(forFocalMM: stop.focalMM, teleMM: teleFocalMM)
        } else {
            activeLensTag = "FRONT"
        }
        let tap = ProcessInfo.processInfo.systemUptime
        let request = lock.withLock {
            selection += 1
            if !stop.isFront { lockedFocalMM = stop.focalMM }
            return selection
        }
        queue.async {
            guard self.lock.withLock({ self.selection == request }) else { return }
            self.use(stop, request: request, tap: tap)
        }
    }

    /// Commits any debounced hardware lens handoff immediately when the user lifts their finger from the ruler or pinch.
    func finishFocalDrag() {
        queue.async {
            self.commitPendingLensSwitchIfNeeded()
        }
    }

    static func lensTag(forFocalMM mm: Double, teleMM: Double) -> String {
        if mm < wideNativeFocalMM - 0.15 { return "UW" }
        if mm >= teleMM - 0.5 { return "TELE" }
        if mm >= wideNativeFocalMM * 1.98 { return "2×" }
        return "MAIN"
    }

    /// Continuous smooth radial dial / pinch focal length control (e.g. 13mm -> 200mm).
    /// Direct 120Hz hardware virtual-camera zoom during continuous scroll/pinch; smooth glide on preset taps.
    func setFocal(_ requestedMM: Double, immediate: Bool = false) {
        guard !isFrontActive else { return }
        let clamped = min(max(requestedMM, minFocalMM), maxFocalMM)
        if !immediate && abs(focalMM - clamped) < 0.015 { return }
        focalMM = clamped
        let tag = Self.lensTag(forFocalMM: clamped, teleMM: teleFocalMM)
        if activeLensTag != tag { activeLensTag = tag }
        let matchedPreset = stops.first { abs($0.focalMM - clamped) < 0.6 }
        if selected != matchedPreset { selected = matchedPreset }

        let now = ProcessInfo.processInfo.systemUptime
        let shouldSchedule: Bool = lock.withLock {
            lockedFocalMM = clamped
            pendingFocalMM = clamped
            pendingFocalImmediate = immediate
            _lastZoomActivity = now
            if !_usesVirtualRear {
                // Instant 0ms GPU preview zoom update on the active physical lens — zero stutter while scrubbing!
                _crop = max(1.0, clamped / max(_activeLensNativeMM, 1.0))
            }
            if focalDrainScheduled { return false }
            focalDrainScheduled = true
            return true
        }
        guard shouldSchedule else { return }

        queue.async {
            while true {
                let next: (mm: Double, immediate: Bool)? = self.lock.withLock {
                    if let mm = self.pendingFocalMM {
                        let imm = self.pendingFocalImmediate
                        self.pendingFocalMM = nil
                        self.pendingFocalImmediate = false
                        return (mm, imm)
                    }
                    self.focalDrainScheduled = false
                    return nil
                }
                guard let (mm, isImmediate) = next else { break }
                guard let active = self.active, !active.isFront else { continue }
                if self.usesVirtualRear, let device = self.virtualRear {
                    let physTarget = self.makePhysicalStop(forFocalMM: mm)
                    if isImmediate && !self.wantsVirtualRear(for: physTarget) {
                        self.use(physTarget)
                        continue
                    }
                    let targetFactor = self.virtualZoomFactor(forFocalMM: mm)
                    if (try? device.lockForConfiguration()) != nil {
                        if isImmediate && abs(device.videoZoomFactor - targetFactor) > 0.02 {
                            // Smooth cinema glide instead of jarring fast snap
                            device.ramp(toVideoZoomFactor: targetFactor, withRate: 4.5)
                        } else {
                            if device.isRampingVideoZoom { device.cancelVideoZoomRamp() }
                            device.videoZoomFactor = targetFactor
                        }
                        device.unlockForConfiguration()
                    }
                    let updated = self.makeVirtualStop(focalMM: mm, device: active.device)
                    self.active = updated
                    self.lock.withLock { self._crop = 1.0 }
                    let preset = self.stops.first { abs($0.focalMM - mm) < 0.6 }
                    DispatchQueue.main.async {
                        if self.current != preset { self.current = preset }
                    }
                } else {
                    let target = self.makePhysicalStop(forFocalMM: mm)
                    let needsDeviceSwitch = (target.device != active.device) || self.wantsVirtualRear(for: target)
                    if !needsDeviceSwitch {
                        // Staying on the same physical camera: cancel any pending switch, zero session teardown!
                        self.lensSwitchWorkItem?.cancel()
                        self.lensSwitchWorkItem = nil
                        self.active = target
                        self.lock.withLock { self._crop = target.crop }
                        let preset = self.stops.first { abs($0.focalMM - mm) < 0.6 }
                        DispatchQueue.main.async {
                            if self.current != preset { self.current = preset }
                        }
                    } else {
                        // Never tear down AVCaptureSession mid-drag! Defer physical/virtual switch until drag settles
                        // (or execute immediately on explicit preset tap).
                        if isImmediate {
                            self.lensSwitchWorkItem?.cancel()
                            self.lensSwitchWorkItem = nil
                            self.use(target)
                        } else {
                            self.lensSwitchWorkItem?.cancel()
                            let work = DispatchWorkItem { [weak self] in
                                self?.commitPendingLensSwitchIfNeeded()
                            }
                            self.lensSwitchWorkItem = work
                            self.queue.asyncAfter(deadline: .now() + 0.16, execute: work)
                        }
                    }
                }
            }
        }
    }

    private func nativeFocalMM(for device: AVCaptureDevice) -> Double {
        if device == ultraWideDevice { return ultraWideFocalMM }
        if device == teleDevice { return teleActualFocalMM }
        return Self.wideNativeFocalMM
    }

    /// Returns true when Definitive mode should use the physical 1x Main camera so Bayer RAW pixel formats
    /// (required for default 6-frame `BayerBurstEngine` capture at `videoZoomFactor == 1.0`) and 12MP ProRAW
    /// fallback are both exposed on `AVCapturePhotoOutput`. Zoomed (`> 1.05x`) and thermal-critical shots route
    /// to `virtualRear` for native zoom anchoring (`secondaryNativeResolutionZoomFactors`), ProRAW 12MP, and `AVDepthData`.
    private func prefersPhysicalBayerSession(for stop: Stop) -> Bool {
        guard DefinitiveEngine.isActive, !stop.isFront else { return false }
        if mode == .pureRAW { return true }
        guard mode == .proRAW12 else { return false }
        guard ThermalCondition.current() != .critical else { return false }
        guard let wide = wideDevice, stop.device == wide else { return false }
        let crop = max(1.0, stop.focalMM / max(Self.wideNativeFocalMM, 1.0))
        return crop <= 1.05
    }

    private func wantsVirtualRear(for stop: Stop) -> Bool {
        guard !stop.isFront, mode == .proRAW12, virtualRear != nil else { return false }
        if prefersPhysicalBayerSession(for: stop) { return false }
        return true
    }

    private func commitPendingLensSwitchIfNeeded() {
        lensSwitchWorkItem?.cancel()
        lensSwitchWorkItem = nil
        guard let active, !active.isFront else { return }
        let mm = lock.withLock { lockedFocalMM }
        let target = makePhysicalStop(forFocalMM: mm)
        let wantsVirt = wantsVirtualRear(for: target)
        if usesVirtualRear {
            if !wantsVirt {
                use(target)
            }
            return
        }
        if target.device != active.device || wantsVirt {
            use(target)
        } else {
            self.active = target
            lock.withLock { _crop = target.crop }
        }
    }

    /// Flip between the back camera (restoring 24mm Definitive / 35mm legacy default) and the front selfie camera.
    func flip() {
        if isFrontActive {
            let backMM = DefinitiveEngine.isActive ? NativeZoomMapper.defaultFocalMM : Self.defaultFocalMM
            let target = stops.first { abs($0.focalMM - backMM) < 1 } ?? stops.first
            if let target { select(target) }
        } else if let front {
            select(front)
        }
    }

    /// Toggle Sport Mode (two-phase 360°-shutter trail window + high-speed single-exposure action freeze; disables video).
    func setSportMode(_ enabled: Bool) {
        guard !lock.withLock({ recordingActive }) else { return }
        lock.withLock {
            sportActive = enabled
            if !enabled {
                sportExposureOpen = false
                sportFreezePending = false
                sportExposureFrames.removeAll(keepingCapacity: false)
                sportExposureGyroSum = (0, 0, 0)
                sportExposureGyroCount = 0
                sportGyroRate = (0, 0, 0)
            }
        }
        DispatchQueue.main.async {
            if self.sportMode != enabled { self.sportMode = enabled }
            if !enabled && self.sportCapturing { self.sportCapturing = false }
        }
        if enabled {
            if sportMotionManager.isGyroAvailable, !sportMotionManager.isGyroActive {
                sportMotionManager.gyroUpdateInterval = 1.0 / 30.0
                sportMotionManager.startGyroUpdates(to: sportGyroQueue) { [weak self] data, _ in
                    guard let self, let r = data?.rotationRate else { return }
                    self.lock.withLock {
                        self.sportGyroRate = (r.x, r.y, r.z)
                        if self.sportExposureOpen {
                            self.sportExposureGyroSum.x += r.x
                            self.sportExposureGyroSum.y += r.y
                            self.sportExposureGyroSum.z += r.z
                            self.sportExposureGyroCount += 1
                        }
                    }
                }
            }
        } else {
            sportMotionManager.stopGyroUpdates()
            queue.async {
                guard let d = self.input?.device else { return }
                self.resetSportExposureLimit(on: d)
            }
        }
    }

    /// Computes an adaptive fast freeze shutter cap (`1/400s .. 1/1000s`, or `1/500s` with Flash ON)
    /// directly from live metered EV so moving runners, limbs, and hair freeze razor-sharp without
    /// ever dropping into motion-blurring shutter speeds.
    private func sportFreezeTargetDuration(for device: AVCaptureDevice, flash: Bool) -> CMTime {
        let minD = device.activeFormat.minExposureDuration
        let maxD = device.activeFormat.maxExposureDuration
        let desiredSeconds: Double
        if flash {
            // iPhone TrueTone LED is a continuous pulse, not a 1/10,000s xenon strobe —
            // 1/500s freezes limbs/hair sharp while naturally darkening ambient background -2..-3 EV.
            desiredSeconds = 1.0 / 500.0
        } else {
            let curDur = max(device.exposureDuration.seconds, 1.0 / 8000.0)
            let curISO = Double(max(device.iso, 25.0))
            let maxISO = Double(max(device.activeFormat.maxISO, 1600.0))
            // Allow ISO up to min(maxISO, 3200) + 0.72 EV moody track headroom; clamp strictly [1/1000s, 1/400s].
            let isoBudget = min(maxISO, 3200.0) * 1.65
            let needed = curDur * (curISO / max(isoBudget, 100.0))
            desiredSeconds = min(1.0 / 400.0, max(1.0 / 1000.0, needed))
        }
        let desired = CMTime(seconds: desiredSeconds, preferredTimescale: 100_000)
        if minD.isValid && maxD.isValid && CMTimeCompare(minD, maxD) <= 0 {
            return CMTimeMinimum(CMTimeMaximum(desired, minD), maxD)
        }
        return desired
    }

    private func setSportFreezeExposureLimit(on device: AVCaptureDevice, target: CMTime) {
        guard (try? device.lockForConfiguration()) != nil else { return }
        defer { device.unlockForConfiguration() }
        device.activeMaxExposureDuration = target
    }

    private func resetSportExposureLimit(on device: AVCaptureDevice) {
        if PhotoEngineV5.isActive {
            applyV5ShutterPolicy(on: device, focalMM: lock.withLock { lockedFrontActive ? 24.0 : lockedFocalMM }, force: true)
            return
        }
        guard (try? device.lockForConfiguration()) != nil else { return }
        defer { device.unlockForConfiguration() }
        if let maxS = PhotoEngineV4.AcquisitionConfig.controlledMaxExposureSeconds {
            device.activeMaxExposureDuration = CMTime(seconds: maxS, preferredTimescale: 1_000_000)
        } else {
            device.activeMaxExposureDuration = .invalid
        }
    }

    /// Stage 0 V5 Focal-Length & Motion-Aware Shutter Ceiling Policy (`activeMaxExposureDuration`):
    ///   - High motion (`|ω| > 0.25 rad/s`): `min(1/125s, 1 / (2 * f35))`
    ///   - Normal indoor / daylight (`BV >= -0.5`): `min(1/60s, 1 / (1.5 * f35))` (eliminates 1/15s indoor subject blur!)
    ///   - Stationary low-light night (`BV < -0.5` and `|ω| < 0.08 rad/s`): `1/30s` (avoids needless high-ISO noise)
    private func applyV5ShutterPolicy(on device: AVCaptureDevice, focalMM f35: Double, force: Bool = false) {
        guard PhotoEngineV5.isActive else { return }
        if PhotoEngineV5.isFinalMode {
            let dec = qualityController.applyShutterPolicy(
                on: device, effectiveFocalMM: f35,
                isNightLook: currentLookIsNight, force: force
            )
            lock.withLock { lastAppliedV5ShutterCap = dec.ceilingSeconds }
            return
        }
        let omega = lock.withLock { liveGyroMag }
        let expSec = max(1e-5, device.exposureDuration.seconds)
        let iso = max(25.0, Double(device.iso))
        let fNum = max(1.4, Double(device.lensAperture))
        // Apex Brightness Value estimate: BV = log2(N^2 / t) - log2(ISO / 3.125)
        let bv = log2((fNum * fNum) / expSec) - log2(iso / 3.125)

        let fEff = max(13.0, f35)
        let targetMaxSec: Double
        if omega > 0.25 {
            targetMaxSec = min(1.0 / 125.0, 1.0 / (2.0 * fEff))
        } else if bv >= -0.5 {
            targetMaxSec = min(1.0 / 60.0, 1.0 / (1.5 * fEff))
        } else if omega < 0.08 {
            targetMaxSec = 1.0 / 30.0
        } else {
            targetMaxSec = min(1.0 / 60.0, 1.0 / (1.2 * fEff))
        }

        // Clamp safely inside the active format's supported exposure duration range
        let minD = device.activeFormat.minExposureDuration.seconds
        let maxD = device.activeFormat.maxExposureDuration.seconds
        let clamped = max(minD.isFinite && minD > 0 ? minD : 1.0 / 10000.0,
                          min(maxD.isFinite && maxD > 0 ? maxD : 1.0, targetMaxSec))

        let prev = lock.withLock { lastAppliedV5ShutterCap }
        guard force || abs(clamped - prev) / max(prev, 1e-4) > 0.12 else { return }
        guard (try? device.lockForConfiguration()) != nil else { return }
        device.activeMaxExposureDuration = CMTime(seconds: clamped, preferredTimescale: 1_000_000)
        device.unlockForConfiguration()
        lock.withLock { lastAppliedV5ShutterCap = clamped }
    }

    private func startV5MotionTrackingIfNeeded() {
        guard DefinitiveEngine.isActive || PhotoEngineV5.isActive else { return }
        let shouldStart = lock.withLock { () -> Bool in
            guard !v5MotionStarted else { return false }
            v5MotionStarted = true
            return true
        }
        guard shouldStart, sportMotionManager.isGyroAvailable, !sportMotionManager.isGyroActive else { return }
        sportMotionManager.gyroUpdateInterval = 1.0 / 15.0
        sportMotionManager.startGyroUpdates(to: sportGyroQueue) { [weak self] data, _ in
            guard let self, let r = data?.rotationRate else { return }
            if DefinitiveEngine.isActive {
                self.captureEngineV9.ingestGyro(rx: r.x, ry: r.y, rz: r.z)
            }
            if PhotoEngineV5.isActive {
                self.qualityController.ingestGyro(rotationRate: r)
            }
            let mag = sqrt(r.x * r.x + r.y * r.y + r.z * r.z)
            self.lock.withLock {
                self.liveGyroMag = 0.7 * self.liveGyroMag + 0.3 * mag
                if self.sportExposureOpen {
                    self.sportGyroRate = (r.x, r.y, r.z)
                    self.sportExposureGyroSum.x += r.x
                    self.sportExposureGyroSum.y += r.y
                    self.sportExposureGyroSum.z += r.z
                    self.sportExposureGyroCount += 1
                }
            }
        }
    }

    /// Start live-graded V2 video recording (HEVC Display P3 + AAC audio) with current Look, zoom, and orientation.
    func startRecording(orientation: OrientationMonitor.DeviceOrientation = .portrait) {
        guard !lock.withLock({ recordingActive || sportActive }) else { return }
        let beginOnQueue: (Bool) -> Void = { [weak self] micOK in
            guard let self else { return }
            self.queue.async {
                guard self.session.isRunning else { return }
                if micOK && !self.audioAttached {
                    self.attachAudioIfPossible()
                }
                do {
                    try self.recorder.start(orientation: orientation, includeAudio: self.audioAttached)
                    self.lock.withLock { self.recordingActive = true }
                    let started = ProcessInfo.processInfo.systemUptime
                    DispatchQueue.main.async {
                        self.recordingStartedAt = started
                        self.recordingDuration = 0
                        self.isRecording = true
                        self.recordingTimer?.invalidate()
                        self.recordingTimer = Timer.scheduledTimer(withTimeInterval: 0.2, repeats: true) { [weak self] _ in
                            guard let self, self.isRecording else { return }
                            self.recordingDuration = max(0, ProcessInfo.processInfo.systemUptime - self.recordingStartedAt)
                        }
                    }
                } catch {
                    self.fail("Couldn't start video recording: \(error.localizedDescription)")
                }
            }
        }
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            beginOnQueue(true)
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .audio) { granted in beginOnQueue(granted) }
        default:
            beginOnQueue(false)
        }
    }

    /// Stop live-graded video recording and persist the `.mov` + poster thumbnail into the gallery.
    func stopRecording() {
        guard lock.withLock({ recordingActive }) else { return }
        let activeFilter = lock.withLock {
            recordingActive = false
            return _filter
        }
        DispatchQueue.main.async {
            self.recordingTimer?.invalidate()
            self.recordingTimer = nil
            self.isRecording = false
            self.recordingDuration = 0
        }
        recorder.stop { [weak self] result in
            guard let self, let result, let onVideoCapture = self.onVideoCapture else { return }
            Task { await onVideoCapture(result, activeFilter) }
        }
    }

    private func attachAudioIfPossible() {
        guard !audioAttached,
              let mic = AVCaptureDevice.default(for: .audio),
              let audioIn = try? AVCaptureDeviceInput(device: mic) else { return }
        session.beginConfiguration()
        if session.canAddInput(audioIn), session.canAddOutput(audioOutput) {
            session.addInput(audioIn)
            audioOutput.setSampleBufferDelegate(self, queue: audioQueue)
            session.addOutput(audioOutput)
            audioAttached = true
        }
        session.commitConfiguration()
    }

    /// Capture a still photo, tagging hardware rotation from physical device orientation so landscape photos save horizontally.
    func capture(flash: Bool = false, orientation: OrientationMonitor.DeviceOrientation = .portrait) {
        let pressed = ProcessInfo.processInfo.systemUptime
        let (filter, exposure, padTone, padColor, isSport) = lock.withLock { (_filter, _exposure, _padTone, _padColor, sportActive) }
        queue.async {
            self.commitPendingLensSwitchIfNeeded()
            guard let stop = self.active, self.session.isRunning else { return }
            guard !self.lock.withLock({ self.captureBusy() || self.sportExposureOpen || self.sportFreezePending }),
                  !self.wants48(stop) || self.lock.withLock({ self.pending.isEmpty && self.writing.isEmpty }) else { return }
            if let free = Self.freeSpaceMB(), free < 300 {
                return self.fail("Storage is almost full (\(free) MB free). Free some space to keep shooting.")
            }
            if isSport {
                self.startSportExposure(stop, flash: flash, orientation: orientation, pressed: pressed, filter: filter, exposure: exposure, padTone: padTone, padColor: padColor)
            } else if DefinitiveEngine.isActive, let dev = self.input?.device, dev.isAdjustingFocus {
                self.waitForAFStabilization(device: dev, deadline: pressed + 0.120) { afWaitMs in
                    self.shoot(stop, flash: flash, orientation: orientation, pressed: pressed, filter: filter, exposure: exposure,
                               padTone: padTone, padColor: padColor,
                               isAdjustingFocusAtPress: true, afWaitMs: afWaitMs)
                }
            } else if PhotoEngineV5.isActive, let dev = self.input?.device, dev.isAdjustingFocus {
                // Bounded AF stabilization (<= 150 ms in V5 Final, <= 120 ms in baseline V5) if lens is actively hunting
                let waitCap = PhotoEngineV5.isFinalMode ? 0.150 : 0.120
                self.waitForAFStabilization(device: dev, deadline: pressed + waitCap) { afWaitMs in
                    self.shoot(stop, flash: flash, orientation: orientation, pressed: pressed, filter: filter, exposure: exposure,
                               padTone: padTone, padColor: padColor,
                               isAdjustingFocusAtPress: true, afWaitMs: afWaitMs)
                }
            } else {
                self.shoot(stop, flash: flash, orientation: orientation, pressed: pressed, filter: filter, exposure: exposure,
                           padTone: padTone, padColor: padColor,
                           isAdjustingFocusAtPress: false, afWaitMs: 0.0)
            }
        }
    }

    /// Two-Phase Real Optical Sport Capture:
    ///   Phase 1 (`0.00s → 0.40s`): Full 360°-shutter continuous exposure window (Flash OFF) recording 12–22
    ///           real sequential frames with ZERO blind gaps so stadium lights draw smooth continuous ribbons.
    ///   Phase 2 (`t = 0.40s`): Snaps `activeMaxExposureDuration` to an adaptive fast action-freeze shutter
    ///           (`1/400s–1/1000s`, or `1/500s` with Flash ON), waits cleanly for hardware AE convergence +
    ///           ZSL buffer flush, then fires a single-exposure `.speed` 12MP rear-curtain freeze burst
    ///           (3 rapid frames when Flash OFF for lucky-frame sharpest-subject selection; 1 crisp flash frame
    ///           when Flash ON) before immediately restoring normal viewfinder exposure!
    private func startSportExposure(_ stop: Stop, flash: Bool, orientation: OrientationMonitor.DeviceOrientation,
                                    pressed: TimeInterval, filter: String, exposure: Double,
                                    padTone: Float = 0, padColor: Float = 0) {
        let opened: Bool = lock.withLock {
            guard sportActive, !sportExposureOpen, !sportFreezePending else { return false }
            sportExposureOpen = true
            sportExposureFrames.removeAll(keepingCapacity: true)
            sportExposureGyroSum = (0, 0, 0)
            sportExposureGyroCount = 0
            return true
        }
        guard opened else { return }
        DispatchQueue.main.async { self.sportCapturing = true }

        queue.asyncAfter(deadline: .now() + Self.sportTrailDuration) { [weak self] in
            guard let self else { return }
            let captured: (frames: [CGImage], avgGyro: (x: Double, y: Double, z: Double))? = self.lock.withLock {
                guard self.sportExposureOpen else { return nil }
                self.sportExposureOpen = false
                self.sportFreezePending = true
                let frames = self.sportExposureFrames
                self.sportExposureFrames.removeAll(keepingCapacity: false)
                let cnt = Double(max(1, self.sportExposureGyroCount))
                let avg = self.sportExposureGyroCount > 0
                    ? (self.sportExposureGyroSum.x / cnt, self.sportExposureGyroSum.y / cnt, self.sportExposureGyroSum.z / cnt)
                    : self.sportGyroRate
                self.sportExposureGyroSum = (0, 0, 0)
                self.sportExposureGyroCount = 0
                return (frames, avg)
            }
            guard let captured, self.session.isRunning, let device = self.input?.device else {
                self.lock.withLock { self.sportFreezePending = false }
                DispatchQueue.main.async { self.sportCapturing = false }
                return
            }
            let targetShutter = self.sportFreezeTargetDuration(for: device, flash: flash)
            self.setSportFreezeExposureLimit(on: device, target: targetShutter)
            let settleDeadline = ProcessInfo.processInfo.systemUptime + 0.16
            self.waitForSportFreezeShutter(
                device: device,
                targetSeconds: targetShutter.seconds,
                deadline: settleDeadline,
                captured: captured,
                flash: flash,
                orientation: orientation,
                pressed: pressed,
                filter: filter,
                exposure: exposure,
                padTone: padTone,
                padColor: padColor
            )
        }
    }

    private func waitForSportFreezeShutter(
        device: AVCaptureDevice,
        targetSeconds: Double,
        deadline: TimeInterval,
        captured: (frames: [CGImage], avgGyro: (x: Double, y: Double, z: Double)),
        flash: Bool,
        orientation: OrientationMonitor.DeviceOrientation,
        pressed: TimeInterval,
        filter: String,
        exposure: Double,
        padTone: Float = 0,
        padColor: Float = 0
    ) {
        guard lock.withLock({ sportFreezePending }), session.isRunning else {
            resetSportExposureLimit(on: device)
            lock.withLock { sportFreezePending = false }
            DispatchQueue.main.async { self.sportCapturing = false }
            return
        }
        let now = ProcessInfo.processInfo.systemUptime
        let curDur = device.exposureDuration.seconds
        if curDur <= targetSeconds * 1.18 || now >= deadline {
            // Wait 1 extra ~40ms sensor frame so the hardware readout & ZSL ring buffer flush with the fast shutter.
            queue.asyncAfter(deadline: .now() + 0.040) { [weak self] in
                guard let self else { return }
                let stillPending = self.lock.withLock { () -> Bool in
                    let ok = self.sportFreezePending
                    self.sportFreezePending = false
                    return ok
                }
                DispatchQueue.main.async { self.sportCapturing = false }
                guard stillPending, self.session.isRunning, let currentStop = self.active else {
                    self.resetSportExposureLimit(on: device)
                    return
                }
                Self.log.info("sport freeze shutter settled: target=1/\(Int((1.0 / max(targetSeconds, 1e-5)).rounded()))s actual=1/\(Int((1.0 / max(device.exposureDuration.seconds, 1e-5)).rounded()))s ISO=\(Int(device.iso.rounded())) flash=\(flash)")
                let payload = self.makeSportMotionContext(
                    rawPortraitFrames: captured.frames,
                    avgRate: captured.avgGyro,
                    orientation: orientation,
                    flashUsed: flash
                )
                self.shootSportFreezeBurst(
                    currentStop,
                    device: device,
                    flash: flash,
                    orientation: orientation,
                    pressed: pressed,
                    filter: filter,
                    exposure: exposure,
                    padTone: padTone,
                    padColor: padColor,
                    payload: payload
                )
            }
        } else {
            queue.asyncAfter(deadline: .now() + 0.015) { [weak self] in
                self?.waitForSportFreezeShutter(
                    device: device,
                    targetSeconds: targetSeconds,
                    deadline: deadline,
                    captured: captured,
                    flash: flash,
                    orientation: orientation,
                    pressed: pressed,
                    filter: filter,
                    exposure: exposure,
                    padTone: padTone,
                    padColor: padColor
                )
            }
        }
    }

    private func shootSportFreezeBurst(
        _ stop: Stop,
        device: AVCaptureDevice,
        flash: Bool,
        orientation: OrientationMonitor.DeviceOrientation,
        pressed: TimeInterval,
        filter: String,
        exposure: Double,
        padTone: Float = 0,
        padColor: Float = 0,
        payload: SportEngine.MotionContext
    ) {
        let burstCount = flash ? 1 : Self.sportFreezeBurstCount
        let groupID: Int64 = lock.withLock {
            let gid = nextSportGroupID
            nextSportGroupID += 1
            sportHeroGroups[gid] = SportHeroGroup(expectedCount: burstCount, motion: payload)
            return gid
        }
        for idx in 0..<burstCount {
            let fire = { [weak self] in
                guard let self else { return }
                guard self.session.isRunning else {
                    self.finishSportGroupMember(groupID: groupID, photoID: -Int64(idx + 1), data: nil, shot: nil)
                    return
                }
                self.shoot(
                    stop,
                    flash: flash,
                    orientation: orientation,
                    pressed: pressed,
                    filter: filter,
                    exposure: exposure,
                    padTone: padTone,
                    padColor: padColor,
                    sportGroupID: groupID,
                    isSportPrimary: idx == 0
                )
                if idx == burstCount - 1 {
                    // Restore normal viewfinder exposure limit shortly after the final freeze frame triggers.
                    self.queue.asyncAfter(deadline: .now() + 0.08) { [weak self] in
                        guard let self, !self.lock.withLock({ self.sportFreezePending }) else { return }
                        self.resetSportExposureLimit(on: device)
                    }
                }
            }
            if idx == 0 {
                fire()
            } else {
                queue.asyncAfter(deadline: .now() + Self.sportFreezeBurstSpacing * Double(idx), execute: fire)
            }
        }
    }

    func focus(at point: CGPoint) {
        let now = ProcessInfo.processInfo.systemUptime
        queue.async {
            guard let d = self.input?.device, (try? d.lockForConfiguration()) != nil else { return }
            let isFront = d.position == .front
            // Convert landscape sensor coordinates back to upright portrait top-left [x, y] for optical focus tracking.
            let nx = min(max(Double(isFront ? point.y : (1.0 - point.y)), 0.0), 1.0)
            let ny = min(max(Double(point.x), 0.0), 1.0)
            let k = self.lock.withLock {
                self.lastFocusTap = (CGPoint(x: nx, y: ny), now, self.generation)
                return self._crop
            }
            let point = CGPoint(x: 0.5 + (point.x - 0.5) / k, y: 0.5 + (point.y - 0.5) / k)
            if d.isFocusPointOfInterestSupported {
                d.focusPointOfInterest = point
                d.focusMode = d.isFocusModeSupported(.continuousAutoFocus) ? .continuousAutoFocus : .autoFocus
            }
            if d.isExposurePointOfInterestSupported { d.exposurePointOfInterest = point; d.exposureMode = .continuousAutoExposure }
            d.unlockForConfiguration()
        }
    }

    // MARK: - Private (camera queue)

    /// Strictly smooth, monotonic focal-to-zoom mapping across UltraWide -> Wide (24/28/35/48mm) -> Telephoto.
    /// Enforces exact hardware optical switchover floors (+0.006 epsilon) at 24mm (Main) and 100mm (Tele) so
    /// 24mm NEVER silently stays on the 13mm Ultra-Wide sensor and 100mm ALWAYS engages the 48MP Telephoto!
    private func virtualZoomFactor(forFocalMM mm: Double) -> CGFloat {
        guard let virtualRear else { return 1.0 }
        if DefinitiveEngine.isActive {
            let cal = DefinitiveCaptureEngine.readCalibration(
                device: virtualRear,
                ultraWideFocalMM: ultraWideFocalMM,
                wideNativeFocalMM: Self.wideNativeFocalMM,
                teleNativeFocalMM: teleActualFocalMM,
                virtualWideFactor: virtualWideFactor,
                virtualTeleFactor: virtualTeleFactor
            )
            return CGFloat(NativeZoomMapper.videoZoomFactor(forFocalMM: mm, cal: cal))
        }
        let wideF = max(virtualWideFactor, 1.0)
        let switchEps: CGFloat = 0.006
        let rawFactor: CGFloat
        if mm < Self.wideNativeFocalMM - 0.15, ultraWideFocalMM < Self.wideNativeFocalMM - 0.5, wideF > 1.01 {
            let denom = max(log2(Self.wideNativeFocalMM / max(ultraWideFocalMM, 1.0)), 1e-4)
            let t = max(0.0, min(0.998, log2(max(mm, ultraWideFocalMM) / max(ultraWideFocalMM, 1.0)) / denom))
            rawFactor = min(wideF - 0.002, CGFloat(pow(Double(wideF), t)))
        } else if let teleF = virtualTeleFactor, teleActualFocalMM > Self.wideNativeFocalMM + 1.0, teleF > wideF {
            let twoXMM = Self.wideNativeFocalMM * 2.0 // 48mm = exact 2.0x hardware Quad-Bayer 12MP optical readout
            let twoXF = wideF * 2.0
            if mm >= teleActualFocalMM - 0.5 {
                let ratio = max(1.0, mm / teleActualFocalMM)
                rawFactor = max(teleF + switchEps, teleF * CGFloat(ratio))
            } else if mm <= twoXMM, teleActualFocalMM > twoXMM + 1.0, teleF > twoXF {
                let ratio = max(1.0, mm / Self.wideNativeFocalMM)
                rawFactor = max(wideF + switchEps, wideF * CGFloat(ratio))
            } else {
                let startMM = (teleActualFocalMM > twoXMM + 1.0 && teleF > twoXF) ? twoXMM : Self.wideNativeFocalMM
                let startF  = (teleActualFocalMM > twoXMM + 1.0 && teleF > twoXF) ? twoXF  : (wideF + switchEps)
                let denom = max(log2(teleActualFocalMM / startMM), 1e-4)
                let t = max(0.0, min(0.998, log2(max(mm, startMM) / startMM) / denom))
                rawFactor = min(teleF - 0.002, startF * CGFloat(pow(Double(teleF / startF), t)))
            }
        } else {
            let ratio = max(1.0, mm / Self.wideNativeFocalMM)
            rawFactor = max(wideF + switchEps, wideF * CGFloat(ratio))
        }
        return min(max(rawFactor, virtualRear.minAvailableVideoZoomFactor), virtualRear.maxAvailableVideoZoomFactor)
    }

    private func makeVirtualStop(focalMM: Double, device: AVCaptureDevice) -> Stop {
        Stop(id: "focal@\(Int(focalMM.rounded()))mm", label: "\(Int(focalMM.rounded()))", focalMM: focalMM, device: device, crop: 1)
    }

    private func makePhysicalStop(forFocalMM mm: Double) -> Stop {
        if let tele = teleDevice, mm >= teleActualFocalMM * 0.96 {
            let crop = max(1.0, mm / teleActualFocalMM)
            return Stop(id: "focal@\(Int(mm.rounded()))mm", label: "\(Int(mm.rounded()))", focalMM: mm, device: tele, crop: crop)
        }
        if let uw = ultraWideDevice, mm < Self.wideNativeFocalMM * 0.96 {
            let crop = max(1.0, mm / ultraWideFocalMM)
            return Stop(id: "focal@\(Int(mm.rounded()))mm", label: "\(Int(mm.rounded()))", focalMM: mm, device: uw, crop: crop)
        }
        let wide = wideDevice!
        let crop = max(1.0, mm / Self.wideNativeFocalMM)
        return Stop(id: "focal@\(Int(mm.rounded()))mm", label: "\(Int(mm.rounded()))", focalMM: mm, device: wide, crop: crop)
    }

    private func waitForAFStabilization(device: AVCaptureDevice, deadline: TimeInterval, completion: @escaping (Double) -> Void) {
        let start = ProcessInfo.processInfo.systemUptime
        func poll() {
            let now = ProcessInfo.processInfo.systemUptime
            if !device.isAdjustingFocus || now >= deadline {
                completion((now - start) * 1000.0)
                return
            }
            queue.asyncAfter(deadline: .now() + 0.015) { poll() }
        }
        poll()
    }

    private func shoot(_ stop: Stop, flash: Bool, orientation: OrientationMonitor.DeviceOrientation,
                       pressed: TimeInterval, filter: String, exposure: Double,
                       padTone: Float = 0, padColor: Float = 0,
                       sportGroupID: Int64? = nil, isSportPrimary: Bool = true,
                       isAdjustingFocusAtPress: Bool = false, afWaitMs: Double = 0.0) {
        if usesVirtualRear, let v = virtualRear, v.isRampingVideoZoom, (try? v.lockForConfiguration()) != nil {
            v.cancelVideoZoomRamp()
            v.videoZoomFactor = virtualZoomFactor(forFocalMM: stop.focalMM)
            v.unlockForConfiguration()
        }
        let isSport = sportGroupID != nil
        let activeDev = input?.device ?? stop.device
        let swCrop = usesVirtualRear ? 1.0 : stop.crop
        let resolutionDecision: CaptureQualityController.ResolutionDecision
        let size48: Bool
        let isNightLook = (PhotoEngineV6.LookID(rawValue: filter)?.isNightLook) ?? (PhotoEngineV5.LookID.resolve(filter, strict: false)?.isNightLook ?? false)

        var v9CaptureMeta: V9PendingCaptureMeta? = nil
        let settings: AVCapturePhotoSettings
        if DefinitiveEngine.isActive && !isSport {
            let cal = DefinitiveCaptureEngine.readCalibration(
                device: activeDev,
                ultraWideFocalMM: ultraWideFocalMM,
                wideNativeFocalMM: Self.wideNativeFocalMM,
                teleNativeFocalMM: teleActualFocalMM,
                virtualWideFactor: usesVirtualRear ? virtualWideFactor : 1.0,
                virtualTeleFactor: usesVirtualRear ? virtualTeleFactor : nil
            )
            let constituent = DefinitiveCaptureEngine.constituentTag(for: activeDev)
            let userIntent: UserCaptureIntent = (mode == .pureRAW) ? .pureBayerBurst : (mode == .proRAW48 ? .highRes48MP : .standardHandheld)
            let world = captureEngineV9.evaluateWorldState(
                requestedFocalMM: stop.focalMM,
                actualConstituent: constituent,
                videoZoomFactor: Double(activeDev.videoZoomFactor),
                softwareCrop: swCrop,
                is48MPReadout: dims48 != nil && mode == .proRAW48,
                calibration: cal,
                aperture: max(1.4, Double(activeDev.lensAperture)),
                exposureSec: max(1e-5, activeDev.exposureDuration.seconds),
                iso: max(25.0, activeDev.iso),
                focusModeRaw: activeDev.focusMode.rawValue,
                isAdjustingFocus: activeDev.isAdjustingFocus,
                lensPosition: activeDev.lensPosition,
                userIntent: userIntent
            )
            let rawFormats = output.availableRawPhotoPixelFormatTypes
            let hasProRAW = proRAWActive && rawFormats.contains(where: AVCapturePhotoOutput.isAppleProRAWPixelFormat)
            let hasBayer = rawFormats.contains(where: AVCapturePhotoOutput.isBayerRAWPixelFormat)
            let minD = activeDev.activeFormat.minExposureDuration.seconds
            let maxD = activeDev.activeFormat.maxExposureDuration.seconds
            let plan = CapturePolicyPlanner.planCapture(
                world: world,
                userIntent: userIntent,
                proRAWAvailable: hasProRAW,
                bayerRAWAvailable: hasBayer,
                has48MPDimensions: dims48 != nil,
                supportsCustomExposureOnDevice: activeDev.isExposureModeSupported(.custom),
                deviceMinExposureSec: (minD.isFinite && minD > 0) ? minD : 1.0 / 10000.0,
                deviceMaxExposureSec: (maxD.isFinite && maxD > 0) ? maxD : 1.0,
                deviceMinISO: activeDev.activeFormat.minISO,
                deviceMaxISO: activeDev.activeFormat.maxISO,
                currentDeviceISO: max(25.0, activeDev.iso),
                currentDeviceExposureSec: max(1e-5, activeDev.exposureDuration.seconds),
                thermal: ThermalCondition.current(),
                memoryFootprintMB: Look.footprintMB(),
                diagnosticsEnabled: Diagnostics.enabled
            )
            size48 = plan.use48MP
            resolutionDecision = CaptureQualityController.ResolutionDecision(
                use48MP: plan.use48MP,
                modeTag: plan.use48MP ? "48MP" : "12MP",
                reason: plan.resolutionReason,
                requestedDimensions: plan.use48MP ? dims48 : dims12
            )
            settings = makeDefinitiveSettings(stop, plan: plan, flash: flash)
            // No SDR-to-RAW viewfinder freeze: clean linear RAWs are graded directly by System C (Pure-Metal v18 Grading Engine).
            v9CaptureMeta = V9PendingCaptureMeta(
                plan: plan, world: world, afWaitMs: afWaitMs,
                afSettledAtShutter: !activeDev.isAdjustingFocus
            )
            let modeLabel = plan.executionMode.rawValue
            Task { @MainActor in DefinitiveEngineStatus.shared.updateCaptureMode(modeLabel) }
        } else {
            if PhotoEngineV5.isFinalMode && !isSport {
                // Refresh motion- & night-look-aware shutter ceiling right before capture
                _ = qualityController.applyShutterPolicy(
                    on: activeDev, effectiveFocalMM: stop.focalMM,
                    isNightLook: isNightLook, force: false
                )
                let lensAssess = CaptureQualityController.assessLensAndCrop(
                    device: activeDev, requestedFocalMM: stop.focalMM, softwareCrop: swCrop,
                    ultraWideFocalMM: ultraWideFocalMM, wideNativeFocalMM: Self.wideNativeFocalMM,
                    teleActualFocalMM: teleActualFocalMM, virtualWideFactor: virtualWideFactor,
                    virtualTeleFactor: virtualTeleFactor
                )
                resolutionDecision = qualityController.decideResolution(
                    userRequested48MP: wants48(stop),
                    proRAWActive: proRAWActive,
                    dims12: dims12, dims48: dims48,
                    lensAssessment: lensAssess, device: activeDev,
                    isNightLook: isNightLook
                )
                size48 = resolutionDecision.use48MP
            } else {
                size48 = isSport ? false : wants48(stop)
                resolutionDecision = CaptureQualityController.ResolutionDecision(
                    use48MP: size48,
                    modeTag: size48 ? "48MP" : "12MP",
                    reason: "legacy_resolution_policy",
                    requestedDimensions: size48 ? dims48 : dims12
                )
            }
            settings = isSport ? makeSportSettings(stop) : makeSettings(stop, size48: size48, flash: flash, isNightLook: isNightLook)
        }
        let bayerBurstCount = (settings as? AVCapturePhotoBracketSettings)?.bracketedSettings.count ?? 1
        let expectsPaired = (!isSport && bayerBurstCount <= 1 && settings.rawPhotoPixelFormatType != 0 && settings.processedFileType != nil)
        if flash, bayerBurstCount <= 1, output.supportedFlashModes.contains(.on) { settings.flashMode = .on }
        if let conn = output.connection(with: .video) {
            let angle = orientation.captureRotationAngle(isFront: stop.isFront)
            if conn.isVideoRotationAngleSupported(angle) { conn.videoRotationAngle = angle }
            if conn.isVideoMirroringSupported { conn.automaticallyAdjustsVideoMirroring = false; conn.isVideoMirrored = stop.isFront }
        }
        let dimensions = settings.maxPhotoDimensions
        let request = "mode=\(isSport ? "SportSpeed12" : mode.rawValue) paired=\(expectsPaired) burst=\(bayerBurstCount) focal=\(Int(stop.focalMM.rounded()))mm requestedMax=\(dimensions.width)x\(dimensions.height) requestedFourCC=\(Self.fourCC(settings.rawPhotoPixelFormatType)) camera=\(stop.device.deviceType.rawValue)"
        let requested = ProcessInfo.processInfo.systemUptime
        let (curGen, anchor, focusPt): (Int, [Double]?, [Double]?) = lock.withLock {
            let g = generation
            let aVal: [Double]? = (!flash && !isSport && lastVFAnchor?.generation == g && requested - (lastVFAnchor?.time ?? 0) < 1.5)
                ? lastVFAnchor?.rgb : nil
            guard !isSport, let tap = lastFocusTap, tap.generation == g, requested - tap.time < 12 else {
                return (g, aVal, nil)
            }
            // Match the rotation applied to the portrait viewfinder when saving the still.
            let x = Double(tap.point.x), y = Double(tap.point.y)
            switch orientation {
            case .portrait:           return (g, aVal, [x, y])
            case .portraitUpsideDown: return (g, aVal, [1 - x, 1 - y])
            case .landscapeLeft:      return (g, aVal, [y, 1 - x])
            case .landscapeRight:     return (g, aVal, [1 - y, x])
            }
        }
        let capType: String = {
            if isSport { return "sport_heic" }
            if bayerBurstCount > 1 { return "bayerBurst(\(bayerBurstCount))" }
            if settingsAreProRAW(settings) { return expectsPaired ? "proRAW+processed" : "proRAW" }
            if settings.rawPhotoPixelFormatType != 0 { return expectsPaired ? "bayerRAW+processed" : "bayerRAW" }
            return "heic"
        }()
        let snapshot: CaptureQualityController.CaptureSnapshot? = (input?.device).map { d in
            qualityController.buildSnapshot(
                device: d, requestedFocalMM: stop.focalMM, softwareCrop: swCrop,
                ultraWideFocalMM: ultraWideFocalMM, wideNativeFocalMM: Self.wideNativeFocalMM,
                teleActualFocalMM: teleActualFocalMM, virtualWideFactor: virtualWideFactor,
                virtualTeleFactor: virtualTeleFactor,
                requestedDims: dimensions, captureType: capType,
                qualityPrioritization: settings.photoQualityPrioritization,
                resolutionDecision: resolutionDecision,
                isAdjustingFocusAtPress: isAdjustingFocusAtPress, afWaitMs: afWaitMs
            )
        }
        let p = Pending(crop: swCrop, filter: filter, exposure: exposure, padTone: padTone, padColor: padColor, mode: mode, proRAW: settingsAreProRAW(settings),
                        size48: size48, label: "\(Int(stop.focalMM.rounded()))mm", orientation: orientation,
                        isSport: isSport, sportGroupID: sportGroupID, isSportGroupPrimary: isSportPrimary,
                        bayerBurstCount: bayerBurstCount, expectsPairedCompanion: expectsPaired,
                        vfAnchor: anchor, focusPoint: focusPt, pressed: pressed, requested: requested, request: request, generation: curGen,
                        captureSnapshot: snapshot)
        var request0 = p
        if Diagnostics.enabled, let d = input?.device {
            let wb = d.deviceWhiteBalanceGains
            let tt = d.temperatureAndTintValues(for: wb)
            let secNativeFactors = d.activeFormat.secondaryNativeResolutionZoomFactors.map { Double($0) }
            let motionNow = qualityController.currentMotionScores
            request0.device = ["exposureDuration": d.exposureDuration.seconds, "iso": d.iso, "targetBias": d.exposureTargetBias,
                               "targetOffset": d.exposureTargetOffset, "wbGains": [wb.redGain, wb.greenGain, wb.blueGain],
                               "wbTemperature": tt.temperature, "wbTint": tt.tint,
                               "lensPositionNormalized0to1": d.lensPosition,
                               "focusDistanceStatus": "unavailable_avfoundation_lensPosition_is_normalized_actuator_only",
                               "isAdjustingFocusAtPress": isAdjustingFocusAtPress,
                               "isAdjustingFocus": d.isAdjustingFocus,
                               "afWaitMs": afWaitMs,
                               "focusMode": d.focusMode.rawValue, "exposureMode": d.exposureMode.rawValue,
                               "activeMaxExposureDuration": d.activeMaxExposureDuration.isValid ? d.activeMaxExposureDuration.seconds : -1,
                               "requestedV5ShutterCap": lock.withLock { lastAppliedV5ShutterCap },
                               "liveGyroRadPerSec": motionNow.gyro,
                               "previewMotionScore": motionNow.preview,
                               "secondaryNativeResolutionZoomFactors": secNativeFactors,
                               "activeEngine": DefinitiveEngine.isActive ? DefinitiveEngine.version : (PhotographicPrint.isActive ? PhotographicPrint.version : (PhotoEngineV6.isActive ? PhotoEngineV6.version : (PhotoEngineV5.isFinalMode ? "v5-final" : (PhotoEngineV5.isActive ? "v5" : (PhotoEngineV4.isActive ? "v4-\(PhotoEngineV4.activeEngine.rawValue)" : "v3"))))),
                               "v4Engine": PhotoEngineV4.activeEngine.rawValue,
                               "v4LUT": PhotoEngineV4.activeLUTFileName,
                               "v4ProRAWLTM": PhotoEngineV4.AcquisitionConfig.proRAWLocalToneMap,
                               "v4DisableProRAWAdaptiveBias": PhotoEngineV4.AcquisitionConfig.disableProRAWAdaptiveBias,
                               "device": d.deviceType.rawValue, "format": "\(d.activeFormat.formatDescription.dimensions)",
                               "primaryConstituent": Diagnostics.plain(d.activePrimaryConstituent?.deviceType.rawValue ?? d.deviceType.rawValue),
                               "activeColorSpace": d.activeColorSpace.rawValue,
                               "supportedColorSpaces": d.activeFormat.supportedColorSpaces.map(\.rawValue),
                               "captureQualitySnapshot": Diagnostics.plain(snapshot?.diagnosticDict),
                               "requestUptime": requested]
        }
        lock.withLock {
            pending[settings.uniqueID] = request0
            if let v9CaptureMeta {
                v9PendingMeta[settings.uniqueID] = v9CaptureMeta
            }
            if expectsPaired {
                pairedBuffers[settings.uniqueID] = PairedCaptureBuffer()
            }
            if bayerBurstCount > 1 {
                bayerBurstGroups[settings.uniqueID] = BayerBurstGroup(expectedCount: bayerBurstCount)
            }
            if !flash, (!isSport || isSportPrimary) { pendingSnapRequest = (settings.uniqueID, orientation) }
        }
        readiness.startTrackingCaptureRequest(using: settings)
        Self.log.info("capture \(settings.uniqueID) tap to request \((requested - pressed) * 1000) ms sport=\(isSport) paired=\(expectsPaired)")
        if let v9Meta = v9CaptureMeta {
            captureEngineV9.prepareExposureAndFire(device: activeDev, plan: v9Meta.plan, queue: queue) { [weak self] in
                guard let self else { return }
                self.output.capturePhoto(with: settings, delegate: self)
            }
        } else {
            output.capturePhoto(with: settings, delegate: self)
        }
        updateBusy()
    }

    /// Builds System A RAW-only capture settings (paired companion requested ONLY when Diagnostics.enabled).
    /// Promotes 6-frame `bayerBurst` at 1x static/handheld, falls back cleanly to stripped 12MP ProRAW,
    /// and enforces crash-safe `AVDepthData` delivery rules (NEVER enabled on `bayerBurst` or 48MP).
    private func makeDefinitiveSettings(_ stop: Stop, plan: CaptureExecutionPlan, flash: Bool) -> AVCapturePhotoSettings {
        let formats = output.availableRawPhotoPixelFormatTypes
        let bayer = formats.first(where: AVCapturePhotoOutput.isBayerRAWPixelFormat)
        let proRAW = formats.first(where: AVCapturePhotoOutput.isAppleProRAWPixelFormat)

        let activeDev = input?.device ?? stop.device
        let videoConnScale = output.connection(with: .video)?.videoScaleAndCropFactor ?? 1.0
        // Apple AVFoundation Bayer RAW rule: device videoZoomFactor and connection videoScaleAndCropFactor must both be 1.0.
        let bayerZoomSafe = abs(activeDev.videoZoomFactor - 1.0) < 0.001 && abs(videoConnScale - 1.0) < 0.001
        let bracketSafe = bayerZoomSafe
            && !output.isZeroShutterLagEnabled
            && !output.isResponsiveCaptureEnabled
            && !output.isDepthDataDeliveryEnabled
            && output.maxBracketedCapturePhotoCount >= 2

        if plan.executionMode == .bayerBurst, !flash, let bayer, bracketSafe {
            let burstCount = min(max(2, plan.bayerBurstFrameCount), output.maxBracketedCapturePhotoCount)
            let bracket = (0..<burstCount).map { _ in
                AVCaptureAutoExposureBracketedStillImageSettings.autoExposureSettings(
                    exposureTargetBias: AVCaptureDevice.currentExposureTargetBias
                )
            }
            let s = AVCapturePhotoBracketSettings(rawPixelFormatType: bayer, processedFormat: nil, bracketedSettings: bracket)
            s.photoQualityPrioritization = .speed
            if output.isLensStabilizationDuringBracketedCaptureSupported { s.isLensStabilizationEnabled = true }
            if let d = dims12 { s.maxPhotoDimensions = d }
            // Never enable isDepthDataDeliveryEnabled on bracketed Bayer RAW bursts (crashes AVFoundation).
            Self.log.info("v9 request mode=bayerBurst(\(burstCount)x) fmt=\(Self.fourCC(bayer), privacy: .public) max=\(s.maxPhotoDimensions.width)x\(s.maxPhotoDimensions.height) depth=false")
            return s
        }

        // Crash-safe depth gate: ONLY enable when output supports & enabled depth, executionMode != .bayerBurst, and !use48MP.
        let enableDepth = CapturePolicyPlanner.shouldEnableDepthDataDelivery(
            outputSupportsDepth: output.isDepthDataDeliverySupported,
            outputDepthEnabled: output.isDepthDataDeliveryEnabled,
            executionMode: plan.executionMode,
            is48MP: plan.use48MP,
            isBracketedCapture: false
        )

        let canUseSingleBayer = (bayer != nil) && bayerZoomSafe
        let chosenRaw: OSType? = (plan.formatPreference == .bayerRAW && canUseSingleBayer)
            ? bayer
            : (proRAW ?? (canUseSingleBayer ? bayer : nil))
        guard let raw = chosenRaw else {
            let s = AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.hevc])
            s.photoQualityPrioritization = DefinitiveCaptureEngine.avPrioritization(plan.prioritization, maxAllowed: output.maxPhotoQualityPrioritization)
            if let dims12 { s.maxPhotoDimensions = dims12 }
            if enableDepth {
                s.isDepthDataDeliveryEnabled = true
                s.isDepthDataFiltered = true
                s.embedsDepthDataInPhoto = true
            }
            return s
        }

        let isBayerSingle = AVCapturePhotoOutput.isBayerRAWPixelFormat(raw)
        let s: AVCapturePhotoSettings
        if plan.requestPairedCompanion, output.availablePhotoCodecTypes.contains(.hevc) {
            s = AVCapturePhotoSettings(rawPixelFormatType: raw, processedFormat: [AVVideoCodecKey: AVVideoCodecType.hevc])
        } else {
            s = AVCapturePhotoSettings(rawPixelFormatType: raw)
        }
        // Apple AVFoundation Bayer RAW rule: single-frame Bayer RAW requires .speed prioritization.
        s.photoQualityPrioritization = isBayerSingle
            ? .speed
            : DefinitiveCaptureEngine.avPrioritization(plan.prioritization, maxAllowed: output.maxPhotoQualityPrioritization)
        if let d = plan.use48MP ? dims48 : dims12 { s.maxPhotoDimensions = d }
        if enableDepth && !isBayerSingle {
            s.isDepthDataDeliveryEnabled = true
            s.isDepthDataFiltered = true
            s.embedsDepthDataInPhoto = (s.processedFileType != nil)
        }
        Self.log.info("v9 request mode=\(plan.executionMode.rawValue, privacy: .public) fmt=\(Self.fourCC(raw), privacy: .public) paired=\(s.processedFileType != nil) max=\(s.maxPhotoDimensions.width)x\(s.maxPhotoDimensions.height) prio=\(s.photoQualityPrioritization.rawValue) customLock=\(plan.useCustomLockedExposure) depth=\(s.isDepthDataDeliveryEnabled)")
        return s
    }

    /// True single-exposure `.speed` 12MP HEVC photo settings for Sport Mode:
    /// bypasses Apple ProRAW's 50–150ms Deep Fusion multi-frame fusion (zero subject ghosting / watercolor smear),
    /// strictly honors our `1/400s–1/1000s` fast shutter cap, preserves full 12MP at 48mm (2× quad-pixel crop),
    /// and delivers rapid 3-frame freeze bursts in ~90ms!
    private func makeSportSettings(_ stop: Stop) -> AVCapturePhotoSettings {
        let s = AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.hevc])
        s.photoQualityPrioritization = .speed
        if let dims12 { s.maxPhotoDimensions = dims12 }
        Self.log.info("request SportSpeed12 \(stop.label, privacy: .public) max=\(s.maxPhotoDimensions.width)x\(s.maxPhotoDimensions.height) prio=speed")
        return s
    }

    func readinessCoordinator(_ coordinator: AVCapturePhotoOutputReadinessCoordinator,
                              captureReadinessDidChange captureReadiness: AVCapturePhotoOutput.CaptureReadiness) {
        updateBusy()
    }

    private func updateBusy() {
        DispatchQueue.main.async {
            let state = self.readiness.captureReadiness
            let busy = state == .sessionNotRunning || state == .notReadyWaitingForCapture
                || self.lock.withLock { self.captureBusy() }
            if self.busy != busy { self.busy = busy }
        }
    }

    private func captureBusy() -> Bool {
        Set(pending.keys).union(writing).count >= Self.maxInFlight || pending.values.contains(where: \.size48)
            || (writing.count > 0 && _mode == .proRAW48)
    }

    private func settingsAreProRAW(_ s: AVCapturePhotoSettings) -> Bool { AVCapturePhotoOutput.isAppleProRAWPixelFormat(s.rawPhotoPixelFormatType) }

    /// ProRAW at 48 MP: when explicitly requested, or for physical-lens crop stops.
    private func wants48(_ stop: Stop) -> Bool { proRAWActive && dims48 != nil && (!usesVirtualRear && (mode == .proRAW48 || stop.crop > 1.05)) }

    private func makeSettings(_ stop: Stop, size48: Bool, flash: Bool = false, isNightLook: Bool = false) -> AVCapturePhotoSettings {
        let formats = output.availableRawPhotoPixelFormatTypes
        let bayer = formats.first(where: AVCapturePhotoOutput.isBayerRAWPixelFormat)
        let proRAW = formats.first(where: AVCapturePhotoOutput.isAppleProRAWPixelFormat)

        // Option A: True Multi-Frame Underexposed Bayer RAW Burst (Project Indigo / HDR+ / Chromagraph architecture —
        // 100% bypasses Apple Deep Fusion, Smart HDR & baked sharpening, merged via overlapping Hanning Wiener tiles in Metal!)
        if !proRAWActive, mode.bayerBurst, !flash,
           let bayer,
           output.maxBracketedCapturePhotoCount >= 2 {
            let burstCount = min(6, output.maxBracketedCapturePhotoCount)
            let bracket = (0..<burstCount).map { _ in
                AVCaptureAutoExposureBracketedStillImageSettings.autoExposureSettings(
                    exposureTargetBias: AVCaptureDevice.currentExposureTargetBias
                )
            }
            let settings = AVCapturePhotoBracketSettings(
                rawPixelFormatType: bayer,
                processedFormat: nil,
                bracketedSettings: bracket
            )
            if output.isLensStabilizationDuringBracketedCaptureSupported {
                settings.isLensStabilizationEnabled = true
            }
            if let d = dims12 { settings.maxPhotoDimensions = d }
            Self.log.info("request PureRAWBurst(\(burstCount)x) \(stop.label, privacy: .public) fmt=\(Self.fourCC(bayer), privacy: .public) max=\(settings.maxPhotoDimensions.width)x\(settings.maxPhotoDimensions.height) bias=\(stop.device.exposureTargetBias)")
            return settings
        }

        guard let raw = proRAWActive ? (proRAW ?? bayer) : (bayer ?? proRAW) else {
            let s = AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.hevc])
            s.photoQualityPrioritization = (PhotoEngineV5.isFinalMode && isNightLook) ? output.maxPhotoQualityPrioritization : .balanced
            if let dims12 { s.maxPhotoDimensions = dims12 }
            return s
        }
        let settings: AVCapturePhotoSettings
        if PhotoEngineV5.isFinalMode {
            // Request paired RAW + Apple processed companion from the SAME shutter event when supported!
            let codecs = output.availablePhotoCodecTypes
            if codecs.contains(.hevc) {
                settings = AVCapturePhotoSettings(rawPixelFormatType: raw, processedFormat: [AVVideoCodecKey: AVVideoCodecType.hevc])
            } else if codecs.contains(.jpeg) {
                settings = AVCapturePhotoSettings(rawPixelFormatType: raw, processedFormat: [AVVideoCodecKey: AVVideoCodecType.jpeg])
            } else {
                settings = AVCapturePhotoSettings(rawPixelFormatType: raw)
            }
        } else {
            settings = AVCapturePhotoSettings(rawPixelFormatType: raw)
        }
        if AVCapturePhotoOutput.isAppleProRAWPixelFormat(raw) {
            settings.photoQualityPrioritization = output.maxPhotoQualityPrioritization
        } else if PhotoEngineV5.isFinalMode && isNightLook && settings.processedFileType != nil {
            settings.photoQualityPrioritization = output.maxPhotoQualityPrioritization
        } else {
            settings.photoQualityPrioritization = (settings.processedFileType != nil) ? .balanced : .speed
        }
        if let d = size48 ? dims48 : dims12 { settings.maxPhotoDimensions = d }
        Self.log.info("request \(self.mode.rawValue, privacy: .public) \(stop.label, privacy: .public) fmt=\(Self.fourCC(raw), privacy: .public) paired=\(settings.processedFileType != nil) max=\(settings.maxPhotoDimensions.width)x\(settings.maxPhotoDimensions.height) prio=\(settings.photoQualityPrioritization.rawValue) bias=\(stop.device.exposureTargetBias)")
        return settings
    }

    private func configure(_ preferred: String) {
        let back = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInUltraWideCamera, .builtInWideAngleCamera, .builtInTelephotoCamera],
            mediaType: .video, position: .back
        ).devices
        guard let wide = back.first(where: { $0.deviceType == .builtInWideAngleCamera }) else { return fail("No camera found.") }
        self.wideDevice = wide
        self.ultraWideDevice = back.first { $0.deviceType == .builtInUltraWideCamera }
        self.teleDevice = back.first { $0.deviceType == .builtInTelephotoCamera }

        // Detect exact virtual triple/dual camera switchover zoom factors
        virtualRear = AVCaptureDevice.default(.builtInTripleCamera, for: .video, position: .back)
            ?? AVCaptureDevice.default(.builtInDualWideCamera, for: .video, position: .back)
            ?? AVCaptureDevice.default(.builtInDualCamera, for: .video, position: .back)

        var uwMM = 14.0
        var teleMM = 100.0
        if let virtualRear {
            let factors: [CGFloat] = [1.0] + virtualRear.virtualDeviceSwitchOverVideoZoomFactors.map { CGFloat($0.doubleValue) }
            let constituents = virtualRear.constituentDevices
            if let wIdx = constituents.firstIndex(where: { $0.uniqueID == wide.uniqueID }), wIdx < factors.count {
                virtualWideFactor = factors[wIdx]
            } else {
                virtualWideFactor = 1.0
            }
            if let uw = ultraWideDevice, let uwIdx = constituents.firstIndex(where: { $0.uniqueID == uw.uniqueID }), uwIdx < factors.count {
                uwMM = max(12.0, (Self.wideNativeFocalMM * Double(factors[uwIdx] / virtualWideFactor)).rounded())
            }
            if let tele = teleDevice, let tIdx = constituents.firstIndex(where: { $0.uniqueID == tele.uniqueID }), tIdx < factors.count {
                virtualTeleFactor = factors[tIdx]
                let rawTele = Self.wideNativeFocalMM * Double(factors[tIdx] / virtualWideFactor)
                // Clean classic photographic focal-length rounding (96 -> 100, 120 -> 120, 72..78 -> 77)
                if (93...106).contains(rawTele) { teleMM = 100 }
                else if (114...126).contains(rawTele) { teleMM = 120 }
                else if (72...80).contains(rawTele) { teleMM = 77 }
                else { teleMM = rawTele.rounded() }
            }
        } else if let tele = teleDevice {
            let rawTele = Self.wideNativeFocalMM * Self.zoom(tele, relativeTo: wide)
            teleMM = (93...106).contains(rawTele) ? 100 : rawTele.rounded()
        } else {
            teleMM = 85.0
        }

        self.ultraWideFocalMM = uwMM
        self.teleActualFocalMM = teleMM

        // In Definitive & V5, expose true 24mm optical Main alongside 35mm, 48mm (2x sensor-native), and Telephoto,
        // and open the focal ruler down to true 13mm Ultra-Wide (fixing the legacy max(15, uwMM + 2) clamp!).
        let presets: [Double] = (DefinitiveEngine.isActive || PhotoEngineV5.isActive) ? [24, 35, 48, teleMM] : [28, 35, 48, teleMM]
        let stops: [Stop] = presets.map { mm in
            if let tele = teleDevice, abs(mm - teleMM) < 1.0 {
                return Stop(id: "focal@\(Int(mm))mm", label: "\(Int(mm))", focalMM: mm, device: tele, crop: 1)
            }
            return Stop(id: "focal@\(Int(mm))mm", label: "\(Int(mm))", focalMM: mm, device: wide, crop: max(1.0, mm / Self.wideNativeFocalMM))
        }

        let frontDevice = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front)
        let front = frontDevice.map { Stop(id: $0.uniqueID, label: "24", focalMM: 24, device: $0, crop: 1) }

        let minF: Double = if DefinitiveEngine.isActive || PhotoEngineV5.isActive {
            ultraWideDevice != nil ? max(13.0, uwMM) : 24.0
        } else {
            ultraWideDevice != nil ? max(15.0, uwMM + 2.0) : 24.0
        }
        let maxF = teleDevice != nil ? min(200.0, teleMM * 2.0) : 120.0

        session.beginConfiguration()
        session.sessionPreset = .photo
        if session.canAddOutput(output) { session.addOutput(output) }
        video.alwaysDiscardsLateVideoFrames = true
        video.setSampleBufferDelegate(self, queue: videoQueue)
        if session.canAddOutput(video) { session.addOutput(video) }
        session.commitConfiguration()

        DispatchQueue.main.async {
            self.stops = stops
            self.front = front
            self.minFocalMM = minF
            self.maxFocalMM = maxF
            self.teleFocalMM = teleMM
        }

        // Default to 24mm (1x native Main for Definitive Bayer Burst) or 35mm (legacy), or restore user's previous preset.
        let launchMM = DefinitiveEngine.isActive ? NativeZoomMapper.defaultFocalMM : Self.defaultFocalMM
        let defaultStop = stops.first { abs($0.focalMM - launchMM) < 1 } ?? stops[0]
        let initial = (stops + [front].compactMap { $0 }).first { $0.id == preferred } ?? defaultStop
        use(initial)
        session.startRunning()
        startV5MotionTrackingIfNeeded()
    }

    private func use(_ stop: Stop, formatChanged: Bool = false, request: Int? = nil, tap: TimeInterval? = nil) {
        let wantsVirtual = wantsVirtualRear(for: stop)
        let device = wantsVirtual ? virtualRear! : stop.device
        let switchingDevice = input?.device != device
        let sameStop = active == stop && !formatChanged && !switchingDevice
        if sameStop {
            if wantsVirtual, (try? device.lockForConfiguration()) != nil {
                let targetFactor = virtualZoomFactor(forFocalMM: stop.focalMM)
                if abs(device.videoZoomFactor - targetFactor) > 0.02 {
                    device.ramp(toVideoZoomFactor: targetFactor, withRate: 4.5)
                }
                device.unlockForConfiguration()
            }
            return
        }

        defer {
            DispatchQueue.main.async {
                if let request {
                    guard self.lock.withLock({ self.selection == request }) else { return }
                } else if self.selected != nil {
                    return
                }
                self.selected = self.current
            }
        }

        if switchingDevice || formatChanged {
            let new = switchingDevice ? try? AVCaptureDeviceInput(device: device) : input
            guard let new else { return fail("Couldn't open that camera.") }
            session.beginConfiguration()
            if switchingDevice {
                if let input { session.removeInput(input) }
                guard session.canAddInput(new) else {
                    if let input, session.canAddInput(input) { session.addInput(input) }
                    session.commitConfiguration()
                    return fail("Couldn't open that camera.")
                }
                session.addInput(new)
                input = new
            }
            video.automaticallyConfiguresOutputBufferDimensions = false
            // Deliver full high-resolution ISP video frames (NOT low-res preview-sized buffers)
            // so the live viewfinder stays razor-crisp at 1x and all optical/crop zoom levels!
            video.deliversPreviewSizedOutputBuffers = false
            if DefinitiveEngine.isActive {
                let sel = captureEngineV9.configureSessionPreviewAndGDC(
                    session: session, input: new, photoOutput: output, videoOutput: video, preferHighLatitudeHLG: true
                )
                lock.withLock { v9PreviewTier = sel.tier }
                Task { @MainActor in DefinitiveEngineStatus.shared.updatePreviewTier(sel.tier) }
                configureRaw(device, virtual: wantsVirtual)
                if (try? device.lockForConfiguration()) != nil {
                    if device.isFocusModeSupported(.continuousAutoFocus) { device.focusMode = .continuousAutoFocus }
                    if wantsVirtual {
                        device.setPrimaryConstituentDeviceSwitchingBehavior(.restricted, restrictedSwitchingBehaviorConditions: [.videoZoomChanged])
                    }
                    device.unlockForConfiguration()
                }
                if let uw = ultraWideDevice, uw != device, (try? uw.lockForConfiguration()) != nil {
                    if uw.isGeometricDistortionCorrectionSupported { uw.isGeometricDistortionCorrectionEnabled = true }
                    uw.unlockForConfiguration()
                }
            } else {
                let format = video.availableVideoPixelFormatTypes.contains(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
                    ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange : kCVPixelFormatType_32BGRA
                video.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: format]
                configureRaw(device, virtual: wantsVirtual)
                // Configure hardware Geometric Distortion Correction & optical switching INSIDE session configuration
                // so AVFoundation immediately activates rectilinear Ultra-Wide output on both video & still streams!
                if (try? device.lockForConfiguration()) != nil {
                    if device.isFocusModeSupported(.continuousAutoFocus) { device.focusMode = .continuousAutoFocus }
                    if device.isGeometricDistortionCorrectionSupported { device.isGeometricDistortionCorrectionEnabled = true }
                    // Explicit Display P3 color-space configuration for live viewfinder parity with RAW capture
                    // (never activates .appleLog, which is documented incompatible with RAW AVCapturePhotoOutput).
                    if device.activeFormat.supportedColorSpaces.contains(.P3_D65) {
                        device.activeColorSpace = .P3_D65
                    }
                    if PhotographicPrint.isActive, device.activeFormat.isVideoHDRSupported {
                        device.automaticallyAdjustsVideoHDREnabled = false
                        device.isVideoHDREnabled = false
                    }
                    if PhotoEngineV5.isActive {
                        // Applied cleanly below via applyV5ShutterPolicy after session commit!
                        device.activeMaxExposureDuration = .invalid
                    } else if let maxS = PhotoEngineV4.AcquisitionConfig.controlledMaxExposureSeconds {
                        device.activeMaxExposureDuration = CMTime(seconds: maxS, preferredTimescale: 1_000_000)
                    } else {
                        device.activeMaxExposureDuration = .invalid
                    }
                    if wantsVirtual {
                        device.setPrimaryConstituentDeviceSwitchingBehavior(.restricted, restrictedSwitchingBehaviorConditions: [.videoZoomChanged])
                    }
                    device.unlockForConfiguration()
                }
                if let uw = ultraWideDevice, uw != device, (try? uw.lockForConfiguration()) != nil {
                    if uw.isGeometricDistortionCorrectionSupported { uw.isGeometricDistortionCorrectionEnabled = true }
                    uw.unlockForConfiguration()
                }
            }
            session.commitConfiguration()
            if wantsVirtual, !proRAWActive {
                // Fall back to physical device for this switch without permanently destroying virtualRear!
                return use(Stop(id: stop.id, label: stop.label, focalMM: stop.focalMM, device: stop.device, crop: max(1.0, stop.focalMM / max(nativeFocalMM(for: stop.device), 1.0))),
                           formatChanged: true, request: request, tap: tap)
            }
            if let c = video.connection(with: .video) {
                if c.isVideoMirroringSupported { c.automaticallyAdjustsVideoMirroring = false; c.isVideoMirrored = stop.isFront }
                if c.isVideoRotationAngleSupported(90) { c.videoRotationAngle = 90 }
            }
        }

        if wantsVirtual, (try? device.lockForConfiguration()) != nil {
            let targetFactor = virtualZoomFactor(forFocalMM: stop.focalMM)
            if !switchingDevice && !formatChanged && abs(device.videoZoomFactor - targetFactor) > 0.02 {
                device.ramp(toVideoZoomFactor: targetFactor, withRate: 4.5)
            } else {
                if device.isRampingVideoZoom { device.cancelVideoZoomRamp() }
                device.videoZoomFactor = targetFactor
            }
            device.unlockForConfiguration()
        }

        let nativeMM = stop.isFront ? 24.0 : nativeFocalMM(for: stop.device)
        let currentMM: Double = lock.withLock {
            if !stop.isFront, request == nil, !formatChanged, switchingDevice {
                return lockedFocalMM
            }
            return stop.focalMM
        }
        let resolvedCrop = wantsVirtual ? 1.0 : max(1.0, currentMM / max(nativeMM, 1.0))
        let resolvedStop = stop.isFront ? stop : Stop(
            id: stop.id, label: "\(Int(currentMM.rounded()))", focalMM: currentMM, device: stop.device, crop: resolvedCrop
        )

        active = resolvedStop
        usesVirtualRear = wantsVirtual
        lock.withLock {
            _crop = resolvedCrop
            _activeLensNativeMM = nativeMM
            lockedFrontActive = stop.isFront
            lockedActiveDevice = device
            _usesVirtualRear = wantsVirtual
            if !stop.isFront { lockedFocalMM = currentMM }
            zoomStarted = tap
            if switchingDevice || formatChanged {
                generation += 1
                pendingSnapRequest = nil
                lastVFAnchor = nil
                lastFocusTap = nil
                CinemaEngine.resetViewfinderPrep()
                if DefinitiveEngine.isActive {
                    captureEngineV9.resetForLensOrSessionChange()
                    let activeLook = DefinitiveLookID.resolve(_filter) ?? .defaultLook
                    DefinitiveGradingEngine.notifyLensOrGenerationChange(newGeneration: generation, look: activeLook)
                }
            }
            _analyzeExposure = adaptiveBias
        }
        if switchingDevice || formatChanged {
            setBias(device, initialBias())
            prepareSettings(resolvedStop)
        }
        if DefinitiveEngine.isActive {
            let cal = DefinitiveCaptureEngine.readCalibration(
                device: device, ultraWideFocalMM: ultraWideFocalMM, wideNativeFocalMM: Self.wideNativeFocalMM,
                teleNativeFocalMM: teleActualFocalMM,
                virtualWideFactor: wantsVirtual ? virtualWideFactor : 1.0,
                virtualTeleFactor: wantsVirtual ? virtualTeleFactor : nil
            )
            let w = captureEngineV9.evaluateWorldState(
                requestedFocalMM: resolvedStop.focalMM,
                actualConstituent: DefinitiveCaptureEngine.constituentTag(for: device),
                videoZoomFactor: Double(device.videoZoomFactor),
                softwareCrop: resolvedCrop,
                is48MPReadout: false,
                calibration: cal,
                aperture: max(1.4, Double(device.lensAperture)),
                exposureSec: max(1e-5, device.exposureDuration.seconds),
                iso: max(25.0, device.iso),
                focusModeRaw: device.focusMode.rawValue,
                isAdjustingFocus: device.isAdjustingFocus,
                lensPosition: device.lensPosition
            )
            let (cap, _) = CapturePolicyPlanner.computeShutterCeiling(world: w, userIntent: .standardHandheld)
            captureEngineV9.applyShutterCeiling(on: device, ceilingSeconds: cap, force: true)
        } else if PhotoEngineV5.isActive {
            applyV5ShutterPolicy(on: device, focalMM: resolvedStop.focalMM, force: true)
        }
        publishFormat(resolvedStop)
        let flash = output.supportedFlashModes.contains(.on)
        let matchedPreset = stops.first { abs($0.focalMM - resolvedStop.focalMM) < 0.6 }
        let shouldSyncFocal = request != nil || formatChanged || switchingDevice
        DispatchQueue.main.async {
            self.current = stop.isFront ? stop : matchedPreset
            self.isFrontActive = stop.isFront
            if !stop.isFront, shouldSyncFocal { self.focalMM = resolvedStop.focalMM }
            self.activeLensTag = stop.isFront ? "FRONT" : Self.lensTag(forFocalMM: resolvedStop.focalMM, teleMM: self.teleFocalMM)
            self.flashAvailable = flash
        }
    }

    private func prepareSettings(_ stop: Stop) {
        // AVFoundation does not support passing AVCapturePhotoBracketSettings to setPreparedPhotoSettingsArray.
        let s = makeSettings(stop, size48: wants48(stop), flash: false)
        guard !(s is AVCapturePhotoBracketSettings) else { return }
        output.setPreparedPhotoSettingsArray([s]) { ok, err in
            if !ok { Self.log.error("prepare failed: \(err?.localizedDescription ?? "?", privacy: .public)") }
        }
    }

    private func publishFormat(_ stop: Stop) {
        let label = formatLabel(stop)
        DispatchQueue.main.async { self.format = label }
    }

    private func formatLabel(_ stop: Stop) -> String {
        let hasBayer = output.availableRawPhotoPixelFormatTypes.contains(where: AVCapturePhotoOutput.isBayerRAWPixelFormat)
        let name: String
        if DefinitiveEngine.isActive && !usesVirtualRear && hasBayer && output.maxBracketedCapturePhotoCount >= 2 && mode != .proRAW48 {
            name = "BAYER 6×"
        } else if proRAWActive {
            name = (mode == .proRAW48 && dims48 != nil) ? "ProRAW 48" : "ProRAW"
        } else if hasBayer {
            name = mode.bayerBurst ? "PURE RAW" : "RAW"
        } else {
            name = "HEIC"
        }
        var label = name
        if mode == .proRAW48, proRAWActive, dims48 == nil { label += " · no 48" }
        if mode.proRAW, !proRAWActive { label += " · no ProRAW" }
        return label
    }

    private func configureRaw(_ d: AVCaptureDevice, virtual: Bool) {
        let mode = self.mode
        let hasBayerInitial = output.availableRawPhotoPixelFormatTypes.contains(where: AVCapturePhotoOutput.isBayerRAWPixelFormat)
        let enableProRAW = output.isAppleProRAWSupported && (mode.proRAW || !hasBayerInitial)
        if output.isAppleProRAWEnabled != enableProRAW { output.isAppleProRAWEnabled = enableProRAW }
        let rawTypes = output.availableRawPhotoPixelFormatTypes
        let hasBayer = rawTypes.contains(where: AVCapturePhotoOutput.isBayerRAWPixelFormat)
        proRAWActive = output.isAppleProRAWEnabled
            && rawTypes.contains(where: AVCapturePhotoOutput.isAppleProRAWPixelFormat)
        let isExplicitBayerBurst = !proRAWActive && hasBayer && mode.bayerBurst
        let isDefinitiveBayerCapable = DefinitiveEngine.isActive && !virtual && hasBayer
            && output.maxBracketedCapturePhotoCount >= 2 && mode != .proRAW48
        let bayerBurstConfigured = isExplicitBayerBurst || isDefinitiveBayerCapable
        let dims = d.activeFormat.supportedMaxPhotoDimensions
        func mp(_ x: CMVideoDimensions) -> Int { Int(x.width) * Int(x.height) }
        dims12 = dims.filter { mp($0) <= 14_000_000 }.max { mp($0) < mp($1) }
            ?? dims.min { mp($0) < mp($1) }
        let allow48MPDims = proRAWActive && !virtual && (!DefinitiveEngine.isActive || mode == .proRAW48)
        dims48 = allow48MPDims ? dims.filter { mp($0) >= 40_000_000 }.max { mp($0) < mp($1) } : nil
        if let maximum = dims48 ?? dims12, (output.maxPhotoDimensions.width != maximum.width || output.maxPhotoDimensions.height != maximum.height) {
            output.maxPhotoDimensions = maximum
        }
        let priority: AVCapturePhotoOutput.QualityPrioritization = (isExplicitBayerBurst && !proRAWActive) ? .speed : .quality
        if output.maxPhotoQualityPrioritization != priority { output.maxPhotoQualityPrioritization = priority }
        // CRITICAL iOS rule: AVCapturePhotoBracketSettings requires ZSL & Responsive Capture disabled!
        if output.isZeroShutterLagSupported { output.isZeroShutterLagEnabled = !bayerBurstConfigured }
        if output.isResponsiveCaptureSupported { output.isResponsiveCaptureEnabled = !bayerBurstConfigured }
        // Never allow Fast Capture Prioritization to degrade Deep Fusion / Photonic Engine optical texture!
        if output.isFastCapturePrioritizationSupported, output.isFastCapturePrioritizationEnabled {
            output.isFastCapturePrioritizationEnabled = false
        }
        // CRITICAL iOS rule: isDepthDataDeliveryEnabled MUST stay disabled for Bayer RAW bursts and 48MP formats!
        let is48MPConfigured = (dims48 != nil) && (mode == .proRAW48 || !DefinitiveEngine.isActive)
        let wantsDepth = DefinitiveEngine.isActive && CapturePolicyPlanner.shouldEnablePhotoOutputDepthDelivery(
            outputSupportsDepth: output.isDepthDataDeliverySupported,
            bayerBurstConfigured: bayerBurstConfigured,
            is48MPConfigured: is48MPConfigured
        )
        if output.isDepthDataDeliveryEnabled != wantsDepth {
            output.isDepthDataDeliveryEnabled = wantsDepth
        }
        Self.log.info("configureRaw dev=\(d.deviceType.rawValue, privacy: .public) virtual=\(virtual) bayer=\(hasBayer) proRAW=\(self.proRAWActive) maxBracket=\(self.output.maxBracketedCapturePhotoCount) bayerBurstCfg=\(bayerBurstConfigured) depthSupported=\(self.output.isDepthDataDeliverySupported) depthEnabled=\(self.output.isDepthDataDeliveryEnabled)")
        if mode.proRAW, !proRAWActive {
            Self.log.error("fallback: no ProRAW on \(d.localizedName, privacy: .public), shooting \(hasBayer ? "Bayer RAW" : "HEIC", privacy: .public)")
        }
    }

    // MARK: - Exposure (Leica M11 Highlight-Weighted Metering)

    private func initialBias() -> Float {
        biasVote = 0; biasStreak = 0
        // Pure Bayer RAW starts -1.0 EV ETTR for full sensor highlight headroom;
        // ProRAW starts neutral 0.0 EV (zero shadow-noise penalty indoors/night) and steps down smoothly
        // up to -1.0 EV ONLY when live highlights threaten to clip!
        return shootsBayer ? -Float(Look.rawCompensation) : 0
    }

    private var shootsBayer: Bool {
        !proRAWActive && output.availableRawPhotoPixelFormatTypes.contains(where: AVCapturePhotoOutput.isBayerRAWPixelFormat)
    }
    /// Leica M11 Live Highlight-Weighted Metering runs on BOTH ProRAW and Bayer RAW rear captures
    /// so bright sunlit walls, clouds, and skies never clip in the ADC before CinemaEngine!
    private var adaptiveBias: Bool {
        guard let active, !active.isFront else { return false }
        // V5 keeps ProRAW at 0.0 EV bias by default (preserving shadow SNR & avoiding forced negative bias);
        // Bayer RAW retains -1.0 EV ETTR adaptive protection.
        if DefinitiveEngine.isActive || PhotoEngineV5.isActive { return shootsBayer }
        let allowProRAW = proRAWActive && !PhotoEngineV4.AcquisitionConfig.disableProRAWAdaptiveBias
        return allowProRAW || shootsBayer
    }

    private func updateBias(highlightShare: Double, peak: Double) {
        guard adaptiveBias, let d = input?.device else { return }
        let vote: Int
        if highlightShare > 0.015 || (highlightShare > 0.004 && peak >= 0.992) {
            vote = -1
        } else if highlightShare < 0.002 && peak < 0.86 {
            vote = 1
        } else {
            vote = 0
        }
        biasStreak = vote == biasVote ? biasStreak + 1 : 1
        biasVote = vote
        guard vote != 0, biasStreak >= 3 else { return }
        let now = lock.withLock { _bias }
        let minBias: Float = shootsBayer ? -5.0 / 3.0 : -1.0
        let next = min(0, max(minBias, now + Float(vote) / 3))
        guard abs(next - now) > 0.01 else { return }
        biasStreak = 0
        setBias(d, next)
    }

    private func setBias(_ d: AVCaptureDevice, _ bias: Float) {
        guard (try? d.lockForConfiguration()) != nil else { return }
        let b = min(max(d.minExposureTargetBias, bias), d.maxExposureTargetBias)
        d.setExposureTargetBias(b)
        d.unlockForConfiguration()
        lock.withLock { _bias = b }
    }

    // MARK: - Session health

    private var observers: [NSObjectProtocol] = []
    private func observeSession() {
        guard observers.isEmpty else { return }
        let nc = NotificationCenter.default
        observers.append(nc.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: nil) { [weak self] n in
            let err = n.userInfo?[AVCaptureSessionErrorKey] as? AVError
            Self.log.error("session runtime error \(err?.localizedDescription ?? "?", privacy: .public)")
            self?.queue.asyncAfter(deadline: .now() + 0.5) { self?.session.startRunning() }
        })
        observers.append(nc.addObserver(forName: AVCaptureSession.interruptionEndedNotification, object: session, queue: nil) { [weak self] _ in
            self?.resume()
        })
    }

    private static func freeSpaceMB() -> Int? {
        let now = ProcessInfo.processInfo.systemUptime
        if let hit = freeSpaceLock.withLock({ cachedFreeSpace }), now - hit.time < 30.0 {
            return hit.mb
        }
        let v = try? URL.documentsDirectory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        guard let mb = v?.volumeAvailableCapacityForImportantUsage.map({ Int($0 / 1_048_576) }) else { return nil }
        freeSpaceLock.withLock { cachedFreeSpace = (mb, now) }
        return mb
    }

    private static func fourCC(_ t: OSType) -> String {
        String(bytes: [24, 16, 8, 0].map { UInt8(truncatingIfNeeded: t >> $0) }, encoding: .ascii) ?? "\(t)"
    }

    private func fail(_ message: String) {
        DispatchQueue.main.async { self.error = message }
    }

    fileprivate static let log = Logger(subsystem: "bettercam", category: "capture")

    private static func zoom(_ d: AVCaptureDevice, relativeTo wide: AVCaptureDevice) -> Double {
        func halfTan(_ x: AVCaptureDevice) -> Double { tan(Double(x.activeFormat.videoFieldOfView) * .pi / 360) }
        return halfTan(wide) / halfTan(d)
    }

    // MARK: - AVCapturePhotoCaptureDelegate

    func photoOutput(_ output: AVCapturePhotoOutput, willCapturePhotoFor resolvedSettings: AVCaptureResolvedPhotoSettings) {
        let id = resolvedSettings.uniqueID
        let shouldPulseShutter: Bool = lock.withLock {
            guard let request = pending[id] else { return true }
            // Fire shutter flash/haptic strictly ONCE per capture request (even on 4-frame Bayer bursts!)
            guard pulsedShutters.insert(id).inserted else { return false }
            if Diagnostics.enabled,
               let frame = diagnosticFrame,
               frame.generation == request.generation,
               ProcessInfo.processInfo.systemUptime - frame.uptime < 1.25 {
                diagnosticFrames[id] = frame
            }
            return !request.isSport || request.isSportGroupPrimary
        }
        if shouldPulseShutter {
            DispatchQueue.main.async { self.shutterCount += 1 }
        }
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didCapturePhotoFor resolvedSettings: AVCaptureResolvedPhotoSettings) {
        let now = ProcessInfo.processInfo.systemUptime
        let id = resolvedSettings.uniqueID
        if let request = lock.withLock({ sensorTimes[id] = now; return pending[id] }) {
            Self.log.info("capture \(id) request to sensor callback \((now - request.requested) * 1000) ms")
        }
        if DefinitiveEngine.isActive {
            queue.async { [weak self] in
                guard let self, let dev = self.input?.device else { return }
                self.captureEngineV9.restoreContinuousAutoExposure(on: dev)
            }
        }
    }

    private func buildV9Provenance(
        meta: V9PendingCaptureMeta,
        exif: [String: Any]?,
        dims: CMVideoDimensions,
        rawDelivered: Bool
    ) -> CaptureProvenanceV9 {
        let expT = (exif?[kCGImagePropertyExifExposureTime as String] as? NSNumber)?.doubleValue
        let isoArr = exif?[kCGImagePropertyExifISOSpeedRatings as String] as? [Any]
        let isoVal = (isoArr?.first as? NSNumber)?.floatValue
        let fNum = (exif?[kCGImagePropertyExifFNumber as String] as? NSNumber)?.floatValue
        let dz = (exif?[kCGImagePropertyExifDigitalZoomRatio as String] as? NSNumber)?.doubleValue
        let tier = lock.withLock { v9PreviewTier }
        let delivered = DeliveredPhotoMetadata(
            rawDelivered: rawDelivered,
            deliveredWidth: Int(dims.width),
            deliveredHeight: Int(dims.height),
            exifExposureTimeSec: expT,
            exifISO: isoVal,
            exifFNumber: fNum,
            exifDigitalZoomRatio: dz
        )
        return CaptureProvenanceBuilder.build(
            plan: meta.plan,
            world: meta.world,
            afWaitMs: meta.afWaitMs,
            afSettledAtShutter: meta.afSettledAtShutter,
            previewTier: tier,
            delivered: delivered
        )
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        let id = photo.resolvedSettings.uniqueID
        let callback = ProcessInfo.processInfo.systemUptime
        let (request, sensor) = lock.withLock { (pending[id], sensorTimes[id]) }
        guard let p = request else { return }

        // Multi-frame Bayer RAW Burst (Option A): collect all N raw pixelBuffers cleanly, serialize DNG only for frame 0,
        // then align & merge linearly on Metal GPU for zero Deep Fusion crunch + 2x cleaner shadows!
        if p.bayerBurstCount > 1 {
            handleBayerBurstFrame(id: id, p: p, photo: photo, error: error, callback: callback)
            return
        }

        // Paired RAW + same-moment Apple processed companion capture (V5 Final):
        // Collect BOTH callbacks for the same uniqueID cleanly before delivering to Library/QualityGate!
        if p.expectsPairedCompanion {
            handlePairedPhotoCallback(id: id, p: p, sensor: sensor, photo: photo, error: error, callback: callback)
            return
        }

        let (preview, frame, printCapture, v9Meta) = lock.withLock {
            (shutterPreviews.removeValue(forKey: id), diagnosticFrames.removeValue(forKey: id),
             printCaptures.removeValue(forKey: id), v9PendingMeta.removeValue(forKey: id))
        }
        guard error == nil, let data = photo.fileDataRepresentation() else {
            if let gid = p.sportGroupID {
                finishSportGroupMember(groupID: gid, photoID: id, data: nil, shot: nil)
                return
            }
            return fail("The photo couldn't be captured: \(error?.localizedDescription ?? "no image data"). Try again.")
        }
        let delivered = ProcessInfo.processInfo.systemUptime
        if let sensor {
            Self.log.info("capture \(id) sensor callback to processing callback \((callback - sensor) * 1000) ms, DNG serialization \((delivered - callback) * 1000) ms")
        }
        let exif = photo.metadata[kCGImagePropertyExifDictionary as String] as? [String: Any]
        let dng = photo.metadata[kCGImagePropertyDNGDictionary as String] as? [String: Any]
        let dims = photo.isRawPhoto ? photo.resolvedSettings.rawPhotoDimensions : photo.resolvedSettings.photoDimensions
        let mp = Double(dims.width) * Double(dims.height) / 1e6
        let format = photo.pixelBuffer.map(CVPixelBufferGetPixelFormatType)
        let isProRAW = photo.isRawPhoto && (format.map(AVCapturePhotoOutput.isAppleProRAWPixelFormat)
            ?? (dng.map { $0["CFAPlaneColor"] == nil } ?? p.proRAW))
        let rawOri = (photo.metadata[kCGImagePropertyOrientation as String] as? NSNumber)?.uint32Value
        let depthTexture: MTLTexture? = photo.depthData.flatMap { depthData in
            DepthTextureConverter.makeNormalizedDepthTexture(from: depthData, exifOrientation: rawOri)
        }
        func s(_ v: Any?) -> String { v.map { String(describing: $0).filter { !$0.isWhitespace } } ?? "?" }
        let line = [
            "capture", p.request, p.label, "lens=" + s(exif?[kCGImagePropertyExifLensModel as String]),
            "raw=\(photo.isRawPhoto)", "proRAW=\(isProRAW)", "fourCC=\(format.map(Self.fourCC) ?? "?")",
            "resolved=\(dims.width)x\(dims.height)", "crop=\(p.crop)", "photoPTS=\(photo.timestamp.seconds)",
            String(format: "%.1fMP", mp / (p.crop * p.crop)),
            "ISO=" + s(exif?[kCGImagePropertyExifISOSpeedRatings as String]), "t=" + s(exif?[kCGImagePropertyExifExposureTime as String]),
            "bias=" + s(exif?[kCGImagePropertyExifExposureBiasValue as String]), "baseline=" + s(dng?["BaselineExposure"]),
            "orientation=" + s(photo.metadata[kCGImagePropertyOrientation as String]),
            "depth=" + (depthTexture.map { "\($0.width)x\($0.height)" } ?? "none"),
            "bytes=\(data.count)", String(format: "latency=%.2fs", (delivered - p.pressed)),
            String(format: "mem=%.0fMB", Look.footprintMB()), "flash=\(photo.resolvedSettings.isFlashEnabled)",
        ].joined(separator: " ")
        Self.log.info("\(line, privacy: .public)")

        var mismatch: String?
        if p.proRAW, !isProRAW { mismatch = "ProRAW was requested but the camera delivered \(photo.isRawPhoto ? "Bayer RAW" : "HEIC")" }
        else if p.proRAW, p.size48, mp < 40 { mismatch = "48 MP ProRAW was requested but the camera delivered \(String(format: "%.0f", mp)) MP" }
        else if p.proRAW, !p.size48, mp > 14 { mismatch = "12 MP ProRAW was requested but the camera delivered \(String(format: "%.0f", mp)) MP" }
        if let mismatch {
            Self.log.error("MISMATCH \(mismatch, privacy: .public)")
            fail("\(mismatch). The photo was saved as delivered.")
        }
        guard let onCapture else { return }
        var shot = Shot(ext: photo.isRawPhoto ? "dng" : "heic", crop: p.crop, filter: p.filter,
                        exposure: p.exposure, captureID: id, delivered: delivered, preview: preview,
                        vfAnchor: p.vfAnchor, focusPoint: p.focusPoint, printCapture: printCapture,
                        depthTexture: depthTexture, padTone: p.padTone, padColor: p.padColor)
        if let v9Meta {
            shot.captureProvenanceV9 = buildV9Provenance(meta: v9Meta, exif: exif, dims: dims, rawDelivered: photo.isRawPhoto)
        }
        if Diagnostics.enabled {
            var info: [String: Any] = ["captureID": id, "request": p.request, "stop": p.label, "crop": p.crop,
                "mode": p.mode.rawValue, "filter": p.filter, "userEV": p.exposure, "proRAWRequested": p.proRAW,
                "size48Requested": p.size48, "deliveredProRAW": isProRAW, "delivered": "\(dims.width)x\(dims.height)",
                "photoPTS": photo.timestamp.seconds, "orientation": Diagnostics.plain(photo.metadata[kCGImagePropertyOrientation as String]),
                "stillExif": Diagnostics.plain(exif), "stillDNG": Diagnostics.plain(dng?.filter { !["ProfileHueSatMapData1", "ProfileHueSatMapData2", "ProfileLookTableData", "ProfileToneCurve", "DNGPrivateData"].contains($0.key) }),
                "deviceAtRequest": Diagnostics.plain(p.device),
                "timings": ["pressed": p.pressed, "requested": p.requested, "sensor": sensor ?? -1, "processed": callback, "delivered": delivered]]
            if let frame {
                info["preview"] = Diagnostics.plain(frame.info)
                info["previewPTS"] = frame.pts
                info["previewAgeSeconds"] = photo.timestamp.seconds - frame.pts
            }
            shot.diagnostic = Diagnostics.Capture(frame: frame, info: info)
        }
        if let gid = p.sportGroupID {
            finishSportGroupMember(groupID: gid, photoID: id, data: data, shot: shot)
            return
        }
        lock.withLock { _ = writing.insert(id) }
        Task {
            await onCapture(shot, data)
            lock.withLock { _ = writing.remove(id) }
            updateBusy()
        }
    }

    private func finishSportGroupMember(groupID: Int64, photoID: Int64, data: Data?, shot: Shot?) {
        let finalized: (shot: Shot, primaryData: Data)? = lock.withLock {
            guard var group = sportHeroGroups[groupID] else { return nil }
            guard group.reportedIDs.insert(photoID).inserted else { return nil }
            group.finishedCount += 1
            if let data {
                group.candidates.append(data)
            }
            if group.firstShot == nil, let shot {
                group.firstShot = shot
            } else if var existing = group.firstShot, existing.preview == nil, let preview = shot?.preview {
                existing = Shot(
                    ext: existing.ext, crop: existing.crop, filter: existing.filter, exposure: existing.exposure,
                    captureID: existing.captureID, delivered: existing.delivered, preview: preview,
                    vfAnchor: existing.vfAnchor, sportMotion: existing.sportMotion, diagnostic: existing.diagnostic,
                    padTone: existing.padTone, padColor: existing.padColor
                )
                group.firstShot = existing
            }
            if group.finishedCount < group.expectedCount {
                sportHeroGroups[groupID] = group
                return nil
            }
            sportHeroGroups.removeValue(forKey: groupID)
            guard var primaryShot = group.firstShot, let primaryData = group.candidates.first else {
                return nil
            }
            var motion = group.motion
            motion.heroCandidates = group.candidates
            primaryShot.sportMotion = motion
            return (primaryShot, primaryData)
        }
        guard let finalized, let onCapture else { return }
        let cid = finalized.shot.captureID
        lock.withLock { _ = writing.insert(cid) }
        Task {
            await onCapture(finalized.shot, finalized.primaryData)
            lock.withLock { _ = writing.remove(cid) }
            updateBusy()
        }
    }

    private func handleBayerBurstFrame(id: Int64, p: Pending, photo: AVCapturePhoto, error: Error?, callback: TimeInterval) {
        let isFirstFrame: Bool = lock.withLock {
            bayerBurstGroups[id]?.frames.isEmpty ?? true
        }
        var rawFrame: BayerBurstEngine.RawFrame? = nil
        var firstShot: Shot? = nil
        if error == nil, let pb = photo.pixelBuffer {
            let dngData = isFirstFrame ? photo.fileDataRepresentation() : nil
            if !isFirstFrame || dngData != nil {
                rawFrame = BayerBurstEngine.RawFrame(pixelBuffer: pb, dngData: dngData)
                if isFirstFrame {
                    let (preview, printCapture, v9Meta) = lock.withLock {
                        (shutterPreviews.removeValue(forKey: id), printCaptures.removeValue(forKey: id), v9PendingMeta.removeValue(forKey: id))
                    }
                    var s = Shot(
                        ext: "dng", crop: p.crop, filter: p.filter, exposure: p.exposure,
                        captureID: id, delivered: ProcessInfo.processInfo.systemUptime,
                        preview: preview, vfAnchor: p.vfAnchor, focusPoint: p.focusPoint,
                        printCapture: printCapture, padTone: p.padTone, padColor: p.padColor
                    )
                    if let v9Meta {
                        let exif = photo.metadata[kCGImagePropertyExifDictionary as String] as? [String: Any]
                        let dims = photo.resolvedSettings.rawPhotoDimensions
                        s.captureProvenanceV9 = buildV9Provenance(meta: v9Meta, exif: exif, dims: dims, rawDelivered: photo.isRawPhoto)
                    }
                    firstShot = s
                }
            }
        }
        let completed: BayerBurstGroup? = lock.withLock {
            guard var group = bayerBurstGroups[id] else { return nil }
            group.receivedCount += 1
            if let rawFrame { group.frames.append(rawFrame) }
            if group.firstShot == nil, let firstShot { group.firstShot = firstShot }
            if group.receivedCount < group.expectedCount {
                bayerBurstGroups[id] = group
                return nil
            }
            bayerBurstGroups.removeValue(forKey: id)
            return group
        }
        if let completed {
            finalizeBayerBurst(id: id, group: completed)
        }
    }

    private func finalizeBayerBurst(id: Int64, group: BayerBurstGroup) {
        guard let shot = group.firstShot, !group.frames.isEmpty, let onCapture else {
            fail("The photo couldn't be captured. Try again.")
            return
        }
        let frames = group.frames
        let burstISO = shot.captureProvenanceV9?.actualISO
        lock.withLock { _ = writing.insert(id) }
        Task {
            let mergedData: Data? = await Task.detached(priority: .userInitiated) {
                BayerBurstEngine.merge(frames: frames, iso: burstISO)
            }.value
            if let mergedData {
                await onCapture(shot, mergedData)
            } else {
                self.fail("The photo couldn't be merged. Try again.")
            }
            self.lock.withLock { _ = self.writing.remove(id) }
            self.updateBusy()
        }
    }

    private func handlePairedPhotoCallback(
        id: Int64, p: Pending, sensor: TimeInterval?, photo: AVCapturePhoto, error: Error?, callback: TimeInterval
    ) {
        let delivered = ProcessInfo.processInfo.systemUptime
        let fileData = (error == nil) ? photo.fileDataRepresentation() : nil
        let dims = photo.isRawPhoto ? photo.resolvedSettings.rawPhotoDimensions : photo.resolvedSettings.photoDimensions
        let rawOri = (photo.metadata[kCGImagePropertyOrientation as String] as? NSNumber)?.uint32Value
        let extractedDepth: MTLTexture? = (error == nil) ? photo.depthData.flatMap { depthData in
            DepthTextureConverter.makeNormalizedDepthTexture(from: depthData, exifOrientation: rawOri)
        } : nil

        let readyToFinalize: PairedCaptureBuffer? = lock.withLock {
            var buf = pairedBuffers[id] ?? PairedCaptureBuffer()
            if buf.preview == nil, let pr = shutterPreviews.removeValue(forKey: id) { buf.preview = pr }
            if buf.frame == nil, let fr = diagnosticFrames.removeValue(forKey: id) { buf.frame = fr }
            if buf.printCapture == nil, let pc = printCaptures.removeValue(forKey: id) { buf.printCapture = pc }
            if buf.depthTexture == nil, let dt = extractedDepth { buf.depthTexture = dt }

            if photo.isRawPhoto {
                buf.rawReceived = true
                if let fileData {
                    let exif = photo.metadata[kCGImagePropertyExifDictionary as String] as? [String: Any]
                    let dng = photo.metadata[kCGImagePropertyDNGDictionary as String] as? [String: Any]
                    let format = photo.pixelBuffer.map(CVPixelBufferGetPixelFormatType)
                    buf.rawData = fileData
                    buf.rawDims = dims
                    buf.rawExif = exif
                    buf.rawDNG = dng
                    buf.rawOrientation = photo.metadata[kCGImagePropertyOrientation as String]
                    buf.rawIsProRAW = format.map(AVCapturePhotoOutput.isAppleProRAWPixelFormat)
                        ?? (dng.map { $0["CFAPlaneColor"] == nil } ?? p.proRAW)
                    buf.rawPhotoPTS = photo.timestamp.seconds
                    buf.rawFormatFourCC = format.map(Self.fourCC) ?? "?"
                    buf.rawDelivered = delivered
                    buf.rawCallback = callback
                    buf.rawFlashEnabled = photo.resolvedSettings.isFlashEnabled
                }
            } else {
                buf.companionReceived = true
                if let fileData {
                    buf.companionData = fileData
                    buf.companionDims = dims
                    // Inspect magic bytes to distinguish HEIC (`ftyp`) from JPEG (`FF D8`) reliably
                    let isJPEG = fileData.count >= 2 && fileData[0] == 0xFF && fileData[1] == 0xD8
                    buf.companionExt = isJPEG ? "jpg" : "heic"
                }
            }

            if buf.rawReceived && buf.companionReceived && !buf.deliveredToLibrary {
                buf.deliveredToLibrary = true
                pairedBuffers[id] = buf
                return buf
            }
            pairedBuffers[id] = buf
            return nil
        }

        if let finalized = readyToFinalize {
            deliverPairedCapture(id: id, p: p, sensor: sensor, buf: finalized)
        }
    }

    private func deliverPairedCapture(id: Int64, p: Pending, sensor: TimeInterval?, buf: PairedCaptureBuffer) {
        guard let onCapture else { return }
        let primaryData: Data
        let primaryExt: String
        let deliveredDims: CMVideoDimensions
        if let rawData = buf.rawData {
            primaryData = rawData
            primaryExt = "dng"
            deliveredDims = buf.rawDims ?? CMVideoDimensions(width: 0, height: 0)
        } else if let compData = buf.companionData {
            primaryData = compData
            primaryExt = buf.companionExt ?? "heic"
            deliveredDims = buf.companionDims ?? CMVideoDimensions(width: 0, height: 0)
        } else {
            fail("The photo couldn't be captured (neither RAW nor processed companion delivered). Try again.")
            return
        }

        let compDimsStr = buf.companionDims.map { "\($0.width)x\($0.height)" }
        let deliveredAt = buf.rawDelivered > 0 ? buf.rawDelivered : ProcessInfo.processInfo.systemUptime
        Self.log.info("paired capture \(id) raw=\(buf.rawData != nil) (\(deliveredDims.width)x\(deliveredDims.height)) proRAW=\(buf.rawIsProRAW) companion=\(buf.companionData != nil) (\(compDimsStr ?? "none", privacy: .public)) latency=\(String(format: "%.2fs", deliveredAt - p.pressed))")

        var shot = Shot(
            ext: primaryExt, crop: p.crop, filter: p.filter, exposure: p.exposure,
            captureID: id, delivered: deliveredAt, preview: buf.preview,
            vfAnchor: p.vfAnchor, focusPoint: p.focusPoint,
            companionData: buf.companionData,
            companionExt: buf.companionExt,
            companionDimensions: compDimsStr,
            captureSnapshot: p.captureSnapshot,
            printCapture: buf.printCapture,
            depthTexture: buf.depthTexture,
            padTone: p.padTone,
            padColor: p.padColor
        )
        if let v9Meta = lock.withLock({ v9PendingMeta.removeValue(forKey: id) }) {
            shot.captureProvenanceV9 = buildV9Provenance(meta: v9Meta, exif: buf.rawExif, dims: deliveredDims, rawDelivered: buf.rawData != nil)
        }
        if Diagnostics.enabled {
            var info: [String: Any] = [
                "captureID": id, "request": p.request, "stop": p.label, "crop": p.crop,
                "mode": p.mode.rawValue, "filter": p.filter, "userEV": p.exposure,
                "proRAWRequested": p.proRAW, "size48Requested": p.size48,
                "deliveredProRAW": buf.rawIsProRAW,
                "delivered": "\(deliveredDims.width)x\(deliveredDims.height)",
                "deliveredRawDimensions": buf.rawDims.map { "\($0.width)x\($0.height)" } ?? "none",
                "deliveredCompanionDimensions": compDimsStr ?? "none",
                "deliveredCompanionExt": buf.companionExt ?? "none",
                "pairedCaptureDelivered": (buf.rawData != nil && buf.companionData != nil),
                "photoPTS": buf.rawPhotoPTS,
                "orientation": Diagnostics.plain(buf.rawOrientation),
                "stillExif": Diagnostics.plain(buf.rawExif),
                "stillDNG": Diagnostics.plain(buf.rawDNG?.filter { !["ProfileHueSatMapData1", "ProfileHueSatMapData2", "ProfileLookTableData", "ProfileToneCurve", "DNGPrivateData"].contains($0.key) }),
                "deviceAtRequest": Diagnostics.plain(p.device),
                "captureQualityController": Diagnostics.plain(p.captureSnapshot?.diagnosticDict),
                "timings": ["pressed": p.pressed, "requested": p.requested, "sensor": sensor ?? -1, "processed": buf.rawCallback, "delivered": deliveredAt],
            ]
            if let frame = buf.frame {
                info["preview"] = Diagnostics.plain(frame.info)
                info["previewPTS"] = frame.pts
                info["previewAgeSeconds"] = buf.rawPhotoPTS - frame.pts
            }
            shot.diagnostic = Diagnostics.Capture(frame: buf.frame, info: info)
        }

        lock.withLock { _ = writing.insert(id) }
        Task {
            await onCapture(shot, primaryData)
            lock.withLock { _ = writing.remove(id) }
            updateBusy()
        }
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings, error: Error?) {
        let id = resolvedSettings.uniqueID
        let (pendingReq, sensor, unfinishedBurst, unfinishedPaired) = lock.withLock { () -> (Pending?, TimeInterval?, BayerBurstGroup?, PairedCaptureBuffer?) in
            let req = pending[id]
            let sens = sensorTimes[id]
            pending[id] = nil
            sensorTimes[id] = nil
            shutterPreviews[id] = nil
            printCaptures[id] = nil
            v9PendingMeta[id] = nil
            diagnosticFrames[id] = nil
            pulsedShutters.remove(id)
            let burst = bayerBurstGroups.removeValue(forKey: id)
            let paired = pairedBuffers.removeValue(forKey: id)
            return (req, sens, burst, paired)
        }
        if let paired = unfinishedPaired, !paired.deliveredToLibrary, let p = pendingReq {
            if paired.rawData != nil || paired.companionData != nil {
                deliverPairedCapture(id: id, p: p, sensor: sensor, buf: paired)
            } else if let error {
                fail("The photo couldn't be captured: \(error.localizedDescription). Try again.")
            }
        } else if let unfinishedBurst {
            if !unfinishedBurst.frames.isEmpty {
                finalizeBayerBurst(id: id, group: unfinishedBurst)
            } else if let error {
                fail("The photo couldn't be captured: \(error.localizedDescription). Try again.")
            }
        } else if let gid = pendingReq?.sportGroupID {
            finishSportGroupMember(groupID: gid, photoID: id, data: nil, shot: nil)
            if let error {
                let allFailed: Bool = lock.withLock {
                    guard let g = sportHeroGroups[gid] else { return false }
                    return g.candidates.isEmpty && g.finishedCount >= g.expectedCount
                }
                if allFailed { fail("The photo couldn't be captured: \(error.localizedDescription). Try again.") }
            }
        } else if let error {
            fail("The photo couldn't be captured: \(error.localizedDescription). Try again.")
        }
        updateBusy()
    }

    func captureOutput(_ output: AVCaptureOutput, didDrop sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        if !paused { previewDrops += 1 }
    }

    // MARK: - Zero-Copy Live Filtered Viewfinder (Metal GPU)

    func captureOutput(_ output: AVCaptureOutput, didOutput sb: CMSampleBuffer, from connection: AVCaptureConnection) {
        if output === audioOutput {
            if lock.withLock({ recordingActive }) { recorder.appendAudio(sb) }
            return
        }
        guard !paused, let onFrame, let pb = CMSampleBufferGetImageBuffer(sb) else { return }
        let now = ProcessInfo.processInfo.systemUptime
        if now - previewReport >= 5 {
            Self.log.debug("preview drops \(self.previewDrops) in \(now - self.previewReport) s, footprint \(Look.footprintMB()) MB")
            previewReport = now
            previewDrops = 0
        }
        let (isRec, isSportExposing, canDisplay) = lock.withLock { (recordingActive, sportExposureOpen, !previewPending) }
        guard isRec || isSportExposing || canDisplay else { previewDrops += 1; return }

        let (k, bias, ev, filter, padTone, padColor, generation, analyzeExposure, lastZoom, frontActive, liveFocalMM, activeDev, isVirtualRear) = lock.withLock {
            (_crop, Double(_bias), _exposure, _filter, _padTone, _padColor, self.generation, _analyzeExposure, _lastZoomActivity,
             lockedFrontActive, lockedFrontActive ? 24.0 : lockedFocalMM, lockedActiveDevice, _usesVirtualRear)
        }
        frameCount += 1
        // System A (Definitive) gyro-compensated block flow + periodic Vision person/animal tracking
        if DefinitiveEngine.isActive && !isSportExposing {
            captureEngineV9.ingestPreviewBuffer(
                pb,
                effectivePixelsPerRadian: 112.0 * max(13.0, liveFocalMM),
                isZooming: (now - lastZoom) < 0.35,
                now: now
            )
        } else if PhotoEngineV5.isFinalMode && !isSportExposing {
            // V5 Final cheap low-resolution preview-frame luma motion estimate (~10 Hz, <0.05 ms, zero GPU wait)
            qualityController.ingestPreviewPixelBuffer(pb, now: now)
        }
        // Poll actual AVFoundation activePrimaryConstituent using thread-safe activeDev reference
        // so HUD honestly reports the real physical lens & flags destructive digital crop zones.
        if frameCount % 6 == 0, !frontActive, let dev = activeDev {
            let actualTag: String
            let cropFlag: Bool
            if DefinitiveEngine.isActive {
                let cal = DefinitiveCaptureEngine.readCalibration(
                    device: dev, ultraWideFocalMM: ultraWideFocalMM, wideNativeFocalMM: Self.wideNativeFocalMM,
                    teleNativeFocalMM: teleActualFocalMM,
                    virtualWideFactor: isVirtualRear ? virtualWideFactor : 1.0,
                    virtualTeleFactor: isVirtualRear ? virtualTeleFactor : nil
                )
                let constituent = DefinitiveCaptureEngine.constituentTag(for: dev)
                let (_, cropEst) = NativeZoomMapper.assessFocalAndCrop(
                    requestedFocalMM: liveFocalMM, actualConstituent: constituent,
                    videoZoomFactor: Double(dev.videoZoomFactor), softwareCrop: k,
                    is48MPReadout: false, cal: cal
                )
                actualTag = constituent.rawValue
                cropFlag = cropEst.isDestructiveCrop
            } else if PhotoEngineV5.isFinalMode {
                let assess = CaptureQualityController.assessLensAndCrop(
                    device: dev, requestedFocalMM: liveFocalMM, softwareCrop: k,
                    ultraWideFocalMM: ultraWideFocalMM, wideNativeFocalMM: Self.wideNativeFocalMM,
                    teleActualFocalMM: teleActualFocalMM, virtualWideFactor: virtualWideFactor,
                    virtualTeleFactor: virtualTeleFactor
                )
                actualTag = assess.actualConstituentTag
                cropFlag = assess.isDestructiveCrop
            } else {
                let actualType = dev.activePrimaryConstituent?.deviceType ?? dev.deviceType
                switch actualType {
                case .builtInUltraWideCamera: actualTag = "UW"
                case .builtInTelephotoCamera: actualTag = "TELE"
                default:                      actualTag = "MAIN"
                }
                let teleMM = teleActualFocalMM
                let inUWTrap = (actualTag == "UW" && liveFocalMM > 15.5)
                let inMainDeadZone = (actualTag == "MAIN" && liveFocalMM > 52.0)
                let inTeleCrop = (actualTag == "TELE" && liveFocalMM > teleMM * 2.05)
                cropFlag = inUWTrap || inMainDeadZone || inTeleCrop
            }
            DispatchQueue.main.async {
                if !self.isFrontActive {
                    if self.activeLensTag != actualTag { self.activeLensTag = actualTag }
                    if self.isDigitalCropZone != cropFlag { self.isDigitalCropZone = cropFlag }
                } else if self.isDigitalCropZone {
                    self.isDigitalCropZone = false
                }
            }
            // Refresh focal- and motion-aware shutter ceiling periodically (~2 Hz) off videoQueue
            if DefinitiveEngine.isActive, frameCount % 30 == 0, !isSportExposing {
                let fNow = liveFocalMM, swC = k
                queue.async { [weak self] in
                    guard let self, let d = self.input?.device else { return }
                    let cal = DefinitiveCaptureEngine.readCalibration(
                        device: d, ultraWideFocalMM: self.ultraWideFocalMM, wideNativeFocalMM: Self.wideNativeFocalMM,
                        teleNativeFocalMM: self.teleActualFocalMM,
                        virtualWideFactor: self.usesVirtualRear ? self.virtualWideFactor : 1.0,
                        virtualTeleFactor: self.usesVirtualRear ? self.virtualTeleFactor : nil
                    )
                    let w = self.captureEngineV9.evaluateWorldState(
                        requestedFocalMM: fNow,
                        actualConstituent: DefinitiveCaptureEngine.constituentTag(for: d),
                        videoZoomFactor: Double(d.videoZoomFactor),
                        softwareCrop: swC,
                        is48MPReadout: false,
                        calibration: cal,
                        aperture: max(1.4, Double(d.lensAperture)),
                        exposureSec: max(1e-5, d.exposureDuration.seconds),
                        iso: max(25.0, d.iso),
                        focusModeRaw: d.focusMode.rawValue,
                        isAdjustingFocus: d.isAdjustingFocus,
                        lensPosition: d.lensPosition
                    )
                    let (cap, _) = CapturePolicyPlanner.computeShutterCeiling(world: w, userIntent: .standardHandheld)
                    self.captureEngineV9.applyShutterCeiling(on: d, ceilingSeconds: cap, force: false)
                }
            } else if PhotoEngineV5.isActive, frameCount % 30 == 0, !isSportExposing {
                let fNow = liveFocalMM
                queue.async { [weak self] in
                    guard let self, let d = self.input?.device else { return }
                    self.applyV5ShutterPolicy(on: d, focalMM: fNow, force: false)
                }
            }
        }

        // FAST ZERO-COPY ASYNC DEFINITIVE (V9 PRO) TWO-TIER LIVE VIEWFINDER PATH (60fps Async Metal)
        if DefinitiveEngine.isActive, !isRec, !isSportExposing {
            let v9Look = DefinitiveLookID.resolve(filter) ?? .defaultLook
            let effPadColor: Float = v9Look.isMono ? 0.0 : padColor
            let pts = CMSampleBufferGetPresentationTimeStamp(sb).seconds
            let liveEV100: Float = activeDev.map { d in
                IlluminationEstimate.computeEV100(
                    aperture: max(1.4, Double(d.lensAperture)),
                    exposureSec: max(1e-5, d.exposureDuration.seconds),
                    iso: max(25.0, Double(d.iso))
                )
            } ?? 8.0
            if let snap = lock.withLock({ () -> (id: Int64, orientation: OrientationMonitor.DeviceOrientation)? in
                guard let req = pendingSnapRequest else { return nil }
                pendingSnapRequest = nil
                return req
            }) {
                let snapUserEV = ev
                let snapBiasEV = -bias
                let snapEV = ev - bias
                previewSnapQueue.async { [weak self] in
                    guard let self else { return }
                    guard let gradedCG = DefinitiveGradingEngine.renderViewfinderSnapshot(
                        pb, look: v9Look, crop: k, exposureEV: snapUserEV, captureBiasEV: snapBiasEV, maxSide: 720,
                        padTone: padTone, padColor: effPadColor
                    ) else { return }
                    var oriented = CIImage(cgImage: gradedCG)
                    switch snap.orientation {
                    case .landscapeLeft:      oriented = oriented.oriented(.left)
                    case .landscapeRight:     oriented = oriented.oriented(.right)
                    case .portraitUpsideDown: oriented = oriented.oriented(.down)
                    case .portrait:           break
                    }
                    oriented = oriented.transformed(by: CGAffineTransform(translationX: -oriented.extent.minX, y: -oriented.extent.minY))
                    var diagnostic: Diagnostics.Frame?
                    if Diagnostics.enabled {
                        var ungradedCI = CIImage(cvPixelBuffer: pb)
                        if ungradedCI.extent.width > ungradedCI.extent.height {
                            ungradedCI = ungradedCI.oriented(.right)
                            ungradedCI = ungradedCI.transformed(by: CGAffineTransform(translationX: -ungradedCI.extent.minX, y: -ungradedCI.extent.minY))
                        }
                        if k > 1.001 {
                            let e = ungradedCI.extent, w = e.width / k, h = e.height / k
                            ungradedCI = ungradedCI.cropped(to: CGRect(x: e.midX - w / 2, y: e.midY - h / 2, width: w, height: h))
                                .transformed(by: CGAffineTransform(translationX: -(e.midX - w / 2), y: -(e.midY - h / 2)))
                        }
                        let snapSmall = Look.fit(ungradedCI, 720)
                        if let ungradedCG = Self.snapContext.createCGImage(snapSmall, from: snapSmall.extent, format: .RGBA8, colorSpace: Look.outputSpace) {
                            diagnostic = Diagnostics.Frame(
                                ungraded: ungradedCG, graded: gradedCG, buffer: pb, preLook: snapSmall,
                                pts: pts, uptime: now, generation: generation,
                                info: [
                                    "engine": DefinitiveEngine.version,
                                    "filter": v9Look.rawValue,
                                    "renderEV": snapEV,
                                    "physicalEV100": liveEV100,
                                    "crop": k,
                                    "input": VideoColorEncodingV9.provenance(pb),
                                ]
                            )
                        }
                    }
                    if let cg = Self.snapContext.createCGImage(oriented, from: oriented.extent, format: .RGBA8, colorSpace: Look.outputSpace) {
                        self.lock.withLock {
                            if self.pending[snap.id] != nil {
                                self.shutterPreviews[snap.id] = cg
                                if let diagnostic { self.diagnosticFrames[snap.id] = diagnostic }
                            }
                        }
                    }
                }
            }
            guard canDisplay else { return }
            guard lock.withLock({
                guard self.generation == generation else { return false }
                if let tap = zoomStarted {
                    Self.log.notice("zoom tap to first V9 frame \(Int((ProcessInfo.processInfo.systemUptime - tap) * 1000)) ms")
                    zoomStarted = nil
                }
                previewPending = true
                return true
            }) else { return }
            onFrame(PreviewSample(
                v9PixelBuffer: pb, pts: pts.isFinite ? pts : now, look: v9Look,
                crop: k, exposureEV: ev, captureBiasEV: -bias, physicalEV100: liveEV100,
                padTone: padTone, padColor: effPadColor, generation: generation
            ))
            return
        }

        // FAST ZERO-COPY ASYNC V6 ADAPTIVE LIVE VIEWFINDER PATH (Color-Managed P3, Dynamic YCbCr, ~5Hz Temporal Plan!)
        if PhotoEngineV6.isActive, !isRec, !isSportExposing {
            let v6Look = PhotoEngineV6.LookID.cameraLook(filter)
            if let snap = lock.withLock({ () -> (id: Int64, orientation: OrientationMonitor.DeviceOrientation)? in
                guard let req = pendingSnapRequest else { return nil }
                pendingSnapRequest = nil
                return req
            }) {
                var baseImg = CIImage(cvPixelBuffer: pb)
                if baseImg.extent.width > baseImg.extent.height {
                    baseImg = baseImg.oriented(.right)
                    baseImg = baseImg.transformed(by: CGAffineTransform(translationX: -baseImg.extent.minX, y: -baseImg.extent.minY))
                }
                if k > 1.001 {
                    let e = baseImg.extent, w = e.width / k, h = e.height / k
                    baseImg = baseImg.cropped(to: CGRect(x: e.midX - w / 2, y: e.midY - h / 2, width: w, height: h))
                        .transformed(by: CGAffineTransform(translationX: -(e.midX - w / 2), y: -(e.midY - h / 2)))
                }
                let snapSmall = Look.fit(baseImg, 720)
                let snapEV = ev - bias
                let printGrade = v6Look.isPrint ? PhotoEngineV6.printPreviewState(generation: generation) : nil
                let pts = CMSampleBufferGetPresentationTimeStamp(sb).seconds
                if let printGrade, pts.isFinite {
                    let prov = PhotographicPrint.CaptureProvenance(
                        viewfinderLook: v6Look.rawValue, preview: printGrade, previewEV: snapEV,
                        pixelFormat: CVPixelBufferGetPixelFormatType(pb), encoding: .init(pb),
                        previewPTS: pts, crop: k)
                    lock.withLock {
                        printCaptures[snap.id] = prov
                        pairedBuffers[snap.id]?.printCapture = prov
                    }
                }
                previewSnapQueue.async { [weak self] in
                    guard let self else { return }
                    let graded: CIImage
                    if let printGrade {
                        guard let image = PhotoEngineV6.renderPrintSnapshot(pb, look: v6Look, crop: k,
                                                                           exposureEV: snapEV, grade: printGrade) else { return }
                        graded = CIImage(cgImage: image)
                    } else {
                        graded = PhotoEngineV6.renderDisplayP3CIImage(snapSmall, look: v6Look, exposureEV: snapEV) ?? snapSmall
                    }
                    var oriented = graded
                    switch snap.orientation {
                    case .landscapeLeft:      oriented = graded.oriented(.left)
                    case .landscapeRight:     oriented = graded.oriented(.right)
                    case .portraitUpsideDown: oriented = graded.oriented(.down)
                    case .portrait:           break
                    }
                    oriented = oriented.transformed(by: CGAffineTransform(translationX: -oriented.extent.minX, y: -oriented.extent.minY))
                    var diagnostic: Diagnostics.Frame?
                    if Diagnostics.enabled, let printGrade,
                       let input = Self.snapContext.createCGImage(snapSmall, from: snapSmall.extent, format: .RGBA8, colorSpace: Look.outputSpace),
                       let output = Self.snapContext.createCGImage(graded, from: graded.extent, format: .RGBA8, colorSpace: Look.outputSpace) {
                        diagnostic = Diagnostics.Frame(ungraded: input, graded: output, buffer: pb, preLook: snapSmall,
                            pts: pts, uptime: now, generation: generation,
                            info: ["filter": v6Look.rawValue, "renderEV": snapEV,
                                   "primaryEV": printGrade.exposure, "headroom": printGrade.headroom,
                                   "atmosphere": printGrade.atmosphere, "crop": k,
                                   "input": PhotographicPrint.VideoEncoding.provenance(pb)])
                    }
                    if let cg = Self.snapContext.createCGImage(oriented, from: oriented.extent, format: .RGBA8, colorSpace: Look.outputSpace) {
                        self.lock.withLock {
                            if self.pending[snap.id] != nil {
                                self.shutterPreviews[snap.id] = cg
                                if let diagnostic { self.diagnosticFrames[snap.id] = diagnostic }
                            }
                        }
                    }
                }
            }
            guard canDisplay else { return }
            guard lock.withLock({
                guard self.generation == generation else { return false }
                if let tap = zoomStarted {
                    Self.log.notice("zoom tap to first V6 frame \(Int((ProcessInfo.processInfo.systemUptime - tap) * 1000)) ms")
                    zoomStarted = nil
                }
                previewPending = true
                return true
            }) else { return }
            onFrame(PreviewSample(v6PixelBuffer: pb, look: v6Look, crop: k, exposureEV: ev - bias, generation: generation))
            return
        }

        // FAST ZERO-COPY ASYNC V5 LIVE VIEWFINDER PATH (ZERO waitUntilCompleted(), ZERO videoQueue CI stalls!)
        if PhotoEngineV5.isActive, !isRec, !isSportExposing,
           let v5Look = PhotoEngineV5.LookID.resolve(filter, strict: false) {
            if analyzeExposure, !analyzing, frameCount % 12 == 0, now - lastZoom > 0.45 {
                var imgForAna = CIImage(cvPixelBuffer: pb)
                if imgForAna.extent.width > imgForAna.extent.height {
                    imgForAna = imgForAna.oriented(.right)
                    imgForAna = imgForAna.transformed(by: CGAffineTransform(translationX: -imgForAna.extent.minX, y: -imgForAna.extent.minY))
                }
                analyzeAsync(imgForAna, generation: generation)
            }

            // On-demand crisp 720px shutter snapshot off videoQueue
            if let snap = lock.withLock({ () -> (id: Int64, orientation: OrientationMonitor.DeviceOrientation)? in
                guard let req = pendingSnapRequest else { return nil }
                pendingSnapRequest = nil
                return req
            }) {
                var baseImg = CIImage(cvPixelBuffer: pb)
                if baseImg.extent.width > baseImg.extent.height {
                    baseImg = baseImg.oriented(.right)
                    baseImg = baseImg.transformed(by: CGAffineTransform(translationX: -baseImg.extent.minX, y: -baseImg.extent.minY))
                }
                if k > 1.001 {
                    let e = baseImg.extent, w = e.width / k, h = e.height / k
                    baseImg = baseImg.cropped(to: CGRect(x: e.midX - w / 2, y: e.midY - h / 2, width: w, height: h))
                        .transformed(by: CGAffineTransform(translationX: -(e.midX - w / 2), y: -(e.midY - h / 2)))
                }
                let snapSmall = Look.fit(baseImg, 720)
                let snapEV = ev - bias
                previewSnapQueue.async { [weak self] in
                    guard let self else { return }
                    let graded = PhotoEngineV5.renderViewfinderCIImage(snapSmall, look: v5Look, exposureEV: snapEV) ?? snapSmall
                    var oriented = graded
                    switch snap.orientation {
                    case .landscapeLeft:      oriented = graded.oriented(.left)
                    case .landscapeRight:     oriented = graded.oriented(.right)
                    case .portraitUpsideDown: oriented = graded.oriented(.down)
                    case .portrait:           break
                    }
                    oriented = oriented.transformed(by: CGAffineTransform(translationX: -oriented.extent.minX, y: -oriented.extent.minY))
                    if let cg = Self.snapContext.createCGImage(oriented, from: oriented.extent, format: .RGBA8, colorSpace: Look.outputSpace) {
                        self.lock.withLock {
                            if self.pending[snap.id] != nil { self.shutterPreviews[snap.id] = cg }
                        }
                    }
                }
            }

            // Non-blocking diagnostic preview cache (2 Hz off videoQueue so 60fps viewfinder NEVER stalls!)
            if Diagnostics.enabled, frameCount % 15 == 0,
               lock.withLock({ () -> Bool in
                   guard !v5DiagSnapBusy else { return false }
                   v5DiagSnapBusy = true
                   return true
               }) {
                let ptsSec = CMSampleBufferGetPresentationTimeStamp(sb).seconds
                let attachments = CMCopyDictionaryOfAttachments(allocator: nil, target: sb, attachmentMode: kCMAttachmentMode_ShouldPropagate) as? [String: Any]
                let diagPB = pb
                let diagEV = ev - bias
                previewSnapQueue.async { [weak self] in
                    guard let self else { return }
                    defer { self.lock.withLock { self.v5DiagSnapBusy = false } }
                    var dImg = CIImage(cvPixelBuffer: diagPB)
                    if dImg.extent.width > dImg.extent.height {
                        dImg = dImg.oriented(.right)
                        dImg = dImg.transformed(by: CGAffineTransform(translationX: -dImg.extent.minX, y: -dImg.extent.minY))
                    }
                    if k > 1.001 {
                        let e = dImg.extent, w = e.width / k, h = e.height / k
                        dImg = dImg.cropped(to: CGRect(x: e.midX - w / 2, y: e.midY - h / 2, width: w, height: h))
                            .transformed(by: CGAffineTransform(translationX: -(e.midX - w / 2), y: -(e.midY - h / 2)))
                    }
                    let dFit = Look.fit(dImg, 1440)
                    let dGraded = PhotoEngineV5.renderViewfinderCIImage(dFit, look: v5Look, exposureEV: diagEV) ?? dFit
                    if let ungraded = Self.snapContext.createCGImage(dFit, from: dFit.extent, format: .RGBA8, colorSpace: Look.outputSpace),
                       let graded = Self.snapContext.createCGImage(dGraded, from: dGraded.extent, format: .RGBA8, colorSpace: Look.outputSpace) {
                        let frame = Diagnostics.Frame(
                            ungraded: ungraded, graded: graded, buffer: diagPB, preLook: dFit,
                            pts: ptsSec, uptime: now, generation: generation,
                            info: ["exif": Diagnostics.plain(attachments?[kCGImagePropertyExifDictionary as String]),
                                   "filter": filter, "v5Look": v5Look.rawValue,
                                   "renderEV": diagEV, "userEV": ev, "targetBias": bias, "crop": k,
                                   "size": "\(Int(dFit.extent.width))x\(Int(dFit.extent.height))",
                                   "pixelFormat": Self.fourCC(CVPixelBufferGetPixelFormatType(diagPB)),
                                   "domain": "ISP video, display-referred (V5 33^3 P3->P3)",
                                   "lookVersion": Look.version, "v5Version": PhotoEngineV5.version]
                        )
                        self.lock.withLock { self.diagnosticFrame = frame }
                    }
                }
            }

            guard canDisplay else { return }
            guard lock.withLock({
                guard self.generation == generation else { return false }
                if let tap = zoomStarted {
                    Self.log.notice("zoom tap to first V5 frame \(Int((ProcessInfo.processInfo.systemUptime - tap) * 1000)) ms")
                    zoomStarted = nil
                }
                previewPending = true
                return true
            }) else { return }
            onFrame(PreviewSample(v5PixelBuffer: pb, look: v5Look, crop: k, exposureEV: ev - bias, generation: generation))
            return
        }

        // Legacy / Video Recording / Sport Mode CIImage preview path
        var img = CIImage(cvPixelBuffer: pb)
        if img.extent.width > img.extent.height {
            img = img.oriented(.right)
            img = img.transformed(by: CGAffineTransform(translationX: -img.extent.minX, y: -img.extent.minY))
        }
        if k > 1.001 {
            let e = img.extent, w = e.width / k, h = e.height / k
            img = img.cropped(to: CGRect(x: e.midX - w / 2, y: e.midY - h / 2, width: w, height: h))
                .transformed(by: CGAffineTransform(translationX: -(e.midX - w / 2), y: -(e.midY - h / 2)))
        }
        let maxSide = max(img.extent.width, img.extent.height)
        if maxSide > 1440 {
            let s = 1440 / maxSide
            img = img.transformed(by: CGAffineTransform(scaleX: s, y: s))
        }
        if isSportExposing {
            captureSportExposureFrame(img)
        } else if !PhotoEngineV5.isActive, frameCount % 6 == 0 {
            let isMono = V2.Profile(id: filter)?.isMono ?? false
            sampleVFAnchorAsync(img, bias: bias, isMono: isMono, generation: generation, uptime: now)
        }
        // Pause Leica M11 Highlight-Weighted Metering while recording video or actively zooming so exposure never steps mid-pan/clip.
        if analyzeExposure, !analyzing, !isRec, frameCount % 12 == 0, now - lastZoom > 0.45 {
            analyzeAsync(img, generation: generation)
        }
        var recipe = Recipe(filter: filter)
        recipe.exposure = ev - bias
        recipe.padTone = padTone
        recipe.padColor = (recipe.v9Look?.isMono == true) ? 0.0 : padColor
        guard let out = Look.applyPreview(recipe, to: img, focalMM: liveFocalMM) else { return }

        // Feed live-graded V2 CIImage straight to GPU video encoder without dropping frames!
        if isRec {
            recorder.appendVideo(image: out, pts: CMSampleBufferGetPresentationTimeStamp(sb))
        }

        // On-demand crisp 720px shutter snapshot — runs ONLY on the single frame after shutter tap,
        // NEVER pinning a CVPixelBuffer during normal 60fps preview!
        if let snap = lock.withLock({ () -> (id: Int64, orientation: OrientationMonitor.DeviceOrientation)? in
            guard let req = pendingSnapRequest else { return nil }
            pendingSnapRequest = nil
            return req
        }) {
            previewSnapQueue.async { [weak self] in
                guard let self else { return }
                var oriented = out
                switch snap.orientation {
                case .landscapeLeft:      oriented = out.oriented(.left)
                case .landscapeRight:     oriented = out.oriented(.right)
                case .portraitUpsideDown: oriented = out.oriented(.down)
                case .portrait:           break
                }
                oriented = oriented.transformed(by: CGAffineTransform(translationX: -oriented.extent.minX, y: -oriented.extent.minY))
                let small = Look.fit(oriented, 720)
                if let cg = Self.snapContext.createCGImage(small, from: small.extent, format: .RGBA8, colorSpace: Look.outputSpace) {
                    self.lock.withLock {
                        if self.pending[snap.id] != nil { self.shutterPreviews[snap.id] = cg }
                    }
                }
            }
        }

        guard canDisplay else { return }
        guard lock.withLock({
            guard self.generation == generation else { return false }
            if let tap = zoomStarted {
                Self.log.notice("zoom tap to first filtered frame \(Int((ProcessInfo.processInfo.systemUptime - tap) * 1000)) ms")
                zoomStarted = nil
            }
            previewPending = true
            return true
        }) else { return }

        if Diagnostics.enabled, frameCount % 2 == 0,
           let ungraded = Look.previewContext.createCGImage(img, from: img.extent, format: .RGBA8, colorSpace: Look.outputSpace),
           let graded = Look.previewContext.createCGImage(out, from: out.extent, format: .RGBA8, colorSpace: Look.outputSpace) {
            let attachments = CMCopyDictionaryOfAttachments(allocator: nil, target: sb, attachmentMode: kCMAttachmentMode_ShouldPropagate) as? [String: Any]
            let frame = Diagnostics.Frame(ungraded: ungraded, graded: graded, buffer: pb, preLook: img,
                pts: CMSampleBufferGetPresentationTimeStamp(sb).seconds, uptime: now, generation: generation,
                info: ["exif": Diagnostics.plain(attachments?[kCGImagePropertyExifDictionary as String]), "filter": filter,
                       "renderEV": ev - bias, "userEV": ev, "targetBias": bias, "crop": k, "size": "\(Int(img.extent.width))x\(Int(img.extent.height))",
                       "pixelFormat": Self.fourCC(CVPixelBufferGetPixelFormatType(pb)), "domain": "ISP video, display-referred",
                       "lookVersion": Look.version, "gradeRevision": Grade.revision])
            lock.withLock { diagnosticFrame = frame }
        }
        onFrame(PreviewSample(image: out, generation: generation))
    }

    private func captureSportExposureFrame(_ ungradedPortrait: CIImage) {
        let canCapture: Bool = lock.withLock {
            guard sportExposureOpen, !sportBufferBusy, sportExposureFrames.count < 22 else { return false }
            sportBufferBusy = true
            return true
        }
        guard canCapture else { return }
        sportBufferQueue.async { [weak self] in
            guard let self else { return }
            defer { self.lock.withLock { self.sportBufferBusy = false } }
            let sized = Look.fit(ungradedPortrait, 1024)
            guard let cg = Self.sportCaptureContext.createCGImage(sized, from: sized.extent.integral, format: .RGBA8, colorSpace: Look.outputSpace) else { return }
            self.lock.withLock {
                guard self.sportExposureOpen, self.sportExposureFrames.count < 22 else { return }
                self.sportExposureFrames.append(cg)
            }
        }
    }

    private func makeSportMotionContext(
        rawPortraitFrames: [CGImage],
        avgRate: (x: Double, y: Double, z: Double),
        orientation: OrientationMonitor.DeviceOrientation,
        flashUsed: Bool
    ) -> SportEngine.MotionContext {
        let orientedFrames: [CGImage]
        if orientation == .portrait {
            orientedFrames = rawPortraitFrames
        } else {
            orientedFrames = rawPortraitFrames.compactMap { cg in
                var ci = CIImage(cgImage: cg)
                switch orientation {
                case .landscapeLeft:      ci = ci.oriented(.left)
                case .landscapeRight:     ci = ci.oriented(.right)
                case .portraitUpsideDown: ci = ci.oriented(.down)
                case .portrait:           break
                }
                ci = ci.transformed(by: CGAffineTransform(translationX: -ci.extent.minX, y: -ci.extent.minY))
                return Self.sportCaptureContext.createCGImage(ci, from: ci.extent.integral, format: .RGBA8, colorSpace: Look.outputSpace)
            }
        }
        let gyroVec: CGVector
        switch orientation {
        case .portrait:           gyroVec = CGVector(dx: -avgRate.y, dy: -avgRate.x)
        case .portraitUpsideDown: gyroVec = CGVector(dx:  avgRate.y, dy:  avgRate.x)
        case .landscapeLeft:      gyroVec = CGVector(dx: -avgRate.x, dy:  avgRate.y)
        case .landscapeRight:     gyroVec = CGVector(dx:  avgRate.x, dy: -avgRate.y)
        }
        return SportEngine.MotionContext(burstFrames: orientedFrames, gyroPan: gyroVec, flashUsed: flashUsed)
    }

    private func sampleVFAnchorAsync(_ ungradedImg: CIImage, bias: Double, isMono: Bool, generation: Int, uptime: TimeInterval) {
        let shouldRun: Bool = lock.withLock {
            guard !vfAnchorBusy else { return false }
            vfAnchorBusy = true
            return true
        }
        guard shouldRun else { return }
        analysisQueue.async { [weak self] in
            guard let self else { return }
            defer { self.lock.withLock { self.vfAnchorBusy = false } }
            // Update temporally smoothed live CinemaEngine lighting-ratio sculptor & CAT02 only when V3/mono is active.
            if !PhotoEngineV4.isActive || isMono {
                CinemaEngine.updateViewfinderPrep(from: ungradedImg, isMono: isMono)
            }
            guard let rawRGB = V2.measureViewfinderAnchor(from: ungradedImg) else { return }
            // Compensate for highlight-weighted metering bias (-bias) so vfAnchor matches
            // 100% what the user actually sees on the live viewfinder screen!
            let biasGain = exp2(-bias)
            let rgb = rawRGB.map { $0 * biasGain }
            self.lock.withLock {
                if self.generation == generation {
                    self.lastVFAnchor = (rgb, uptime, generation)
                }
            }
        }
    }

    private func analyzeAsync(_ img: CIImage, generation: Int) {
        analyzing = true
        analysisQueue.async {
            let guide = Look.fit(img, 96)
            let bounds = guide.extent.integral
            let width = Int(bounds.width), height = Int(bounds.height)
            var pixels = [Float](repeating: 0, count: width * height * 4)
            Look.context.render(guide, toBitmap: &pixels, rowBytes: width * 16, bounds: bounds,
                                format: .RGBAf, colorSpace: Look.workingSpace)
            let maxima = stride(from: 0, to: pixels.count, by: 4)
                .map { max(pixels[$0], pixels[$0 + 1], pixels[$0 + 2]) }.sorted()
            self.videoQueue.async {
                self.analyzing = false
                guard !maxima.isEmpty else { return }
                let peak = Double(maxima[Int(0.999 * Double(maxima.count))])
                let clipped = maxima.count - (maxima.firstIndex { $0 >= 0.97 } ?? maxima.count)
                let highlightShare = Double(clipped) / Double(maxima.count)
                self.queue.async {
                    guard self.lock.withLock({ self.generation == generation }) else { return }
                    self.updateBias(highlightShare: highlightShare, peak: peak)
                }
            }
        }
    }
}

extension Camera.Shot {
    var provisionalRecipe: Recipe {
        let resolvedFilter = (DefinitiveEngine.isActive || PhotoEngineV6.isActive || PhotoEngineV5.isActive) ? Filter.migrated(filter) : filter
        var r = Recipe(filter: resolvedFilter, crop: crop)
        r.printCapture = printCapture
        r.frozenCapturePlan = frozenCapturePlan
        r.captureProvenanceV9 = captureProvenanceV9
        r.exposure = min(max(exposure, Recipe.exposureRange.lowerBound), Recipe.exposureRange.upperBound)
        r.padTone = min(max(padTone, -1.0), 1.0)
        r.padColor = (r.v9Look?.isMono == true) ? 0.0 : min(max(padColor, -1.0), 1.0)
        if sportMotion != nil {
            r.isSport = true
        } else {
            r.opticsAperture = r.v9Look != nil ? 0 : LensOptics.defaultAperture
            r.focusPoint = focusPoint
        }
        if ext == "dng" {
            r.pendingCaptureExposure = true
            r.vfAnchor = vfAnchor
        }
        return r
    }
}

/// Zero-copy off-main-thread Metal (`CAMetalLayer`) viewfinder backed by a dedicated GPU CIContext in Display P3.
/// Renders completely off the main thread (never blocks UI on `nextDrawable()`) and eliminates the redundant
/// `AVCaptureVideoPreviewLayer` pipeline underneath.
struct PreviewView: UIViewRepresentable {
    let camera: Camera
    var onTap: (CGPoint) -> Void

    func makeUIView(context: Context) -> LayerView {
        let v = LayerView()
        camera.onFrame = { [weak v, weak camera] sample in
            guard let v, let camera else { return }
            v.enqueue(sample, camera: camera)
        }
        return v
    }

    func updateUIView(_ v: LayerView, context: Context) {
        v.onTap = onTap
        v.isFront = camera.isFrontActive
    }

    final class LayerView: UIView {
        override class var layerClass: AnyClass { CAMetalLayer.self }
        private var metalLayer: CAMetalLayer { layer as! CAMetalLayer }
        private var cachedMetalLayer: CAMetalLayer!
        private let renderQueue = DispatchQueue(label: "bettercam.metal.render", qos: .userInteractive)
        private let commandQueue: MTLCommandQueue?
        private let ciContext: CIContext?
        private let sizeLock = NSLock()
        private var cachedDrawableSize: CGSize = .zero
        private var lastImageSize: CGSize = .zero
        var onTap: ((CGPoint) -> Void)?
        var isFront: Bool = false

        override init(frame: CGRect) {
            let device = MTLCreateSystemDefaultDevice()
            commandQueue = device?.makeCommandQueue()
            if let device {
                ciContext = CIContext(mtlDevice: device, options: [
                    .workingColorSpace: Look.workingSpace,
                    .cacheIntermediates: false,
                ])
            } else {
                ciContext = nil
            }
            super.init(frame: frame)
            cachedMetalLayer = metalLayer
            isOpaque = true
            backgroundColor = .black
            cachedMetalLayer.device = device
            cachedMetalLayer.pixelFormat = DefinitiveEngine.isActive ? .bgr10a2Unorm : .bgra8Unorm
            cachedMetalLayer.framebufferOnly = false
            cachedMetalLayer.colorspace = Look.outputSpace
            cachedMetalLayer.presentsWithTransaction = false
            cachedMetalLayer.contentsGravity = .resizeAspectFill
            addGestureRecognizer(UITapGestureRecognizer(target: self, action: #selector(tapped)))
        }
        required init?(coder: NSCoder) { fatalError() }

        override func layoutSubviews() {
            super.layoutSubviews()
            // Render live viewfinder at full native Retina scale (3x on iPhone Pro) for razor-crisp EVF detail.
            let scale = window?.screen.scale ?? 3.0
            let size = CGSize(width: max(1, (bounds.width * scale).rounded()),
                              height: max(1, (bounds.height * scale).rounded()))
            cachedMetalLayer.contentsScale = scale
            cachedMetalLayer.drawableSize = size
            sizeLock.withLock { cachedDrawableSize = size }
        }

        func enqueue(_ sample: Camera.PreviewSample, camera: Camera) {
            renderQueue.async { [weak self, weak camera] in
                guard let camera else { return }
                guard let self, camera.isCurrent(sample) else {
                    camera.finishDisplay()
                    return
                }
                if let pb = sample.pixelBuffer, let v9Look = sample.v9Look, let layer = self.cachedMetalLayer {
                    let srcW = CVPixelBufferGetWidth(pb), srcH = CVPixelBufferGetHeight(pb)
                    let upright = srcW > srcH ? CGSize(width: srcH, height: srcW) : CGSize(width: srcW, height: srcH)
                    self.sizeLock.withLock { self.lastImageSize = upright }
                    DefinitiveGradingEngine.renderViewfinderAsync(
                        pixelBuffer: pb, pts: sample.v9PTS, into: layer, look: v9Look,
                        cropFactor: sample.v5Crop, exposureEV: sample.v5EV, captureBiasEV: sample.v9CaptureBiasEV,
                        physicalEV100: sample.v9EV100,
                        generation: sample.generation, padTone: sample.padTone, padColor: sample.padColor,
                        onComplete: { [weak camera] in camera?.finishDisplay() }
                    )
                    return
                }
                if let pb = sample.pixelBuffer, let v6Look = sample.v6Look, let layer = self.cachedMetalLayer {
                    let srcW = CVPixelBufferGetWidth(pb), srcH = CVPixelBufferGetHeight(pb)
                    let upright = srcW > srcH ? CGSize(width: srcH, height: srcW) : CGSize(width: srcW, height: srcH)
                    self.sizeLock.withLock { self.lastImageSize = upright }
                    PhotoEngineV6.renderViewfinderAsync(
                        pixelBuffer: pb, into: layer, look: v6Look,
                        cropFactor: sample.v5Crop, exposureEV: sample.v5EV, generation: sample.generation,
                        onComplete: { [weak camera] in camera?.finishDisplay() }
                    )
                    return
                }
                if let pb = sample.pixelBuffer, let v5Look = sample.v5Look, let layer = self.cachedMetalLayer {
                    let srcW = CVPixelBufferGetWidth(pb), srcH = CVPixelBufferGetHeight(pb)
                    let upright = srcW > srcH ? CGSize(width: srcH, height: srcW) : CGSize(width: srcW, height: srcH)
                    self.sizeLock.withLock { self.lastImageSize = upright }
                    let dispatched = PhotoEngineV5.renderViewfinderAsync(
                        pixelBuffer: pb, to: layer, look: v5Look,
                        crop: sample.v5Crop, exposureEV: sample.v5EV,
                        completion: { [weak camera] in camera?.finishDisplay() }
                    )
                    if !dispatched { camera.finishDisplay() }
                    return
                }
                guard let img = sample.image else {
                    camera.finishDisplay()
                    return
                }
                self.renderOnMetalQueue(img, onComplete: { [weak camera] in
                    camera?.finishDisplay()
                })
            }
        }

        private func renderOnMetalQueue(_ img: CIImage, onComplete: @escaping () -> Void) {
            let dSize = sizeLock.withLock { cachedDrawableSize }
            guard dSize.width > 0, dSize.height > 0,
                  img.extent.width > 0, img.extent.height > 0,
                  let ciContext,
                  let commandQueue,
                  let layer = cachedMetalLayer,
                  let drawable = layer.nextDrawable(),
                  let cb = commandQueue.makeCommandBuffer() else {
                onComplete()
                return
            }

            sizeLock.withLock { lastImageSize = img.extent.size }

            // Aspect-fill the CIImage cleanly into the Metal drawable texture with zero CPU readback.
            let scale = max(dSize.width / img.extent.width, dSize.height / img.extent.height)
            let scaledW = img.extent.width * scale
            let scaledH = img.extent.height * scale
            let tx = (dSize.width - scaledW) * 0.5 - img.extent.minX * scale
            let ty = (dSize.height - scaledH) * 0.5 - img.extent.minY * scale
            let fitted = img.transformed(by: CGAffineTransform(a: scale, b: 0, c: 0, d: scale, tx: tx, ty: ty))

            let dest = CIRenderDestination(
                width: Int(dSize.width),
                height: Int(dSize.height),
                pixelFormat: layer.pixelFormat,
                commandBuffer: cb,
                mtlTextureProvider: { drawable.texture }
            )
            dest.colorSpace = Look.outputSpace
            _ = try? ciContext.startTask(toRender: fitted, from: CGRect(origin: .zero, size: dSize), to: dest, at: .zero)
            cb.addCompletedHandler { _ in onComplete() }
            cb.present(drawable)
            cb.commit()
        }

        @objc private func tapped(_ g: UITapGestureRecognizer) {
            let pt = g.location(in: self)
            guard bounds.width > 0, bounds.height > 0 else { return }
            let imgSize = sizeLock.withLock { lastImageSize }
            let nx: CGFloat
            let ny: CGFloat
            if imgSize.width > 0, imgSize.height > 0 {
                // Inverse of aspect-fill transform so tap-to-focus lands on the exact pixel tapped.
                let scale = max(bounds.width / imgSize.width, bounds.height / imgSize.height)
                let scaledW = imgSize.width * scale
                let scaledH = imgSize.height * scale
                let ox = (bounds.width - scaledW) * 0.5
                let oy = (bounds.height - scaledH) * 0.5
                nx = min(max((pt.x - ox) / scaledW, 0), 1)
                ny = min(max((pt.y - oy) / scaledH, 0), 1)
            } else {
                nx = min(max(pt.x / bounds.width, 0), 1)
                ny = min(max(pt.y / bounds.height, 0), 1)
            }
            // Convert portrait view coordinates to 90°-rotated landscape camera sensor coordinates.
            let sensor = CGPoint(x: ny, y: isFront ? nx : (1.0 - nx))
            onTap?(sensor)
        }
    }
}
