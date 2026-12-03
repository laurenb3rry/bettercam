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
    }

    /// One lazy CIImage viewfinder graph, tagged with the lens/mode generation it was created for.
    struct PreviewSample {
        let image: CIImage
        let generation: Int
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
    @Published private(set) var focalMM: Double = Camera.defaultFocalMM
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
        set { lock.withLock { _filter = newValue } }
    }
    var exposure: Double {
        get { lock.withLock { _exposure } }
        set { lock.withLock { _exposure = newValue } }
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
    /// Latest user tap-to-focus normalized top-left `[x, y]` coordinate (forwarded to automatic Hasselblad optics).
    private var lastFocusTap: (point: [Double], time: TimeInterval, generation: Int)?
    private var vfAnchorBusy = false
    private var shutterPreviews: [Int64: CGImage] = [:]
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
    private var _paused = false
    private var _crop = 1.0
    private var _activeLensNativeMM = Camera.wideNativeFocalMM
    private var lockedFrontActive = false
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
    private var bayerBurstGroups: [Int64: BayerBurstGroup] = [:]
    private var pulsedShutters: Set<Int64> = []
    private static let sportCaptureContext = CIContext(options: [
        .workingColorSpace: Look.workingSpace,
        .cacheIntermediates: false,
        .priorityRequestLow: true,
    ])
    private var recordingActive = false
    private var lockedFocalMM = Camera.defaultFocalMM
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

    private struct Pending {
        let crop: Double, filter: String, exposure: Double, mode: Mode, proRAW: Bool, size48: Bool, label: String
        let orientation: OrientationMonitor.DeviceOrientation
        let isSport: Bool
        let sportGroupID: Int64?
        let isSportGroupPrimary: Bool
        let bayerBurstCount: Int
        let vfAnchor: [Double]?
        let focusPoint: [Double]?
        let pressed: TimeInterval; let requested: TimeInterval
        let request: String
        let generation: Int
        var device: [String: Any] = [:]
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

    /// Continuous smooth radial dial / pinch focal length control (e.g. 12mm -> 200mm).
    /// Zero-latency 120Hz hardware virtual-camera zoom (smooth optical ramp on preset taps; direct finger tracking on drags).
    func setFocal(_ requestedMM: Double, immediate: Bool = false) {
        guard !isFrontActive else { return }
        let clamped = min(max(requestedMM, minFocalMM), maxFocalMM)
        if !immediate && abs(focalMM - clamped) < 0.02 { return }
        focalMM = clamped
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
                    let targetFactor = self.virtualZoomFactor(forFocalMM: mm)
                    if (try? device.lockForConfiguration()) != nil {
                        if isImmediate && abs(device.videoZoomFactor - targetFactor) > 0.02 {
                            device.ramp(toVideoZoomFactor: targetFactor, withRate: 12.0)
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
                    if target.device == active.device {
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
                        let curNative = self.nativeFocalMM(for: active.device)
                        let dstNative = self.nativeFocalMM(for: target.device)
                        // Zooming WIDER (current lens cannot go < 1.0x) or explicit preset tap: switch IMMEDIATELY.
                        // Zooming TIGHTER mid-scrub: keep 60fps visual glide and switch cleanly once drag settles (~130ms).
                        if isImmediate || dstNative < curNative {
                            self.lensSwitchWorkItem?.cancel()
                            self.lensSwitchWorkItem = nil
                            self.use(target)
                        } else {
                            self.lensSwitchWorkItem?.cancel()
                            let work = DispatchWorkItem { [weak self] in
                                self?.commitPendingLensSwitchIfNeeded()
                            }
                            self.lensSwitchWorkItem = work
                            self.queue.asyncAfter(deadline: .now() + 0.13, execute: work)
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

    private func commitPendingLensSwitchIfNeeded() {
        lensSwitchWorkItem?.cancel()
        lensSwitchWorkItem = nil
        guard !usesVirtualRear, let active, !active.isFront else { return }
        let mm = lock.withLock { lockedFocalMM }
        let target = makePhysicalStop(forFocalMM: mm)
        if target.device != active.device {
            use(target)
        } else {
            self.active = target
            lock.withLock { _crop = target.crop }
        }
    }

    /// Flip between the back camera (restoring 35mm default) and the front selfie camera.
    func flip() {
        if isFrontActive {
            let target = stops.first { abs($0.focalMM - Self.defaultFocalMM) < 1 } ?? stops.first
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
        guard (try? device.lockForConfiguration()) != nil else { return }
        defer { device.unlockForConfiguration() }
        device.activeMaxExposureDuration = .invalid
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
        let (filter, exposure, isSport) = lock.withLock { (_filter, _exposure, sportActive) }
        queue.async {
            self.commitPendingLensSwitchIfNeeded()
            guard let stop = self.active, self.session.isRunning else { return }
            guard !self.lock.withLock({ self.captureBusy() || self.sportExposureOpen || self.sportFreezePending }),
                  !self.wants48(stop) || self.lock.withLock({ self.pending.isEmpty && self.writing.isEmpty }) else { return }
            if let free = Self.freeSpaceMB(), free < 300 {
                return self.fail("Storage is almost full (\(free) MB free). Free some space to keep shooting.")
            }
            if isSport {
                self.startSportExposure(stop, flash: flash, orientation: orientation, pressed: pressed, filter: filter, exposure: exposure)
            } else {
                self.shoot(stop, flash: flash, orientation: orientation, pressed: pressed, filter: filter, exposure: exposure)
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
                                    pressed: TimeInterval, filter: String, exposure: Double) {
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
                exposure: exposure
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
        exposure: Double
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
                    exposure: exposure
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
                self.lastFocusTap = ([nx, ny], now, self.generation)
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
    /// Hits EXACT hardware optical/Quad-Bayer switchover factors at `ultraWideFocalMM`, `24mm` (1x), `48mm` (2x),
    /// and `teleActualFocalMM` (e.g. 100mm 4x) so 28/35/48mm engage native oversampled sensor readout!
    private func virtualZoomFactor(forFocalMM mm: Double) -> CGFloat {
        guard let virtualRear else { return 1.0 }
        let wideF = max(virtualWideFactor, 1.0)
        let rawFactor: CGFloat
        if mm <= Self.wideNativeFocalMM, ultraWideFocalMM < Self.wideNativeFocalMM - 0.5, wideF > 1.01 {
            let denom = max(log2(Self.wideNativeFocalMM / max(ultraWideFocalMM, 1.0)), 1e-4)
            let t = max(0.0, min(1.0, log2(max(mm, ultraWideFocalMM) / max(ultraWideFocalMM, 1.0)) / denom))
            rawFactor = CGFloat(pow(Double(wideF), t))
        } else if let teleF = virtualTeleFactor, teleActualFocalMM > Self.wideNativeFocalMM + 1.0, teleF > wideF {
            let twoXMM = Self.wideNativeFocalMM * 2.0 // 48mm = exact 2.0x hardware Quad-Bayer 12MP optical readout
            let twoXF = wideF * 2.0
            if mm <= twoXMM, teleActualFocalMM > twoXMM + 1.0, teleF > twoXF {
                rawFactor = wideF * CGFloat(mm / Self.wideNativeFocalMM)
            } else if mm <= teleActualFocalMM {
                let startMM = (teleActualFocalMM > twoXMM + 1.0 && teleF > twoXF) ? twoXMM : Self.wideNativeFocalMM
                let startF  = (teleActualFocalMM > twoXMM + 1.0 && teleF > twoXF) ? twoXF  : wideF
                let denom = max(log2(teleActualFocalMM / startMM), 1e-4)
                let t = max(0.0, min(1.0, log2(max(mm, startMM) / startMM) / denom))
                rawFactor = startF * CGFloat(pow(Double(teleF / startF), t))
            } else {
                rawFactor = teleF * CGFloat(mm / teleActualFocalMM)
            }
        } else {
            rawFactor = wideF * CGFloat(mm / Self.wideNativeFocalMM)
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

    private func shoot(_ stop: Stop, flash: Bool, orientation: OrientationMonitor.DeviceOrientation,
                       pressed: TimeInterval, filter: String, exposure: Double,
                       sportGroupID: Int64? = nil, isSportPrimary: Bool = true) {
        if usesVirtualRear, let v = virtualRear, v.isRampingVideoZoom, (try? v.lockForConfiguration()) != nil {
            v.cancelVideoZoomRamp()
            v.videoZoomFactor = virtualZoomFactor(forFocalMM: stop.focalMM)
            v.unlockForConfiguration()
        }
        let isSport = sportGroupID != nil
        let size48 = isSport ? false : wants48(stop)
        let settings = isSport ? makeSportSettings(stop) : makeSettings(stop, size48: size48, flash: flash)
        let bayerBurstCount = (settings as? AVCapturePhotoBracketSettings)?.bracketedSettings.count ?? 1
        if flash, bayerBurstCount <= 1, output.supportedFlashModes.contains(.on) { settings.flashMode = .on }
        if let conn = output.connection(with: .video) {
            let angle = orientation.captureRotationAngle(isFront: stop.isFront)
            if conn.isVideoRotationAngleSupported(angle) { conn.videoRotationAngle = angle }
            if conn.isVideoMirroringSupported { conn.automaticallyAdjustsVideoMirroring = false; conn.isVideoMirrored = stop.isFront }
        }
        let dimensions = settings.maxPhotoDimensions
        let request = "mode=\(isSport ? "SportSpeed12" : mode.rawValue) burst=\(bayerBurstCount) focal=\(Int(stop.focalMM.rounded()))mm requestedMax=\(dimensions.width)x\(dimensions.height) requestedFourCC=\(Self.fourCC(settings.rawPhotoPixelFormatType)) camera=\(stop.device.deviceType.rawValue)"
        let requested = ProcessInfo.processInfo.systemUptime
        let (curGen, anchor, focusPt): (Int, [Double]?, [Double]?) = lock.withLock {
            let g = generation
            let aVal: [Double]? = (!flash && !isSport && lastVFAnchor?.generation == g && requested - (lastVFAnchor?.time ?? 0) < 1.5)
                ? lastVFAnchor?.rgb : nil
            let fVal: [Double]? = (!isSport && lastFocusTap?.generation == g && requested - (lastFocusTap?.time ?? 0) < 12.0)
                ? lastFocusTap?.point : nil
            return (g, aVal, fVal)
        }
        let p = Pending(crop: usesVirtualRear ? 1 : stop.crop, filter: filter, exposure: exposure, mode: mode, proRAW: settingsAreProRAW(settings),
                        size48: size48, label: "\(Int(stop.focalMM.rounded()))mm", orientation: orientation,
                        isSport: isSport, sportGroupID: sportGroupID, isSportGroupPrimary: isSportPrimary,
                        bayerBurstCount: bayerBurstCount,
                        vfAnchor: anchor, focusPoint: focusPt, pressed: pressed, requested: requested, request: request, generation: curGen)
        var request0 = p
        if Diagnostics.enabled, let d = input?.device {
            let wb = d.deviceWhiteBalanceGains
            let tt = d.temperatureAndTintValues(for: wb)
            request0.device = ["exposureDuration": d.exposureDuration.seconds, "iso": d.iso, "targetBias": d.exposureTargetBias,
                               "targetOffset": d.exposureTargetOffset, "wbGains": [wb.redGain, wb.greenGain, wb.blueGain],
                               "wbTemperature": tt.temperature, "wbTint": tt.tint, "lensPosition": d.lensPosition,
                               "device": d.deviceType.rawValue, "format": "\(d.activeFormat.formatDescription.dimensions)",
                               "primaryConstituent": Diagnostics.plain(d.activePrimaryConstituent?.deviceType.rawValue ?? d.deviceType.rawValue),
                               "activeColorSpace": d.activeColorSpace.rawValue,
                               "supportedColorSpaces": d.activeFormat.supportedColorSpaces.map(\.rawValue),
                               "requestUptime": requested]
        }
        lock.withLock {
            pending[settings.uniqueID] = request0
            if bayerBurstCount > 1 {
                bayerBurstGroups[settings.uniqueID] = BayerBurstGroup(expectedCount: bayerBurstCount)
            }
            if !flash, (!isSport || isSportPrimary) { pendingSnapRequest = (settings.uniqueID, orientation) }
        }
        readiness.startTrackingCaptureRequest(using: settings)
        Self.log.info("capture \(settings.uniqueID) tap to request \((requested - pressed) * 1000) ms sport=\(isSport)")
        output.capturePhoto(with: settings, delegate: self)
        updateBusy()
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

    private func makeSettings(_ stop: Stop, size48: Bool, flash: Bool = false) -> AVCapturePhotoSettings {
        let formats = output.availableRawPhotoPixelFormatTypes
        let bayer = formats.first(where: AVCapturePhotoOutput.isBayerRAWPixelFormat)
        let proRAW = formats.first(where: AVCapturePhotoOutput.isAppleProRAWPixelFormat)

        // Option A: True Multi-Frame Underexposed Bayer RAW Burst (Project Indigo / Chromagraph architecture —
        // 100% bypasses Apple Deep Fusion, Smart HDR & baked sharpening, merged linearly in Metal!)
        if !proRAWActive, mode.bayerBurst, !flash,
           let bayer,
           output.maxBracketedCapturePhotoCount >= 2 {
            let burstCount = min(4, output.maxBracketedCapturePhotoCount)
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
            s.photoQualityPrioritization = .balanced
            if let dims12 { s.maxPhotoDimensions = dims12 }
            return s
        }
        let settings = AVCapturePhotoSettings(rawPixelFormatType: raw)
        if AVCapturePhotoOutput.isAppleProRAWPixelFormat(raw) {
            settings.photoQualityPrioritization = output.maxPhotoQualityPrioritization
        } else {
            settings.photoQualityPrioritization = .speed
        }
        if let d = size48 ? dims48 : dims12 { settings.maxPhotoDimensions = d }
        Self.log.info("request \(self.mode.rawValue, privacy: .public) \(stop.label, privacy: .public) fmt=\(Self.fourCC(raw), privacy: .public) max=\(settings.maxPhotoDimensions.width)x\(settings.maxPhotoDimensions.height) prio=\(settings.photoQualityPrioritization.rawValue) bias=\(stop.device.exposureTargetBias)")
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

        // 4 Classic Professional 35mm-Equivalent Optical Presets (zero 24mm distortion, native sensor readouts!):
        // 28mm (Leica Q street) · 35mm (Leica M6 default) · 48mm (Exact 2x Quad-Bayer 12MP optical!) · 100mm (Tele)
        let presets: [Double] = [28, 35, 48, teleMM]
        let stops: [Stop] = presets.map { mm in
            if let tele = teleDevice, abs(mm - teleMM) < 1.0 {
                return Stop(id: "focal@\(Int(mm))mm", label: "\(Int(mm))", focalMM: mm, device: tele, crop: 1)
            }
            return Stop(id: "focal@\(Int(mm))mm", label: "\(Int(mm))", focalMM: mm, device: wide, crop: max(1.0, mm / Self.wideNativeFocalMM))
        }

        let frontDevice = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front)
        let front = frontDevice.map { Stop(id: $0.uniqueID, label: "24", focalMM: 24, device: $0, crop: 1) }

        let minF = ultraWideDevice != nil ? uwMM : 24.0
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

        // Default to 35mm (or restore user's previously chosen focal preset).
        let defaultStop = stops.first { abs($0.focalMM - Self.defaultFocalMM) < 1 } ?? stops[0]
        let initial = (stops + [front].compactMap { $0 }).first { $0.id == preferred } ?? defaultStop
        use(initial)
        session.startRunning()
    }

    private func use(_ stop: Stop, formatChanged: Bool = false, request: Int? = nil, tap: TimeInterval? = nil) {
        let wantsVirtual = !stop.isFront && mode == .proRAW12 && virtualRear != nil
        let device = wantsVirtual ? virtualRear! : stop.device
        let switchingDevice = input?.device != device
        let sameStop = active == stop && !formatChanged && !switchingDevice
        if sameStop {
            if wantsVirtual, (try? device.lockForConfiguration()) != nil {
                let targetFactor = virtualZoomFactor(forFocalMM: stop.focalMM)
                if abs(device.videoZoomFactor - targetFactor) > 0.02 {
                    device.ramp(toVideoZoomFactor: targetFactor, withRate: 12.0)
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
            video.deliversPreviewSizedOutputBuffers = true
            let format = video.availableVideoPixelFormatTypes.contains(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
                ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange : kCVPixelFormatType_32BGRA
            video.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: format]
            configureRaw(device, virtual: wantsVirtual)
            session.commitConfiguration()
            if wantsVirtual, !proRAWActive {
                virtualRear = nil
                return use(stop, formatChanged: true, request: request, tap: tap)
            }
            if let c = video.connection(with: .video) {
                if c.isVideoMirroringSupported { c.automaticallyAdjustsVideoMirroring = false; c.isVideoMirrored = stop.isFront }
                if c.isVideoRotationAngleSupported(90) { c.videoRotationAngle = 90 }
            }
            let d = device
            if (try? d.lockForConfiguration()) != nil {
                if d.isFocusModeSupported(.continuousAutoFocus) { d.focusMode = .continuousAutoFocus }
                if d.isGeometricDistortionCorrectionSupported { d.isGeometricDistortionCorrectionEnabled = true }
                if wantsVirtual {
                    d.setPrimaryConstituentDeviceSwitchingBehavior(.auto, restrictedSwitchingBehaviorConditions: [])
                }
                d.unlockForConfiguration()
            }
        }

        if wantsVirtual, (try? device.lockForConfiguration()) != nil {
            let targetFactor = virtualZoomFactor(forFocalMM: stop.focalMM)
            if !switchingDevice && !formatChanged && abs(device.videoZoomFactor - targetFactor) > 0.02 {
                device.ramp(toVideoZoomFactor: targetFactor, withRate: 12.0)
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
            _usesVirtualRear = wantsVirtual
            if !stop.isFront { lockedFocalMM = currentMM }
            zoomStarted = tap
            if switchingDevice || formatChanged {
                generation += 1
                pendingSnapRequest = nil
                lastVFAnchor = nil
                lastFocusTap = nil
            }
            _analyzeExposure = shootsBayer
        }
        if switchingDevice || formatChanged {
            setBias(device, initialBias())
            prepareSettings(resolvedStop)
        }
        publishFormat(resolvedStop)
        let flash = output.supportedFlashModes.contains(.on)
        let matchedPreset = stops.first { abs($0.focalMM - resolvedStop.focalMM) < 0.6 }
        let shouldSyncFocal = request != nil || formatChanged
        DispatchQueue.main.async {
            self.current = stop.isFront ? stop : matchedPreset
            self.isFrontActive = stop.isFront
            if !stop.isFront, shouldSyncFocal { self.focalMM = resolvedStop.focalMM }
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
        if proRAWActive {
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
        let hasBayer = output.availableRawPhotoPixelFormatTypes.contains(where: AVCapturePhotoOutput.isBayerRAWPixelFormat)
        let enableProRAW = output.isAppleProRAWSupported && (mode.proRAW || !hasBayer)
        if output.isAppleProRAWEnabled != enableProRAW { output.isAppleProRAWEnabled = enableProRAW }
        proRAWActive = output.isAppleProRAWEnabled
            && output.availableRawPhotoPixelFormatTypes.contains(where: AVCapturePhotoOutput.isAppleProRAWPixelFormat)
        let isBayerBurstMode = !proRAWActive && hasBayer && mode.bayerBurst
        let dims = d.activeFormat.supportedMaxPhotoDimensions
        func mp(_ x: CMVideoDimensions) -> Int { Int(x.width) * Int(x.height) }
        dims12 = dims.filter { mp($0) <= 14_000_000 }.max { mp($0) < mp($1) }
            ?? dims.min { mp($0) < mp($1) }
        dims48 = proRAWActive && !virtual ? dims.filter { mp($0) >= 40_000_000 }.max { mp($0) < mp($1) } : nil
        if let maximum = dims48 ?? dims12, (output.maxPhotoDimensions.width != maximum.width || output.maxPhotoDimensions.height != maximum.height) {
            output.maxPhotoDimensions = maximum
        }
        let priority: AVCapturePhotoOutput.QualityPrioritization = isBayerBurstMode ? .speed : .quality
        if output.maxPhotoQualityPrioritization != priority { output.maxPhotoQualityPrioritization = priority }
        // CRITICAL iOS rule: AVCapturePhotoBracketSettings requires ZSL & Responsive Capture disabled!
        if output.isZeroShutterLagSupported { output.isZeroShutterLagEnabled = !isBayerBurstMode }
        if output.isResponsiveCaptureSupported { output.isResponsiveCaptureEnabled = !isBayerBurstMode }
        // Never allow Fast Capture Prioritization to degrade Deep Fusion / Photonic Engine optical texture!
        if output.isFastCapturePrioritizationSupported, output.isFastCapturePrioritizationEnabled {
            output.isFastCapturePrioritizationEnabled = false
        }
        if mode.proRAW, !proRAWActive {
            Self.log.error("fallback: no ProRAW on \(d.localizedName, privacy: .public), shooting \(hasBayer ? "Bayer RAW" : "HEIC", privacy: .public)")
        }
    }

    // MARK: - Exposure

    private func initialBias() -> Float {
        biasVote = 0; biasStreak = 0
        return shootsBayer ? -Float(Look.rawCompensation) : 0
    }

    private var shootsBayer: Bool {
        !proRAWActive && output.availableRawPhotoPixelFormatTypes.contains(where: AVCapturePhotoOutput.isBayerRAWPixelFormat)
    }
    private var adaptiveBias: Bool { shootsBayer }

    private func updateBias(highlightShare: Double, peak: Double) {
        guard adaptiveBias, let d = active?.device else { return }
        let vote = highlightShare > 0.02 ? -1 : (highlightShare < 0.002 && peak < 0.8 ? 1 : 0)
        biasStreak = vote == biasVote ? biasStreak + 1 : 1
        biasVote = vote
        guard vote != 0, biasStreak >= 4 else { return }
        let now = lock.withLock { _bias }
        let next = min(0, max(-4 / 3, now + Float(vote) / 3))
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
               frame.generation == request.generation, frame.info["filter"] as? String == request.filter,
               frame.info["userEV"] as? Double == request.exposure,
               ProcessInfo.processInfo.systemUptime - frame.uptime < 0.25 {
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

        let (preview, frame) = lock.withLock {
            (shutterPreviews.removeValue(forKey: id), diagnosticFrames.removeValue(forKey: id))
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
        func s(_ v: Any?) -> String { v.map { String(describing: $0).filter { !$0.isWhitespace } } ?? "?" }
        let line = [
            "capture", p.request, p.label, "lens=" + s(exif?[kCGImagePropertyExifLensModel as String]),
            "raw=\(photo.isRawPhoto)", "proRAW=\(isProRAW)", "fourCC=\(format.map(Self.fourCC) ?? "?")",
            "resolved=\(dims.width)x\(dims.height)", "crop=\(p.crop)", "photoPTS=\(photo.timestamp.seconds)",
            String(format: "%.1fMP", mp / (p.crop * p.crop)),
            "ISO=" + s(exif?[kCGImagePropertyExifISOSpeedRatings as String]), "t=" + s(exif?[kCGImagePropertyExifExposureTime as String]),
            "bias=" + s(exif?[kCGImagePropertyExifExposureBiasValue as String]), "baseline=" + s(dng?["BaselineExposure"]),
            "orientation=" + s(photo.metadata[kCGImagePropertyOrientation as String]),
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
                        vfAnchor: p.vfAnchor, focusPoint: p.focusPoint)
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
                    vfAnchor: existing.vfAnchor, sportMotion: existing.sportMotion, diagnostic: existing.diagnostic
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
                    let preview = lock.withLock { shutterPreviews.removeValue(forKey: id) }
                    firstShot = Shot(
                        ext: "dng", crop: p.crop, filter: p.filter, exposure: p.exposure,
                        captureID: id, delivered: ProcessInfo.processInfo.systemUptime,
                        preview: preview, vfAnchor: p.vfAnchor, focusPoint: p.focusPoint
                    )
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
        lock.withLock { _ = writing.insert(id) }
        Task {
            let mergedData: Data? = await Task.detached(priority: .userInitiated) {
                BayerBurstEngine.merge(frames: frames)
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

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings, error: Error?) {
        let id = resolvedSettings.uniqueID
        let (pendingReq, unfinishedBurst) = lock.withLock { () -> (Pending?, BayerBurstGroup?) in
            let req = pending[id]
            pending[id] = nil
            sensorTimes[id] = nil
            shutterPreviews[id] = nil
            diagnosticFrames[id] = nil
            pulsedShutters.remove(id)
            let burst = bayerBurstGroups.removeValue(forKey: id)
            return (req, burst)
        }
        if let unfinishedBurst {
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

        var img = CIImage(cvPixelBuffer: pb)
        if img.extent.width > img.extent.height {
            img = img.oriented(.right)
            img = img.transformed(by: CGAffineTransform(translationX: -img.extent.minX, y: -img.extent.minY))
        }
        let (k, bias, ev, filter, generation, analyzeExposure, lastZoom) = lock.withLock {
            (_crop, Double(_bias), _exposure, _filter, self.generation, _analyzeExposure, _lastZoomActivity)
        }
        if k > 1.001 {
            let e = img.extent, w = e.width / k, h = e.height / k
            img = img.cropped(to: CGRect(x: e.midX - w / 2, y: e.midY - h / 2, width: w, height: h))
                .transformed(by: CGAffineTransform(translationX: -(e.midX - w / 2), y: -(e.midY - h / 2)))
        }
        // Bound viewfinder GPU workload if hardware ever delivers a full-res frame.
        let maxSide = max(img.extent.width, img.extent.height)
        if maxSide > 1440 {
            let s = 1440 / maxSide
            img = img.transformed(by: CGAffineTransform(scaleX: s, y: s))
        }
        frameCount += 1
        if isSportExposing {
            captureSportExposureFrame(img)
        } else if frameCount % 6 == 0 {
            sampleVFAnchorAsync(img, bias: bias, generation: generation, uptime: now)
        }
        // Pause Bayer adaptiveBias while actively zooming so exposure never jumps mid-zoom.
        if analyzeExposure, !analyzing, frameCount % 12 == 0, now - lastZoom > 0.45 {
            analyzeAsync(img, generation: generation)
        }
        var recipe = Recipe(filter: filter)
        recipe.exposure = ev - bias
        guard let out = Look.applyPreview(recipe, to: img) else { return }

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

        if Diagnostics.enabled, frameCount % 4 == 0,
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

    private func sampleVFAnchorAsync(_ ungradedImg: CIImage, bias: Double, generation: Int, uptime: TimeInterval) {
        let shouldRun: Bool = lock.withLock {
            guard !vfAnchorBusy else { return false }
            vfAnchorBusy = true
            return true
        }
        guard shouldRun else { return }
        analysisQueue.async { [weak self] in
            guard let self else { return }
            defer { self.lock.withLock { self.vfAnchorBusy = false } }
            guard let rawRGB = V2.measureViewfinderAnchor(from: ungradedImg) else { return }
            // Compensate for Bayer ETTR highlight-protection bias (-bias = +1.0 EV) so vfAnchor matches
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
        var r = Recipe(filter: filter, crop: crop)
        r.exposure = min(max(exposure, Recipe.exposureRange.lowerBound), Recipe.exposureRange.upperBound)
        if sportMotion != nil {
            r.isSport = true
        } else {
            r.opticsAperture = LensOptics.defaultAperture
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
            cachedMetalLayer.pixelFormat = .bgra8Unorm
            cachedMetalLayer.framebufferOnly = false
            cachedMetalLayer.colorspace = Look.outputSpace
            cachedMetalLayer.presentsWithTransaction = false
            cachedMetalLayer.contentsGravity = .resizeAspectFill
            addGestureRecognizer(UITapGestureRecognizer(target: self, action: #selector(tapped)))
        }
        required init?(coder: NSCoder) { fatalError() }

        override func layoutSubviews() {
            super.layoutSubviews()
            // Cap live viewfinder drawable at 2x Retina (~800x1066) — cuts GPU pixel shading by 55% with zero visible softness.
            let scale = min(window?.screen.scale ?? 2, 2.0)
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
                self.renderOnMetalQueue(sample.image, onComplete: { [weak camera] in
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
            let nx = min(max(pt.x / bounds.width, 0), 1)
            let ny = min(max(pt.y / bounds.height, 0), 1)
            // Convert portrait view coordinates to 90°-rotated landscape camera sensor coordinates.
            let sensor = CGPoint(x: ny, y: isFront ? nx : (1.0 - nx))
            onTap?(sensor)
        }
    }
}
