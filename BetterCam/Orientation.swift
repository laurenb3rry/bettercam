import CoreMotion
import SwiftUI

/// Physical device orientation sensed via accelerometer gravity (works even when iOS Portrait Orientation Lock is ON,
/// matching Apple's native Camera app). Used to rotate camera chrome labels horizontally and tag landscape captures.
final class OrientationMonitor: ObservableObject {
    enum DeviceOrientation: Equatable {
        case portrait
        case landscapeLeft      // rotated 90° CCW (Dynamic Island on left, USB on right)
        case landscapeRight     // rotated 90° CW  (Dynamic Island on right, USB on left)
        case portraitUpsideDown

        /// SwiftUI rotation angle so labels/icons read upright in the user's hands while chrome layout stays fixed.
        var uiAngle: Angle {
            switch self {
            case .portrait:           return .degrees(0)
            case .landscapeLeft:      return .degrees(90)
            case .landscapeRight:     return .degrees(-90)
            case .portraitUpsideDown: return .degrees(180)
            }
        }

        /// AVCaptureConnection.videoRotationAngle for still capture so landscape photos save horizontally.
        func captureRotationAngle(isFront: Bool) -> CGFloat {
            switch self {
            case .portrait:           return 90
            case .portraitUpsideDown: return 270
            case .landscapeLeft:      return isFront ? 180 : 0
            case .landscapeRight:     return isFront ? 0 : 180
            }
        }

        var isLandscape: Bool { self == .landscapeLeft || self == .landscapeRight }
    }

    @Published private(set) var current: DeviceOrientation = .portrait
    private let motion = CMMotionManager()
    private let queue = OperationQueue()

    // Hysteresis + 2-sample debounce state (mutated exclusively on the serial `queue`).
    private var lastCommitted: DeviceOrientation = .portrait
    private var pendingOrientation: DeviceOrientation?
    private var pendingSamples: Int = 0

    private static let engageThreshold: Double = 0.66
    private static let releaseThreshold: Double = 0.48
    private static let debounceSamplesRequired: Int = 2

    init() {
        queue.name = "bettercam.orientation"
        queue.maxConcurrentOperationCount = 1
        start()
    }

    deinit {
        motion.stopAccelerometerUpdates()
    }

    func start() {
        guard motion.isAccelerometerAvailable, !motion.isAccelerometerActive else { return }
        motion.accelerometerUpdateInterval = 0.08
        motion.startAccelerometerUpdates(to: queue) { [weak self] data, _ in
            guard let self, let a = data?.acceleration else { return }
            // Ignore when device is laid nearly flat (keep last upright orientation).
            guard abs(a.z) < 0.85 else {
                self.pendingOrientation = nil
                self.pendingSamples = 0
                return
            }

            // Release hysteresis: if the current orientation is still supported above `releaseThreshold`,
            // hold steady so handheld tilt around 45° never chatters orientation.
            if Self.isSupported(self.lastCommitted, acceleration: a, threshold: Self.releaseThreshold) {
                self.pendingOrientation = nil
                self.pendingSamples = 0
                return
            }

            // Engage hysteresis: require the new dominant axis to exceed `engageThreshold`.
            let candidate: DeviceOrientation?
            if abs(a.x) >= abs(a.y) {
                if a.x < -Self.engageThreshold {
                    candidate = .landscapeLeft
                } else if a.x > Self.engageThreshold {
                    candidate = .landscapeRight
                } else {
                    candidate = nil
                }
            } else {
                if a.y < -Self.engageThreshold {
                    candidate = .portrait
                } else if a.y > Self.engageThreshold {
                    candidate = .portraitUpsideDown
                } else {
                    candidate = nil
                }
            }

            guard let candidate, candidate != self.lastCommitted else {
                self.pendingOrientation = nil
                self.pendingSamples = 0
                return
            }

            if self.pendingOrientation == candidate {
                self.pendingSamples += 1
            } else {
                self.pendingOrientation = candidate
                self.pendingSamples = 1
            }

            guard self.pendingSamples >= Self.debounceSamplesRequired else { return }
            self.lastCommitted = candidate
            self.pendingOrientation = nil
            self.pendingSamples = 0

            DispatchQueue.main.async {
                if self.current != candidate {
                    self.current = candidate
                }
            }
        }
    }

    private static func isSupported(
        _ orientation: DeviceOrientation,
        acceleration a: CMAcceleration,
        threshold: Double
    ) -> Bool {
        switch orientation {
        case .landscapeLeft:      return a.x < -threshold
        case .landscapeRight:     return a.x > threshold
        case .portrait:           return a.y < -threshold
        case .portraitUpsideDown: return a.y > threshold
        }
    }
}
