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
        motion.accelerometerUpdateInterval = 0.12
        motion.startAccelerometerUpdates(to: queue) { [weak self] data, _ in
            guard let self, let a = data?.acceleration else { return }
            // Ignore when device is laid nearly flat (keep last upright orientation).
            guard abs(a.z) < 0.85 else { return }
            let threshold = 0.60
            let next: DeviceOrientation?
            if a.x < -threshold {
                next = .landscapeLeft
            } else if a.x > threshold {
                next = .landscapeRight
            } else if a.y < -threshold {
                next = .portrait
            } else if a.y > threshold {
                next = .portraitUpsideDown
            } else {
                next = nil
            }
            guard let next else { return }
            DispatchQueue.main.async {
                if self.current != next {
                    self.current = next
                }
            }
        }
    }
}
