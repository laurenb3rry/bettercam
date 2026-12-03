import SwiftUI

@main
struct BetterCamApp: App {
    init() {
        V2.warm()
        DepthEngine.warm()
    }

    var body: some Scene {
        WindowGroup {
            CameraView()
                .preferredColorScheme(.dark)
                .tint(Color("AccentColor"))
                .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in Look.purge() }
        }
    }
}
