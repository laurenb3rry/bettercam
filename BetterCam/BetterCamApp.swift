import SwiftUI

@main
struct BetterCamApp: App {
    init() {
        if PhotoEngineV5.isActive {
            PhotoEngineV5.warm()
        } else {
            V2.warm()
        }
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
