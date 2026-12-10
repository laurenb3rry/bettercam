import SwiftUI

@main
struct BetterCamApp: App {
    init() {
        if DefinitiveEngine.isActive {
            DefinitiveEngine.warm()
        } else if PhotoEngineV6.isActive {
            PhotoEngineV6.warm()
        } else if PhotoEngineV5.isActive {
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
