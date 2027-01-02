import SwiftUI
import UIKit

final class AppDelegate: NSObject, UIApplicationDelegate {
    let store = ModelStore()

    func application(
        _ application: UIApplication, handleEventsForBackgroundURLSession identifier: String,
        completionHandler: @escaping () -> Void
    ) {
        store.backgroundCompletion = completionHandler
    }
}

@main
struct LoopyGlimmerApp: App {
    @UIApplicationDelegateAdaptor(AppDelegate.self) private var delegate

    var body: some Scene {
        WindowGroup { ContentView(store: delegate.store) }
    }
}
