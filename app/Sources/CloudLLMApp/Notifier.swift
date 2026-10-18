import AppKit
import UserNotifications

/// macOS notifications for runs that change while nobody is looking: a start can take ten minutes.
@MainActor
final class Notifier: NSObject, ObservableObject, UNUserNotificationCenterDelegate {
    static let shared = Notifier()

    /// Whether macOS lets the app notify (nil: not known yet, or no app bundle).
    @Published private(set) var allowed: Bool?

    /// Notifications need an app bundle; `swift run` has none, and the notification center would crash it.
    var available: Bool {
        Bundle.main.bundleIdentifier != nil && Bundle.main.bundleURL.pathExtension == "app"
    }

    func setUp() {
        guard available else { return }
        let center = UNUserNotificationCenter.current()
        center.delegate = self
        center.requestAuthorization(options: [.alert, .sound]) { granted, error in
            NSLog("Cloud LLM notifications: %@", granted ? "allowed" : "not allowed (\(error?.localizedDescription ?? "declined"))")
            DispatchQueue.main.async { MainActor.assumeIsolated { Notifier.shared.refresh() } }
        }
    }

    func refresh() {
        guard available else { return }
        UNUserNotificationCenter.current().getNotificationSettings { settings in
            let ok = [.authorized, .provisional].contains(settings.authorizationStatus)
            DispatchQueue.main.async { MainActor.assumeIsolated { Notifier.shared.allowed = ok } }
        }
    }

    func post(title: String, body: String, recipeId: String) {
        guard available else { return }
        let content = UNMutableNotificationContent()
        content.title = title
        content.body = body
        content.sound = .default
        content.userInfo = ["recipe": recipeId]
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: UUID().uuidString, content: content,
                                                                     trigger: nil))
    }

    // show them while the app is in front too
    nonisolated func userNotificationCenter(_ center: UNUserNotificationCenter, willPresent notification: UNNotification,
                                            withCompletionHandler completionHandler: @escaping (UNNotificationPresentationOptions) -> Void) {
        completionHandler([.banner, .list, .sound])
    }

    // a click brings up the window with that model selected
    nonisolated func userNotificationCenter(_ center: UNUserNotificationCenter, didReceive response: UNNotificationResponse,
                                            withCompletionHandler completionHandler: @escaping () -> Void) {
        let recipeId = response.notification.request.content.userInfo["recipe"] as? String
        DispatchQueue.main.async {
            MainActor.assumeIsolated {
                if let recipeId { AppModel.shared.selection = recipeId }
                NSApp.activate(ignoringOtherApps: true)
                NSApp.windows.first { $0.canBecomeMain }?.makeKeyAndOrderFront(nil)
            }
        }
        completionHandler()
    }
}
