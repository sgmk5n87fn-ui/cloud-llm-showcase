import CloudLLMCore
import SwiftUI

@main
struct CloudLLMApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @ObservedObject private var model = AppModel.shared

    var body: some Scene {
        Window("Cloud LLM", id: "main") {
            ContentView()
                .environmentObject(model)
                .frame(minWidth: 900, minHeight: 620)
        }
        Settings {
            SettingsView()
                .environmentObject(model)
        }
        MenuBarExtra {
            MenuBarContent()
                .environmentObject(model)
        } label: {
            Image(systemName: model.runningCount > 0 ? "cloud.fill" : "cloud")
        }
    }
}

struct MenuBarContent: View {
    @EnvironmentObject var model: AppModel
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        if model.runningCount == 0 {
            Text("実行中のモデルはありません")
        }
        ForEach(model.sessions.filter { $0.snapshot.stage.isActive }) { vm in
            let phase = vm.snapshot.status.map { agentPhaseTitle($0.phase) } ?? vm.snapshot.stage.title
            Text("\(vm.recipe.name) — \(phase)")
            Button("\(vm.recipe.name)を停止") { Task { await vm.stop() } }
        }
        Divider()
        if let u = model.usage {
            Text("残高 \(Format.cu(u.balance)) CU・レート \(Format.cu(u.ratePerHour)) CU/時")
        }
        Button("Cloud LLMを開く") {
            openWindow(id: "main")
            NSApp.activate(ignoringOtherApps: true)
        }
        Divider()
        Button("終了") { NSApp.terminate(nil) }
    }
}
