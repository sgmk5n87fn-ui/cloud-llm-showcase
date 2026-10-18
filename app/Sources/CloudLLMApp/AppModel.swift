import AppKit
import CloudLLMCore
import SwiftUI

/// One recipe in the window: its runner and the latest snapshot of its run.
@MainActor
final class SessionViewModel: ObservableObject, Identifiable {
    let recipe: Recipe
    @Published var snapshot = RunSnapshot()
    @Published var selectedGPU: String
    private(set) var runner: SessionRunner?

    nonisolated var id: String { recipe.id }

    init(recipe: Recipe) {
        self.recipe = recipe
        self.selectedGPU = recipe.gpuOptions.first?.id ?? ""
    }

    func configure(colab: ColabCLI, settings: RunSettings) {
        if let runner {
            Task { await runner.update(settings: settings) }
            return
        }
        runner = SessionRunner(recipe: recipe, settings: settings, colab: colab) { [weak self] snap in
            DispatchQueue.main.async {
                MainActor.assumeIsolated { self?.snapshot = snap }
            }
        }
    }

    var selectedOption: GPUOption? { recipe.gpuOptions.first { $0.id == selectedGPU } ?? recipe.gpuOptions.first }

    func start() { Task { await runner?.start(preferredGPU: selectedGPU) } }
    func stop() async { await runner?.stop() }
    func attach(_ rec: SessionRecord) { Task { await runner?.attach(rec) } }
}

@MainActor
final class AppModel: ObservableObject {
    static let shared = AppModel()

    @Published var recipes: [Recipe] = []
    @Published var sessions: [SessionViewModel] = []
    @Published var usage: ColabUsage?
    @Published var settings = RunSettings.load()
    @Published var problem: String?
    @Published var selection: String?
    private(set) var colab: ColabCLI?
    private var usageTask: Task<Void, Never>?

    private init() {
        reload()
    }

    func reload() {
        colab = ColabCLI.locate(custom: settings.colabPath)
        do {
            recipes = try RecipeStore.load()
            problem = colab == nil
                ? "colabコマンドが見つかりません。設定でパスを指定するか、uv tool install google-colab-cli でインストールしてください。"
                : nil
        } catch {
            recipes = []
            problem = error.localizedDescription
        }
        let existing = Dictionary(uniqueKeysWithValues: sessions.map { ($0.id, $0) })
        sessions = recipes.map { existing[$0.id] ?? SessionViewModel(recipe: $0) }
        if selection == nil || !sessions.contains(where: { $0.id == selection }) { selection = sessions.first?.id }
        if let colab {
            for s in sessions { s.configure(colab: colab, settings: settings) }
        }
        reattach()
        startUsagePolling()
    }

    /// Reconnect to sessions this Mac started before the app last quit; forget the ones Colab no longer has.
    func reattach() {
        guard let colab else { return }
        let records = SessionStore.all()
        guard !records.isEmpty else { return }
        Task {
            let names = try? await colab.sessions()
            for rec in records {
                if let names, !names.contains(rec.sessionName) {
                    SessionStore.remove(recipeId: rec.recipeId)
                    continue
                }
                if let vm = sessions.first(where: { $0.id == rec.recipeId }), !vm.snapshot.stage.isActive {
                    vm.attach(rec)
                }
            }
        }
    }

    func startUsagePolling() {
        usageTask?.cancel()
        guard let colab else { return }
        usageTask = Task { [weak self] in
            while !Task.isCancelled {
                if let u = try? await colab.usage() { self?.usage = u }
                let active = self?.runningCount ?? 0 > 0
                try? await Task.sleep(nanoseconds: UInt64(active ? 60 : 300) * 1_000_000_000)
            }
        }
    }

    func refreshUsage() {
        guard let colab else { return }
        Task { if let u = try? await colab.usage() { usage = u } }
    }

    func saveSettings() {
        try? settings.save()
        reload()
    }

    var runningCount: Int { sessions.filter { $0.snapshot.stage.isActive }.count }

    func stopAll() async {
        for s in sessions where s.snapshot.stage.isActive { await s.stop() }
    }
}

/// Asks what to do with running VMs when the app quits, and brings the window up when launched without a bundle.
final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        let running = MainActor.assumeIsolated { AppModel.shared.runningCount }
        guard running > 0 else { return .terminateNow }
        let alert = NSAlert()
        alert.messageText = "実行中のVMが\(running)台あります"
        alert.informativeText = "アプリを終了してもVMは動き続け、アイドルが続くと自動で止まります。いま止めると課金もすぐ止まります。"
        alert.addButton(withTitle: "VMを止めて終了")
        alert.addButton(withTitle: "VMは残して終了")
        alert.addButton(withTitle: "キャンセル")
        switch alert.runModal() {
        case .alertFirstButtonReturn:
            Task { @MainActor in
                await AppModel.shared.stopAll()
                sender.reply(toApplicationShouldTerminate: true)
            }
            return .terminateLater
        case .alertSecondButtonReturn:
            return .terminateNow
        default:
            return .terminateCancel
        }
    }
}
