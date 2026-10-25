import AppKit
import CloudLLMCore
import SwiftUI

/// One recipe in the window: its runner and the latest snapshot of its run.
@MainActor
final class SessionViewModel: ObservableObject, Identifiable {
    let recipe: Recipe
    @Published var snapshot = RunSnapshot() {
        didSet { announce(from: oldValue) }
    }
    @Published var selectedGPU: String
    private(set) var runner: SessionRunner?
    /// The user pressed stop, so the end of the run needs no notification.
    private var stoppedByUser = false
    /// When a request through the gateway last started this model: the next ones must not start it again.
    var wokenAt: Date?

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

    /// How long the last start on the selected GPU took.
    var expectedStart: TimeInterval? { StartHistory.last(recipeId: recipe.id, gpu: selectedGPU) }

    func start() {
        stoppedByUser = false
        Task { await runner?.start(preferredGPU: selectedGPU) }
    }

    func stop() async {
        stoppedByUser = true
        await runner?.stop()
    }

    func attach(_ rec: SessionRecord) { Task { await runner?.attach(rec) } }

    /// The run is on its way down: the user pressed stop, or the agent is releasing the VM.
    var isStopping: Bool {
        snapshot.stage == .stopping || (snapshot.stage.isActive && ["stopping", "stopped"].contains(snapshot.status?.phase))
    }

    /// The state /v1/models shows for this model.
    var gatewayState: String {
        if snapshot.isReady { return "ready" }
        if isStopping { return "stopping" }
        if snapshot.stage.isActive { return "starting" }
        if case .failed = snapshot.stage { return "failed" }
        return "stopped"
    }

    private func announce(from old: RunSnapshot) {
        let new = snapshot
        if new.isReady && !old.isReady, let after = new.readyAfter {
            Notifier.shared.post(title: "\(recipe.name)が使えます",
                                 body: "起動まで\(Format.duration(after))。\(AppModel.shared.connectionHint(for: recipe))",
                                 recipeId: recipe.id)
        }
        switch new.stage {
        case .failed(let message):
            if case .failed = old.stage { break }
            Notifier.shared.post(title: "\(recipe.name)を起動できませんでした", body: message, recipeId: recipe.id)
        case .ended(let message):
            guard old.stage.isActive, !stoppedByUser else { break }
            Notifier.shared.post(title: "\(recipe.name)が止まりました", body: message, recipeId: recipe.id)
        default:
            break
        }
    }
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
    @Published var gatewayProblem: String?
    private(set) var colab: ColabCLI?
    private var usageTask: Task<Void, Never>?
    private var gateway: Gateway?
    private var gatewayConfig: GatewayConfig?
    private var gatewayRetry: Task<Void, Never>?

    private struct GatewayConfig: Equatable {
        var enabled: Bool
        var port: Int
        var apiKey: String?
    }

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
        startGateway()
    }

    // MARK: - the gateway

    /// (Re)start the gateway when its settings changed, or when it could not start before.
    func startGateway() {
        let config = GatewayConfig(enabled: settings.gatewayEnabled, port: settings.gatewayPort, apiKey: settings.apiKey)
        if config == gatewayConfig && (gateway != nil || !config.enabled) { return }
        gatewayRetry?.cancel()
        gateway?.stop()
        gateway = nil
        gatewayProblem = nil
        gatewayConfig = config
        guard config.enabled, !openGateway(config) else { return }
        // a copy of the app that is still quitting holds the port for a moment: keep trying for a while
        gatewayRetry = Task { [weak self] in
            for _ in 0..<24 {
                try? await Task.sleep(nanoseconds: 5_000_000_000)
                guard let self, !Task.isCancelled, self.gateway == nil, self.gatewayConfig == config else { return }
                if self.openGateway(config) { return }
            }
        }
    }

    private func openGateway(_ config: GatewayConfig) -> Bool {
        let g = Gateway(port: config.port, apiKey: config.apiKey, handlers: GatewayHandlers(
            models: { await MainActor.run { AppModel.shared.gatewayModels() } },
            route: { name in await MainActor.run { AppModel.shared.gatewayRoute(for: name) } }))
        do {
            try g.start { problem in
                DispatchQueue.main.async { MainActor.assumeIsolated { AppModel.shared.gatewayProblem = problem } }
            }
            gateway = g
            gatewayProblem = nil
            return true
        } catch {
            gatewayProblem = error.localizedDescription
            return false
        }
    }

    /// The URL and model name a client should use for a recipe.
    func connectionHint(for recipe: Recipe) -> String {
        settings.gatewayEnabled && gatewayProblem == nil
            ? "Base URL \(settings.gatewayEndpoint)・モデル名 \(recipe.id)"
            : "Base URL \(recipe.endpoint)・モデル名 \(recipe.servedModelName)"
    }

    func gatewayModels() -> [GatewayModel] {
        sessions.flatMap { vm in
            [GatewayModel(id: vm.recipe.id, name: vm.recipe.name, state: vm.gatewayState)]
                + (vm.recipe.variants ?? []).map {
                    GatewayModel(id: $0.id, name: "\(vm.recipe.name)・\($0.label)", state: vm.gatewayState)
                }
        }
    }

    /// Which run a request's "model" goes to: a recipe's id or one of its variants', or the engine's own name for it.
    func gatewayRoute(for requested: String?) -> GatewayRoute {
        let ids = sessions.flatMap(\.recipe.gatewayNames).joined(separator: ", ")
        guard let requested, !requested.isEmpty else {
            let ready = sessions.filter { $0.snapshot.isReady }
            if ready.count == 1 { return route(to: ready[0]) }
            return .refuse(status: 400, code: "model_required",
                           message: "\"model\" にモデル名を指定してください（\(ids)）", retryAfter: nil)
        }
        var matches = sessions.filter { $0.recipe.gatewayNames.contains(requested) }
        if matches.isEmpty { matches = sessions.filter { $0.recipe.servedModelName == requested } }
        guard !matches.isEmpty else {
            return .refuse(status: 404, code: "model_not_found",
                           message: "モデル \(requested) はありません。使えるのは \(ids) です", retryAfter: nil)
        }
        // two recipes can share the engine's name: the one that runs wins
        if let vm = matches.first(where: { $0.snapshot.isReady }) ?? matches.first(where: { $0.snapshot.stage.isActive }) {
            return route(to: vm, fields: vm.recipe.requestFields(forModel: requested) ?? [:])
        }
        guard matches.count == 1 else {
            return .refuse(status: 400, code: "model_ambiguous",
                           message: "\(requested) だと \(matches.map(\.recipe.id).joined(separator: " と ")) のどれか分かりません。レシピのIDで指定してください",
                           retryAfter: nil)
        }
        return route(to: matches[0], fields: matches[0].recipe.requestFields(forModel: requested) ?? [:])
    }

    private func route(to vm: SessionViewModel, fields: [String: JSONValue] = [:]) -> GatewayRoute {
        let snap = vm.snapshot
        if snap.isReady { return .forward(port: vm.recipe.localPort, model: vm.recipe.servedModelName, fields: fields) }
        if vm.isStopping {
            return .refuse(status: 503, code: "model_stopping",
                           message: "\(vm.recipe.name)は止めているところです。止まってから送ると、もう一度起動します",
                           retryAfter: 15)
        }
        if snap.stage.isActive || (vm.wokenAt.map { Date().timeIntervalSince($0) < 30 } ?? false) {
            return .refuse(status: 503, code: "model_starting", message: startingMessage(vm), retryAfter: 30)
        }
        if case .failed(let message) = snap.stage {
            return .refuse(status: 503, code: "model_failed",
                           message: "\(vm.recipe.name)は前回の起動に失敗しました（\(message)）。アプリで確かめてから起動してください",
                           retryAfter: nil)
        }
        guard settings.wakeOnRequest else {
            return .refuse(status: 503, code: "model_stopped",
                           message: "\(vm.recipe.name)は止まっています。Cloud LLMのアプリから起動してください", retryAfter: nil)
        }
        if let problem {
            return .refuse(status: 503, code: "not_ready", message: problem, retryAfter: nil)
        }
        if let other = sessions.first(where: {
            $0.id != vm.id && $0.snapshot.stage.isActive && $0.recipe.localPort == vm.recipe.localPort
        }) {
            return .refuse(status: 409, code: "port_in_use",
                           message: "\(other.recipe.name)が同じポート\(vm.recipe.localPort)で動いているので、\(vm.recipe.name)は起動できません。先に止めてください",
                           retryAfter: nil)
        }
        vm.wokenAt = Date()
        vm.start()
        Notifier.shared.post(title: "\(vm.recipe.name)を起動します", body: "止まっているモデルにリクエストが来ました。",
                             recipeId: vm.recipe.id)
        let eta = vm.expectedStart.map { "前回は\(Format.duration($0))で使えるようになりました。" } ?? ""
        return .refuse(status: 503, code: "model_starting",
                       message: "\(vm.recipe.name)を起動します。\(eta)使えるようになったら送り直してください", retryAfter: 30)
    }

    private func startingMessage(_ vm: SessionViewModel) -> String {
        let snap = vm.snapshot
        var detail = snap.status.map { agentPhaseTitle($0.phase) } ?? snap.stage.title
        if snap.status?.phase == "downloading", let f = snap.status?.download?.fraction {
            detail += " \(Int(f * 100))%"
        }
        if let expected = snap.expectedStartSeconds, let t0 = snap.requestedAt {
            let left = max(60, expected - Date().timeIntervalSince(t0))
            detail += "・あと約\(Int((left / 60).rounded(.up)))分"
        }
        return "\(vm.recipe.name)を起動しています（\(detail)）。使えるようになったら送り直してください"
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
        MainActor.assumeIsolated { Notifier.shared.setUp() }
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
