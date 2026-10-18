import Foundation

/// Where a run is, from the Mac's side.
public enum RunStage: Equatable, Sendable {
    case idle
    case allocating
    case connecting
    case uploading
    case starting
    case running
    case stopping
    case ended(String)
    case failed(String)

    public var isActive: Bool {
        switch self {
        case .allocating, .connecting, .uploading, .starting, .running, .stopping: return true
        default: return false
        }
    }

    public var title: String {
        switch self {
        case .idle: return "待機中"
        case .allocating: return "GPUを確保中"
        case .connecting: return "接続中"
        case .uploading: return "エンジン送信中"
        case .starting: return "エージェント起動中"
        case .running: return "実行中"
        case .stopping: return "停止中"
        case .ended: return "終了"
        case .failed: return "失敗"
        }
    }
}

public func agentPhaseTitle(_ phase: String) -> String {
    switch phase {
    case "starting": return "開始"
    case "preparing": return "エンジン準備中"
    case "downloading": return "ダウンロード中"
    case "installing": return "セットアップ中"
    case "launching": return "サーバ起動中"
    case "loading": return "モデル読み込み中"
    case "ready": return "稼働中"
    case "stopping": return "停止中"
    case "stopped": return "停止"
    case "error": return "エラー"
    default: return phase
    }
}

/// Everything the UI shows about one recipe's run.
public struct RunSnapshot: Sendable, Equatable {
    public var stage: RunStage = .idle
    public var option: GPUOption?
    public var sessionName: String?
    public var startedAt: Date?
    public var status: AgentStatus?
    public var lastStatusAt: Date?
    public var events: [String] = []

    public init() {}

    /// The server answers through the port forward.
    public var isReady: Bool { stage == .running && status?.phase == "ready" }
}

/// Runs one recipe on Colab: allocates a VM (trying the recipe's GPUs in order), starts the agent with
/// `colab exec` (the agent and its job travel inside the executed code), connects over SSH with the API's port
/// forward, uploads the prebuilt engine if the recipe has one, then follows status.json until the run ends.
/// Shared by the app and the CLI.
public actor SessionRunner {
    public nonisolated let recipe: Recipe
    private var settings: RunSettings
    private let colab: ColabCLI
    private let onUpdate: @Sendable (RunSnapshot) -> Void

    private var snap = RunSnapshot()
    private var record: SessionRecord?
    private var link: SSHLink?
    private var execProcess: LongProcess?
    private var pollTask: Task<Void, Never>?
    private var stopping = false
    private var pollFailures = 0
    private var lastReconnect = Date.distantPast
    private var reconnecting = false
    private var execStartedAt: Date?
    private var execRetried = false
    private var agentSeen = false
    private var execTail: [String] = []

    /// How long the agent may take to write its first status before the start counts as stuck.
    static let agentStartTimeout: TimeInterval = 180

    public init(recipe: Recipe, settings: RunSettings, colab: ColabCLI,
                onUpdate: @escaping @Sendable (RunSnapshot) -> Void) {
        self.recipe = recipe
        self.settings = settings
        self.colab = colab
        self.onUpdate = onUpdate
    }

    public func update(settings: RunSettings) { self.settings = settings }
    public func snapshot() -> RunSnapshot { snap }

    // MARK: - starting

    public func start(preferredGPU: String? = nil) async {
        if snap.stage.isActive { return }
        resetRun()
        if !localPortIsFree(recipe.localPort) {
            fail("このMacのポート\(recipe.localPort)が使用中です。同じポートのレシピやアプリが動いていないか確認してください")
            return
        }
        if recipe.engine == "strata", let zip = recipe.engineZip,
           Paths.findEngineZip(named: zip, custom: settings.engineCacheDir) == nil {
            fail("Strataのエンジン（\(zip)）が見つかりません。engine-cacheフォルダを確認してください")
            return
        }
        set(.allocating)
        var options = recipe.gpuOptions
        if let preferredGPU, let i = options.firstIndex(where: { $0.id == preferredGPU }) {
            options.insert(options.remove(at: i), at: 0)
        }
        var chosen: (GPUOption, String)?
        for option in options {
            if stopping { break }
            let name = SessionRunner.sessionName(for: recipe.id)
            event("\(option.label)を確保しています…")
            do {
                let r = try await colab.new(session: name, gpu: option.gpu, highMem: option.highMem)
                if r.status == 0 {
                    chosen = (option, name)
                    event("\(option.label)を確保しました（\(name)）")
                    break
                }
                event("\(option.label)は確保できませんでした: \(SessionRunner.short(r.output))")
            } catch {
                event("\(option.label)の確保でエラー: \(error.localizedDescription)")
            }
        }
        guard let (option, name) = chosen else {
            if stopping { set(.ended("停止しました")) } else { fail("どのGPUも確保できませんでした") }
            return
        }
        snap.option = option
        snap.sessionName = name
        snap.startedAt = Date()
        let rec = SessionRecord(recipeId: recipe.id, sessionName: name, gpu: option.gpu, highMem: option.highMem,
                                gpuLabel: option.label, startedAt: snap.startedAt!, localPort: recipe.localPort,
                                remotePort: recipe.remotePort)
        record = rec
        SessionStore.upsert(rec)
        if stopping {
            await releaseVM()
            set(.ended("停止しました"))
            return
        }
        do {
            // the agent first: `colab exec` on a new kernel must not overlap other colab CLI processes
            set(.starting)
            try startAgent(session: name, option: option)
            try await connect(rec)
            if recipe.engine == "strata", let zip = recipe.engineZip, let link {
                set(.uploading)
                try await uploadEngine(zip, over: link)
            }
            guard !stopping else { return }
            set(.running)
            startPolling()
        } catch {
            if stopping { return }
            await abort("起動に失敗しました: \(error.localizedDescription)")
        }
    }

    /// Follow a session started earlier (by this Mac, before the app or CLI restarted).
    public func attach(_ rec: SessionRecord) async {
        if snap.stage.isActive { return }
        resetRun()
        record = rec
        agentSeen = true
        snap.option = recipe.gpuOptions.first { $0.gpu == rec.gpu && $0.highMem == rec.highMem }
            ?? GPUOption(gpu: rec.gpu, highMem: rec.highMem, label: rec.gpuLabel)
        snap.sessionName = rec.sessionName
        snap.startedAt = rec.startedAt
        event("実行中のセッション\(rec.sessionName)に再接続します")
        do {
            try await connect(rec)
            set(.running)
            startPolling()
        } catch {
            if stopping { return }
            fail("再接続に失敗しました: \(error.localizedDescription)（VMは動いたままの可能性があります）")
        }
    }

    private func resetRun() {
        stopping = false
        snap = RunSnapshot()
        pollFailures = 0
        execStartedAt = nil
        execRetried = false
        agentSeen = false
        execTail = []
    }

    private func connect(_ rec: SessionRecord) async throws {
        set(.connecting)
        let key = try await SSHLink.ensureKey()
        let link = SSHLink(session: rec.sessionName, colab: colab, key: key)
        self.link = link
        try startMaster(link, rec)
        try await link.waitForMaster(timeout: 120)
        event("SSHでつながりました（このMacの127.0.0.1:\(rec.localPort) → VMの\(rec.remotePort)番）")
    }

    private func startMaster(_ link: SSHLink, _ rec: SessionRecord) throws {
        try link.startMaster(forwards: [(local: rec.localPort, remote: rec.remotePort)],
                             onLine: { [weak self] line in Task { await self?.event("ssh: \(line)") } },
                             onExit: { [weak self] code in Task { await self?.masterExited(code) } })
    }

    private func uploadEngine(_ zip: String, over link: SSHLink) async throws {
        guard let local = Paths.findEngineZip(named: zip, custom: settings.engineCacheDir) else {
            throw CloudLLMError("エンジンのzipが見つかりません: \(zip)")
        }
        let size = (try? FileManager.default.attributesOfItem(atPath: local.path)[.size] as? NSNumber)?.doubleValue
        event("Strataのエンジン（\(Format.bytes(size))）を送っています")
        let t0 = Date()
        try await link.upload(local, to: "\(JobBuilder.remoteDir)/\(zip)", timeout: 1800)
        event("エンジンを送りました（\(Format.duration(Date().timeIntervalSince(t0)))）")
    }

    private func startAgent(session: String, option: GPUOption) throws {
        let agent = try Data(contentsOf: Paths.agentScript)
        let job = try JobBuilder.encode(JobBuilder.job(recipe: recipe, option: option, settings: settings))
        let file = Paths.runDir.appendingPathComponent("launcher-\(recipe.id).py")
        try JobBuilder.launcher(agentSource: agent, job: job).write(to: file, atomically: true, encoding: .utf8)
        try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
        execStartedAt = Date()
        execProcess = try colab.exec(session: session, file: file, timeoutSeconds: 7 * 24 * 3600,
                                     onLine: { [weak self] line in Task { await self?.execLine(line) } },
                                     onExit: { [weak self] code in Task { await self?.agentExecExited(code) } })
        event("エージェントを起動しました")
    }

    private func execLine(_ line: String) {
        execTail.append(line)
        if execTail.count > 60 { execTail.removeFirst(execTail.count - 60) }
        if line.contains("agent started for") { agentSeen = true }
        // before the agent writes status.json, the CLI's own messages are the only clue to what goes wrong
        if !agentSeen && (line.hasPrefix("[colab]") || line.contains("Traceback") || line.contains("Error")) {
            event("colab exec: \(line.prefix(300))")
        }
    }

    private func agentExecExited(_ code: Int32) async {
        execProcess = nil
        guard !stopping else { return }
        if !agentSeen && snap.status == nil {
            let tail = execTail.suffix(6).joined(separator: " / ")
            await abort("エージェントを起動できませんでした（colab exec コード\(code)）\(tail.isEmpty ? "" : ": \(tail)")")
            return
        }
        // the kernel keeps running the agent even when the CLI's connection drops; status.json tells the rest
        event("colab execの接続が終わりました（コード\(code)）")
    }

    // MARK: - following the run

    private func startPolling() {
        pollTask?.cancel()
        pollFailures = 0
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self, await self.pollOnce() else { return }
                try? await Task.sleep(nanoseconds: 3_000_000_000)
            }
        }
    }

    /// One look at status.json. Returns false when the run is over.
    private func pollOnce() async -> Bool {
        guard let link, let rec = record, !stopping else { return false }
        do {
            if let data = try await link.read(JobBuilder.remoteStatus, timeout: 25),
               let st = try? JSONDecoder().decode(AgentStatus.self, from: data) {
                pollFailures = 0
                agentSeen = true
                let previous = snap.status?.phase
                snap.status = st
                snap.lastStatusAt = Date()
                if previous != st.phase {
                    event("状態: \(agentPhaseTitle(st.phase))" + ((st.message?.isEmpty == false) ? "（\(st.message!)）" : ""))
                } else {
                    publish()
                }
                if st.phase == "stopped" {
                    await finished("VMが解放されました（\(st.message ?? "")）")
                    return false
                }
                return true
            }
            if snap.status == nil {
                return await checkAgentStart(rec)       // no status yet: the agent is still starting
            }
            pollFailures += 1
        } catch {
            pollFailures += 1
        }
        if pollFailures >= 6 {
            pollFailures = 0
            if let names = try? await colab.sessions(), !names.contains(rec.sessionName) {
                await finished("セッションが終了しました（アイドルによる自動停止など）")
                return false
            }
            if !(await link.masterAlive()) { await reconnectMaster() }
        }
        return true
    }

    /// The agent has not written status.json yet: give it time, retry `colab exec` once, then give up.
    private func checkAgentStart(_ rec: SessionRecord) async -> Bool {
        guard !agentSeen, let started = execStartedAt,
              Date().timeIntervalSince(started) > SessionRunner.agentStartTimeout else { return true }
        if !execRetried, let option = snap.option {
            execRetried = true
            event("エージェントが動き出しません。colab execをやり直します")
            execProcess?.terminate()
            do {
                try startAgent(session: rec.sessionName, option: option)
                return true
            } catch {
                await abort("エージェントを起動できませんでした: \(error.localizedDescription)")
                return false
            }
        }
        await abort("エージェントが動き出しませんでした（colab execの出力: \(execTail.suffix(4).joined(separator: " / "))）")
        return false
    }

    private func masterExited(_ code: Int32) async {
        guard snap.stage == .running, !stopping else { return }
        event("SSH接続が切れました（コード\(code)）")
        await reconnectMaster()
    }

    private func reconnectMaster() async {
        guard let rec = record, let old = link, !stopping, !reconnecting,
              Date().timeIntervalSince(lastReconnect) > 20 else { return }
        reconnecting = true
        lastReconnect = Date()
        defer { reconnecting = false }
        await old.stopMaster()
        let fresh = SSHLink(session: rec.sessionName, colab: colab, key: old.key)
        link = fresh
        do {
            try startMaster(fresh, rec)
            try await fresh.waitForMaster(timeout: 90)
            event("SSHをつなぎ直しました")
        } catch {
            event("SSHの再接続に失敗しました: \(error.localizedDescription)")
        }
    }

    // MARK: - stopping

    public func stop() async {
        guard snap.stage.isActive || record != nil else { return }
        stopping = true
        set(.stopping)
        pollTask?.cancel()
        await releaseVM()
        set(.ended("停止しました"))
    }

    /// A start that cannot go on: release the VM so it does not keep billing.
    private func abort(_ message: String) async {
        stopping = true
        pollTask?.cancel()
        event(message)
        await releaseVM()
        set(.failed(message))
    }

    private func releaseVM() async {
        if let rec = record {
            event("VMを解放しています（\(rec.sessionName)）")
            do {
                let r = try await colab.stop(session: rec.sessionName)
                event(SessionRunner.short(r.output))
            } catch {
                event("colab stopでエラー: \(error.localizedDescription)")
            }
            SessionStore.remove(recipeId: rec.recipeId)
        }
        execProcess?.terminate()
        execProcess = nil
        await link?.stopMaster()
        link = nil
        record = nil
    }

    private func finished(_ message: String) async {
        execProcess?.terminate()
        execProcess = nil
        await link?.stopMaster()
        link = nil
        if let rec = record { SessionStore.remove(recipeId: rec.recipeId) }
        record = nil
        event(message)
        set(.ended(message))
    }

    // MARK: - helpers

    private func publish() { onUpdate(snap) }

    private func set(_ stage: RunStage) {
        snap.stage = stage
        publish()
    }

    private func event(_ text: String) {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        snap.events.append("\(f.string(from: Date())) \(text)")
        if snap.events.count > 300 { snap.events.removeFirst(snap.events.count - 300) }
        publish()
    }

    private func fail(_ message: String) {
        event(message)
        set(.failed(message))
    }

    public static func sessionName(for recipeId: String) -> String {
        let rand = UUID().uuidString.prefix(4).lowercased()
        return "cl-\(recipeId.prefix(28))-\(rand)"
    }

    static func short(_ text: String) -> String {
        let lines = text.split(whereSeparator: \.isNewline).map(String.init).filter { !$0.isEmpty }
        return String((lines.last ?? text).prefix(240))
    }
}
