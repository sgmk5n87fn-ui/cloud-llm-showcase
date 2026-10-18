import CloudLLMCore
import Foundation

/// Prints a run's progress to the terminal: every new event, and the download / idle numbers now and then.
final class Printer: @unchecked Sendable {
    private let lock = NSLock()
    private var printedEvents = 0
    private var lastProgress = Date.distantPast
    private var lastPhase = ""

    func show(_ s: RunSnapshot) {
        lock.lock(); defer { lock.unlock() }
        if s.events.count < printedEvents { printedEvents = 0 }
        for line in s.events.dropFirst(printedEvents) { print(line) }
        printedEvents = s.events.count
        guard let st = s.status else { return }
        let phaseChanged = st.phase != lastPhase
        lastPhase = st.phase
        if !phaseChanged && Date().timeIntervalSince(lastProgress) < 15 { return }
        lastProgress = Date()
        switch st.phase {
        case "downloading":
            if let d = st.download {
                let pct = d.fraction.map { String(format: "%.0f%%", $0 * 100) } ?? "?"
                print("    ダウンロード \(Format.bytes(d.bytesDone)) / \(Format.bytes(d.bytesTotal)) (\(pct)) "
                      + "\(Format.rate(d.rateBps)) 残り\(Format.duration(d.etaSeconds))")
            }
        case "installing", "loading", "preparing":
            if let m = st.message, !m.isEmpty { print("    \(m.prefix(160))") }
        case "ready":
            let gpu = st.gpu.map { g in
                "GPU \(Int(g.utilPct ?? 0))% VRAM \(Int((g.memUsedMib ?? 0) / 1024))/\(Int((g.memTotalMib ?? 0) / 1024))GiB"
            } ?? ""
            let idle = st.activity?.idleSeconds.map { "アイドル\(Format.duration($0))" } ?? ""
            let tps = st.decodeTokensPerSecond.map { String(format: "生成 %.1f tok/s", $0) } ?? ""
            print("    稼働中 \(gpu) \(idle) \(tps)")
        default:
            break
        }
    }
}

func usage() {
    print("""
    使い方:
      cloudllm list                   レシピの一覧
      cloudllm run <recipe> [--gpu G4|A100-highmem|L4] [--keep]
                                      起動して接続を保つ（Ctrl-Cで停止。--keepならVMは残す）
      cloudllm ping <recipe>          動いているモデルに短い質問を送る
      cloudllm stop <recipe>          VMを止める
      cloudllm status                 このMacが記録しているセッションと残高
    """)
}

func option(_ name: String, in args: [String]) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    return args[i + 1]
}

func run(_ recipe: Recipe, _ args: [String], _ settings: RunSettings, _ colab: ColabCLI) async -> Never {
    let keep = args.contains("--keep")
    let printer = Printer()
    let runner = SessionRunner(recipe: recipe, settings: settings, colab: colab) { printer.show($0) }
    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    var sources: [DispatchSourceSignal] = []
    for sig in [SIGINT, SIGTERM] {
        let s = DispatchSource.makeSignalSource(signal: sig, queue: .global())
        s.setEventHandler {
            Task {
                if keep {
                    print("VMは動かしたまま終了します（止めるには: cloudllm stop \(recipe.id)）")
                    exit(0)
                }
                print("停止しています…")
                await runner.stop()
                exit(0)
            }
        }
        s.resume()
        sources.append(s)
    }
    if let rec = SessionStore.record(for: recipe.id) {
        await runner.attach(rec)
    } else {
        await runner.start(preferredGPU: option("--gpu", in: args))
    }
    var announced = false
    while true {
        let s = await runner.snapshot()
        switch s.stage {
        case .ended(let m):
            print("終了: \(m)")
            exit(0)
        case .failed(let m):
            print("失敗: \(m)")
            exit(1)
        default:
            if s.isReady && !announced {
                announced = true
                print("""
                ==> 使えます: \(recipe.endpoint)  （model: \(recipe.servedModelName)）
                    Ctrl-Cで停止\(keep ? "せずに終了" : "")
                """)
            }
        }
        try? await Task.sleep(nanoseconds: 1_000_000_000)
    }
}

func ping(_ recipe: Recipe, _ settings: RunSettings) async -> Int32 {
    var req = URLRequest(url: URL(string: "\(recipe.endpoint)/chat/completions")!)
    req.httpMethod = "POST"
    req.setValue("application/json", forHTTPHeaderField: "Content-Type")
    if let key = settings.apiKey, !key.isEmpty { req.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
    let body: [String: Any] = ["model": recipe.servedModelName, "max_tokens": 200,
                               "messages": [["role": "user", "content": "日本語で、一文だけ自己紹介してください。"]]]
    req.httpBody = try? JSONSerialization.data(withJSONObject: body)
    req.timeoutInterval = 300
    let t0 = Date()
    do {
        let (data, resp) = try await URLSession.shared.data(for: req)
        let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
        let dt = Date().timeIntervalSince(t0)
        guard code == 200,
              let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let msg = ((obj["choices"] as? [[String: Any]])?.first?["message"]) as? [String: Any] else {
            print("HTTP \(code): \(String(decoding: data, as: UTF8.self).prefix(500))")
            return 1
        }
        let usage = obj["usage"] as? [String: Any]
        let completion = (usage?["completion_tokens"] as? NSNumber)?.doubleValue
        print("応答（\(String(format: "%.1f", dt))秒" + (completion.map { String(format: "、%.0f tokens", $0) } ?? "") + "）:")
        print((msg["content"] as? String) ?? "(内容なし)")
        if let r = msg["reasoning_content"] as? String, !r.isEmpty { print("（思考 \(r.count)文字）") }
        return 0
    } catch {
        print("接続できません: \(error.localizedDescription)")
        return 1
    }
}

// line-buffered even when the output goes to a file or a pipe
setvbuf(stdout, nil, _IOLBF, 0)

var args = Array(CommandLine.arguments.dropFirst())
guard let command = args.first else {
    usage()
    exit(2)
}
args.removeFirst()
let settings = RunSettings.load()
let recipes: [Recipe]
do {
    recipes = try RecipeStore.load()
} catch {
    fputs("レシピを読めません: \(error.localizedDescription)\n", stderr)
    exit(1)
}

func recipe(_ id: String?) -> Recipe {
    guard let id, let r = recipes.first(where: { $0.id == id }) else {
        fputs("レシピが見つかりません: \(id ?? "(なし)")（cloudllm list で一覧）\n", stderr)
        exit(2)
    }
    return r
}

func colab() -> ColabCLI {
    guard let c = ColabCLI.locate(custom: settings.colabPath) else {
        fputs("colab コマンドが見つかりません（uv tool install google-colab-cli）\n", stderr)
        exit(1)
    }
    return c
}

switch command {
case "list":
    for r in recipes {
        print("\(r.id)\n    \(r.name)  [\(r.engineLabel)]  \(r.endpoint)  model=\(r.servedModelName)\n    GPU: "
              + r.gpuOptions.map { "\($0.label)\($0.estCuPerHour.map { "（約\(Format.cu($0))CU/時）" } ?? "")" }
                .joined(separator: " → "))
    }
case "run":
    await run(recipe(args.first), args, settings, colab())
case "ping":
    exit(await ping(recipe(args.first), settings))
case "stop":
    let r = recipe(args.first)
    guard let rec = SessionStore.record(for: r.id) else {
        print("このレシピの実行中セッションは記録されていません")
        exit(0)
    }
    let out = try? await colab().stop(session: rec.sessionName)
    print(out?.output ?? "")
    SessionStore.remove(recipeId: r.id)
case "status":
    let recs = SessionStore.all()
    if recs.isEmpty { print("記録されたセッションはありません") }
    for rec in recs {
        print("\(rec.recipeId)  \(rec.sessionName)  \(rec.gpuLabel)  開始 \(rec.startedAt)  127.0.0.1:\(rec.localPort)")
    }
    let c = colab()
    if let names = try? await c.sessions() { print("Colab上のセッション: \(names.isEmpty ? "なし" : names.joined(separator: ", "))") }
    if let u = try? await c.usage() {
        print("残高 \(Format.cu(u.balance)) CU、レート \(Format.cu(u.ratePerHour)) CU/時、割り当て \(u.assignments ?? 0)")
    }
default:
    usage()
    exit(2)
}
