import AppKit
import CloudLLMCore
import SwiftUI

struct StatusPill: View {
    let snapshot: RunSnapshot

    var body: some View {
        let (text, color) = describe()
        HStack(spacing: 5) {
            Circle().fill(color).frame(width: 8, height: 8)
            Text(text).font(.caption)
        }
        .padding(.horizontal, 8).padding(.vertical, 3)
        .background(color.opacity(0.12), in: Capsule())
    }

    private func describe() -> (String, Color) {
        switch snapshot.stage {
        case .idle: return ("待機中", .gray)
        case .ended: return ("停止", .gray)
        case .failed: return ("失敗", .red)
        case .stopping: return ("停止中", .orange)
        case .running:
            guard let st = snapshot.status else { return ("起動中", .blue) }
            switch st.phase {
            case "ready": return ("稼働中", .green)
            case "error": return ("エラー", .red)
            default: return (agentPhaseTitle(st.phase), .blue)
            }
        default: return (snapshot.stage.title, .blue)
        }
    }
}

struct StepTimeline: View {
    let current: RunStep
    let failed: Bool
    let finished: Bool

    var body: some View {
        let steps = RunStep.allCases
        let index = steps.firstIndex(of: current) ?? 0
        HStack(spacing: 0) {
            ForEach(Array(steps.enumerated()), id: \.offset) { i, step in
                let done = i < index || (i == index && (current == .ready || finished))
                let here = i == index && !done
                VStack(spacing: 6) {
                    ZStack {
                        Circle().fill(color(done: done, here: here)).frame(width: 22, height: 22)
                        if done {
                            Image(systemName: "checkmark").font(.caption2.bold()).foregroundStyle(.white)
                        } else if here && failed {
                            Image(systemName: "xmark").font(.caption2.bold()).foregroundStyle(.white)
                        } else if here {
                            ProgressView().controlSize(.mini)
                        }
                    }
                    Text(step.title).font(.caption2).foregroundStyle(here || done ? .primary : .secondary)
                        .lineLimit(1).minimumScaleFactor(0.75)
                }
                .frame(maxWidth: .infinity)
                if i < steps.count - 1 {
                    Rectangle().fill(i < index ? Color.accentColor : Color.secondary.opacity(0.25))
                        .frame(height: 2).frame(maxWidth: 24).offset(y: -9)
                }
            }
        }
        .padding(.vertical, 6)
    }

    private func color(done: Bool, here: Bool) -> Color {
        if here && failed { return .red }
        if done { return .accentColor }
        if here { return .accentColor.opacity(0.25) }
        return .secondary.opacity(0.2)
    }
}

struct Card<Content: View>: View {
    let title: String
    let systemImage: String
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label(title, systemImage: systemImage).font(.headline)
            content
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 10))
    }
}

struct DownloadCard: View {
    let download: AgentStatus.Download

    var body: some View {
        Card(title: "ダウンロード", systemImage: "arrow.down.circle") {
            ProgressView(value: download.fraction ?? 0)
            HStack {
                Text("\(Format.bytes(download.bytesDone)) / \(Format.bytes(download.bytesTotal))")
                Spacer()
                Text(Format.rate(download.rateBps))
                Text("残り \(Format.duration(download.etaSeconds))").foregroundStyle(.secondary)
            }
            .font(.callout.monospacedDigit())
        }
    }
}

struct EndpointCard: View {
    let recipe: Recipe
    let settings: RunSettings
    let gatewayProblem: String?
    /// While the model is ready.
    let activity: AgentStatus.Activity?

    private var viaGateway: Bool { settings.gatewayEnabled && gatewayProblem == nil }

    var body: some View {
        Card(title: "接続先（OpenAI互換API）", systemImage: "network") {
            CopyRow(label: "Base URL", value: viaGateway ? settings.gatewayEndpoint : recipe.endpoint)
            CopyRow(label: "モデル名", value: viaGateway ? recipe.id : recipe.servedModelName)
            if viaGateway {
                ForEach(recipe.variants ?? [], id: \.id) { v in
                    CopyRow(label: v.label, value: v.id)
                }
            }
            CopyRow(label: "APIキー", value: (settings.apiKey?.isEmpty == false) ? settings.apiKey! : "（不要。任意の文字列でOK）",
                    copyValue: settings.apiKey ?? "")
            if let a = activity {
                let idle = Format.duration(a.idleSeconds)
                let auto = (a.autoStopMinutes ?? 0) > 0 ? "・\(Int(a.autoStopMinutes!))分アイドルで自動停止" : ""
                Text("リクエスト \(Int(a.requests ?? 0))件・処理中 \(Int(a.inFlight ?? 0))件・アイドル \(idle)\(auto)")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if let gatewayProblem {
                Label(gatewayProblem, systemImage: "exclamationmark.triangle.fill").font(.caption).foregroundStyle(.orange)
            }
            Text(note).font(.caption).foregroundStyle(.secondary)
        }
    }

    private var note: String {
        guard viaGateway else {
            return "このMacの中だけで、モデルが動いている間だけ使えます（SSHのポートフォワード）。チャットアプリやHermesには上のURLとモデル名を設定してください。"
        }
        let wake = settings.wakeOnRequest
            ? "止まっているときにリクエストが来ると起動します（起動中は503と残り時間を返します）。"
            : "止まっているときのリクエストには503を返します。"
        return "このURLは全部のモデルで共通で、モデル名で切り替わります。アプリが動いている間、このMacの中だけで使えます。\(wake)"
            + "直接つなぐなら \(recipe.endpoint)（モデル名 \(recipe.servedModelName)、動いている間だけ）。" + variantNote
    }

    /// What the variant names do (only Strata's speed projection so far).
    private var variantNote: String {
        guard let v = recipe.variants?.first, v.request["experimental_speed_projection"]?.bool == true else { return "" }
        return "「\(v.label)」の名前で送ると、Strataの実験的な機能（experimental speed projection、拒否の方向を打ち消すベクトル）を"
            + "そのリクエストだけオンにします。コードの質は少し落ちるので、ロールプレイ向けです。"
            + "同じVMでオンとオフを交互に使うと、そのたびに会話を読み直します。"
    }
}

struct CopyRow: View {
    let label: String
    let value: String
    var copyValue: String?

    var body: some View {
        HStack {
            Text(label).frame(width: 80, alignment: .leading).foregroundStyle(.secondary)
            Text(value).font(.body.monospaced()).textSelection(.enabled)
            Spacer()
            if !(copyValue ?? value).isEmpty {
                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(copyValue ?? value, forType: .string)
                } label: {
                    Image(systemName: "doc.on.doc")
                }
                .buttonStyle(.borderless)
                .help("コピー")
            }
        }
    }
}

struct StatsGrid: View {
    let status: AgentStatus

    var body: some View {
        Card(title: "VMの様子", systemImage: "gauge.with.dots.needle.33percent") {
            Grid(alignment: .leading, horizontalSpacing: 28, verticalSpacing: 8) {
                if let g = status.gpu {
                    GridRow {
                        stat("GPU", g.name ?? "–")
                        stat("使用率", g.utilPct.map { "\(Int($0))%" } ?? "–")
                        stat("VRAM", vram(g))
                        stat("温度・電力", "\(g.tempC.map { "\(Int($0))℃" } ?? "–")・\(g.powerW.map { "\(Int($0))W" } ?? "–")")
                    }
                }
                if let h = status.host {
                    GridRow {
                        stat("RAM空き", h.ramAvailableGb.map { String(format: "%.0f / %.0f GB", $0, h.ramTotalGb ?? 0) } ?? "–")
                        stat("ディスク空き", h.diskFreeGb.map { String(format: "%.0f GB", $0) } ?? "–")
                        stat("ロード", h.load.map { String(format: "%.1f", $0) } ?? "–")
                        stat("生成速度", status.decodeTokensPerSecond.map { String(format: "%.1f tok/s", $0) } ?? "–")
                    }
                }
            }
        }
    }

    private func vram(_ g: AgentStatus.GPU) -> String {
        guard let used = g.memUsedMib, let total = g.memTotalMib, total > 0 else { return "–" }
        return String(format: "%.1f / %.1f GiB", used / 1024, total / 1024)
    }

    private func stat(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.callout.monospacedDigit())
        }
    }
}

struct CostCard: View {
    let snapshot: RunSnapshot
    let usage: ColabUsage?
    let runningCount: Int

    var body: some View {
        Card(title: "費用", systemImage: "yensign.circle") {
            TimelineView(.periodic(from: .now, by: 1)) { context in
                let elapsed = snapshot.startedAt.map { context.date.timeIntervalSince($0) }
                let rate = snapshot.option?.estCuPerHour
                let used = (elapsed != nil && rate != nil) ? rate! * elapsed! / 3600 : nil
                HStack(spacing: 28) {
                    value("経過", snapshot.stage.isActive ? Format.duration(elapsed) : "–")
                    value("このGPUの目安", rate.map { "\(Format.cu($0)) CU/時" } ?? "–")
                    value("推定消費", snapshot.stage.isActive ? used.map { "\(Format.cu($0)) CU" } ?? "–" : "–")
                    value("Colabのレート（全体）", usage?.ratePerHour.map { "\(Format.cu($0)) CU/時" } ?? "–")
                    value("残高", usage?.balance.map { "\(Format.cu($0)) CU" } ?? "–")
                }
            }
            if runningCount > 1 {
                Text("レートは実行中の\(runningCount)台の合計です").font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private func value(_ label: String, _ v: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label).font(.caption).foregroundStyle(.secondary)
            Text(v).font(.callout.monospacedDigit())
        }
    }
}

struct LogSection: View {
    let events: [String]
    let agentLog: [String]
    @State private var source = 0

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Picker("", selection: $source) {
                Text("このMac").tag(0)
                Text("VMのエージェント").tag(1)
            }
            .pickerStyle(.segmented)
            .frame(maxWidth: 320)
            let lines = source == 0 ? events : agentLog
            ScrollView {
                VStack(alignment: .leading, spacing: 2) {
                    if lines.isEmpty {
                        Text(source == 0 ? "起動するとここに経過が出ます" : "VMのエージェントが動き出すとここにログが出ます")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    ForEach(Array(lines.suffix(200).enumerated()), id: \.offset) { _, line in
                        Text(line).font(.caption.monospaced()).textSelection(.enabled)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(10)
            }
            .frame(maxWidth: .infinity, minHeight: 140, maxHeight: 260)
            .background(.background.secondary, in: RoundedRectangle(cornerRadius: 8))
        }
    }
}
