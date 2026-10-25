import AppKit
import CloudLLMCore
import SwiftUI

struct SettingsView: View {
    @EnvironmentObject var model: AppModel
    @ObservedObject private var notifier = Notifier.shared
    @State private var draft = RunSettings()

    private struct GPURate: Identifiable {
        var gpu: String
        var rate: Double?
        var id: String { gpu }
    }

    /// The recipes' GPUs, cheapest first, with the highest rate any recipe gives for each.
    private var gpus: [GPURate] {
        var rates: [String: Double] = [:]
        for r in model.recipes {
            for o in r.gpuOptions { rates[o.gpu] = max(rates[o.gpu] ?? 0, o.estCuPerHour ?? 0) }
        }
        return rates.map { GPURate(gpu: $0.key, rate: $0.value > 0 ? $0.value : nil) }
            .sorted { ($0.rate ?? 0, $0.gpu) < ($1.rate ?? 0, $1.gpu) }
    }

    var body: some View {
        Form {
            Section("自動停止") {
                ForEach(gpus) { g in
                    let minutes = draft.idleMinutes(for: g.gpu)
                    Stepper(value: idleMinutes(g.gpu), in: 0...240, step: 5) {
                        LabeledContent("\(g.gpu)\(g.rate.map { "（約\(Format.cu($0)) CU/時）" } ?? "")：アイドルで停止",
                                       value: minutes == 0 ? "しない" : "\(minutes)分")
                    }
                }
                Stepper(value: $draft.maxHours, in: 0...24, step: 0.5) {
                    LabeledContent("最長の稼働時間",
                                   value: draft.maxHours == 0 ? "制限なし" : String(format: "%.1f時間", draft.maxHours))
                }
                Text("高いGPUほど早めに止めます。止めずに待つ費用が、止めて次にまた起動する費用（起動にかかる時間と待つ手間）を超えるあたりが目安です。"
                     + "VMの中で判定するので、Macがスリープしていても止まります。次回の起動から反映されます。")
                    .font(.caption).foregroundStyle(.secondary)
                let own = model.recipes.compactMap { r in r.autoStopIdleMinutes.map { "\(r.name)は\($0)分" } }
                if !own.isEmpty {
                    Text("起動に時間のかかるモデルは、レシピで決めた分数で止めます（\(own.joined(separator: "、"))）。")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            Section("まとめURL") {
                Toggle("全部のモデルを1つのURLで使う", isOn: $draft.gatewayEnabled)
                TextField("ポート", value: $draft.gatewayPort, format: .number.grouping(.never))
                    .disabled(!draft.gatewayEnabled)
                Toggle("止まっているモデルにリクエストが来たら起動する", isOn: $draft.wakeOnRequest)
                    .disabled(!draft.gatewayEnabled)
                Text("\(draft.gatewayEndpoint) に、モデル名としてレシピのID（qwen38-strata-light など）を送ります。"
                     + "アプリが動いている間、このMacの中からだけ使えます。")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("通知") {
                switch notifier.allowed {
                case true?:
                    Text("使えるようになったとき、起動できなかったとき、自動で止まったときに通知します。")
                case false?:
                    HStack {
                        Text("通知が許可されていません。")
                        Spacer()
                        Button("通知の設定を開く") {
                            NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.Notifications-Settings.extension")!)
                        }
                    }
                case nil:
                    Text(notifier.available ? "通知の許可を確認しています…" : "通知は .app から起動したときだけ出ます。")
                        .foregroundStyle(.secondary)
                }
            }
            Section("場所") {
                TextField("colabコマンド", text: optional($draft.colabPath),
                          prompt: Text(model.colab?.path ?? "~/.local/bin/colab"))
                TextField("エンジンのフォルダ", text: optional($draft.engineCacheDir),
                          prompt: Text("engine-cache（リポジトリ内）"))
            }
            Section("API") {
                SecureField("APIキー（任意）", text: optional($draft.apiKey))
                Text("APIはこのMacの中からしか届かないので、普段は空のままで大丈夫です。")
                    .font(.caption).foregroundStyle(.secondary)
            }
            HStack {
                Spacer()
                Button("保存") { model.settings = draft; model.saveSettings() }
                    .buttonStyle(.borderedProminent)
                    .disabled(draft == model.settings)
            }
        }
        .formStyle(.grouped)
        .frame(width: 560)
        .onAppear {
            draft = model.settings
            notifier.refresh()
        }
    }

    private func idleMinutes(_ gpu: String) -> Binding<Int> {
        Binding(get: { draft.idleMinutes(for: gpu) }, set: { draft.idleMinutesByGPU[gpu] = $0 })
    }

    private func optional(_ binding: Binding<String?>) -> Binding<String> {
        Binding(get: { binding.wrappedValue ?? "" },
                set: { binding.wrappedValue = $0.isEmpty ? nil : $0 })
    }
}
