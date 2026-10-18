import CloudLLMCore
import SwiftUI

struct SettingsView: View {
    @EnvironmentObject var model: AppModel
    @State private var draft = RunSettings()

    var body: some View {
        Form {
            Section("自動停止") {
                Stepper(value: $draft.autoStopIdleMinutes, in: 0...240, step: 5) {
                    LabeledContent("アイドルで停止",
                                   value: draft.autoStopIdleMinutes == 0 ? "しない" : "\(draft.autoStopIdleMinutes)分")
                }
                Stepper(value: $draft.maxHours, in: 0...24, step: 0.5) {
                    LabeledContent("最長の稼働時間",
                                   value: draft.maxHours == 0 ? "制限なし" : String(format: "%.1f時間", draft.maxHours))
                }
                Text("どちらもVMの中で判定するので、Macがスリープしていても止まります。次回の起動から反映されます。")
                    .font(.caption).foregroundStyle(.secondary)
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
        .frame(width: 520)
        .onAppear { draft = model.settings }
    }

    private func optional(_ binding: Binding<String?>) -> Binding<String> {
        Binding(get: { binding.wrappedValue ?? "" },
                set: { binding.wrappedValue = $0.isEmpty ? nil : $0 })
    }
}
