import AppKit
import CloudLLMCore
import SwiftUI

struct RecipeDetailView: View {
    @ObservedObject var vm: SessionViewModel
    @EnvironmentObject var model: AppModel

    private var snap: RunSnapshot { vm.snapshot }
    private var status: AgentStatus? { snap.status }
    private var active: Bool { snap.stage.isActive }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                header
                controls
                if snap.stage != .idle {
                    StepTimeline(current: currentStep, failed: failed, finished: finished)
                }
                messageLine
                if let d = status?.download, status?.phase == "downloading" {
                    DownloadCard(download: d)
                }
                EndpointCard(recipe: vm.recipe, settings: model.settings, gatewayProblem: model.gatewayProblem,
                             activity: snap.isReady ? status?.activity : nil)
                if let status, status.gpu != nil || status.host != nil {
                    StatsGrid(status: status)
                }
                if active || snap.startedAt != nil {
                    CostCard(snapshot: snap, usage: model.usage, runningCount: model.runningCount)
                }
                LogSection(events: snap.events, agentLog: status?.logTail ?? [])
            }
            .padding(24)
            .frame(maxWidth: 920, alignment: .leading)
        }
    }

    // MARK: - parts

    private var header: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline) {
                Text(vm.recipe.name).font(.title2.bold())
                Text(vm.recipe.engineLabel).font(.callout).padding(.horizontal, 8).padding(.vertical, 2)
                    .background(.quaternary, in: Capsule())
                Spacer()
                StatusPill(snapshot: snap)
            }
            Text(vm.recipe.summary).foregroundStyle(.secondary)
            Text(model.connectionHint(for: vm.recipe)).font(.caption).foregroundStyle(.secondary)
        }
    }

    private var controls: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 14) {
                Text("GPU")
                Picker("GPU", selection: $vm.selectedGPU) {
                    ForEach(vm.recipe.gpuOptions) { o in
                        Text(optionTitle(o)).tag(o.id)
                    }
                }
                .labelsHidden()
                .frame(width: pickerWidth)
                .disabled(active)
                if active {
                    Button(role: .destructive) {
                        Task { await vm.stop() }
                    } label: {
                        Label("停止", systemImage: "stop.fill").frame(minWidth: 90)
                    }
                    .controlSize(.large)
                    .disabled(snap.stage == .stopping)
                } else {
                    Button {
                        vm.start()
                    } label: {
                        Label("起動", systemImage: "play.fill").frame(minWidth: 90)
                    }
                    .controlSize(.large)
                    .buttonStyle(.borderedProminent)
                    .disabled(model.problem != nil)
                }
            }
            // below the row, so the picker never has to share its width with this
            if vm.recipe.gpuOptions.count > 1 && !active {
                Text("選んだGPUを確保できなければ、残りのGPUを順に試します").font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private func optionTitle(_ o: GPUOption) -> String {
        o.label + (o.estCuPerHour.map { "・約\(Format.cu($0)) CU/時" } ?? "")
    }

    /// Wide enough for the longest option: the picker's own size came out a few characters wide on some launches.
    private var pickerWidth: CGFloat {
        let font = NSFont.systemFont(ofSize: NSFont.systemFontSize)
        let widest = vm.recipe.gpuOptions
            .map { (optionTitle($0) as NSString).size(withAttributes: [.font: font]).width }.max() ?? 80
        return ceil(widest) + 44
    }

    @ViewBuilder
    private var messageLine: some View {
        switch snap.stage {
        case .failed(let m):
            VStack(alignment: .leading, spacing: 8) {
                Label(m, systemImage: "xmark.octagon.fill").foregroundStyle(.red)
                if let dir = snap.logDir {
                    Button {
                        NSWorkspace.shared.open(dir)
                    } label: {
                        Label("VMのログを開く", systemImage: "doc.text.magnifyingglass")
                    }
                }
            }
        case .ended(let m):
            Label(m, systemImage: "checkmark.circle").foregroundStyle(.secondary)
        default:
            if active || status?.error != nil {
                runningMessage
            }
        }
    }

    private var runningMessage: some View {
        VStack(alignment: .leading, spacing: 4) {
            if let error = status?.error {
                Label(error, systemImage: "exclamationmark.triangle.fill").foregroundStyle(.red)
            } else if let st = status, active, let m = st.message, !m.isEmpty {
                Text("\(agentPhaseTitle(st.phase))：\(m)").font(.callout).foregroundStyle(.secondary).lineLimit(2)
            } else if active {
                Text(snap.stage.title + "…").font(.callout).foregroundStyle(.secondary)
            }
            if active, !snap.isReady, let expected = snap.expectedStartSeconds {
                Text("前回はクリックから\(Format.duration(expected))で使えるようになりました")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private var currentStep: RunStep {
        switch snap.stage {
        case .allocating: return .allocate
        case .connecting, .uploading, .starting: return .prepare
        default:
            guard let st = status else { return .prepare }
            // an error belongs to the step the agent had reached when it happened
            if st.phase == "error", let last = st.phases?.filter({ $0.key != "error" })
                .max(by: { ($0.value.start ?? 0) < ($1.value.start ?? 0) })?.key {
                return RunStep.from(agentPhase: last)
            }
            return RunStep.from(agentPhase: st.phase)
        }
    }

    private var failed: Bool {
        if case .failed = snap.stage { return true }
        return status?.phase == "error"
    }

    private var finished: Bool {
        if case .ended = snap.stage { return true }
        return false
    }
}
