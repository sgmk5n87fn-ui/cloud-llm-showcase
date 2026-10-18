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
                if snap.isReady {
                    EndpointCard(recipe: vm.recipe, apiKey: model.settings.apiKey, activity: status?.activity)
                }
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
            Text("モデル名 \(vm.recipe.servedModelName)・Macの \(vm.recipe.endpoint) で使えます")
                .font(.caption).foregroundStyle(.secondary)
        }
    }

    private var controls: some View {
        HStack(spacing: 14) {
            Picker("GPU", selection: $vm.selectedGPU) {
                ForEach(vm.recipe.gpuOptions) { o in
                    Text(o.label + (o.estCuPerHour.map { "・約\(Format.cu($0)) CU/時" } ?? "")).tag(o.id)
                }
            }
            .fixedSize()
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
            if vm.recipe.gpuOptions.count > 1 && !active {
                Text("確保できなければ次のGPUを試します").font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    @ViewBuilder
    private var messageLine: some View {
        switch snap.stage {
        case .failed(let m):
            Label(m, systemImage: "xmark.octagon.fill").foregroundStyle(.red)
        case .ended(let m):
            Label(m, systemImage: "checkmark.circle").foregroundStyle(.secondary)
        default:
            if let error = status?.error {
                Label(error, systemImage: "exclamationmark.triangle.fill").foregroundStyle(.red)
            } else if let st = status, active, let m = st.message, !m.isEmpty {
                Text("\(agentPhaseTitle(st.phase))：\(m)").font(.callout).foregroundStyle(.secondary).lineLimit(2)
            } else if active {
                Text(snap.stage.title + "…").font(.callout).foregroundStyle(.secondary)
            }
        }
    }

    private var currentStep: RunStep {
        switch snap.stage {
        case .allocating: return .allocate
        case .connecting, .uploading, .starting: return .prepare
        default: return status.map { RunStep.from(agentPhase: $0.phase) } ?? .prepare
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
