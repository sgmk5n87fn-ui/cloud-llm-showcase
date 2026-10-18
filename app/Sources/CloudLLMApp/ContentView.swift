import CloudLLMCore
import SwiftUI

struct ContentView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        NavigationSplitView {
            List(selection: $model.selection) {
                Section("モデル") {
                    ForEach(model.sessions) { vm in
                        RecipeRow(vm: vm).tag(vm.id)
                    }
                }
            }
            .navigationSplitViewColumnWidth(min: 250, ideal: 290)
        } detail: {
            if let problem = model.problem {
                ContentUnavailableView("準備ができていません", systemImage: "exclamationmark.triangle",
                                       description: Text(problem))
            } else if let vm = model.sessions.first(where: { $0.id == model.selection }) {
                RecipeDetailView(vm: vm)
            } else {
                ContentUnavailableView("モデルを選んでください", systemImage: "cpu")
            }
        }
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                UsageBadge(usage: model.usage) { model.refreshUsage() }
            }
        }
    }
}

struct RecipeRow: View {
    @ObservedObject var vm: SessionViewModel

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(vm.recipe.name).font(.headline)
            HStack(spacing: 6) {
                Text(vm.recipe.engineLabel)
                    .font(.caption).padding(.horizontal, 6).padding(.vertical, 1)
                    .background(.quaternary, in: Capsule())
                Text(vm.recipe.gpuOptions.map(\.gpu).joined(separator: " / "))
                    .font(.caption).foregroundStyle(.secondary)
                Spacer()
                StatusPill(snapshot: vm.snapshot)
            }
        }
        .padding(.vertical, 4)
    }
}

struct UsageBadge: View {
    let usage: ColabUsage?
    let refresh: () -> Void

    var body: some View {
        HStack(spacing: 10) {
            if let u = usage {
                // a Label in a toolbar shows only its icon
                HStack(spacing: 4) {
                    Image(systemName: "creditcard")
                    Text("残高 \(Format.cu(u.balance)) CU")
                }
                Text("レート \(Format.cu(u.ratePerHour)) CU/時").foregroundStyle(.secondary)
            } else {
                Text("残高を確認中…").foregroundStyle(.secondary)
            }
            Button(action: refresh) { Image(systemName: "arrow.clockwise") }
                .help("Colabの残高とレートを更新")
        }
        .font(.callout)
        .fixedSize()
    }
}
