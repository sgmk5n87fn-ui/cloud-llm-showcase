import Foundation

/// This Mac's Hugging Face token, for recipes whose repository is gated (download.auth): HF_TOKEN, or the token the
/// `hf` CLI saved at login (`hf auth login`). The VM gets it over SSH once it is connected.
public enum HuggingFaceToken {
    public static func load(environment: [String: String] = ProcessInfo.processInfo.environment,
                            home: URL = FileManager.default.homeDirectoryForCurrentUser) -> String? {
        if let t = environment["HF_TOKEN"]?.trimmingCharacters(in: .whitespacesAndNewlines), !t.isEmpty { return t }
        let dir = environment["HF_HOME"].map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
            ?? home.appendingPathComponent(".cache/huggingface")
        guard let data = try? Data(contentsOf: dir.appendingPathComponent("token")) else { return nil }
        let t = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        return t.isEmpty ? nil : t
    }
}
