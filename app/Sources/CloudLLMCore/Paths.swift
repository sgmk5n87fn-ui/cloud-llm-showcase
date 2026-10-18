import Foundation

/// Where Cloud LLM keeps its files. `~/.cloudllm` is used instead of Application Support because ssh's
/// ProxyCommand and ControlPath options are simplest with a path that has no spaces.
public enum Paths {
    public static var home: URL {
        if let override = ProcessInfo.processInfo.environment["CLOUDLLM_HOME"] {
            return ensure(URL(fileURLWithPath: override, isDirectory: true))
        }
        return ensure(FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".cloudllm", isDirectory: true))
    }

    public static var sshDir: URL { ensure(home.appendingPathComponent("ssh", isDirectory: true)) }
    public static var runDir: URL { ensure(home.appendingPathComponent("run", isDirectory: true)) }
    public static var settingsFile: URL { home.appendingPathComponent("settings.json") }
    public static var sessionsFile: URL { home.appendingPathComponent("sessions.json") }
    public static var startHistoryFile: URL { home.appendingPathComponent("start-history.json") }
    /// The VM's logs from failed runs, one folder per session.
    public static var logsDir: URL { ensure(home.appendingPathComponent("logs", isDirectory: true)) }

    /// The repository this binary was built from (development builds and the bundled app alike).
    public static var repositoryRoot: URL {
        // this file is app/Sources/CloudLLMCore/Paths.swift
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
    }

    /// The folder that holds `agent/` and `recipes/`: CLOUDLLM_ROOT, the app bundle's Resources, or the repository.
    public static var resourceRoot: URL {
        if let env = ProcessInfo.processInfo.environment["CLOUDLLM_ROOT"] {
            return URL(fileURLWithPath: env, isDirectory: true)
        }
        if let res = Bundle.main.resourceURL,
           FileManager.default.fileExists(atPath: res.appendingPathComponent("agent/cloudllm_agent.py").path) {
            return res
        }
        return repositoryRoot
    }

    public static var agentScript: URL { resourceRoot.appendingPathComponent("agent/cloudllm_agent.py") }
    public static var recipesDir: URL { resourceRoot.appendingPathComponent("recipes", isDirectory: true) }

    /// Folders searched for prebuilt engine zips, in order.
    public static func engineCacheDirs(custom: String?) -> [URL] {
        var dirs: [URL] = []
        if let custom, !custom.isEmpty { dirs.append(URL(fileURLWithPath: (custom as NSString).expandingTildeInPath)) }
        dirs.append(home.appendingPathComponent("engine-cache", isDirectory: true))
        dirs.append(resourceRoot.appendingPathComponent("engine-cache", isDirectory: true))
        dirs.append(repositoryRoot.appendingPathComponent("engine-cache", isDirectory: true))
        return dirs
    }

    public static func findEngineZip(named name: String, custom: String?) -> URL? {
        for dir in engineCacheDirs(custom: custom) {
            let url = dir.appendingPathComponent(name)
            if FileManager.default.fileExists(atPath: url.path) { return url }
        }
        return nil
    }

    @discardableResult
    static func ensure(_ url: URL) -> URL {
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }
}
