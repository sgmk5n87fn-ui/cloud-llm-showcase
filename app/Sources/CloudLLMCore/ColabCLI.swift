import Foundation

public struct ColabUsage: Sendable, Equatable {
    public var balance: Double?
    public var ratePerHour: Double?
    public var assignments: Int?
}

/// The `colab` command (google-colab-cli), which allocates, runs and releases Colab VMs.
public struct ColabCLI: Sendable {
    public let path: String

    public init(path: String) { self.path = path }

    /// The CLI at a configured path, or where uv / Homebrew install it.
    public static func locate(custom: String? = nil) -> ColabCLI? {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let candidates = [custom.map { ($0 as NSString).expandingTildeInPath }, "\(home)/.local/bin/colab",
                          "/opt/homebrew/bin/colab", "/usr/local/bin/colab"].compactMap { $0 }
        for c in candidates where !c.isEmpty && FileManager.default.isExecutableFile(atPath: c) {
            return ColabCLI(path: c)
        }
        return nil
    }

    public func new(session: String, gpu: String, highMem: Bool) async throws -> ProcessResult {
        guard supportedColabGPUs.contains(gpu) else { throw CloudLLMError("colab new does not take GPU \(gpu)") }
        var args = ["new", "-s", session, "--gpu", gpu]
        if highMem { args.append("--high-mem") }
        return try await ProcessRunner.run(path, args, timeout: 600)
    }

    public func stop(session: String) async throws -> ProcessResult {
        try await ProcessRunner.run(path, ["stop", "-s", session], timeout: 180)
    }

    public func sessions() async throws -> [String] {
        let r = try await ProcessRunner.run(path, ["sessions"], timeout: 120)
        guard r.status == 0 else { throw CloudLLMError("colab sessions failed: \(r.output)") }
        return ColabCLI.parseSessions(r.output)
    }

    public func usage() async throws -> ColabUsage {
        let r = try await ProcessRunner.run(path, ["usage"], timeout: 120)
        guard r.status == 0 else { throw CloudLLMError("colab usage failed: \(r.output)") }
        return ColabCLI.parseUsage(r.output)
    }

    /// `colab exec` of a local file in the session's kernel, left running in the background.
    public func exec(session: String, file: URL, timeoutSeconds: Int,
                     onLine: @escaping @Sendable (String) -> Void,
                     onExit: @escaping @Sendable (Int32) -> Void) throws -> LongProcess {
        let p = LongProcess(path, ["exec", "-s", session, "-f", file.path, "--timeout", String(timeoutSeconds)],
                            onLine: onLine, onExit: onExit)
        try p.start()
        return p
    }

    /// Session names from `colab sessions` ("[name] endpoint | Hardware: L4 | ...").
    public static func parseSessions(_ text: String) -> [String] {
        text.split(whereSeparator: \.isNewline).compactMap { line -> String? in
            let s = line.trimmingCharacters(in: .whitespaces)
            guard s.hasPrefix("["), let close = s.firstIndex(of: "]") else { return nil }
            let name = String(s[s.index(after: s.startIndex)..<close])
            return (name == "colab" || name == "?") ? nil : name
        }
    }

    /// "Current balance: 447.38 compute units", "Usage rate: 1.54/hr", "Active assignments: 1".
    public static func parseUsage(_ text: String) -> ColabUsage {
        func number(after label: String) -> Double? {
            for line in text.split(whereSeparator: \.isNewline) where line.contains(label) {
                let tail = line.split(separator: ":", maxSplits: 1).last.map(String.init) ?? ""
                let digits = tail.trimmingCharacters(in: .whitespaces).prefix { "0123456789.-".contains($0) }
                if let v = Double(digits) { return v }
            }
            return nil
        }
        return ColabUsage(balance: number(after: "Current balance"), ratePerHour: number(after: "Usage rate"),
                          assignments: number(after: "Active assignments").map { Int($0) })
    }
}
