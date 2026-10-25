import Foundation

/// Single-quotes a string for /bin/sh.
public func shellQuote(_ s: String) -> String {
    "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'"
}

/// One SSH connection to a Colab VM through `colab ssh --proxy-mode`.
///
/// A master connection carries the API's port forward; commands and file transfers reuse it through its
/// ControlPath, so each costs a round trip instead of a new WebSocket and handshake.
public final class SSHLink: @unchecked Sendable {
    public static let ssh = "/usr/bin/ssh"
    static let host = "root@colab-runtime"

    public let session: String
    public let colab: ColabCLI
    public let key: URL
    public let controlPath: String
    private var master: LongProcess?
    private let lock = NSLock()

    public init(session: String, colab: ColabCLI, key: URL) {
        self.session = session
        self.colab = colab
        self.key = key
        // short socket names: a unix socket path must stay under ~104 bytes
        self.controlPath = Paths.runDir.appendingPathComponent("cm-\(stableHash(session)).sock").path
    }

    /// The key `colab ssh` sends to the VM (ed25519; the server rejects RSA). Created on first use.
    public static func ensureKey() async throws -> URL {
        let key = Paths.sshDir.appendingPathComponent("id_ed25519")
        if FileManager.default.fileExists(atPath: key.path) { return key }
        let r = try await ProcessRunner.run("/usr/bin/ssh-keygen", ["-q", "-t", "ed25519", "-N", "", "-C", "cloudllm",
                                                                    "-f", key.path])
        guard r.status == 0 else { throw CloudLLMError("ssh-keygen failed: \(r.output)") }
        return key
    }

    func commonOptions() -> [String] {
        let proxy = "\(shellQuote(colab.path)) ssh --proxy-mode -s \(shellQuote(session)) -i \(shellQuote(key.path))"
        return ["-F", "/dev/null", "-i", key.path, "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=60",
                "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4", "-o", "ProxyCommand=\(proxy)",
                "-o", "ControlPath=\(controlPath)"]
    }

    /// Start the master connection with `forwards` (local port, port on the VM), both on 127.0.0.1.
    public func startMaster(forwards: [(local: Int, remote: Int)],
                            onLine: @escaping @Sendable (String) -> Void = { _ in },
                            onExit: @escaping @Sendable (Int32) -> Void = { _ in }) throws {
        try? FileManager.default.removeItem(atPath: controlPath)
        var args = commonOptions() + ["-o", "ControlMaster=yes", "-o", "ExitOnForwardFailure=yes", "-N"]
        for f in forwards { args += ["-L", "127.0.0.1:\(f.local):127.0.0.1:\(f.remote)"] }
        args.append(SSHLink.host)
        let p = LongProcess(SSHLink.ssh, args, onLine: onLine, onExit: onExit)
        try p.start()
        lock.withLock { master = p }
    }

    public var masterProcessRunning: Bool {
        lock.withLock { master?.isRunning ?? false }
    }

    public func masterAlive() async -> Bool {
        guard FileManager.default.fileExists(atPath: controlPath) else { return false }
        let r = try? await ProcessRunner.run(SSHLink.ssh, commonOptions() + ["-O", "check", SSHLink.host], timeout: 15)
        return r?.status == 0
    }

    /// Wait until the master connection is up.
    public func waitForMaster(timeout: TimeInterval) async throws {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if await masterAlive() { return }
            if !masterProcessRunning { throw CloudLLMError("SSH接続が切れました（VMにつながりません）") }
            try await Task.sleep(nanoseconds: 1_000_000_000)
        }
        throw CloudLLMError("SSH接続がタイムアウトしました")
    }

    /// Run a shell command on the VM.
    public func run(_ command: String, stdinFile: URL? = nil, timeout: TimeInterval = 60) async throws -> ProcessResult {
        try await ProcessRunner.run(SSHLink.ssh, commonOptions() + ["-o", "ControlMaster=no", SSHLink.host, command],
                                    stdinFile: stdinFile, timeout: timeout)
    }

    /// Copy a local file to the VM (written to a temporary name first, so a cut transfer leaves nothing half-done).
    public func upload(_ local: URL, to remote: String, timeout: TimeInterval = 1800) async throws {
        let dir = (remote as NSString).deletingLastPathComponent
        let q = shellQuote(remote), part = shellQuote(remote + ".part")
        let r = try await run("mkdir -p \(shellQuote(dir)) && cat > \(part) && mv \(part) \(q)", stdinFile: local,
                              timeout: timeout)
        guard r.status == 0 else { throw CloudLLMError("アップロードに失敗しました（\(local.lastPathComponent)）: \(r.output)") }
    }

    public func upload(data: Data, to remote: String) async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("cloudllm-\(UUID().uuidString)")
        try data.write(to: tmp)
        defer { try? FileManager.default.removeItem(at: tmp) }
        try await upload(tmp, to: remote, timeout: 300)
    }

    /// A remote file's contents, or nil when it does not exist (yet).
    public func read(_ remote: String, timeout: TimeInterval = 30) async throws -> Data? {
        let r = try await run("cat \(shellQuote(remote)) 2>/dev/null || true", timeout: timeout)
        guard r.status == 0 else { throw CloudLLMError("読み取りに失敗しました: \(r.output)") }
        return r.stdout.isEmpty ? nil : Data(r.stdout.utf8)
    }

    /// Close the master and wait for its process to end, so its port forwards are free once this returns: a run
    /// started right after (a client's next request waking the model) binds the same local port.
    public func stopMaster() async {
        _ = try? await ProcessRunner.run(SSHLink.ssh, commonOptions() + ["-O", "exit", SSHLink.host], timeout: 10)
        let m = lock.withLock { () -> LongProcess? in
            let m = master
            master = nil
            return m
        }
        if let m {
            m.terminate()
            _ = await m.waitForExit(timeout: 5)
        }
        try? FileManager.default.removeItem(atPath: controlPath)
    }
}

/// FNV-1a of a string as 8 hex digits: the same in every process (unlike `hashValue`).
func stableHash(_ s: String) -> String {
    var h: UInt32 = 2166136261
    for b in s.utf8 { h = (h ^ UInt32(b)) &* 16777619 }
    return String(format: "%08x", h)
}

/// Whether `port` on 127.0.0.1 is free, waiting up to `timeout` for a listener that is closing (the port forward of
/// a run that has just ended).
public func waitForFreePort(_ port: Int, timeout: TimeInterval) async -> Bool {
    let deadline = Date().addingTimeInterval(timeout)
    while !localPortIsFree(port) {
        if Date() >= deadline { return false }
        try? await Task.sleep(nanoseconds: 250_000_000)
    }
    return true
}

/// Whether a TCP port on 127.0.0.1 can be bound (nothing else listens there).
public func localPortIsFree(_ port: Int) -> Bool {
    let fd = socket(AF_INET, SOCK_STREAM, 0)
    guard fd >= 0 else { return false }
    defer { close(fd) }
    var addr = sockaddr_in()
    addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    addr.sin_family = sa_family_t(AF_INET)
    addr.sin_port = in_port_t(UInt16(port).bigEndian)
    addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
    let rc = withUnsafePointer(to: &addr) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
    }
    return rc == 0
}
