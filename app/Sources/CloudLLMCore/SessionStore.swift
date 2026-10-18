import Foundation

/// A Colab session this Mac started, kept on disk so the app and the CLI find it again after a restart.
public struct SessionRecord: Codable, Sendable, Equatable {
    public var recipeId: String
    public var sessionName: String
    public var gpu: String
    public var highMem: Bool
    public var gpuLabel: String
    public var startedAt: Date
    public var localPort: Int
    public var remotePort: Int

    enum CodingKeys: String, CodingKey {
        case recipeId = "recipe_id", sessionName = "session_name", gpu, highMem = "high_mem", gpuLabel = "gpu_label"
        case startedAt = "started_at", localPort = "local_port", remotePort = "remote_port"
    }

    public init(recipeId: String, sessionName: String, gpu: String, highMem: Bool, gpuLabel: String,
                startedAt: Date, localPort: Int, remotePort: Int) {
        self.recipeId = recipeId
        self.sessionName = sessionName
        self.gpu = gpu
        self.highMem = highMem
        self.gpuLabel = gpuLabel
        self.startedAt = startedAt
        self.localPort = localPort
        self.remotePort = remotePort
    }
}

public enum SessionStore {
    private static let lock = NSLock()

    public static func all() -> [SessionRecord] {
        lock.lock(); defer { lock.unlock() }
        return read()
    }

    public static func record(for recipeId: String) -> SessionRecord? {
        all().first { $0.recipeId == recipeId }
    }

    public static func upsert(_ record: SessionRecord) {
        lock.lock(); defer { lock.unlock() }
        var list = read().filter { $0.recipeId != record.recipeId }
        list.append(record)
        write(list)
    }

    public static func remove(recipeId: String) {
        lock.lock(); defer { lock.unlock() }
        write(read().filter { $0.recipeId != recipeId })
    }

    private static func read() -> [SessionRecord] {
        guard let data = try? Data(contentsOf: Paths.sessionsFile) else { return [] }
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        return (try? dec.decode([SessionRecord].self, from: data)) ?? []
    }

    private static func write(_ list: [SessionRecord]) {
        let enc = JSONEncoder()
        enc.dateEncodingStrategy = .iso8601
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try? enc.encode(list).write(to: Paths.sessionsFile, options: .atomic)
    }
}

/// How long the last start of each recipe took on each GPU, from the start button to "ready", so a start can say
/// how long it will take.
public enum StartHistory {
    private static let lock = NSLock()

    public static func last(recipeId: String, gpu: String) -> TimeInterval? {
        lock.withLock { read()[key(recipeId, gpu)] }
    }

    public static func record(recipeId: String, gpu: String, seconds: TimeInterval) {
        lock.withLock {
            var all = read()
            all[key(recipeId, gpu)] = seconds.rounded()
            let enc = JSONEncoder()
            enc.outputFormatting = [.prettyPrinted, .sortedKeys]
            try? enc.encode(all).write(to: Paths.startHistoryFile, options: .atomic)
        }
    }

    static func key(_ recipeId: String, _ gpu: String) -> String { "\(recipeId) on \(gpu)" }

    private static func read() -> [String: Double] {
        guard let data = try? Data(contentsOf: Paths.startHistoryFile) else { return [:] }
        return (try? JSONDecoder().decode([String: Double].self, from: data)) ?? [:]
    }
}
