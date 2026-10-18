import Foundation

/// status.json as the VM agent writes it. Every field is optional, so an older or newer agent still decodes.
public struct AgentStatus: Decodable, Sendable, Equatable {
    public struct Download: Decodable, Sendable, Equatable {
        public var bytesDone: Double?
        public var bytesTotal: Double?
        public var rateBps: Double?
        public var etaSeconds: Double?
        enum CodingKeys: String, CodingKey {
            case bytesDone = "bytes_done", bytesTotal = "bytes_total", rateBps = "rate_bps", etaSeconds = "eta_seconds"
        }
        public var fraction: Double? {
            guard let d = bytesDone, let t = bytesTotal, t > 0 else { return nil }
            return min(1, d / t)
        }
    }

    public struct GPU: Decodable, Sendable, Equatable {
        public var name: String?
        public var utilPct: Double?
        public var memUsedMib: Double?
        public var memTotalMib: Double?
        public var tempC: Double?
        public var powerW: Double?
        enum CodingKeys: String, CodingKey {
            case name, utilPct = "util_pct", memUsedMib = "mem_used_mib", memTotalMib = "mem_total_mib"
            case tempC = "temp_c", powerW = "power_w"
        }
    }

    public struct Host: Decodable, Sendable, Equatable {
        public var ramTotalGb: Double?
        public var ramAvailableGb: Double?
        public var diskFreeGb: Double?
        public var load: Double?
        enum CodingKeys: String, CodingKey {
            case ramTotalGb = "ram_total_gb", ramAvailableGb = "ram_available_gb", diskFreeGb = "disk_free_gb", load
        }
    }

    public struct Server: Decodable, Sendable, Equatable {
        public var port: Int?
        public var healthy: Bool?
        public var model: String?
        public var pid: Int?
    }

    public struct Activity: Decodable, Sendable, Equatable {
        public var lastActive: Double?
        public var idleSeconds: Double?
        public var requests: Double?
        public var inFlight: Double?
        public var autoStopMinutes: Double?
        public var maxHours: Double?
        enum CodingKeys: String, CodingKey {
            case lastActive = "last_active", idleSeconds = "idle_seconds", requests, inFlight = "in_flight"
            case autoStopMinutes = "auto_stop_minutes", maxHours = "max_hours"
        }
    }

    public struct PhaseTime: Decodable, Sendable, Equatable {
        public var start: Double?
        public var end: Double?
    }

    public var phase: String
    public var message: String?
    public var error: String?
    public var engine: String?
    public var startedAt: Double?
    public var updatedAt: Double?
    public var phases: [String: PhaseTime]?
    public var download: Download?
    public var gpu: GPU?
    public var host: Host?
    public var server: Server?
    public var activity: Activity?
    public var metrics: [String: JSONValue]?
    public var logTail: [String]?

    enum CodingKeys: String, CodingKey {
        case phase, message, error, engine, startedAt = "started_at", updatedAt = "updated_at", phases, download
        case gpu, host, server, activity, metrics, logTail = "log_tail"
    }

    /// Tokens per second the engine reported for its last answer (Strata), if any.
    public var decodeTokensPerSecond: Double? { metrics?["predicted_per_second"]?.double }
    public var promptTokensPerSecond: Double? { metrics?["prompt_per_second"]?.double }
}

/// The steps a run goes through, in order, as the app shows them.
public enum RunStep: String, CaseIterable, Sendable {
    case allocate, prepare, download, install, launch, load, ready

    public var title: String {
        switch self {
        case .allocate: return "GPU確保"
        case .prepare: return "エンジン準備"
        case .download: return "ダウンロード"
        case .install: return "セットアップ"
        case .launch: return "起動"
        case .load: return "ロード"
        case .ready: return "稼働中"
        }
    }

    /// The step an agent phase belongs to.
    public static func from(agentPhase phase: String) -> RunStep {
        switch phase {
        case "preparing": return .prepare
        case "downloading": return .download
        case "installing": return .install
        case "launching": return .launch
        case "loading": return .load
        case "ready", "stopping", "stopped": return .ready
        default: return .prepare
        }
    }
}
