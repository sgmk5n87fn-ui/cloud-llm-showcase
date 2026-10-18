import Foundation

/// User settings shared by the app and the CLI (~/.cloudllm/settings.json).
public struct RunSettings: Codable, Sendable, Equatable {
    /// Minutes without requests after which the agent releases the VM, per GPU (0 = never).
    public var idleMinutesByGPU: [String: Int] = RunSettings.defaultIdleMinutes
    /// Hours after which the agent releases the VM however busy it is (0 = no limit).
    public var maxHours: Double = 8
    /// The colab CLI; found in the usual places when empty.
    public var colabPath: String?
    /// An extra folder to look for prebuilt engine zips in.
    public var engineCacheDir: String?
    /// A key the server requires from clients (the endpoint is only reachable on this Mac either way).
    public var apiKey: String?
    /// The app's one endpoint for every recipe, on 127.0.0.1.
    public var gatewayEnabled: Bool = true
    public var gatewayPort: Int = 18080
    /// Whether a request through the gateway for a stopped model starts it.
    public var wakeOnRequest: Bool = true

    /// Keeping an idle VM and starting it again later cost the same once the idle time reaches the start time
    /// plus what waiting for a start is worth divided by the GPU's rate, so the pricier GPUs stop sooner.
    public static let defaultIdleMinutes: [String: Int] = ["T4": 60, "L4": 60, "A100": 20, "G4": 20, "H100": 20]
    static let fallbackIdleMinutes = 30

    public func idleMinutes(for gpu: String) -> Int {
        max(0, idleMinutesByGPU[gpu] ?? RunSettings.defaultIdleMinutes[gpu] ?? RunSettings.fallbackIdleMinutes)
    }

    public var gatewayEndpoint: String { "http://127.0.0.1:\(gatewayPort)/v1" }

    enum CodingKeys: String, CodingKey {
        case idleMinutesByGPU = "idle_minutes_by_gpu", maxHours = "max_hours", colabPath = "colab_path"
        case engineCacheDir = "engine_cache_dir", apiKey = "api_key", gatewayEnabled = "gateway_enabled"
        case gatewayPort = "gateway_port", wakeOnRequest = "wake_on_request"
    }

    public init() {}

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        idleMinutesByGPU = RunSettings.defaultIdleMinutes
            .merging(try c.decodeIfPresent([String: Int].self, forKey: .idleMinutesByGPU) ?? [:]) { $1 }
        maxHours = try c.decodeIfPresent(Double.self, forKey: .maxHours) ?? 8
        colabPath = try c.decodeIfPresent(String.self, forKey: .colabPath)
        engineCacheDir = try c.decodeIfPresent(String.self, forKey: .engineCacheDir)
        apiKey = try c.decodeIfPresent(String.self, forKey: .apiKey)
        gatewayEnabled = try c.decodeIfPresent(Bool.self, forKey: .gatewayEnabled) ?? true
        gatewayPort = try c.decodeIfPresent(Int.self, forKey: .gatewayPort) ?? 18080
        wakeOnRequest = try c.decodeIfPresent(Bool.self, forKey: .wakeOnRequest) ?? true
    }

    public static func load() -> RunSettings {
        guard let data = try? Data(contentsOf: Paths.settingsFile),
              let s = try? JSONDecoder().decode(RunSettings.self, from: data) else { return RunSettings() }
        return s
    }

    public func save() throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(self).write(to: Paths.settingsFile, options: .atomic)
    }
}
