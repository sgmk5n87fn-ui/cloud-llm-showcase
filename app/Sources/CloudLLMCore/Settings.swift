import Foundation

/// User settings shared by the app and the CLI (~/.cloudllm/settings.json).
public struct RunSettings: Codable, Sendable, Equatable {
    /// Minutes without requests after which the agent releases the VM (0 = never).
    public var autoStopIdleMinutes: Int = 30
    /// Hours after which the agent releases the VM however busy it is (0 = no limit).
    public var maxHours: Double = 8
    /// The colab CLI; found in the usual places when empty.
    public var colabPath: String?
    /// An extra folder to look for prebuilt engine zips in.
    public var engineCacheDir: String?
    /// A key the server requires from clients (the endpoint is only reachable on this Mac either way).
    public var apiKey: String?

    enum CodingKeys: String, CodingKey {
        case autoStopIdleMinutes = "auto_stop_idle_minutes", maxHours = "max_hours", colabPath = "colab_path"
        case engineCacheDir = "engine_cache_dir", apiKey = "api_key"
    }

    public init() {}

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        autoStopIdleMinutes = try c.decodeIfPresent(Int.self, forKey: .autoStopIdleMinutes) ?? 30
        maxHours = try c.decodeIfPresent(Double.self, forKey: .maxHours) ?? 8
        colabPath = try c.decodeIfPresent(String.self, forKey: .colabPath)
        engineCacheDir = try c.decodeIfPresent(String.self, forKey: .engineCacheDir)
        apiKey = try c.decodeIfPresent(String.self, forKey: .apiKey)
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
