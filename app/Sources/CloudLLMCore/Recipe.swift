import Foundation

/// The accelerators `colab new --gpu` accepts. The CLI silently falls back to A100 for anything else,
/// so recipes are checked against this list.
public let supportedColabGPUs: Set<String> = ["T4", "L4", "G4", "H100", "A100"]

/// One way to run a recipe: an accelerator and its own engine settings.
public struct GPUOption: Codable, Hashable, Sendable, Identifiable {
    public var gpu: String
    public var highMem: Bool
    public var label: String
    public var estCuPerHour: Double?
    public var strata: JSONValue?
    public var vllm: JSONValue?

    public var id: String { highMem ? "\(gpu)-highmem" : gpu }

    enum CodingKeys: String, CodingKey {
        case gpu, highMem = "high_mem", label, estCuPerHour = "est_cu_per_hour", strata, vllm
    }

    public init(gpu: String, highMem: Bool = false, label: String? = nil, estCuPerHour: Double? = nil,
                strata: JSONValue? = nil, vllm: JSONValue? = nil) {
        self.gpu = gpu
        self.highMem = highMem
        self.label = label ?? gpu
        self.estCuPerHour = estCuPerHour
        self.strata = strata
        self.vllm = vllm
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        gpu = try c.decode(String.self, forKey: .gpu)
        highMem = try c.decodeIfPresent(Bool.self, forKey: .highMem) ?? false
        label = try c.decodeIfPresent(String.self, forKey: .label) ?? gpu
        estCuPerHour = try c.decodeIfPresent(Double.self, forKey: .estCuPerHour)
        strata = try c.decodeIfPresent(JSONValue.self, forKey: .strata)
        vllm = try c.decodeIfPresent(JSONValue.self, forKey: .vllm)
    }
}

/// A model, the engine that runs it and the GPUs it can run on (recipes/*.json).
public struct Recipe: Codable, Hashable, Sendable, Identifiable {
    public var id: String
    public var name: String
    public var summary: String
    public var engine: String
    public var servedModelName: String
    public var localPort: Int
    public var remotePort: Int
    public var gpuOptions: [GPUOption]
    public var download: JSONValue
    public var strata: JSONValue?
    public var vllm: JSONValue?
    public var loadTimeoutMinutes: Int?

    enum CodingKeys: String, CodingKey {
        case id, name, summary, engine, servedModelName = "served_model_name", localPort = "local_port"
        case remotePort = "remote_port", gpuOptions = "gpu_options", download, strata, vllm
        case loadTimeoutMinutes = "load_timeout_minutes"
    }

    public var engineLabel: String {
        switch engine {
        case "strata": return "Strata"
        case "vllm": return "vLLM"
        default: return engine
        }
    }

    /// The prebuilt engine zip a Strata recipe uploads to the VM.
    public var engineZip: String? { strata?["engine_zip"]?.string }

    public var endpoint: String { "http://127.0.0.1:\(localPort)/v1" }

    /// Problems that would make a start fail or misbehave.
    public func validationErrors() -> [String] {
        var errors: [String] = []
        if gpuOptions.isEmpty { errors.append("\(id): gpu_options is empty") }
        for o in gpuOptions where !supportedColabGPUs.contains(o.gpu) {
            errors.append("\(id): GPU \(o.gpu) is not one colab new accepts")
        }
        if !["strata", "vllm"].contains(engine) { errors.append("\(id): unknown engine \(engine)") }
        if engine == "strata" && strata == nil { errors.append("\(id): a strata recipe needs a strata block") }
        if engine == "vllm" && vllm == nil { errors.append("\(id): a vllm recipe needs a vllm block") }
        if download["repo"]?.string == nil || download["dest"]?.string == nil {
            errors.append("\(id): download needs repo and dest")
        }
        return errors
    }
}

public enum RecipeStore {
    public static func load(from dir: URL = Paths.recipesDir) throws -> [Recipe] {
        let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "json" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        var recipes: [Recipe] = []
        for file in files {
            do {
                recipes.append(try JSONDecoder().decode(Recipe.self, from: Data(contentsOf: file)))
            } catch {
                throw CloudLLMError("\(file.lastPathComponent) を読めません: \(error)")
            }
        }
        let problems = recipes.flatMap { $0.validationErrors() }
        if !problems.isEmpty { throw CloudLLMError(problems.joined(separator: "\n")) }
        return recipes
    }
}

public struct CloudLLMError: LocalizedError, Sendable, Equatable {
    public let message: String
    public init(_ message: String) { self.message = message }
    public var errorDescription: String? { message }
}
