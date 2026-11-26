@testable import CloudLLMCore
import XCTest

final class RecipeTests: XCTestCase {
    func testBundledRecipesLoadAndValidate() throws {
        let recipes = try RecipeStore.load(from: Paths.repositoryRoot.appendingPathComponent("recipes"))
        XCTAssertEqual(Set(recipes.map(\.id)), ["qwen38-strata-light", "qwen38-strata-quality", "gemma4-31b-quality",
                                                "deepseek41-flash-abliterated", "swift15-abliterated"])
        for r in recipes {
            XCTAssertTrue(r.validationErrors().isEmpty, "\(r.id): \(r.validationErrors())")
            XCTAssertNotEqual(r.remotePort, 8080, "Colab's own server listens on 8080")
        }
        let quality = try XCTUnwrap(recipes.first { $0.id == "qwen38-strata-quality" })
        XCTAssertEqual(quality.gpuOptions.map(\.id), ["G4", "A100-highmem"])
        XCTAssertNil(quality.engineZip, "official packages download on the VM")
        XCTAssertEqual(quality.strata?["tag"]?.string, "v0.2.9")
        XCTAssertEqual(quality.strata?["engine_package"]?["version"]?.string, "0.1.55")
        XCTAssertEqual(quality.gpuOptions.last?.strata?["engine_package"]?["cuda"]?.int, 12)
        XCTAssertFalse(quality.needsHFToken)
        let swift = try XCTUnwrap(recipes.first { $0.id == "swift15-abliterated" })
        XCTAssertEqual(swift.gpuOptions.map(\.id), ["G4"])
        XCTAssertEqual(swift.strata?["context"]?.int, 262144)
        XCTAssertEqual(swift.strata?["kv"]?.string, "int8")
        XCTAssertEqual(swift.strata?["kv_streaming"]?.string, "off")
        XCTAssertEqual(swift.strata?["spec"]?.int, 4)
        XCTAssertEqual(swift.strata?["speed_projection"]?.bool, false)
        XCTAssertEqual(recipes.filter { $0.localPort == swift.localPort }.count, 1)
        let deepseek = try XCTUnwrap(recipes.first { $0.id == "deepseek41-flash-abliterated" })
        XCTAssertEqual(deepseek.engineLabel, "llama.cpp")
        XCTAssertEqual(deepseek.gpuOptions.map(\.id), ["G4"])
        XCTAssertTrue(deepseek.needsHFToken)
        XCTAssertEqual(deepseek.autoStopIdleMinutes, 45)
        XCTAssertEqual(recipes.filter { $0.localPort == deepseek.localPort }.count, 1, "it can run beside the others")
    }

    func testUncensoredVariantsOfTheStrataRecipes() throws {
        let recipes = try RecipeStore.load(from: Paths.repositoryRoot.appendingPathComponent("recipes"))
        for id in ["qwen38-strata-light", "qwen38-strata-quality"] {
            let r = try XCTUnwrap(recipes.first { $0.id == id })
            XCTAssertEqual(r.strata?["speed_projection"]?.bool, true)
            XCTAssertEqual(r.gatewayNames, [id, "\(id)-uncensored"])
            XCTAssertEqual(r.requestFields(forModel: id), [:])
            XCTAssertEqual(r.requestFields(forModel: r.servedModelName), [:])
            XCTAssertEqual(r.requestFields(forModel: "\(id)-uncensored"), ["experimental_speed_projection": .bool(true)])
            XCTAssertNil(r.requestFields(forModel: "gemma4-31b-quality"))
        }
    }

    func testGatewayNamesMustBeUnique() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("recipes-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        func recipe(_ id: String, variant: String) -> String {
            """
            {"id": "\(id)", "name": "x", "summary": "", "engine": "vllm", "served_model_name": "m", "local_port": 1,
             "remote_port": 2, "gpu_options": [{"gpu": "G4"}], "download": {"repo": "a/b", "dest": "/d"},
             "vllm": {"version": "0.31.0"}, "variants": [{"id": "\(variant)", "label": "v", "request": {"x": true}}]}
            """
        }
        try recipe("a", variant: "a-x").write(to: dir.appendingPathComponent("a.json"), atomically: true, encoding: .utf8)
        try recipe("b", variant: "b-x").write(to: dir.appendingPathComponent("b.json"), atomically: true, encoding: .utf8)
        XCTAssertEqual(try RecipeStore.load(from: dir).count, 2)
        try recipe("b", variant: "a-x").write(to: dir.appendingPathComponent("b.json"), atomically: true, encoding: .utf8)
        XCTAssertThrowsError(try RecipeStore.load(from: dir)) { error in
            XCTAssertTrue("\(error.localizedDescription)".contains("a-x: two recipes use this name"))
        }
    }

    func testLlamaCppRecipeNeedsItsBlock() throws {
        let json = """
        {"id": "x", "name": "x", "summary": "", "engine": "llamacpp", "served_model_name": "m", "local_port": 1,
         "remote_port": 2, "gpu_options": [{"gpu": "G4"}], "download": {"repo": "a/b", "dest": "/d"},
         "llamacpp": {"source": "a/llama.cpp"}}
        """
        let r = try JSONDecoder().decode(Recipe.self, from: Data(json.utf8))
        XCTAssertEqual(r.validationErrors(), ["x: a llamacpp recipe needs a llamacpp block with source and commit"])
    }

    func testUnknownGPUIsRejected() throws {
        let json = """
        {"id": "x", "name": "x", "summary": "", "engine": "vllm", "served_model_name": "m", "local_port": 1,
         "remote_port": 2, "gpu_options": [{"gpu": "A10G"}], "download": {"repo": "a/b", "dest": "/d"},
         "vllm": {"version": "0.31.0"}}
        """
        let r = try JSONDecoder().decode(Recipe.self, from: Data(json.utf8))
        XCTAssertEqual(r.validationErrors().count, 1)
    }
}

final class JobTests: XCTestCase {
    func testJobCarriesRecipeBlocksAndGPUSettings() throws {
        let recipes = try RecipeStore.load(from: Paths.repositoryRoot.appendingPathComponent("recipes"))
        let recipe = try XCTUnwrap(recipes.first { $0.id == "qwen38-strata-quality" })
        let a100 = try XCTUnwrap(recipe.gpuOptions.first { $0.highMem })
        var settings = RunSettings()
        settings.idleMinutesByGPU["A100"] = 45
        let job = JobBuilder.job(recipe: recipe, option: a100, settings: settings)
        XCTAssertEqual(job["gpu"]?.string, "A100")
        XCTAssertEqual(job["auto_stop_idle_minutes"]?.int, 45)
        XCTAssertEqual(job["error_grace_minutes"]?.int, 5)
        XCTAssertEqual(job["strata"]?["context"]?.int, 131072)
        XCTAssertEqual(job["gpu_settings"]?["strata"]?["context"]?.int, 65536)
        XCTAssertNil(job["strata"]?["engine_zip_remote"])
        XCTAssertEqual(job["strata"]?["engine_package"]?["cuda"]?.int, 13)
        XCTAssertEqual(job["gpu_settings"]?["strata"]?["engine_package"]?["cuda"]?.int, 12)
        XCTAssertNil(job["api_key"])

        // integers must stay integers: the agent passes them to argparse as strings
        let text = String(decoding: try JobBuilder.encode(job), as: UTF8.self)
        XCTAssertTrue(text.contains("\"context\" : 131072"), text)
        XCTAssertFalse(text.contains("131072.0"))
    }

    func testRecipeIdleLimitAndLlamaCppBlock() throws {
        let recipes = try RecipeStore.load(from: Paths.repositoryRoot.appendingPathComponent("recipes"))
        let recipe = try XCTUnwrap(recipes.first { $0.id == "deepseek41-flash-abliterated" })
        var settings = RunSettings()
        settings.idleMinutesByGPU["G4"] = 10
        let job = JobBuilder.job(recipe: recipe, option: recipe.gpuOptions[0], settings: settings)
        XCTAssertEqual(job["auto_stop_idle_minutes"]?.int, 45, "the recipe's own limit wins over the GPU's")
        XCTAssertEqual(job["engine"]?.string, "llamacpp")
        XCTAssertEqual(job["llamacpp"]?["source"]?.string, "ggml-org/llama.cpp")
        XCTAssertEqual(job["llamacpp"]?["commit"]?.string, "c6fb3b5be2209f6c12339833198190f6f6829581")
        XCTAssertEqual(job["download"]?["auth"]?.bool, true)
        XCTAssertNil(job["hf_token"], "the token goes over SSH, not in job.json")
    }
}

final class PortTests: XCTestCase {
    /// A listener on a free port of 127.0.0.1: (socket, port).
    private func listener() throws -> (Int32, Int) {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        let ok = withUnsafeMutablePointer(to: &addr) { p in
            p.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, len) == 0 && Darwin.listen(fd, 1) == 0 && Darwin.getsockname(fd, $0, &len) == 0
            }
        }
        XCTAssertTrue(ok)
        return (fd, Int(UInt16(bigEndian: addr.sin_port)))
    }

    func testWaitsForAClosingListener() async throws {
        let (fd, port) = try listener()
        XCTAssertFalse(localPortIsFree(port))
        let busy = await waitForFreePort(port, timeout: 0.5)
        XCTAssertFalse(busy)
        DispatchQueue.global().asyncAfter(deadline: .now() + 0.5) { Darwin.close(fd) }
        let freed = await waitForFreePort(port, timeout: 5)
        XCTAssertTrue(freed)
    }

    func testWaitForExit() async throws {
        let p = LongProcess("/bin/sleep", ["30"], onLine: { _ in }, onExit: { _ in })
        try p.start()
        let early = await p.waitForExit(timeout: 0.2)
        XCTAssertFalse(early)
        p.terminate()
        let ended = await p.waitForExit(timeout: 5)
        XCTAssertTrue(ended)
    }
}

final class HuggingFaceTokenTests: XCTestCase {
    func testEnvironmentThenHFHomeThenDefault() throws {
        let home = FileManager.default.temporaryDirectory.appendingPathComponent("hf-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: home) }
        XCTAssertNil(HuggingFaceToken.load(environment: [:], home: home))

        let cache = home.appendingPathComponent(".cache/huggingface")
        try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
        try "hf_default\n".write(to: cache.appendingPathComponent("token"), atomically: true, encoding: .utf8)
        XCTAssertEqual(HuggingFaceToken.load(environment: [:], home: home), "hf_default")

        let custom = home.appendingPathComponent("custom")
        try FileManager.default.createDirectory(at: custom, withIntermediateDirectories: true)
        try "hf_custom".write(to: custom.appendingPathComponent("token"), atomically: true, encoding: .utf8)
        XCTAssertEqual(HuggingFaceToken.load(environment: ["HF_HOME": custom.path], home: home), "hf_custom")
        XCTAssertEqual(HuggingFaceToken.load(environment: ["HF_TOKEN": " hf_env ", "HF_HOME": custom.path], home: home),
                       "hf_env")
    }
}

final class SettingsTests: XCTestCase {
    func testIdleMinutesArePerGPU() throws {
        let s = RunSettings()
        XCTAssertEqual(s.idleMinutes(for: "L4"), 60)
        XCTAssertEqual(s.idleMinutes(for: "G4"), 20)
        XCTAssertEqual(s.idleMinutes(for: "A100"), 20)
        XCTAssertEqual(s.idleMinutes(for: "TPU"), 30)

        // a saved file keeps its own values and gets the defaults for GPUs it does not name
        let saved = #"{"idle_minutes_by_gpu": {"G4": 10}, "max_hours": 4}"#
        let d = try JSONDecoder().decode(RunSettings.self, from: Data(saved.utf8))
        XCTAssertEqual(d.idleMinutes(for: "G4"), 10)
        XCTAssertEqual(d.idleMinutes(for: "L4"), 60)
        XCTAssertEqual(d.maxHours, 4)
        XCTAssertTrue(d.gatewayEnabled)
        XCTAssertEqual(d.gatewayEndpoint, "http://127.0.0.1:18080/v1")
    }
}

final class LauncherTests: XCTestCase {
    /// The launcher must be valid Python that writes the agent and the job byte for byte.
    func testLauncherRunsUnderPython() throws {
        let agent = Data("print('agent', __name__)\n".utf8)
        let job = Data("{\"recipe_id\": \"x\", \"note\": \"日本語'\\\"\"}".utf8)
        let code = JobBuilder.launcher(agentSource: agent, job: job)
            .replacingOccurrences(of: JobBuilder.remoteDir, with: "TMPDIR_PLACEHOLDER")
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("launcher-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let script = dir.appendingPathComponent("launcher.py")
        try code.replacingOccurrences(of: "TMPDIR_PLACEHOLDER", with: dir.path).write(to: script, atomically: true,
                                                                                    encoding: .utf8)
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        p.arguments = ["python3", "-I", script.path]
        let out = Pipe()
        p.standardOutput = out
        try p.run()
        p.waitUntilExit()
        XCTAssertEqual(p.terminationStatus, 0)
        XCTAssertEqual(String(decoding: out.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self), "agent __main__\n")
        XCTAssertEqual(try Data(contentsOf: dir.appendingPathComponent("job.json")), job)
        XCTAssertEqual(try Data(contentsOf: dir.appendingPathComponent("cloudllm_agent.py")), agent)
    }
}

final class StatusTests: XCTestCase {
    func testDecodesAgentStatus() throws {
        let json = """
        {"schema": 1, "phase": "downloading", "message": "34.0 GB / 68.0 GB", "error": null,
         "started_at": 1760000000.5, "phases": {"starting": {"start": 1760000000.5, "end": 1760000001}},
         "download": {"bytes_done": 34000000000, "bytes_total": 68000000000, "rate_bps": 600000000, "eta_seconds": 57},
         "gpu": {"name": "NVIDIA L4", "util_pct": 12.0, "mem_used_mib": 0, "mem_total_mib": 23034, "temp_c": 40,
                 "power_w": null},
         "server": {"port": 8081, "healthy": false, "model": "qwen3.8-flash-next"},
         "activity": {"last_active": null, "idle_seconds": 0, "requests": 0, "in_flight": 0,
                      "auto_stop_minutes": 30, "max_hours": 8},
         "metrics": {"predicted_per_second": 41.5}, "log_tail": ["a", "b"], "future_field": {"x": 1}}
        """
        let st = try JSONDecoder().decode(AgentStatus.self, from: Data(json.utf8))
        XCTAssertEqual(st.phase, "downloading")
        XCTAssertEqual(try XCTUnwrap(st.download?.fraction), 0.5, accuracy: 1e-9)
        XCTAssertEqual(st.gpu?.name, "NVIDIA L4")
        XCTAssertNil(st.gpu?.powerW)
        XCTAssertEqual(st.decodeTokensPerSecond, 41.5)
        XCTAssertEqual(st.logTail, ["a", "b"])
        XCTAssertEqual(RunStep.from(agentPhase: st.phase), .download)
    }
}

final class ColabParsingTests: XCTestCase {
    func testParsesUsage() {
        let u = ColabCLI.parseUsage("Current balance: 447.38 compute units\nUsage rate: 1.54/hr\nActive assignments: 1\n")
        XCTAssertEqual(u.balance, 447.38)
        XCTAssertEqual(u.ratePerHour, 1.54)
        XCTAssertEqual(u.assignments, 1)
    }

    func testParsesSessions() {
        let text = """
        [colab] Pruned 1 stale local session(s).
        [cl-qwen38-strata-light-ab12] gpu-l4-s-kkb-ass1a1-f107faxc1l4t | Hardware: L4 | Shape: Standard | Variant: GPU
        [?] gpu-g4-orphan | Hardware: G4 | Shape: Standard | Variant: GPU
        """
        XCTAssertEqual(ColabCLI.parseSessions(text), ["cl-qwen38-strata-light-ab12"])
        XCTAssertEqual(ColabCLI.parseSessions("[colab] No active sessions found on server."), [])
    }

    func testShellQuoteAndStableHash() {
        XCTAssertEqual(shellQuote("a b'c"), "'a b'\\''c'")
        XCTAssertEqual(stableHash("cl-x-1234"), stableHash("cl-x-1234"))
        XCTAssertNotEqual(stableHash("cl-x-1234"), stableHash("cl-x-1235"))
        XCTAssertEqual(stableHash("").count, 8)
    }

    func testSessionNamesAreShortAndUnique() {
        let a = SessionRunner.sessionName(for: "gemma4-31b-quality")
        let b = SessionRunner.sessionName(for: "gemma4-31b-quality")
        XCTAssertNotEqual(a, b)
        XCTAssertTrue(a.hasPrefix("cl-gemma4-31b-quality-"))
    }
}
