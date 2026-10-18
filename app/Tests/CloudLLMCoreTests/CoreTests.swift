@testable import CloudLLMCore
import XCTest

final class RecipeTests: XCTestCase {
    func testBundledRecipesLoadAndValidate() throws {
        let recipes = try RecipeStore.load(from: Paths.repositoryRoot.appendingPathComponent("recipes"))
        XCTAssertEqual(Set(recipes.map(\.id)), ["qwen38-strata-light", "qwen38-strata-quality", "gemma4-31b-quality"])
        for r in recipes {
            XCTAssertTrue(r.validationErrors().isEmpty, "\(r.id): \(r.validationErrors())")
            XCTAssertNotEqual(r.remotePort, 8080, "Colab's own server listens on 8080")
        }
        let quality = try XCTUnwrap(recipes.first { $0.id == "qwen38-strata-quality" })
        XCTAssertEqual(quality.gpuOptions.map(\.id), ["G4", "A100-highmem"])
        XCTAssertEqual(quality.engineZip, "strata-engine-0.1.45-477ac13-cuda13.0-sm80-89-90-120.zip")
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
        XCTAssertEqual(job["strata"]?["engine_zip_remote"]?.string,
                       "/content/cloudllm/strata-engine-0.1.45-477ac13-cuda13.0-sm80-89-90-120.zip")
        XCTAssertNil(job["api_key"])

        // integers must stay integers: the agent passes them to argparse as strings
        let text = String(decoding: try JobBuilder.encode(job), as: UTF8.self)
        XCTAssertTrue(text.contains("\"context\" : 131072"), text)
        XCTAssertFalse(text.contains("131072.0"))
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
