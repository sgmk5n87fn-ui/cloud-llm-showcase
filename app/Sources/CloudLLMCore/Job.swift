import Foundation

/// Builds job.json, the agent's instructions for one run.
public enum JobBuilder {
    public static let remoteDir = "/content/cloudllm"
    public static let remoteAgent = "\(remoteDir)/cloudllm_agent.py"
    public static let remoteJob = "\(remoteDir)/job.json"
    public static let remoteStatus = "\(remoteDir)/status.json"
    public static let remoteAgentLog = "\(remoteDir)/agent.log"
    public static let remoteServerLog = "\(remoteDir)/server.log"

    /// What `colab exec` runs in the kernel: it writes the agent and its job to the VM and runs the agent as the
    /// main module. Both travel inside the code (base64), so the agent starts before any SSH connection exists:
    /// `colab exec` on a new kernel got stuck when other colab CLI processes ran at the same moment.
    public static func launcher(agentSource: Data, job: Data) -> String {
        """
        import base64, os, runpy
        os.makedirs('\(remoteDir)', exist_ok=True)
        with open('\(remoteAgent)', 'wb') as f:
            f.write(base64.b64decode('\(agentSource.base64EncodedString())'))
        with open('\(remoteJob)', 'wb') as f:
            f.write(base64.b64decode('\(job.base64EncodedString())'))
        runpy.run_path('\(remoteAgent)', run_name='__main__')

        """
    }

    public static func job(recipe: Recipe, option: GPUOption, settings: RunSettings) -> JSONValue {
        var job: [String: JSONValue] = [
            "schema": .int(1),
            "recipe_id": .string(recipe.id),
            "engine": .string(recipe.engine),
            "gpu": .string(option.gpu),
            "high_mem": .bool(option.highMem),
            "remote_port": .int(recipe.remotePort),
            "served_model_name": .string(recipe.servedModelName),
            "auto_stop_idle_minutes": .int(recipe.autoStopIdleMinutes ?? settings.idleMinutes(for: option.gpu)),
            "max_hours": .double(max(0, settings.maxHours)),
            "download": recipe.download,
            "load_timeout_minutes": .int(recipe.loadTimeoutMinutes ?? 30),
            // the app saves the logs and releases the VM as soon as it sees the error; this wait is for when
            // nothing is watching (the Mac asleep, the CLI left with --keep)
            "error_grace_minutes": .int(5),
            "release_vm_on_stop": .bool(true),
        ]
        if var strata = recipe.strata?.object {
            if let zip = strata["engine_zip"]?.string {
                strata["engine_zip_remote"] = .string("\(remoteDir)/\(zip)")
            }
            job["strata"] = .object(strata)
        }
        if let vllm = recipe.vllm { job["vllm"] = vllm }
        if let llamacpp = recipe.llamacpp { job["llamacpp"] = llamacpp }
        var gpuSettings: [String: JSONValue] = [:]
        if let s = option.strata { gpuSettings["strata"] = s }
        if let v = option.vllm { gpuSettings["vllm"] = v }
        if let l = option.llamacpp { gpuSettings["llamacpp"] = l }
        job["gpu_settings"] = .object(gpuSettings)
        if let key = settings.apiKey, !key.isEmpty { job["api_key"] = .string(key) }
        return .object(job)
    }

    public static func encode(_ value: JSONValue) throws -> Data {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return try enc.encode(value)
    }
}
