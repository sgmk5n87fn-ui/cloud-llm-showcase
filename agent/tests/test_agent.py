import importlib.util
import io
import json
import os
import pathlib
import random
import tempfile
import unittest
from unittest import mock

AGENT = pathlib.Path(__file__).resolve().parents[1] / "cloudllm_agent.py"
spec = importlib.util.spec_from_file_location("cloudllm_agent", AGENT)
agent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent)


class FakeResponse(io.BytesIO):
    def __init__(self, data, status):
        super().__init__(data)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FakeHub:
    """Serves byte ranges of in-memory files the way the Hugging Face CDN does."""

    def __init__(self, blobs, fail_every=0):
        self.blobs, self.fail_every, self.calls = blobs, fail_every, 0

    def __call__(self, req, timeout=None):
        self.calls += 1
        if self.fail_every and self.calls % self.fail_every == 0:
            raise OSError("connection reset")
        name = req.full_url.split("/resolve/", 1)[1].split("/", 1)[1]
        data = self.blobs[agent.urllib.parse.unquote(name)]
        start, end = (int(x) for x in req.get_header("Range").split("=")[1].split("-"))
        return FakeResponse(data[start:end + 1], 206)


class SelectFilesTest(unittest.TestCase):
    listing = [("IQ2_XS/a-00001-of-00002.gguf", 10), ("IQ2_XS/a-00002-of-00002.gguf", 20),
               ("README.md", 1), ("model.safetensors", 30), ("cover.webp", 5), ("config.json", 2)]

    def test_explicit_list_keeps_order_and_sizes(self):
        got = agent.select_files(self.listing, files=["IQ2_XS/a-00002-of-00002.gguf", "README.md"])
        self.assertEqual(got, [("IQ2_XS/a-00002-of-00002.gguf", 20), ("README.md", 1)])

    def test_missing_file_is_an_error(self):
        with self.assertRaises(agent.AgentError):
            agent.select_files(self.listing, files=["nope.gguf"])

    def test_include_and_exclude_patterns(self):
        got = agent.select_files(self.listing, include=["*.json", "*.safetensors", "*.webp"], exclude=["*.webp"])
        self.assertEqual([p for p, _ in got], ["model.safetensors", "config.json"])

    def test_include_matches_directories(self):
        got = agent.select_files(self.listing, include=["IQ2_XS/*.gguf"])
        self.assertEqual(len(got), 2)


class ChunkPlanTest(unittest.TestCase):
    def test_chunks_cover_every_byte_once(self):
        files = [("a", 10), ("b", 25), ("c", 0), ("d", 8)]
        chunks = agent.plan_chunks(files, 8)
        covered = {}
        for i, start, end in chunks:
            covered.setdefault(i, []).append((start, end))
        for i, (_, size) in enumerate(files):
            spans = sorted(covered.get(i, []))
            self.assertEqual(sum(e - s + 1 for s, e in spans), size)
            if spans:
                self.assertEqual(spans[0][0], 0)
                self.assertEqual(spans[-1][1], size - 1)

    def test_biggest_file_first(self):
        chunks = agent.plan_chunks([("small", 4), ("big", 40)], 8)
        self.assertEqual(chunks[0][0], 1)


class DownloaderTest(unittest.TestCase):
    def setUp(self):
        rng = random.Random(7)
        self.blobs = {"dir/one.gguf": rng.randbytes(1_000_003), "dir/two.gguf": rng.randbytes(77),
                      "three.json": b"{}"}
        self.files = [(k, len(v)) for k, v in self.blobs.items()]

    def run_download(self, hub, flatten):
        with tempfile.TemporaryDirectory() as d:
            dl = agent.Downloader("org/repo", "abc", self.files, d, connections=4, chunk_size=65_536,
                                  flatten=flatten, opener=hub)
            with mock.patch.object(agent.time, "sleep", lambda s: None):   # retries back off instantly
                paths = dl.run()
            contents = {p: pathlib.Path(p).read_bytes() for p in paths}
            return d, paths, contents, dl

    def test_parallel_download_is_byte_exact(self):
        d, paths, contents, dl = self.run_download(FakeHub(self.blobs), flatten=False)
        for (name, _), path in zip(self.files, paths):
            self.assertEqual(contents[path], self.blobs[name])
            self.assertEqual(path, os.path.join(d, name))
        self.assertEqual(dl.done_bytes, sum(len(v) for v in self.blobs.values()))

    def test_flatten_and_retries(self):
        d, paths, contents, _ = self.run_download(FakeHub(self.blobs, fail_every=5), flatten=True)
        self.assertEqual(sorted(os.path.basename(p) for p in paths), ["one.gguf", "three.json", "two.gguf"])
        for (name, _), path in zip(self.files, paths):
            self.assertEqual(os.path.dirname(path), d)
            self.assertEqual(contents[path], self.blobs[name])


class MetricsTest(unittest.TestCase):
    VLLM = """# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="gemma"} 1.0
vllm:num_requests_waiting{engine="0",model_name="gemma"} 0.0
vllm:prompt_tokens_total{engine="0",model_name="gemma"} 1234.0
vllm:generation_tokens_total{engine="0",model_name="gemma"} 567.0
vllm:request_success_total{engine="0",finished_reason="stop",model_name="gemma"} 3.0
vllm:request_success_total{engine="0",finished_reason="length",model_name="gemma"} 1.0
"""

    def test_prometheus_sums_labels(self):
        m = agent.parse_prometheus(self.VLLM)
        self.assertEqual(m["vllm:request_success_total"], 4.0)
        self.assertEqual(m["vllm:prompt_tokens_total"], 1234.0)

    def test_vllm_activity(self):
        busy, work = agent.vllm_activity(agent.parse_prometheus(self.VLLM))
        self.assertTrue(busy)
        self.assertEqual(work, 1234 + 567 + 4)

    def test_strata_activity(self):
        st = {"activity": {"requests": 9, "in_flight": 0, "last_request_at": 1760000000}}
        self.assertEqual(agent.strata_activity(st), (False, 9, 1760000000))


class CommandTest(unittest.TestCase):
    def job(self, **over):
        j = {"recipe_id": "qwen", "engine": "strata", "remote_port": 8081, "served_model_name": "qwen3.8",
             "download": {"dest": "/content/models/qwen"},
             "strata": {"family": "qwen", "model": "IQ2_XS", "context": 65536, "vision": "no"},
             "vllm": {"version": "0.31.0", "args": ["--max-model-len", "32768"]}}
        j.update(over)
        return j

    def test_strata_setup_args(self):
        args = agent.strata_setup_args(self.job())
        self.assertEqual(args[:3], ["setup.py", "--setup", "--yes"])
        for flag, value in [("--family", "qwen"), ("--model", "IQ2_XS"), ("--context", "65536"),
                            ("--vision", "no"), ("--port", "8081"), ("--host", "127.0.0.1"),
                            ("--gguf-dir", "/content/models/qwen")]:
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertIn("--no-start", args)
        self.assertIn("--no-browser", args)
        self.assertNotIn("--api-key", args)

    def test_gpu_settings_override_strata(self):
        args = agent.strata_setup_args(self.job(gpu_settings={"strata": {"context": 131072, "parallel": 2}},
                                                api_key="k"))
        self.assertEqual(args[args.index("--context") + 1], "131072")
        self.assertEqual(args[args.index("--parallel") + 1], "2")
        self.assertEqual(args[args.index("--api-key") + 1], "k")

    def test_vllm_serve_args(self):
        args = agent.vllm_serve_args(self.job(gpu_settings={"vllm": {"args": ["--kv-cache-dtype", "fp8"]}}),
                                     "/content/models/gemma")
        self.assertEqual(args[:2], ["serve", "/content/models/gemma"])
        self.assertEqual(args[args.index("--served-model-name") + 1], "qwen3.8")
        self.assertEqual(args[args.index("--port") + 1], "8081")
        self.assertEqual(args[-2:], ["--kv-cache-dtype", "fp8"])


class StatusTest(unittest.TestCase):
    def test_phases_and_atomic_file(self):
        with tempfile.TemporaryDirectory() as d:
            path, log = os.path.join(d, "status.json"), os.path.join(d, "agent.log")
            st = agent.Status({"recipe_id": "r", "engine": "vllm", "remote_port": 8082,
                               "auto_stop_idle_minutes": 30}, path=path, log_path=log, echo=False)
            st.phase("preparing")
            st.phase("downloading", "org/repo")
            st.update(download={"bytes_done": 5, "bytes_total": 10}, force=True)
            data = json.loads(pathlib.Path(path).read_text())
            self.assertEqual(data["phase"], "downloading")
            self.assertIn("end", data["phases"]["preparing"])
            self.assertEqual(data["download"]["bytes_total"], 10)
            self.assertEqual(data["activity"]["auto_stop_minutes"], 30)
            self.assertFalse(os.path.exists(path + ".tmp"))
            self.assertIn("phase downloading: org/repo", pathlib.Path(log).read_text())

    def test_log_tail_is_bounded(self):
        with tempfile.TemporaryDirectory() as d:
            st = agent.Status({}, path=os.path.join(d, "s.json"), log_path=os.path.join(d, "l"), echo=False)
            for i in range(100):
                st.log(f"line {i}")
            self.assertEqual(len(st.get("log_tail")), 40)
            self.assertTrue(st.get("log_tail")[-1].endswith("line 99"))


if __name__ == "__main__":
    unittest.main()
