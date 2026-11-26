import hashlib
import importlib.util
import io
import json
import os
import pathlib
import random
import tarfile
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

    def test_repo_files_keeps_lfs_hashes(self):
        info = {"siblings": [{"rfilename": "UD-Q4_K_XL/a-00001-of-00002.gguf", "size": 10,
                              "lfs": {"sha256": "ab" * 32, "size": 10, "pointerSize": 134}},
                             {"rfilename": "README.md", "size": 3}, {"rfilename": "config.json"}]}
        files, sha = agent.repo_files(info)
        self.assertEqual(files, [("UD-Q4_K_XL/a-00001-of-00002.gguf", 10), ("README.md", 3), ("config.json", 0)])
        self.assertEqual(sha, {"UD-Q4_K_XL/a-00001-of-00002.gguf": "ab" * 32})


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

    def run_download(self, hub, flatten, **kw):
        with tempfile.TemporaryDirectory() as d:
            dl = agent.Downloader("org/repo", "abc", self.files, d, connections=4, chunk_size=65_536,
                                  flatten=flatten, opener=hub, **kw)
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

    def test_sha256_checked_while_downloading(self):
        sha = {name: hashlib.sha256(data).hexdigest() for name, data in self.blobs.items()}
        d, _, _, dl = self.run_download(FakeHub(self.blobs, fail_every=7), flatten=True, sha256s=sha)
        self.assertEqual(dl.verified, {os.path.join(d, os.path.basename(n)): h for n, h in sha.items()})

    def test_only_named_files_are_hashed(self):
        sha = {"dir/two.gguf": hashlib.sha256(self.blobs["dir/two.gguf"]).hexdigest()}
        d, _, _, dl = self.run_download(FakeHub(self.blobs), flatten=False, sha256s=sha)
        self.assertEqual(list(dl.verified), [os.path.join(d, "dir/two.gguf")])

    def test_sha256_mismatch_is_an_error(self):
        with self.assertRaisesRegex(agent.AgentError, "SHA-256"):
            self.run_download(FakeHub(self.blobs), flatten=False, sha256s={"dir/one.gguf": "0" * 64})

    def test_empty_file_hash(self):
        with tempfile.TemporaryDirectory() as d:
            dl = agent.Downloader("org/repo", "abc", [("empty.bin", 0)], d, opener=FakeHub({}),
                                  sha256s={"empty.bin": hashlib.sha256(b"").hexdigest()})
            dl.run()
            self.assertEqual(list(dl.verified), [os.path.join(d, "empty.bin")])

    def test_contiguous_mark_waits_for_gaps(self):
        dl = agent.Downloader("org/repo", "abc", [("f", 30)], "/nowhere")
        dl._finished("f", 10, 19)
        self.assertEqual(dl.contiguous["f"], 0)
        dl._finished("f", 0, 9)
        self.assertEqual(dl.contiguous["f"], 20)
        dl._finished("f", 20, 29)
        self.assertEqual(dl.contiguous["f"], 30)

    def test_byte_ranges_of_another_file(self):
        shard = self.blobs["dir/one.gguf"]
        url = "https://huggingface.co/org/ckpt/resolve/abc/model-00002.safetensors"
        files = [("a.bin", 300_000), ("b.bin", 77)]
        with tempfile.TemporaryDirectory() as d:
            agent.Downloader(None, None, files, d, connections=3, chunk_size=65_536,
                             opener=FakeHub({"model-00002.safetensors": shard}),
                             sources={"a.bin": (url, 1000), "b.bin": (url, 900_000)}).run()
            self.assertEqual(pathlib.Path(d, "a.bin").read_bytes(), shard[1000:301_000])
            self.assertEqual(pathlib.Path(d, "b.bin").read_bytes(), shard[900_000:900_077])


class StrataPrepTest(unittest.TestCase):
    def test_requirement_lines_as_setup_records_them(self):
        text = ('# pinned (#214)\nnumpy==2.5.3; python_version >= "3.12"\n\njinja2==3.1.6  # templates\n'
                '   \ncolorama==0.4.6; sys_platform == "win32"\n')
        self.assertEqual(agent.strata_requirement_lines(text),
                         ['numpy==2.5.3; python_version >= "3.12"', "jinja2==3.1.6",
                          'colorama==0.4.6; sys_platform == "win32"'])

    def test_finish_marks_hold_the_sha256(self):
        with tempfile.TemporaryDirectory() as d:
            shard = os.path.join(d, "Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf")
            agent.write_finish_marks({shard: "cd" * 32})
            self.assertEqual(pathlib.Path(shard + ".done").read_text(), "sha256 " + "cd" * 32)

    def test_mtp_prefill_ranges(self):
        repo = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/de4b8e4d/"
        inv = {"repo": repo, "tensors": [
            {"name": "mtp.fc_hidden.weight", "shard": "model-00002-of-00131.safetensors", "dtype": "BF16",
             "shape": [2560, 5120], "start": 5000, "end": 26219999, "bytes": 26215000},
            {"name": "mtp.layers.0.mlp.experts.down_proj", "shard": "model-00131-of-00131.safetensors",
             "dtype": "BF16", "shape": [512, 2560, 640], "start": 8, "end": 1677721607, "bytes": 1677721600}]}
        files, sources = agent.mtp_prefill(inv)
        self.assertEqual(files, [("mtp.fc_hidden.weight.bin", 26215000),
                                 ("mtp.layers.0.mlp.experts.down_proj.bin", 1677721600)])
        self.assertEqual(sources["mtp.fc_hidden.weight.bin"], (repo + "model-00002-of-00131.safetensors", 5000))
        self.assertEqual(sources["mtp.layers.0.mlp.experts.down_proj.bin"][1], 8)

    def test_all_strata_models_are_hashed_during_download(self):
        def strata(family, gpu=None):
            job = {"remote_port": 8081, "strata": {"family": family}, "gpu_settings": {"strata": gpu or {}}}
            return agent.StrataEngine(job, None)
        self.assertTrue(strata("unsloth").wants_sha256())
        self.assertTrue(strata("qwen").wants_sha256())
        self.assertTrue(strata("swift").wants_sha256())
        self.assertTrue(strata("qwen", {"family": "unsloth"}).wants_sha256())
        self.assertFalse(agent.VLLMEngine({"remote_port": 8082}, None).wants_sha256())

    def test_threaded_drivers_compile(self):
        compile(agent.MTP_INVENTORY_THREADED, "mtp_inventory_threaded.py", "exec")
        compile(agent.MTP_PACK_THREADED, "mtp_pack_threaded.py", "exec")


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
        args = agent.strata_setup_args(self.job(gpu_settings={"strata": {"context": 131072, "parallel": 2,
                                                                      "cuda": 12, "kv": "int8",
                                                                      "kv_streaming": "off"}},
                                                api_key="k"))
        self.assertEqual(args[args.index("--context") + 1], "131072")
        self.assertEqual(args[args.index("--parallel") + 1], "2")
        self.assertEqual(args[args.index("--api-key") + 1], "k")
        self.assertEqual(args[args.index("--cuda") + 1], "12")
        self.assertEqual(args[args.index("--kv") + 1], "int8")
        self.assertEqual(args[args.index("--kv-streaming") + 1], "off")

    def test_swift_run_uses_gateway_name_and_keeps_mtp_and_ple_shard(self):
        job = self.job(served_model_name="swift-1.5-abliterated")
        job["strata"].update(spec=4, ple_io="ram", sampling={"temperature": 1.0})
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "strata-swift.json")
            cfg = {"args": ["--mtp", "/mtp/rt", "--spec", "3", "--ple-gguf", "shard1.gguf",
                            "--ple-io", "direct"], "model_name": "swift-1.5"}
            pathlib.Path(path).write_text(json.dumps(cfg))
            agent.configure_strata_run(path, job)
            got = json.loads(pathlib.Path(path).read_text())
            self.assertEqual(got["model_name"], "swift-1.5-abliterated")
            args = got["args"]
            for flag, value in [("--mtp", "/mtp/rt"), ("--spec", "4"), ("--ple-gguf", "shard1.gguf"),
                                ("--ple-io", "ram")]:
                self.assertEqual(args.count(flag), 1)
                self.assertEqual(args[args.index(flag) + 1], value)
            self.assertEqual(got["sampling"]["temperature"], 1.0)

    def test_speed_projection_is_asked_of_setup(self):
        self.assertNotIn("--experimental-speed-projection", agent.strata_setup_args(self.job()))
        job = self.job()
        job["strata"]["speed_projection"] = True
        args = agent.strata_setup_args(job)
        self.assertEqual(args[args.index("--experimental-speed-projection") + 1], "on")

    def test_speed_projection_for_another_family(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "setup.py")
            with open(p, "w") as f:
                f.write('    if family in ("qwen", "coder"):                   # the Coder\n        pass\n')
            agent.allow_speed_projection(p, "unsloth")
            with open(p) as f:
                self.assertIn("if family in (\"qwen\", \"coder\", 'unsloth'):", f.read())
            with self.assertRaises(agent.AgentError):          # the check is not there any more
                agent.allow_speed_projection(p, "unsloth")

    def test_speed_projection_off_by_default(self):
        with tempfile.TemporaryDirectory() as d:
            old, new = os.path.join(d, "strata-a.json"), os.path.join(d, "strata-iq2_xs.json")
            with open(old, "w") as f:
                json.dump({"args": []}, f)
            os.utime(old, (1, 1))
            with open(new, "w") as f:
                json.dump({"args": ["--control-vector-scaled", "v.gguf:1.0"], "sampling": {"temperature": 0.6}}, f)
            self.assertEqual(agent.strata_run_config(d), new)
            agent.speed_projection_off_by_default(new)
            with open(new) as f:
                cfg = json.load(f)
            self.assertEqual(cfg["sampling"], {"temperature": 0.6, "experimental_speed_projection": False})
            self.assertEqual(cfg["args"][0], "--control-vector-scaled")
            with self.assertRaises(agent.AgentError):          # setup left it out
                agent.speed_projection_off_by_default(old)

    def test_vllm_serve_args(self):
        args = agent.vllm_serve_args(self.job(gpu_settings={"vllm": {"args": ["--kv-cache-dtype", "fp8"]}}),
                                     "/content/models/gemma")
        self.assertEqual(args[:2], ["serve", "/content/models/gemma"])
        self.assertEqual(args[args.index("--served-model-name") + 1], "qwen3.8")
        self.assertEqual(args[args.index("--port") + 1], "8081")
        self.assertEqual(args[-2:], ["--kv-cache-dtype", "fp8"])


class StrataPackageTest(unittest.TestCase):
    def test_official_package_installs_atomically_and_is_reused(self):
        with tempfile.TemporaryDirectory() as d:
            root, work = os.path.join(d, "Strata"), os.path.join(d, "work")
            os.makedirs(root)
            archive = os.path.join(d, "engine.tar.gz")
            contents = {
                "BUILD.json": json.dumps({"version": "0.1.55", "archs": [89, 120], "source": "release"}).encode(),
                "engine-component.json": json.dumps({"id": "strata-engine", "version": "0.1.55",
                    "platform": "linux-x86_64", "backend": "cuda", "entrypoint": "strata",
                    "variant": "cuda13", "archs": ["sm_89", "sm_120"]}).encode(),
                "strata": b"executable", "libcudart.so.13": b"runtime",
            }
            with tarfile.open(archive, "w:gz") as tar:
                for name, data in contents.items():
                    entry = tarfile.TarInfo(name)
                    entry.size = len(data)
                    tar.addfile(entry, io.BytesIO(data))
            package = {"url": "https://example.test/engine.tar.gz", "sha256": "ab" * 32,
                       "size": os.path.getsize(archive), "version": "0.1.55", "cuda": 13}
            with mock.patch.object(agent, "Downloader") as downloader:
                downloader.return_value.run.return_value = [archive]
                agent.install_strata_package(package, "G4", mock.Mock(), root, work)
                agent.install_strata_package(package, "G4", mock.Mock(), root, work)
                self.assertEqual(downloader.call_count, 1)
                self.assertEqual(downloader.call_args.kwargs["sha256s"], {"engine.tar.gz": package["sha256"]})
            target = pathlib.Path(root, "engine")
            self.assertEqual((target / "libcudart.so.13").read_bytes(), b"runtime")
            self.assertTrue(os.access(target / "strata", os.X_OK))
            self.assertEqual(json.loads((target / "BUILD.json").read_text())["source"], "prebuilt")
            self.assertFalse(os.path.exists(archive))
            with self.assertRaisesRegex(agent.AgentError, "A100"):
                agent.check_strata_package(str(target), package, "A100")
            with self.assertRaisesRegex(agent.AgentError, "engine 0.1.54"):
                agent.check_strata_package(str(target), {**package, "version": "0.1.54"}, "G4")


class RamPlacementTest(unittest.TestCase):
    FILES = [("Mix/m-00001-of-00004.gguf", 10), ("Mix/m-00002-of-00004.gguf", 20),
             ("Mix/m-00003-of-00004.gguf", 30), ("Mix/m-00004-of-00004.gguf", 40)]

    def test_patterns_match_names_or_paths(self):
        self.assertEqual(agent.ram_files(self.FILES, ["*-00002-of-*", "Mix/m-00004-of-00004.gguf"]),
                         [self.FILES[1], self.FILES[3]])
        self.assertEqual(agent.ram_files(self.FILES, None), [])

    def test_links_point_into_ram_and_are_reused(self):
        with tempfile.TemporaryDirectory() as d:
            dl = {"dest": os.path.join(d, "models")}
            ram = os.path.join(d, "shm")
            links = agent.ram_links(dl, self.FILES[2:3], ram)
            self.assertEqual(links, [os.path.join(d, "models", "Mix", "m-00003-of-00004.gguf")])
            self.assertEqual(os.readlink(links[0]), os.path.join(ram, "m-00003-of-00004.gguf"))
            with open(links[0], "wb") as f:        # the downloader writes through the link
                f.write(b"x")
            self.assertTrue(os.path.exists(os.path.join(ram, "m-00003-of-00004.gguf")))
            self.assertEqual(agent.ram_links(dl, self.FILES[2:3], ram), links)


def gguf_bytes(kvs, tensors, alignment=32):
    """A GGUF file: kvs [(key, type, value)], tensors [(name, offset)], then enough data after the last offset."""
    import struct

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), len(kvs))
    for key, t, value in kvs:
        out += s(key) + struct.pack("<I", t)
        if t == 8:
            out += s(value)
        elif t == 9:
            out += struct.pack("<IQ", 8, len(value)) + b"".join(s(v) for v in value)
        elif t == 4:
            out += struct.pack("<I", value)
    for name, offset in tensors:
        out += s(name) + struct.pack("<I", 2) + struct.pack("<QQ", 4, 4) + struct.pack("<I", 0)
        out += struct.pack("<Q", offset)
    out += b"\0" * ((-len(out)) % alignment)
    return out


class GGUFTest(unittest.TestCase):
    def test_tensor_sizes_from_offsets(self):
        data = gguf_bytes([("general.name", 8, "m"), ("tokenizer.ggml.tokens", 9, ["a", "bb"]),
                           ("general.alignment", 4, 64)],
                          [("blk.0.ffn_up_exps.weight", 0), ("token_embd.weight", 128), ("output.weight", 192)],
                          alignment=64)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.gguf")
            with open(p, "wb") as f:
                f.write(data + b"\1" * 256)
            self.assertEqual(agent.gguf_tensor_sizes(p), [("blk.0.ffn_up_exps.weight", 128),
                                                          ("token_embd.weight", 64), ("output.weight", 64)])

    def test_not_a_gguf(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.gguf")
            with open(p, "wb") as f:
                f.write(b"nope" + b"\0" * 32)
            with self.assertRaises(agent.AgentError):
                agent.gguf_tensor_sizes(p)


GB = 10 ** 9


class LlamaCppTest(unittest.TestCase):
    # layers 0-1 have their experts in a RAM file, layers 2-3 on the disk
    TENSORS = [("per_layer_token_embd.weight", 100 * GB, False), ("token_embd.weight", 1 * GB, False)] + [
        t for n in range(4) for t in ((f"blk.{n}.attn_q_b.weight", 1 * GB, n < 2),
                                      (f"blk.{n}.ffn_up_exps.weight", 10 * GB, n < 2),
                                      (f"blk.{n}.ffn_down_exps.weight", 10 * GB, n < 2),
                                      (f"blk.{n}.ffn_up_shexp.weight", 1 * GB, n < 2))]

    def plan(self, budget, extra=0):
        return agent.plan_llamacpp_offload(self.TENSORS, budget * GB, [r"per_layer_token_embd\.weight"], extra)

    def test_ram_layers_and_the_engram_stay_on_the_cpu(self):
        ot, summary = self.plan(100)
        self.assertEqual(ot, [r"per_layer_token_embd\.weight=CPU",
                              r"blk\.(0|1)\.ffn_[a-z_]*_exps[a-z_.]*=CPU"])
        self.assertEqual(summary["cpu_expert_layers"], [0, 1])
        self.assertEqual(summary["moved_layers"], [])
        self.assertEqual(summary["gpu_gb"], 1 + 8 + 40)
        self.assertEqual(summary["cpu_experts_gb"], 40)

    def test_layers_move_to_the_cpu_when_over_budget_or_asked(self):
        _, summary = self.plan(40)
        self.assertEqual(summary["moved_layers"], [3])
        self.assertEqual(summary["gpu_gb"], 29)
        _, summary = self.plan(100, extra=2)
        self.assertEqual(summary["moved_layers"], [3, 2])
        self.assertEqual(summary["cpu_expert_layers"], [0, 1, 2, 3])

    def test_the_placement_regex_matches_only_experts(self):
        import re
        ot, _ = self.plan(100)
        pattern = ot[1].rsplit("=", 1)[0]
        self.assertTrue(re.search(pattern, "blk.1.ffn_gate_exps.weight"))
        self.assertFalse(re.search(pattern, "blk.1.ffn_up_shexp.weight"))
        self.assertFalse(re.search(pattern, "blk.11.ffn_up_exps.weight"))

    def test_server_args(self):
        job = {"remote_port": 8083, "served_model_name": "ds", "api_key": "k",
               "llamacpp": {"args": ["-c", 32768, "--jinja"]},
               "gpu_settings": {"llamacpp": {"args": ["-t", "24"]}}}
        args = agent.llamacpp_server_args(job, "/m/a-00001-of-00002.gguf", ["x=CPU", "y=CPU"])
        self.assertEqual(args[:2], ["-m", "/m/a-00001-of-00002.gguf"])
        self.assertEqual(args[args.index("--port") + 1], "8083")
        self.assertEqual(args[args.index("--alias") + 1], "ds")
        self.assertEqual(args[args.index("-c") + 1], "32768")
        self.assertEqual(args[args.index("-t") + 1], "24")
        self.assertEqual([args[i + 1] for i, a in enumerate(args) if a == "-ot"], ["x=CPU", "y=CPU"])
        self.assertEqual(args[-2:], ["--api-key", "k"])

    def test_activity_from_metrics(self):
        text = ("# TYPE llamacpp:prompt_tokens_total counter\nllamacpp:prompt_tokens_total 900\n"
                "llamacpp:prompt_tokens_cached_total 50\nllamacpp:tokens_predicted_total 40\n"
                "llamacpp:n_decode_total 41\nllamacpp:requests_processing 0\nllamacpp:requests_deferred 1\n")
        self.assertEqual(agent.llamacpp_activity(agent.parse_prometheus(text)), (True, 900 + 50 + 40 + 41))
        self.assertEqual(agent.llamacpp_activity({}), (False, 0))

    def test_hf_token_from_the_uploaded_file(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {}, clear=True):
            p = os.path.join(d, "hf_token")
            with mock.patch.object(agent, "HF_TOKEN_FILE", p):
                self.assertIsNone(agent.hf_token({}))
                with open(p, "w") as f:
                    f.write("hf_abc\n")
                self.assertEqual(agent.hf_token({}), "hf_abc")
                self.assertEqual(agent.hf_token({"hf_token": "hf_job"}), "hf_job")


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


class AgentLockTest(unittest.TestCase):
    def test_a_second_agent_does_not_start(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "agent.lock")
            first = agent.hold_agent_lock(path)
            self.assertIsNotNone(first)
            self.assertIsNone(agent.hold_agent_lock(path))
            first.close()
            again = agent.hold_agent_lock(path)
            self.assertIsNotNone(again)
            again.close()


if __name__ == "__main__":
    unittest.main()
