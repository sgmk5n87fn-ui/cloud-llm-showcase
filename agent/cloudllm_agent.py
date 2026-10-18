"""Cloud LLM agent: runs one model on a Colab VM and reports what it is doing.

The Mac app copies this file and a job description (job.json) to the VM over SSH and starts it in the Colab
kernel with `colab exec`. The agent then

  1. prepares the engine (Strata from a prebuilt engine zip, or vLLM in its own venv),
  2. downloads the model from Hugging Face with several connections,
  3. starts the OpenAI-compatible server on 127.0.0.1 (the Mac reaches it through an SSH port forward),
  4. writes its state to status.json every few seconds, and
  5. releases the VM when the server has been idle too long or the job has run out of time.

The kernel stays busy for as long as the agent runs, which is what keeps the Colab session alive.
Only the standard library is used, so the file also imports on the Mac for the unit tests.
"""

import fnmatch
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

WORK = "/content/cloudllm"
JOB_PATH = f"{WORK}/job.json"
STATUS_PATH = f"{WORK}/status.json"
AGENT_LOG = f"{WORK}/agent.log"
SERVER_LOG = f"{WORK}/server.log"
STOP_FLAG = f"{WORK}/stop"
STRATA_ROOT = "/content/Strata"
STRATA_DATA = "/content/Strata-data"
STRATA_REPO = "https://github.com/Niko1221/Strata.git"
HF_ENDPOINT = "https://huggingface.co"
USER_AGENT = "cloudllm-agent/1"

PHASES = ("starting", "preparing", "downloading", "installing", "launching", "loading", "ready",
          "stopping", "stopped", "error")


# ---------------------------------------------------------------------------------------------------- helpers


class AgentError(Exception):
    """A failure the status file should show as it is (no traceback needed)."""


def now():
    return time.time()


def fmt_bytes(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1000.0
    return f"{n:.1f} TB"


def atomic_write_json(path, data):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------- status


class Status:
    """Thread-safe agent state, written to status.json on every change (at most a few times a second)."""

    def __init__(self, job, path=STATUS_PATH, log_path=AGENT_LOG, echo=True):
        self.path, self.log_path, self.echo = path, log_path, echo
        self.lock = threading.RLock()
        self.last_write = 0.0
        self.data = {
            "schema": 1,
            "recipe_id": job.get("recipe_id"),
            "engine": job.get("engine"),
            "gpu_requested": job.get("gpu"),
            "phase": "starting",
            "message": "",
            "error": None,
            "started_at": now(),
            "updated_at": now(),
            "phases": {"starting": {"start": now()}},
            "download": None,
            "gpu": None,
            "host": None,
            "server": {"port": job.get("remote_port"), "healthy": False, "model": job.get("served_model_name")},
            "activity": {"last_active": None, "idle_seconds": 0, "requests": 0, "in_flight": 0,
                         "auto_stop_minutes": job.get("auto_stop_idle_minutes"), "max_hours": job.get("max_hours")},
            "metrics": {},
            "log_tail": [],
        }

    def log(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        with self.lock:
            tail = self.data["log_tail"]
            tail.append(line)
            del tail[:-40]
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except OSError:
                pass
        if self.echo:
            print(line, flush=True)
        self.write()

    def phase(self, name, message=""):
        assert name in PHASES, name
        with self.lock:
            prev = self.data["phase"]
            t = now()
            if prev in self.data["phases"] and "end" not in self.data["phases"][prev]:
                self.data["phases"][prev]["end"] = t
            self.data["phases"].setdefault(name, {})["start"] = t
            self.data["phase"] = name
            self.data["message"] = message
        self.log(f"phase {name}" + (f": {message}" if message else ""))
        self.write(force=True)

    def update(self, force=False, **fields):
        with self.lock:
            for k, v in fields.items():
                if isinstance(v, dict) and isinstance(self.data.get(k), dict):
                    self.data[k].update(v)
                else:
                    self.data[k] = v
        self.write(force=force)

    def get(self, key):
        with self.lock:
            v = self.data.get(key)
            return dict(v) if isinstance(v, dict) else v

    def write(self, force=False):
        t = now()
        with self.lock:
            if not force and t - self.last_write < 0.5:
                return
            self.last_write = t
            self.data["updated_at"] = t
            try:
                atomic_write_json(self.path, self.data)
            except OSError:
                pass


# ---------------------------------------------------------------------------------------------------- processes


def run_logged(cmd, status, cwd=None, env=None, timeout=None, label=None):
    """Run a command, stream its output into the agent log, and keep its last line as the status message."""
    label = label or os.path.basename(str(cmd[0]))
    status.log(f"$ {' '.join(str(c) for c in cmd)}")
    p = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, bufsize=0)
    start = now()
    buf = b""
    while True:
        chunk = p.stdout.read(4096)
        if not chunk:
            break
        buf += chunk
        # setup.py redraws progress with \r: treat it as a line break for the message
        parts = re.split(rb"[\r\n]", buf)
        buf = parts.pop()
        for raw in parts:
            line = raw.decode(errors="replace").rstrip()
            if line:
                status.log(f"[{label}] {line}")
                status.update(message=line[:300])
        if timeout and now() - start > timeout:
            p.kill()
            raise AgentError(f"{label} took longer than {timeout // 60} minutes")
    if buf.strip():
        status.log(f"[{label}] {buf.decode(errors='replace').strip()}")
    rc = p.wait()
    if rc != 0:
        raise AgentError(f"{label} failed with exit code {rc}")


def kill_tree(proc, grace=60):
    """SIGTERM the server's process group, then SIGKILL after `grace` seconds."""
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def http_get(url, timeout=5, headers=None):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


# ---------------------------------------------------------------------------------------------------- download


def hf_headers(token):
    h = {"User-Agent": USER_AGENT}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def hf_file_url(repo, revision, path):
    return f"{HF_ENDPOINT}/{repo}/resolve/{revision}/{urllib.parse.quote(path)}"


def hf_list_files(repo, revision, token=None):
    """[(path, size)] of a repository at a revision."""
    url = f"{HF_ENDPOINT}/api/models/{repo}/revision/{revision}?blobs=true"
    req = urllib.request.Request(url, headers=hf_headers(token))
    with urllib.request.urlopen(req, timeout=60) as r:
        info = json.load(r)
    return [(s["rfilename"], int(s.get("size") or 0)) for s in info.get("siblings", [])]


def select_files(listing, files=None, include=None, exclude=None):
    """The files of a listing to download: an explicit list, or include/exclude glob patterns."""
    if files:
        sizes = dict(listing)
        missing = [f for f in files if f not in sizes]
        if missing:
            raise AgentError(f"not in the repository: {', '.join(missing)}")
        return [(f, sizes[f]) for f in files]
    chosen = []
    for path, size in listing:
        name = path.rsplit("/", 1)[-1]
        if include and not any(fnmatch.fnmatch(path, p) or fnmatch.fnmatch(name, p) for p in include):
            continue
        if exclude and any(fnmatch.fnmatch(path, p) or fnmatch.fnmatch(name, p) for p in exclude):
            continue
        chosen.append((path, size))
    if not chosen:
        raise AgentError("no files matched the recipe's include patterns")
    return chosen


def plan_chunks(files, chunk_size):
    """[(file_index, start, end_inclusive)] covering every byte of every file, big files first."""
    order = sorted(range(len(files)), key=lambda i: -files[i][1])
    chunks = []
    for i in order:
        size = files[i][1]
        for start in range(0, size, chunk_size):
            chunks.append((i, start, min(size, start + chunk_size) - 1))
    return chunks


class Downloader:
    """Parallel HTTP range download of Hugging Face files into a folder, with progress for the status file."""

    def __init__(self, repo, revision, files, dest, token=None, connections=8, chunk_size=128 << 20,
                 flatten=False, status=None, opener=None):
        self.repo, self.revision, self.files, self.dest = repo, revision, files, dest
        self.token, self.connections, self.chunk_size, self.flatten = token, connections, chunk_size, flatten
        self.status = status
        self.opener = opener or urllib.request.urlopen
        self.done_bytes = 0
        self.total_bytes = sum(size for _, size in files)
        self.lock = threading.Lock()
        self.errors = []

    def local_path(self, path):
        return os.path.join(self.dest, os.path.basename(path) if self.flatten else path)

    def _fetch(self, path, start, end, fd):
        """Write bytes start..end of `path` at their offsets; returns when the range is complete."""
        pos, attempt = start, 0
        while pos <= end:
            headers = {**hf_headers(self.token), "Range": f"bytes={pos}-{end}"}
            req = urllib.request.Request(hf_file_url(self.repo, self.revision, path), headers=headers)
            try:
                with self.opener(req, timeout=60) as r:
                    if r.status != 206 and not (r.status == 200 and pos == 0 and end + 1 >= self._size(path)):
                        raise AgentError(f"{path}: the server ignored the byte range (HTTP {r.status})")
                    while pos <= end:
                        block = r.read(min(4 << 20, end - pos + 1))
                        if not block:
                            break
                        os.pwrite(fd, block, pos)
                        pos += len(block)
                        with self.lock:
                            self.done_bytes += len(block)
                attempt = 0
            except AgentError:
                raise
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                attempt += 1
                if attempt > 8:
                    raise AgentError(f"{path}: download failed ({e})")
                time.sleep(min(30, 2 ** attempt))

    def _size(self, path):
        return dict(self.files)[path]

    def run(self):
        os.makedirs(self.dest, exist_ok=True)
        fds = {}
        for path, size in self.files:
            lp = self.local_path(path)
            os.makedirs(os.path.dirname(lp), exist_ok=True)
            fd = os.open(lp, os.O_RDWR | os.O_CREAT, 0o644)
            os.ftruncate(fd, size)
            fds[path] = fd
        tasks = plan_chunks(self.files, self.chunk_size)
        task_lock = threading.Lock()

        def worker():
            while True:
                with task_lock:
                    if not tasks or self.errors:
                        return
                    i, start, end = tasks.pop(0)
                path = self.files[i][0]
                try:
                    self._fetch(path, start, end, fds[path])
                except Exception as e:      # noqa: BLE001 - reported through the status file
                    with task_lock:
                        self.errors.append(str(e))
                    return

        threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, self.connections))]
        for t in threads:
            t.start()
        last, last_bytes, rate = now(), 0, 0.0
        while any(t.is_alive() for t in threads):
            time.sleep(1)
            t = now()
            with self.lock:
                done = self.done_bytes
            inst = (done - last_bytes) / max(1e-6, t - last)
            rate = inst if rate == 0 else 0.7 * rate + 0.3 * inst
            last, last_bytes = t, done
            if self.status:
                eta = (self.total_bytes - done) / rate if rate > 0 else None
                self.status.update(download={"bytes_done": done, "bytes_total": self.total_bytes,
                                             "rate_bps": round(rate), "eta_seconds": round(eta) if eta else None,
                                             "files_total": len(self.files)},
                                   message=f"{fmt_bytes(done)} / {fmt_bytes(self.total_bytes)} "
                                           f"({fmt_bytes(rate)}/s)")
        for fd in fds.values():
            os.close(fd)
        if self.errors:
            raise AgentError(self.errors[0])
        if self.done_bytes < self.total_bytes:
            raise AgentError(f"download incomplete: {self.done_bytes} of {self.total_bytes} bytes")
        if self.status:
            self.status.update(download={"bytes_done": self.total_bytes, "bytes_total": self.total_bytes,
                                         "rate_bps": round(rate), "eta_seconds": 0}, force=True)
        return [self.local_path(p) for p, _ in self.files]


# ---------------------------------------------------------------------------------------------------- engines


def strata_setup_args(job):
    """The arguments of Strata's one-time setup (installs the model, does not start it)."""
    s, gpu = job["strata"], job.get("gpu_settings", {}).get("strata", {})
    a = {**s, **gpu}
    args = ["setup.py", "--setup", "--yes", "--family", a["family"], "--model", a["model"],
            "--context", str(a.get("context", 32768)), "--vision", a.get("vision", "no"),
            "--data-dir", STRATA_DATA, "--host", "127.0.0.1", "--port", str(job["remote_port"]),
            "--no-start", "--no-browser", "--gguf-dir", job["download"]["dest"]]
    if job.get("api_key"):
        args += ["--api-key", job["api_key"]]
    if a.get("parallel"):
        args += ["--parallel", str(a["parallel"])]
    args += [str(x) for x in a.get("extra_args", [])]
    return args


def vllm_serve_args(job, model_dir):
    v, gpu = job["vllm"], job.get("gpu_settings", {}).get("vllm", {})
    args = ["serve", model_dir, "--served-model-name", job["served_model_name"],
            "--host", "127.0.0.1", "--port", str(job["remote_port"])]
    args += [str(x) for x in v.get("args", [])]
    args += [str(x) for x in gpu.get("args", [])]
    if job.get("api_key"):
        args += ["--api-key", job["api_key"]]
    return args


def parse_prometheus(text):
    """{metric_name: summed value} of a Prometheus text exposition (labels are summed away)."""
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN|\+Inf|-Inf)", line)
        if not m:
            continue
        try:
            val = float(m.group(3))
        except ValueError:
            continue
        out[m.group(1)] = out.get(m.group(1), 0.0) + val
    return out


def vllm_activity(metrics):
    """(busy, work_counter) from vLLM's /metrics."""
    running = metrics.get("vllm:num_requests_running", 0) + metrics.get("vllm:num_requests_waiting", 0)
    work = (metrics.get("vllm:prompt_tokens_total", 0) + metrics.get("vllm:generation_tokens_total", 0)
            + metrics.get("vllm:request_success_total", 0))
    return running > 0, work


def strata_activity(status_json):
    """(busy, work_counter, last_request_at) from Strata's /v1/status."""
    act = status_json.get("activity") or {}
    return (act.get("in_flight") or 0) > 0, act.get("requests") or 0, act.get("last_request_at")


class Engine:
    """What the agent needs from an engine: prepare, launch, health, activity."""

    name = "engine"

    def __init__(self, job, status):
        self.job, self.status, self.proc = job, status, None
        self.port = job["remote_port"]

    def base(self):
        return f"http://127.0.0.1:{self.port}"

    def auth(self):
        key = self.job.get("api_key")
        return {"Authorization": f"Bearer {key}"} if key else {}

    def launch_process(self, cmd, cwd=None, env=None):
        self.status.log(f"$ {' '.join(cmd)}")
        log = open(SERVER_LOG, "ab")
        self.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        self.status.update(server={"pid": self.proc.pid})

    def healthy(self):
        try:
            code, _ = http_get(self.base() + "/health", timeout=5)
            return code == 200
        except (urllib.error.URLError, OSError):
            return False

    def prepare(self):
        pass

    def install(self, files):
        pass

    def launch(self):
        raise NotImplementedError

    def activity(self):
        return False, 0, None, {}


class StrataEngine(Engine):
    name = "strata"

    def prepare(self):
        s = self.job["strata"]
        if not os.path.isdir(STRATA_ROOT):
            run_logged(["git", "clone", "--quiet", "--depth", "1", "--branch", s["tag"], STRATA_REPO, STRATA_ROOT],
                       self.status, label="git")
        head = subprocess.run(["git", "-C", STRATA_ROOT, "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
        if s.get("commit") and head != s["commit"]:
            raise AgentError(f"Strata {s['tag']} is at {head[:7]}, the recipe expects {s['commit'][:7]}")
        if not os.path.exists(f"{STRATA_ROOT}/.venv/bin/python"):
            # --seed puts pip into the venv: setup.sh removes a venv without pip
            run_logged(["uv", "venv", "-q", "--seed", f"{STRATA_ROOT}/.venv", "--python", "python3"], self.status,
                       label="uv")
            run_logged(["uv", "pip", "install", "-q", "--python", f"{STRATA_ROOT}/.venv/bin/python", "-r",
                        f"{STRATA_ROOT}/requirements.txt"], self.status, label="uv")
        z = s.get("engine_zip_remote")
        if z and not os.path.exists(f"{STRATA_ROOT}/engine/strata"):
            # the Mac uploads the zip over SSH after the agent has started (as <zip>.part, renamed when complete)
            deadline = now() + s.get("engine_zip_wait_minutes", 30) * 60
            if not os.path.exists(z):
                self.status.log("waiting for the engine zip from the Mac")
            while not os.path.exists(z):
                if now() > deadline:
                    raise AgentError("the prebuilt engine did not arrive from the Mac")
                time.sleep(2)
            with zipfile.ZipFile(z) as f:
                f.extractall(STRATA_ROOT)
            for name in os.listdir(f"{STRATA_ROOT}/engine"):
                p = f"{STRATA_ROOT}/engine/{name}"
                if not name.endswith(".json"):
                    os.chmod(p, 0o755)
            self.status.log(f"engine from {os.path.basename(z)}: {sorted(os.listdir(f'{STRATA_ROOT}/engine'))}")
        elif not os.path.exists(f"{STRATA_ROOT}/engine/strata"):
            self.status.log("no prebuilt engine: Strata's setup compiles it (about 10 minutes on an L4)")

    def install(self, files):
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        run_logged([f"{STRATA_ROOT}/.venv/bin/python", *strata_setup_args(self.job)], self.status,
                   cwd=STRATA_ROOT, env=env, timeout=90 * 60, label="setup")

    def launch(self):
        env = dict(os.environ, STRATA_EXECV="1", PYTHONUNBUFFERED="1")
        self.launch_process([f"{STRATA_ROOT}/.venv/bin/python", "setup.py", "--port", str(self.port)],
                            cwd=STRATA_ROOT, env=env)

    def activity(self):
        code, body = http_get(self.base() + "/v1/status", timeout=5, headers=self.auth())
        st = json.loads(body)
        busy, work, last = strata_activity(st)
        timings = st.get("last_timings") or {}
        metrics = {k: timings.get(k) for k in ("prompt_per_second", "predicted_per_second") if k in timings}
        return busy, work, last, metrics


class VLLMEngine(Engine):
    name = "vllm"

    def venv(self):
        return f"{WORK}/vllm-env"

    def prepare(self):
        v = self.job["vllm"]
        if not os.path.exists(f"{self.venv()}/bin/vllm"):
            run_logged(["uv", "venv", "-q", self.venv(), "--python", "python3"], self.status, label="uv")
            run_logged(["uv", "pip", "install", "-q", "--python", f"{self.venv()}/bin/python",
                        f"vllm=={v['version']}"], self.status, label="uv", timeout=30 * 60)

    def launch(self):
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        env.update({k: str(v) for k, v in self.job["vllm"].get("env", {}).items()})
        env.update({k: str(v) for k, v in self.job.get("gpu_settings", {}).get("vllm", {}).get("env", {}).items()})
        if self.job.get("hf_token"):
            env["HF_TOKEN"] = self.job["hf_token"]
        self.launch_process([f"{self.venv()}/bin/vllm", *vllm_serve_args(self.job, self.job["download"]["dest"])],
                            env=env)

    def activity(self):
        code, body = http_get(self.base() + "/metrics", timeout=5)
        m = parse_prometheus(body.decode(errors="replace"))
        busy, work = vllm_activity(m)
        metrics = {"generation_tokens_total": m.get("vllm:generation_tokens_total"),
                   "prompt_tokens_total": m.get("vllm:prompt_tokens_total")}
        return busy, work, None, metrics


ENGINES = {"strata": StrataEngine, "vllm": VLLMEngine}


# ---------------------------------------------------------------------------------------------------- VM


def gpu_snapshot():
    q = "name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return None
    parts = [p.strip() for p in out.split(",")]

    def num(x):
        try:
            return float(x)
        except ValueError:
            return None
    return {"name": parts[0], "util_pct": num(parts[1]), "mem_used_mib": num(parts[2]),
            "mem_total_mib": num(parts[3]), "temp_c": num(parts[4]), "power_w": num(parts[5])}


def host_snapshot():
    mem = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                mem[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    du = shutil.disk_usage("/content") if os.path.isdir("/content") else shutil.disk_usage("/")
    return {"ram_total_gb": round(mem.get("MemTotal", 0) / 1e9, 1),
            "ram_available_gb": round(mem.get("MemAvailable", 0) / 1e9, 1),
            "disk_free_gb": round(du.free / 1e9, 1), "load": round(os.getloadavg()[0], 1)}


def release_vm(status, reason):
    """Unassign this Colab VM (what google.colab.runtime.unassign does)."""
    status.phase("stopped", reason)
    try:
        from google.colab import runtime     # only on Colab
        runtime.unassign()
        return
    except Exception as e:                   # noqa: BLE001 - fall back to the runtime service's endpoint
        status.log(f"google.colab.runtime.unassign failed ({e!r}); calling the endpoint")
    addr = os.environ.get("TBE_RUNTIME_ADDR")
    if addr:
        req = urllib.request.Request(f"http://{addr}/unassign", data=b"", method="POST")
        urllib.request.urlopen(req, timeout=30)


class Monitor(threading.Thread):
    """Refreshes the GPU and host numbers in the status file every few seconds."""

    def __init__(self, status, every=5):
        super().__init__(daemon=True)
        self.status, self.every, self.stop = status, every, threading.Event()

    def run(self):
        while not self.stop.is_set():
            self.status.update(gpu=gpu_snapshot(), host=host_snapshot())
            self.stop.wait(self.every)


# ---------------------------------------------------------------------------------------------------- main


def serve(job, status, engine):
    """Watch the running server until it is told to stop, goes idle too long, or runs out of time."""
    idle_limit = (job.get("auto_stop_idle_minutes") or 0) * 60
    max_seconds = (job.get("max_hours") or 0) * 3600
    last_active, last_work, start = now(), None, now()
    while True:
        time.sleep(5)
        if engine.proc is not None and engine.proc.poll() is not None:
            raise AgentError(f"the server exited (code {engine.proc.returncode}); see server.log")
        if os.path.exists(STOP_FLAG):
            return "stop requested"
        try:
            busy, work, last_req, metrics = engine.activity()
            if busy or (last_work is not None and work != last_work):
                last_active = now()
            if last_req:
                last_active = max(last_active, float(last_req))
            last_work = work
            status.update(server={"healthy": True}, metrics=metrics,
                          activity={"last_active": last_active, "idle_seconds": round(now() - last_active),
                                    "requests": work, "in_flight": int(busy)})
        except (urllib.error.URLError, OSError, ValueError) as e:
            status.update(server={"healthy": engine.healthy()}, message=f"status check failed: {e}")
        if idle_limit and now() - last_active > idle_limit:
            return f"idle for {job['auto_stop_idle_minutes']} minutes"
        if max_seconds and now() - start > max_seconds:
            return f"ran for the {job['max_hours']}-hour limit"


def run_job(job, status):
    engine = ENGINES[job["engine"]](job, status)
    monitor = Monitor(status)
    monitor.start()
    status.update(host=host_snapshot(), gpu=gpu_snapshot(), force=True)
    try:
        status.phase("preparing", f"{engine.name} engine")
        prep_error = []

        def prep():
            try:
                engine.prepare()
            except Exception as e:           # noqa: BLE001 - raised again in the main thread
                prep_error.append(e)

        prep_thread = threading.Thread(target=prep, daemon=True)
        prep_thread.start()

        d = job["download"]
        status.phase("downloading", d["repo"])
        listing = hf_list_files(d["repo"], d.get("revision", "main"), job.get("hf_token"))
        files = select_files(listing, d.get("files"), d.get("include"), d.get("exclude"))
        status.log(f"{len(files)} files, {fmt_bytes(sum(s for _, s in files))}")
        free = shutil.disk_usage("/content").free if os.path.isdir("/content") else None
        need = sum(s for _, s in files)
        if free is not None and need > free - (8 << 30):
            raise AgentError(f"not enough disk: the model needs {fmt_bytes(need)}, {fmt_bytes(free)} is free")
        paths = Downloader(d["repo"], d.get("revision", "main"), files, d["dest"], token=job.get("hf_token"),
                           connections=d.get("connections", 8), flatten=d.get("flatten", False),
                           status=status).run()
        status.log(f"downloaded {len(paths)} files")
        prep_thread.join()
        if prep_error:
            raise prep_error[0]

        status.phase("installing", f"{engine.name} setup")
        engine.install(paths)

        status.phase("launching")
        engine.launch()
        status.phase("loading", "waiting for the server")
        deadline = now() + job.get("load_timeout_minutes", 30) * 60
        while not engine.healthy():
            if engine.proc is not None and engine.proc.poll() is not None:
                raise AgentError(f"the server exited while loading (code {engine.proc.returncode}); "
                                 "see server.log")
            if now() > deadline:
                raise AgentError("the server did not become ready in time")
            time.sleep(3)
        status.update(server={"healthy": True}, force=True)
        status.phase("ready", f"listening on 127.0.0.1:{engine.port}")
        reason = serve(job, status, engine)
        status.phase("stopping", reason)
        kill_tree(engine.proc)
        monitor.stop.set()
        if job.get("release_vm_on_stop", True):
            release_vm(status, reason)
        else:
            status.phase("stopped", reason)
    except Exception as e:                   # noqa: BLE001 - every failure ends up in the status file
        msg = str(e) if isinstance(e, AgentError) else f"{type(e).__name__}: {e}"
        status.update(error=msg, force=True)
        status.phase("error", msg)
        kill_tree(engine.proc, grace=10)
        # keep the VM a while so the app can read the logs, then release it
        grace = job.get("error_grace_minutes", 20) * 60
        t0 = now()
        while now() - t0 < grace and not os.path.exists(STOP_FLAG):
            time.sleep(5)
        monitor.stop.set()
        if job.get("release_vm_on_stop", True):
            release_vm(status, f"error: {msg}")


def main(job_path=JOB_PATH):
    os.makedirs(WORK, exist_ok=True)
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)
    status = Status(job)
    status.log(f"agent started for {job.get('recipe_id')} ({job.get('engine')}) on {job.get('gpu')}")
    run_job(job, status)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".json") else JOB_PATH)
