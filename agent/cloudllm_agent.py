"""Cloud LLM agent: runs one model on a Colab VM and reports what it is doing.

The Mac app copies this file and a job description (job.json) to the VM over SSH and starts it in the Colab
kernel with `colab exec`. The agent then

  1. prepares the engine (Strata from a pinned official package, vLLM in its own venv, or llama.cpp built from a pinned
     commit; Strata's MTP draft layer and the llama.cpp build happen while the model downloads),
  2. downloads the model from Hugging Face with several connections (hashing the files Strata's setup would check),
     keeping the files a recipe names in RAM (/dev/shm) when the disk cannot hold them all,
  3. starts the OpenAI-compatible server on 127.0.0.1 (the Mac reaches it through an SSH port forward),
  4. writes its state to status.json every few seconds, and
  5. releases the VM when the server has been idle too long or the job has run out of time.

The kernel stays busy for as long as the agent runs, which is what keeps the Colab session alive.
Only the standard library is used, so the file also imports on the Mac for the unit tests.
"""

import fcntl
import fnmatch
import hashlib
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tarfile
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
LOCK_PATH = f"{WORK}/agent.lock"
HF_TOKEN_FILE = f"{WORK}/hf_token"
STRATA_ROOT = "/content/Strata"
STRATA_DATA = "/content/Strata-data"
STRATA_REPO = "https://github.com/Niko1221/Strata.git"
STRATA_MTP = f"{STRATA_DATA}/mtp"
# the families Strata's setup loads its experimental speed projection (a refusal-direction vector) for by itself
STRATA_SPEED_PROJECTION_FAMILIES = ("qwen", "coder")
LLAMA_ROOT = f"{WORK}/llama.cpp"                # llama-server lives on the disk: /dev/shm is mounted noexec
LLAMA_BUILD = "/dev/shm/cloudllm-llama-build"   # its source and objects in RAM, as the model files may fill the disk
RAM_MODELS = "/dev/shm/cloudllm-models"         # the model files a recipe keeps in RAM (download.in_ram)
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


def run_logged(cmd, status, cwd=None, env=None, timeout=None, label=None, show=True):
    """Run a command, stream its output into the agent log, and keep its last line as the status message
    (show=False: into the log only, for work that runs beside another step)."""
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
                if show:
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


def hf_token(job):
    """The Hugging Face token for gated repositories.  The Mac uploads it over SSH once it is connected: in job.json
    or as a `colab exec --env` value it would be written into the colab CLI's history on the Mac."""
    token = job.get("hf_token") or os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        with open(HF_TOKEN_FILE, encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None


def hf_file_url(repo, revision, path):
    return f"{HF_ENDPOINT}/{repo}/resolve/{revision}/{urllib.parse.quote(path)}"


def hf_list_files(repo, revision, token=None):
    """[(path, size)] of a repository at a revision, and {path: sha256} of its LFS files."""
    url = f"{HF_ENDPOINT}/api/models/{repo}/revision/{revision}?blobs=true"
    req = urllib.request.Request(url, headers=hf_headers(token))
    with urllib.request.urlopen(req, timeout=60) as r:
        return repo_files(json.load(r))


def repo_files(info):
    """hf_list_files' answer, from the Hub's model info."""
    sibs = info.get("siblings", [])
    return ([(s["rfilename"], int(s.get("size") or 0)) for s in sibs],
            {s["rfilename"]: s["lfs"]["sha256"] for s in sibs if (s.get("lfs") or {}).get("sha256")})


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


def ram_files(files, patterns):
    """The files of a download that the recipe keeps in RAM (download.in_ram, glob patterns like include)."""
    if not patterns:
        return []
    return [(path, size) for path, size in files
            if any(fnmatch.fnmatch(path, p) or fnmatch.fnmatch(path.rsplit("/", 1)[-1], p) for p in patterns)]


def prepare_storage(d, files, status):
    """Check that the download fits, and point the files the recipe keeps in RAM at /dev/shm: the Downloader writes
    through the links, and the engine reads them in place.  Colab's /dev/shm is a tmpfs capped at half of RAM, which
    the agent (root) raises.  Returns the local paths of the files in RAM."""
    in_ram = ram_files(files, d.get("in_ram"))
    ram_need = sum(s for _, s in in_ram)
    disk_need = sum(s for _, s in files) - ram_need
    free = shutil.disk_usage("/content").free if os.path.isdir("/content") else None
    margin = d.get("disk_margin_gb", 8) * (1 << 30)
    if free is not None and disk_need > free - margin:
        raise AgentError(f"not enough disk: the model needs {fmt_bytes(disk_need)} on it, {fmt_bytes(free)} is free")
    if not in_ram:
        return []
    available = meminfo().get("MemAvailable", 0)
    reserve = d.get("ram_reserve_gb", 24) * (1 << 30)
    if ram_need > available - reserve:
        raise AgentError(f"not enough RAM: {fmt_bytes(ram_need)} of the model goes to RAM, "
                         f"{fmt_bytes(available)} is available")
    st = os.statvfs("/dev/shm")
    want = ram_need + (8 << 30)
    if st.f_blocks * st.f_frsize < want:
        r = subprocess.run(["mount", "-o", f"remount,size={want // 1024}k", "/dev/shm"], capture_output=True,
                           text=True)
        if r.returncode != 0:
            raise AgentError(f"could not enlarge /dev/shm: {(r.stdout + r.stderr).strip()}")
    links = ram_links(d, in_ram)
    status.log(f"{len(in_ram)} files ({fmt_bytes(ram_need)}) go to RAM, {fmt_bytes(disk_need)} to the disk")
    return links


def ram_links(d, in_ram, ram_dir=RAM_MODELS):
    """A link at each RAM file's place in the download folder, pointing into ram_dir."""
    os.makedirs(ram_dir, exist_ok=True)
    links = []
    for path, _ in in_ram:
        link = os.path.join(d["dest"], os.path.basename(path) if d.get("flatten") else path)
        target = os.path.join(ram_dir, os.path.basename(path))
        os.makedirs(os.path.dirname(link), exist_ok=True)
        if not (os.path.islink(link) and os.readlink(link) == target):
            if os.path.lexists(link):
                os.unlink(link)
            os.symlink(target, link)
        links.append(link)
    return links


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
    """Parallel HTTP range download of Hugging Face files into a folder, with progress for the status file.

    sha256s ({path: hex}) names files to check while they download: a thread per file reads each byte back as soon
    as everything before it has arrived (so it comes from the page cache, not the disk) and the file's SHA-256 is
    known moments after its last chunk.  sources ({path: (url, offset)}) makes a file the byte range of another
    one that starts at `offset` (Strata's MTP tensors inside the checkpoint's shards)."""

    def __init__(self, repo, revision, files, dest, token=None, connections=8, chunk_size=128 << 20,
                 flatten=False, status=None, opener=None, sha256s=None, sources=None):
        self.repo, self.revision, self.files, self.dest = repo, revision, files, dest
        self.token, self.connections, self.chunk_size, self.flatten = token, connections, chunk_size, flatten
        self.status = status
        self.opener = opener or urllib.request.urlopen
        self.sha256s, self.sources = sha256s or {}, sources or {}
        self.verified = {}                    # local path -> SHA-256, of the files in sha256s
        self.done_bytes = 0
        self.total_bytes = sum(size for _, size in files)
        self.lock = threading.Lock()
        self.cv = threading.Condition()       # the chunk queue, finished chunks and errors
        self.contiguous = {}                  # path -> bytes complete from its start
        self.ahead = {}                       # path -> {start: end + 1} of finished chunks after that
        self.errors = []

    def local_path(self, path):
        return os.path.join(self.dest, os.path.basename(path) if self.flatten else path)

    def _fetch(self, path, start, end, fd):
        """Write bytes start..end of `path` at their offsets; returns when the range is complete."""
        url, base = self.sources.get(path) or (hf_file_url(self.repo, self.revision, path), 0)
        pos, attempt = start, 0
        while pos <= end:
            headers = {**hf_headers(self.token), "Range": f"bytes={base + pos}-{base + end}"}
            req = urllib.request.Request(url, headers=headers)
            try:
                with self.opener(req, timeout=60) as r:
                    whole = r.status == 200 and base == 0 and pos == 0 and end + 1 >= self._size(path)
                    if r.status != 206 and not whole:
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

    def _fail(self, msg):
        with self.cv:
            self.errors.append(msg)
            self.cv.notify_all()

    def _finished(self, path, start, end):
        """Bytes start..end of `path` are written: move its contiguous mark past them and what they join."""
        with self.cv:
            ahead = self.ahead.setdefault(path, {})
            ahead[start] = end + 1
            upto = self.contiguous.get(path, 0)
            while upto in ahead:
                upto = ahead.pop(upto)
            self.contiguous[path] = upto
            self.cv.notify_all()

    def _hash(self, path, fd, size):
        """SHA-256 of `path`, read back right behind the download."""
        h, pos = hashlib.sha256(), 0
        try:
            while pos < size:
                with self.cv:
                    while self.contiguous.get(path, 0) <= pos and not self.errors:
                        self.cv.wait()
                    if self.errors:
                        return
                    upto = self.contiguous[path]
                while pos < upto:
                    block = os.pread(fd, min(16 << 20, upto - pos), pos)
                    if not block:
                        raise OSError(f"only {pos} of {size} bytes could be read back")
                    h.update(block)
                    pos += len(block)
        except OSError as e:
            self._fail(f"{path}: {e}")
            return
        if h.hexdigest() != self.sha256s[path]:
            self._fail(f"{path}: SHA-256 {h.hexdigest()} is not the repository's {self.sha256s[path]}")
            return
        with self.cv:
            self.verified[self.local_path(path)] = h.hexdigest()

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

        def worker():
            while True:
                with self.cv:
                    if not tasks or self.errors:
                        return
                    i, start, end = tasks.pop(0)
                path = self.files[i][0]
                try:
                    self._fetch(path, start, end, fds[path])
                except Exception as e:      # noqa: BLE001 - reported through the status file
                    self._fail(str(e))
                    return
                self._finished(path, start, end)

        threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, self.connections))]
        hashers = [threading.Thread(target=self._hash, args=(path, fds[path], size), daemon=True)
                   for path, size in self.files if path in self.sha256s]
        for t in threads + hashers:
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
        if self.status and any(t.is_alive() for t in hashers):
            self.status.update(message="checking the SHA-256 of the last chunks")
        for t in hashers:
            t.join()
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


def strata_options(job):
    """The recipe's Strata settings with the chosen GPU's overrides."""
    return {**job["strata"], **job.get("gpu_settings", {}).get("strata", {})}


def strata_setup_args(job):
    """The arguments of Strata's one-time setup (installs the model, does not start it)."""
    a = strata_options(job)
    args = ["setup.py", "--setup", "--yes", "--family", a["family"], "--model", a["model"],
            "--context", str(a.get("context", 32768)), "--vision", a.get("vision", "no"),
            "--data-dir", STRATA_DATA, "--host", "127.0.0.1", "--port", str(job["remote_port"]),
            "--no-start", "--no-browser", "--gguf-dir", job["download"]["dest"]]
    if job.get("api_key"):
        args += ["--api-key", job["api_key"]]
    if a.get("parallel"):
        args += ["--parallel", str(a["parallel"])]
    for key, flag in (("kv", "--kv"), ("kv_streaming", "--kv-streaming"), ("cuda", "--cuda")):
        if key in a:
            args += [flag, str(a[key])]
    if a.get("speed_projection"):
        args += ["--experimental-speed-projection", "on"]
    args += [str(x) for x in a.get("extra_args", [])]
    return args


def allow_speed_projection(setup_py, family):
    """Let Strata's setup load the experimental speed projection for `family` as well.  Setup offers it only for its
    own Qwen3.8-Flash-Next files and calls the others untested; the vector acts on the model's residual stream, which
    other quantizations of the same model (Unsloth's) share."""
    anchor = 'if family in ("qwen", "coder"):'
    with open(setup_py, encoding="utf-8") as f:
        src = f.read()
    if src.count(anchor) != 1:
        raise AgentError("setup.py: the speed projection's family check is not where this agent expects it")
    with open(setup_py, "w", encoding="utf-8") as f:
        f.write(src.replace(anchor, f'if family in ("qwen", "coder", {family!r}):'))


def speed_projection_off_by_default(config_path):
    """Keep the vector loaded but off unless a request asks for it ("experimental_speed_projection": true, which the
    Mac's gateway adds for a recipe's -uncensored name).  Setup keeps this "sampling" block when it runs again."""
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    if "--control-vector-scaled" not in cfg.get("args", []):
        raise AgentError(f"Strata's setup did not load the speed projection ({os.path.basename(config_path)})")
    cfg.setdefault("sampling", {})["experimental_speed_projection"] = False
    atomic_write_json(config_path, cfg)


def strata_run_config(root=STRATA_ROOT):
    """The run config setup wrote last (strata-<model>.json at the top of the checkout)."""
    names = [n for n in os.listdir(root) if n.startswith("strata-") and n.endswith(".json")]
    if not names:
        raise AgentError("Strata's setup wrote no run config")
    return max((os.path.join(root, n) for n in names), key=os.path.getmtime)


def configure_strata_run(config_path, job):
    """The gateway's model name and recipe-specific engine settings, after setup has found the actual GGUFs."""
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["model_name"] = job["served_model_name"]
    a = strata_options(job)
    args = cfg["args"]
    for key, flag in (("spec", "--spec"), ("ple_io", "--ple-io")):
        if key not in a:
            continue
        if flag in args:
            args[args.index(flag) + 1] = str(a[key])
        else:
            args += [flag, str(a[key])]
    cfg.setdefault("sampling", {}).update(a.get("sampling", {}))
    atomic_write_json(config_path, cfg)


def check_strata_package(folder, package, gpu):
    """Check the release package's version, layout and native GPU support before setup can use it."""
    with open(os.path.join(folder, "engine-component.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    with open(os.path.join(folder, "BUILD.json"), encoding="utf-8") as f:
        build = json.load(f)
    if (manifest.get("id") != "strata-engine" or manifest.get("platform") != "linux-x86_64"
            or manifest.get("backend") != "cuda" or manifest.get("entrypoint") != "strata"):
        raise AgentError("the Strata package is not a Linux x86-64 CUDA engine")
    if manifest.get("version") != package["version"] or build.get("version") != package["version"]:
        raise AgentError(f"the Strata package is not engine {package['version']}")
    variant = f"cuda{package['cuda']}"
    if manifest.get("variant") != variant:
        raise AgentError(f"the Strata package is not the {variant} build")
    arch = {"T4": "sm_75", "L4": "sm_89", "G4": "sm_120", "A100": "sm_80", "H100": "sm_90"}.get(gpu)
    if arch and arch not in manifest.get("archs", []):
        raise AgentError(f"the Strata package has no native code for {gpu} ({arch})")
    if not os.path.isfile(os.path.join(folder, "strata")):
        raise AgentError("the Strata package has no strata executable")
    return build


def install_strata_package(package, gpu, status, root=STRATA_ROOT, work=WORK):
    """Download the pinned release on the VM, hash it, and install its bundled CUDA libraries beside the engine."""
    target = os.path.join(root, "engine-cuda12" if package["cuda"] == 12 else "engine")
    mark = os.path.join(target, ".cloudllm-package.json")
    if os.path.exists(mark):
        with open(mark, encoding="utf-8") as f:
            installed = json.load(f)
        if installed.get("sha256") == package["sha256"]:
            check_strata_package(target, package, gpu)
            status.log(f"Strata engine {package['version']} already installed")
            return
    cache = os.path.join(work, "engine-downloads")
    name = os.path.basename(urllib.parse.urlparse(package["url"]).path)
    status.log(f"downloading official Strata engine {package['version']} (CUDA {package['cuda']})")
    paths = Downloader(None, None, [(name, package["size"])], cache, connections=4,
                       sha256s={name: package["sha256"]}, sources={name: (package["url"], 0)}).run()
    staging = target + ".partial"
    shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging, exist_ok=True)
    try:
        with tarfile.open(paths[0], "r:gz") as archive:
            archive.extractall(staging, filter="data")
        build = check_strata_package(staging, package, gpu)
        # setup.py recognizes this as a ready-made engine and uses it without rebuilding or following a newer feed.
        build["source"] = "prebuilt"
        atomic_write_json(os.path.join(staging, "BUILD.json"), build)
        os.chmod(os.path.join(staging, "strata"), 0o755)
        atomic_write_json(os.path.join(staging, ".cloudllm-package.json"), package)
        shutil.rmtree(target, ignore_errors=True)
        os.replace(staging, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        os.remove(paths[0])
    status.log(f"official Strata engine {package['version']} ready (SHA-256 verified, {gpu})")


def strata_requirement_lines(text):
    """requirements.txt's requirements as setup.py's pip step records them (.venv/.strata-pip.json)."""
    return [line for line in (raw.split("#", 1)[0].strip() for raw in text.splitlines()) if line]


def write_finish_marks(verified):
    """setup.py's finish marks for files whose SHA-256 the download checked: <file>.done holding "sha256 <hex>",
    which its verify_sha256 takes as the check already done."""
    for path, sha in verified.items():
        with open(f"{path}.done", "w", encoding="utf-8") as f:
            f.write(f"sha256 {sha}")


def mtp_prefill(inventory):
    """([(file, size)], {file: (url, offset)}) for Downloader: Strata's MTP tensors from the byte ranges that
    tools/mtp_fetch.py's inventory found in the checkpoint's shards, as the files its fetch keeps (<name>.bin)."""
    files, sources = [], {}
    for t in inventory["tensors"]:
        name = f"{t['name']}.bin"
        files.append((name, t["bytes"]))
        sources[name] = (inventory["repo"] + t["shard"], t["start"])
    return files, sources


# Threaded variants of two Strata tool steps; the agent writes them to files and runs them with Strata's venv from
# the Strata folder.  tools/mtp_fetch.py inventory:
MTP_INVENTORY_THREADED = '''"""tools/mtp_fetch.py inventory, the shard headers read on threads (Cloud LLM agent).

inventory() reads the safetensors header of every checkpoint shard that holds an MTP tensor, one after the other
(two requests each, 28 shards: ~50 s).  Here mtp_fetch.shard_header reads them all at once, and inventory() then
runs as Strata ships it, its shard_header answered from what was read.
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.getcwd(), "tools"))
import mtp_fetch  # noqa: E402

mtp_fetch.resolve_repo()
index = json.loads(mtp_fetch.get(mtp_fetch.REPO + "model.safetensors.index.json"))["weight_map"]
shards = sorted({shard for name, shard in index.items() if name.startswith("mtp.")})
with ThreadPoolExecutor(16) as pool:
    headers = dict(zip(shards, pool.map(mtp_fetch.shard_header, shards)))
mtp_fetch.shard_header = headers.__getitem__
mtp_fetch.inventory(sys.argv[sys.argv.index("--out") + 1])
'''

# tools/mtp_pack.py:
MTP_PACK_THREADED = '''"""Strata's tools/mtp_pack.py with its Q2_0 quantizer on threads (from the Cloud LLM agent).

mtp_pack.q2_0 quantizes every 64-value block on its own, so an expert's blocks are cut into row groups that threads
quantize at once (numpy lets go of the GIL while it computes) and joined in order: the same bytes as one call.  The
first expert of each tensor is compared with the serial quantizer's; a difference stops this with an error and the
agent runs tools/mtp_pack.py itself.  Everything else is mtp_pack.main() as Strata ships it.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.getcwd(), "tools"))
import numpy as np  # noqa: E402
import mtp_pack  # noqa: E402

ROWS = 4096
serial = mtp_pack.q2_0
pool = ThreadPoolExecutor(min(8, os.cpu_count() or 1))
checked = set()


def q2_0(w):
    x = w.reshape(-1, 64)
    out = np.concatenate(list(pool.map(serial, [x[i:i + ROWS] for i in range(0, len(x), ROWS)])))
    if w.shape not in checked:
        if out.tobytes() != serial(w).tobytes():
            sys.exit("the threaded Q2_0 quantizer does not match tools/mtp_pack.py's")
        checked.add(w.shape)
    return out


mtp_pack.QUANT["q2_0"] = (q2_0, *mtp_pack.QUANT["q2_0"][1:])
sys.argv[0] = mtp_pack.__file__
sys.exit(mtp_pack.main())
'''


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

    def wants_sha256(self):
        """Whether the engine's setup checks the model files' SHA-256 (the download then hashes them)."""
        return False

    def prepare(self):
        pass

    def install(self, files, verified=None):
        pass

    def launch(self):
        raise NotImplementedError

    def retry_launch(self):
        """After the server exited while loading: start it again with other settings and return True, or False."""
        return False

    def activity(self):
        return False, 0, None, {}


class StrataEngine(Engine):
    name = "strata"

    def __init__(self, job, status):
        super().__init__(job, status)
        self.mtp = None                      # the thread that builds the MTP draft layer during the download
        self.mtp_cancel = threading.Event()

    def wants_sha256(self):
        return True

    def prepare(self):
        s = strata_options(self.job)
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
            # setup.py's pip step installs the same list again unless its record says this venv has it
            with open(f"{STRATA_ROOT}/requirements.txt", encoding="utf-8") as f:
                reqs = strata_requirement_lines(f.read())
            with open(f"{STRATA_ROOT}/.venv/.strata-pip.json", "w", encoding="utf-8") as f:
                json.dump(sorted(set(reqs)), f, indent=0)
        if not os.path.exists(STRATA_MTP):
            self.mtp = threading.Thread(target=self.build_mtp, daemon=True)
            self.mtp.start()
        if s.get("engine_package"):
            install_strata_package(s["engine_package"], self.job["gpu"], self.status)
            return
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

    def build_mtp(self):
        """Strata's MTP draft layer, built while the model downloads; setup.py reuses an existing Strata-data/mtp.

        The steps are setup's own (tools/mtp_fetch.py, mtp_pack.py, mtp_rt.py, and mtp_fetch.py verify, whose record
        makes setup's corruption check instant) in a folder renamed to Strata-data/mtp only when all of them
        succeeded.  Three are faster: the inventory reads the shards' headers at once, the tensors are downloaded
        over several connections before mtp_fetch.py checks their SHA-256s, and the experts are quantized on several
        threads.  A failure leaves the layer to setup."""
        t0, tmp = now(), f"{STRATA_MTP}.partial"
        env = dict(os.environ, PYTHONUNBUFFERED="1", STRATA_GGUF_PY=f"{STRATA_ROOT}/third_party/llama.cpp/gguf-py")

        def tool(*args):
            if self.mtp_cancel.is_set():
                raise AgentError("setup went ahead without it")
            run_logged([f"{STRATA_ROOT}/.venv/bin/python", *args], self.status, cwd=STRATA_ROOT, env=env,
                       timeout=30 * 60, label="mtp", show=False)

        def threaded(name, source, script, args):
            """A step through its threaded variant (saved as WORK/name), or as Strata ships it if that fails."""
            with open(f"{WORK}/{name}", "w", encoding="utf-8") as f:
                f.write(source)
            try:
                tool(f"{WORK}/{name}", *args)
            except AgentError as e:
                self.status.log(f"[mtp] {name} failed ({e}): {' '.join(script)} instead")
                tool(*script, *args)

        try:
            shutil.rmtree(tmp, ignore_errors=True)
            tool("-c", "import setup; setup.get_llama_cpp()")     # gguf-py at Strata's llama.cpp commit
            threaded("mtp_inventory_threaded.py", MTP_INVENTORY_THREADED, ["tools/mtp_fetch.py", "inventory"],
                     ["--out", tmp])
            try:
                with open(f"{tmp}/mtp-inventory.json", encoding="utf-8") as f:
                    files, sources = mtp_prefill(json.load(f))
                Downloader(None, None, files, f"{tmp}/tensors", chunk_size=64 << 20, sources=sources).run()
            except Exception as e:           # noqa: BLE001 - mtp_fetch.py downloads them itself
                self.status.log(f"[mtp] the parallel download failed ({e}): mtp_fetch.py downloads the tensors")
                shutil.rmtree(f"{tmp}/tensors", ignore_errors=True)
            tool("tools/mtp_fetch.py", "fetch", "--out", tmp)
            threaded("mtp_pack_threaded.py", MTP_PACK_THREADED, ["tools/mtp_pack.py"],
                     ["--src", tmp, "--experts", "q2_0", "--out", f"{tmp}/mtp-q2_0.gguf"])
            tool("tools/mtp_rt.py", "--gguf", f"{tmp}/mtp-q2_0.gguf", "--out", f"{tmp}/rt")
            tool("tools/mtp_fetch.py", "verify", "--out", tmp)
            if self.mtp_cancel.is_set():
                raise AgentError("setup went ahead without it")
            os.rename(tmp, STRATA_MTP)
            self.status.log(f"MTP draft layer ready in {now() - t0:.0f} s")
        except Exception as e:               # noqa: BLE001 - setup builds the layer itself
            self.status.log(f"MTP draft layer not built ahead ({e}): setup builds it")
            shutil.rmtree(tmp, ignore_errors=True)

    def install(self, files, verified=None):
        write_finish_marks(verified or {})
        if self.mtp is not None and self.mtp.is_alive():
            self.status.log("waiting for the MTP draft layer")
            self.status.update(message="waiting for the MTP draft layer")
            self.mtp.join(20 * 60)
            if self.mtp.is_alive():
                self.mtp_cancel.set()
                self.status.log("the MTP draft layer takes too long: setup builds it")
        a = strata_options(self.job)
        if a.get("speed_projection") and a["family"] not in STRATA_SPEED_PROJECTION_FAMILIES:
            allow_speed_projection(f"{STRATA_ROOT}/setup.py", a["family"])
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        run_logged([f"{STRATA_ROOT}/.venv/bin/python", *strata_setup_args(self.job)], self.status,
                   cwd=STRATA_ROOT, env=env, timeout=90 * 60, label="setup")
        config = strata_run_config()
        configure_strata_run(config, self.job)
        if a.get("speed_projection"):
            speed_projection_off_by_default(config)
            self.status.log("experimental speed projection loaded, off unless a request turns it on")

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
        if hf_token(self.job):
            env["HF_TOKEN"] = hf_token(self.job)
        self.launch_process([f"{self.venv()}/bin/vllm", *vllm_serve_args(self.job, self.job["download"]["dest"])],
                            env=env)

    def activity(self):
        code, body = http_get(self.base() + "/metrics", timeout=5)
        m = parse_prometheus(body.decode(errors="replace"))
        busy, work = vllm_activity(m)
        metrics = {"generation_tokens_total": m.get("vllm:generation_tokens_total"),
                   "prompt_tokens_total": m.get("vllm:prompt_tokens_total")}
        return busy, work, None, metrics


GGUF_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
OUT_OF_MEMORY = re.compile(r"out of memory|cudaMalloc failed|failed to allocate|unable to allocate", re.I)


def build_llamacpp(cfg, status, root=LLAMA_ROOT, build=LLAMA_BUILD):
    """llama-server from the recipe's commit (static, for the recipe's CUDA architectures); about 3 minutes on a G4,
    while the model downloads.  The compiler's output goes to llama-build.log, its tail into the error."""
    shutil.rmtree(build, ignore_errors=True)
    os.makedirs(f"{build}/src")
    url = f"https://codeload.github.com/{cfg['source']}/tar.gz/{cfg['commit']}"
    status.log(f"building llama.cpp {cfg['commit'][:7]} from {cfg['source']}")
    log_path = f"{WORK}/llama-build.log"
    env = dict(os.environ, CUDACXX="/usr/local/cuda/bin/nvcc",
               PATH="/usr/local/cuda/bin:" + os.environ.get("PATH", ""))

    def step(cmd, timeout):
        with open(log_path, "ab") as log:
            log.write(f"$ {' '.join(cmd)}\n".encode())
            log.flush()
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=timeout)
        if r.returncode != 0:
            with open(log_path, "rb") as f:
                tail = f.read()[-1500:].decode(errors="replace")
            raise AgentError(f"llama.cpp build failed ({cmd[0]}): {tail}")

    step(["bash", "-o", "pipefail", "-c", f"curl -sSLf {url} | tar xz -C {build}/src --strip-components=1"], 600)
    step(["cmake", "-S", f"{build}/src", "-B", f"{build}/out", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON",
          f"-DCMAKE_CUDA_ARCHITECTURES={cfg.get('cuda_architectures', '120')}", "-DGGML_NATIVE=ON",
          "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF"], 600)
    step(["cmake", "--build", f"{build}/out", "-j", str(max(4, (os.cpu_count() or 8) - 4)),
          "--target", "llama-server"], 3600)
    os.makedirs(root, exist_ok=True)
    shutil.copy2(f"{build}/out/bin/llama-server", f"{root}/llama-server")
    shutil.rmtree(build, ignore_errors=True)


def gguf_tensor_sizes(path):
    """[(tensor name, bytes)] of one GGUF file from its header; a tensor's size is the gap to the next offset."""
    with open(path, "rb") as f:
        def u32():
            return struct.unpack("<I", f.read(4))[0]

        def u64():
            return struct.unpack("<Q", f.read(8))[0]

        def string():
            return f.read(u64()).decode("utf-8", "replace")

        def skip(t):
            if t == 8:
                string()
            elif t == 9:
                et, n = u32(), u64()
                if et == 8:
                    for _ in range(n):
                        string()
                else:
                    f.seek(GGUF_SCALAR_SIZES[et] * n, 1)
            else:
                f.seek(GGUF_SCALAR_SIZES[t], 1)

        if f.read(4) != b"GGUF":
            raise AgentError(f"{path} is not a GGUF file")
        u32()                                   # version
        n_tensors, n_kv = u64(), u64()
        alignment = 32
        for _ in range(n_kv):
            key, t = string(), u32()
            if key == "general.alignment" and t == 4:
                alignment = u32()
            else:
                skip(t)
        offsets = []
        for _ in range(n_tensors):
            name = string()
            f.seek(8 * u32(), 1)                # dimensions
            u32()                               # type
            offsets.append((u64(), name))
        data_start = (f.tell() + alignment - 1) // alignment * alignment
    end = os.path.getsize(path) - data_start
    offsets.sort()
    return [(name, (offsets[i + 1][0] if i + 1 < len(offsets) else end) - off)
            for i, (off, name) in enumerate(offsets)]


def plan_llamacpp_offload(tensors, gpu_budget, cpu_patterns=(), extra=0):
    """(-ot arguments, summary): which tensors llama.cpp keeps on the CPU.

    tensors are (name, bytes, in_ram).  The cpu_patterns tensors (DeepSeek's Engram table, read a few rows at a
    time) always stay on the CPU.  So do the routed experts of every layer with experts in a file in RAM: the CPU
    computes them where they lie, and the GPU gets what is read from the disk once at load.  When the rest is over
    gpu_budget, or `extra` asks for it after an out-of-memory load, whole layers' experts move to the CPU, last
    layer first."""
    def layer(name):
        m = re.match(r"blk\.(\d+)\.", name)
        return int(m.group(1)) if m else None

    def pinned(name):
        return any(re.search(p, name) for p in cpu_patterns)

    experts = [(n, s, r) for n, s, r in tensors if "_exps" in n and layer(n) is not None]
    cpu_layers = {layer(n) for n, _, r in experts if r}

    def gpu_bytes():
        return sum(s for n, s, _ in tensors if not pinned(n) and not ("_exps" in n and layer(n) in cpu_layers))

    movable = sorted({layer(n) for n, _, _ in experts} - cpu_layers, reverse=True)
    moved = []
    while movable and (gpu_bytes() > gpu_budget or len(moved) < extra):
        moved.append(movable.pop(0))
        cpu_layers.add(moved[-1])
    ot = [f"{p}=CPU" for p in cpu_patterns]
    if cpu_layers:
        ot.append(r"blk\.(" + "|".join(str(n) for n in sorted(cpu_layers)) + r")\.ffn_[a-z_]*_exps[a-z_.]*=CPU")
    summary = {"cpu_expert_layers": sorted(cpu_layers), "moved_layers": moved, "gpu_gb": round(gpu_bytes() / 1e9, 1),
               "cpu_experts_gb": round(sum(s for n, s, _ in experts if layer(n) in cpu_layers) / 1e9, 1)}
    return ot, summary


def llamacpp_server_args(job, model, offload):
    """llama-server's arguments: the first shard (it opens the others beside it), the recipe's own, the placement."""
    lc, gpu = job["llamacpp"], job.get("gpu_settings", {}).get("llamacpp", {})
    args = ["-m", model, "--host", "127.0.0.1", "--port", str(job["remote_port"]),
            "--alias", job["served_model_name"], "-ngl", "999", "--metrics"]
    args += [str(x) for x in lc.get("args", [])]
    args += [str(x) for x in gpu.get("args", [])]
    for o in offload:
        args += ["-ot", o]
    if job.get("api_key"):
        args += ["--api-key", job["api_key"]]
    return args


def llamacpp_activity(metrics):
    """(busy, work_counter) from llama-server's /metrics."""
    busy = metrics.get("llamacpp:requests_processing", 0) + metrics.get("llamacpp:requests_deferred", 0) > 0
    work = (metrics.get("llamacpp:prompt_tokens_total", 0) + metrics.get("llamacpp:prompt_tokens_cached_total", 0)
            + metrics.get("llamacpp:tokens_predicted_total", 0) + metrics.get("llamacpp:n_decode_total", 0))
    return busy, work


def gpu_free_bytes():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.split()
        return int(out[0]) << 20
    except (OSError, IndexError, ValueError, subprocess.TimeoutExpired):
        return None


class LlamaCppEngine(Engine):
    name = "llama.cpp"

    def __init__(self, job, status):
        super().__init__(job, status)
        self.model, self.tensors = None, []
        self.extra = 0                       # layers' experts moved to the CPU after out-of-memory loads

    def exe(self):
        return f"{LLAMA_ROOT}/llama-server"

    def wants_sha256(self):
        return True

    def prepare(self):
        if not os.path.exists(self.exe()):
            t0 = now()
            build_llamacpp(self.job["llamacpp"], self.status)
            self.status.log(f"llama-server built in {now() - t0:.0f} s")

    def install(self, files, verified=None):
        ggufs = sorted(p for p in files if p.endswith(".gguf"))
        if not ggufs:
            raise AgentError("the download has no GGUF file")
        self.model = next((p for p in ggufs if re.search(r"-00001-of-\d{5}\.gguf$", p)), ggufs[0])
        self.tensors = [(n, s, os.path.realpath(p).startswith(RAM_MODELS + "/"))
                        for p in ggufs for n, s in gguf_tensor_sizes(p)]

    def launch(self):
        lc = self.job["llamacpp"]
        free = gpu_free_bytes()
        budget = free - int(lc.get("gpu_reserve_gb", 10) * 1e9) if free else float("inf")
        offload, summary = plan_llamacpp_offload(self.tensors, budget, lc.get("cpu_tensors", []), self.extra)
        self.status.log(f"placement: {json.dumps(summary)}")
        self.launch_process([self.exe(), *llamacpp_server_args(self.job, self.model, offload)])

    def retry_launch(self):
        try:
            with open(SERVER_LOG, "rb") as f:
                f.seek(max(0, os.path.getsize(SERVER_LOG) - 8192))
                tail = f.read().decode(errors="replace")
        except OSError:
            return False
        if self.extra >= 4 or not OUT_OF_MEMORY.search(tail):
            return False
        self.extra += 2
        self.status.log(f"llama-server ran out of memory while loading: {self.extra} more layers' experts go to "
                        "the CPU")
        self.launch()
        return True

    def activity(self):
        code, body = http_get(self.base() + "/metrics", timeout=5, headers=self.auth())
        m = parse_prometheus(body.decode(errors="replace"))
        busy, work = llamacpp_activity(m)
        metrics = {"prompt_per_second": m.get("llamacpp:prompt_tokens_seconds"),
                   "predicted_per_second": m.get("llamacpp:predicted_tokens_seconds")}
        return busy, work, None, metrics


ENGINES = {"strata": StrataEngine, "vllm": VLLMEngine, "llamacpp": LlamaCppEngine}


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


def meminfo():
    """/proc/meminfo in bytes ({} where there is none, as on the Mac)."""
    mem = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                mem[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    return mem


def host_snapshot():
    mem = meminfo()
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
        if d.get("auth") and not hf_token(job):
            status.log("waiting for the Hugging Face token from the Mac")
            deadline = now() + d.get("token_wait_minutes", 10) * 60
            while not hf_token(job):
                if now() > deadline:
                    raise AgentError("the Hugging Face token did not arrive from the Mac")
                time.sleep(1)
        token = hf_token(job)
        listing, lfs = hf_list_files(d["repo"], d.get("revision", "main"), token)
        files = select_files(listing, d.get("files"), d.get("include"), d.get("exclude"))
        status.log(f"{len(files)} files, {fmt_bytes(sum(s for _, s in files))}")
        prepare_storage(d, files, status)
        sha256s = {p: lfs[p] for p, _ in files if p in lfs} if engine.wants_sha256() else {}
        dl = Downloader(d["repo"], d.get("revision", "main"), files, d["dest"], token=token,
                        connections=d.get("connections", 8), flatten=d.get("flatten", False), status=status,
                        sha256s=sha256s)
        paths = dl.run()
        checked = f", {len(dl.verified)} SHA-256-checked" if dl.verified else ""
        status.log(f"downloaded {len(paths)} files{checked}")
        prep_thread.join()
        if prep_error:
            raise prep_error[0]

        status.phase("installing", f"{engine.name} setup")
        engine.install(paths, dl.verified)

        status.phase("launching")
        engine.launch()
        status.phase("loading", "waiting for the server")
        deadline = now() + job.get("load_timeout_minutes", 30) * 60
        while not engine.healthy():
            if engine.proc is not None and engine.proc.poll() is not None:
                if engine.retry_launch():
                    deadline = now() + job.get("load_timeout_minutes", 30) * 60
                    continue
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
        # keep the VM a while so the app can read the logs, then release it (the app releases it sooner)
        grace = job.get("error_grace_minutes", 5) * 60
        t0 = now()
        while now() - t0 < grace and not os.path.exists(STOP_FLAG):
            time.sleep(5)
        monitor.stop.set()
        if job.get("release_vm_on_stop", True):
            release_vm(status, f"error: {msg}")


def hold_agent_lock(path=LOCK_PATH):
    """The lock that makes this the VM's only agent (kept for the life of the process), or None when another agent
    holds it: the app tries `colab exec` again when it sees no output, and the first agent may be running anyway."""
    f = open(path, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def main(job_path=JOB_PATH):
    os.makedirs(WORK, exist_ok=True)
    lock = hold_agent_lock()
    if lock is None:
        print("agent already running", flush=True)
        return
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)
    status = Status(job)
    status.log(f"agent started for {job.get('recipe_id')} ({job.get('engine')}) on {job.get('gpu')}")
    run_job(job, status)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".json") else JOB_PATH)
