"""Build Strata's CUDA engine on a Colab VM for several GPU generations and package it.

Runs inside the Colab kernel (colab exec -f). The kernel stays busy for the whole build, which keeps the
session alive. Two detached safety timers release the VM if the Mac never collects the result.

Usage (about 35 minutes on an L4: the engine 10, the image encoder 25):

    colab new -s strata-build --gpu L4
    colab exec -s strata-build -f tools/build_strata_engine.py --timeout 10800
    # then copy /content/out/*.zip and *.sha256 into engine-cache/ (over `colab ssh --proxy-mode`), and
    colab stop -s strata-build

Build on an L4 (Cascade Lake): the CPU code is compiled with -march=native, and a Cascade Lake build also runs
on the A100 (Cascade Lake) and G4 (Zen 5) VMs, while a Zen 5 build would not run on the Intel ones.
The bundled recipes download official Linux packages; this script is only for custom engine builds.
To build another Strata, change TAG, COMMIT and ENGINE_VERSION, and set a recipe's "engine_zip" to the output name
instead of "engine_package".
"""
import hashlib
import json
import os
import re
import subprocess
import time
import zipfile

TAG = "v0.2.9"
COMMIT = "c62d5e3a15b40ea51c96aae9e8d36928965f53ab"
ENGINE_VERSION = "0.1.55"
ROOT = "/content/Strata"
ARCHS = [80, 89, 90, 120]
CUDAFLAGS = "--threads 2"           # nvcc compiles two of the four archs of a file at once
VISION_START_LIMIT_MIN = 80         # skip the image encoder if the engine alone took this long
OUT_DIR = "/content/out"
T0 = time.time()


def say(msg):
    print(f"[progress {(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


def sh(cmd, timeout=1800):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"`{cmd}` failed ({r.returncode}): {(r.stdout + r.stderr)[-3000:]}")
    return r.stdout.strip()


def quiet(cmd, timeout=120):
    """Output of a check command; a failure or a hang becomes text instead of an exception."""
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"[timed out after {timeout}s]"


def mem_available_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1e6
    return -1.0


def release_vm_after(seconds, unless_file=None):
    """Detached timer that POSTs to the runtime service's /unassign (what google.colab.runtime.unassign does)."""
    check = f"os.path.exists({unless_file!r}) or " if unless_file else ""
    code = ("import os, time, urllib.request; time.sleep(%d); %s"
            "urllib.request.urlopen(urllib.request.Request('http://' + os.environ['TBE_RUNTIME_ADDR'] + '/unassign',"
            " data=b'', method='POST'), timeout=30)" % (seconds, check))
    subprocess.Popen(["python3", "-c", code], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


DRIVER = '''
import json, os, sys, time
sys.path.insert(0, "/content/Strata")
import setup

vision = sys.argv[1]
times = {}
_orig = setup.cmake_build

def timed(src, bdir, target, *a, **k):
    t = time.time()
    print(f"@@START {target}", flush=True)
    try:
        return _orig(src, bdir, target, *a, **k)
    finally:
        times[target] = round(time.time() - t, 1)
        print(f"@@END {target} {times[target]}", flush=True)

setup.cmake_build = timed
t = time.time()
llama = setup.get_llama_cpp()
times["llama_cpp_source"] = round(time.time() - t, 1)
gpu = {"arch": 89, "archs": %s, "name": "Colab L4 (build host)", "vram_gb": 22.0}
eng = setup.build_engine(gpu, vision, True, llama, 13)
json.dump(times, open(f"/content/strata-build-times-{vision}.json", "w"), indent=1)
print(f"@@DONE {eng}", flush=True)
''' % repr(ARCHS)


def run_driver(vision):
    log_path = f"/content/strata-build-{vision}.log"
    env = dict(os.environ, CUDAFLAGS=CUDAFLAGS, PYTHONUNBUFFERED="1")
    with open("/content/strata_build_driver.py", "w") as f:
        f.write(DRIVER)
    t_start = time.time()
    with open(log_path, "wb") as log:
        p = subprocess.Popen([f"{ROOT}/.venv/bin/python", "/content/strata_build_driver.py", vision],
                             cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
        seen, last, min_mem, target = set(), time.time(), 1e9, "configure"
        while p.poll() is None:
            time.sleep(20)
            min_mem = min(min_mem, mem_available_gb())
            with open(log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 65536))
                tail = f.read().decode(errors="replace")
            for m in re.finditer(r"@@(START|END) (\S+)(?: (\S+))?", tail):
                if m.group(0) in seen:
                    continue
                seen.add(m.group(0))
                if m.group(1) == "START":
                    target = m.group(2)
                    say(f"compiling {target} ...")
                else:
                    say(f"{m.group(2)} built in {float(m.group(3)) / 60:.1f} min")
            if time.time() - last > 600:
                last = time.time()
                prog = re.findall(r"\[(\d+)/(\d+)\]", tail)
                step = f"{prog[-1][0]}/{prog[-1][1]}" if prog else "configuring"
                say(f"{target}: ninja {step}, load {os.getloadavg()[0]:.1f}, lowest MemAvailable {min_mem:.1f} GB")
    if p.returncode != 0:
        with open(log_path, errors="replace") as f:
            say(f"BUILD FAILED (vision={vision}), last lines of the log:\n" + f.read()[-6000:])
        return None
    say(f"phase vision={vision} done in {(time.time() - t_start) / 60:.1f} min, lowest MemAvailable {min_mem:.1f} GB")
    with open(f"/content/strata-build-times-{vision}.json") as f:
        return json.load(f)


def inspect_engine():
    eng = f"{ROOT}/engine"
    info = {"files": {}, "build_json": json.load(open(f"{eng}/BUILD.json"))}
    for name in sorted(os.listdir(eng)):
        path = f"{eng}/{name}"
        if not os.path.isfile(path) or name.endswith(".json"):
            continue
        elf = quiet(f"cuobjdump --list-elf {path}")
        ptx = quiet(f"cuobjdump --list-ptx {path}")
        info["files"][name] = {"mb": round(os.path.getsize(path) / 1e6, 1),
                               "cubins": sorted(set(re.findall(r"sm_\d+", elf))),
                               "ptx": sorted(set(re.findall(r"compute_\d+|sm_\d+", ptx)))}
    info["version"] = quiet(f"{eng}/strata --version", 60)[:200]
    info["ldd_cuda"] = quiet(f"ldd {eng}/strata | grep -E 'cuda|cublas|not found'")
    return info


def package(name, manifest):
    os.makedirs(OUT_DIR, exist_ok=True)
    out = f"{OUT_DIR}/{name}"
    eng = f"{ROOT}/engine"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(os.listdir(eng)):
            if os.path.isfile(f"{eng}/{f}"):
                z.write(f"{eng}/{f}", f"engine/{f}")
        z.writestr("MANIFEST.json", json.dumps(manifest, indent=1))
    h = hashlib.sha256()
    with open(out, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    with open(out + ".sha256", "w") as f:
        f.write(f"{h.hexdigest()}  {name}\n")
    say(f"packaged {out} ({os.path.getsize(out) / 1e6:.0f} MB, sha256 {h.hexdigest()[:16]}...)")
    return {"file": name, "mb": round(os.path.getsize(out) / 1e6, 1), "sha256": h.hexdigest()}


release_vm_after(3 * 3600)          # absolute cap: never keep the VM longer than 3 hours
host = {"cpu": sh("lscpu | grep 'Model name' | sed 's/.*: *//'"), "vcpus": os.cpu_count(),
        "nvcc": sh("nvcc --version | grep release"), "gcc": sh("g++ --version | head -1"),
        "ram_gb": round(mem_available_gb(), 1), "cudaflags": CUDAFLAGS}
say(f"host {host}")

times, results, status = {}, {}, "ok"
base = {"strata_tag": TAG, "strata_commit": COMMIT, "archs": ARCHS, "host": host, "built_at_utc":
        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
try:
    if not os.path.isdir(ROOT):
        sh(f"git clone --quiet --depth 1 --branch {TAG} https://github.com/Niko1221/Strata.git {ROOT}")
    head = sh(f"git -C {ROOT} rev-parse HEAD")
    if head != COMMIT:
        raise RuntimeError(f"unexpected commit {head}")
    say(f"checkout {TAG} at {head[:7]}")
    t = time.time()
    sh(f"uv venv -q {ROOT}/.venv --python python3 && "
       f"uv pip install -q --python {ROOT}/.venv/bin/python -r {ROOT}/requirements.txt")
    say(f"venv ready in {time.time() - t:.0f} s")
    times["engine"] = run_driver("none")
    if times["engine"] is None:
        status = "engine build failed"
    else:
        info = inspect_engine()
        results["engine_only"] = package(f"strata-engine-{ENGINE_VERSION}-{COMMIT[:7]}-cuda13.0-sm80-89-90-120.zip",
                                         {**base, "vision": "none", "times_s": times, "engine": info})
        say(f"engine check: {json.dumps({k: v['cubins'] for k, v in info['files'].items()})} "
            f"version={info['version']!r}")
        if (time.time() - T0) / 60 < VISION_START_LIMIT_MIN:
            times["vision"] = run_driver("gpu")
            if times["vision"] is None:
                status = "vision build failed (the engine-only zip is fine)"
            else:
                info = inspect_engine()
                results["with_vision"] = package(
                    f"strata-engine-vision-{ENGINE_VERSION}-{COMMIT[:7]}-cuda13.0-sm80-89-90-120.zip",
                    {**base, "vision": "gpu", "times_s": times, "engine": info})
                say(f"engine+vision check: {json.dumps({k: v['cubins'] for k, v in info['files'].items()})}")
        else:
            status = "image encoder skipped: the engine alone took too long"
except Exception as e:
    status = f"error: {e!r}"[:2000]
finally:
    release_vm_after(45 * 60, unless_file="/content/KEEP_VM")   # the Mac collects the zips well before this
    print("@@SUMMARY " + json.dumps({"status": status, "total_min": round((time.time() - T0) / 60, 1),
                                     "times_s": times, "results": results}), flush=True)
