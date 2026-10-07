"""Pod-side task agent of the generic Phase R pod path (stdlib only; shipped gzip+base64 in the
pod's dockerStartCmd). A fork of FRP-v4's ``pods/task_agent.py`` without the training-only steps.

Runs on a CPU pod with the private network volume mounted (``/runpod-volume``), reached only
through RunPod's HTTPS proxy with header ``X-Fanout-Token`` (the pod env holds only its
sha256). It prepares the pod so that the study code runs **unchanged in its Mac paths** (the
study's ``podenv.py`` contract) and then runs the plan's fixed task list. It never receives
free-form commands: the plan (env ``POD_PHASER_PLAN_JSON``) is validated here and on the Mac
with the same allow-list (:data:`STUDIES`: per study, the only modules and subcommands a task
may run, and the study's env prefix).

Setup (background thread, fail closed, state in ``/health``):

a. ``<root>/commits/<commit>/repo.tar.gz`` must hash to the plan's archive sha256; it is
   extracted to ``/r/repo`` (tar filter "data"), ``/r/tree_manifest.json`` lists every regular
   member's sha256, then the tree is made read-only;
b. ``<root>/runtime/<rid>/READY.json`` must exist; the runtime evenv's site-packages is copied to
   the container disk (``<work>/runtime-local/site-packages``: parallel reads, mode / mtime kept,
   every file re-hashed locally against the bytes read, free-disk check, read-only; FRP-v4 live
   failure #4: imports from the network volume took ~40 s per process) and the study's Mac venv
   path becomes a pod-local venv *wrapper* of that runtime (``build_venv_wrapper``). torch / numpy
   versions are probed and must match READY.json. (No TensorBoard overlay and no supervise probe:
   Phase R and the identity check never import the training stack.)
c. ``<root>/ckpt/<sha>.pth`` -> ``saved_snakes/<name>`` copies (the plan's ``checkpoints``),
   re-hashed; and the plan's ``artifact_checkpoints`` (trained marks) copied create-only to their
   study-tree paths ``<study>/<dest>`` (an identical existing file is fine), re-hashed;
d. the study's Mac artifacts path becomes a symlink to ``<root>/pod-phaser/<study>/artifacts``
   (the volume), so outputs land at the Mac's absolute paths and pull back 1:1;
e. governance JSON files arrive by ``PUT /in/gov/<sha256>`` (declared shas only, bytes must hash
   to it, written create-only under the study's artifact root; an identical existing file counts);
f. pod-local slots ``/r/slots`` (pool = vCPU // 2) and the stop flag ``/r/STOP``.

Tasks start when setup and every governance file are in place, their ``after`` tasks exited 0
and the agent-accounted free slots cover them. Each runs ``<MAC_VENV>/bin/python <argv>`` in
``/r/repo`` with a minimal clean env (no ``FANOUT_TOKEN*``, no ``RUNPOD_*``), logs to
``<study>/pods/<pod>/<task>.log`` (create-only) and ``status.json`` (rewritten atomically).

Deadlines: the study code guard-stops itself after the soft deadline or when ``/r/STOP`` exists;
at the hard deadline running task process groups are killed and nothing starts. Before the stop
flag is raised and before a deadline kill the agent writes ``<study>/pods/<pod>/GUARD_STOP.json``
(create-only: reason, epoch, running task ids). Pod-side money backstops, independent of the Mac:
the pod deletes itself (pod-scoped ``RUNPOD_POD_ID`` / ``RUNPOD_API_KEY``) ALWAYS at the
self-delete epoch, ``done_grace_seconds`` after every task finished (unless the runner sent
``POST /hold``), and when no task runs and no authenticated request came for 45 min. Deletion with
the pod-scoped key is UNVERIFIED live: the Mac runner's delete, its detached watchdog and the
account ledger's horizon remain the backstops (the runner deletes at once a pod whose /health says
it cannot self-delete).

GET  /health                 setup, governance, slots, tasks, deadlines, cpu model
GET  /log/<task id>          tail of a task log
GET  /index?rel=<subtree>    [{"path", "sha256", "bytes"}] under <study artifacts>/<subtree>
GET  /tar?rel=<subtree>      tar.gz of the same regular files (symlinks never followed)
PUT  /in/gov/<sha256>        a declared governance file
POST /stop {"reason"}        raise the stop flag (tasks guard-stop cooperatively)
POST /hold {"seconds"}       postpone the done-grace self-delete (the runner is pulling)

With an empty task list the agent is a "fetch" pod that only serves ``/index`` and ``/tar``.
"""

import hashlib
import hmac
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import tarfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

AGENT = "pod-phaser-task-agent/v1"
PLAN_SCHEMA = "pod-phaser-plan/v1"
# Per study: the modules a task may run (``-m <module> <subcommand> ...``: only these
# subcommands), the study's podenv env prefix and its lanes. The Mac side's profile must match
# (a test pins it). Adding a study (e.g. FRP-v5-S) = one row here + one profile.
STUDIES = {
    "frp-v5h-20261008": {
        "entries": {
            "research.frp_v5h_20261008.evaluate": ("run",),
            "research.pod_phaser.identity": ("unit",),
        },
        "env_prefix": "FRP_V5H_",
        "lanes": ("V5H",),
    },
    "frp-v5s2-20261009": {  # S2 addendum P1
        "entries": {
            "research.frp_v5s2_20261009.evaluate": ("run",),
            "research.pod_phaser.identity": ("unit",),
        },
        "env_prefix": "FRP_V5S2_",
        "lanes": ("V5S2",),
    },
}
VOLUME_STUDIES = "pod-phaser"  # <root>/pod-phaser/<study id>/artifacts
# The Mac paths the agent mirrors (the studies' podenv.py; a Mac-side test pins the equality).
MAC_ARTIFACTS = "/Users/josenunez/Projects/ml/snake-dqn-artifacts"
MAC_MAIN_CHECKOUT = "/Users/josenunez/Projects/ml/snake-dqn"
MAC_CKPT_DIR = MAC_MAIN_CHECKOUT + "/saved_snakes"
MAC_VENV = MAC_MAIN_CHECKOUT + "/venv"
NUMERICS_ENV = {"MKL_CBWR": "COMPATIBLE", "ATEN_CPU_CAPABILITY": "avx2", "PYTHONHASHSEED": "0"}
THREADS = "2"
PLATFORMS = ("runpod-pod",)  # pods only (no serverless fallback)
DONE_GRACE_DEFAULT = 900.0
GOV_WAIT_SECONDS = 1800.0
GO_WAIT_SECONDS = 1800.0  # P1 E3: a plan with await_go starts no task before the runner's /go
HOLD_MAX_SECONDS = 7200.0
CONTACT_IDLE_SECONDS = 2700.0  # no authenticated request for 45 min and nothing running
GUARD_MARKER = "GUARD_STOP.json"
MAX_TASKS, MAX_ARGS, MAX_ARG_LEN = 64, 64, 512
MAX_ARTIFACT_CKPTS = 64

COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
RID_RE = re.compile(r"^[0-9a-f]{16}$")
ARG_RE = re.compile(r"^[A-Za-z0-9_.,:@/=+-]+$")
TASK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
POD_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$")
CKPT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\.pth$")
REL_SEG_RE = re.compile(r"^[A-Za-z0-9_.@+=,-]{1,128}$")
SECRET_MARKERS = ("TOKEN", "RUNPOD", "SECRET", "PASSWORD", "API_KEY", "AWS_")
PROBE_CODE = (
    "import json,sys,numpy,torch;print(json.dumps({'torch':torch.__version__,"
    "'numpy':numpy.__version__,'python':sys.version.split()[0],'prefix':sys.prefix,"
    "'files':{'numpy':numpy.__file__,'torch':torch.__file__}}))"
)
# P1 E4: a fixed host-speed probe at setup (2 torch threads: a small MLP forward loop, plus a
# pure-Python loop); its wall seconds go to /health so the runner can refuse a slow host before
# its /go. It never touches the study's code, worlds or outputs.
SPEED_PROBE_CODE = (
    "import json,time,torch\n"
    "torch.set_num_threads(2);torch.manual_seed(0)\n"
    "m=torch.nn.Sequential(torch.nn.Linear(61,256),torch.nn.ReLU(),torch.nn.Linear(256,256),"
    "torch.nn.ReLU(),torch.nn.Linear(256,9));x=torch.randn(64,61)\n"
    "with torch.no_grad():\n"
    "    [m(x) for _ in range(50)];t=time.perf_counter();[m(x) for _ in range(40000)]\n"
    "    a=time.perf_counter()-t\n"
    "t=time.perf_counter();s=0\n"
    "for i in range(40000000): s+=(i*7)%13\n"
    "b=time.perf_counter()-t\n"
    "print(json.dumps({'torch_seconds':a,'python_seconds':b,'seconds':a+b}))"
)
# One budget for every setup subprocess (the runtime probe), so setup ends before the runner's
# setup deadline (900 s after the first /health) declares the pod not setup-ready.
SETUP_BUDGET = 840
# b: the shared runtime's site-packages is copied to the container disk and every process
# imports from that copy (FRP-v4 live failure #4, 2026-10-07).
LOCAL_RUNTIME = "runtime-local"
RUNTIME_COPY_WORKERS = 16  # parallel reads hide the volume's per-file latency
RUNTIME_COPY_HEADROOM = 1 << 30  # free container disk left after the copy
WRAPPER_PTH = "pod_phaser_runtime.pth"
WRAPPER_MARKER = ".pod-phaser-venv-wrapper"
PYTHON_NAME_RE = re.compile(r"^python(3(\.[0-9]+)?)?$")
FINAL = ("ok", "failed", "timeout", "killed-deadline", "skipped")  # + "not-started-*"


class PlanError(ValueError):
    """The plan (or one task's argv) is outside the allow-list."""


# ---------------------------------------------------------------- validation (both sides)


# Largest governance upload accepted (the training-exclusion list is ~9.3 MB).
GOV_MAX_BYTES = 64 << 20


def volume_used_bytes(root, budget_s=300.0, clock=time.monotonic):
    """Bytes of every regular file under ``root`` (no symlinks followed), or None if the walk
    errs or exceeds ``budget_s`` (S2 P1 E3 rev: a network volume's statfs shows the backing
    store, not its quota, so free space = quota - this)."""
    end = clock() + float(budget_s)
    total = 0

    def raise_it(exc):  # an unlistable directory must not be skipped silently (fail closed)
        raise exc

    try:
        for dirpath, _dirs, files in os.walk(str(root), onerror=raise_it, followlinks=False):
            if clock() > end:
                return None
            for name in files:
                if clock() > end:
                    return None
                try:
                    st = os.lstat(os.path.join(dirpath, name))
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(st.st_mode):
                    total += st.st_size
    except OSError:
        return None
    return total


def volume_free_bytes(root):
    """Free bytes of the filesystem holding ``root`` (None if unreadable)."""
    try:
        return int(shutil.disk_usage(str(root)).free)
    except OSError:
        return None


def study_row(study_id):
    row = STUDIES.get(str(study_id))
    if row is None:
        raise PlanError(f"unknown study {study_id!r}")
    return row


def validate_argv(argv, study_id):
    """``["-m", <module>, <subcommand>, args...]`` with ``<module>`` / ``<subcommand>`` one of the
    study's allowed entries (:data:`STUDIES`) and every arg matching ARG_RE."""
    entries = study_row(study_id)["entries"]
    if not isinstance(argv, list) or not 3 <= len(argv) <= MAX_ARGS:
        raise PlanError("argv must be a list of 3..64 strings")
    if any(not isinstance(a, str) for a in argv):
        raise PlanError("argv items must be strings")
    if argv[0] != "-m" or argv[1] not in entries:
        raise PlanError(f"argv must start with -m <one of {sorted(entries)}>: {argv[:2]}")
    if argv[2] not in entries[argv[1]]:
        raise PlanError(f"{argv[1]}: subcommand {argv[2]!r} not allowed ({entries[argv[1]]})")
    for arg in argv[2:]:
        if len(arg) > MAX_ARG_LEN or not ARG_RE.match(arg):
            raise PlanError(f"argument not allowed: {arg[:80]!r}")
    return list(argv)


def validate_rel(rel, allow_empty=True):
    """A relative path below the study's artifact root: safe segments, no '.' / '..'."""
    rel = str(rel or "")
    if rel.startswith("/"):
        raise PlanError(f"absolute path {rel!r}")
    rel = rel.rstrip("/")
    if not rel:
        if allow_empty:
            return ""
        raise PlanError("empty path")
    if "\\" in rel or "//" in rel:
        raise PlanError(f"bad path {rel!r}")
    for seg in rel.split("/"):
        if seg in (".", "..") or not REL_SEG_RE.match(seg):
            raise PlanError(f"bad path segment {seg!r} in {rel!r}")
    return rel


def _num(plan, key, lo=0.0):
    value = plan.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < lo:
        raise PlanError(f"plan {key} must be a number >= {lo}")
    return float(value)


def validate_plan(plan):
    """The whole pod plan (raises PlanError); returns a normalised copy."""
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA:
        raise PlanError("unknown plan schema")
    study = study_row(plan.get("study_id"))
    if not COMMIT_RE.match(str(plan.get("commit"))):
        raise PlanError("commit must be 40-hex")
    if not SHA_RE.match(str(plan.get("archive_sha256"))):
        raise PlanError("archive_sha256 must be 64-hex")
    if not RID_RE.match(str(plan.get("runtime_id"))):
        raise PlanError("runtime_id must be 16-hex")
    if plan.get("lane") not in study["lanes"]:
        raise PlanError(f"lane must be one of {study['lanes']}")
    if plan.get("platform", "runpod-pod") not in PLATFORMS:
        raise PlanError("bad platform")
    if not POD_NAME_RE.match(str(plan.get("pod_name"))):
        raise PlanError("bad pod name")
    vcpu = plan.get("vcpu")
    if isinstance(vcpu, bool) or not isinstance(vcpu, int) or not 2 <= vcpu <= 512:
        raise PlanError("vcpu must be an int in 2..512")
    hard = _num(plan, "hard_deadline_epoch", 1.0)
    soft = _num(plan, "soft_deadline_epoch", 1.0)
    if soft > hard:
        raise PlanError("soft deadline after the hard deadline")
    _num(plan, "self_delete_epoch", 0.0)
    if plan.get("done_grace_seconds") is not None:
        _num(plan, "done_grace_seconds", 60.0)
    if not isinstance(plan.get("await_go", False), bool):
        raise PlanError("await_go must be a bool")
    ckpts, names = [], set()
    for row in plan.get("checkpoints") or []:
        name, sha = str(row.get("name")), str(row.get("sha256"))
        if not CKPT_NAME_RE.match(name) or not SHA_RE.match(sha) or name in names:
            raise PlanError(f"bad checkpoint row {row!r}")
        names.add(name)
        ckpts.append({"name": name, "sha256": sha})
    arts, art_dests = [], set()
    raw_arts = plan.get("artifact_checkpoints") or []
    if not isinstance(raw_arts, list) or len(raw_arts) > MAX_ARTIFACT_CKPTS:
        raise PlanError(f"artifact_checkpoints must be a list of <= {MAX_ARTIFACT_CKPTS} rows")
    for row in raw_arts:
        sha, dest = str(row.get("sha256")), validate_rel(row.get("dest"), allow_empty=False)
        if not SHA_RE.match(sha) or not dest.endswith(".pth") or dest in art_dests:
            raise PlanError(f"bad artifact checkpoint row {row!r}")
        art_dests.add(dest)
        arts.append({"sha256": sha, "dest": dest})
    gov, dests, shas = [], set(), set()
    for row in plan.get("governance") or []:
        sha, dest = str(row.get("sha256")), validate_rel(row.get("dest"), allow_empty=False)
        if not SHA_RE.match(sha) or not dest.endswith(".json") or dest in dests or sha in shas:
            raise PlanError(f"bad governance row {row!r}")
        dests.add(dest)
        shas.add(sha)
        gov.append({"sha256": sha, "dest": dest})
    discard = [validate_rel(d, allow_empty=False) for d in plan.get("discard_after_finish") or []]
    if any(d not in dests for d in discard):
        raise PlanError("discard_after_finish must name declared governance destinations")
    tasks, ids = [], []
    raw_tasks = plan.get("tasks") or []
    if not isinstance(raw_tasks, list) or len(raw_tasks) > MAX_TASKS:
        raise PlanError("tasks must be a list of <= 64 tasks")
    pool = vcpu // 2
    for t in raw_tasks:
        tid = str(t.get("id"))
        if not TASK_ID_RE.match(tid) or tid in ids:
            raise PlanError(f"bad or duplicate task id {tid!r}")
        slots = t.get("slots")
        if isinstance(slots, bool) or not isinstance(slots, int) or not 1 <= slots <= pool:
            raise PlanError(f"task {tid}: slots must be 1..{pool}")
        after = list(t.get("after") or [])
        if any(a not in ids for a in after):
            raise PlanError(f"task {tid}: 'after' must name earlier tasks")
        timeout = t.get("timeout_seconds")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise PlanError(f"task {tid}: timeout_seconds must be > 0")
        row = {
            "id": tid,
            "argv": validate_argv(t.get("argv"), plan.get("study_id")),
            "slots": slots,
            "after": after,
            "timeout_seconds": float(timeout),
        }
        if t.get("output"):
            row["output"] = validate_rel(t["output"], allow_empty=False)
        tasks.append(row)
        ids.append(tid)
    out = dict(plan)
    out.update(
        checkpoints=ckpts,
        artifact_checkpoints=arts,
        discard_after_finish=discard,
        governance=gov,
        tasks=tasks,
        platform=plan.get("platform", "runpod-pod"),
        hard_deadline_epoch=hard,
        soft_deadline_epoch=soft,
        done_grace_seconds=float(plan.get("done_grace_seconds") or DONE_GRACE_DEFAULT),
        await_go=bool(plan.get("await_go", False)),
    )
    return out


def plan_digest(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- helpers


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def write_json_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    os.replace(tmp, path)


def create_only(path, data):
    """Write ``data`` to ``path`` unless it exists: 'written' | 'identical' | 'conflict'."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        if (
            path.is_file()
            and not path.is_symlink()
            and sha_file(path) == hashlib.sha256(data).hexdigest()
        ):
            return "identical"
        return "conflict"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.part")
    tmp.write_bytes(data)
    try:
        os.link(tmp, path)  # fails if the path appeared meanwhile: create-only
    except FileExistsError:
        return "conflict"
    finally:
        tmp.unlink()
    return "written"


def ensure_symlink(link, target):
    """``link`` -> ``target`` (parents created); an existing different entry fails closed."""
    link, target = Path(link), Path(target)
    if link.is_symlink():
        if os.readlink(link) == str(target):
            return "exists"
        raise RuntimeError(f"{link} is a symlink to {os.readlink(link)}, not {target}")
    if link.exists():
        raise RuntimeError(f"{link} exists and is not the expected symlink")
    link.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(str(target), str(link))
    return "created"


def runtime_site_packages(evenv):
    """The one ``lib/python3.*/site-packages`` of a runtime venv (fail closed otherwise)."""
    found = sorted(Path(evenv).glob("lib/python3*/site-packages"))
    if len(found) != 1 or not found[0].is_dir():
        raise RuntimeError(f"runtime venv {evenv}: expected one site-packages, found {found}")
    return found[0]


def _copy_hashed(src, dst, deadline):
    """Copy one regular file (sha256 of the bytes read; mode and mtime kept so the runtime's
    ``__pycache__`` stays valid for its sources); the copy is left read-only."""
    if deadline is not None and time.monotonic() > deadline:
        raise RuntimeError("setup budget exhausted while copying the runtime")
    st = os.lstat(src)
    h = hashlib.sha256()
    with open(src, "rb") as fi, open(dst, "xb") as fo:
        for block in iter(lambda: fi.read(1 << 20), b""):
            h.update(block)
            fo.write(block)
    os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))
    os.chmod(dst, stat.S_IMODE(st.st_mode) & ~0o222)
    return h.hexdigest()


def localize_runtime(src_sp, dest, deadline=None, workers=RUNTIME_COPY_WORKERS):
    """b0: copy the shared runtime site-packages ``src_sp`` (only read) to ``dest`` on the
    container disk, fail closed: regular files and directories only, plus relative symlinks that
    stay inside the tree; enough free disk; every copied file re-hashed from the local disk must
    equal the bytes read from the volume. ``tree_sha256`` uses ``tree_sha256``'s file rows (and
    ``rel -> target`` rows for symlinks), so it equals ``tree_sha256(src_sp)`` without them."""
    t0 = time.monotonic()
    src_sp, dest = Path(src_sp), Path(dest)
    real_src = os.path.realpath(src_sp)
    dirs, files, links, total = [], [], {}, 0
    for dirpath, dirnames, filenames in os.walk(src_sp):
        rel_dir = Path(dirpath).relative_to(src_sp)
        dirs.append(rel_dir)
        for name in list(dirnames) + list(filenames):
            p = Path(dirpath) / name
            st = os.lstat(p)
            rel = (rel_dir / name).as_posix()
            if stat.S_ISLNK(st.st_mode):
                target = os.readlink(p)
                resolved = os.path.realpath(p)
                if os.path.isabs(target) or not resolved.startswith(real_src + os.sep):
                    raise RuntimeError(f"runtime symlink {rel} -> {target} leaves the runtime")
                links[rel] = target
                if name in dirnames:
                    dirnames.remove(name)  # never descended into (os.walk does not follow)
            elif stat.S_ISREG(st.st_mode):
                files.append(rel)
                total += st.st_size
            elif not stat.S_ISDIR(st.st_mode):
                raise RuntimeError(f"runtime entry {rel} is not a file, directory or symlink")
    if dest.is_symlink():  # never followed (make_writable would chmod its target)
        dest.unlink()
    elif dest.exists():
        make_writable(dest)
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    free = shutil.disk_usage(dest).free
    if free < total + RUNTIME_COPY_HEADROOM:
        raise RuntimeError(f"container disk: {free} bytes free < runtime {total} + headroom")
    for rel_dir in sorted(dirs):
        (dest / rel_dir).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        read = dict(
            zip(files, pool.map(lambda r: _copy_hashed(src_sp / r, dest / r, deadline), files))
        )
        local = dict(zip(files, pool.map(lambda r: sha_file(dest / r), files)))
    if local != read:
        bad = sorted(r for r in files if local.get(r) != read.get(r))[:5]
        raise RuntimeError(f"runtime copy differs from the bytes read: {bad}")
    for rel, target in links.items():
        os.symlink(target, dest / rel)
    got = sorted(
        (Path(dp) / n).relative_to(dest).as_posix()
        for dp, dn, fn in os.walk(dest)
        for n in fn + [d for d in dn if (Path(dp) / d).is_symlink()]
    )
    if got != sorted(files + list(links)):
        raise RuntimeError("runtime copy: the local tree has other entries than the source")
    for dirpath, _dn, _fn in os.walk(dest, topdown=False):
        os.chmod(dirpath, 0o555)
    h = hashlib.sha256()
    rows = [(r, read[r]) for r in files] + [(r, f"-> {t}") for r, t in links.items()]
    for rel, digest in sorted(rows, key=lambda row: Path(row[0])):  # tree_sha256 order
        h.update(f"{rel}\0{digest}\n".encode())
    return {
        "status": "ok",
        "source": str(src_sp),
        "dir": str(dest),
        "files": len(files),
        "symlinks": len(links),
        "bytes": total,
        "tree_sha256": h.hexdigest(),
        "workers": int(workers),
        "seconds": round(time.monotonic() - t0, 3),
    }


def wrapper_pth_text(runtime_sp):
    """The wrapper's ``.pth``: the runtime site-packages (``site.addsitedir``, so its own
    ``.pth`` files are processed exactly as in the runtime venv)."""
    return f"import site; site.addsitedir({str(runtime_sp)!r})\n"


def build_venv_wrapper(wrapper, evenv, site_packages=None):
    """A pod-local venv at ``wrapper`` that runs the runtime ``evenv``'s base interpreter with
    the runtime's packages on ``sys.path`` (regardless of PYTHONPATH). ``site_packages`` (the
    container-disk copy) replaces the evenv's own on that path.

    Layout: ``pyvenv.cfg`` = the evenv's bytes (same ``home`` / version / no system site),
    ``bin/python*`` = symlinks to the evenv's resolved base interpreter (Python finds
    ``pyvenv.cfg`` from the unresolved ``bin/`` path, so ``sys.prefix`` is the wrapper),
    ``lib/<pyver>/site-packages/`` = only ``WRAPPER_PTH``. Rebuilt from scratch each call; an
    existing entry that is not a wrapper this function built is refused (a symlink -- the
    pre-2026-10-07 layout -- is only unlinked, never followed). ``evenv`` is only read."""
    wrapper, evenv = Path(wrapper), Path(evenv)
    cfg = evenv / "pyvenv.cfg"
    if not cfg.is_file():
        raise RuntimeError(f"runtime venv {evenv} has no pyvenv.cfg")
    sp = runtime_site_packages(evenv)
    names = sorted(p.name for p in (evenv / "bin").iterdir() if PYTHON_NAME_RE.match(p.name))
    if "python" not in names:
        raise RuntimeError(f"runtime venv {evenv} has no bin/python")
    if wrapper.is_symlink():
        wrapper.unlink()
    elif wrapper.exists():
        if not (wrapper / WRAPPER_MARKER).is_file():
            raise RuntimeError(f"{wrapper} exists and is not a pod-phaser venv wrapper")
        make_writable(wrapper)
        shutil.rmtree(wrapper)
    own_sp = wrapper / "lib" / sp.parent.name / "site-packages"
    own_sp.mkdir(parents=True)
    (wrapper / WRAPPER_MARKER).write_text(f"{evenv}\n")  # first: a partial build is rebuildable
    (wrapper / "bin").mkdir()
    (wrapper / "pyvenv.cfg").write_bytes(cfg.read_bytes())
    for name in names:
        os.symlink(os.path.realpath(evenv / "bin" / name), wrapper / "bin" / name)
    used_sp = Path(site_packages) if site_packages is not None else sp
    pth = wrapper_pth_text(used_sp)
    (own_sp / WRAPPER_PTH).write_text(pth)
    make_readonly(wrapper)
    return {
        "dir": str(wrapper),
        "runtime_venv": str(evenv),
        "runtime_site_packages": str(used_sp),
        "runtime_site_packages_source": str(sp),
        "pth": pth,
        "pth_sha256": hashlib.sha256(pth.encode()).hexdigest(),
        "interpreters": names,
    }


def under(path, root):
    """``path`` resolves inside ``root`` (both resolved)."""
    return os.path.realpath(str(path)).startswith(os.path.realpath(str(root)) + os.sep)


def make_readonly(root):
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        for name in filenames:
            p = os.path.join(dirpath, name)
            if not os.path.islink(p):
                os.chmod(p, 0o444)
        os.chmod(dirpath, 0o555)


def make_writable(root):
    for dirpath, dirnames, filenames in os.walk(root):
        os.chmod(dirpath, 0o755)
        for name in filenames:
            p = os.path.join(dirpath, name)
            if not os.path.islink(p):
                os.chmod(p, 0o644)


def self_delete_with_pod_credentials(log):
    """The pod removes itself with the pod-scoped credentials RunPod injects (if any)."""
    import urllib.request

    pod, key = os.environ.get("RUNPOD_POD_ID"), os.environ.get("RUNPOD_API_KEY")
    if not pod or not key:
        log("self-delete: no pod-scoped credentials; waiting for the runner/watchdog")
        return False
    req = urllib.request.Request(f"https://rest.runpod.io/v1/pods/{pod}", method="DELETE")
    req.add_header("Authorization", "Bearer " + key)
    req.add_header("User-Agent", "rpf-pod-phaser-agent/1.0")
    try:
        urllib.request.urlopen(req, timeout=30).read()
        log("self-delete requested")
        return True
    except Exception as exc:  # noqa: BLE001
        log(f"self-delete failed: {type(exc).__name__} {getattr(exc, 'code', '')}")
        return False


# ---------------------------------------------------------------- the agent


class Agent:
    def __init__(
        self,
        plan,
        *,
        volume_root="/runpod-volume/rpf",
        work="/r",
        mac_venv=MAC_VENV,
        mac_artifacts=MAC_ARTIFACTS,
        mac_ckpt_dir=MAC_CKPT_DIR,
        token_sha="",
        python_cmd=None,
        probe_code=PROBE_CODE,
        speed_probe_code=SPEED_PROBE_CODE,
        env=None,
        clock=time.time,
        self_delete_fn=None,
        hard_deadline=None,
        self_delete_epoch=None,
    ):
        self.plan = validate_plan(plan)
        self.digest = plan_digest(self.plan)
        self.env = dict(os.environ if env is None else env)
        self.root = Path(volume_root)
        self.work = Path(work)
        self.repo = self.work / "repo"
        self.manifest = self.work / "tree_manifest.json"
        self.slot_root = self.work / "slots"
        self.stop_file = self.work / "STOP"
        self.mac_venv = Path(mac_venv)
        self.mac_artifacts = Path(mac_artifacts)
        self.mac_ckpt_dir = Path(mac_ckpt_dir)
        self.study_id = self.plan["study_id"]
        self.env_prefix = study_row(self.study_id)["env_prefix"]
        self.art = self.root / VOLUME_STUDIES / self.study_id / "artifacts"
        self.study = self.art / self.study_id
        self.pod_name = self.plan["pod_name"]
        self.pod_dir = self.study / "pods" / self.pod_name
        self.token_sha = token_sha
        self.python_cmd = list(python_cmd or [str(self.mac_venv / "bin" / "python")])
        self.probe_code = probe_code
        self.speed_probe_code = speed_probe_code
        self.evenv = None  # the runtime venv on the volume (set by setup_runtime)
        self.runtime_local = self.work / LOCAL_RUNTIME  # b0: its site-packages, local copy
        self.runtime_sp = None  # the site-packages every process imports (set by setup_runtime)
        self.setup_deadline = time.monotonic() + SETUP_BUDGET  # reset by run_setup
        self.clock = clock
        self.self_delete_fn = self_delete_fn
        self.pool = self.plan["vcpu"] // 2
        self.hard = self.plan["hard_deadline_epoch"]
        if hard_deadline:
            self.hard = min(self.hard, float(hard_deadline))
        self.soft = min(self.plan["soft_deadline_epoch"], self.hard)
        self.self_delete_at = float(self_delete_epoch or self.plan.get("self_delete_epoch") or 0)
        self.done_grace = self.plan["done_grace_seconds"]
        self.lock = threading.RLock()
        self.boot = uuid.uuid4().hex[:12]
        self.booted = clock()
        self.setup = {"state": "pending", "steps": {}, "error": None}
        self.setup_ready_at = None
        self.gov = {g["sha256"]: g["dest"] for g in self.plan["governance"]}
        self.gov_placed = {}
        self.discarded = []
        self.tasks = {}
        for t in self.plan["tasks"]:
            self.tasks[t["id"]] = dict(
                t, state="pending", rc=None, started=None, ended=None, seconds=None, log=None
            )
        self.order = [t["id"] for t in self.plan["tasks"]]
        self.procs = {}
        self.handles = {}
        self.all_finished_at = None
        self.await_go = bool(self.plan.get("await_go"))
        self.go_at = None  # P1 E3: the runner's /go (sent only after its CPU-model check)
        self.hold_until = 0.0
        self.deleted_reason = None
        self.deleted_tried = 0.0
        self.last_contact = clock()
        self.guard_written = None
        self.tick = 1.0
        self.cpu = cpu_model()
        self.versions = None
        self.work.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ logging / status
    def log(self, msg):
        """Never raises (the guard thread depends on it)."""
        try:
            line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}\n"
            with (self.work / "agent.log").open("a") as fh:
                fh.write(line)
        except Exception:  # noqa: BLE001
            pass

    def status(self):
        with self.lock:
            return {
                "agent": AGENT,
                "pod_name": self.pod_name,
                "plan_digest": self.digest,
                "commit": self.plan["commit"],
                "lane": self.plan["lane"],
                "platform": self.plan["platform"],
                "study_id": self.study_id,
                "plan_created_epoch": self.plan.get("created_epoch"),
                "booted_epoch": self.booted,
                "setup_ready_epoch": self.setup_ready_at,
                "boot_id": self.boot,
                "updated_epoch": self.clock(),
                "setup": json.loads(json.dumps(self.setup)),
                "governance": {
                    "declared": dict(self.gov),
                    "placed": dict(self.gov_placed),
                    "discarded": list(self.discarded),
                },
                "tasks": [dict(self.tasks[i]) for i in self.order],
                "all_finished_epoch": self.all_finished_at,
                "cpu_model": self.cpu,
                "versions": self.versions,
            }

    def persist(self):
        """status.json on the volume (rewritten atomically): readable after the pod is gone."""
        if self.setup["steps"].get("artifacts") is None:
            return
        try:
            write_json_atomic(self.pod_dir / "status.json", self.status())
        except OSError as exc:
            self.log(f"status write failed: {exc}")

    # ------------------------------------------------------------ setup
    def setup_left(self, what):
        """Seconds left of the single setup budget (fail closed when nearly spent)."""
        left = self.setup_deadline - time.monotonic()
        if left <= 5:
            raise RuntimeError(f"setup budget {SETUP_BUDGET}s exhausted before {what}")
        return left

    def run_setup(self):
        self.setup_deadline = time.monotonic() + SETUP_BUDGET
        try:
            with self.lock:
                self.setup["state"] = "running"
            self.setup["steps"]["archive"] = self.setup_archive()
            self.setup["steps"]["runtime"] = self.setup_runtime()
            self.setup["steps"]["checkpoints"] = self.setup_checkpoints()
            self.setup["steps"]["artifacts"] = self.setup_artifacts()
            self.setup["steps"]["artifact_checkpoints"] = self.setup_artifact_checkpoints()
            self.setup["steps"]["speed_probe"] = self.run_speed_probe()
            if self.plan.get("count_volume"):  # S2 P1 E3 rev (profiles with a quota only)
                used = volume_used_bytes(self.root, min(300.0, self.setup_left("volume usage")))
                self.setup["steps"]["volume_usage"] = {"used_bytes": used}
            self.slot_root.mkdir(parents=True, exist_ok=True)
            for dest_sha, dest in self.gov.items():  # identical files already on the volume
                path = self.study / dest
                if path.is_file() and not path.is_symlink() and sha_file(path) == dest_sha:
                    self.gov_placed[dest_sha] = dest
            with self.lock:
                self.setup["state"] = "ready" if self.gov_complete() else "waiting_gov"
                self.setup_ready_at = self.clock()
            self.log(f"setup {self.setup['state']}")
        except Exception as exc:  # noqa: BLE001 - fail closed, reported in /health
            with self.lock:
                self.setup["state"] = "failed"
                self.setup["error"] = f"{type(exc).__name__}: {exc}"[:600]
            self.log(f"setup FAILED {exc}")
        self.persist()

    def setup_archive(self):
        commit, want = self.plan["commit"], self.plan["archive_sha256"]
        src = self.root / "commits" / commit / "repo.tar.gz"
        if not src.is_file():
            raise RuntimeError(f"commit archive missing on the volume: {src}")
        got = sha_file(src)
        if got != want:
            raise RuntimeError(f"archive sha256 {got} != plan {want}")
        if self.manifest.is_file() and self.repo.is_dir():
            old = json.loads(self.manifest.read_text())
            if old.get("archive_sha256") == want:
                return {"status": "reused", "files": len(old.get("files") or {})}
        if self.repo.exists():
            make_writable(self.repo)
            shutil.rmtree(self.repo)
        self.repo.mkdir(parents=True)
        files = {}
        with tarfile.open(src) as tar:
            tar.extractall(self.repo, filter="data")
            for m in tar.getmembers():
                if m.isreg():
                    name = m.name[2:] if m.name.startswith("./") else m.name
                    h = hashlib.sha256()
                    stream = tar.extractfile(m)
                    for block in iter(lambda: stream.read(1 << 20), b""):
                        h.update(block)
                    files[name] = h.hexdigest()
        for name, sha in files.items():  # what is on disk is what the archive held
            if sha_file(self.repo / name) != sha:
                raise RuntimeError(f"extracted {name} differs from the archive")
        write_json_atomic(self.manifest, {"archive_sha256": want, "commit": commit, "files": files})
        make_readonly(self.repo)
        return {"status": "extracted", "files": len(files)}

    def setup_runtime(self):
        rid = self.plan["runtime_id"]
        rdir = self.root / "runtime" / rid
        ready_path = rdir / "READY.json"
        if not ready_path.is_file():
            raise RuntimeError(f"runtime {rid} is not READY on the volume")
        ready = json.loads(ready_path.read_text())
        if not (rdir / "evenv").is_dir():
            raise RuntimeError(f"runtime {rid} has no evenv")
        self.evenv = rdir / "evenv"
        local = localize_runtime(
            runtime_site_packages(self.evenv),
            self.runtime_local / "site-packages",
            deadline=self.setup_deadline,
        )
        self.runtime_sp = Path(local["dir"])
        wrapper = build_venv_wrapper(self.mac_venv, self.evenv, site_packages=self.runtime_sp)
        r = subprocess.run(
            [*self.python_cmd, "-c", self.probe_code],
            capture_output=True,
            text=True,
            env=self.base_env(),
            timeout=min(300, self.setup_left("runtime probe")),
        )
        if r.returncode != 0:
            raise RuntimeError(f"runtime probe rc={r.returncode}: {r.stderr[-300:]}")
        versions = json.loads(r.stdout.strip().splitlines()[-1])
        for k in ("torch", "numpy"):
            if ready.get(k) and versions.get(k) != ready.get(k):
                raise RuntimeError(f"{k} {versions.get(k)} != READY {ready.get(k)}")
        self.check_layout(versions, "runtime probe")
        self.versions = {k: versions.get(k) for k in ("torch", "numpy", "python")}
        return {
            "status": "ok",
            "venv_wrapper": wrapper,
            "versions": versions,
            "runtime_id": rid,
            "local_copy": local,
        }

    def run_speed_probe(self):
        """P1 E4: the host-speed probe (recorded; a failure is recorded, never fatal here: the
        runner refuses a Phase R pod without a probe result)."""
        if not self.speed_probe_code:
            return {"status": "skipped"}
        try:
            r = subprocess.run(
                [*self.python_cmd, "-c", self.speed_probe_code],
                capture_output=True,
                text=True,
                env=self.base_env(),
                timeout=min(180, self.setup_left("speed probe")),
            )
            if r.returncode != 0:
                return {"status": "failed", "error": r.stderr[-300:]}
            out = json.loads(r.stdout.strip().splitlines()[-1])
            return {"status": "ok", **{k: float(v) for k, v in out.items()}}
        except Exception as exc:  # noqa: BLE001 - recorded
            return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:300]}

    def check_layout(self, info, what):
        """The probe child ran with ``sys.prefix`` = the wrapper and imported numpy / torch from
        the local runtime copy, never from the volume (fail closed)."""
        if os.path.realpath(str(info.get("prefix"))) != os.path.realpath(self.mac_venv):
            raise RuntimeError(f"{what}: sys.prefix {info.get('prefix')} is not the wrapper")
        files = info.get("files") or {}
        for k in ("torch", "numpy"):
            if not under(files.get(k), self.runtime_sp) or under(files.get(k), self.root):
                raise RuntimeError(f"{what}: {k} not imported from the local runtime: {files}")

    def setup_checkpoints(self):
        out = []
        self.mac_ckpt_dir.mkdir(parents=True, exist_ok=True)
        for row in self.plan["checkpoints"]:
            src = self.root / "ckpt" / f"{row['sha256']}.pth"
            dest = self.mac_ckpt_dir / row["name"]
            if dest.is_file() and sha_file(dest) == row["sha256"]:
                out.append({"name": row["name"], "status": "exists"})
                continue
            if not src.is_file():
                raise RuntimeError(f"checkpoint {row['sha256'][:12]} missing on the volume")
            tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.part")
            shutil.copyfile(src, tmp)
            if sha_file(tmp) != row["sha256"]:
                tmp.unlink()
                raise RuntimeError(f"checkpoint {row['name']} sha256 mismatch after copy")
            os.replace(tmp, dest)
            out.append({"name": row["name"], "status": "copied"})
        return out

    def setup_artifacts(self):
        self.art.mkdir(parents=True, exist_ok=True)
        link = ensure_symlink(self.mac_artifacts, self.art)
        self.pod_dir.mkdir(parents=True, exist_ok=True)
        return {"status": "ok", "artifacts_link": link, "pod_dir": str(self.pod_dir)}

    def study_path(self, rel):
        """``<study>/<rel>`` whose existing components are real directories (never a symlink)."""
        rel = validate_rel(rel, allow_empty=False)
        cur = self.study
        for part in rel.split("/")[:-1]:
            cur = cur / part
            if cur.is_symlink() or (cur.exists() and not cur.is_dir()):
                raise PlanError(f"{cur} is a symlink or not a directory")
        dest = self.study / rel
        if dest.is_symlink():
            raise PlanError(f"{dest} is a symlink")
        return dest

    def setup_artifact_checkpoints(self):
        """c (trained marks): ``<root>/ckpt/<sha>.pth`` copied create-only to ``<study>/<dest>``
        (the path the study's hero resolution reads), re-hashed; an identical file is fine, a
        different one fails setup."""
        out = []
        for row in self.plan["artifact_checkpoints"]:
            dest = self.study_path(row["dest"])
            if dest.exists():
                if not dest.is_file() or sha_file(dest) != row["sha256"]:
                    raise RuntimeError(f"{row['dest']} exists with other content")
                out.append({"dest": row["dest"], "status": "identical"})
                continue
            src = self.root / "ckpt" / f"{row['sha256']}.pth"
            if not src.is_file():
                raise RuntimeError(f"checkpoint {row['sha256'][:12]} missing on the volume")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.part")
            try:
                shutil.copyfile(src, tmp)
                if sha_file(tmp) != row["sha256"]:
                    raise RuntimeError(f"{row['dest']} sha256 mismatch after copy")
                try:
                    os.link(tmp, dest)  # create-only
                except FileExistsError:
                    if sha_file(dest) != row["sha256"]:
                        raise RuntimeError(f"{row['dest']} appeared with other content")
            finally:
                tmp.unlink(missing_ok=True)
            out.append({"dest": row["dest"], "status": "copied"})
        return out

    def discard_governance(self):
        """Delete the plan's ``discard_after_finish`` governance files from the volume once every
        task finished (the identity key: it must not outlive its pod half). Never raises."""
        for dest in self.plan.get("discard_after_finish") or []:
            try:
                path = self.study_path(dest)
                if path.is_file():
                    path.unlink()
                    self.discarded.append(dest)
                    self.log(f"discarded {dest}")
            except Exception as exc:  # noqa: BLE001
                self.log(f"discard of {dest} failed: {exc!r}")

    def give_go(self):
        """P1 E3: the runner's go (after its CPU-model check); idempotent."""
        with self.lock:
            if self.go_at is None:
                self.go_at = self.clock()
                self.log("runner go")
            return self.go_at

    def gov_complete(self):
        return set(self.gov_placed) == set(self.gov)

    def place_gov(self, sha, data):
        """(http code, body) for a governance upload."""
        if sha not in self.gov:
            return 403, {"error": "sha256 not declared in the plan"}
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            return 400, {"error": "sha256 mismatch", "sha256": got}
        if self.setup["steps"].get("artifacts") is None:
            return 409, {"error": "setup not ready (artifact tree)"}
        try:
            dest = self.study_path(self.gov[sha])
        except PlanError as exc:
            return 409, {"error": str(exc), "dest": self.gov[sha]}
        status = create_only(dest, data)
        if status == "conflict":
            return 409, {
                "error": "a different file exists at the destination",
                "dest": self.gov[sha],
            }
        with self.lock:
            self.gov_placed[sha] = self.gov[sha]
            if self.setup["state"] == "waiting_gov" and self.gov_complete():
                self.setup["state"] = "ready"
        self.log(f"governance {self.gov[sha]} {status}")
        self.persist()
        return 200, {"sha256": sha, "dest": self.gov[sha], "status": status}

    # ------------------------------------------------------------ tasks
    def base_env(self):
        return {
            "PATH": f"{self.mac_venv}/bin:/usr/local/bin:/usr/bin:/bin",
            "HOME": self.env.get("HOME") or "/root",
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",  # never write into the shared runtime evenv
        }

    def task_env(self, tid=None):
        """The study's podenv contract (``<prefix>PLATFORM`` ...), threads, numerics, the repo on
        PYTHONPATH (the wrapper venv's .pth puts the local runtime on sys.path)."""
        p = self.env_prefix
        env = self.base_env()
        if tid is not None:
            env[f"{p}TASK_ID"] = str(tid)
        env.update(
            {
                f"{p}PLATFORM": self.plan["platform"],
                f"{p}COMMIT": self.plan["commit"],
                f"{p}ARCHIVE_SHA256": self.plan["archive_sha256"],
                f"{p}TREE_MANIFEST": str(self.manifest),
                f"{p}SLOT_ROOT": str(self.slot_root),
                f"{p}SLOT_POOL": str(self.pool),
                f"{p}STOP_FILE": str(self.stop_file),
                f"{p}SOFT_DEADLINE_EPOCH": str(int(self.soft)),
                f"{p}POD_ID": str(self.env.get("RUNPOD_POD_ID") or ""),
                f"{p}POD_NAME": self.pod_name,
                f"{p}CPU_MODEL": self.cpu,
                f"{p}LANE": self.plan["lane"],
                "PYTHONDONTWRITEBYTECODE": "1",
                "SNAKE_DQN_DEVICE": "cpu",
                "OMP_NUM_THREADS": THREADS,
                "MKL_NUM_THREADS": THREADS,
                "OPENBLAS_NUM_THREADS": THREADS,
                "PYTHONPATH": str(self.repo),
            }
        )
        env.update(NUMERICS_ENV)
        secrets = {v for k, v in self.env.items() if k.startswith(("FANOUT_TOKEN", "RUNPOD_API"))}
        for key, value in env.items():  # defence in depth: nothing secret-looking leaks
            if any(m in key for m in SECRET_MARKERS) or (value and value in secrets):
                raise RuntimeError(f"refusing to pass {key} to a task")
        return env

    def used_slots(self):
        return sum(self.tasks[i]["slots"] for i in self.procs)

    def finish(self, tid, state, rc=None):
        t = self.tasks[tid]
        t["state"], t["rc"] = state, rc
        now = self.clock()
        t["ended"] = now
        if t["started"] is not None:
            t["seconds"] = round(now - t["started"], 3)
        self.procs.pop(tid, None)
        fh = self.handles.pop(tid, None)
        if fh is not None:
            fh.close()
        self.log(f"task {tid} {state} rc={rc}")

    def kill(self, tid, state):
        proc = self.procs.get(tid)
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        self.finish(tid, state, rc=getattr(proc, "returncode", None))

    def start(self, tid):
        t = self.tasks[tid]
        log_path = self.pod_dir / f"{tid}.log"
        try:
            fh = log_path.open("x")
        except FileExistsError:
            self.finish(tid, "failed", rc="log-exists")
            return
        env = self.task_env(tid)
        proc = subprocess.Popen(
            [*self.python_cmd, *t["argv"]],
            cwd=str(self.repo),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        t.update(state="running", started=self.clock(), log=str(log_path))
        self.procs[tid] = proc
        self.handles[tid] = fh
        self.log(f"task {tid} started pid={proc.pid} slots={t['slots']}")

    def schedule_once(self):
        """One scheduler step (the loop thread calls it every second; tests call it)."""
        changed = False
        with self.lock:
            now = self.clock()
            if now >= self.hard and self.procs:
                self.write_guard("hard deadline")
            for tid in list(self.procs):  # finished / hard deadline / timed out
                t, proc = self.tasks[tid], self.procs[tid]
                rc = proc.poll()
                if rc is not None:
                    self.finish(tid, "ok" if rc == 0 else "failed", rc)
                elif now >= self.hard:
                    self.kill(tid, "killed-deadline")
                elif now - t["started"] > t["timeout_seconds"]:
                    self.kill(tid, "timeout")
                else:
                    continue
                changed = True
            state = self.setup["state"]
            pending = [i for i in self.order if self.tasks[i]["state"] == "pending"]
            block = None
            if state == "failed":
                block = "not-started-setup-failed"
            elif now >= self.hard:
                block = "not-started-deadline"
            elif self.stop_file.exists():
                block = "not-started-stop"
            elif now >= self.soft:
                block = "not-started-soft-deadline"
            elif (
                state == "waiting_gov"
                and self.setup_ready_at
                and now - self.setup_ready_at > GOV_WAIT_SECONDS
            ):
                block = "not-started-no-governance"
            elif (
                state == "ready"
                and self.await_go
                and self.go_at is None
                and self.setup_ready_at
                and now - self.setup_ready_at > GO_WAIT_SECONDS
            ):
                block = "not-started-no-go"
            if block:
                for tid in pending:
                    self.finish(tid, block)
                    changed = True
            elif state == "ready" and (not self.await_go or self.go_at is not None):
                for tid in pending:
                    t = self.tasks[tid]
                    deps = [self.tasks[d]["state"] for d in t["after"]]
                    if any(s != "ok" and (s in FINAL or s.startswith("not-started")) for s in deps):
                        self.finish(tid, "skipped")
                        changed = True
                    elif (
                        all(s == "ok" for s in deps) and self.used_slots() + t["slots"] <= self.pool
                    ):
                        self.start(tid)
                        changed = True
            if (
                self.all_finished_at is None
                and state in ("ready", "failed", "waiting_gov")
                and all(self.tasks[i]["state"] not in ("pending", "running") for i in self.order)
            ):
                self.all_finished_at = now
                changed = True
                self.log("all tasks finished")
                self.discard_governance()
            if changed:  # inside the lock: /health never shows a state status.json lacks
                self.persist()
        return changed

    def reaper_once(self):
        """Self-delete at the epoch, or done_grace after every task finished (unless held)."""
        now = self.clock()
        why = None
        if self.self_delete_at and now >= self.self_delete_at:
            why = "self-delete epoch"
        elif (
            self.all_finished_at is not None
            and now - self.all_finished_at >= self.done_grace
            and now >= self.hold_until
        ):
            why = "done grace"
        elif not self.procs and now - self.last_contact > CONTACT_IDLE_SECONDS:
            why = "no runner contact and nothing running"
        if why and (self.deleted_reason is None or now - self.deleted_tried >= 600):
            self.deleted_reason, self.deleted_tried = why, now
            self.log(f"self-delete: {why}")
            fn = self.self_delete_fn or (lambda: self_delete_with_pod_credentials(self.log))
            fn()
        return why

    def write_guard(self, reason):
        """``<study>/pods/<pod>/GUARD_STOP.json`` (create-only; the first reason wins)."""
        if self.setup["steps"].get("artifacts") is None:
            return None
        body = {
            "reason": str(reason)[:500],
            "epoch": self.clock(),
            "pod_name": self.pod_name,
            "running": sorted(self.procs),
        }
        try:
            status = create_only(
                self.pod_dir / GUARD_MARKER, json.dumps(body, sort_keys=True).encode()
            )
        except OSError as exc:
            self.log(f"guard marker failed: {exc}")
            return None
        self.guard_written = self.guard_written or body
        return status

    def raise_stop(self, reason):
        reason = str(reason or "operator stop")[:500]
        with self.lock:
            self.write_guard(f"stop flag: {reason}")
            self.stop_file.write_text(reason)
        self.log(f"stop flag raised: {reason[:120]}")

    def touch(self):
        self.last_contact = self.clock()

    def hold(self, seconds):
        seconds = max(0.0, min(float(seconds or 1800), HOLD_MAX_SECONDS))
        with self.lock:
            self.hold_until = max(self.hold_until, self.clock() + seconds)
        return self.hold_until

    def health(self):
        with self.lock:
            counts = {}
            for t in self.tasks.values():
                counts[t["state"]] = counts.get(t["state"], 0) + 1
            return {
                **self.status(),
                "now": self.clock(),
                # S2 P1 E3: the volume's free bytes now (the runner refuses /go below its need)
                "volume_free_bytes": volume_free_bytes(self.root),
                "hard_deadline_epoch": self.hard,
                "soft_deadline_epoch": self.soft,
                "self_delete_epoch": self.self_delete_at,
                "done_grace_seconds": self.done_grace,
                "hold_until": self.hold_until,
                "pool": self.pool,
                "used_slots": self.used_slots(),
                "counts": counts,
                "all_finished": self.all_finished_at is not None,
                "await_go": self.await_go,
                "go_epoch": self.go_at,
                "all_ok": bool(self.order) and all(t["state"] == "ok" for t in self.tasks.values()),
                "stop_raised": self.stop_file.exists(),
                "self_delete_capable": bool(
                    self.env.get("RUNPOD_POD_ID") and self.env.get("RUNPOD_API_KEY")
                ),
                "deleted_reason": self.deleted_reason,
                "last_contact": self.last_contact,
                "guard_marker": self.guard_written,
            }

    # ------------------------------------------------------------ export
    def _base(self, rel):
        rel = validate_rel(rel)
        base = self.study / rel if rel else self.study
        real_root = os.path.realpath(self.study)
        if base.is_symlink():
            raise PlanError("subtree is a symlink")
        if base.exists() and not os.path.realpath(base).startswith(real_root):
            raise PlanError("subtree outside the study tree")
        return base, real_root

    def files(self, rel):
        """(relative path, absolute path) of every regular file (never via a symlink)."""
        base, real_root = self._base(rel)
        out = []
        if not base.is_dir():
            return out
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            dirnames[:] = sorted(
                d for d in dirnames if not os.path.islink(os.path.join(dirpath, d))
            )
            for name in sorted(filenames):
                p = os.path.join(dirpath, name)
                if os.path.islink(p) or not os.path.isfile(p) or name.endswith(".part"):
                    continue
                if not os.path.realpath(p).startswith(real_root + os.sep):
                    continue
                out.append((os.path.relpath(p, base), p))
        return out

    def index(self, rel):
        return [
            {"path": r, "sha256": sha_file(p), "bytes": os.path.getsize(p)}
            for r, p in self.files(rel)
        ]

    def tar_to(self, rel, dest):
        with tarfile.open(dest, "w:gz") as tar:
            for r, p in self.files(rel):
                tar.add(p, arcname=r, recursive=False)
        return dest

    # ------------------------------------------------------------ loops
    def deadline_once(self):
        """Hard deadline: marker first, then kill every running task's process group."""
        with self.lock:
            if self.clock() < self.hard or not self.procs:
                return False
            self.write_guard("hard deadline")
            for tid in list(self.procs):
                self.kill(tid, "killed-deadline")
            try:
                self.persist()
            except Exception:  # noqa: BLE001
                pass
            return True

    def loop(self, stop_event=None):
        """The scheduler (an exception here never reaches the guard thread)."""
        while stop_event is None or not stop_event.is_set():
            try:
                self.schedule_once()
            except Exception as exc:  # noqa: BLE001
                self.log(f"loop error {exc!r}")
            time.sleep(self.tick)

    def guard_loop(self, stop_event=None):
        """Its own thread: hard-deadline kill and the self-delete reaper (epoch, done grace,
        no-contact idle), each in its own try/except."""
        while stop_event is None or not stop_event.is_set():
            try:
                self.deadline_once()
            except Exception as exc:  # noqa: BLE001
                self.log(f"deadline guard error {exc!r}")
            try:
                self.reaper_once()
            except Exception as exc:  # noqa: BLE001
                self.log(f"reaper error {exc!r}")
            time.sleep(self.tick)


# ---------------------------------------------------------------- HTTP


def make_handler(agent):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authed(self):
            token = self.headers.get("X-Fanout-Token", "")
            digest = hashlib.sha256(token.encode()).hexdigest()
            ok = bool(agent.token_sha) and hmac.compare_digest(digest, agent.token_sha)
            if ok:
                agent.touch()
            return ok

        def _read(self, limit):
            n = int(self.headers.get("Content-Length", "0"))
            if n < 0 or n > limit:
                raise ValueError("bad Content-Length")
            return self.rfile.read(n) if n else b""

        def do_GET(self):
            if not self._authed():
                return self._send(403, {"error": "forbidden"})
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            rel = (query.get("rel") or [""])[0]
            if url.path == "/health":
                return self._send(200, agent.health())
            if url.path.startswith("/log/"):
                tid = url.path[len("/log/") :]
                t = agent.tasks.get(tid)
                if t and t.get("log") and Path(t["log"]).is_file():
                    return self._send(200, Path(t["log"]).read_bytes()[-20000:], "text/plain")
                return self._send(404, {"error": "no such log"})
            if url.path == "/index":
                try:
                    return self._send(200, agent.index(rel))
                except PlanError as exc:
                    return self._send(400, {"error": str(exc)})
            if url.path == "/tar":
                tmp = agent.work / f".export-{uuid.uuid4().hex[:8]}.tar.gz"
                try:
                    agent.tar_to(rel, tmp)
                    size = tmp.stat().st_size
                    self.send_response(200)
                    self.send_header("Content-Type", "application/gzip")
                    self.send_header("Content-Length", str(size))
                    self.end_headers()
                    with tmp.open("rb") as fh:
                        shutil.copyfileobj(fh, self.wfile, 1 << 20)
                    return None
                except PlanError as exc:
                    return self._send(400, {"error": str(exc)})
                finally:
                    tmp.unlink(missing_ok=True)
            return self._send(404, {"error": "not found"})

        def do_PUT(self):
            if not self._authed():
                return self._send(403, {"error": "forbidden"})
            m = re.match(r"^/in/gov/([0-9a-f]{64})$", self.path)
            if not m:
                return self._send(403, {"error": "name not allowed"})
            try:
                data = self._read(GOV_MAX_BYTES)
            except ValueError as exc:
                return self._send(400, {"error": str(exc)})
            return self._send(*agent.place_gov(m.group(1), data))

        def do_POST(self):
            if not self._authed():
                return self._send(403, {"error": "forbidden"})
            try:
                body = json.loads(self._read(1 << 16) or b"{}")
            except ValueError:
                return self._send(400, {"error": "bad json"})
            if self.path == "/stop":
                agent.raise_stop(body.get("reason"))
                return self._send(200, {"stop": True})
            if self.path == "/hold":
                return self._send(200, {"hold_until": agent.hold(body.get("seconds", 1800))})
            if self.path == "/go":
                return self._send(200, {"go_epoch": agent.give_go()})
            return self._send(404, {"error": "not found"})

        def log_message(self, *args):
            pass

    return Handler


def main():
    env = os.environ
    try:
        agent = Agent(
            json.loads(env.get("POD_PHASER_PLAN_JSON") or "{}"),
            volume_root=env.get("POD_PHASER_VOLUME_ROOT", "/runpod-volume/rpf"),
            work=env.get("POD_PHASER_WORK", "/r"),
            token_sha=env.get("FANOUT_TOKEN_SHA256", ""),
            hard_deadline=float(env.get("FANOUT_DEADLINE_EPOCH") or 0) or None,
            self_delete_epoch=float(env.get("FANOUT_SELF_DELETE_EPOCH") or 0) or None,
        )
    except (PlanError, ValueError) as exc:  # a refused plan: no tasks, delete soon
        print(f"plan refused: {exc}", flush=True)
        until = min(float(env.get("FANOUT_SELF_DELETE_EPOCH") or 1e18), time.time() + 600)
        while True:
            time.sleep(max(5.0, until - time.time()))
            self_delete_with_pod_credentials(print)
            until = time.time() + 600
    agent.log(f"agent boot {agent.boot} pod={agent.pod_name} tasks={len(agent.order)}")
    threading.Thread(target=agent.run_setup, daemon=True).start()
    threading.Thread(target=agent.loop, daemon=True).start()
    threading.Thread(target=agent.guard_loop, daemon=True).start()
    port = int(env.get("FANOUT_PORT", "8000"))
    ThreadingHTTPServer(("0.0.0.0", port), make_handler(agent)).serve_forever()


if __name__ == "__main__":
    main()
