"""FRP-v4 pod-side task agent (stdlib only; shipped gzip+base64 in the pod's dockerStartCmd).

Runs on a CPU pod with the private network volume mounted (``/runpod-volume``), reached only
through RunPod's HTTPS proxy with header ``X-Fanout-Token`` (the pod env holds only its
sha256, exactly like ``research/runpod_fanout/pod_agent.py``). It prepares the pod so that the
study code runs unchanged in its Mac paths (the contract is ``../podenv.py``) and then runs the
plan's fixed task list. It never receives free-form commands: the plan (env
``FRP4_POD_PLAN_JSON``) is validated here and on the Mac with the same allow-list.

Setup (background thread, fail closed, state in ``/health``):

a. ``<root>/commits/<commit>/repo.tar.gz`` must hash to the plan's archive sha256; it is
   extracted to ``/r/repo`` (tar filter "data"), ``/r/tree_manifest.json`` lists every regular
   member's sha256, then the tree is made read-only;
b. ``<root>/runtime/<rid>/READY.json`` must exist; b0: the runtime evenv's site-packages is
   copied to the container disk (``<work>/runtime-local/site-packages``, ``localize_runtime``:
   parallel reads, mode / mtime kept so its ``__pycache__`` stays valid, every file re-hashed
   locally against the bytes read, free-disk check, read-only; live failure #4 2026-10-07:
   imports from the network volume took ~40 s per process, apex actors missed the 30 s
   heartbeat limit); ``podenv.MAC_VENV`` becomes a pod-local venv *wrapper* of that runtime's
   ``evenv`` (``build_venv_wrapper``: the evenv's own ``pyvenv.cfg`` and base interpreter, an
   otherwise empty site-packages whose one ``.pth`` file adds the LOCAL runtime copy -- with
   its own ``.pth`` files -- and, after b2, the overlay AFTER it). Every Python process
   started with ``<MAC_VENV>/bin/python`` therefore sees runtime first, overlay second,
   whatever its ``PYTHONPATH`` (``supervise.child_env`` replaces it with the repo: live failure
   2026-10-07). The shared runtime on the volume is
   only read, never modified. torch / numpy versions are probed and must match READY.json;
b2. FRP-v4-only pinned overlay (the shared runtime lacks TensorBoard, which apex training
   uses): every ``OVERLAY_PINS`` row whose distribution the runtime venv does not already have
   is installed from PyPI with ``pip install --isolated --no-deps --require-hashes
   --only-binary=:all: --target /r/overlay`` (never numpy / torch); ``pip freeze --path`` must
   list exactly those pins and no overlay top-level name may already be importable from the
   runtime (it would be unreachable: the runtime precedes the overlay); the overlay is added to
   the wrapper's ``.pth`` after the runtime, and a probe with the task env must import torch /
   numpy from the runtime venv at the probed versions (prefix = the wrapper, runtime before
   overlay on sys.path) and write a TensorBoard event file. One ``OVERLAY_TIMEOUT`` budget
   covers the step; no ``sitecustomize`` / ``usercustomize`` in the overlay. Pins, freeze and
   sha256s (tree hash taken at setup) are recorded in ``setup.steps.overlay``;
b3. the supervise probe (``SUPERVISE_PROBE_ARGV`` = ``pods/setup_probe.py`` of the extracted
   repo, task env, cwd ``/r/repo``) starts children exactly as hazard / training do
   (``spec.PYTHON``, ``cwd=spec.REPO``, ``env=supervise.child_env()``): one imports numpy,
   torch, tensorboard, ``torch.utils.tensorboard`` (writes an event) and
   ``src.training.apex_learner``; one runs ``apex_train.py --help``; one starts
   ``spawn_children()`` actor-like children together (spawn start method, apex_train's 0.5 s
   stagger) that import the training stack: each must answer within
   ``SPAWN_FIRST_ANSWER_LIMIT`` of its launch with nothing imported from the volume. All must
   pass with the overlay / runtime layout above, else setup fails closed
   (``setup.steps.supervise_probe``; its own session, killed as a group on timeout). b2 and
   b3 are skipped on a task-less fetch pod. Every setup subprocess draws on one
   ``SETUP_BUDGET`` (< the runner's setup deadline);
c. ``<root>/ckpt/<sha>.pth`` -> ``saved_snakes/<name>`` copies, re-hashed;
d. ``podenv.MAC_ARTIFACTS`` becomes a symlink to ``<root>/frp-v4/artifacts`` (the volume);
e. governance files arrive by ``PUT /in/gov/<sha256>`` (declared shas only, bytes must hash to
   it, written create-only under the study's artifact root; an identical existing file counts);
f. pod-local slots ``/r/slots`` (pool = vCPU // 2) and the stop flag ``/r/STOP``.

Tasks start when setup and every governance file are in place, their ``after`` tasks exited 0
and the agent-accounted free slots cover them. Each runs ``<MAC_VENV>/bin/python <argv>`` in
``/r/repo`` with a minimal clean env (no ``FANOUT_TOKEN*``, no ``RUNPOD_*``), logs to
``<study>/pods/<pod>/<task>.log`` (create-only) and ``status.json`` (rewritten atomically).

Deadlines: the study code guard-stops itself after the soft deadline or when ``/r/STOP``
exists; at the hard deadline running task process groups are killed and nothing starts. Before
the stop flag is raised and before a deadline kill the agent writes
``<study>/pods/<pod>/GUARD_STOP.json`` (create-only: reason, epoch, running task ids), so the
study treats those attempts as guard-stopped. Pod-side money backstops, independent of the Mac:
the pod deletes itself (pod-scoped ``RUNPOD_POD_ID`` / ``RUNPOD_API_KEY``) ALWAYS at the
self-delete epoch, ``done_grace_seconds`` after every task finished (unless the runner sent
``POST /hold``), and when no task runs and no authenticated request came for 45 min. Deletion
with the pod-scoped key is UNVERIFIED live: the Mac runner's delete, its detached watchdog and
the account ledger's horizon remain the backstops (the runner aborts a pod whose /health says it
cannot self-delete).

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

AGENT = "frp4-task-agent/v1"
PLAN_SCHEMA = "frp4-pod-plan/v1"
STUDY_ID = "frp-v4-20261007"
# The Mac paths the agent mirrors (podenv.py; a Mac-side test pins the equality).
MAC_ARTIFACTS = "/Users/josenunez/Projects/ml/snake-dqn-artifacts"
MAC_MAIN_CHECKOUT = "/Users/josenunez/Projects/ml/snake-dqn"
MAC_CKPT_DIR = MAC_MAIN_CHECKOUT + "/saved_snakes"
MAC_VENV = MAC_MAIN_CHECKOUT + "/venv"
NUMERICS_ENV = {"MKL_CBWR": "COMPATIBLE", "ATEN_CPU_CAPABILITY": "avx2", "PYTHONHASHSEED": "0"}
THREADS = "2"
PLATFORMS = ("runpod-pod",)  # FRP-v4 runs on pods only (no serverless fallback)
LANES = ("R4", "B4")
DONE_GRACE_DEFAULT = 900.0
GOV_WAIT_SECONDS = 1800.0
HOLD_MAX_SECONDS = 7200.0
CONTACT_IDLE_SECONDS = 2700.0  # no authenticated request for 45 min and nothing running
GUARD_MARKER = "GUARD_STOP.json"
MAX_TASKS, MAX_ARGS, MAX_ARG_LEN = 64, 64, 512

COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
RID_RE = re.compile(r"^[0-9a-f]{16}$")
MODULE_RE = re.compile(r"^research\.frp_v4_20261007\.[a-z][a-z0-9_]*$")
ARG_RE = re.compile(r"^[A-Za-z0-9_.,:@/=+-]+$")
TASK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
POD_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$")
CKPT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\.pth$")
REL_SEG_RE = re.compile(r"^[A-Za-z0-9_.@+=,-]{1,128}$")
SECRET_MARKERS = ("TOKEN", "RUNPOD", "SECRET", "PASSWORD", "API_KEY", "AWS_")
PROBE_CODE = (
    "import json,sys,numpy,torch;print(json.dumps({'torch':torch.__version__,"
    "'numpy':numpy.__version__,'python':sys.version.split()[0]}))"
)
# FRP-v4-only overlay on top of the shared Tier-1 runtime (whose pip_pins lack TensorBoard):
# tensorboard 2.20.0 and its runtime requirement closure, versions = the Mac venv; sha256s of
# the PyPI wheels a linux x86_64 cp312 pod can pick. Rows the runtime venv already has are
# skipped (the runtime's copy wins); numpy / torch are never installed (OVERLAY_FORBIDDEN).
OVERLAY_PINS = (
    (
        "tensorboard",
        "2.20.0",
        ("9dc9f978cb84c0723acf9a345d96c184f0293d18f166bb8d59ee098e6cfaaba6",),
    ),
    ("absl-py", "2.3.1", ("eeecf07f0c2a93ace0772c92e596ace6d3d3996c042b2128459aaae2a76de11d",)),
    ("grpcio", "1.76.0", ("980a846182ce88c4f2f7e2c22c56aefd515daeb36149d1c897f83cf57999e0b6",)),
    ("markdown", "3.10", ("b5b99d6951e2e4948d939255596523444c0e677c669700b1d17aa4a8a464cb7c",)),
    ("packaging", "25.0", ("29572ef2b1f17581046b3a2227d5c611fb25ec70ca1ba8554b24b0e69331a484",)),
    (
        "pillow",
        "12.0.0",
        (
            "82240051c6ca513c616f7f9da06e871f61bfd7805f566275841af15015b8f98d",
            "b87843e225e74576437fd5b6a4c2205d422754f84a06942cfaf1dc32243e45a8",
        ),
    ),
    (
        "protobuf",
        "6.33.1",
        (
            "8fd7d5e0eb08cd5b87fd3df49bc193f5cfd778701f47e11d127d0afc6c39f1d1",
            "d595a9fd694fdeb061a62fbe10eb039cc1e444df81ec9bb70c7fc59ebcb1eafa",
        ),
    ),
    (
        "tensorboard-data-server",
        "0.7.2",
        (
            "7e0610d205889588983836ec05dc098e80f97b7e7bbff7e994ebb78f578d0ddb",
            "ef687163c24185ae9754ed5650eb5bc4d84ff257aabdc33f0cc6f74d8ba54530",
        ),
    ),
    ("werkzeug", "3.1.3", ("54b78bf3716d19a65be4fceccc0d1d7b89e608834989dfae50ea87564639213e",)),
    ("markupsafe", "3.0.3", ("d6dd0be5b5b189d31db7cda48b91d7e0a9795f31430b7f271219ab30f1d3ac9d",)),
    ("setuptools", "80.9.0", ("062d34222ad13e0cc312a4c02d73f059e86a4acbfbdea8f8f76b28c99f306922",)),
    (
        "typing-extensions",
        "4.15.0",
        ("f0fa19c6845758ab08074a0cfa8b7aecb71c999ca73d62883bc25cc018c4e548",),
    ),
)
OVERLAY_FORBIDDEN = ("numpy", "torch")
OVERLAY_TENSORBOARD = "2.20.0"
PYPI_INDEX = "https://pypi.org/simple"
OVERLAY_TIMEOUT = 600  # the overlay step's own budget (within SETUP_BUDGET)
# One budget for every setup subprocess (runtime probe, overlay, supervise probe): each gets
# what is left of it, so setup ends before the runner's SETUP_DEADLINE_SECONDS (900 s after
# the first /health) declares the pod not setup-ready.
SETUP_BUDGET = 840
DISTS_CODE = (
    "import json,importlib.metadata as m;print(json.dumps({d.metadata['Name']:d.version"
    " for d in m.distributions() if d.metadata['Name']}))"
)
SHADOW_CODE = (
    "import json,sys,importlib.util as u;print(json.dumps([n for n in sys.argv[1:]"
    " if u.find_spec(n)]))"
)
OVERLAY_VERIFY_CODE = (
    "import json,os,shutil,sys,tempfile,numpy,torch,tensorboard\n"
    "from torch.utils.tensorboard import SummaryWriter\n"
    "d=tempfile.mkdtemp();w=SummaryWriter(log_dir=d);w.add_scalar('x',1.0,0);w.close()\n"
    "n=len(os.listdir(d));shutil.rmtree(d,ignore_errors=True)\n"
    "print(json.dumps({'torch':torch.__version__,'numpy':numpy.__version__,"
    "'tensorboard':tensorboard.__version__,'events':n,'prefix':sys.prefix,'path':sys.path,"
    "'files':{k:sys.modules[k].__file__ for k in ('numpy','torch','tensorboard')}}))"
)
# b3: run from the extracted repo with the task env (see the module docstring).
SUPERVISE_PROBE_ARGV = ("-m", "research.frp_v4_20261007.pods.setup_probe")
SUPERVISE_PROBE_TIMEOUT = 600
# b0: the shared runtime's site-packages is copied to the container disk (``<work>/runtime-local``)
# and every process imports from that copy. Live failure #4 2026-10-07: importing torch from the
# network volume took ~40 s per process on an idle pod (setup probe: 2 children 87.6 s; Mac
# 1.6 s), so 5 apex actors booting together gave no heartbeat within apex_train's 30 s limit.
LOCAL_RUNTIME = "runtime-local"
RUNTIME_COPY_WORKERS = 16  # parallel reads hide the volume's per-file latency
RUNTIME_COPY_HEADROOM = 1 << 30  # free container disk left after the copy
# b3 spawn check: actor-like children started together (spawn, apex_train's stagger) must each
# have imported the training stack -- none of it from the volume -- well within the 30 s
# heartbeat limit. Count: one run's actors + buffer process, or the pod's slot pool if larger.
SPAWN_PROBE_MIN_CHILDREN = 6
SPAWN_PROBE_MAX_CHILDREN = 16
SPAWN_FIRST_ANSWER_LIMIT = 10.0
WRAPPER_PTH = "frp4_runtime_then_overlay.pth"
WRAPPER_MARKER = ".frp4-venv-wrapper"
PYTHON_NAME_RE = re.compile(r"^python(3(\.[0-9]+)?)?$")
FINAL = ("ok", "failed", "timeout", "killed-deadline", "skipped")  # + "not-started-*"


class PlanError(ValueError):
    """The plan (or one task's argv) is outside the allow-list."""


# ---------------------------------------------------------------- validation (both sides)


# Largest governance upload accepted (the training-exclusion list is ~9.3 MB).
GOV_MAX_BYTES = 64 << 20


def validate_argv(argv):
    """``["-m", "research.frp_v4_20261007.<module>", args...]``; every arg matches ARG_RE."""
    if not isinstance(argv, list) or not 2 <= len(argv) <= MAX_ARGS:
        raise PlanError("argv must be a list of 2..64 strings")
    if any(not isinstance(a, str) for a in argv):
        raise PlanError("argv items must be strings")
    if argv[0] != "-m" or not MODULE_RE.match(argv[1]):
        raise PlanError(f"argv must start with -m research.frp_v4_20261007.<name>: {argv[:2]}")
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
    if plan.get("study_id") != STUDY_ID:
        raise PlanError("wrong study id")
    if not COMMIT_RE.match(str(plan.get("commit"))):
        raise PlanError("commit must be 40-hex")
    if not SHA_RE.match(str(plan.get("archive_sha256"))):
        raise PlanError("archive_sha256 must be 64-hex")
    if not RID_RE.match(str(plan.get("runtime_id"))):
        raise PlanError("runtime_id must be 16-hex")
    if plan.get("lane") not in LANES:
        raise PlanError("lane must be R4 or B4")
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
    ckpts, names = [], set()
    for row in plan.get("checkpoints") or []:
        name, sha = str(row.get("name")), str(row.get("sha256"))
        if not CKPT_NAME_RE.match(name) or not SHA_RE.match(sha) or name in names:
            raise PlanError(f"bad checkpoint row {row!r}")
        names.add(name)
        ckpts.append({"name": name, "sha256": sha})
    gov, dests, shas = [], set(), set()
    for row in plan.get("governance") or []:
        sha, dest = str(row.get("sha256")), validate_rel(row.get("dest"), allow_empty=False)
        if not SHA_RE.match(sha) or not dest.endswith(".json") or dest in dests or sha in shas:
            raise PlanError(f"bad governance row {row!r}")
        dests.add(dest)
        shas.add(sha)
        gov.append({"sha256": sha, "dest": dest})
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
            "argv": validate_argv(t.get("argv")),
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
        governance=gov,
        tasks=tasks,
        platform=plan.get("platform", "runpod-pod"),
        hard_deadline_epoch=hard,
        soft_deadline_epoch=soft,
        done_grace_seconds=float(plan.get("done_grace_seconds") or DONE_GRACE_DEFAULT),
    )
    return out


def norm_dist(name):
    """PEP 503 normalised distribution name."""
    return re.sub(r"[-_.]+", "-", str(name)).lower()


def validate_overlay_pins(pins):
    """Exact ``==`` pins, >= 1 sha256 each, unique names, never numpy / torch."""
    seen = set()
    for row in pins:
        name, version, hashes = row
        key = norm_dist(name)
        if key in OVERLAY_FORBIDDEN or key in seen:
            raise PlanError(f"overlay pin {name!r} forbidden or duplicate")
        if not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", name) or not re.match(
            r"^[0-9][0-9A-Za-z.+]*$", version
        ):
            raise PlanError(f"bad overlay pin {name}=={version}")
        if not hashes or any(not SHA_RE.match(h) for h in hashes):
            raise PlanError(f"overlay pin {name} needs sha256 hashes")
        seen.add(key)
    return [(n, v, tuple(h)) for n, v, h in pins]


def overlay_requirements(pins):
    """requirements.txt text: ``name==version --hash=sha256:...`` per pin."""
    lines = []
    for name, version, hashes in pins:
        lines.append(" ".join([f"{name}=={version}", *(f"--hash=sha256:{h}" for h in hashes)]))
    return "\n".join(lines) + "\n"


def overlay_install_cmd(pip_cmd, target, requirements):
    """The only pip invocation the agent makes (PyPI only, hashes required, no deps)."""
    return [
        *pip_cmd,
        "install",
        "--isolated",
        "--disable-pip-version-check",
        "--no-input",
        "--no-deps",
        "--no-cache-dir",
        "--no-compile",
        "--only-binary=:all:",
        "--require-hashes",
        "--index-url",
        PYPI_INDEX,
        "--target",
        str(target),
        "-r",
        str(requirements),
    ]


def overlay_top_level(root):
    """Importable top-level names pip put in the overlay (packages, modules, extensions)."""
    names = set()
    for p in Path(root).iterdir():
        n = p.name
        if p.is_dir() and n.isidentifier():
            names.add(n)
        elif p.is_file() and n.endswith((".py", ".so")) and n.split(".")[0].isidentifier():
            names.add(n.split(".")[0])
    return sorted(names - {"bin"})


def tree_sha256(root):
    """sha256 over (relative path, file sha256) of every regular file, sorted."""
    h = hashlib.sha256()
    root = Path(root)
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink():
            h.update(f"{p.relative_to(root).as_posix()}\0{sha_file(p)}\n".encode())
    return h.hexdigest()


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


def wrapper_pth_text(runtime_sp, overlay=None):
    """The wrapper's ``.pth``: the shared runtime site-packages first (``site.addsitedir``, so its
    own ``.pth`` files are processed exactly as in the runtime venv), then the overlay."""
    lines = [f"import site; site.addsitedir({str(runtime_sp)!r})"]
    if overlay is not None:
        lines.append(str(overlay))
    return "\n".join(lines) + "\n"


def build_venv_wrapper(wrapper, evenv, overlay=None, site_packages=None):
    """A pod-local venv at ``wrapper`` that runs the runtime ``evenv``'s base interpreter with
    the runtime's packages, then ``overlay``'s, on ``sys.path`` (regardless of PYTHONPATH).
    ``site_packages`` (the b0 container-disk copy) replaces the evenv's own on that path.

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
            raise RuntimeError(f"{wrapper} exists and is not an FRP-v4 venv wrapper")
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
    pth = wrapper_pth_text(used_sp, overlay)
    (own_sp / WRAPPER_PTH).write_text(pth)
    make_readonly(wrapper)
    return {
        "dir": str(wrapper),
        "runtime_venv": str(evenv),
        "runtime_site_packages": str(used_sp),
        "runtime_site_packages_source": str(sp),
        "overlay": None if overlay is None else str(overlay),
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
    req.add_header("User-Agent", "rpf-frp4-agent/1.0")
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
        overlay_pins=OVERLAY_PINS,
        pip_cmd=None,
        overlay_verify_code=OVERLAY_VERIFY_CODE,
        supervise_probe_argv=SUPERVISE_PROBE_ARGV,
        spawn_children=None,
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
        self.art = self.root / "frp-v4" / "artifacts"
        self.study = self.art / STUDY_ID
        self.pod_name = self.plan["pod_name"]
        self.pod_dir = self.study / "pods" / self.pod_name
        self.token_sha = token_sha
        self.python_cmd = list(python_cmd or [str(self.mac_venv / "bin" / "python")])
        self.probe_code = probe_code
        self.overlay_pins = validate_overlay_pins(overlay_pins)
        self.pip_cmd = list(pip_cmd or [*self.python_cmd, "-m", "pip"])
        self.overlay_verify_code = overlay_verify_code
        self.overlay = self.work / "overlay"
        self.supervise_probe_argv = list(supervise_probe_argv)
        self.spawn_children_override = spawn_children  # tests only; None = spawn_children()
        self.evenv = None  # the runtime venv on the volume (set by setup_runtime)
        self.runtime_local = self.work / LOCAL_RUNTIME  # b0: its site-packages, local copy
        self.runtime_sp = None  # the site-packages every process imports (set by setup_runtime)
        self.overlay_want = []  # the pins b2 installed into the overlay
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
        self.tasks = {}
        for t in self.plan["tasks"]:
            self.tasks[t["id"]] = dict(
                t, state="pending", rc=None, started=None, ended=None, seconds=None, log=None
            )
        self.order = [t["id"] for t in self.plan["tasks"]]
        self.procs = {}
        self.handles = {}
        self.all_finished_at = None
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
                "boot_id": self.boot,
                "updated_epoch": self.clock(),
                "setup": json.loads(json.dumps(self.setup)),
                "governance": {"declared": dict(self.gov), "placed": dict(self.gov_placed)},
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
            if self.order:
                self.setup["steps"]["overlay"] = self.setup_overlay()
                self.setup["steps"]["supervise_probe"] = self.setup_supervise_probe()
            else:  # a fetch pod runs no Python task: nothing needs the overlay
                skipped = {"status": "skipped", "why": "no tasks (fetch pod)"}
                self.setup["steps"]["overlay"] = dict(skipped)
                self.setup["steps"]["supervise_probe"] = dict(skipped)
            self.setup["steps"]["checkpoints"] = self.setup_checkpoints()
            self.setup["steps"]["artifacts"] = self.setup_artifacts()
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
        wrapper = build_venv_wrapper(  # runtime only until b2
            self.mac_venv, self.evenv, site_packages=self.runtime_sp
        )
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
        self.versions = versions
        return {
            "status": "ok",
            "venv_wrapper": wrapper,
            "versions": versions,
            "runtime_id": rid,
            "local_copy": local,
        }

    def _run(self, cmd, env, what, deadline):
        """One overlay subprocess: cwd = an empty dir (``-c`` / ``-m`` prepend the cwd to
        sys.path), timeout = what is left of the overlay's single time budget."""
        left = deadline - time.monotonic()
        if left <= 5:
            raise RuntimeError(f"overlay budget {OVERLAY_TIMEOUT}s exhausted before {what}")
        cwd = self.work / "cwd"
        cwd.mkdir(exist_ok=True)
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=left, cwd=str(cwd))
        if r.returncode != 0:
            raise RuntimeError(f"{what} rc={r.returncode}: {r.stderr[-300:]}")
        return r.stdout

    def _run_json(self, cmd, env, what, deadline):
        return json.loads(self._run(cmd, env, what, deadline).strip().splitlines()[-1])

    def setup_overlay(self):
        """b2: the pinned TensorBoard overlay (fail closed; see the module docstring)."""
        t0 = time.monotonic()
        deadline = min(t0 + OVERLAY_TIMEOUT, self.setup_deadline)
        present = self._run_json(
            [*self.python_cmd, "-c", DISTS_CODE], self.base_env(), "runtime dist listing", deadline
        )
        present = {norm_dist(k): v for k, v in present.items()}
        want = [row for row in self.overlay_pins if norm_dist(row[0]) not in present]
        skipped = {
            n: {"runtime": present[norm_dist(n)], "pin": v}
            for n, v, _ in self.overlay_pins
            if norm_dist(n) in present
        }
        if self.overlay.exists():
            make_writable(self.overlay)
            shutil.rmtree(self.overlay)
        self.overlay.mkdir(parents=True)
        req = self.work / "overlay.requirements.txt"
        req.write_text(overlay_requirements(want))
        freeze = ""
        if want:
            cmd = overlay_install_cmd(self.pip_cmd, self.overlay, req)
            self._run(cmd, self.base_env(), "overlay pip install", deadline)
            cmd = [*self.pip_cmd, "freeze", "--isolated", "--all", "--path", str(self.overlay)]
            freeze = self._run(cmd, self.base_env(), "overlay pip freeze", deadline)
        got = {}
        for line in freeze.splitlines():
            if line.strip():
                name, sep, version = line.strip().partition("==")
                if not sep:
                    raise RuntimeError(f"overlay freeze line not pinned: {line[:120]!r}")
                got[norm_dist(name)] = version
        expect = {norm_dist(n): v for n, v, _ in want}
        if got != expect:
            raise RuntimeError(
                f"overlay freeze {sorted(got.items())} != pins {sorted(expect.items())}"
            )
        tops = overlay_top_level(self.overlay)
        entries = sorted(os.listdir(self.overlay))
        if {norm_dist(re.split(r"[-.]", n)[0]) for n in entries} & set(OVERLAY_FORBIDDEN):
            raise RuntimeError(f"overlay contains numpy / torch: {entries}")
        if {"sitecustomize", "usercustomize"} & set(tops):  # would run at interpreter start
            raise RuntimeError(f"overlay contains sitecustomize / usercustomize: {tops}")
        if tops:  # the runtime precedes the overlay: a clash would leave the overlay copy unused
            shadow = self._run_json(
                [*self.python_cmd, "-c", SHADOW_CODE, *tops],
                self.base_env(),
                "overlay shadow check",
                deadline,
            )
            if shadow:
                raise RuntimeError(f"overlay would shadow runtime modules: {shadow}")
        make_readonly(self.overlay)
        tree = tree_sha256(self.overlay)
        wrapper = build_venv_wrapper(
            self.mac_venv, self.evenv, self.overlay, site_packages=self.runtime_sp
        )
        info = self._run_json(
            [*self.python_cmd, "-c", self.overlay_verify_code],
            self.task_env(),
            "overlay probe",
            deadline,
        )
        self.overlay_want = list(want)
        self.check_layout(info, "overlay probe")
        return {
            "status": "ok",
            "dir": str(self.overlay),
            "pins": [f"{n}=={v}" for n, v, _ in want],
            "all_pins_sha256": hashlib.sha256(
                overlay_requirements(self.overlay_pins).encode()
            ).hexdigest(),
            "requirements_sha256": sha_file(req),
            "skipped_present": skipped,
            "freeze": freeze,
            "freeze_sha256": hashlib.sha256(freeze.encode()).hexdigest(),
            "tree_sha256": tree,
            "top_level": tops,
            "probe": info,
            "venv_wrapper": wrapper,
            "seconds": round(time.monotonic() - t0, 3),
        }

    def check_layout(self, info, what):
        """A probe child's report must show the runtime / overlay layout (fail closed): prefix =
        the wrapper, numpy / torch from the b0 local runtime copy at the probed versions (never
        the overlay, never the volume), that copy before the overlay on sys.path, TensorBoard at
        the pinned version from the overlay when b2 installed it (else the runtime copy), an
        event written."""
        sp = self.runtime_sp
        if os.path.realpath(str(info.get("prefix"))) != os.path.realpath(self.mac_venv):
            raise RuntimeError(f"{what}: sys.prefix {info.get('prefix')} is not the wrapper")
        files = info.get("files") or {}
        for k in ("torch", "numpy"):
            if info.get(k) != (self.versions or {}).get(k):
                raise RuntimeError(f"{what}: {k} {info.get(k)} != runtime {self.versions}")
            if (
                not under(files.get(k), self.runtime_sp)
                or under(files.get(k), self.overlay)
                or under(files.get(k), self.root)
            ):
                raise RuntimeError(f"{what}: {k} not imported from the local runtime: {files}")
        path = [os.path.realpath(str(p)) for p in info.get("path") or []]
        rsp, ovl = os.path.realpath(sp), os.path.realpath(self.overlay)
        if rsp not in path or ovl not in path or path.index(rsp) > path.index(ovl):
            raise RuntimeError(f"{what}: sys.path lacks runtime-then-overlay: {path}")
        tb_in_overlay = any(norm_dist(n) == "tensorboard" for n, _v, _h in self.overlay_want)
        if not under(files.get("tensorboard"), self.overlay if tb_in_overlay else self.runtime_sp):
            raise RuntimeError(f"{what}: tensorboard imported from {files.get('tensorboard')}")
        if info.get("tensorboard") != OVERLAY_TENSORBOARD or not info.get("events"):
            raise RuntimeError(f"{what}: tensorboard failed: {info}")

    def setup_supervise_probe(self):
        """b3: children launched exactly like hazard / training (``supervise.child_env``) must
        import the training stack and run ``apex_train.py --help`` (fail closed)."""
        t0 = time.monotonic()
        timeout = min(SUPERVISE_PROBE_TIMEOUT, self.setup_left("supervise probe"))
        proc = subprocess.Popen(
            [*self.python_cmd, *self.supervise_probe_argv, *self.spawn_probe_args()],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            text=True,
            env=self.task_env(),
            cwd=str(self.repo),
            start_new_session=True,  # its children share the group: one killpg ends them all
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.communicate()
            raise RuntimeError(f"supervise probe timed out after {timeout:.0f}s")
        if proc.returncode != 0:
            raise RuntimeError(f"supervise probe rc={proc.returncode}: {stderr[-400:]}")
        out = json.loads(stdout.strip().splitlines()[-1])
        want_py = str(self.mac_venv / "bin" / "python")
        if out.get("python") != want_py:
            raise RuntimeError(f"supervise probe python {out.get('python')} != {want_py}")
        if os.path.realpath(str(out.get("child_pythonpath"))) != os.path.realpath(self.repo):
            raise RuntimeError(f"supervise probe child PYTHONPATH {out.get('child_pythonpath')}")
        for name in ("import", "apex_help"):
            child = out.get(name) or {}
            if child.get("rc") != 0:
                raise RuntimeError(
                    f"supervise probe {name} rc={child.get('rc')}: "
                    f"{str(child.get('stderr_tail'))[-300:]}"
                )
        if "usage:" not in str(out["apex_help"].get("stdout_head")):
            raise RuntimeError("supervise probe: apex_train.py --help printed no usage")
        info = out["import"].get("report") or {}
        if info.get("executable") != want_py:
            raise RuntimeError(f"supervise probe child executable {info.get('executable')}")
        if os.path.realpath(str(info.get("env_pythonpath"))) != os.path.realpath(self.repo):
            raise RuntimeError(f"supervise probe import child saw PYTHONPATH {info}")
        if not info.get("apex_learner"):
            raise RuntimeError("supervise probe: src.training.apex_learner not imported")
        self.check_layout(info, "supervise probe")
        spawn = self.check_spawn(out.get("spawn"))
        return {
            "status": "ok",
            "report": out,
            "spawn": spawn,
            "seconds": round(time.monotonic() - t0, 3),
        }

    def spawn_children(self):
        """Actor-like children of the b3 spawn check: one run's actors + buffer process, or the
        pod's slot pool when larger (capped)."""
        if self.spawn_children_override is not None:
            return int(self.spawn_children_override)
        return max(SPAWN_PROBE_MIN_CHILDREN, min(self.pool, SPAWN_PROBE_MAX_CHILDREN))

    def spawn_probe_args(self):
        return [
            "--spawn-children",
            str(self.spawn_children()),
            "--forbid-prefix",
            os.path.realpath(self.root),
        ]

    def check_spawn(self, row):
        """b3 spawn check (fail closed): every actor-like child answered, none imported anything
        from the volume, the slowest answered within ``SPAWN_FIRST_ANSWER_LIMIT``."""
        row = row or {}
        if row.get("rc") != 0:
            raise RuntimeError(
                f"supervise probe spawn rc={row.get('rc')}: {str(row.get('stderr_tail'))[-300:]}"
            )
        rep = row.get("report") or {}
        n = self.spawn_children()
        rows = rep.get("rows") or []
        if rep.get("children") != n or rep.get("answered") != n or len(rows) != n:
            raise RuntimeError(f"supervise probe spawn: {rep.get('answered')}/{n} answered")
        for r in rows:
            if not r.get("ok"):
                raise RuntimeError(f"supervise probe spawn child failed: {r.get('error')}")
            if r.get("forbidden_count"):
                raise RuntimeError(
                    f"supervise probe spawn child imported from the volume: {r.get('forbidden')}"
                )
            if not under(r.get("torch"), self.runtime_sp):
                raise RuntimeError(f"supervise probe spawn child torch from {r.get('torch')}")
        worst = max(float(r["latency_seconds"]) for r in rows)
        if worst > SPAWN_FIRST_ANSWER_LIMIT:
            raise RuntimeError(
                f"supervise probe spawn: slowest of {n} actor-like children answered after "
                f"{worst:.1f}s > {SPAWN_FIRST_ANSWER_LIMIT:.0f}s (apex heartbeat limit 30s)"
            )
        return {
            "children": n,
            "max_latency_seconds": worst,
            "limit_seconds": SPAWN_FIRST_ANSWER_LIMIT,
            "latencies": [r["latency_seconds"] for r in rows],
        }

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
        dest = self.study / self.gov[sha]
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
        env = self.base_env()
        if tid is not None:
            env["FRP_V4_TASK_ID"] = str(tid)  # podenv.platform_record -> platform.task_id
        env.update(
            {
                "FRP_V4_PLATFORM": self.plan["platform"],
                "FRP_V4_COMMIT": self.plan["commit"],
                "FRP_V4_ARCHIVE_SHA256": self.plan["archive_sha256"],
                "FRP_V4_TREE_MANIFEST": str(self.manifest),
                "FRP_V4_SLOT_ROOT": str(self.slot_root),
                "FRP_V4_SLOT_POOL": str(self.pool),
                "FRP_V4_STOP_FILE": str(self.stop_file),
                "FRP_V4_SOFT_DEADLINE_EPOCH": str(int(self.soft)),
                "FRP_V4_POD_ID": str(self.env.get("RUNPOD_POD_ID") or ""),
                "FRP_V4_POD_NAME": self.pod_name,
                "FRP_V4_CPU_MODEL": self.cpu,
                "FRP_V4_LANE": self.plan["lane"],
                "PYTHONDONTWRITEBYTECODE": "1",
                "SNAKE_DQN_DEVICE": "cpu",
                "OMP_NUM_THREADS": THREADS,
                "MKL_NUM_THREADS": THREADS,
                "OPENBLAS_NUM_THREADS": THREADS,
                # the repo only (as supervise.child_env): the wrapper venv's .pth puts the
                # runtime, then the overlay, on sys.path for every process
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
            if block:
                for tid in pending:
                    self.finish(tid, block)
                    changed = True
            elif state == "ready":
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
                "hard_deadline_epoch": self.hard,
                "soft_deadline_epoch": self.soft,
                "self_delete_epoch": self.self_delete_at,
                "done_grace_seconds": self.done_grace,
                "hold_until": self.hold_until,
                "pool": self.pool,
                "used_slots": self.used_slots(),
                "counts": counts,
                "all_finished": self.all_finished_at is not None,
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
            return self._send(404, {"error": "not found"})

        def log_message(self, *args):
            pass

    return Handler


def main():
    env = os.environ
    try:
        agent = Agent(
            json.loads(env.get("FRP4_POD_PLAN_JSON") or "{}"),
            volume_root=env.get("FRP4_VOLUME_ROOT", "/runpod-volume/rpf"),
            work=env.get("FRP4_WORK", "/r"),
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
