"""FRP-v4 platform contract: how study code knows it runs on a RunPod pod (stdlib only).

The Mac is off AC power, so every real FRP-v4 step runs on RunPod (README, "Platform"). The task
agent (``pods/task_agent.py``) prepares a pod so that the study code runs **unchanged in its
paths**:

* the git archive of the ratified commit is extracted read-only at ``/r/repo`` (``spec.REPO``);
  the agent writes ``FRP_V5S2_TREE_MANIFEST`` (``{"files": {relative path: sha256}}``, from the
  archive members, before anything runs);
* ``/Users/josenunez/Projects/ml/snake-dqn-artifacts`` is a symlink to the study's artifact tree
  on the private network volume, so outputs land at the Mac's absolute paths and pull back 1:1;
* ``/Users/josenunez/Projects/ml/snake-dqn/saved_snakes/<name>`` are copies of the volume's
  content-addressed checkpoints (sha256-verified), ``.../snake-dqn/venv`` a pod-local venv
  wrapper of the seeded runtime venv whose site-packages adds the runtime's, then the FRP-v4
  overlay's, packages for every process whatever its ``PYTHONPATH`` (so ``spec.PYTHON`` and
  ``dev_screen.DEFAULT_CHECKPOINT_DIR`` resolve, and ``supervise.child_env`` children see
  TensorBoard).

What changes on a pod (``common`` asks this module):

* ``git_state``: the commit and archive sha256 come from the agent's env; there is no ``.git``.
  ``code_dirty_paths`` compares the extracted tree with the manifest (fail closed).
* the compute guard: AC / lid / thermal do not apply; a task is guard-stopped when the pod's soft
  deadline has passed or the runner raised the stop flag (balance stop, operator stop). A guard
  stop reruns fresh (FRP-v3's attempt rule), so a pod ending never uses the one recovery.
* slots: pod-local flock files (``FRP_V5S2_SLOT_ROOT``, pool ``FRP_V5S2_SLOT_POOL``).
* the training wall cap is the pod one (``spec.TRAIN_WALL_CAP_SECONDS_POD``).

Environment (set by the agent for every task; never secrets)::

    FRP_V5S2_PLATFORM            runpod-pod | runpod-serverless   (absent = mac)
    FRP_V5S2_COMMIT              40-hex commit of the archive
    FRP_V5S2_ARCHIVE_SHA256      sha256 of the git archive the agent verified
    FRP_V5S2_TREE_MANIFEST       path of the manifest JSON
    FRP_V5S2_SLOT_ROOT           directory of the pod-local slot lock files
    FRP_V5S2_SLOT_POOL           number of slots on this pod (vCPU // 2)
    FRP_V5S2_STOP_FILE           its existence guard-stops every task (contents = reason)
    FRP_V5S2_SOFT_DEADLINE_EPOCH after it every task is guard-stopped
    FRP_V5S2_POD_ID / FRP_V5S2_POD_NAME / FRP_V5S2_CPU_MODEL / FRP_V5S2_LANE /
    FRP_V5S2_TASK_ID            recorded
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

PLATFORM_ENV = "FRP_V5S2_PLATFORM"
COMMIT_ENV = "FRP_V5S2_COMMIT"
ARCHIVE_SHA_ENV = "FRP_V5S2_ARCHIVE_SHA256"
MANIFEST_ENV = "FRP_V5S2_TREE_MANIFEST"
SLOT_ROOT_ENV = "FRP_V5S2_SLOT_ROOT"
SLOT_POOL_ENV = "FRP_V5S2_SLOT_POOL"
STOP_FILE_ENV = "FRP_V5S2_STOP_FILE"
SOFT_DEADLINE_ENV = "FRP_V5S2_SOFT_DEADLINE_EPOCH"
RECORD_ENVS = (
    "FRP_V5S2_POD_ID",
    "FRP_V5S2_POD_NAME",
    "FRP_V5S2_CPU_MODEL",
    "FRP_V5S2_LANE",
    "FRP_V5S2_TASK_ID",
)
MAC = "mac"
CLOUD_PLATFORMS = ("runpod-pod", "runpod-serverless")
PLATFORMS = (MAC, *CLOUD_PLATFORMS)

# The Mac paths the agent mirrors on a pod (spec and dev_screen hard-code them).
MAC_ARTIFACTS = Path("/Users/josenunez/Projects/ml/snake-dqn-artifacts")
MAC_MAIN_CHECKOUT = Path("/Users/josenunez/Projects/ml/snake-dqn")
MAC_CHECKPOINT_DIR = MAC_MAIN_CHECKOUT / "saved_snakes"
MAC_VENV = MAC_MAIN_CHECKOUT / "venv"
# Numerics env of every cloud task (FRP-v3's validated x86 settings, the G1 evidence's).
NUMERICS_ENV = {"MKL_CBWR": "COMPATIBLE", "ATEN_CPU_CAPABILITY": "avx2", "PYTHONHASHSEED": "0"}
# Files the manifest check ignores (bytecode is never written: PYTHONDONTWRITEBYTECODE=1).
IGNORED_SUFFIXES = (".pyc",)


class PlatformError(RuntimeError):
    """The cloud environment is incomplete or inconsistent (fail closed)."""


def platform(env: Optional[Mapping[str, str]] = None) -> str:
    env = os.environ if env is None else env
    value = str(env.get(PLATFORM_ENV, MAC) or MAC)
    if value not in PLATFORMS:
        raise PlatformError(f"{PLATFORM_ENV}={value!r} is not one of {PLATFORMS}")
    return value


def on_cloud(env: Optional[Mapping[str, str]] = None) -> bool:
    return platform(env) in CLOUD_PLATFORMS


def _required(name: str, env: Mapping[str, str]) -> str:
    value = env.get(name)
    if not value:
        raise PlatformError(f"cloud task without {name}")
    return str(value)


def cloud_commit(env: Optional[Mapping[str, str]] = None) -> str:
    env = os.environ if env is None else env
    commit = _required(COMMIT_ENV, env)
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise PlatformError(f"{COMMIT_ENV} is not a 40-hex commit")
    return commit


def platform_record(env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """What every intent records about where it ran."""
    env = os.environ if env is None else env
    name = platform(env)
    if name == MAC:
        return {"platform": MAC}
    row: Dict[str, Any] = {
        "platform": name,
        "commit": env.get(COMMIT_ENV),
        "archive_sha256": env.get(ARCHIVE_SHA_ENV),
        "slot_pool": env.get(SLOT_POOL_ENV),
        "soft_deadline_epoch": env.get(SOFT_DEADLINE_ENV),
    }
    for key in RECORD_ENVS:
        row[key.lower().replace("frp_v4_", "")] = env.get(key)
    for key, value in NUMERICS_ENV.items():
        row[f"env_{key}"] = env.get(key)
    return row


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_problems(repo: Path, env: Optional[Mapping[str, str]] = None) -> List[str]:
    """Dirty paths of a cloud checkout: every manifest file must exist with its sha256, and no
    extra ``*.py`` / ``*.yaml`` / ``*.json`` / ``*.md`` file may exist under ``src``, ``research``
    or ``configs``. Any problem reading the manifest is itself reported (fail closed)."""
    env = os.environ if env is None else env
    try:
        manifest = json.loads(Path(_required(MANIFEST_ENV, env)).read_text(encoding="utf-8"))
        files: Mapping[str, str] = manifest["files"]
        if manifest.get("archive_sha256") != env.get(ARCHIVE_SHA_ENV):
            return ["manifest archive sha256 differs from the agent's"]
    except (OSError, ValueError, KeyError, PlatformError) as exc:
        return [f"tree manifest unreadable: {exc}"]
    repo = Path(repo)
    problems: List[str] = []
    for rel, sha in sorted(files.items()):
        path = repo / rel
        if not path.is_file():
            problems.append(f"missing {rel}")
        elif sha256_file(path) != sha:
            problems.append(f"modified {rel}")
    for top in ("src", "research", "configs"):
        base = repo / top
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix in IGNORED_SUFFIXES:
                continue
            if path.suffix not in (".py", ".yaml", ".json", ".md"):
                continue
            rel = str(path.relative_to(repo))
            if rel not in files:
                problems.append(f"untracked {rel}")
    return problems


def cloud_guard_state(
    env: Optional[Mapping[str, str]] = None, now: Optional[float] = None
) -> Dict[str, Any]:
    """The pod guard in ``common.guard_state``'s shape (``power_ok`` carries the pod stop)."""
    env = os.environ if env is None else env
    now = time.time() if now is None else float(now)
    reasons: List[str] = []
    stop = env.get(STOP_FILE_ENV)
    if not stop:
        reasons.append(f"no {STOP_FILE_ENV} configured (fail closed)")
    elif Path(stop).exists():
        try:
            text = Path(stop).read_text(encoding="utf-8").strip()[:200]
        except OSError:
            text = "unreadable"
        reasons.append(f"pod stop flag raised: {text or 'no reason given'}")
    try:
        deadline = float(_required(SOFT_DEADLINE_ENV, env))
        if now >= deadline:
            reasons.append(f"pod soft deadline {deadline:.0f} passed")
    except (PlatformError, ValueError) as exc:
        reasons.append(f"soft deadline unreadable: {exc}")
    ok = not reasons
    return {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        "platform": platform(env),
        "ac_power": None,
        "lid_open": None,
        "power_ok": ok,
        "thermal_reasons": [],
        "thermal_ok": True,
        "ok": ok,
        "pod_stop_reasons": reasons,
    }


def slot_files(env: Optional[Mapping[str, str]] = None) -> List[Path]:
    env = os.environ if env is None else env
    root = Path(_required(SLOT_ROOT_ENV, env))
    pool = int(_required(SLOT_POOL_ENV, env))
    if pool < 1:
        raise PlatformError(f"{SLOT_POOL_ENV} must be >= 1")
    root.mkdir(parents=True, exist_ok=True)
    paths = [root / f"slot-{i:02d}.lock" for i in range(pool)]
    for path in paths:
        path.touch(exist_ok=True)
    return paths


def acquire_cloud_slots(
    count: int, timeout: float, env: Optional[Mapping[str, str]] = None
) -> List[Any]:
    """Hold ``count`` pod-local slot locks (first free in order) or raise ``TimeoutError``."""
    paths = slot_files(env)
    if not 1 <= int(count) <= len(paths):
        raise ValueError(f"slot count must be 1..{len(paths)} on this pod")
    started = time.monotonic()
    while True:
        held: List[Any] = []
        for path in paths:
            handle = path.open("r")
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            held.append(handle)
            if len(held) == int(count):
                return held
        release_cloud_slots(held)
        if time.monotonic() - started > float(timeout):
            raise TimeoutError(f"{count} pod slot(s) unavailable for {timeout:.0f} s")
        time.sleep(0.5)


def release_cloud_slots(handles: Sequence[Any]) -> None:
    for handle in handles:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()
