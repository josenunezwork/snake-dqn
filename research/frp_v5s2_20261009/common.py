"""Shared helpers: create-only JSON, hashing, git state, power/lid/thermal guard, slots,
the time box and the attempt rule (guard reruns vs the one mechanical recovery).

FRP-v5-S copy of ``research/frp_v5h_20261008/common.py`` (itself FRP-v3's) bound to this
package's ``spec``. On a RunPod pod (``podenv``) the git state, the clean-tree check, the compute
guard and the slots come from the pod contract instead of git / pmset / ioreg / the Mac slot
pool."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from research.frp_v5s2_20261009 import podenv, spec


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    """Replace non-finite floats with ``None`` (the writer uses ``allow_nan=False``)."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def write_new_json(path: str | Path, value: Any) -> None:
    """Create-only JSON write (refuses to overwrite)."""
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(json_safe(value), stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


# ----------------------------------------------------------------- mix frequency checks
# Expected scripted opponent slots per sampled episode: (0 + 5 + 2) / 3 for 5 opponent slots.
SCRIPTED_SLOTS_MEAN = sum(spec.SCRIPTED_SLOTS_PER_EPISODE[m] for m in spec.MIXES) / 3.0
SCRIPTED_SLOTS_VAR = (
    sum(spec.SCRIPTED_SLOTS_PER_EPISODE[m] ** 2 for m in spec.MIXES) / 3.0 - SCRIPTED_SLOTS_MEAN**2
)


def share_problems(counts: Mapping[str, int], sigma: float = spec.F6_SIGMA) -> List[str]:
    """Mix shares more than ``sigma`` binomial sigmas from 1/3 (empty = equal probability)."""
    total = sum(int(v) for v in counts.values())
    if total <= 0:
        return ["no draws"]
    spread = sigma * math.sqrt((1 / 3) * (2 / 3) / total)
    problems = []
    for mix in spec.MIXES:
        share = int(counts.get(mix, 0)) / total
        if abs(share - 1 / 3) > spread:
            problems.append(f"mix {mix!r} share {share:.4f} is outside 1/3 +- {spread:.4f}")
    return problems


def scripted_slot_problems(
    mean_slots: float, draws: int, sigma: float = spec.F6_SIGMA
) -> List[str]:
    """The mean scripted opponent slots per episode vs 7/3 (0, 5, 2 per mix) within sigma."""
    spread = sigma * math.sqrt(SCRIPTED_SLOTS_VAR / max(int(draws), 1))
    if abs(float(mean_slots) - SCRIPTED_SLOTS_MEAN) > spread:
        return [
            f"mean scripted slots {mean_slots:.4f} is outside {SCRIPTED_SLOTS_MEAN:.4f} +- "
            f"{spread:.4f}"
        ]
    return []


def git_state() -> Dict[str, Any]:
    if podenv.on_cloud():
        dirty = code_dirty_paths()
        return {
            "commit": podenv.cloud_commit(),
            "dirty_paths": "\n".join(dirty),
            "source": "pod git archive (podenv)",
            "archive_sha256": os.environ.get(podenv.ARCHIVE_SHA_ENV),
        }

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(spec.REPO), *args], capture_output=True, text=True, check=False
        ).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "dirty_paths": run("status", "--porcelain")}


def code_dirty_paths() -> List[str]:
    """Tracked changes anywhere plus untracked files under ``src/`` and this package.

    A run imports this checkout's code (``spec.REPO``), so either kind would make the
    recorded commit an incomplete description of the code that ran. Fails closed (a git
    error is reported as a dirty path).
    """

    def porcelain(*args: str) -> List[str]:
        done = subprocess.run(
            ["git", "-C", str(spec.REPO), "status", "--porcelain", *args],
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            return [f"git status failed: {done.stderr.strip()}"]
        return [line for line in done.stdout.splitlines() if line.strip()]

    if podenv.on_cloud():
        return sorted(set(podenv.tree_problems(spec.REPO)))
    package = str(spec.HERE.relative_to(spec.REPO))
    paths = porcelain("--untracked-files=no") + porcelain("--", "src", package)
    return sorted(set(paths))


# ----------------------------------------------------------------- time box
def time_box_refusal(now: Optional[datetime] = None) -> Optional[str]:
    """``None`` before the time box ends, else the refusal reason."""
    now = now or datetime.now(timezone.utc)
    end = spec.time_box_end()
    if now >= end:
        return (
            f"the FRP-v5-S time box ended at {end.isoformat()} "
            "(operational: the study is INCOMPLETE and the owner decides)"
        )
    return None


# ----------------------------------------------------------------- attempts
# Status of one attempt directory: "ok", "failed", "guard_stopped", "incomplete" (no
# result.json and no live driver) or "running" (no result.json, its driver pid is alive).
ATTEMPT_PREFIX = "recovery-"
NON_GUARD_FAILURES = ("failed", "incomplete")


class AttemptRefused(RuntimeError):
    """A new attempt is not allowed by the attempt rule."""


def attempt_dirs(base: Path) -> List[Path]:
    """``base`` then ``base/recovery-1``, ``-2``, ... (contiguous, existing ones only)."""
    base = Path(base)
    if not base.exists():
        return []
    out = [base]
    index = 1
    while (base / f"{ATTEMPT_PREFIX}{index}").exists():
        out.append(base / f"{ATTEMPT_PREFIX}{index}")
        index += 1
    return out


def pid_alive(pid: Any) -> bool:
    """Whether a process with ``pid`` exists (signal 0: a check, nothing is sent)."""
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, ValueError, TypeError):
        return False
    except PermissionError:
        return True
    return True


GUARD_STOP_MARKER = "GUARD_STOP.json"  # written by the pod agent on a stop flag / hard deadline


def pod_guard_stop_marker(pod_name: Any) -> Optional[Path]:
    """``<study>/pods/<pod>/GUARD_STOP.json`` if the attempt's pod recorded a guard stop."""
    if not pod_name or "/" in str(pod_name) or str(pod_name).startswith("."):
        return None
    path = spec.PODS_ROOT / str(pod_name) / GUARD_STOP_MARKER
    return path if path.is_file() else None


def marker_covers(platform: Mapping[str, Any], created_utc: Any) -> bool:
    """The attempt's pod recorded a guard stop that covers THIS attempt: its task id is in the
    marker's ``running`` list and the attempt started before the marker (fail closed: anything
    missing or unreadable means not covered)."""
    path = pod_guard_stop_marker(platform.get("pod_name"))
    task = platform.get("task_id")
    if path is None or not task:
        return False
    try:
        marker = read_json(path)
        started = datetime.fromisoformat(str(created_utc)).timestamp()
        return str(task) in [str(t) for t in marker.get("running") or []] and started < float(
            marker["epoch"]
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _unfinished(path: Path) -> str:
    """An attempt without ``result.json``: ``running`` (its driver lives), ``guard_stopped`` (its
    pod recorded a stop flag / hard-deadline kill: rerun fresh, not a failure) or ``incomplete``.

    On RunPod the driver PID is meaningful only on the pod that wrote the intent (a PID can be
    reused on another pod): a PID is checked only when the intent's pod id equals this
    process's pod id (or both are absent, i.e. the Mac)."""
    intent = Path(path) / "intent.json"
    if intent.is_file():
        try:
            row = read_json(intent)
        except (OSError, ValueError):
            row = {}
        platform = row.get("platform") or {}
        if marker_covers(platform, row.get("created_utc")):
            return "guard_stopped"
        here = os.environ.get("FRP_V5S2_POD_ID") or None
        same_host = (platform.get("pod_id") or None) == here
        pid = row.get("driver_pid")
        if same_host and pid is not None and int(pid) != os.getpid() and pid_alive(pid):
            return "running"
    return "incomplete"


def run_attempt_status(path: Path) -> str:
    """A training/extension attempt: ``result.json``'s ``status`` (ok/failed/guard_stopped)."""
    result = Path(path) / "result.json"
    if not result.is_file():
        return _unfinished(path)
    status = str(read_json(result).get("status"))
    return status if status in ("ok", "failed", "guard_stopped") else "failed"


def check_attempt_status(path: Path) -> str:
    """A fidelity-check attempt: ``pass`` -> ok, ``guard_stopped`` -> guard_stopped."""
    result = Path(path) / "result.json"
    if not result.is_file():
        return _unfinished(path)
    row = read_json(result)
    if row.get("pass") is True:
        return "ok"
    return "guard_stopped" if row.get("guard_stopped") else "failed"


def attempt_summary(base: Path, status_of: Callable[[Path], str]) -> Dict[str, Any]:
    """Every attempt's status, the latest one, and whether the recovery is exhausted."""
    rows = [{"path": str(p), "status": status_of(p)} for p in attempt_dirs(base)]
    failures = sum(r["status"] in NON_GUARD_FAILURES for r in rows)
    latest = rows[-1]["status"] if rows else None
    return {
        "attempts": rows,
        "latest": latest,
        "non_guard_failures": failures,
        "killed": latest != "ok" and failures > spec.MAX_NON_GUARD_FAILURES,
    }


def next_attempt_dir(
    base: Path, status_of: Callable[[Path], str], recovery: bool = False
) -> Tuple[Path, str]:
    """``(directory, kind)`` of the next attempt, or :class:`AttemptRefused`.

    * no attempt yet -> ``base`` (``first``);
    * the latest attempt was stopped by the compute guard (AC, lid, thermal) -> a fresh
      ``recovery-N`` (``guard_rerun``) without using the recovery;
    * the latest attempt failed for any other reason (or never finished) -> a fresh
      ``recovery-N`` (``recovery``) only with ``recovery=True`` and only if no earlier
      attempt failed that way (one mechanical recovery; a second failure is a KILL);
    * an ok or still-running latest attempt, or :data:`spec.MAX_ATTEMPTS` attempts -> refused.
    """
    summary = attempt_summary(base, status_of)
    rows = summary["attempts"]
    if not rows:
        return Path(base), "first"
    latest = summary["latest"]
    if latest == "ok":
        raise AttemptRefused(f"{rows[-1]['path']} is already ok")
    if latest == "running":
        raise AttemptRefused(f"{rows[-1]['path']} is still running (its driver is alive)")
    if len(rows) >= spec.MAX_ATTEMPTS:
        raise AttemptRefused(f"{base} already has {len(rows)} attempts (the limit)")
    target = Path(base) / f"{ATTEMPT_PREFIX}{len(rows)}"
    if latest == "guard_stopped":
        return target, "guard_rerun"
    if summary["killed"]:
        raise AttemptRefused(
            f"{base}: {summary['non_guard_failures']} non-guard failures; the one mechanical "
            "recovery is used up (KILL)"
        )
    if not recovery:
        raise AttemptRefused(
            f"{rows[-1]['path']} is {latest}: inspect it, then retry once with --recovery "
            "(governance: one mechanical recovery)"
        )
    return target, "recovery"


def package_hashes() -> Dict[str, str]:
    """sha256 of this package's source files and configs (recorded in every intent)."""
    files = sorted(
        [p for p in spec.HERE.glob("*.py")]
        + [p for p in (spec.HERE / "pods").glob("*.py")]
        + [spec.PROTOCOL]
        + [p for p in (spec.HERE / "configs").glob("*.yaml")]
    )
    return {str(p.relative_to(spec.REPO)): sha256_file(p) for p in files if p.is_file()}


# ----------------------------------------------------------------- power, lid, thermal
def on_ac_power() -> bool:
    """``pmset -g batt`` reports AC power (fails closed). The census lane's reader."""
    from research.death_census_v8_20261003.census import on_ac_power as census_ac

    return bool(census_ac())


def lid_open() -> bool:
    """The lid is open per ``ioreg`` AppleClamshellState (fails closed). Census reader."""
    from research.death_census_v8_20261003.census import lid_open as census_lid

    return bool(census_lid())


def thermal_reasons() -> List[str]:
    """``pmset -g therm`` reasons (empty = nominal; fails closed on darwin)."""
    from research.compute.thermal_guard import parse_pmset_therm, read_pmset_therm
    from research.compute.thermal_guard import thermal_reasons as reasons_of

    reading = read_pmset_therm()
    if not reading.get("gated"):
        return []
    if not reading.get("available"):
        return [f"pmset_unavailable: {reading.get('error')}"]
    return reasons_of(parse_pmset_therm(reading["text"]))


def guard_state(
    ac_reader: Callable[[], bool] = on_ac_power,
    lid_reader: Callable[[], bool] = lid_open,
    thermal_reader: Callable[[], List[str]] = thermal_reasons,
) -> Dict[str, Any]:
    """One fail-closed reading: ``power_ok`` (AC and lid) and ``thermal_ok`` separately.

    On a pod (``podenv``) the readers do not apply: the pod guard (soft deadline, stop flag)
    is returned in the same shape."""
    if podenv.on_cloud():
        return podenv.cloud_guard_state()

    def safe(reader: Callable[[], Any], fallback: Any) -> Any:
        try:
            return reader()
        except Exception as exc:  # a reader bug must fail closed, not crash the run
            return fallback(exc)

    ac = bool(safe(ac_reader, lambda exc: False))
    lid = bool(safe(lid_reader, lambda exc: False))
    thermal = list(safe(thermal_reader, lambda exc: [f"thermal_reader_error: {exc!r}"]))
    return {
        "utc": utc_now(),
        "ac_power": ac,
        "lid_open": lid,
        "power_ok": ac and lid,
        "thermal_reasons": thermal,
        "thermal_ok": not thermal,
        "ok": ac and lid and not thermal,
    }


def require_guard_ok(state: Mapping[str, Any]) -> Optional[str]:
    """``None`` when the run may start, else the refusal reason."""
    if state.get("platform") in podenv.CLOUD_PLATFORMS:
        reasons = state.get("pod_stop_reasons") or []
        return None if state.get("ok") and not reasons else f"pod guard: {reasons}"
    if not state["ac_power"]:
        return "not on AC power"
    if not state["lid_open"]:
        return "lid is closed (or AppleClamshellState unreadable)"
    if not state["thermal_ok"]:
        return f"thermal guard not ok: {state['thermal_reasons']}"
    return None


@contextlib.contextmanager
def guarded_slots(count: int, timeout: float) -> Iterator[Dict[str, Any]]:
    """Check AC, lid and thermal (fail closed), then hold ``count`` shared slots."""
    state = guard_state()
    refusal = require_guard_ok(state)
    if refusal:
        raise RuntimeError(f"refusing to start: {refusal}")
    slots = acquire_slots(count, timeout)
    state = guard_state()  # re-read: the slot wait may have taken minutes
    refusal = require_guard_ok(state)
    if refusal:
        release_slots(slots)
        raise RuntimeError(f"refusing to start: {refusal}")
    try:
        yield state
    finally:
        release_slots(slots)


def wait_for_guard(poll_seconds: float = 60.0) -> Dict[str, Any]:
    """Block (polling) until AC power, lid and thermal are all ok; return that reading."""
    import time

    announced = None
    while True:
        state = guard_state()
        refusal = require_guard_ok(state)
        if refusal is None:
            return state
        if refusal != announced:
            print(f"[frp-v5s2] waiting for the compute guard: {refusal}", flush=True)
            announced = refusal
        time.sleep(float(poll_seconds))


# ----------------------------------------------------------------- slot locks
def acquire_slots(count: int, timeout: float, pool: int = spec.SLOT_POOL) -> List[Any]:
    """Hold ``count`` shared CPU slot locks (dev_screen's reader; never creates files)."""
    if podenv.on_cloud():
        return podenv.acquire_cloud_slots(int(count), float(timeout))
    from research.apex_safety_20260926 import dev_screen

    return dev_screen.acquire_cpu_slots(spec.SLOT_LOCK_ROOT, int(count), float(timeout), pool=pool)


def release_slots(handles: Sequence[Any]) -> None:
    if podenv.on_cloud():
        podenv.release_cloud_slots(handles)
        return
    from research.apex_safety_20260926 import dev_screen

    dev_screen.release_cpu_slots(handles)


def design_rows(seeds: Sequence[int]) -> List[Dict[str, Any]]:
    """``dev_screen._design_rows`` (strict balanced rosters) plus each row's ``world_index``
    (the seed's position in ``seeds``, which drives the frozen/mixed slot rotation)."""
    from research.apex_safety_20260926 import dev_screen

    position = {int(seed): index for index, seed in enumerate(seeds)}
    return [
        {**row, "world_index": position[int(row["world_seed"])]}
        for row in dev_screen._design_rows(list(seeds))
    ]


def configure_torch(threads: int = 2) -> None:
    import torch

    torch.set_num_threads(int(threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def die(message: str, code: int = 2) -> int:
    print(message, file=sys.stderr)
    return code
