"""Supervised development + pilot controller for the strict challenge (pilot-v1).

Pre-registered scope (docs/research/task_aligned_strict_challenge_preregistration_2026-09-26.md
and protocol.md "Fixed scientific choices for the later strict challenge"): run ONLY the
development stage (48 Apex-only episodes) and the pilot stage (96 paired episodes) of the
strict challenge of ORIGINAL 6102 against Apex, run the independent stdlib audit, write a
closeout, and stop. The final bank, serving episodes, promotion and any retry are never run.

Commands:

* ``prepare`` hashes the pinned inputs and executing source closure and writes the intent once.
* ``run`` admits the intent exactly once and supervises the two numeric stage children and the
  audit child, each in its own process group with wall/RSS/free-RAM watchdogs.
* ``child`` is internal: the supervised numeric stage entry point (nonce + parent pid guarded).

The contract is documented next to this file in ``strict-pilot-contract.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import signal
import stat
import subprocess
import sys
import time
import types
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PACKAGE_RELATIVE = "research/task_aligned_challenger_20260924"
SCHEMA = "task-aligned-strict-pilot/v1"
CLOSEOUT_SCHEMA = "task-aligned-strict-pilot-closeout/v1"
ATTEMPT_ID = "pilot-v1"
STUDY = "task-aligned-strict-challenge-20260926"
STAGES = ("development", "pilot")
MIXES = ("frozen", "scripted", "mixed")
ORIGINAL_6102 = "8d67915ef1ea5dbb0804ffd8bf9874dedb27c95878bacdd5b5e5ae77682aa46f"

STUDY_ROOT = Path("/Users/josenunez/Projects/ml/snake-dqn-artifacts/ongoing-research-20260913")
OUTPUT_ROOT = STUDY_ROOT / STUDY / ATTEMPT_ID
V4_ADMISSION_ROOT = STUDY_ROOT / "task-aligned-bridge-qualification-20260924/admission-v4"
V4_INTENT_SHA256 = "8bda18fb6e276063b958ca3bc4c439d49e28b3bf2523945c2efca2db1a16d66d"
V4_FINAL_SEAL_SHA256 = "90bdbb358aeaf687510da53cc291b9e04652d047ed023ce408cc8f5b3e8dab5f"
V4_SHAKEDOWN_REPORT_RELATIVE = "run/shakedown/output/physical-report.json"
PREREGISTRATION = Path(
    "/Users/josenunez/Projects/ml/snake-dqn/docs/research/"
    "task_aligned_strict_challenge_preregistration_2026-09-26.md"
)
SUPERVISOR_SOURCE = STUDY_ROOT / "apex-scaling-h256-diagnostic/supervise.py"
PYTHON = "/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python"

SOURCE_RELATIVE = tuple(
    f"{PACKAGE_RELATIVE}/{name}"
    for name in (
        "strict_pilot.py",
        "strict_pilot_audit.py",
        "public_artifacts.py",
        "remaining_qualification.py",
        "physical.py",
        "heartbeat.py",
    )
)
AUDIT_RELATIVE = f"{PACKAGE_RELATIVE}/strict_pilot_audit.py"
BOUND_TREES = ("src", "web/backend")
# The executing producer must be the qualified v4 evaluator closure it stamps into
# calibration.json / pilot.json (resolved producer evaluator_source.source_manifest).
QUALIFIED_PREFIXES = ("src/", "web/backend/", "configs/")
QUALIFIED_RESEARCH = tuple(
    f"{PACKAGE_RELATIVE}/{name}"
    for name in (
        "public_artifacts.py",
        "physical.py",
        "heartbeat.py",
        "remaining_qualification.py",
    )
)
CHECKPOINT_CHUNK = 8 * 1024**2

# v4 shakedown completed counters (12 episodes), cross-checked against the sealed
# physical-report.json at prepare time.
SHAKEDOWN_EPISODES = 12
SHAKEDOWN_COUNTERS = {
    "activation_forwards": 0,
    "actor_transition_attempts": 360000,
    "apex_model_constructions": 55,
    "checkpoint_bytes_read": 766193300,
    "checkpoint_bytes_reserved": 766193300,
    "checkpoint_file_opens": 119,
    "checkpoint_loads": 87,
    "checkpoint_read_calls": 9577,
    "checkpoint_saves": 0,
    "episodes": 12,
    "frame_attempts": 60000,
    "frames_completed": 60000,
    "game_constructions": 12,
    "hero_transition_attempts": 19131,
    "lifecycle_frames": 60000,
    "model_constructions": 61,
    "model_forward_rows": 347175,
    "model_forwards": 197175,
    "optimizer_updates": 0,
    "parity_actions": 6,
    "parity_frames": 6,
    "raster_model_constructions": 6,
    "test_cases": 0,
}
HORIZON = 5000
STAGE_EPISODES = {"development": 48, "pilot": 96}
SAFETY_FACTOR_NUMERATOR, SAFETY_FACTOR_DENOMINATOR = 3, 2  # 1.5
EXACT_FRAME_COUNTERS = ("frame_attempts", "frames_completed", "lifecycle_frames")
# Survival-dependent counters that can never exceed frame_attempts (the ledger charges
# int(hero alive) per frame): capped at the physical horizon bound, not the 12-episode
# sample, so a long-surviving hero cannot void the single no-retry attempt.
HORIZON_BOUNDED_COUNTERS = ("hero_transition_attempts",)
FORCED_ZERO_COUNTERS = (
    "optimizer_updates",
    "checkpoint_saves",
    "test_cases",
    "activation_forwards",
    "parity_frames",
    "parity_actions",
)
WALL = {
    "development_seconds": 2400,
    "pilot_seconds": 4800,
    "audit_seconds": 900,
    "handoff_reserve_seconds": 120,
}
RESOURCES = {
    "cpu_intraop_threads": 2,
    "cpu_interop_threads": 1,
    "rss_bytes": 8 * 1024**3,
    "min_available_ram_gib": 9.6,
    "min_available_ram_bytes": int(9.6 * 1024**3),
    "poll_seconds": 1.0,
    "term_grace_seconds": 10.0,
}
MAX_WINDOW_SECONDS = 6 * 3600
MAX_JSON_BYTES = 16 * 1024**2
MAX_SOURCE_BYTES = 4 * 1024**2

OUTCOMES = (
    "DEVELOPMENT_STOP_NONPOSITIVE_REFERENCE",
    "PILOT_STOP_INFEASIBLE_AT_FIXED_MDE",
    "PILOT_PASS_FINAL_NOT_AUTHORIZED",
    "INVALID_STOP",
)
AUDIT_FAILED = "INVALID_STOP_AUDIT_FAILED"
# public_artifacts entry points the controller must never reach.
FORBIDDEN_PRODUCERS = ("build_final_request", "run_serving", "assemble_serving_bundle")


@dataclass(frozen=True)
class Pins:
    """Every external location; tests substitute tmp_path equivalents."""

    v4_admission_root: Path = V4_ADMISSION_ROOT
    v4_intent_sha256: str = V4_INTENT_SHA256
    v4_final_seal_sha256: str = V4_FINAL_SEAL_SHA256
    output_root: Path = OUTPUT_ROOT
    preregistration: Path = PREREGISTRATION
    supervisor: Path = SUPERVISOR_SOURCE
    repo: Path = REPO
    python: str = PYTHON
    source_relative: tuple[str, ...] = field(default=SOURCE_RELATIVE)


DEFAULT_PINS = Pins()


class AttemptInterrupted(BaseException):
    """Raised by the run's SIGTERM/SIGHUP handler so the attempt closes with a record."""


def require(condition: bool, message: str) -> None:
    """Keep every check enabled under optimized Python."""
    if not condition:
        raise ValueError("strict-pilot: " + message)


def _sha(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _time(value: Any) -> datetime:
    require(isinstance(value, str), "timestamp must be text")
    parsed = datetime.fromisoformat(value)
    require(parsed.tzinfo is not None, "timestamp must have a timezone")
    return parsed


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _inside(path: Path, root: Path) -> bool:
    return path == root or path.is_relative_to(root)


def digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


# ------------------------------------------------------------------------- file IO


def _read_regular(path: Path, limit: int) -> bytes:
    """Read one regular, non-symlink file whose identity is stable during the read."""
    path = Path(path)
    require(path.is_absolute(), "path must be absolute: " + str(path))
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode), "not a regular file: " + str(path))
    require(info.st_size <= limit, "file exceeds its byte bound: " + str(path))
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        payload = stream.read(limit + 1)
        after = os.fstat(stream.fileno())

    def signature(row: os.stat_result) -> tuple:
        return (row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns)

    require(
        signature(before) == signature(after) == signature(info) and len(payload) == info.st_size,
        "file changed while read: " + str(path),
    )
    return payload


def _pairs(rows: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in rows]
    require(len(keys) == len(set(keys)), "duplicate JSON key")
    return dict(rows)


def _nonfinite(token: str) -> Any:
    raise ValueError("strict-pilot: nonfinite JSON constant " + token)


def _decode(payload: bytes) -> Any:
    return json.loads(payload, object_pairs_hook=_pairs, parse_constant=_nonfinite)


def read_json(path: Path, expected_sha256: str | None = None) -> tuple[Any, str]:
    payload = _read_regular(Path(path), MAX_JSON_BYTES)
    sha = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None:
        require(sha == expected_sha256, "byte identity differs: " + str(path))
    return _decode(payload), sha


def _encode(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _durable(path: Path, value: Any) -> str:
    """Create a record exactly once (no symlink follow), fsync it and its directory."""
    payload = _encode(value)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o644)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return hashlib.sha256(payload).hexdigest()


def _mkdir_new(path: Path) -> Path:
    path.mkdir(parents=False, exist_ok=False)
    require(
        path.resolve(strict=True) == path and not path.is_symlink(), "new directory " + str(path)
    )
    return path


def _raise(error: OSError) -> None:
    raise error


def tree_snapshot(root: Path) -> dict[str, Any]:
    """Stat-only inventory of a tree; ``ctime_ns`` is advisory and kept out of the compare."""
    root = Path(root)
    require(stat.S_ISDIR(root.lstat().st_mode), "snapshot root is not a directory: " + str(root))
    ctimes: dict[str, int] = {}

    def entry(path: Path, relative: str) -> dict[str, Any]:
        row = path.lstat()
        mode = row.st_mode
        kind = (
            "dir"
            if stat.S_ISDIR(mode)
            else "file" if stat.S_ISREG(mode) else "symlink" if stat.S_ISLNK(mode) else "other"
        )
        ctimes[relative] = row.st_ctime_ns
        return {
            "path": relative,
            "kind": kind,
            "size": row.st_size,
            "mtime_ns": row.st_mtime_ns,
            "mode": mode,
            "inode": row.st_ino,
        }

    entries = [entry(root, ".")]
    for directory, dirnames, filenames in os.walk(root, onerror=_raise, followlinks=False):
        dirnames.sort()
        for name in sorted(dirnames + filenames):
            path = Path(directory) / name
            entries.append(entry(path, str(path.relative_to(root))))
    entries.sort(key=lambda row: row["path"])
    return {
        "root": str(root),
        "count": len(entries),
        "digest": digest(entries),
        "entries": entries,
        "ctime_ns": ctimes,
    }


def _snapshot_summary(snapshot: dict) -> dict[str, Any]:
    return {key: snapshot[key] for key in ("root", "count", "digest")}


# ----------------------------------------------------------------------------- caps


def derive_counter_caps(shakedown: Mapping[str, int], episodes: int) -> dict[str, int]:
    """Frames/episodes exact; hero transitions at the horizon; forced zeros; else sampled.

    Sampled counters are ``ceil(c / 12 * episodes * 1.5)``.
    """
    require(shakedown.get("episodes") == SHAKEDOWN_EPISODES, "shakedown episode count")
    caps: dict[str, int] = {}
    for name, value in sorted(shakedown.items()):
        require(type(value) is int and value >= 0, "shakedown counter " + name)
        if name == "episodes":
            caps[name] = episodes
        elif name in EXACT_FRAME_COUNTERS or name in HORIZON_BOUNDED_COUNTERS:
            caps[name] = HORIZON * episodes
        elif name in FORCED_ZERO_COUNTERS:
            caps[name] = 0
        else:
            numerator = value * episodes * SAFETY_FACTOR_NUMERATOR
            denominator = SHAKEDOWN_EPISODES * SAFETY_FACTOR_DENOMINATOR
            caps[name] = -(-numerator // denominator)
    return caps


def build_caps() -> dict[str, Any]:
    return {
        "counters": {
            stage: derive_counter_caps(SHAKEDOWN_COUNTERS, STAGE_EPISODES[stage])
            for stage in STAGES
        },
        "counter_derivation": {
            "shakedown_counters": dict(SHAKEDOWN_COUNTERS),
            "shakedown_episodes": SHAKEDOWN_EPISODES,
            "safety_factor": 1.5,
            "formula": "ceil(shakedown_counter / 12 * stage_episodes * 1.5)",
            "exact": ["episodes", *EXACT_FRAME_COUNTERS],
            "exact_formula": "episodes = stage_episodes; frames = 5000 * stage_episodes",
            "horizon_bounded": list(HORIZON_BOUNDED_COUNTERS),
            "horizon_bounded_formula": (
                "5000 * stage_episodes (charged at most once per frame; the sampled "
                "formula left ~2% spurious-breach risk per attempt)"
            ),
            "forced_zero": list(FORCED_ZERO_COUNTERS),
            "stage_episodes": dict(STAGE_EPISODES),
        },
        **WALL,
        **RESOURCES,
    }


def total_remaining_seconds(caps: Mapping[str, Any], stages: tuple[str, ...]) -> float:
    """Wall caps of the stages still to run, the audit, and the handoff reserve."""
    return (
        sum(caps[stage + "_seconds"] for stage in stages)
        + caps["audit_seconds"]
        + caps["handoff_reserve_seconds"]
    )


# ------------------------------------------------------------------ source identity


def source_paths(pins: Pins) -> list[str]:
    return sorted(str(Path(pins.repo) / relative) for relative in pins.source_relative)


def hash_sources(pins: Pins) -> dict[str, str]:
    return {
        name: hashlib.sha256(_read_regular(Path(name), MAX_SOURCE_BYTES)).hexdigest()
        for name in source_paths(pins)
    }


def src_tree_sha256(repo: Path) -> str:
    """Digest of every ``*.py`` under the producer-imported trees (``src``, ``web/backend``).

    ``src`` must exist; ``web/backend`` (imported by ``PhysicalLedger.instrument``) is
    bound when present.
    """
    repo = Path(repo)
    require((repo / "src").is_dir(), "src tree missing")
    rows = {
        str(path.relative_to(repo)): hashlib.sha256(
            _read_regular(path, MAX_SOURCE_BYTES)
        ).hexdigest()
        for tree in BOUND_TREES
        if (repo / tree).is_dir()
        for path in sorted((repo / tree).rglob("*.py"))
        if "__pycache__" not in path.parts
    }
    return digest(rows)


def verify_qualified_closure(repo: Path, manifest: Any) -> dict[str, Any]:
    """Require the executing src/web-backend/configs and producer research files to be the
    bytes of the qualified v4 evaluator manifest, with no unqualified ``*.py`` in the trees."""
    repo = Path(repo)
    require(isinstance(manifest, dict) and manifest, "qualified source manifest")
    missing = [name for name in QUALIFIED_RESEARCH if name not in manifest]
    require(not missing, "qualified manifest lacks producer files: " + ", ".join(missing))
    bound = sorted(
        name
        for name in manifest
        if name.startswith(QUALIFIED_PREFIXES) or name in QUALIFIED_RESEARCH
    )
    for name in bound:
        require(_sha(manifest[name]), "qualified manifest hash format: " + name)
        payload = _read_regular(repo / name, MAX_SOURCE_BYTES)
        require(
            hashlib.sha256(payload).hexdigest() == manifest[name],
            "executing source differs from the qualified closure: " + name,
        )
    extra = sorted(
        str(path.relative_to(repo))
        for tree in BOUND_TREES
        if (repo / tree).is_dir()
        for path in (repo / tree).rglob("*.py")
        if "__pycache__" not in path.parts and str(path.relative_to(repo)) not in manifest
    )
    require(not extra, "unqualified python source in a bound tree: " + ", ".join(extra))
    return {
        "qualified_files": len(bound),
        "qualified_digest": digest({n: manifest[n] for n in bound}),
    }


def v4_manifest(intent: dict) -> dict[str, str]:
    """The qualified evaluator manifest from the hash-pinned admission-v4 intent."""
    binding = intent["inputs"]["v4_intent"]
    v4_intent, _ = read_json(Path(binding["path"]), binding["sha256"])
    return v4_intent["producer"]["evaluator_source"]["source_manifest"]


def verify_sources(intent: dict, pins: Pins, *, loaded: bool = False) -> dict[str, Any]:
    """Byte identity of the executing closure (and, in a child, of loaded research modules)."""
    files = intent["source"]["files"]
    require(sorted(files) == source_paths(pins), "source closure paths differ")
    require(hash_sources(pins) == files, "executing source byte identity differs")
    require(
        src_tree_sha256(Path(pins.repo)) == intent["source"]["src_tree_sha256"],
        "src tree byte identity differs",
    )
    qualified = verify_qualified_closure(Path(pins.repo), v4_manifest(intent))
    if loaded:
        modules = {
            str(Path(module.__file__).resolve())
            for name, module in list(sys.modules.items())
            if name.startswith("research.")
            and getattr(module, "__file__", None)
            and name.count(".") >= 2
        }
        require(modules <= set(files), "a loaded research module is outside the closure")
    return {"files": len(files), "closure_sha256": digest(files), **qualified, **intent["source"]}


# --------------------------------------------------------------------------- intent


def audit_command(pins: Pins) -> list[str]:
    root = Path(pins.output_root)
    return [
        pins.python,
        "-I",
        str(Path(pins.repo) / AUDIT_RELATIVE),
        "--root",
        str(root),
        "--out",
        str(root / "output" / "audit"),
    ]


def build_intent(
    *,
    pins: Pins,
    prepared_utc: str,
    deadline_utc: str,
    authorization_quote: str,
    authorization_utc: str,
    preregistration_sha256: str,
    source_files: Mapping[str, str],
    src_tree: str,
    git_commit: str,
    supervisor_sha256: str,
    shakedown_report_sha256: str,
) -> dict[str, Any]:
    v4 = Path(pins.v4_admission_root)
    root = Path(pins.output_root)
    return {
        "schema_version": SCHEMA,
        "attempt_id": ATTEMPT_ID,
        "study_id": STUDY,
        "prepared_utc": prepared_utc,
        "deadline_utc": deadline_utc,
        "authorization": {"quote": authorization_quote, "utc": authorization_utc},
        "output_root": str(root),
        "output_dir": str(root / "output"),
        "python": pins.python,
        "inputs": {
            "v4_admission_root": str(v4),
            "v4_run_root": str(v4 / "run"),
            "v4_intent": {"path": str(v4 / "intent.json"), "sha256": pins.v4_intent_sha256},
            "v4_final_seal": {
                "path": str(v4 / "final-seal.json"),
                "sha256": pins.v4_final_seal_sha256,
            },
            "v4_shakedown_physical_report": {
                "path": str(v4 / V4_SHAKEDOWN_REPORT_RELATIVE),
                "sha256": shakedown_report_sha256,
            },
            "reader": "remaining_qualification.consume_carried (read-only)",
        },
        "preregistration": {
            "path": str(pins.preregistration),
            "sha256": preregistration_sha256,
        },
        "science": {
            "candidate_sha256": ORIGINAL_6102,
            "candidate_label": "ORIGINAL 6102",
            "incumbent_label": "Apex (resolved v4 producer incumbent)",
            "stages": list(STAGES),
            "mixes": list(MIXES),
            "development": {"worlds_per_mix": 16, "episodes": 48, "subjects": ["incumbent"]},
            "pilot": {
                "worlds_per_mix": 16,
                "episodes": 96,
                "subjects": ["candidate", "incumbent"],
            },
            "horizon_frames": HORIZON,
            "mde_fraction_by_mix": 0.1,
            "absolute_delta_ni_fraction_of_scripted_mean": 0.05,
            "final_n_floor": 40,
            "final_n_stop_above": 120,
            "outcomes": list(OUTCOMES) + [AUDIT_FAILED],
        },
        "source": {
            "repo": str(pins.repo),
            "git_commit": git_commit,
            "files": dict(sorted(source_files.items())),
            "src_tree_sha256": src_tree,
        },
        "supervisor_source": {"path": str(pins.supervisor), "sha256": supervisor_sha256},
        "caps": build_caps(),
        "audit": {"command": audit_command(pins), "stdlib_only": True},
        "scope": {
            "runs": ["development", "pilot", "audit"],
            "never_runs": ["final_bank", "serving_episodes", "promotion", "retry"],
            "admission_v4_reopened_or_requalified": False,
            "gameplay_superiority_claim": False,
            "behavioral_improvement_claim": False,
        },
        "final_bank_authorized": False,
        "serving_authorized": False,
        "promotion_authorized": False,
        "retry_authorized": False,
    }


def validate_intent(intent: Any, pins: Pins | None = None) -> None:
    """The intent must equal the one ``build_intent`` makes from its own variable fields."""
    pins = pins or DEFAULT_PINS
    require(isinstance(intent, dict), "intent must be an object")
    try:
        rebuilt = build_intent(
            pins=pins,
            prepared_utc=intent["prepared_utc"],
            deadline_utc=intent["deadline_utc"],
            authorization_quote=intent["authorization"]["quote"],
            authorization_utc=intent["authorization"]["utc"],
            preregistration_sha256=intent["preregistration"]["sha256"],
            source_files=intent["source"]["files"],
            src_tree=intent["source"]["src_tree_sha256"],
            git_commit=intent["source"]["git_commit"],
            supervisor_sha256=intent["supervisor_source"]["sha256"],
            shakedown_report_sha256=intent["inputs"]["v4_shakedown_physical_report"]["sha256"],
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("strict-pilot: malformed intent: " + repr(exc)) from exc
    require(intent == rebuilt, "intent differs from the fixed strict-pilot design")
    prepared, deadline = _time(intent["prepared_utc"]), _time(intent["deadline_utc"])
    require(_time(intent["authorization"]["utc"]) <= prepared, "authorization after prepare")
    require(
        isinstance(intent["authorization"]["quote"], str)
        and intent["authorization"]["quote"].strip(),
        "authorization quote",
    )
    window = (deadline - prepared).total_seconds()
    require(0 < window <= MAX_WINDOW_SECONDS, "deadline window")
    require(re.fullmatch(r"[0-9a-f]{40}", intent["source"]["git_commit"]) is not None, "commit")
    shas = [
        intent["preregistration"]["sha256"],
        intent["source"]["src_tree_sha256"],
        intent["supervisor_source"]["sha256"],
        intent["inputs"]["v4_shakedown_physical_report"]["sha256"],
        *intent["source"]["files"].values(),
    ]
    require(all(_sha(value) for value in shas), "intent hash format")
    require(sorted(intent["source"]["files"]) == source_paths(pins), "source closure paths")


def load_intent(path: Path, expected_sha256: str, pins: Pins | None = None) -> dict[str, Any]:
    """Authenticate the intent by the command-line hash, then validate it."""
    pins = pins or DEFAULT_PINS
    require(_sha(expected_sha256), "intent hash argument")
    intent, _ = read_json(Path(path), expected_sha256)
    validate_intent(intent, pins)
    require(Path(path) == Path(intent["output_root"]) / "intent.json", "intent location")
    return intent


def check_deadline(intent: dict, now: datetime, needed_seconds: float, message: str) -> None:
    require(_remaining(intent, now) >= needed_seconds, message)


def _remaining(intent: dict, now: datetime) -> float:
    return (_time(intent["deadline_utc"]) - now).total_seconds()


# ------------------------------------------------------------------------ supervisor


def load_verified_supervisor(intent: dict) -> Any:
    """Exec exactly the hashed supervisor bytes as a helper module; never call its main."""
    binding = intent["supervisor_source"]
    payload = _read_regular(Path(binding["path"]), MAX_SOURCE_BYTES)
    require(hashlib.sha256(payload).hexdigest() == binding["sha256"], "supervisor identity")
    name = "strict_pilot_supervisor_helpers"
    module = types.ModuleType(name)
    module.__file__ = binding["path"]
    sys.modules[name] = module
    exec(
        compile(payload, binding["path"], "exec", dont_inherit=True), module.__dict__
    )  # noqa: S102
    return module


# ---------------------------------------------------------------- supervised child


def _group_sample(psutil: Any, pid: int) -> tuple[int, int]:
    """Return (rss bytes, descendant count) for the child and all its descendants."""
    try:
        root = psutil.Process(pid)
        descendants = root.children(recursive=True)
    except psutil.NoSuchProcess:
        return 0, 0
    total = 0
    for process in (root, *descendants):
        try:
            total += process.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return total, len(descendants)


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _stop_group(child: subprocess.Popen, pgid: int, grace: float) -> str:
    """SIGTERM the whole process group, then SIGKILL after the grace period."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=grace)
        termination = "terminated"
    except subprocess.TimeoutExpired:
        termination = "killed"
    if _group_alive(pgid):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        termination = "killed"
    child.wait()
    return termination


def supervise_child(
    command: list[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    log: Any,
    wall_seconds: float,
    rss_limit_bytes: int,
    available_floor_bytes: int,
    poll_seconds: float,
    term_grace_seconds: float,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Run one child in its own process group with wall, RSS and free-RAM watchdogs.

    Any exception here, including the run's SIGTERM/SIGHUP interrupt, stops the
    whole process group before returning, so no child outlives supervision.
    """
    import psutil

    started = clock()
    child = subprocess.Popen(
        command,
        cwd=cwd,
        env=dict(env),
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    pgid = child.pid
    cause: str | None = None
    peak_rss = 0
    max_descendants = 0
    min_available: int | None = None
    samples = 0
    termination = "natural_exit"
    interrupt: BaseException | None = None
    try:
        while child.poll() is None:
            rss, descendants = _group_sample(psutil, child.pid)
            available = int(psutil.virtual_memory().available)
            samples += 1
            peak_rss = max(peak_rss, rss)
            max_descendants = max(max_descendants, descendants)
            min_available = available if min_available is None else min(min_available, available)
            if clock() - started > wall_seconds:
                cause = "wall_timeout"
            elif rss > rss_limit_bytes:
                cause = "rss_limit"
            elif available < available_floor_bytes:
                cause = "available_memory_floor"
            if cause is not None:
                break
            time.sleep(poll_seconds)
    except AttemptInterrupted as exc:
        cause, interrupt = "interrupted: " + str(exc), exc
    except BaseException as exc:  # noqa: BLE001 - the child is still stopped below
        cause = f"watchdog_error: {type(exc).__name__}: {exc}"
    finally:
        if child.poll() is None:
            cause = cause or "unconfirmed_exit"
            termination = _stop_group(child, pgid, term_grace_seconds)
        elif _group_alive(pgid):
            cause = cause or "process_group_stragglers"
            termination = _stop_group(child, pgid, term_grace_seconds)
    result = {
        "command": list(command),
        "cause": cause,
        "termination": termination,
        "returncode": child.returncode,
        "confirmed_exit": child.returncode is not None and not _group_alive(pgid),
        "elapsed_seconds": clock() - started,
        "peak_rss_bytes": peak_rss,
        "max_descendants": max_descendants,
        "min_available_bytes": min_available,
        "samples": samples,
        "wall_seconds": wall_seconds,
        "rss_limit_bytes": rss_limit_bytes,
        "available_floor_bytes": available_floor_bytes,
    }
    if interrupt is not None:
        interrupt.supervision = result  # type: ignore[attr-defined]
        raise interrupt
    return result


def clean_exit(result: Mapping[str, Any] | None, wall_seconds: float) -> bool:
    return (
        result is not None
        and result["cause"] is None
        and result["termination"] == "natural_exit"
        and result["confirmed_exit"] is True
        and result["elapsed_seconds"] <= wall_seconds
    )


def child_environment(capacity: Mapping[str, str]) -> dict[str, str]:
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("PYTHON") and key != "SNAKE_DQN_DEVICE"
    }
    environment.update(capacity)
    environment["SNAKE_DQN_DEVICE"] = "cpu"
    return environment


def child_command(
    intent: dict, intent_path: Path, intent_sha: str, stage: str, nonce: str
) -> list[str]:
    """Isolated interpreter running only this bound module's child entry point."""
    module = str(Path(__file__).resolve())
    require(module in intent["source"]["files"], "unbound child entry point")
    return [
        intent["python"],
        "-I",
        "-B",
        module,
        "child",
        "--stage",
        stage,
        "--intent",
        str(intent_path),
        "--intent-sha256",
        intent_sha,
        "--nonce",
        nonce,
    ]


def _install_interrupts(state: dict) -> dict:
    """SIGTERM/SIGHUP raise once while armed so the attempt closes with a record."""

    def handler(signum: int, frame: Any) -> None:
        name = signal.Signals(signum).name
        if state["armed"] and state["signal"] is None:
            state["signal"] = name
            raise AttemptInterrupted("received " + name)
        state["ignored_signals"].append(name)

    return {sig: signal.signal(sig, handler) for sig in (signal.SIGTERM, signal.SIGHUP)}


# ---------------------------------------------------------------- numeric child


def child_preconditions(stage: str, nonce: str, pins: Pins) -> Path:
    """Only the supervised run's own stage child may proceed; checked before any input read."""
    require(stage in STAGES, "unknown stage")
    out = Path(pins.output_root) / "output"
    stage_dir = out / stage
    for directory in (out, stage_dir):
        require(
            directory.is_dir()
            and not directory.is_symlink()
            and directory.resolve(strict=True) == directory,
            "child directory " + str(directory),
        )
    for path in (out / "started.json", out / "admitted.json", stage_dir / "started.json"):
        require(
            path.is_file() and not path.is_symlink(), "child precondition missing: " + str(path)
        )
    require((stage_dir / "child.log").is_file(), "child log missing")
    for name in ("report.json", "failure.json", "producer", "physical-report.json"):
        require(not os.path.lexists(stage_dir / name), "stage output already exists: " + name)
    started, _ = read_json(out / "started.json")
    require(
        isinstance(started, dict) and started.get("pid") == os.getppid(),
        "child is not supervised by the recorded run parent",
    )
    admitted, _ = read_json(out / "admitted.json")
    require(
        isinstance(admitted, dict)
        and isinstance(nonce, str)
        and len(nonce) == 32
        and admitted.get("child_nonces", {}).get(stage) == nonce,
        "child nonce differs from the admitted launch",
    )
    if stage == "pilot":
        report, _ = read_json(out / "development" / "report.json")
        require(
            report.get("status") == "PASS" and report.get("stage_id") == "development",
            "pilot requires a PASS development report",
        )
    return stage_dir


def _load_carried(intent: dict) -> tuple[dict, dict, set[Path]]:
    """Read-only validation of the sealed v4 heartbeat outputs (never re-admits v4)."""
    from research.task_aligned_challenger_20260924.remaining_qualification import consume_carried

    binding = intent["inputs"]["v4_intent"]
    v4_intent, sha = read_json(Path(binding["path"]), binding["sha256"])
    return consume_carried(v4_intent, Path(intent["inputs"]["v4_run_root"]), sha)


def stream_sha256(path: Path) -> tuple[str, int]:
    """Chunked SHA-256 of one regular, non-symlink file whose identity is stable."""
    path = Path(path)
    require(path.is_absolute(), "path must be absolute: " + str(path))
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode), "not a regular file: " + str(path))
    hasher, size = hashlib.sha256(), 0
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        while chunk := stream.read(CHECKPOINT_CHUNK):
            hasher.update(chunk)
            size += len(chunk)
        after = os.fstat(stream.fileno())

    def signature(row: os.stat_result) -> tuple:
        return (row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns)

    require(
        signature(before) == signature(after) == signature(info) and size == info.st_size,
        "file changed while hashed: " + str(path),
    )
    return hasher.hexdigest(), size


def verify_compared_checkpoints(resolved: Mapping[str, Any], inputs: Mapping[str, Any]) -> dict:
    """Bind the compared pair and every snapshot's bytes before any load or episode.

    ``consume_carried`` checks only snapshot path shapes and the rollout hashes only
    opponent slots, so the hero bytes (ORIGINAL 6102 never appears as an opponent)
    are otherwise loaded by path alone.
    """
    producer = resolved["producer"]
    candidate = producer["candidate"]["sha256"]
    incumbent = producer["incumbent"]["sha256"]
    require(candidate == ORIGINAL_6102, "resolved candidate is not ORIGINAL 6102")
    require(_sha(incumbent) and incumbent != ORIGINAL_6102, "resolved incumbent identity")
    specs = inputs["specs"]
    require(candidate in specs and incumbent in specs, "compared pair lacks a snapshot")
    verified = {}
    for sha, spec in sorted(specs.items()):
        require(
            _sha(sha) and list(spec[:1]) == ["checkpoint"] and len(spec) == 2,
            "snapshot spec " + str(sha),
        )
        path = Path(spec[1])
        require(path.stem == sha and path.suffix == ".pth", "snapshot name is not its sha256")
        actual, size = stream_sha256(path)
        require(actual == sha, f"snapshot bytes differ from their sha256: {path}")
        verified[sha] = size
    return {
        "candidate_sha256": candidate,
        "incumbent_sha256": incumbent,
        "snapshot_bytes_by_sha256": verified,
    }


def _configure_torch(caps: Mapping[str, Any]) -> None:
    os.environ["SNAKE_DQN_DEVICE"] = "cpu"
    import torch

    torch.set_num_threads(caps["cpu_intraop_threads"])
    torch.set_num_interop_threads(caps["cpu_interop_threads"])


def _producer_module() -> Any:
    from research.task_aligned_challenger_20260924 import public_artifacts

    return public_artifacts


def _forbid(name: str) -> Callable[..., Any]:
    def guard(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("strict-pilot: forbidden producer entry point: " + name)

    return guard


def _load_calibration(pins: Pins) -> dict[str, Any]:
    """Development calibration bound through the development stage report's artifact list."""
    development = Path(pins.output_root) / "output" / "development"
    report, _ = read_json(development / "report.json")
    rows = [row for row in report["artifacts"] if row["path"] == "producer/calibration.json"]
    require(len(rows) == 1, "development report must bind exactly one calibration")
    path = development / "producer" / "calibration.json"
    value, sha = read_json(path, rows[0]["sha256"])
    require(set(value["mde_by_mix"]) == set(MIXES), "calibration mixes")
    return {"value": value, "artifact": {"path": str(path.resolve()), "sha256": sha}}


def _run_stage(
    stage: str,
    producers: Any,
    resolved: dict,
    inputs: dict,
    stage_dir: Path,
    ledger: Any,
    pins: Pins,
) -> dict[str, Any]:
    if stage == "development":
        result = producers.run_development(resolved, inputs, stage_dir / "producer", ledger)
        value = result["value"]
        return {
            "calibration": result["artifact"],
            "mde_by_mix": value["mde_by_mix"],
            "absolute_delta_ni": value["absolute_delta_ni"],
        }
    calibration = _load_calibration(pins)
    result = producers.run_pilot(resolved, inputs, calibration, stage_dir / "producer", ledger)
    require(result["value"]["candidate_sha256"] == ORIGINAL_6102, "candidate is not ORIGINAL 6102")
    require(result["status"] in {"PASS", "STOP"}, "pilot sizing status")
    return {
        "calibration": calibration["artifact"],
        "pilot": result["artifact"],
        "sizing": result["sizing"],
        "final_n": result["final_n"],
        "status": result["status"],
        "final_bank_run": False,
    }


def _stage_artifacts(stage_dir: Path) -> list[dict[str, str]]:
    skip = {"report.json", "heartbeat.json", "started.json", "failure.json"}
    return [
        {
            "path": str(path.relative_to(stage_dir)),
            "sha256": hashlib.sha256(_read_regular(path, MAX_JSON_BYTES)).hexdigest(),
        }
        for path in sorted(stage_dir.rglob("*"))
        if path.is_file()
        and path.suffix in {".json", ".jsonl"}
        and not (path.parent == stage_dir and path.name in skip)
    ]


def check_stage_counters(stage: str, counters: Mapping[str, int], caps: Mapping[str, int]) -> None:
    require(set(counters) == set(caps), "counter names")
    require(all(counters[k] <= caps[k] for k in caps), "a counter exceeds its cap")
    require(counters["episodes"] == STAGE_EPISODES[stage], "stage episode count")
    require(all(counters[k] == 0 for k in FORCED_ZERO_COUNTERS), "forced-zero counter moved")
    require(
        all(counters[k] <= HORIZON * STAGE_EPISODES[stage] for k in EXACT_FRAME_COUNTERS),
        "frame counters exceed the horizon",
    )


def stage_child(
    stage: str, intent_path: Path, intent_sha: str, nonce: str, *, pins: Pins = DEFAULT_PINS
) -> int:
    """Supervised numeric stage: guards, identities, then exactly one producer call.

    A child that is not the supervised launch of the recorded run returns 1
    without reading inputs or writing anything.
    """
    try:
        stage_dir = child_preconditions(stage, nonce, pins)
    except BaseException as exc:  # noqa: BLE001 - refuse without any record
        print(f"strict-pilot child refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    from research.task_aligned_challenger_20260924.heartbeat import StageHeartbeat
    from research.task_aligned_challenger_20260924.physical import PhysicalLedger

    ledger = None
    heartbeat = None
    try:
        intent = load_intent(Path(os.path.abspath(intent_path)), intent_sha, pins)
        caps = intent["caps"]
        verify_sources(intent, pins)
        resolved, inputs, allowed = _load_carried(intent)
        verify_qualified_closure(
            Path(pins.repo), resolved["producer"]["evaluator_source"]["source_manifest"]
        )
        # Hashed before the ledger exists, so these reads are not charged against caps.
        checkpoints = verify_compared_checkpoints(resolved, inputs)
        _configure_torch(caps)
        producers = _producer_module()
        for name in FORBIDDEN_PRODUCERS:
            setattr(producers, name, _forbid(name))
        ledger = PhysicalLedger(
            stage_dir, caps["counters"][stage], allowed_checkpoints=sorted(allowed)
        )
        heartbeat = StageHeartbeat(stage_dir / "heartbeat.json", stage)
        heartbeat.start()
        with ledger.instrument():
            details = _run_stage(stage, producers, resolved, inputs, stage_dir, ledger, pins)
        verify_sources(intent, pins, loaded=True)
        require(
            verify_compared_checkpoints(resolved, inputs) == checkpoints,
            "a snapshot changed during the stage",
        )
        heartbeat.close()
        physical = ledger.finish("PASS")
        check_stage_counters(stage, physical["counters"], caps["counters"][stage])
        _durable(
            stage_dir / "report.json",
            {
                "schema_version": 1,
                "attempt_id": ATTEMPT_ID,
                "study_id": STUDY,
                "stage_id": stage,
                "status": "PASS",
                "intent_sha256": intent_sha,
                "counters": physical["counters"],
                "details": json.loads(json.dumps(details, sort_keys=True, allow_nan=False)),
                "artifacts": _stage_artifacts(stage_dir),
                "evidence": {
                    "physical_report": "physical-report.json",
                    "physical_events": "physical-events.jsonl",
                    "checkpoints_verified_before_and_after": checkpoints,
                },
                "retry_authorized": False,
            },
        )
        return 0
    except BaseException as exc:  # noqa: BLE001 - every failure leaves failure.json
        error = f"{type(exc).__name__}: {exc}"
        if ledger is not None and not ledger._closed:
            try:
                ledger.finish("FAIL", error)
            except BaseException as finish_error:  # noqa: BLE001
                error += f"; ledger finish failed: {finish_error!r}"
        _durable(
            stage_dir / "failure.json",
            {
                "schema_version": 1,
                "attempt_id": ATTEMPT_ID,
                "stage_id": stage,
                "status": "FAIL",
                "error": error,
                "producer_stop_present": os.path.lexists(stage_dir / "producer" / "stop.json"),
                "retry_authorized": False,
            },
        )
        return 1
    finally:
        if heartbeat is not None:
            heartbeat.close(check=False)


# ------------------------------------------------------------------ classification


def _present(path: Path) -> bool:
    return os.path.lexists(path)


def classify_stage(
    stage: str, supervision: Mapping[str, Any] | None, stage_dir: Path, intent: dict
) -> str:
    """Map one supervised stage to PASS (continue) or a pre-registered producer outcome.

    Anything not exactly one of the pre-registered shapes is INVALID_STOP.
    """
    caps = intent["caps"]
    try:
        if not clean_exit(supervision, caps[stage + "_seconds"]):
            return "INVALID_STOP"
        require(supervision["max_descendants"] == 0, "stage child started descendants")
        physical, _ = read_json(stage_dir / "physical-report.json")
        check_stage_counters(stage, physical["counters"], caps["counters"][stage])
        producer = stage_dir / "producer"
        if supervision["returncode"] == 1 and stage == "development":
            failure, _ = read_json(stage_dir / "failure.json")
            stop, _ = read_json(producer / "stop.json")
            require(
                not _present(stage_dir / "report.json")
                and not _present(producer / "calibration.json")
                and failure.get("status") == "FAIL"
                and physical.get("status") == "FAIL"
                and stop == {"status": "STOP", "reason": "nonpositive_reference_mean"},
                "development stop shape",
            )
            return "DEVELOPMENT_STOP_NONPOSITIVE_REFERENCE"
        require(supervision["returncode"] == 0, "stage child exit code")
        require(not _present(stage_dir / "failure.json"), "stage failure record present")
        report, _ = read_json(stage_dir / "report.json")
        require(
            report.get("status") == "PASS"
            and report.get("stage_id") == stage
            and physical.get("status") == "PASS"
            and report.get("counters") == physical.get("counters"),
            "stage report",
        )
        bound = {row["path"]: row["sha256"] for row in report["artifacts"]}
        if stage == "development":
            require(not _present(producer / "stop.json"), "development stop with PASS report")
            read_json(producer / "calibration.json", bound["producer/calibration.json"])
            return "PASS"
        sizing, _ = read_json(producer / "sizing.json", bound["producer/sizing.json"])
        read_json(producer / "pilot.json", bound["producer/pilot.json"])
        final_n = sizing.get("final_n")
        require(type(final_n) is int and final_n >= 40, "final_n")
        require(report["details"].get("status") == sizing.get("status"), "sizing status echo")
        if sizing.get("status") == "PASS" and final_n <= 120:
            return "PILOT_PASS_FINAL_NOT_AUTHORIZED"
        if sizing.get("status") == "STOP" and final_n > 120:
            return "PILOT_STOP_INFEASIBLE_AT_FIXED_MDE"
        return "INVALID_STOP"
    except (ValueError, KeyError, TypeError, OSError, AttributeError):
        return "INVALID_STOP"


def audit_passed(
    supervision: Mapping[str, Any] | None,
    audit_dir: Path,
    caps: Mapping,
    producer_outcome: str,
    root: str,
) -> bool:
    """The audit PASSed on this root and independently reached the same producer outcome."""
    try:
        if not clean_exit(supervision, caps["audit_seconds"]) or supervision["returncode"] != 0:
            return False
        if _present(audit_dir / "failure.json"):
            return False
        report, _ = read_json(audit_dir / "report.json")
        return (
            isinstance(report, dict)
            and report.get("schema_version") == 1
            and report.get("status") == "PASS"
            and report.get("root") == root
            and report.get("producer_outcome") == producer_outcome
            and (report.get("non_claims") or {}).get("retry_authorized") is False
        )
    except (ValueError, KeyError, TypeError, OSError, AttributeError):
        return False


def final_status(producer_outcome: str, audited: bool, deadline_met: bool) -> str:
    require(producer_outcome in OUTCOMES, "unknown producer outcome")
    if producer_outcome == "INVALID_STOP":
        return "INVALID_STOP"
    if not audited:
        return AUDIT_FAILED
    return producer_outcome if deadline_met else "INVALID_STOP"


# ---------------------------------------------------------------------- run parent


def _launch_stage(
    intent: dict, intent_path: Path, intent_sha: str, stage: str, nonce: str, capacity: dict
) -> dict[str, Any]:
    caps = intent["caps"]
    stage_dir = Path(intent["output_dir"]) / stage
    with (stage_dir / "child.log").open("x") as log:
        return supervise_child(
            child_command(intent, intent_path, intent_sha, stage, nonce),
            cwd=Path(intent["source"]["repo"]),
            env=child_environment(capacity),
            log=log,
            wall_seconds=caps[stage + "_seconds"],
            rss_limit_bytes=caps["rss_bytes"],
            available_floor_bytes=caps["min_available_ram_bytes"],
            poll_seconds=caps["poll_seconds"],
            term_grace_seconds=caps["term_grace_seconds"],
        )


def _launch_audit(intent: dict, capacity: dict) -> dict[str, Any]:
    caps = intent["caps"]
    out = Path(intent["output_dir"])
    with (out / "audit.log").open("x") as log:
        return supervise_child(
            list(intent["audit"]["command"]),
            cwd=Path(intent["output_root"]),
            env=child_environment(capacity),
            log=log,
            wall_seconds=caps["audit_seconds"],
            rss_limit_bytes=caps["rss_bytes"],
            available_floor_bytes=caps["min_available_ram_bytes"],
            poll_seconds=caps["poll_seconds"],
            term_grace_seconds=caps["term_grace_seconds"],
        )


def _scope_fields(intent: dict) -> dict[str, Any]:
    """Non-claims every controller record repeats."""
    return {
        "candidate_sha256": intent["science"]["candidate_sha256"],
        "final_bank_run": False,
        "serving_episodes_run": False,
        "promotion_authority": False,
        "gameplay_superiority_claim": False,
        "behavioral_improvement_claim": False,
        "admission_v4_reopened_or_requalified": False,
        "retry_authorized": False,
    }


def _check_output_boundary(intent: dict, pins: Pins, intent_path: Path) -> Path:
    """The output root must be a real directory outside admission-v4 (no symlinks)."""
    output_root = Path(intent["output_root"])
    v4_root = Path(pins.v4_admission_root).resolve()
    require(
        not output_root.is_symlink()
        and not intent_path.is_symlink()
        and output_root.resolve(strict=True) == output_root
        and not _inside(output_root.resolve(), v4_root),
        "output root is a symlink or resolves into admission-v4",
    )
    return Path(intent["output_dir"])


def run(
    intent_path: Path,
    intent_sha: str,
    *,
    pins: Pins = DEFAULT_PINS,
    now: Callable[[], datetime] = utc_now,
) -> dict[str, Any]:
    """Admit and run the pilot-v1 attempt exactly once; return its closeout.

    Refusals before ``output/`` exists (intent/source identity, deadline fit, output
    boundary, an existing ``output/``, supervisor identity, capacity preflight and the
    shared-slot acquisition) raise and leave no record, so a transient shortage never
    spends the single attempt.
    """
    started = time.monotonic()
    intent_path = Path(os.path.abspath(intent_path))
    intent = load_intent(intent_path, intent_sha, pins)
    sources = verify_sources(intent, pins)
    check_deadline(
        intent,
        now(),
        total_remaining_seconds(intent["caps"], STAGES),
        "development, pilot, audit and handoff reserve do not fit before the deadline",
    )
    out = _check_output_boundary(intent, pins, intent_path)
    if os.path.lexists(out):
        raise FileExistsError("strict-pilot: output already exists (no retry): " + str(out))
    caps = intent["caps"]
    supervisor = load_verified_supervisor(intent)
    capacity = supervisor.capacity_environment(caps["cpu_intraop_threads"])
    require(
        capacity.get("TORCH_NUM_INTEROP_THREADS") == str(caps["cpu_interop_threads"]),
        "interop thread cap",
    )
    supervisor.capacity_preflight(caps["min_available_ram_gib"])
    slots = {"supervisor": supervisor, "capacity": capacity, "handles": []}
    state: dict[str, Any] = {"armed": True, "signal": None, "ignored_signals": []}
    previous = _install_interrupts(state)
    try:
        slots["handles"] = list(supervisor.acquire_all_slots())
        out.mkdir(parents=False, exist_ok=False)  # write-once: a second run always refuses
        return _closed_attempt(
            intent, intent_path, intent_sha, out, sources, state, now, pins, started, slots
        )
    finally:
        if slots["handles"]:
            handles, slots["handles"] = slots["handles"], []
            supervisor.close_slots(handles)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _numeric_stages(
    intent: dict,
    intent_path: Path,
    intent_sha: str,
    out: Path,
    closeout: dict,
    now: Callable[[], datetime],
    pins: Pins,
    slots: dict,
) -> tuple[str, dict]:
    """Hold the pre-admission shared slots across development then pilot.

    Returns (outcome, capacity); supervisor identity and capacity are re-checked here.
    """
    caps = intent["caps"]
    # Same verified instance that holds the slots (a re-exec would reset its state);
    # its source bytes are re-checked against the intent.
    binding = intent["supervisor_source"]
    payload = _read_regular(Path(binding["path"]), MAX_SOURCE_BYTES)
    require(hashlib.sha256(payload).hexdigest() == binding["sha256"], "supervisor identity")
    supervisor = slots["supervisor"]
    capacity = supervisor.capacity_environment(caps["cpu_intraop_threads"])
    require(capacity == slots["capacity"], "capacity environment changed after admission")
    supervisor.capacity_preflight(caps["min_available_ram_gib"])
    v4_root = Path(intent["inputs"]["v4_admission_root"])
    before = tree_snapshot(v4_root)
    closeout["v4_snapshot_before"] = _snapshot_summary(before)
    outcome = "INVALID_STOP"
    try:
        require(bool(slots["handles"]), "shared slots are not held")
        nonces = {stage: secrets.token_hex(16) for stage in STAGES}
        _durable(
            out / "admitted.json",
            {
                "schema_version": CLOSEOUT_SCHEMA,
                "utc": now().isoformat(),
                "hardware": supervisor.capacity_preflight(caps["min_available_ram_gib"]),
                "capacity_environment": capacity,
                "child_nonces": nonces,
                "slots_held_across": list(STAGES),
            },
        )
        for index, stage in enumerate(STAGES):
            check_deadline(
                intent,
                now(),
                total_remaining_seconds(caps, STAGES[index:]),
                f"remaining caps and handoff no longer fit before {stage}",
            )
            load_intent(intent_path, intent_sha, pins)
            verify_sources(intent, pins)
            supervisor.capacity_preflight(caps["min_available_ram_gib"])
            stage_dir = _mkdir_new(out / stage)
            _durable(
                stage_dir / "started.json",
                {
                    "stage_id": stage,
                    "utc": now().isoformat(),
                    "pid": os.getpid(),
                    "remaining_seconds": _remaining(intent, now()),
                },
            )
            closeout["child_launches"] += 1
            row: dict[str, Any] = {"supervision": None}
            closeout["stages"][stage] = row
            row["supervision"] = _launch_stage(
                intent, intent_path, intent_sha, stage, nonces[stage], capacity
            )
            row["verdict"] = classify_stage(stage, row["supervision"], stage_dir, intent)
            if row["verdict"] != "PASS":
                outcome = row["verdict"]
                break
            require(stage == "development", "pilot cannot classify as a bare PASS")
    finally:
        if slots["handles"]:
            handles, slots["handles"] = slots["handles"], []
            slots["supervisor"].close_slots(handles)
        after = tree_snapshot(v4_root)
        closeout["v4_snapshot_after"] = _snapshot_summary(after)
        closeout["v4_tree_unchanged"] = before["entries"] == after["entries"]
        closeout["v4_ctime_changed_paths_advisory"] = sorted(
            path
            for path, value in after["ctime_ns"].items()
            if before["ctime_ns"].get(path) != value
        )
    require(closeout["v4_tree_unchanged"], "admission-v4 tree changed during the pilot-v1 run")
    load_intent(intent_path, intent_sha, pins)
    verify_sources(intent, pins)
    return outcome, capacity


def _audit_step(
    intent: dict,
    closeout: dict,
    capacity: dict,
    now: Callable,
    pins: Pins,
    producer_outcome: str,
) -> bool:
    caps = intent["caps"]
    audit: dict[str, Any] = {"command": intent["audit"]["command"], "supervision": None}
    closeout["audit"] = audit
    try:
        check_deadline(
            intent,
            now(),
            caps["audit_seconds"] + caps["handoff_reserve_seconds"],
            "audit and handoff reserve no longer fit",
        )
        verify_sources(intent, pins)
        closeout["child_launches"] += 1
        audit["supervision"] = _launch_audit(intent, capacity)
        audit["passed"] = audit_passed(
            audit["supervision"],
            Path(intent["output_dir"]) / "audit",
            caps,
            producer_outcome,
            intent["output_root"],
        )
    except BaseException as exc:  # noqa: BLE001 - an audit that did not PASS is a failure
        audit["error"] = f"{type(exc).__name__}: {exc}"
        audit["passed"] = False
        if isinstance(exc, AttemptInterrupted):
            raise
    return audit["passed"]


def _closed_attempt(
    intent: dict,
    intent_path: Path,
    intent_sha: str,
    out: Path,
    sources: dict,
    state: dict,
    now: Callable[[], datetime],
    pins: Pins,
    started: float,
    slots: dict,
) -> dict[str, Any]:
    """Everything after ``output/`` exists ends in exactly one closeout.json."""
    closeout: dict[str, Any] = {
        "schema_version": CLOSEOUT_SCHEMA,
        "attempt_id": ATTEMPT_ID,
        "study_id": STUDY,
        "intent_sha256": intent_sha,
        "child_launches": 0,
        "stages": {},
        "audit": None,
        "precedence": "closeout.json takes precedence over every stage record",
        **_scope_fields(intent),
    }
    producer_outcome, audited, error = "INVALID_STOP", False, None
    try:
        require(out.resolve(strict=True) == out and not out.is_symlink(), "output directory")
        _durable(
            out / "started.json",
            {
                "schema_version": CLOSEOUT_SCHEMA,
                "attempt_id": ATTEMPT_ID,
                "utc": now().isoformat(),
                "pid": os.getpid(),
                "intent_sha256": intent_sha,
                "sources": sources,
            },
        )
        outcome, capacity = _numeric_stages(
            intent, intent_path, intent_sha, out, closeout, now, pins, slots
        )
        producer_outcome = outcome
        if producer_outcome != "INVALID_STOP":
            audited = _audit_step(intent, closeout, capacity, now, pins, producer_outcome)
    except BaseException as exc:  # noqa: BLE001 - every failure closes the attempt
        error = f"{type(exc).__name__}: {exc}"
        if getattr(exc, "supervision", None) is not None:
            closeout["interrupted_supervision"] = exc.supervision
    state["armed"] = False
    remaining = _remaining(intent, now())
    status = final_status(producer_outcome, audited, remaining >= 0)
    if error is not None or state["signal"] is not None:
        status = "INVALID_STOP"
    closeout.update(
        {
            "status": status,
            "producer_outcome": producer_outcome,
            "audited": audited,
            "unaudited_producer_outcome": (
                producer_outcome if not audited and producer_outcome != "INVALID_STOP" else None
            ),
            "scientific_outcome": status if status in OUTCOMES[:3] else None,
            "error": error,
            "interrupted_by_signal": state["signal"],
            "ignored_signals": list(state["ignored_signals"]),
            "remaining_seconds_at_handoff": remaining,
            "deadline_met": remaining >= 0,
            "elapsed_seconds": time.monotonic() - started,
            "utc": now().isoformat(),
        }
    )
    _durable(out / "closeout.json", closeout)
    return closeout


# ------------------------------------------------------------------------ prepare


def _git_blob_sha1(payload: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(payload) + payload).hexdigest()


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def prepare(
    *,
    deadline_utc: str,
    authorization_quote: str,
    authorization_utc: str,
    pins: Pins = DEFAULT_PINS,
    now: Callable[[], datetime] = utc_now,
) -> tuple[Path, str]:
    """Hash the real pinned inputs and committed closure; write the intent once. Never runs."""
    repo = Path(pins.repo)
    commit = _git(repo, "rev-parse", "HEAD")
    for relative in pins.source_relative:
        payload = _read_regular(repo / relative, MAX_SOURCE_BYTES)
        require(
            _git(repo, "rev-parse", f"{commit}:{relative}") == _git_blob_sha1(payload),
            "source is not committed: " + relative,
        )
    require(
        _git(repo, "status", "--porcelain", "--", *BOUND_TREES) == "",
        "src/web-backend trees are not clean at HEAD",
    )
    v4 = Path(pins.v4_admission_root)
    v4_intent, _ = read_json(v4 / "intent.json", pins.v4_intent_sha256)
    verify_qualified_closure(repo, v4_intent["producer"]["evaluator_source"]["source_manifest"])
    read_json(v4 / "final-seal.json", pins.v4_final_seal_sha256)
    shakedown, shakedown_sha = read_json(v4 / V4_SHAKEDOWN_REPORT_RELATIVE)
    require(
        shakedown.get("status") == "PASS" and shakedown.get("counters") == SHAKEDOWN_COUNTERS,
        "v4 shakedown counters differ from the cap derivation basis",
    )
    supervisor_sha = hashlib.sha256(_read_regular(pins.supervisor, MAX_SOURCE_BYTES)).hexdigest()
    require(
        v4_intent["source_sha256"].get(str(pins.supervisor)) == supervisor_sha,
        "supervisor differs from the reviewed admission-v4 closure",
    )
    prereg_sha = hashlib.sha256(_read_regular(pins.preregistration, MAX_SOURCE_BYTES)).hexdigest()
    intent = build_intent(
        pins=pins,
        prepared_utc=now().isoformat(),
        deadline_utc=deadline_utc,
        authorization_quote=authorization_quote,
        authorization_utc=authorization_utc,
        preregistration_sha256=prereg_sha,
        source_files=hash_sources(pins),
        src_tree=src_tree_sha256(repo),
        git_commit=commit,
        supervisor_sha256=supervisor_sha,
        shakedown_report_sha256=shakedown_sha,
    )
    validate_intent(intent, pins)
    check_deadline(
        intent,
        now(),
        total_remaining_seconds(intent["caps"], STAGES),
        "deadline does not fit development, pilot, audit and handoff reserve",
    )
    root = Path(pins.output_root)
    require(not _inside(root.resolve(), v4.resolve()), "output root inside admission-v4")
    root.mkdir(parents=True, exist_ok=False)
    path = root / "intent.json"
    return path, _durable(path, intent)


def main(argv: list[str] | None = None) -> int:
    """prepare: write the intent once. run: one supervised attempt. child: internal only."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--deadline-utc", required=True)
    prep.add_argument("--authorization-quote", required=True)
    prep.add_argument("--authorization-utc", required=True)
    for name in ("run", "child"):
        sub = commands.add_parser(name)
        sub.add_argument("--intent", type=Path, required=True)
        sub.add_argument("--intent-sha256", required=True)
        if name == "child":
            sub.add_argument("--stage", choices=STAGES, required=True)
            sub.add_argument("--nonce", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        path, sha = prepare(
            deadline_utc=args.deadline_utc,
            authorization_quote=args.authorization_quote,
            authorization_utc=args.authorization_utc,
        )
        print(json.dumps({"intent": str(path), "sha256": sha}))
        return 0
    if args.command == "run":
        closeout = run(args.intent, args.intent_sha256)
        print(json.dumps({"status": closeout["status"]}))
        return 0 if closeout["status"] in OUTCOMES[:3] else 1
    return stage_child(args.stage, args.intent, args.intent_sha256, args.nonce)


if __name__ == "__main__":
    sys.exit(main())
