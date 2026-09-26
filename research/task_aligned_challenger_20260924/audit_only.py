"""Separately admitted audit-only run of the corrected validators over saved v4 evidence.

Admission-v4 is closed. Its saved evidence is audited read-only with the
v4 intent as the audited object; everything this run writes goes under a new
output root outside ``admission-v4/``. Only three v4 self-bindings are replaced,
each by an explicit pin in the audit-only intent:

1. ``run/failure.json`` must exist with pinned bytes and the known INVALID_STOP
   content (``audit.validate_stages(expected_root_failure=...)``).
2. The corrected audit source is authenticated by this intent (path -> sha256
   plus git commit). The frozen v4 closure, including the frozen audit.py, is
   still re-hashed (``audit.source_authentication(audit_source=...)``).
3. Output goes to ``<audit-only root>/output``; the v4 ``run/audit`` failure
   files are pinned as expected prior-failure evidence, never written.

Saved v4 bytes are anchored to the sealed record, not to disk state at audit
time: the hard-pinned final seal binds ``failure-attestation.json``, whose
per-stage started/admitted/completed/supervisor/report hashes, root-failure
hash and audit-stage hashes are required before any saved record is
interpreted. Only ``run/started.json`` and ``run/audit/output/heartbeat.json``
are pinned on first use by the intent.

``prepare`` writes the intent once. ``run`` executes one bounded audit child
once; any failure after admission closes the attempt with ``failure.json`` and
no retry. Refusals before ``output/`` is created leave no record. No model,
checkpoint payload, game or pytest is touched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import secrets
import signal
import stat
import subprocess
import sys
import time
import types
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from research.task_aligned_challenger_20260924 import audit  # noqa: E402
from research.task_aligned_challenger_20260924 import heartbeat as heartbeat_module  # noqa: E402

SCHEMA = "task-aligned-bridge-audit-only/v1"
CHILD_SCHEMA = "task-aligned-bridge-audit-only-child/v1"
EVIDENCE_SCHEMA = "task-aligned-bridge-audit-only-evidence/v1"
CLOSEOUT_SCHEMA = "task-aligned-bridge-audit-only-closeout/v1"
ATTEMPT_ID = "audit-only-v5"
STUDY = audit.STUDY
STAGE_ID = "audit-only"

STUDY_ROOT = Path(
    "/Users/josenunez/Projects/ml/snake-dqn-artifacts/ongoing-research-20260913/"
    "task-aligned-bridge-qualification-20260924"
)
V4_ADMISSION_ROOT = STUDY_ROOT / "admission-v4"
V4_INTENT_SHA256 = "8bda18fb6e276063b958ca3bc4c439d49e28b3bf2523945c2efca2db1a16d66d"
V4_FINAL_SEAL_SHA256 = "90bdbb358aeaf687510da53cc291b9e04652d047ed023ce408cc8f5b3e8dab5f"
V4_ATTEMPT_ID = "admission-v4"
V4_SOURCE_REVISION = "344a7974544669194889caca93f8ef8c4590a664"
V4_SEAL_STATUS = "CLOSED_INVALID_STOP_AUDIT_FAILED_LIVE_RESULTS_PROVISIONAL"
V4_FAILURE_ATTESTATION_SHA256 = "b71dd5b148edc3d060e55cb0db283b73a35c42df82c3f7d4e56be000205e4280"
ATTESTATION_SCHEMA = "task-aligned-bridge-v4-administrative-failure-attestation/v1"
OUTPUT_ROOT = STUDY_ROOT / "audit-only-v5"
SUPERVISOR_SOURCE = Path(
    "/Users/josenunez/Projects/ml/snake-dqn-artifacts/ongoing-research-20260913/"
    "apex-scaling-h256-diagnostic/supervise.py"
)
PYTHON = "/Users/josenunez/Projects/ml/snake-dqn/venv/bin/python"
FROZEN_AUDIT_RELATIVE = "research/task_aligned_challenger_20260924/audit.py"
AUDIT_SOURCE_RELATIVE = (
    "research/task_aligned_challenger_20260924/audit.py",
    "research/task_aligned_challenger_20260924/audit_only.py",
    "research/task_aligned_challenger_20260924/heartbeat.py",
)
# Relative to the v4 run root: the controller's root failure record and every file
# the failed v4 audit stage left behind. All are pinned; none is ever written.
ROOT_FAILURE_RELATIVE = "failure.json"
PRIOR_FAILURE_RELATIVE = (
    ROOT_FAILURE_RELATIVE,
    "audit/admitted.json",
    "audit/child.log",
    "audit/started.json",
    "audit/supervisor.json",
    "audit/output/failure.json",
    "audit/output/heartbeat.json",
)
# Sealed anchors: failure-attestation.json stage rows name these hashes. The
# v4 audit stage's files must equal the prior-failure pins; each completed
# stage's files are read with the attested hash before any validator runs.
AUDIT_STAGE_ATTESTED = {
    "audit/started.json": "started_sha256",
    "audit/admitted.json": "admitted_sha256",
    "audit/supervisor.json": "supervisor_sha256",
    "audit/child.log": "log_sha256",
    "audit/output/failure.json": "failure_sha256",
}
COMPLETED_STAGE_ATTESTED = {
    "started.json": "started_sha256",
    "admitted.json": "admitted_sha256",
    "completed.json": "completed_sha256",
    "supervisor.json": "supervisor_sha256",
    "output/report.json": "report_sha256",
}
PRIOR_AUDIT_FAILURE = {
    "error": "ValueError: qualification audit: fixture repeated or missing phase",
    "retry_authorized": False,
    "schema_version": 1,
    "stage_id": "audit",
    "status": "INVALID_STOP",
    "study_id": audit.STUDY,
}
CAPS = {
    "audit_seconds": 300,
    "handoff_reserve_seconds": 120,
    "max_json_reads": 120,
    "max_json_bytes": 4 * 1024**2,
    "rss_bytes": 8 * 1024**3,
    "min_available_ram_gib": 9.6,
    "min_available_ram_bytes": math.ceil(9.6 * 1024**3),
    "cpu_intraop_threads": 2,
    "cpu_interop_threads": 1,
    "child_processes": 1,
    "poll_seconds": 0.2,
    "term_grace_seconds": 5.0,
    "checkpoint_payload_reads": 0,
    "model_constructions": 0,
    "games": 0,
    "pytest_runs": 0,
}
READ_SCOPE = (
    "max_json_reads/max_json_bytes count every evidence file the audit child opens: the v4 "
    "intent, the v4 final seal, the seal-bound failure attestation, each pinned prior-failure "
    "file and every saved record under the v4 run root. Source-closure hashing (frozen v4 "
    "closure and audit-only closure) is reported separately and bounded by "
    "audit.source_authentication."
)
ZERO_WORK_BASIS = (
    "structural guarantees, not measured counters: checkpoint_payload_reads and "
    "model_constructions rest on the Records suffix whitelist (JSON/config only) and the "
    "forbidden-module check (torch, numpy, src, psutil, pytest); games and pytest_runs on "
    "that check; child_processes on one supervised launch whose sampled descendant count "
    "must stay 0"
)
SCOPE = {
    "qualification_scope": "interface/accounting audit PASS on saved admission-v4 evidence",
    "world_scope": (
        "shakedown world indices 2/3 are shared with Watch/Play; no independent world "
        "coverage claim"
    ),
    "subtest_provenance_expected": "schema1-structural-inference",
    "gameplay_qualification_claim": False,
    "behavioral_improvement_claim": False,
    "promotion_authority": False,
}
MAX_WINDOW_SECONDS = 7200
MAX_INTENT_BYTES = 1024**2
MAX_SOURCE_BYTES = 4 * 1024**2
MAX_CHILD_RESULT_BYTES = 8 * 1024**2
CHILD_RESULT = "child-result.json"
CHILD_PRECONDITION_FILES = ("started.json", "admitted.json", "child.log")
CHILD_PYCACHE = "child-pycache-unused"
FORBIDDEN_MODULE_PREFIXES = ("torch", "numpy", "src", "psutil", "pytest", "_pytest")
INTENT_KEYS = {
    "schema",
    "attempt_id",
    "study_id",
    "prepared_utc",
    "deadline_utc",
    "output_root",
    "output_dir",
    "audited",
    "prior_failure_files",
    "root_failure_path",
    "audit_source",
    "supervisor_source",
    "python",
    "caps",
    "read_scope",
    "scope",
    "authorization",
    "retry_authorized",
    "promotion",
}


@dataclass(frozen=True)
class Pins:
    """Identities the run command accepts; the CLI uses the real admission-v4 values."""

    v4_admission_root: Path
    v4_intent_sha256: str
    v4_final_seal_sha256: str
    output_root: Path
    supervisor_source: Path = SUPERVISOR_SOURCE
    python: str = PYTHON


DEFAULT_PINS = Pins(V4_ADMISSION_ROOT, V4_INTENT_SHA256, V4_FINAL_SEAL_SHA256, OUTPUT_ROOT)


class AttemptInterrupted(BaseException):
    """Raised by the run's SIGTERM/SIGHUP handler so the attempt closes with a record."""


def require(condition: bool, message: str) -> None:
    """Keep every check enabled under optimized Python."""
    if not condition:
        raise ValueError("audit-only: " + message)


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
    signature = lambda row: (row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns)  # noqa: E731
    require(
        signature(before) == signature(after) == signature(info) and len(payload) == info.st_size,
        "file changed while read: " + str(path),
    )
    return payload


def _decode(payload: bytes) -> Any:
    return json.loads(payload, object_pairs_hook=audit._pairs, parse_constant=audit._nonfinite)


def _durable(path: Path, value: dict) -> str:
    """Create a record exactly once, fsync it and its directory."""
    sha = audit.write_once(path, value)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return sha


def _write_new_nofollow(path: Path, value: dict) -> str:
    """Create a new regular file without following any symlink at its final component."""
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o644)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return hashlib.sha256(payload).hexdigest()


def _sealed_file(admission: Path, name: str, sha256: str) -> dict[str, str]:
    return {"path": str(admission / name), "sha256": sha256}


# --------------------------------------------------------------------------- intent


def build_intent(
    *,
    prepared_utc: str,
    deadline_utc: str,
    authorization_quote: str,
    authorization_utc: str,
    v4_intent_sha256: str,
    v4_final_seal_sha256: str,
    v4_failure_attestation_sha256: str,
    v4_root_started_sha256: str,
    prior_failure_files: Mapping[str, str],
    audit_source_files: Mapping[str, str],
    audit_source_commit: str,
    supervisor_sha256: str,
    v4_admission_root: Path = V4_ADMISSION_ROOT,
    output_root: Path = OUTPUT_ROOT,
    repo: Path = REPO,
    python: str = PYTHON,
    supervisor_source: Path = SUPERVISOR_SOURCE,
) -> dict[str, Any]:
    """Return the audit-only intent for explicit inputs; pure, no filesystem access."""
    v4_admission_root, output_root = Path(v4_admission_root), Path(output_root)
    run_root = v4_admission_root / "run"
    intent = {
        "schema": SCHEMA,
        "attempt_id": ATTEMPT_ID,
        "study_id": STUDY,
        "prepared_utc": prepared_utc,
        "deadline_utc": deadline_utc,
        "output_root": str(output_root),
        "output_dir": str(output_root / "output"),
        "audited": {
            "v4_admission_root": str(v4_admission_root),
            "v4_intent": _sealed_file(v4_admission_root, "intent.json", v4_intent_sha256),
            "v4_final_seal": _sealed_file(
                v4_admission_root, "final-seal.json", v4_final_seal_sha256
            ),
            "v4_failure_attestation": _sealed_file(
                v4_admission_root, "failure-attestation.json", v4_failure_attestation_sha256
            ),
            "v4_root_started": _sealed_file(run_root, "started.json", v4_root_started_sha256),
            "v4_run_root": str(run_root),
            "v4_attempt_id": V4_ATTEMPT_ID,
            "v4_source_revision": V4_SOURCE_REVISION,
            "v4_seal_status": V4_SEAL_STATUS,
        },
        "prior_failure_files": dict(sorted(prior_failure_files.items())),
        "root_failure_path": str(run_root / ROOT_FAILURE_RELATIVE),
        "audit_source": {
            "repo": str(Path(repo)),
            "git_commit": audit_source_commit,
            "files": dict(sorted(audit_source_files.items())),
        },
        "supervisor_source": {"path": str(supervisor_source), "sha256": supervisor_sha256},
        "python": python,
        "caps": dict(CAPS),
        "read_scope": READ_SCOPE,
        "scope": dict(SCOPE),
        "authorization": {"quote": authorization_quote, "recorded_utc": authorization_utc},
        "retry_authorized": False,
        "promotion": False,
    }
    validate_intent(intent)
    return intent


def validate_intent(intent: Any, pins: Pins | None = None) -> None:
    """Reject anything but the one audit-only attempt with fixed caps and scope."""
    require(isinstance(intent, dict) and set(intent) == INTENT_KEYS, "intent key set")
    require(
        intent["schema"] == SCHEMA
        and intent["attempt_id"] == ATTEMPT_ID
        and intent["study_id"] == STUDY
        and intent["retry_authorized"] is False
        and intent["promotion"] is False,
        "audit-only identity, retry or promotion",
    )
    caps = intent["caps"]
    require(caps == CAPS and all(type(caps[k]) is type(CAPS[k]) for k in CAPS), "fixed caps")
    require(intent["scope"] == SCOPE and intent["read_scope"] == READ_SCOPE, "fixed scope")
    prepared, deadline = _time(intent["prepared_utc"]), _time(intent["deadline_utc"])
    window = (deadline - prepared).total_seconds()
    require(
        caps["audit_seconds"] + caps["handoff_reserve_seconds"] <= window <= MAX_WINDOW_SECONDS,
        "deadline must be prospective and leave the audit cap plus handoff reserve",
    )
    authorization = intent["authorization"]
    require(
        isinstance(authorization, dict)
        and set(authorization) == {"quote", "recorded_utc"}
        and isinstance(authorization["quote"], str)
        and authorization["quote"].strip() != ""
        and _time(authorization["recorded_utc"]) <= prepared,
        "explicit recorded authorization",
    )
    output_root = Path(intent["output_root"])
    audited = intent["audited"]
    admission = Path(audited["v4_admission_root"])
    run_root = admission / "run"
    require(output_root.is_absolute() and admission.is_absolute(), "absolute roots")
    require(
        not _inside(output_root, admission) and not _inside(admission, output_root),
        "audit-only output must be outside admission-v4",
    )
    require(intent["output_dir"] == str(output_root / "output"), "output directory boundary")
    sealed = ("v4_intent", "v4_final_seal", "v4_failure_attestation", "v4_root_started")
    require(
        isinstance(audited, dict)
        and all(isinstance(audited.get(key), dict) for key in sealed)
        and all(_sha(audited[key].get("sha256")) for key in sealed),
        "audited admission-v4 bindings",
    )
    require(
        audited
        == {
            "v4_admission_root": str(admission),
            "v4_intent": _sealed_file(admission, "intent.json", audited["v4_intent"]["sha256"]),
            "v4_final_seal": _sealed_file(
                admission, "final-seal.json", audited["v4_final_seal"]["sha256"]
            ),
            "v4_failure_attestation": _sealed_file(
                admission,
                "failure-attestation.json",
                audited["v4_failure_attestation"]["sha256"],
            ),
            "v4_root_started": _sealed_file(
                run_root, "started.json", audited["v4_root_started"]["sha256"]
            ),
            "v4_run_root": str(run_root),
            "v4_attempt_id": V4_ATTEMPT_ID,
            "v4_source_revision": V4_SOURCE_REVISION,
            "v4_seal_status": V4_SEAL_STATUS,
        },
        "audited admission-v4 bindings",
    )
    prior = intent["prior_failure_files"]
    require(
        isinstance(prior, dict)
        and set(prior) == {str(run_root / name) for name in PRIOR_FAILURE_RELATIVE}
        and all(_sha(value) for value in prior.values())
        and intent["root_failure_path"] == str(run_root / ROOT_FAILURE_RELATIVE),
        "pinned prior-failure evidence",
    )
    source = intent["audit_source"]
    repo = Path(source["repo"])
    require(
        set(source) == {"repo", "git_commit", "files"}
        and repo.is_absolute()
        and re.fullmatch(r"[0-9a-f]{40}", source["git_commit"]) is not None
        and set(source["files"]) == {str(repo / name) for name in AUDIT_SOURCE_RELATIVE}
        and all(_sha(value) for value in source["files"].values()),
        "audit-only source closure",
    )
    require(not _inside(repo, admission) and not _inside(repo, output_root), "source location")
    supervisor = intent["supervisor_source"]
    require(
        set(supervisor) == {"path", "sha256"}
        and Path(supervisor["path"]).is_absolute()
        and _sha(supervisor["sha256"]),
        "supervisor source binding",
    )
    require(Path(intent["python"]).is_absolute(), "interpreter path")
    if pins is not None:
        require(
            admission == Path(pins.v4_admission_root)
            and audited["v4_intent"]["sha256"] == pins.v4_intent_sha256
            and audited["v4_final_seal"]["sha256"] == pins.v4_final_seal_sha256
            and output_root == Path(pins.output_root),
            "intent differs from the pinned admission-v4 identity or output root",
        )
        require(
            Path(supervisor["path"]) == Path(pins.supervisor_source)
            and intent["python"] == pins.python,
            "intent differs from the pinned supervisor or interpreter",
        )


def load_intent(path: Path, expected_sha256: str, pins: Pins | None = None) -> dict[str, Any]:
    """Authenticate the intent by the hash given on the command line, then validate it."""
    require(_sha(expected_sha256), "intent hash argument")
    payload = _read_regular(Path(path), MAX_INTENT_BYTES)
    require(hashlib.sha256(payload).hexdigest() == expected_sha256, "intent identity differs")
    intent = _decode(payload)
    validate_intent(intent, pins)
    require(Path(path) == Path(intent["output_root"]) / "intent.json", "intent location")
    return intent


def check_deadline(intent: dict, now: datetime, needed_seconds: float, message: str) -> None:
    remaining = (_time(intent["deadline_utc"]) - now).total_seconds()
    require(remaining >= needed_seconds, message)


# ------------------------------------------------------------------ source identity


def verify_audit_source(intent: dict) -> dict[str, Any]:
    """Hash this module, the corrected audit and heartbeat before any evidence read."""
    files = intent["audit_source"]["files"]
    loaded = {
        str(Path(module.__file__).resolve())
        for module in (sys.modules[__name__], audit, heartbeat_module)
    }
    require(loaded == set(files), "loaded audit-only source differs from the admitted closure")
    total = 0
    for name, expected in sorted(files.items()):
        payload = _read_regular(Path(name), MAX_SOURCE_BYTES)
        total += len(payload)
        require(
            hashlib.sha256(payload).hexdigest() == expected,
            "audit-only source byte identity differs: " + name,
        )
    return {
        "files": len(files),
        "bytes": total,
        "closure_sha256": audit.digest(files),
        "git_commit": intent["audit_source"]["git_commit"],
    }


def load_supervisor(path: Path, payload: bytes) -> Any:
    """Exec the verified bytes as a helper module; never invoke the supervisor's main.

    The code executed is compiled from exactly the hashed payload, so there is no
    second read of the file between the check and the use.
    """
    name = "bridge_audit_only_supervisor_helpers"
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(payload, str(path), "exec", dont_inherit=True), module.__dict__)  # noqa: S102
    return module


def load_verified_supervisor(intent: dict) -> Any:
    binding = intent["supervisor_source"]
    payload = _read_regular(Path(binding["path"]), MAX_SOURCE_BYTES)
    require(hashlib.sha256(payload).hexdigest() == binding["sha256"], "supervisor identity")
    return load_supervisor(Path(binding["path"]), payload)


# ------------------------------------------------------------------- bounded reads


class ReadLedger:
    """Reserve every evidence read against the intent caps before its bytes are read."""

    def __init__(self, max_reads: int, max_bytes: int) -> None:
        self.max_reads, self.max_bytes = max_reads, max_bytes
        self.reads = 0
        self.bytes = 0
        self.files: list[str] = []

    def charge(self, path: Path, size: int) -> None:
        require(self.reads + 1 <= self.max_reads, "audit-only JSON read cap exceeded")
        require(self.bytes + size <= self.max_bytes, "audit-only JSON byte cap exceeded")
        self.reads += 1
        self.bytes += size
        self.files.append(str(path))

    def summary(self) -> dict[str, Any]:
        return {
            "json_reads": self.reads,
            "json_bytes": self.bytes,
            "max_json_reads": self.max_reads,
            "max_json_bytes": self.max_bytes,
            "files": list(self.files),
        }


class CappedRecords(audit.Records):
    """audit.Records whose every new file is charged to a shared read ledger first."""

    def __init__(self, root: Path, ledger: ReadLedger) -> None:
        super().__init__(root)
        self.ledger = ledger

    def read(self, path: str | Path, expected: str | None = None) -> Any:
        source = Path(path)
        if not source.is_absolute():
            source = self.root / source
        source = source.resolve(strict=True)
        require(source.is_relative_to(self.root), "artifact escapes audited root")
        if source not in self.cache:
            size = source.stat().st_size
            self.ledger.charge(source, size)
            before = self.bytes_read
            value = super().read(source, expected)
            require(self.bytes_read - before == size, "read size differs from its reservation")
            return value
        return super().read(source, expected)


def hash_pinned(path: Path, expected: str, ledger: ReadLedger) -> bytes:
    """Charge, read and compare one pinned file of any type; return its verified bytes."""
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode), "pinned prior-failure file is not regular: " + str(path))
    ledger.charge(path, info.st_size)
    payload = _read_regular(path, MAX_INTENT_BYTES)
    actual = hashlib.sha256(payload).hexdigest()
    require(actual == expected, "pinned prior-failure file differs: " + str(path))
    return payload


def _raise(error: OSError) -> None:
    raise error


def tree_snapshot(root: Path) -> dict[str, Any]:
    """Stat-only inventory of a tree (path, kind, size, mtime_ns, mode, inode); no reads.

    Unreadable directories raise instead of being skipped. ``ctime_ns`` is kept
    outside the compared entries: it is reported as advisory only, since the OS
    may touch it (for example extended-attribute updates) without a content change.
    """
    root = Path(root)
    info = root.lstat()
    require(stat.S_ISDIR(info.st_mode), "snapshot root is not a directory: " + str(root))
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
        "digest": audit.digest(entries),
        "entries": entries,
        "ctime_ns": ctimes,
    }


def verify_prior_failure(intent: dict, ledger: ReadLedger) -> dict[str, Any]:
    """Every pinned prior-failure file exists with its bytes; run/audit holds no others.

    The prior audit failure record must also be exactly the diagnosed
    fixture-phase INVALID_STOP this correction addresses.
    """
    run_root = Path(intent["audited"]["v4_run_root"])
    pinned = intent["prior_failure_files"]
    payloads: dict[str, bytes] = {}
    for name, expected in sorted(pinned.items()):
        path = Path(name)
        require(path.is_file() and not path.is_symlink(), "pinned prior-failure missing: " + name)
        payloads[name] = hash_pinned(path, expected, ledger)
    audit_failure = _decode(payloads[str(run_root / "audit/output/failure.json")])
    require(
        audit_failure == PRIOR_AUDIT_FAILURE,
        "prior audit failure is not the diagnosed fixture-phase INVALID_STOP",
    )
    audit_dir = run_root / "audit"
    listing = tree_snapshot(audit_dir)["entries"]
    require(all(row["kind"] in {"dir", "file"} for row in listing), "unexpected prior audit entry")
    present = {str(audit_dir / row["path"]) for row in listing if row["kind"] == "file"}
    expected = {name for name in pinned if Path(name).is_relative_to(audit_dir)}
    require(present == expected, "unpinned or missing prior audit-failure file")
    require(
        not (audit_dir / "output/report.json").exists()
        and not (audit_dir / "output/audit-evidence.json").exists()
        and not (audit_dir / "completed.json").exists(),
        "prior audit was not a failure",
    )
    return {
        "files": dict(sorted(pinned.items())),
        "count": len(pinned),
        "audit_failure": audit_failure,
    }


def verify_attestation(
    intent: dict, seal: dict, meta: CappedRecords, prior: dict
) -> dict[str, Any]:
    """Anchor saved v4 bytes to the seal-bound failure attestation, not to disk state.

    The final seal (hard-pinned) binds the attestation, which records the
    intent, the root failure and every stage's receipt hashes as sealed.
    """
    audited = intent["audited"]
    binding = audited["v4_failure_attestation"]
    require(
        seal["bindings"].get(binding["path"]) == binding["sha256"],
        "failure attestation is not the one bound by the final seal",
    )
    attestation = meta.read(Path(binding["path"]), binding["sha256"])
    run_root = Path(audited["v4_run_root"])
    pinned = intent["prior_failure_files"]
    root_failure_sha = pinned[intent["root_failure_path"]]
    require(
        isinstance(attestation, dict)
        and attestation.get("schema") == ATTESTATION_SCHEMA
        and attestation.get("attempt_id") == audited["v4_attempt_id"]
        and attestation.get("study_id") == STUDY
        and attestation.get("intent_sha256") == audited["v4_intent"]["sha256"]
        and attestation.get("source_revision") == audited["v4_source_revision"]
        and attestation.get("status") == audited["v4_seal_status"]
        and attestation.get("window_status") == "CLOSED"
        and attestation.get("audit_completed") is False
        and attestation.get("retry_authorized") is False
        and attestation.get("promotion") is False
        and attestation.get("qualification_claim") is False,
        "failure attestation identity",
    )
    require(
        attestation.get("root_failure_sha256") == root_failure_sha
        and attestation.get("audit_failure") == prior["audit_failure"],
        "failure attestation disagrees with the pinned prior failures",
    )
    stages = attestation.get("stages")
    require(
        isinstance(stages, list)
        and [row.get("stage_id") for row in stages if isinstance(row, dict)] == list(audit.STAGES),
        "failure attestation stage inventory",
    )
    audit_row = stages[-1]
    for relative, key in AUDIT_STAGE_ATTESTED.items():
        require(
            _sha(audit_row.get(key)) and pinned[str(run_root / relative)] == audit_row[key],
            "failure attestation disagrees with pinned audit-stage file: " + relative,
        )
    completed: dict[str, str] = {}
    for row in stages[:-1]:
        for relative, key in COMPLETED_STAGE_ATTESTED.items():
            require(_sha(row.get(key)), "failure attestation stage hash: " + row["stage_id"])
            completed[str(run_root / row["stage_id"] / relative)] = row[key]
    return {"attestation": attestation, "completed_stage_files": completed}


# -------------------------------------------------------------------- audit child


def forbidden_modules() -> list[str]:
    """Model, array, game or watchdog modules must never load in the audit child."""
    return sorted(
        name for name in sys.modules if name.split(".", 1)[0] in FORBIDDEN_MODULE_PREFIXES
    )


def audit_saved_evidence(
    intent: dict, *, ledger: ReadLedger | None = None, started: float | None = None
) -> dict[str, Any]:
    """Authenticate v4 identity and sealed anchors, then run the corrected validators."""
    started = time.monotonic() if started is None else started
    caps = intent["caps"]
    if ledger is None:
        ledger = ReadLedger(caps["max_json_reads"], caps["max_json_bytes"])
    audited = intent["audited"]
    admission = Path(audited["v4_admission_root"])
    run_root = Path(audited["v4_run_root"])
    meta = CappedRecords(admission, ledger)
    v4_path = Path(audited["v4_intent"]["path"])
    v4_sha = audited["v4_intent"]["sha256"]
    v4 = meta.read(v4_path, v4_sha)
    seal = meta.read(Path(audited["v4_final_seal"]["path"]), audited["v4_final_seal"]["sha256"])
    require(
        isinstance(seal, dict)
        and seal.get("status") == audited["v4_seal_status"]
        and seal.get("window_status") == "CLOSED"
        and isinstance(seal.get("bindings"), dict)
        and seal["bindings"].get(str(v4_path)) == v4_sha
        and seal.get("source_revision") == audited["v4_source_revision"]
        and seal.get("retry_authorized") is False
        and seal.get("promotion") is False,
        "admission-v4 final seal does not close this intent",
    )
    require(
        isinstance(v4, dict)
        and v4.get("attempt_id") == audited["v4_attempt_id"]
        and v4.get("source_revision") == audited["v4_source_revision"]
        and Path(v4.get("output_root", "")) == run_root,
        "audited admission-v4 intent identity",
    )
    supervisor = intent["supervisor_source"]
    require(
        isinstance(v4.get("source_sha256"), dict)
        and v4["source_sha256"].get(supervisor["path"]) == supervisor["sha256"],
        "supervisor differs from the reviewed admission-v4 closure",
    )
    prior = verify_prior_failure(intent, ledger)
    anchors = verify_attestation(intent, seal, meta, prior)
    root_failure_sha = intent["prior_failure_files"][intent["root_failure_path"]]
    records = CappedRecords(run_root, ledger)
    # Pre-read every sealed or pinned run record into the same cache with its
    # expected hash, so the validators below only ever see authenticated bytes.
    records.read("started.json", audited["v4_root_started"]["sha256"])
    root_failure = records.read(ROOT_FAILURE_RELATIVE, root_failure_sha)
    require(
        root_failure == anchors["attestation"]["root_failure"],
        "saved root failure differs from the attested record",
    )
    attested = anchors["completed_stage_files"]
    for name, expected in sorted(attested.items()):
        records.read(Path(name), expected)
    saved = audit.validate_saved_qualification(
        v4,
        v4_sha,
        run_root,
        None,
        records=records,
        audit_source=Path(v4["repo"]) / FROZEN_AUDIT_RELATIVE,
        expected_root_failure=root_failure_sha,
    )
    authenticated = {str(path): row[0] for path, row in sorted(meta.cache.items())}
    authenticated.update({str(path): row[0] for path, row in sorted(records.cache.items())})
    for name, expected in attested.items():
        require(
            authenticated.get(str(Path(name).resolve())) == expected,
            "attested stage record changed identity: " + name,
        )
    fixtures = saved["carry_evidence"]["carried_fixture_cases"]
    require(
        fixtures["subtest_provenance"] == intent["scope"]["subtest_provenance_expected"],
        "fixture subtest provenance label",
    )
    forbidden = forbidden_modules()
    require(not forbidden, "audit child imported forbidden modules: " + ",".join(forbidden))
    reads = ledger.summary()
    require(
        reads["json_reads"] <= caps["max_json_reads"]
        and reads["json_bytes"] <= caps["max_json_bytes"],
        "audit-only read cap exceeded",
    )
    return {
        "audited_intent_sha256": v4_sha,
        "v4_final_seal_sha256": audited["v4_final_seal"]["sha256"],
        "v4_failure_attestation_sha256": audited["v4_failure_attestation"]["sha256"],
        "v4_seal_status": audited["v4_seal_status"],
        "prior_failure_evidence": prior,
        "attested_stage_files": dict(sorted(attested.items())),
        "authenticated_files": dict(sorted(authenticated.items())),
        "audited_prior_stages": list(audit.STAGES[:-1]),
        "cell_ids": saved["cell_ids"],
        "new_heartbeat_cases": saved["heartbeat_summary"],
        "carried_qualification_evidence": saved["carry_evidence"],
        "prior_physical_counters": saved["totals"],
        "subtest_provenance": fixtures["subtest_provenance"],
        "fixture_subtest_reports": fixtures["subtest_reports"],
        "frozen_source_authentication": saved["sources"],
        "reads": reads,
        "forbidden_modules_imported": forbidden,
        "checkpoint_payload_reads": 0,
        "model_constructions": 0,
        "games": 0,
        "pytest_runs": 0,
        "zero_work_basis": ZERO_WORK_BASIS,
        "child_elapsed_seconds": time.monotonic() - started,
    }


def child_preconditions(result_path: Path, nonce: str, pins: Pins) -> None:
    """Only the supervised run's own child may proceed; checked before any evidence read.

    The result path is a hard constant of the pinned output root, never inside
    admission-v4; ``output/`` must already hold the parent's started/admitted
    records and log, no result yet, the parent's pid, and the admitted nonce.
    """
    out = Path(pins.output_root) / "output"
    expected = out / CHILD_RESULT
    require(Path(result_path) == expected, "child result path")
    v4_root = Path(pins.v4_admission_root).resolve()
    require(
        not _inside(expected.resolve(), v4_root) and not _inside(expected, v4_root),
        "child result inside admission-v4",
    )
    require(
        out.is_dir() and not out.is_symlink() and out.resolve(strict=True) == out,
        "child output directory",
    )
    for name in CHILD_PRECONDITION_FILES:
        path = out / name
        require(path.is_file() and not path.is_symlink(), "child precondition missing: " + name)
    require(not os.path.lexists(expected), "child result already exists")
    started = _decode(_read_regular(out / "started.json", MAX_INTENT_BYTES))
    require(
        isinstance(started, dict) and started.get("pid") == os.getppid(),
        "child is not supervised by the recorded run parent",
    )
    admitted = _decode(_read_regular(out / "admitted.json", MAX_INTENT_BYTES))
    require(
        isinstance(admitted, dict)
        and isinstance(nonce, str)
        and len(nonce) == 32
        and admitted.get("child_nonce") == nonce,
        "child nonce differs from the admitted launch",
    )


def audit_child(
    intent_path: Path, intent_sha: str, result_path: Path, nonce: str, *, pins: Pins = DEFAULT_PINS
) -> int:
    """Run inside the bounded child: guards, own bytes, then evidence; write one result.

    A child that is not the supervised launch of the recorded run returns 1
    without reading evidence or writing anything.
    """
    started = time.monotonic()
    try:
        child_preconditions(Path(result_path), nonce, pins)
    except BaseException as exc:  # noqa: BLE001 - refuse without any record
        print(f"audit-only child refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    ledger: ReadLedger | None = None
    try:
        intent = load_intent(Path(os.path.abspath(intent_path)), intent_sha, pins)
        caps = intent["caps"]
        ledger = ReadLedger(caps["max_json_reads"], caps["max_json_bytes"])
        sources = verify_audit_source(intent)
        summary = audit_saved_evidence(intent, ledger=ledger, started=started)
        payload = {
            "schema_version": CHILD_SCHEMA,
            "status": "PASS",
            "attempt_id": ATTEMPT_ID,
            "audit_only_intent_sha256": intent_sha,
            "audit_source_authentication": sources,
            **summary,
        }
    except BaseException as exc:  # noqa: BLE001 - every failure closes the attempt
        payload = {
            "schema_version": CHILD_SCHEMA,
            "status": "INVALID_STOP",
            "attempt_id": ATTEMPT_ID,
            "error": f"{type(exc).__name__}: {exc}",
            "reads": ledger.summary() if ledger is not None else None,
            "retry_authorized": False,
        }
    _write_new_nofollow(Path(result_path), payload)
    return 0 if payload["status"] == "PASS" else 1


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
    except BaseException as exc:  # noqa: BLE001 - the child is still stopped below
        cause = f"watchdog_error: {type(exc).__name__}: {exc}"
    finally:
        if child.poll() is None:
            cause = cause or "unconfirmed_exit"
            termination = _stop_group(child, pgid, term_grace_seconds)
        elif _group_alive(pgid):
            cause = cause or "process_group_stragglers"
            termination = _stop_group(child, pgid, term_grace_seconds)
    return {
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


def child_command(
    intent: dict, intent_path: Path, intent_sha: str, result: Path, nonce: str
) -> list[str]:
    """Isolated interpreter running only this bound module's child entry point.

    ``-B`` with a nonexistent pycache prefix makes the child compile the
    authenticated ``.py`` bytes instead of loading any cached bytecode.
    """
    module = str(Path(__file__).resolve())
    require(module in intent["audit_source"]["files"], "unbound child entry point")
    pycache = Path(intent["output_dir"]) / CHILD_PYCACHE
    return [
        intent["python"],
        "-I",
        "-B",
        "-X",
        f"pycache_prefix={pycache}",
        module,
        "child",
        "--intent",
        str(intent_path),
        "--intent-sha256",
        intent_sha,
        "--result",
        str(result),
        "--nonce",
        nonce,
    ]


def child_environment(capacity: Mapping[str, str]) -> dict[str, str]:
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("PYTHON") and key != "SNAKE_DQN_DEVICE"
    }
    environment.update(capacity)
    environment["SNAKE_DQN_DEVICE"] = "cpu"
    return environment


# ---------------------------------------------------------------------- run parent


def _snapshot_summary(snapshot: dict) -> dict[str, Any]:
    return {key: snapshot[key] for key in ("root", "count", "digest")}


def _validate_child_result(result: Any, intent: dict, intent_sha: str) -> dict:
    caps = intent["caps"]
    require(
        isinstance(result, dict)
        and result.get("schema_version") == CHILD_SCHEMA
        and result.get("attempt_id") == ATTEMPT_ID,
        "child result identity",
    )
    require(result.get("status") == "PASS", "audit child failed: " + str(result.get("error")))
    reads = result["reads"]
    audited = intent["audited"]
    require(
        result["audit_only_intent_sha256"] == intent_sha
        and result["audited_intent_sha256"] == audited["v4_intent"]["sha256"]
        and result["v4_final_seal_sha256"] == audited["v4_final_seal"]["sha256"]
        and result["v4_failure_attestation_sha256"] == audited["v4_failure_attestation"]["sha256"],
        "child result bindings",
    )
    require(
        type(reads["json_reads"]) is int
        and type(reads["json_bytes"]) is int
        and reads["json_reads"] <= caps["max_json_reads"]
        and reads["json_bytes"] <= caps["max_json_bytes"],
        "audit-only read cap exceeded",
    )
    require(
        result["forbidden_modules_imported"] == []
        and all(result[key] == 0 for key in ("checkpoint_payload_reads", "model_constructions"))
        and result["games"] == 0
        and result["pytest_runs"] == 0
        and result["zero_work_basis"] == ZERO_WORK_BASIS,
        "audit child exceeded zero-work caps",
    )
    files = result["authenticated_files"]
    require(
        isinstance(files, dict) and files and all(_sha(value) for value in files.values()),
        "child authenticated file map",
    )
    require(
        result["subtest_provenance"] == intent["scope"]["subtest_provenance_expected"],
        "fixture subtest provenance label",
    )
    return result


def _child_reads_best_effort(path: Path) -> dict[str, int] | str:
    """Copy the child's own read counts on any path; 'unknown' when unavailable."""
    try:
        reads = _decode(_read_regular(path, MAX_CHILD_RESULT_BYTES))["reads"]
        counts = {key: reads[key] for key in ("json_reads", "json_bytes")}
        require(all(type(value) is int for value in counts.values()), "read counts")
        return counts
    except Exception:  # noqa: BLE001 - accounting only, never changes the verdict
        return "unknown"


def _remaining(intent: dict, now: datetime) -> float:
    return (_time(intent["deadline_utc"]) - now).total_seconds()


def _admitted_run(
    intent: dict, intent_path: Path, intent_sha: str, out: Path, closeout: dict, now: Callable
) -> dict:
    caps = intent["caps"]
    admission = Path(intent["audited"]["v4_admission_root"])
    supervisor = load_verified_supervisor(intent)
    capacity = supervisor.capacity_environment(caps["cpu_intraop_threads"])
    require(
        capacity.get("TORCH_NUM_INTEROP_THREADS") == str(caps["cpu_interop_threads"]),
        "interop thread cap",
    )
    supervisor.capacity_preflight(caps["min_available_ram_gib"])
    before = tree_snapshot(admission)
    closeout["v4_snapshot_before"] = _snapshot_summary(before)
    handles: list[Any] = []
    result = None
    try:
        handles = supervisor.acquire_all_slots()
        check_deadline(
            intent,
            now(),
            caps["audit_seconds"] + caps["handoff_reserve_seconds"],
            "audit and handoff reserve no longer fit after the lock",
        )
        load_intent(intent_path, intent_sha)
        verify_audit_source(intent)
        hardware = supervisor.capacity_preflight(caps["min_available_ram_gib"])
        nonce = secrets.token_hex(16)
        _durable(
            out / "admitted.json",
            {
                "utc": now().isoformat(),
                "hardware": hardware,
                "capacity_environment": capacity,
                "child_nonce": nonce,
            },
        )
        command = child_command(intent, intent_path, intent_sha, out / CHILD_RESULT, nonce)
        closeout["child_launches"] = 1
        closeout["remaining_seconds_at_launch"] = _remaining(intent, now())
        with (out / "child.log").open("x") as log:
            result = supervise_child(
                command,
                cwd=Path(intent["audit_source"]["repo"]),
                env=child_environment(capacity),
                log=log,
                wall_seconds=caps["audit_seconds"],
                rss_limit_bytes=caps["rss_bytes"],
                available_floor_bytes=caps["min_available_ram_bytes"],
                poll_seconds=caps["poll_seconds"],
                term_grace_seconds=caps["term_grace_seconds"],
            )
    finally:
        if handles:
            supervisor.close_slots(handles)
        closeout["child"] = result
        after = tree_snapshot(admission)
        closeout["v4_snapshot_after"] = _snapshot_summary(after)
        closeout["v4_tree_unchanged"] = before["entries"] == after["entries"]
        closeout["v4_ctime_changed_paths_advisory"] = sorted(
            path
            for path, value in after["ctime_ns"].items()
            if before["ctime_ns"].get(path) != value
        )
    require(closeout["v4_tree_unchanged"], "admission-v4 tree changed during the audit-only run")
    load_intent(intent_path, intent_sha)
    verify_audit_source(intent)
    require(
        result is not None
        and result["cause"] is None
        and result["termination"] == "natural_exit"
        and result["returncode"] == 0
        and result["confirmed_exit"] is True,
        "failed or ambiguous audit child",
    )
    require(result["max_descendants"] == 0, "audit child started descendant processes")
    require(result["elapsed_seconds"] <= caps["audit_seconds"], "audit wall cap exceeded")
    child_payload = _read_regular(out / CHILD_RESULT, MAX_CHILD_RESULT_BYTES)
    child = _validate_child_result(_decode(child_payload), intent, intent_sha)
    closeout["reads"] = {k: child["reads"][k] for k in ("json_reads", "json_bytes")}
    closeout["remaining_seconds_at_handoff"] = _remaining(intent, now())
    check_deadline(intent, now(), 0, "deadline passed before handoff")
    return {
        **{k: v for k, v in child.items() if k not in {"schema_version", "status"}},
        "schema_version": EVIDENCE_SCHEMA,
        "study_id": STUDY,
        "status": "PASS",
        "child_result_sha256": hashlib.sha256(child_payload).hexdigest(),
        "child_supervision": result,
        "v4_tree_unchanged": True,
        "v4_snapshot": _snapshot_summary(after),
        **_scope_fields(intent),
    }


def _scope_fields(intent: dict) -> dict[str, Any]:
    """Non-claims every audit-only record repeats; admission-v4 stays closed."""
    return {
        "qualification_scope": intent["scope"]["qualification_scope"],
        "world_scope": intent["scope"]["world_scope"],
        "v4_seal_status": intent["audited"]["v4_seal_status"],
        "admission_v4_reopened_or_requalified": False,
        "gameplay_qualification_claim": False,
        "behavioral_improvement_claim": False,
        "promotion_authority": False,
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
        "audit-only output root is a symlink or resolves into admission-v4",
    )
    return Path(intent["output_dir"])


def _install_interrupts(state: dict) -> dict:
    """SIGTERM/SIGHUP raise once while armed so the attempt closes with a record."""

    def handler(signum: int, frame: Any) -> None:
        name = signal.Signals(signum).name
        if state["armed"] and state["signal"] is None:
            state["signal"] = name
            raise AttemptInterrupted("received " + name)
        state["ignored_signals"].append(name)

    return {sig: signal.signal(sig, handler) for sig in (signal.SIGTERM, signal.SIGHUP)}


def run(
    intent_path: Path,
    intent_sha: str,
    *,
    pins: Pins = DEFAULT_PINS,
    now: Callable[[], datetime] = utc_now,
) -> dict[str, Any]:
    """Admit and run the audit-only attempt exactly once; return its closeout.

    Refusals before ``output/`` is created (intent identity, source identity,
    deadline, output boundary, an existing ``output/``) raise and leave no record.
    """
    started = time.monotonic()
    intent_path = Path(os.path.abspath(intent_path))
    intent = load_intent(intent_path, intent_sha, pins)
    sources = verify_audit_source(intent)
    caps = intent["caps"]
    check_deadline(
        intent,
        now(),
        caps["audit_seconds"] + caps["handoff_reserve_seconds"],
        "audit and handoff reserve do not fit before the deadline",
    )
    out = _check_output_boundary(intent, pins, intent_path)
    state: dict[str, Any] = {"armed": True, "signal": None, "ignored_signals": []}
    previous = _install_interrupts(state)
    try:
        out.mkdir(parents=False, exist_ok=False)  # write-once: a second run always refuses
        return _closed_attempt(intent, intent_path, intent_sha, out, sources, state, now, started)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _closed_attempt(
    intent: dict,
    intent_path: Path,
    intent_sha: str,
    out: Path,
    sources: dict,
    state: dict,
    now: Callable[[], datetime],
    started: float,
) -> dict[str, Any]:
    """Everything after ``output/`` exists ends in failure.json or PASS, then closeout."""
    closeout: dict[str, Any] = {
        "schema_version": CLOSEOUT_SCHEMA,
        "attempt_id": ATTEMPT_ID,
        "study_id": STUDY,
        "intent_sha256": intent_sha,
        "child_launches": 0,
        "precedence": "closeout.json and failure.json take precedence over report.json",
        **_scope_fields(intent),
    }
    try:
        require(
            out.resolve(strict=True) == out and not out.is_symlink(),
            "audit-only output directory does not resolve to itself",
        )
        _durable(
            out / "started.json",
            {
                "schema_version": CLOSEOUT_SCHEMA,
                "attempt_id": ATTEMPT_ID,
                "utc": now().isoformat(),
                "pid": os.getpid(),
                "intent_sha256": intent_sha,
                "audit_source": sources,
            },
        )
        evidence = _admitted_run(intent, intent_path, intent_sha, out, closeout, now)
        evidence_sha = _durable(out / "audit-evidence.json", evidence)
        report = {
            "schema_version": 1,
            "attempt_id": ATTEMPT_ID,
            "study_id": STUDY,
            "stage_id": STAGE_ID,
            "status": "PASS",
            "counters": dict.fromkeys(audit.COUNTERS, 0),
            "audited_intent_sha256": intent["audited"]["v4_intent"]["sha256"],
            "subtest_provenance": evidence["subtest_provenance"],
            **_scope_fields(intent),
            "artifacts": [{"path": "audit-evidence.json", "sha256": evidence_sha}],
        }
        closeout["report_sha256"] = _durable(out / "report.json", report)
        state["armed"] = False
        closeout["status"] = "AUDIT_ONLY_PASS"
    except BaseException as exc:  # noqa: BLE001 - every failure closes the attempt
        state["armed"] = False
        failure = {
            "schema_version": 1,
            "attempt_id": ATTEMPT_ID,
            "study_id": STUDY,
            "stage_id": STAGE_ID,
            "status": "INVALID_STOP",
            "error": f"{type(exc).__name__}: {exc}",
            "utc": now().isoformat(),
            "interrupted_by_signal": state["signal"],
            "report_written_before_failure": os.path.lexists(out / "report.json"),
            "evidence_written_before_failure": os.path.lexists(out / "audit-evidence.json"),
            "retry_authorized": False,
        }
        try:
            closeout["failure_sha256"] = _durable(out / "failure.json", failure)
        except OSError as write_error:
            closeout["failure_write_error"] = f"{type(write_error).__name__}: {write_error}"
        closeout["status"] = "INVALID_STOP"
        closeout["error"] = failure["error"]
    if "reads" not in closeout:
        closeout["reads"] = _child_reads_best_effort(out / CHILD_RESULT)
    closeout["interrupted_by_signal"] = state["signal"]
    closeout["ignored_signals"] = list(state["ignored_signals"])
    closeout["elapsed_seconds"] = time.monotonic() - started
    closeout["utc"] = now().isoformat()
    _durable(out / "closeout.json", closeout)
    return closeout


# ------------------------------------------------------------------------ prepare


def _git_blob_sha1(payload: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(payload) + payload).hexdigest()


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def cross_check_prior_pins(prior: Mapping[str, str], attestation: Any, run_root: Path) -> None:
    """Prior-failure pins must equal the sealed attestation wherever it records them.

    Only ``run/audit/output/heartbeat.json`` (and ``run/started.json``, pinned
    separately) are not attested; they are pinned on first use and reviewable.
    """
    require(
        isinstance(attestation, dict)
        and attestation.get("root_failure_sha256") == prior[str(run_root / ROOT_FAILURE_RELATIVE)],
        "root failure pin differs from the sealed attestation",
    )
    rows = [row for row in attestation.get("stages", []) if row.get("stage_id") == "audit"]
    require(len(rows) == 1, "sealed attestation audit-stage row")
    for relative, key in AUDIT_STAGE_ATTESTED.items():
        require(
            prior[str(run_root / relative)] == rows[0].get(key),
            "prior-failure pin differs from the sealed attestation: " + relative,
        )


def prepare(
    *, deadline_utc: str, authorization_quote: str, authorization_utc: str
) -> tuple[Path, str]:
    """Hash the real pinned inputs and write the intent once; never runs the audit."""
    commit = _git(REPO, "rev-parse", "HEAD")
    source_files = {}
    for relative in AUDIT_SOURCE_RELATIVE:
        payload = _read_regular(REPO / relative, MAX_SOURCE_BYTES)
        require(
            _git(REPO, "rev-parse", f"{commit}:{relative}") == _git_blob_sha1(payload),
            "audit-only source is not committed: " + relative,
        )
        source_files[str(REPO / relative)] = hashlib.sha256(payload).hexdigest()

    def sha(path: Path) -> str:
        return hashlib.sha256(_read_regular(path, MAX_INTENT_BYTES)).hexdigest()

    v4_payload = _read_regular(V4_ADMISSION_ROOT / "intent.json", MAX_INTENT_BYTES)
    seal_payload = _read_regular(V4_ADMISSION_ROOT / "final-seal.json", MAX_INTENT_BYTES)
    attestation_path = V4_ADMISSION_ROOT / "failure-attestation.json"
    attestation_payload = _read_regular(attestation_path, MAX_INTENT_BYTES)
    v4_intent_sha = hashlib.sha256(v4_payload).hexdigest()
    seal_sha = hashlib.sha256(seal_payload).hexdigest()
    attestation_sha = hashlib.sha256(attestation_payload).hexdigest()
    require(
        v4_intent_sha == V4_INTENT_SHA256
        and seal_sha == V4_FINAL_SEAL_SHA256
        and attestation_sha == V4_FAILURE_ATTESTATION_SHA256
        and _decode(seal_payload)["bindings"].get(str(attestation_path)) == attestation_sha,
        "v4 pins",
    )
    run_root = V4_ADMISSION_ROOT / "run"
    prior = {str(run_root / name): sha(run_root / name) for name in PRIOR_FAILURE_RELATIVE}
    cross_check_prior_pins(prior, _decode(attestation_payload), run_root)
    supervisor_sha = hashlib.sha256(_read_regular(SUPERVISOR_SOURCE, MAX_SOURCE_BYTES)).hexdigest()
    require(
        _decode(v4_payload)["source_sha256"].get(str(SUPERVISOR_SOURCE)) == supervisor_sha,
        "supervisor differs from the reviewed admission-v4 closure",
    )
    intent = build_intent(
        prepared_utc=utc_now().isoformat(),
        deadline_utc=deadline_utc,
        authorization_quote=authorization_quote,
        authorization_utc=authorization_utc,
        v4_intent_sha256=v4_intent_sha,
        v4_final_seal_sha256=seal_sha,
        v4_failure_attestation_sha256=attestation_sha,
        v4_root_started_sha256=sha(run_root / "started.json"),
        prior_failure_files=prior,
        audit_source_files=source_files,
        audit_source_commit=commit,
        supervisor_sha256=supervisor_sha,
    )
    OUTPUT_ROOT.mkdir(parents=False, exist_ok=False)
    path = OUTPUT_ROOT / "intent.json"
    return path, _durable(path, intent)


def main(argv: list[str] | None = None) -> int:
    """prepare: write the intent once. run: one supervised audit. child: internal only."""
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
            sub.add_argument("--result", type=Path, required=True)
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
        return 0 if closeout["status"] == "AUDIT_ONLY_PASS" else 1
    return audit_child(args.intent, args.intent_sha256, args.result, args.nonce)


if __name__ == "__main__":
    sys.exit(main())
