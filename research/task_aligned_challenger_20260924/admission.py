"""Source-only admission invariants for the one finite bridge qualification."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from research.task_aligned_challenger_20260924.physical import COUNTERS


def mandatory_sources(repo: Path, supervisor: Path) -> set[str]:
    """Enumerate only code/config trees, never research evidence or model payloads."""
    paths: set[Path] = {supervisor.resolve()}
    for directory in (
        repo / "src",
        repo / "web/backend",
        repo / "tests",
        repo / "research/task_aligned_challenger_20260924",
    ):
        paths.update(path.resolve() for path in directory.rglob("*.py") if path.is_file())
    for pattern in ("*.yaml", "*.yml"):
        paths.update(path.resolve() for path in (repo / "configs").rglob(pattern) if path.is_file())
    local = repo / "research/task_aligned_challenger_20260924"
    paths.add((local / "deployment.yaml").resolve())
    paths.add((local / "protocol.md").resolve())
    paths.add((local / "remaining-contract.md").resolve())
    paths.add((local / "audit-contract.md").resolve())
    paths.add((local / "counter-caps.json").resolve())
    paths.add((repo / "pytest.ini").resolve())
    paths.add((repo / "src/scripts/pqn_correctness_diagnostic.py").resolve())
    return {str(path) for path in paths}


def authenticate_source_closure(intent: dict[str, Any]) -> None:
    """Require the conservative complete inventory before any payload access."""
    mandatory = mandatory_sources(Path(intent["repo"]), Path(intent["supervisor_source"]))
    closure = intent["source_sha256"]
    if mandatory != set(closure):
        raise ValueError("incomplete conservative source/config/test closure")
    for filename, expected in closure.items():
        path = Path(filename)
        if path.suffix not in {".py", ".yaml", ".yml", ".md", ".json", ".ini"}:
            raise ValueError("non-source file in source authentication closure")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"source drift: {filename}")


def validate_counter_schema(intent: dict[str, Any]) -> None:
    """Keep every attempted-operation counter and forbid unexpected learning/saves."""
    if intent["counter_keys"] != list(COUNTERS):
        raise ValueError("counter schema differs from canonical physical ledger")
    for stage in intent["stages"]:
        caps = stage["counter_caps"]
        if set(caps) != set(COUNTERS):
            raise ValueError("incomplete physical caps")
        if any(type(value) is not int or value < 0 for value in caps.values()):
            raise ValueError("invalid physical cap")
        if caps["optimizer_updates"] != 0:
            raise ValueError("optimizer activity is forbidden")
        if caps["checkpoint_saves"] != (1 if stage["id"] == "fixtures" else 0):
            raise ValueError("only one new disposable synthetic serialization is permitted")
        if stage["id"] == "handoff" and caps != {
            key: (4 if key == "test_cases" else 0) for key in COUNTERS
        }:
            raise ValueError(
                "handoff has exactly four synthetic cases and no model/payload/game caps"
            )
        if stage["id"] == "heartbeat" and caps != {
            key: (7 if key == "test_cases" else 0) for key in COUNTERS
        }:
            raise ValueError("heartbeat has exactly seven new tests, zero physical model/game work")
        if stage["id"] == "audit" and any(caps.values()):
            raise ValueError("audit is saved-JSON/source only")


def validate_recovery_declaration(binding: dict[str, Any]) -> None:
    """Validate the fixed metadata-only recovery declaration without reading its prefix."""
    keys = {
        "failed_intent",
        "source_closeout",
        "namespaces",
        "namespace_intent",
        "namespace_events",
        "resolved_intent",
        "capture",
        "capture_events",
        "physical",
        "physical_events",
        "failure",
        "inputs",
        "e0",
        "config",
        "attestation",
    }
    if binding.get("schema_version") != "saved-prefix-recovery/v1":
        raise ValueError("explicit saved-prefix recovery schema required")
    inventory = binding["inventory"]
    if set(inventory) != keys or binding.get("retry_authorized") is not False:
        raise ValueError("fixed fifteen dependencies and no further retry required")
    if binding["metadata_caps"] != {
        "files": 15,
        "per_file_bytes": 1024**2,
        "total_bytes": 15 * 1024**2,
    }:
        raise ValueError("finite saved metadata allowance differs")
    old = Path(binding["source_output_root"])
    if not old.is_absolute() or not str(old).endswith("/admission-v2/run/capture/output"):
        raise ValueError("wrong failed-prefix output root")
    for key, entry in inventory.items():
        if entry["max_bytes"] != 1024**2:
            raise ValueError("metadata per-file cap differs")
        if key == "config":
            if (
                entry.get("path_from") != ["inputs", "config_path"]
                or entry.get("sha256_from") != ["inputs", "config_sha256"]
                or entry.get("within") != str(old / "freeze/config")
            ):
                raise ValueError("config must derive only from authenticated inputs")
        else:
            path = Path(entry["path"])
            if not path.is_absolute() or path.suffix not in {".json", ".jsonl"}:
                raise ValueError("only named absolute JSON metadata is admitted")
            if key == "e0":
                if path != old / "freeze/e0.json" or entry.get("sha256_from") != [
                    "inputs",
                    "e0",
                    "sha256",
                ]:
                    raise ValueError("E0 must derive only from authenticated inputs")
            elif re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", "")) is None:
                raise ValueError("metadata identity must be a full SHA256")
    auth = binding["authorization"]
    if (
        not Path(auth["path"]).is_absolute()
        or re.fullmatch(r"[0-9a-f]{64}", auth.get("sha256", "")) is None
    ):
        raise ValueError("new explicit user authorization binding required")
    if binding["failed_intent_sha256"] != inventory["failed_intent"]["sha256"]:
        raise ValueError("failed intent binding differs")
    costs = binding["inherited_counters"]
    if set(costs) != set(COUNTERS) or any(type(v) is not int or v < 0 for v in costs.values()):
        raise ValueError("complete permanent inherited physical costs required")
    if costs["checkpoint_loads"] != 1 or costs["optimizer_updates"] != 0:
        raise ValueError("inherited cost mismatch")


def validate_remaining_declaration(binding: dict[str, Any]) -> None:
    """Readless exact finite carry and shared-world declaration."""
    from research.task_aligned_challenger_20260924.remaining_qualification import validate_binding

    validate_binding(binding)
