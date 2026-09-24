"""Source-only admission invariants for the one finite bridge qualification."""

from __future__ import annotations

import hashlib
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
    paths.add((repo / "src/scripts/pqn_correctness_diagnostic.py").resolve())
    return {str(path) for path in paths}


def authenticate_source_closure(intent: dict[str, Any]) -> None:
    """Require the conservative complete inventory before any payload access."""
    mandatory = mandatory_sources(Path(intent["repo"]), Path(intent["supervisor_source"]))
    closure = intent["source_sha256"]
    if not mandatory <= set(closure):
        raise ValueError("incomplete conservative source/config/test closure")
    for filename, expected in closure.items():
        path = Path(filename)
        if path.suffix not in {".py", ".yaml", ".yml", ".md"}:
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
        if stage["id"] == "audit" and any(caps.values()):
            raise ValueError("audit is saved-JSON/source only")
