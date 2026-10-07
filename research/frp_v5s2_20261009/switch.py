#!/usr/bin/env python3
"""FRP-v5-S horizon switch (README D4): resolved once, before launch, recorded create-only.

* ``resolve --summary PATH`` reads FRP-v5-H's merged Phase R ``summary.json`` (written by
  ``research/frp_v5h_20261008/evaluate.py merge``) and fails closed unless it is a non-smoke
  summary of study ``frp-v5h-20261008`` (its ``schema`` is ``frp-v5h-20261008/screen/v1``; the
  merge records no separate study field) whose recorded decision-rule hashes (``rules`` /
  ``decision_rule_sha256`` / ``decision_rule_sha256_readme``) all equal FRP-v5-H's pinned
  ``3881acdf...77dd`` and whose ``decision.status`` is one of GO_H, GO_H_RECIPE (switch ON) or
  KILL_H, PARTIAL, INCOMPLETE, INVALID_ANALYSIS (switch OFF).
* ``resolve --absent-at-launch`` records OFF with the reason ``no FRP-v5-H decision at launch``
  (the owner's explicit choice), refused if any valid FRP-v5-H decision summary exists.
* Both forms enumerate every valid decision summary under FRP-v5-H's artifact root; ``--summary``
  must be under that root and be the only one (review S1). The enumeration is recorded.

The record ``<ARTIFACT_ROOT>/switch/horizon_switch.json`` is written create-only and is never
re-resolved (a later FRP-v5-H result does not change this study). :func:`load_switch` re-reads it
and re-verifies that the referenced summary still hashes the same; every step-0 write, fidelity
check, training run, ratification and Phase R shard reads it (fail closed if absent) and records
:func:`switch_sha256`.

Usage::

    ./venv/bin/python -m research.frp_v5s2_20261009.switch resolve --summary <summary.json>
    ./venv/bin/python -m research.frp_v5s2_20261009.switch resolve --absent-at-launch
    ./venv/bin/python -m research.frp_v5s2_20261009.switch show
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v5s2_20261009 import common, spec  # noqa: E402

SCHEMA = f"{spec.SCHEMA_PREFIX}/horizon-switch/v1"
V5H_SUMMARY_SCHEMA = f"{spec.FRP_V5H_STUDY_ID}/screen/v1"


class SwitchError(RuntimeError):
    """The horizon switch cannot be resolved or its record does not verify."""


def switch_path(root: Path = spec.SWITCH_DIR) -> Path:
    return Path(root) / spec.SWITCH_NAME


def summary_problems(summary: Mapping[str, Any]) -> list:
    """Why ``summary`` is not a valid FRP-v5-H Phase R decision (empty = valid)."""
    problems = []
    if summary.get("schema") != V5H_SUMMARY_SCHEMA:
        problems.append(
            f"schema {summary.get('schema')!r} is not FRP-v5-H's {V5H_SUMMARY_SCHEMA!r} "
            f"(study {spec.FRP_V5H_STUDY_ID})"
        )
    if summary.get("smoke") is not False:
        problems.append(f"smoke={summary.get('smoke')!r} (a plumbing smoke decides nothing)")
    pinned = spec.FRP_V5H_DECISION_RULE_SHA256
    recorded = {
        "decision_rule_sha256": summary.get("decision_rule_sha256"),
        "decision_rule_sha256_readme": summary.get("decision_rule_sha256_readme"),
        "rules.decision_rule_sha256": (summary.get("rules") or {}).get("decision_rule_sha256"),
    }
    for name, value in recorded.items():
        if value != pinned:
            problems.append(f"{name}={value!r} is not FRP-v5-H's pinned rule {pinned}")
    status = (summary.get("decision") or {}).get("status")
    if status not in spec.SWITCH_ON_STATUSES + spec.SWITCH_OFF_STATUSES:
        problems.append(f"decision.status {status!r} is not an FRP-v5-H decision status")
    return problems


def resolve_value(summary: Mapping[str, Any]) -> Dict[str, Any]:
    """``{"value", "status", "reason"}`` for a valid summary (raises :class:`SwitchError`)."""
    problems = summary_problems(summary)
    if problems:
        raise SwitchError(f"not a valid FRP-v5-H Phase R summary: {problems}")
    status = summary["decision"]["status"]
    value = spec.SWITCH_ON if status in spec.SWITCH_ON_STATUSES else spec.SWITCH_OFF
    return {
        "value": value,
        "status": status,
        "reason": f"FRP-v5-H Phase R decision {status} -> horizon switch {value} (README D4)",
    }


def decision_candidates(v5h_root: Path = spec.FRP_V5H_ROOT) -> list:
    """Every valid FRP-v5-H Phase R decision summary under ``v5h_root`` (review S1).

    A candidate is any ``summary.json`` below the root that passes :func:`summary_problems`
    (non-smoke, FRP-v5-H schema, pinned rule, a decision status). Unreadable files are skipped.
    """
    out = []
    root = Path(v5h_root)
    if not root.is_dir():
        return out
    for path in sorted(root.rglob("summary.json")):
        try:
            summary = common.read_json(path)
        except (OSError, ValueError):
            continue
        if not isinstance(summary, dict) or summary_problems(summary):
            continue
        out.append(
            {
                "path": str(path.resolve()),
                "sha256": common.sha256_file(path),
                "status": summary["decision"]["status"],
            }
        )
    return out


def build_record(
    summary_path: Optional[Path] = None,
    absent_at_launch: bool = False,
    v5h_root: Path = spec.FRP_V5H_ROOT,
) -> Dict[str, Any]:
    """The record to write (pure apart from reading the summaries and git state).

    Fail closed against owner choice (review S1): ``--absent-at-launch`` requires that no valid
    FRP-v5-H decision summary exists under ``v5h_root``; ``--summary`` must name a file under
    ``v5h_root`` that is the ONLY valid decision summary there. The enumeration is recorded.
    """
    if absent_at_launch == (summary_path is not None):
        raise SwitchError("pass exactly one of --summary and --absent-at-launch")
    candidates = decision_candidates(v5h_root)
    if absent_at_launch and candidates:
        raise SwitchError(
            f"--absent-at-launch refused: FRP-v5-H decision summaries exist: {candidates}"
        )
    if summary_path is not None:
        given = Path(summary_path).resolve()
        root = Path(v5h_root).resolve()
        if root not in given.parents:
            raise SwitchError(f"FRP-v5-H summary {given} is not under {root}")
        if given.is_file() and [c["path"] for c in candidates] != [str(given)]:
            raise SwitchError(
                f"{given} must be the only valid FRP-v5-H decision summary under {root}; "
                f"found {candidates}"
            )
    record: Dict[str, Any] = {
        "schema": SCHEMA,
        "study": spec.STUDY_ID,
        "created_utc": common.utc_now(),
        "git": common.git_state(),
        "rule": "ON iff FRP-v5-H's merged Phase R summary (non-smoke, pinned rule) says GO_H or "
        "GO_H_RECIPE; OFF for KILL_H / PARTIAL / INCOMPLETE / INVALID_ANALYSIS, or by the owner's "
        f"explicit '{spec.SWITCH_ABSENT_REASON}'; never re-resolved (README D4)",
        "frp_v5h_decision_rule_sha256": spec.FRP_V5H_DECISION_RULE_SHA256,
        "frp_v5h_root": str(Path(v5h_root)),
        "candidates_at_resolution": candidates,
    }
    if absent_at_launch:
        record.update(
            {
                "value": spec.SWITCH_OFF,
                "reason": spec.SWITCH_ABSENT_REASON,
                "summary": None,
            }
        )
        return record
    path = Path(summary_path).resolve()
    if not path.is_file():
        raise SwitchError(f"FRP-v5-H summary {path} does not exist")
    summary = common.read_json(path)
    resolved = resolve_value(summary)
    record.update(
        {
            "value": resolved["value"],
            "reason": resolved["reason"],
            "summary": {
                "path": str(path),
                "sha256": common.sha256_file(path),
                "status": resolved["status"],
                "schema": summary.get("schema"),
                "plan_digest": summary.get("plan_digest"),
                "created_utc": summary.get("created_utc"),
            },
        }
    )
    return record


def write_switch(
    summary_path: Optional[Path] = None,
    absent_at_launch: bool = False,
    root: Path = spec.SWITCH_DIR,
    v5h_root: Path = spec.FRP_V5H_ROOT,
) -> Path:
    """Resolve and write the record create-only (raises on any problem)."""
    record = build_record(summary_path, absent_at_launch, v5h_root)
    path = switch_path(root)
    if path.exists():
        raise SwitchError(f"{path} already exists (the switch is resolved once, create-only)")
    Path(root).mkdir(parents=True, exist_ok=True)
    common.write_new_json(path, record)
    return path


def record_problems(record: Mapping[str, Any]) -> list:
    """Why a written record is not a valid switch record (empty = valid)."""
    problems = []
    if record.get("schema") != SCHEMA or record.get("study") != spec.STUDY_ID:
        problems.append("schema/study")
    value = record.get("value")
    if value not in spec.SWITCH_VALUES:
        problems.append(f"value {value!r}")
    summary = record.get("summary")
    if summary is None:
        if value != spec.SWITCH_OFF or record.get("reason") != spec.SWITCH_ABSENT_REASON:
            problems.append("a record without a summary must be OFF / absent at launch")
        return problems
    path = Path(str(summary.get("path")))
    if not path.is_file():
        problems.append(f"the referenced summary {path} is missing")
        return problems
    if common.sha256_file(path) != summary.get("sha256"):
        problems.append(f"the referenced summary {path} changed after the switch was recorded")
        return problems
    try:
        resolved = resolve_value(common.read_json(path))
    except SwitchError as exc:
        problems.append(str(exc))
        return problems
    if resolved["value"] != value or resolved["status"] != summary.get("status"):
        problems.append("the recorded value does not follow from the referenced summary")
    return problems


def load_switch(root: Path = spec.SWITCH_DIR) -> Dict[str, Any]:
    """The recorded switch, re-verified, plus ``path`` and ``sha256`` (raises if absent/invalid)."""
    path = switch_path(root)
    if not path.is_file():
        raise SwitchError(
            f"no horizon switch record at {path}; the owner runs "
            "'python -m research.frp_v5s2_20261009.switch resolve ...' first (README D4)"
        )
    record = common.read_json(path)
    problems = record_problems(record)
    if problems:
        raise SwitchError(f"{path} does not verify: {problems}")
    return {**record, "path": str(path), "sha256": common.sha256_file(path)}


def switch_sha256(root: Path = spec.SWITCH_DIR) -> str:
    return load_switch(root)["sha256"]


def switch_record(doc: Mapping[str, Any]) -> Dict[str, Any]:
    """The short form every intent records."""
    return {
        "path": doc["path"],
        "sha256": doc["sha256"],
        "value": doc["value"],
        "reason": doc.get("reason"),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    resolve = sub.add_parser("resolve", help="resolve and record the switch (create-only)")
    group = resolve.add_mutually_exclusive_group(required=True)
    group.add_argument("--summary", type=Path)
    group.add_argument("--absent-at-launch", action="store_true")
    resolve.add_argument("--root", type=Path, default=spec.SWITCH_DIR)
    show = sub.add_parser("show", help="print the verified record")
    show.add_argument("--root", type=Path, default=spec.SWITCH_DIR)
    args = parser.parse_args(argv)
    try:
        if args.command == "resolve":
            path = write_switch(args.summary, args.absent_at_launch, args.root)
            print(f"[frp-v5s2] horizon switch recorded: {path}")
            print(json.dumps(switch_record(load_switch(args.root))))
            return 0
        print(json.dumps(switch_record(load_switch(args.root))))
        return 0
    except (SwitchError, FileExistsError, OSError, ValueError) as exc:
        return common.die(f"refusing: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
