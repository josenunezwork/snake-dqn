"""Independent saved-JSON audit of the finite bridge qualification.

This module is stdlib-only and never imports producers, PyTorch or game code.
It never opens checkpoint payloads and does not authorize promotion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from research.task_aligned_challenger_20260924.heartbeat import StageHeartbeat

COUNTERS = (
    "episodes",
    "game_constructions",
    "model_constructions",
    "raster_model_constructions",
    "apex_model_constructions",
    "model_forwards",
    "model_forward_rows",
    "activation_forwards",
    "checkpoint_loads",
    "checkpoint_saves",
    "checkpoint_file_opens",
    "checkpoint_read_calls",
    "checkpoint_bytes_reserved",
    "checkpoint_bytes_read",
    "frame_attempts",
    "frames_completed",
    "hero_transition_attempts",
    "actor_transition_attempts",
    "optimizer_updates",
    "test_cases",
    "parity_frames",
    "parity_actions",
    "lifecycle_frames",
)
AUDIT_SCHEMA = "task-aligned-bridge-remaining-qualification-audit/v1"
MAX_JSON_BYTES = 64 * 1024 * 1024
MAX_TOTAL_JSON_BYTES = 256 * 1024 * 1024
STUDY = "task-aligned-bridge-qualification-20260924"
STAGES = ("heartbeat", "shakedown", "watch", "play", "audit")
STAGE_SECONDS = (60, 3600, 600, 600, 900)
CARRIED_STAGES = ("handoff", "fixtures")
ORIGIN_STAGES = ("handoff", "fixtures", "shakedown", "watch", "play", "audit")
ORIGIN_SECONDS = (180, 900, 3600, 600, 600, 900)
# Pytest 9 logs each passed unittest.subTest as an extra "call" report (a
# SubtestReport built with an integer zero duration) before the outer call
# report. Schema-1 fixture rows dropped the report class, so only these
# source-pinned nodes may carry that shape, and only in exactly this count. The
# match is structural inference from saved rows, not recorded provenance.
LEGACY_SUBTEST_SOURCE = (
    "tests/test_strict_seed_provenance.py",
    "e1f7ed4f9b6ebc5d98d78d4d912d0bbe0c990c278ccbb5bf35f333a02c3fa4de",
)
LEGACY_SUBTEST_COUNTS = {
    "tests/test_strict_seed_provenance.py::StrictSeedProvenanceTests::"
    "test_rejects_duplicate_and_cross_namespace_ids": 3,
    "tests/test_strict_seed_provenance.py::StrictSeedProvenanceTests::"
    "test_rejects_narrowing_and_noninteger_ids_before_reads": 4,
}
FIXTURE_ROW_V1 = {"nodeid", "when", "outcome", "duration"}
FIXTURE_ROW_V2 = FIXTURE_ROW_V1 | {"report_type", "subtest"}
# The admission-v4 root closed with exactly this controller record after its audit
# child failed. Only a separately admitted audit-only run may accept it, by pinned
# bytes; the default audit still rejects any root closeout.
ROOT_FAILURE_KEYS = {"error", "retry_authorized", "status", "utc"}
ROOT_FAILURE_ERROR = "RuntimeError: failed or ambiguous child"
SOURCE_SHA256 = "8d67915ef1ea5dbb0804ffd8bf9874dedb27c95878bacdd5b5e5ae77682aa46f"
CHAMPION_SHA256 = "43d4e2c53919dd59416c145cf0ba7c4faf1c7f298eebbb1723146807d747ac93"


def require(condition: bool, message: str) -> None:
    """Keep all audit checks enabled under optimized Python."""
    if not condition:
        raise ValueError("qualification audit: " + message)


def digest(value: Any) -> str:
    """Hash canonical JSON rather than trusting a report's claimed identity."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _sha(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _pairs(rows: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in rows:
        require(key not in result, "duplicate JSON key: " + key)
        result[key] = value
    return result


def _nonfinite(value: str) -> None:
    raise ValueError("qualification audit: nonfinite JSON " + value)


class Records:
    """Read each named new JSON artifact once, bounded and byte authenticated."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve(strict=True)
        self.cache: dict[Path, tuple[str, Any]] = {}
        self.bytes_read = 0

    def read(self, path: str | Path, expected: str | None = None) -> Any:
        source = Path(path)
        if not source.is_absolute():
            source = self.root / source
        source = source.resolve(strict=True)
        require(source.is_relative_to(self.root), "artifact escapes qualification root")
        require(
            source.suffix in {".json", ".jsonl", ".yaml", ".yml", ".md"},
            "only saved JSON/config artifacts may be authenticated",
        )
        if source not in self.cache:
            with source.open("rb") as stream:
                before = os.fstat(stream.fileno())
                require(stat.S_ISREG(before.st_mode), "artifact is not a regular file")
                require(before.st_size <= MAX_JSON_BYTES, "JSON artifact exceeds byte cap")
                require(
                    self.bytes_read + before.st_size <= MAX_TOTAL_JSON_BYTES,
                    "aggregate JSON byte cap",
                )
                payload = stream.read(MAX_JSON_BYTES + 1)
                after = os.fstat(stream.fileno())
            current = source.stat()
            signature = lambda row: (row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns)
            require(
                signature(before) == signature(after) == signature(current),
                "artifact changed while being read",
            )
            require(len(payload) == before.st_size, "artifact read was incomplete")
            self.bytes_read += len(payload)
            decode = lambda data: json.loads(
                data, object_pairs_hook=_pairs, parse_constant=_nonfinite
            )
            if source.suffix == ".jsonl":
                require(payload.endswith(b"\n"), "unterminated JSONL prefix")
                value = [decode(line) for line in payload.splitlines()]
            elif source.suffix == ".json":
                value = decode(payload)
            else:
                value = None  # Configuration bytes are authenticated, never interpreted here.
            self.cache[source] = (hashlib.sha256(payload).hexdigest(), value)
        actual, value = self.cache[source]
        if expected is not None:
            require(_sha(expected) and actual == expected, "saved JSON byte identity differs")
        return value


def counters(value: Any, label: str) -> dict[str, int]:
    require(isinstance(value, dict) and set(value) == set(COUNTERS), label + " inventory")
    require(
        all(type(number) is int and number >= 0 for number in value.values()),
        label + " integer counts",
    )
    return value


def validate_physical(
    report: dict, events: list[dict], caps: dict, *, inherited_failure: bool = False
) -> dict[str, int]:
    """Reconstruct every reservation and compare its unique terminal receipt."""
    counters(caps, "physical caps")
    actual = counters(report["counters"], "physical report")
    expected_status = "INVALID_STOP" if inherited_failure else "PASS"
    require(
        report["caps"] == caps and report["status"] == expected_status, "physical terminal status"
    )
    require(
        report["counter_semantics"] == "attempts_reserved_before_operations"
        and report["retry_authorized"] is False
        and (
            isinstance(report["error"], str) and bool(report["error"])
            if inherited_failure
            else report["error"] is None
        ),
        "physical semantics or recovery",
    )
    require(
        len(events) >= 2 and events[0]["event"] == "started" and events[-1]["event"] == "finished",
        "physical ledger boundaries",
    )
    require(events[0]["caps"] == caps, "physical starting caps")
    accumulated = dict.fromkeys(COUNTERS, 0)
    episode_rows: list[dict] = []
    labels: set[str] = set()
    previous_time = -1.0
    for index, event in enumerate(events):
        require(isinstance(event, dict), "physical event shape")
        elapsed = event["journal_elapsed_seconds"]
        require(
            type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= previous_time,
            "physical event clock",
        )
        previous_time = elapsed
        kind = event["event"]
        if kind == "started":
            require(index == 0, "physical ledger restart")
        elif kind == "reserved":
            delta = event["delta"]
            require(isinstance(delta, dict) and set(delta) <= set(COUNTERS), "reservation names")
            for key, value in delta.items():
                require(type(value) is int and value >= 0, "reservation amount")
                accumulated[key] += value
                require(accumulated[key] <= caps[key], "physical cap exceeded: " + key)
        elif kind == "episode_completed":
            label = event["label"]
            require(isinstance(label, str) and label and label not in labels, "episode repeated")
            labels.add(label)
            row = {key: event[key] for key in ("label", "elapsed_seconds", "counters")}
            counters(row["counters"], "episode counters")
            episode_rows.append(row)
        elif kind == "finished":
            require(index == len(events) - 1, "physical completion is not unique and last")
            for key, value in report.items():
                if key != "elapsed_seconds":
                    require(event[key] == value, "physical finish/report differs: " + key)
        else:
            raise ValueError("qualification audit: denied, failed or unknown event " + str(kind))
    require(accumulated == actual, "physical reservations/report mismatch")
    require(
        episode_rows == report["episodes"] and len(labels) == actual["episodes"],
        "physical episode coverage",
    )
    require(actual["optimizer_updates"] == 0, "qualification performed learning")
    require(
        actual["model_constructions"]
        == actual["raster_model_constructions"] + actual["apex_model_constructions"],
        "model construction subcounts",
    )
    require(actual["frames_completed"] == actual["frame_attempts"], "unfinished frame")
    require(
        actual["checkpoint_bytes_read"] <= actual["checkpoint_bytes_reserved"],
        "unreserved checkpoint bytes",
    )
    return actual


def _time(value: Any) -> datetime:
    require(isinstance(value, str), "timestamp must be text")
    result = datetime.fromisoformat(value)
    require(result.tzinfo is not None, "timestamp must have a timezone")
    return result


def source_authentication(intent: dict, *, audit_source: Path | None = None) -> dict[str, Any]:
    """Hash only the explicitly frozen source/config inventory, never payloads.

    ``audit_source`` defaults to this file. A separately admitted audit-only run,
    whose own audit source is authenticated by its own intent, names the frozen
    audit.py instead; the whole frozen closure is still re-hashed either way.
    """
    closure = intent["source_sha256"]
    require(isinstance(closure, dict) and 0 < len(closure) <= 1000, "source closure bound")
    audit_path = Path(__file__) if audit_source is None else Path(audit_source)
    require(str(audit_path.resolve()) in closure, "audit source was not frozen")
    require(
        str(Path(intent["repo"]) / "pytest.ini") in closure,
        "new heartbeat pytest configuration was not frozen",
    )
    for relative in (
        "research/task_aligned_challenger_20260924/counter-caps.json",
        "research/task_aligned_challenger_20260924/remaining-contract.md",
        "research/task_aligned_challenger_20260924/audit-contract.md",
    ):
        require(
            str(Path(intent["repo"]) / relative) in closure,
            "new qualification source missing: " + relative,
        )
    total = 0
    for name, expected in closure.items():
        source = Path(name)
        require(
            source.is_absolute()
            and source.suffix in {".py", ".md", ".yaml", ".yml", ".toml", ".txt", ".ini", ".json"},
            "non-source file in source closure",
        )
        if source.suffix == ".json":
            require(
                source
                == Path(intent["repo"])
                / "research/task_aligned_challenger_20260924/counter-caps.json",
                "only the frozen counter declaration is a JSON source",
            )
        with source.open("rb") as stream:
            before = os.fstat(stream.fileno())
            require(stat.S_ISREG(before.st_mode), "source is not regular")
            total += before.st_size
            require(total <= 32 * 1024 * 1024, "source closure byte ceiling")
            payload = stream.read(before.st_size + 1)
            after = os.fstat(stream.fileno())
        require(
            before.st_size == len(payload) == after.st_size
            and before.st_mtime_ns == after.st_mtime_ns,
            "source changed while read",
        )
        require(
            _sha(expected) and hashlib.sha256(payload).hexdigest() == expected,
            "source byte identity differs: " + name,
        )
    return {"files": len(closure), "bytes": total, "closure_sha256": digest(closure)}


def validate_stages(
    intent: dict, intent_sha: str, records: Records, *, expected_root_failure: str | None = None
) -> dict[str, dict]:
    """Check four new completed children; root closes this audit separately.

    By default any root closeout is rejected. ``expected_root_failure`` is only
    for a separately admitted audit-only run: it is the pinned sha256 of the
    known root INVALID_STOP record, which must then exist with exactly that
    content, after every completed stage and before the deadline.
    """
    require(
        intent["schema_version"] == 1
        and intent["study_id"] == STUDY
        and intent["admitted"] is True
        and intent["attempt_id"] == "admission-v4"
        and intent["qualification_only"] is True,
        "qualification admission identity",
    )
    require(
        intent["device"] == "cpu"
        and intent["recovery_seconds"] == 0
        and intent["handoff_seconds"] == 120
        and intent["elapsed_window_seconds"] == 7200,
        "resource/recovery declaration",
    )
    require(intent["candidate_sha256"] == SOURCE_SHA256, "candidate substitution")
    require(set(intent["counter_keys"]) == set(COUNTERS), "controller counter inventory")
    stages = intent["stages"]
    names, seconds = STAGES, STAGE_SECONDS
    require([row["id"] for row in stages] == list(names), "stage order")
    require([row["cap_seconds"] for row in stages] == list(seconds), "stage wall caps")
    frozen, deadline = _time(intent["frozen_utc"]), _time(intent["deadline"])
    require((deadline - frozen).total_seconds() == 7200, "prospective deadline interval")
    root_started = records.read("started.json")
    require(
        root_started["study_id"] == STUDY and root_started["intent_sha256"] == intent_sha,
        "root start identity",
    )
    require(frozen <= _time(root_started["utc"]) < deadline, "root start outside interval")
    if expected_root_failure is None:
        require(
            not (records.root / "failure.json").exists()
            and not (records.root / "completed.json").exists(),
            "prior root closeout/recovery",
        )
        root_failure = None
    else:
        require(_sha(expected_root_failure), "pinned prior root failure identity")
        require(not (records.root / "completed.json").exists(), "prior root closeout/recovery")
        require((records.root / "failure.json").is_file(), "pinned prior root failure missing")
        root_failure = records.read("failure.json", expected_root_failure)
        require(
            isinstance(root_failure, dict)
            and set(root_failure) == ROOT_FAILURE_KEYS
            and root_failure["status"] == "INVALID_STOP"
            and root_failure["error"] == ROOT_FAILURE_ERROR
            and root_failure["retry_authorized"] is False,
            "prior root failure is not the known INVALID_STOP record",
        )
    prior_end = _time(root_started["utc"])
    results: dict[str, dict] = {}
    for index, stage in enumerate(stages[:-1]):
        name = stage["id"]
        require(stage["counter_caps"]["optimizer_updates"] == 0, "nonzero learning ceiling")
        start = records.read(f"{name}/started.json")
        admitted = records.read(f"{name}/admitted.json")
        receipt = records.read(f"{name}/completed.json")
        report = records.read(f"{name}/output/report.json", receipt["report_sha256"])
        supervisor = records.read(f"{name}/supervisor.json", receipt["supervisor_sha256"])
        require(
            start["stage_id"] == receipt["stage_id"] == report["stage_id"] == name, "stage identity"
        )
        require(
            start["intent_sha256"] == receipt["intent_sha256"] == intent_sha,
            "stage intent identity",
        )
        require(
            report["schema_version"] == receipt["schema_version"] == 1
            and report["study_id"] == STUDY
            and report["status"] == "PASS",
            "stage PASS",
        )
        require(
            start["device"] == "cpu" and start["cap_seconds"] == stage["cap_seconds"],
            "stage execution settings",
        )
        expected_seconds = sum(seconds[index:]) + 120
        require(start["remaining_required_seconds"] == expected_seconds, "remaining reservation")
        start_time, admitted_time, end_time = (
            _time(start["utc"]),
            _time(admitted["utc"]),
            _time(receipt["utc"]),
        )
        require(
            prior_end <= start_time <= admitted_time <= end_time < deadline,
            "stages overlapped or ran outside admission",
        )
        require(
            (deadline - admitted_time).total_seconds() >= expected_seconds,
            "post-lock reservation did not fit",
        )
        prior_end = end_time
        result = supervisor["result"]
        require(
            result.get("cause") is None
            and result.get("confirmed_exit") is True
            and result.get("termination") == "natural_exit"
            and result.get("observed_returncode") == 0,
            "child exit was not natural success",
        )
        require(
            type(result["elapsed_seconds"]) in (int, float)
            and 0 <= result["elapsed_seconds"] <= stage["cap_seconds"],
            "child wall cap",
        )
        require(receipt["counters"] == report["counters"], "receipt/report counters")
        artifacts = report["artifacts"]
        require(isinstance(artifacts, list) and artifacts, "empty artifact inventory")
        paths: dict[str, str] = {}
        output = records.root / name / "output"
        for artifact in artifacts:
            path = (output / artifact["path"]).resolve(strict=True)
            require(
                path.is_relative_to(output) and str(path) not in paths, "artifact path/repetition"
            )
            require(
                path.suffix in {".json", ".jsonl", ".yaml", ".yml", ".md"},
                "audit accepts only saved metadata/config evidence",
            )
            records.read(path, artifact["sha256"])
            paths[str(path)] = artifact["sha256"]
        require(paths == receipt["artifacts"], "receipt/artifact closure")
        physical_path = output / "physical-report.json"
        journal_path = output / "physical-events.jsonl"
        require(
            str(physical_path) in paths and str(journal_path) in paths,
            "physical evidence omitted from authenticated artifacts",
        )
        physical = records.read(physical_path)
        counts = validate_physical(physical, records.read(journal_path), stage["counter_caps"])
        require(counts == report["counters"], "stage/physical counters")
        for key, expected in stage.get("expected_report_fields", {}).items():
            require(report.get(key) == expected, "required stage report field: " + key)
        results[name] = {
            "report": report,
            "physical": physical,
            "receipt": receipt,
            "artifacts": paths,
            "output": str(output),
        }
    if root_failure is not None:
        require(
            prior_end <= _time(root_failure["utc"]) < deadline,
            "prior root failure outside its admission interval",
        )
    return results


def artifact(stage: dict, relative: str, records: Records) -> Any:
    """Return one authenticated producer artifact, never discover a new input."""
    path = Path(stage.get("inherited_aliases", {}).get(relative, Path(stage["output"]) / relative))
    path = path.resolve(strict=True)
    require(str(path) in stage["artifacts"], "unbound producer artifact: " + relative)
    return records.read(path, stage["artifacts"][str(path)])


def validate_carried_stage(
    previous: dict, previous_sha: str, name: str, saved: dict, bindings: dict
) -> dict:
    """Join already completed administrative receipts, without old journal replay."""
    start, admitted, receipt, supervisor, report, physical = (
        saved[name + "_" + suffix]
        for suffix in ("started", "admitted", "completed", "supervisor", "report", "physical")
    )
    spec = next(row for row in previous["stages"] if row["id"] == name)
    require(
        start["stage_id"] == receipt["stage_id"] == report["stage_id"] == name,
        "carried stage identity",
    )
    require(
        start["intent_sha256"] == receipt["intent_sha256"] == previous_sha,
        "carried stage original intent",
    )
    require(
        report["study_id"] == STUDY and report["status"] == physical["status"] == "PASS",
        "carried success was not complete",
    )
    require(
        receipt["report_sha256"] == bindings[name + "_report"]["sha256"]
        and receipt["supervisor_sha256"] == bindings[name + "_supervisor"]["sha256"],
        "carried report/supervisor byte joins",
    )
    result = supervisor["result"]
    require(
        result.get("cause") is None
        and result.get("confirmed_exit") is True
        and result.get("termination") == "natural_exit"
        and result.get("observed_returncode") == 0,
        "carried stage was not natural success",
    )
    require(
        type(result["elapsed_seconds"]) in (int, float)
        and 0 <= result["elapsed_seconds"] <= spec["cap_seconds"],
        "carried stage wall cap",
    )
    require(
        start["device"] == "cpu" and start["cap_seconds"] == spec["cap_seconds"],
        "carried execution settings",
    )
    require(
        _time(previous["frozen_utc"])
        <= _time(start["utc"])
        <= _time(admitted["utc"])
        <= _time(receipt["utc"])
        < _time(previous["deadline"]),
        "carried time interval",
    )
    counts = counters(report["counters"], "carried completed counts")
    require(
        counts == receipt["counters"] == physical["counters"]
        and physical["caps"] == spec["counter_caps"]
        and physical["error"] is None
        and physical["retry_authorized"] is False
        and counts["optimizer_updates"] == counts["episodes"] == counts["game_constructions"] == 0,
        "carried physical report identity",
    )
    require(
        all(counts[key] <= spec["counter_caps"][key] for key in COUNTERS), "carried cap exceeded"
    )
    output = Path(previous["output_root"]) / name / "output"
    manifest = {}
    for item in report["artifacts"]:
        relative = Path(item["path"])
        require(
            not relative.is_absolute() and ".." not in relative.parts, "carried artifact escape"
        )
        original = str(output / relative)
        require(
            original not in manifest and _sha(item["sha256"]), "carried artifact duplicate/hash"
        )
        manifest[original] = item["sha256"]
    require(manifest == receipt["artifacts"], "carried original artifact inventory")
    require(
        manifest[bindings[name + "_physical"]["path"]] == bindings[name + "_physical"]["sha256"],
        "carried physical artifact binding",
    )
    return {
        "counters": counts,
        "manifest": manifest,
        "source_revision": previous["source_revision"],
        "receipt_sha256": bindings[name + "_completed"]["sha256"],
        "elapsed_seconds": result["elapsed_seconds"],
        "historical_journal_reconstructed": False,
    }


def validate_remaining(intent: dict, stage: dict, records: Records) -> tuple[dict, dict, dict]:
    """Authenticate carried successes and failure summaries solely from NEW copies."""
    spec = intent["remaining_qualification"]
    require(
        spec["schema_version"] == "remaining-qualification/v1"
        and spec["carried_stages"] == ["handoff", "fixtures"]
        and spec["retired_shakedown_indices"] == [0, 1]
        and spec["shakedown_seed_indices"] == [2, 3]
        and spec["serving_seed_indices"] == {"watch": 2, "play": 3}
        and spec["coverage"] == "shared-world-interface-qualification"
        and spec["retry_authorized"] is False,
        "fixed remaining scope",
    )
    manifest = artifact(stage, "carry-forward.json", records)
    require(
        manifest["schema_version"] == "remaining-qualification-carry/v1"
        and manifest["status"] == "PASS",
        "remaining carry identity",
    )
    names = {
        "previous_intent",
        "closeout",
        "failure_attestation",
        "tail_clarification",
        "persisted_prefix_counters",
        "handoff_manifest",
        "handoff_fixtures",
        "fixtures_results",
        "inputs",
        "resolved_intent",
        "e0",
        "config",
    }
    names.update(
        name + "_" + suffix
        for name in CARRIED_STAGES
        for suffix in ("started", "admitted", "completed", "supervisor", "report", "physical")
    )
    bindings, copies = spec["inventory"], manifest["inventory"]
    require(set(bindings) == set(copies) == names and len(names) == 24, "24 carried metadata roles")
    saved = {}
    total_bytes = 0
    for key in sorted(names):
        declared, copy = bindings[key], copies[key]
        suffix = ".yaml" if key == "config" else ".md" if key == "tail_clarification" else ".json"
        target = Path(stage["output"]) / "carried" / (key + suffix)
        require(
            copy["source_path"] == declared["path"]
            and copy["path"] == str(target)
            and copy["sha256"] == declared["sha256"]
            and stage["artifacts"].get(str(target)) == declared["sha256"],
            "carried copy binding",
        )
        require(
            type(copy["size_bytes"]) is int
            and 0 < copy["size_bytes"] == declared["size_bytes"] <= 1024**2,
            "carried per-file size cap",
        )
        require(target.stat().st_size == copy["size_bytes"], "carried saved byte size")
        saved[key] = artifact(stage, "carried/" + key + suffix, records)
        for field, expected in declared.get("required_fields", {}).items():
            require(
                isinstance(saved[key], dict) and saved[key].get(field) == expected,
                "carried required administrative field: " + key + "." + field,
            )
        total_bytes += copy["size_bytes"]
    require(
        spec["metadata_caps"]
        == {
            "files": 24,
            "per_file_bytes": 1024**2,
            "total_bytes": total_bytes,
            "max_read_bytes": total_bytes + 24,
        },
        "carried exact aggregate byte cap",
    )
    require(
        manifest["metadata_counters"]
        == stage["report"]["metadata_counters"]
        == {"reads": 24, "copies": 24, "bytes": total_bytes},
        "carried metadata count",
    )
    old = saved["previous_intent"]
    require(
        old["admitted"] is True
        and old["attempt_id"] == "admission-v3"
        and old["study_id"] == STUDY
        and [row["id"] for row in old["stages"]] == list(ORIGIN_STAGES)
        and [row["cap_seconds"] for row in old["stages"]] == list(ORIGIN_SECONDS),
        "carried prior admission",
    )
    closeout = saved["closeout"]
    require(
        closeout["status"] == "CLOSED_INVALID_STOP_SHAKEDOWN_HEARTBEAT_SCHEMA"
        and closeout["window_status"] == "CLOSED"
        and closeout["completed_stages"] == list(CARRIED_STAGES)
        and closeout["failed_stage"] == "shakedown"
        and closeout["audit_executed"] is False
        and closeout["qualification_passed"] is False
        and closeout["retry_authorized"] is False
        and closeout["failed_stage_exact_physical_counts_known"] is False
        and closeout["source_revision"] == old["source_revision"]
        and closeout["intent"]["sha256"] == bindings["previous_intent"]["sha256"]
        and closeout["failure_attestation"]["sha256"] == bindings["failure_attestation"]["sha256"],
        "carried failed attempt relabeled successful",
    )
    stages = {
        name: validate_carried_stage(
            old, bindings["previous_intent"]["sha256"], name, saved, bindings
        )
        for name in CARRIED_STAGES
    }
    for key, name in (
        ("handoff_manifest", "handoff"),
        ("handoff_fixtures", "handoff"),
        ("inputs", "handoff"),
        ("resolved_intent", "handoff"),
        ("e0", "handoff"),
        ("config", "handoff"),
        ("fixtures_results", "fixtures"),
    ):
        require(
            stages[name]["manifest"].get(bindings[key]["path"]) == bindings[key]["sha256"],
            "carried selected evidence absent from original manifest: " + key,
        )
    fixture_context = {
        "report": saved["fixtures_report"],
        "output": stage["output"],
        "artifacts": stage["artifacts"],
        "inherited_aliases": {"synthetic-results.json": copies["fixtures_results"]["path"]},
    }
    fixture_summary = validate_fixtures(old, fixture_context, records)
    handoff_cases = saved["handoff_fixtures"]
    require(
        handoff_cases["status"] == "PASS"
        and handoff_cases["case_count"] == 4
        and saved["handoff_report"]["synthetic_case_count"] == 4
        and [row["name"] for row in handoff_cases["cases"]]
        == [
            "tuple-list-builder-write-read-consumer",
            "changed-contract-leaf-rejected",
            "missing-or-tampered-prefix-rejected",
            "inherited-new-counters-separated",
        ]
        and all(row["status"] == "PASS" for row in handoff_cases["cases"])
        and stages["handoff"]["counters"]["test_cases"] == 4,
        "carried four handoff cases",
    )
    original = saved["inputs"]
    previous_producer = saved["resolved_intent"]["producer"]
    require(
        original["producer_sha256"] == digest(previous_producer)
        and original["e0"]["sha256"] == bindings["e0"]["sha256"]
        and original["config_sha256"] == bindings["config"]["sha256"],
        "carried input origin",
    )
    resolved, inputs = artifact(stage, "resolved-intent.json", records), artifact(
        stage, "inputs.json", records
    )
    template = json.loads(json.dumps(old["producer"]))
    producer = json.loads(json.dumps(previous_producer))
    for key in ("evaluator_source", "config"):
        template[key] = json.loads(json.dumps(intent["producer"][key]))
        producer[key] = json.loads(json.dumps(intent["producer"][key]))
    require(template == intent["producer"], "remaining unresolved template drift")
    producer["config"]["path"] = copies["config"]["path"]
    expected_resolved = json.loads(json.dumps(intent))
    expected_resolved["producer"] = producer
    require(resolved == expected_resolved, "remaining resolved producer/authority drift")
    cfg = dict(previous_producer["config"])
    cfg["path"] = producer["config"]["path"]
    require(producer["config"] == cfg, "remaining config bytes/fields changed")
    executable = producer["evaluator_source"]
    require(
        executable["git_commit"] == intent["source_revision"]
        and executable["closure_sha256"] == digest(executable["source_manifest"]),
        "new executable source",
    )
    for name, sha in executable["source_manifest"].items():
        path = Path(name)
        require(
            not path.is_absolute()
            and ".." not in path.parts
            and intent["source_sha256"].get(str(Path(intent["repo"]) / path)) == sha,
            "new executable source absent from authenticated closure",
        )
    expected_inputs = json.loads(json.dumps(original))
    expected_inputs["e0"] = {key: copies["e0"][key] for key in ("path", "sha256")}
    expected_inputs["config_path"] = copies["config"]["path"]
    expected_inputs["producer_sha256"] = digest(producer)
    expected_inputs["serving_contract"]["source_closure_sha256"] = executable["closure_sha256"]
    require(inputs == expected_inputs, "remaining input changes exceeded exact four leaves")
    prefix = saved["persisted_prefix_counters"]
    lower, caps, tail = (
        counters(prefix["persisted_counter_lower_bounds"], "failed prefix lower bounds"),
        counters(prefix["stage_caps"], "failed prefix caps"),
        prefix["pending_tail"],
    )
    require(
        prefix["kind"] == "administrative_persisted_prefix_counter_summary"
        and prefix["source_revision"] == old["source_revision"]
        and prefix["episode_completed_count"] == prefix["finished_count"] == 0
        and prefix["episode_phase"] == ["shakedown", "candidate-frozen-2748352694"]
        and caps == next(row["counter_caps"] for row in old["stages"] if row["id"] == "shakedown")
        and all(lower[key] <= caps[key] for key in COUNTERS),
        "failed prefix administrative bounds",
    )
    require(
        tail["exact_counts_known"] is False
        and tail["exact_resume_supported"] is False
        and tail["normal_unflushed_charge_calls_max"] == 1023
        and tail["interrupted_threshold_flush_charge_calls_max"] == 1024
        and tail["restorable_world_or_rng_state_in_journal"] is False
        and tail["terminal_physical_report_present"] is False,
        "unknown tail was erased",
    )
    attestation = saved["failure_attestation"]
    require(
        attestation["status"] == closeout["status"]
        and attestation["source_revision"] == old["source_revision"]
        and attestation["completed_stages"] == ["handoff", "fixtures"]
        and attestation["failed_stage"] == "shakedown"
        and attestation["unexecuted_stages"] == ["watch", "play", "audit"]
        and attestation["independent_scientific_audit_executed"] is False
        and attestation["qualification_passed"] is False
        and attestation["promotion_authorized"] is False
        and attestation["exact_failed_stage_counts_known"] is False
        and attestation["failed_stage_persisted_lower_bounds"] == lower
        and attestation["pending_tail"] == tail
        and attestation["prefix_counter_record"]["sha256"]
        == bindings["persisted_prefix_counters"]["sha256"]
        and attestation["full_attempt_guarded_seconds"] is None
        and attestation["full_failed_stage_elapsed_seconds"] is None
        and attestation["retry_authorized"] is False,
        "failed attempt administrative declarations changed",
    )
    stopped = attestation["supervisor_results"]["shakedown"]
    require(
        stopped["cause"] == "watchdog_timeout"
        and stopped["confirmed_exit"] is True
        and stopped["termination"] == "terminated"
        and stopped["observed_returncode"] == -15,
        "interrupted stage reclassified as success",
    )
    old_sources = {
        (
            str(Path(path).relative_to(old["repo"]))
            if Path(path).is_relative_to(old["repo"])
            else path
        ): sha
        for path, sha in old["source_sha256"].items()
    }
    new_sources = {
        (
            str(Path(path).relative_to(intent["repo"]))
            if Path(path).is_relative_to(intent["repo"])
            else path
        ): sha
        for path, sha in intent["source_sha256"].items()
    }
    changed = {
        path
        for path in old_sources.keys() | new_sources.keys()
        if old_sources.get(path) != new_sources.get(path)
    }
    allowed = {
        "research/task_aligned_challenger_20260924/" + name
        for name in (
            "admission.py",
            "assemble.py",
            "prepare.py",
            "runner.py",
            "qualify.py",
            "public_artifacts.py",
            "saved_prefix.py",
            "audit.py",
            "audit-contract.md",
            "heartbeat.py",
            "remaining_qualification.py",
            "protocol.md",
            "remaining-contract.md",
            "counter-caps.json",
        )
    }
    allowed.update({"tests/test_bridge_heartbeat_contract.py", "pytest.ini"})
    require(
        changed <= allowed and manifest["source_changes"] == sorted(changed),
        "carried tested production/fixture source changed",
    )
    worker = artifact(stage, "worker-result.json", records)
    require(stage["report"]["worker"] == worker, "saved worker/report identity")
    require(
        set(worker)
        == {
            "subprocess_count",
            "returncode",
            "timeout_seconds",
            "timed_out",
            "same_process_group",
            "rss_limit_bytes",
            "peak_aggregate_rss_bytes",
            "poll_seconds",
            "confirmed_exit",
            "termination",
            "elapsed_seconds",
        }
        and worker["subprocess_count"] == 1
        and worker["returncode"] == 0
        and worker["timeout_seconds"] == 45
        and worker["timed_out"] is False
        and worker["same_process_group"] is True
        and worker["confirmed_exit"] is True
        and worker["termination"] == "natural_exit"
        and worker["rss_limit_bytes"] == 8 * 1024**3
        and type(worker["peak_aggregate_rss_bytes"]) is int
        and 0 <= worker["peak_aggregate_rss_bytes"] <= worker["rss_limit_bytes"]
        and worker["poll_seconds"] == 0.2
        and type(worker["elapsed_seconds"]) in (int, float)
        and math.isfinite(worker["elapsed_seconds"])
        and 0 <= worker["elapsed_seconds"] <= 45,
        "bounded isolated heartbeat worker/resource guard",
    )
    require(
        manifest["inherited_stages"] == ["handoff", "fixtures"]
        and manifest["inherited_counters"]
        == {name: stages[name]["counters"] for name in CARRIED_STAGES}
        and manifest["inherited_prefix_counters"] == saved["handoff_report"]["inherited_counters"]
        and manifest["failed_shakedown"]
        == {
            "status": "INVALID_STOP",
            "exact_counts_known": False,
            "persisted_lower_bounds": prefix,
            "tail_clarification": copies["tail_clarification"],
        }
        and manifest["original_e0"] == original["e0"]
        and manifest["executable_source"] == executable
        and manifest["input_rebindings"]
        == ["e0.path", "config_path", "producer_sha256", "serving_contract.source_closure_sha256"]
        and manifest["checkpoint_payload_reauthenticated"] is False
        and manifest["retry_authorized"] is False,
        "carry summary/provenance joins",
    )
    snapshots = saved["handoff_manifest"]["checkpoint_snapshots"]
    require(manifest["checkpoint_snapshots"] == snapshots, "carried snapshot declarations changed")
    require(
        len(snapshots) == 5
        and inputs["specs"]
        == {row["sha256"]: ["checkpoint", row["snapshot_path"]] for row in snapshots},
        "five inherited immutable policy paths",
    )
    return (
        producer,
        inputs,
        {
            "carried_stage_receipts": stages,
            "carried_fixture_cases": fixture_summary,
            "carried_handoff_cases": 4,
            "carried_execution_source": old["source_revision"],
            "original_e0_source": saved["e0"]["evaluator"],
            "new_executable_source": executable,
            "source_changes": sorted(changed),
            "unexecuted_prior_stages": attestation["unexecuted_stages"],
            "full_failed_attempt_elapsed_seconds": None,
            "prior_final_audit_executed": False,
            "old_journals_read_or_reconstructed": False,
            "failed_stage_status": closeout["status"],
            "failed_prefix_lower_bounds": lower,
            "failed_stage_caps": caps,
            "failed_pending_tail": tail,
            "inherited_capture_counters": saved["handoff_report"]["inherited_counters"],
            "carried_metadata_bytes": total_bytes,
            "qualification_world_scope": "shakedown indices 2/3 shared with Watch/Play; no independence claim",
        },
    )


def validate_heartbeat_cases(stage: dict, records: Records) -> dict:
    """Check saved seven new heartbeat-only cases without running them again."""
    results = artifact(stage, "heartbeat-results.json", records)
    module = "tests/test_bridge_heartbeat_contract.py"
    expected = {
        "test_legacy_time_only_is_unrecognized_and_times_out_with_fake_clock",
        "test_atomic_writer_is_recognized_by_actual_reader",
        "test_initial_recognition_failure_prevents_work_and_thread",
        "test_initial_record_precedes_thread_and_caller_work",
        "test_repeated_updates_reset_actual_monitor_stale_reference",
        "test_writer_rejects_invalid_timestamps_before_publication",
        "test_background_failure_prevents_successful_close",
    }
    require(
        results["status"] == "PASS"
        and results["exit_code"] == 0
        and results["collected"] == 7
        and results["modules"] == [module],
        "seven new heartbeat cases",
    )
    observed = {}
    for row in results["results"]:
        file, name = row["nodeid"].split("::", 1)
        require(
            file == module and name in expected and row["outcome"] == "passed",
            "heartbeat case outcome",
        )
        observed.setdefault(name, []).append(row["when"])
    require(
        set(observed) == expected
        and all(v == ["setup", "call", "teardown"] for v in observed.values()),
        "heartbeat case missing/repeated phase",
    )
    counts = dict.fromkeys(COUNTERS, 0)
    counts["test_cases"] = 7
    require(stage["report"]["counters"] == counts, "heartbeat stage performed numerical work")
    return {"cases": 7, "nodeids_sha256": digest(sorted(observed))}


def fixture_case_rows(
    rows: list, modules: list[str], subtests: Mapping[str, Any], explicit: bool
) -> dict[str, int]:
    """Group each node's contiguous rows as setup, declared subtests, one call, teardown.

    Schema-2 rows name their report class and subtest context, which must equal
    the declared ordered contexts. Schema-1 rows have neither, so a subtest is
    only accepted as an integer-zero call before a measured outer call, at the
    declared count. Returns the subtest report count for every collected node.
    """
    groups: dict[str, list[dict]] = {}
    previous = None
    for row in rows:
        require(
            isinstance(row, dict) and set(row) == (FIXTURE_ROW_V2 if explicit else FIXTURE_ROW_V1),
            "fixture row provenance fields",
        )
        require(
            row["outcome"] == "passed" and row["when"] in {"setup", "call", "teardown"},
            "failed/skipped/recovered fixture",
        )
        node = row["nodeid"]
        require(isinstance(node, str) and node.split("::", 1)[0] in modules, "unfrozen test module")
        require(
            type(row["duration"]) in (int, float)
            and math.isfinite(row["duration"])
            and row["duration"] >= 0,
            "fixture duration",
        )
        if node != previous:
            require(node not in groups, "fixture rows interleaved or repeated")
            groups[node] = []
            previous = node
        groups[node].append(row)
    require(set(subtests) <= set(groups), "declared subtest node not collected")
    counts = {}
    for node, group in groups.items():
        declared = subtests.get(node, [] if explicit else 0)
        count = len(declared) if explicit else declared
        require(
            [row["when"] for row in group] == ["setup", *["call"] * (count + 1), "teardown"],
            "fixture repeated or missing phase",
        )
        inner, outer = group[1:-2], (group[0], group[-2], group[-1])
        if explicit:
            require(
                all(row["report_type"] == "TestReport" and row["subtest"] is None for row in outer),
                "outer fixture report provenance",
            )
            require(
                all(row["report_type"] == "SubtestReport" for row in inner)
                and [row["subtest"] for row in inner] == list(declared),
                "undeclared or ambiguous subtest provenance",
            )
        else:
            require(
                type(group[-2]["duration"]) is float
                and all(type(row["duration"]) is int and row["duration"] == 0 for row in inner),
                "legacy subtest report shape",
            )
        counts[node] = count
    return counts


def validate_fixtures(intent: dict, stage: dict, records: Records) -> dict:
    """Require all new tests once, including setup/call/teardown; never rerun them."""
    result = artifact(stage, "synthetic-results.json", records)
    expected = intent["qualification"]["expected_test_cases"]
    require(type(expected) is int and expected == 75, "fixed prospective fixture inventory")
    explicit = result["schema_version"] == 2
    require(
        result["schema_version"] in (1, 2)
        and result["status"] == "PASS"
        and result["exit_code"] == 0
        and result["collected"] == expected,
        "synthetic fixture completion",
    )
    modules = [
        "tests/test_task_aligned_checkpoint_serving.py",
        "tests/test_task_aligned_live_contract.py",
        "tests/test_task_aligned_profile_bridge.py",
        "tests/test_strict_seed_provenance.py",
        "tests/test_strict_provenance_integration.py",
    ]
    require(
        set(result["modules"]) == set(modules) and len(result["modules"]) == 5,
        "synthetic module inventory",
    )
    if explicit:
        # Producer-only until an admitted intent declares this inventory.
        subtests = intent["qualification"].get("expected_subtests")
        require(
            isinstance(subtests, dict)
            and all(isinstance(contexts, list) and contexts for contexts in subtests.values()),
            "declared subtest inventory",
        )
        provenance = "recorded-report-type"
    else:
        manifest = intent["producer"]["evaluator_source"]["source_manifest"]
        pinned = manifest.get(LEGACY_SUBTEST_SOURCE[0]) == LEGACY_SUBTEST_SOURCE[1]
        subtests = LEGACY_SUBTEST_COUNTS if pinned else {}
        provenance = "schema1-structural-inference" if pinned else "none-permitted"
    counts = fixture_case_rows(result["results"], modules, subtests, explicit)
    require(len(counts) == expected, "fixture repeated or missing phase")
    require(stage["report"]["counters"]["test_cases"] == expected, "fixture physical count")
    require(
        stage["report"]["counters"]["episodes"] == 0
        and stage["report"]["counters"]["game_constructions"] == 0,
        "synthetic fixtures constructed gameplay",
    )
    return {
        "cases": expected,
        "nodeids_sha256": digest(sorted(counts)),
        "subtest_reports": {node: count for node, count in counts.items() if count},
        "subtest_provenance": provenance,
    }


def validate_parity(stage: dict, records: Records, expected: int, labels: set[str]) -> dict:
    """Require saved checks on existing forwards and tie samples to episode labels."""
    report = artifact(stage, "parity-report.json", records)
    actual = stage["report"]["counters"]
    require(
        report["schema_version"] == 1
        and report["status"] == "PASS"
        and report["sample_count"] == len(report["samples"]) == expected,
        "parity sample count",
    )
    require(
        report["hero_resurrections"] == report["additional_model_forwards"] == 0,
        "parity recovery or extra model queries",
    )
    require(
        report["sample_count"] == actual["parity_frames"]
        and report["action_checks"] == actual["parity_actions"] > 0
        and report["lifecycle_frames"] == actual["lifecycle_frames"] == actual["frame_attempts"],
        "parity physical counter links",
    )
    require(
        report["action_checks"] == (5 if stage["report"]["stage_id"] == "play" else 6),
        "complete first-frame native action checks",
    )
    seen: set[str] = set()
    for index, sample in enumerate(report["samples"]):
        require(sample["sample"] == index and sample["roster_size"] == 6, "parity sample identity")
        require(type(sample["frame"]) is int and sample["frame"] >= 0, "parity frame")
        require(
            all(
                sample[key] is True
                for key in ("masked_input_match", "masked_progress_invariance", "q_scale_match")
            )
            and sample["raw_observation_denominators_equal"] is False,
            "parity claims",
        )
        matches = set(sample["phase"]) & labels
        require(len(matches) == 1 and not (matches & seen), "parity episode missing/repeated")
        seen.update(matches)
    require(seen == labels, "parity episode coverage")
    return {
        "samples": expected,
        "action_checks": report["action_checks"],
        "lifecycle_frames": report["lifecycle_frames"],
        "observed_hero_deaths": report["observed_hero_deaths"],
    }


def validate_rollouts(p: dict, stage: dict, records: Records) -> list[str]:
    """Check twelve new cells on saved indices 2/3; these also serve Watch/Play."""
    seeds = p["seed_namespaces"]["shakedown"][2:4]
    labels = [
        f"{role}-{mix}-{seed}"
        for seed in seeds
        for mix in ("frozen", "scripted", "mixed")
        for role in ("candidate", "incumbent")
    ]
    episodes = {row["label"]: row for row in stage["physical"]["episodes"]}
    require(set(episodes) == set(labels), "twelve distinct shakedown episode IDs")
    expected_files = {label + ".json" for label in labels}
    matched = {
        Path(path).name: path for path in stage["artifacts"] if Path(path).name in expected_files
    }
    require(set(matched) == expected_files, "twelve saved shakedown records")
    paired: dict[tuple[str, int], dict] = {}
    pool = [row["sha256"] for row in p["checkpoint_pool"]]
    anchors = {
        name: digest({"scripted_anchor": name, "anchor_version": "scripted-anchor/v1"})
        for name in ("greedy_food", "random_safe")
    }
    for world_index, seed in enumerate(seeds):
        for mix in ("frozen", "scripted", "mixed"):
            for role in ("candidate", "incumbent"):
                label = f"{role}-{mix}-{seed}"
                row = records.read(matched[label + ".json"])
                require(
                    row["seed"] == seed
                    and row["evaluation_profile"] == p["profile"]["descriptor"]
                    and row["evaluation_profile_digest"] == p["profile"]["digest"],
                    "rollout seed/profile identity",
                )
                den = row["denominators"]
                require(
                    den["scored_frames"] == 5000
                    and 0 <= den["alive_frames"] <= 5000
                    and 0 <= den["decision_frames"] <= 5000,
                    "rollout denominators",
                )
                require(
                    episodes[label]["counters"]["frame_attempts"]
                    == episodes[label]["counters"]["frames_completed"]
                    == 5000,
                    "rollout physical horizon",
                )
                require(
                    row["survival_fraction"] == den["alive_frames"] / 5000,
                    "rollout survival denominator",
                )
                identity = row["world_identity"]
                require(
                    identity["seed"] == seed
                    and identity["mix_id"] == mix
                    and identity["seed_namespace"] == "evaluation-world/v1",
                    "roster world identity",
                )
                slots = identity["ordered_slot_content_hashes"]
                require(
                    len(slots) == 5 and identity["roster_id"] == digest({"slots": slots}),
                    "roster digest",
                )
                if mix == "frozen":
                    expected_slots = [pool[(world_index + slot) % len(pool)] for slot in range(5)]
                elif mix == "scripted":
                    expected_slots = [anchors["greedy_food"]] * 5
                else:
                    expected_slots = [
                        (
                            pool[(world_index + slot // 2) % len(pool)]
                            if slot % 2 == 0
                            else anchors["random_safe"]
                        )
                        for slot in range(5)
                    ]
                require(slots == expected_slots, "fixed deterministic roster substitution")
                key = (mix, seed)
                require(key not in paired or paired[key] == identity, "unpaired opponent roster")
                paired[key] = identity
    require(
        stage["report"]["counters"]["episodes"] == 12
        and stage["report"]["counters"]["frames_completed"] == 60000,
        "shakedown complete physical scope",
    )
    validate_parity(
        stage, records, 6, {label for label in labels if label.startswith("candidate-")}
    )
    return labels


def validate_serving(p: dict, inputs: dict, stage: dict, records: Records, mode: str) -> str:
    """Inspect saved public Watch/Play lifecycle/dispatch receipts without replay."""
    label = "shakedown-" + mode
    candidates = [path for path in stage["artifacts"] if Path(path).name == "receipt.json"]
    require(len(candidates) == 1, "one serving receipt required")
    row = records.read(candidates[0])
    require(
        row["schema_version"] == "strict-serving-episode/v3"
        and row["status"] == "completed"
        and row["error"] is None
        and row["episode_id"] == label
        and row["mode"] == mode,
        "serving completion identity",
    )
    seed = p["seed_namespaces"]["shakedown"][2 if mode == "watch" else 3]
    require(
        row["serving_seed"] == seed
        and row["candidate_sha256"] == SOURCE_SHA256
        and row["profile_digest"] == p["profile"]["digest"]
        and row["source_closure_sha256"] == p["evaluator_source"]["closure_sha256"],
        "serving frozen bindings",
    )
    require(
        row["checkpoint_path"] == inputs["specs"][SOURCE_SHA256][1]
        and row["obs_spec"] == "raster31v3",
        "serving policy identity",
    )
    require(
        row["seed_application"]
        == {
            "api": "src.core.seeding.initialize_run_seed/v1",
            "requested_seed": seed,
            "effective_seed": seed,
            "global_stream_seed": int.from_bytes(
                hashlib.sha256(seed.to_bytes(8, "big") + b"\0global").digest()[:8], "big"
            ),
            "evaluated_build_hook": (
                "GameSession.__init__" if mode == "watch" else "GameSession.set_mode(play)"
            ),
        },
        "serving seed application",
    )
    validate_serving_contract(row["serving_contract"], inputs, mode)
    frames = row["frames_completed"]
    require(
        type(frames) is int
        and 1 <= frames <= 5000
        and row["frame_limit"] == 5000
        and row["end_frame"] - row["start_frame"] == frames,
        "serving frame boundary",
    )
    require(row["initial_layout_digest"] == digest(row["initial_layout"]), "initial layout digest")
    life, completion, dispatch = (
        row["hero_lifecycle"],
        row["completion"],
        row["dispatch_observation"],
    )
    require(
        all(
            life[key] == 0
            for key in (
                "dead_to_alive_transitions",
                "frame_rewind_count",
                "game_instance_change_count",
            )
        )
        and life["alive_to_dead_transitions"] in (0, 1),
        "served hero recovery",
    )
    require(
        dispatch["context_id_mismatch_count"] == dispatch["unknown_context_id_count"] == 0,
        "serving action context mismatch",
    )
    participants = row["participants"]
    require(len(participants) == 6, "serving roster width")
    ai = [item for item in participants if item["controller"] == "candidate_ai"]
    actions = dispatch["candidate_action_context_calls"]
    require(
        len(ai) == len(actions) == (6 if mode == "watch" else 5), "serving AI dispatch coverage"
    )
    for expected, actual in zip(ai, actions):
        require(
            (expected["slot"], expected["snake_id"]) == (actual["slot"], actual["snake_id"])
            and type(actual["calls"]) is int
            and 0 < actual["calls"] <= frames,
            "serving AI slot did not dispatch",
        )
    if mode == "watch":
        require(
            frames == 5000
            and completion["reason"] == "external-horizon"
            and not completion["backend_run_over"]
            and completion["backend_run_frames"] == 0
            and not dispatch["human_control_events"]
            and dispatch["human_update_calls"] == 0,
            "Watch did not complete its full external horizon",
        )
    else:
        require(
            participants[0]["controller"] == "human"
            and len(dispatch["human_control_events"]) == 1
            and dispatch["human_update_calls"] == frames,
            "Play human control path",
        )
        if completion["reason"] == "human-terminal":
            require(
                completion["backend_run_over"] is True
                and completion["owner"] == "GameSession._step_play"
                and completion["backend_run_frames"] == frames - 1
                and life["alive_to_dead_transitions"] == 1
                and life["final_alive"] is False,
                "Play terminal lifecycle",
            )
        else:
            require(
                completion["reason"] == "external-horizon"
                and frames == 5000
                and completion["owner"] == "external-evaluator"
                and completion["backend_run_over"] is False
                and completion["backend_run_frames"] == frames
                and life["alive_to_dead_transitions"] == 0
                and life["final_alive"] is True,
                "Play external-horizon lifecycle",
            )
    require(
        [item["label"] for item in stage["physical"]["episodes"]] == [label]
        and stage["report"]["counters"]["frames_completed"] == frames,
        "serving/physical completion",
    )
    validate_parity(stage, records, 1, {label})
    return label


def validate_serving_contract(actual: dict, inputs: dict, mode: str) -> None:
    """Check the actual serving contract against captured native/deployment claims."""
    frozen = inputs["serving_contract"]
    candidate = frozen["candidate_contracts"]
    expected = {
        "checkpoint_sha256": SOURCE_SHA256,
        "deployment_profile": inputs["profile"]["descriptor"]["name"],
        "obs_contract_digest": frozen["observation"]["digest"],
        "action_mask_contract_digest": frozen["action"]["digest"],
        "runtime_contract_digest": candidate["source_runtime"]["digest"],
        "episode_lifecycle_contract": candidate["episode_lifecycle"]["descriptor"],
        "episode_lifecycle_contract_digest": candidate["episode_lifecycle"]["digest"],
        "episode_lifecycle_compatibility": candidate["episode_lifecycle"]["compatibility"],
        "policy_source_contract": candidate["policy_source"]["descriptor"],
        "policy_source_contract_digest": candidate["policy_source"]["digest"],
        **{
            key: candidate[key]
            for key in ("model_head_digest", "run_provenance_digest", "effective_world_digest")
        },
    }
    require(
        all(actual[key] == value for key, value in expected.items()),
        "actual serving contract drift",
    )
    target = actual["deployment_target_manifest"]
    require(
        actual["deployment_target_manifest_digest"] == digest(target), "deployment manifest digest"
    )
    for stem in (
        "source_world",
        "deployed_world",
        "source_normalization",
        "deployed_normalization",
        "source_runtime",
        "deployed_runtime",
    ):
        require(
            target[stem + "_digest"] == digest(target[stem]), "deployment nested digest: " + stem
        )
    source = candidate["episode_lifecycle"]["compatibility"]["source_descriptor"]
    world = inputs["profile"]["descriptor"]["world"]
    require(
        target["source_world"]
        == {
            "schema": "task-aligned-mixed-source-worlds/v1",
            "source_config": source["source_config"],
            "source_task_contract": source["source_task_contract"],
        }
        and target["source_normalization"] == source["normalization"]
        and target["deployed_normalization"] == world["normalization"],
        "source/deployment conflation",
    )
    deployed = dict(world)
    deployed.pop("max_frames")
    deployed.update(
        schema="live_game_world_v1",
        engine="live",
        frame_rate=1,
        max_capacity=None,
        observation_progress_normalizer_frames=5000.0,
        episode_horizon_frames=None,
    )
    require(target["deployed_world"] == deployed, "deployed world differs")
    require(
        target["source_runtime"] == candidate["source_runtime"]["descriptor"]
        and target["deployed_runtime"]
        == {
            "mode": mode,
            "training": False,
            "respawn": True,
            "hero_terminal": True,
            "population_floor": False,
            "reset_strategy": "manual",
        },
        "deployed lifecycle differs",
    )
    require(
        target["episode_horizon_frames"] is None
        and target["evaluation_horizon_frames"] == 5000
        and target["evaluation_horizon_owner"] == "external_evaluator"
        and target["serving_enforced"] is False,
        "external horizon identity",
    )


def write_once(path: Path, value: dict) -> str:
    """Create a saved audit artifact exactly once and return its byte identity."""
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return hashlib.sha256(payload).hexdigest()


def pulse(heartbeat: StageHeartbeat | None, phase: str) -> None:
    """Update only this stage's declared heartbeat."""
    if heartbeat is not None:
        heartbeat.pulse(phase)


def validate_saved_qualification(
    intent: dict,
    intent_sha: str,
    root: Path,
    heartbeat: StageHeartbeat | None = None,
    *,
    records: Records | None = None,
    audit_source: Path | None = None,
    expected_root_failure: str | None = None,
) -> dict[str, Any]:
    """Run every saved-evidence validator in order; write nothing.

    Keyword arguments default to the strict admission-v4 audit. Only the
    separately admitted audit-only wrapper supplies them.
    """
    pulse(heartbeat, "source-authentication")
    sources = source_authentication(intent, audit_source=audit_source)
    records = Records(root) if records is None else records
    stages = validate_stages(
        intent, intent_sha, records, expected_root_failure=expected_root_failure
    )
    pulse(heartbeat, "carried-receipts-and-new-heartbeat-cases")
    producer, inputs, carry_evidence = validate_remaining(intent, stages["heartbeat"], records)
    heartbeat_summary = validate_heartbeat_cases(stages["heartbeat"], records)
    pulse(heartbeat, "fourteen-new-qualification-cells")
    cell_ids = validate_rollouts(producer, stages["shakedown"], records)
    for mode in ("watch", "play"):
        cell_ids.append(validate_serving(producer, inputs, stages[mode], records, mode))
    require(len(cell_ids) == len(set(cell_ids)) == 14, "fixed qualification cell count")
    totals = {
        key: sum(stage["report"]["counters"][key] for stage in stages.values()) for key in COUNTERS
    }
    require(
        totals["episodes"] == 14
        and totals["test_cases"] == 7
        and totals["frame_attempts"] <= 70000
        and totals["optimizer_updates"] == 0,
        "aggregate qualification physical scope",
    )
    require(
        (root / "audit/completed.json").exists() is False,
        "audit cannot certify its own controller closeout",
    )
    return {
        "sources": sources,
        "records": records,
        "stages": stages,
        "cell_ids": cell_ids,
        "heartbeat_summary": heartbeat_summary,
        "carry_evidence": carry_evidence,
        "totals": totals,
    }


def audit_qualification(
    intent_path: Path, root: Path, out: Path, heartbeat: StageHeartbeat | None = None
) -> dict[str, Any]:
    """Audit saved qualification evidence once; root must close this audit's receipt."""
    intent_path = intent_path.resolve(strict=True)
    intent_records = Records(intent_path.parent)
    intent = intent_records.read(intent_path)
    intent_sha = intent_records.cache[intent_path][0]
    require(
        root.resolve(strict=True) == Path(intent["output_root"]).resolve(strict=True),
        "qualification output root differs",
    )
    require(out.resolve(strict=True) == root.resolve() / "audit/output", "audit output boundary")
    require(
        heartbeat is None or heartbeat.path.resolve() == out.resolve() / "heartbeat.json",
        "audit heartbeat boundary",
    )
    require(
        not (out / "report.json").exists() and not (out / "audit-evidence.json").exists(),
        "audit already attempted",
    )
    saved = validate_saved_qualification(intent, intent_sha, root, heartbeat)
    sources, records, totals = saved["sources"], saved["records"], saved["totals"]
    cell_ids, heartbeat_summary = saved["cell_ids"], saved["heartbeat_summary"]
    carry_evidence = saved["carry_evidence"]
    evidence = {
        "schema_version": AUDIT_SCHEMA,
        "study_id": STUDY,
        "status": "PASS",
        "intent_sha256": intent_sha,
        "audited_prior_stages": list(STAGES[:-1]),
        "cell_ids": cell_ids,
        "new_heartbeat_cases": heartbeat_summary,
        "carried_qualification_evidence": carry_evidence,
        "source_authentication": sources,
        "prior_physical_counters": totals,
        "new_attempt_physical_counters": totals,
        "inherited_failed_prefix_counters": carry_evidence["inherited_capture_counters"],
        "interrupted_stage_counters_are_lower_bounds": True,
        "audit_json_reads": len(records.cache) + len(intent_records.cache),
        "audit_json_bytes": records.bytes_read + intent_records.bytes_read,
        "checkpoint_payload_reads": 0,
        "model_imports": 0,
        "gameplay_replays": 0,
        "receipt_scope": "four new prior stages and two carried successes; root reconciles this audit once",
        "qualification_scope": "source, synthetic, interface, lifecycle and physical accounting",
        "behavioral_improvement_claim": False,
        "promotion_authority": False,
        "retry_authorized": False,
    }
    evidence_sha = write_once(out / "audit-evidence.json", evidence)
    report = {
        "schema_version": 1,
        "study_id": STUDY,
        "stage_id": "audit",
        "status": "PASS",
        "counters": dict.fromkeys(COUNTERS, 0),
        "audited_prior_stages": list(STAGES[:-1]),
        "qualified_cells": 14,
        "qualification_only": True,
        "promotion_authority": False,
        "artifacts": [{"path": "audit-evidence.json", "sha256": evidence_sha}],
    }
    pulse(heartbeat, "audit-complete-pending-root-closeout")
    if heartbeat is not None:
        heartbeat.close()
    write_once(out / "report.json", report)
    return report


def main() -> None:
    """Run only in a separately admitted, supervised audit child."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("intent", "root", "out", "heartbeat"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stage-id", choices=("audit",), required=True)
    args = parser.parse_args()
    try:
        with StageHeartbeat(args.heartbeat, "audit") as heartbeat:
            audit_qualification(args.intent, args.root, args.out, heartbeat)
    except BaseException as exc:
        if args.out.is_dir() and not (args.out / "failure.json").exists():
            write_once(
                args.out / "failure.json",
                {
                    "schema_version": 1,
                    "study_id": STUDY,
                    "stage_id": "audit",
                    "status": "INVALID_STOP",
                    "error": f"{type(exc).__name__}: {exc}",
                    "retry_authorized": False,
                },
            )
        raise


if __name__ == "__main__":
    main()
