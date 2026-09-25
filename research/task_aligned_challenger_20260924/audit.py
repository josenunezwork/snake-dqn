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
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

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
AUDIT_SCHEMA = "task-aligned-bridge-qualification-saved-prefix-audit/v1"
MAX_JSON_BYTES = 64 * 1024 * 1024
MAX_TOTAL_JSON_BYTES = 256 * 1024 * 1024
STUDY = "task-aligned-bridge-qualification-20260924"
STAGES = ("handoff", "fixtures", "shakedown", "watch", "play", "audit")
STAGE_SECONDS = (180, 900, 3600, 600, 600, 900)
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
            source.suffix in {".json", ".jsonl", ".yaml", ".yml"},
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


def source_authentication(intent: dict) -> dict[str, Any]:
    """Hash only the explicitly frozen source/config inventory, never payloads."""
    closure = intent["source_sha256"]
    require(isinstance(closure, dict) and 0 < len(closure) <= 1000, "source closure bound")
    require(str(Path(__file__).resolve()) in closure, "audit source was not frozen")
    total = 0
    for name, expected in closure.items():
        source = Path(name)
        require(
            source.is_absolute()
            and source.suffix in {".py", ".md", ".yaml", ".yml", ".toml", ".txt"},
            "non-source file in source closure",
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


def validate_stages(intent: dict, intent_sha: str, records: Records) -> dict[str, dict]:
    """Audit exactly five prior completed children; root closes this audit later."""
    require(
        intent["schema_version"] == 1
        and intent["study_id"] == STUDY
        and intent["admitted"] is True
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
    require([row["id"] for row in stages] == list(STAGES), "stage order")
    require([row["cap_seconds"] for row in stages] == list(STAGE_SECONDS), "stage wall caps")
    frozen, deadline = _time(intent["frozen_utc"]), _time(intent["deadline"])
    require((deadline - frozen).total_seconds() == 7200, "prospective deadline interval")
    root_started = records.read("started.json")
    require(
        root_started["study_id"] == STUDY and root_started["intent_sha256"] == intent_sha,
        "root start identity",
    )
    require(frozen <= _time(root_started["utc"]) < deadline, "root start outside interval")
    require(
        not (records.root / "failure.json").exists()
        and not (records.root / "completed.json").exists(),
        "prior root closeout/recovery",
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
        expected_seconds = sum(STAGE_SECONDS[index:]) + 120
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
                path.suffix in {".json", ".jsonl", ".yaml", ".yml"},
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
    return results


def artifact(stage: dict, relative: str, records: Records) -> Any:
    """Return one authenticated producer artifact, never discover a new input."""
    path = Path(stage.get("inherited_aliases", {}).get(relative, Path(stage["output"]) / relative))
    path = path.resolve(strict=True)
    require(str(path) in stage["artifacts"], "unbound producer artifact: " + relative)
    return records.read(path, stage["artifacts"][str(path)])


def bound_metadata_path(stage: dict, original: str) -> Path:
    """Resolve an inherited JSON/config reference only through its new saved copy."""
    if "inherited_paths" in stage:
        require(original in stage["inherited_paths"], "unbound inherited metadata reference")
        return Path(stage["inherited_paths"][original]).resolve(strict=True)
    return Path(original).resolve(strict=True)


def validate_capture(intent: dict, stage: dict, records: Records) -> dict:
    """Inspect the one-pass byte-identity receipt without opening any payload."""
    capture = artifact(stage, "capture/capture.json", records)
    events = artifact(stage, "capture/capture-events.jsonl", records)
    spec = intent["capture"]
    require(
        capture["schema_version"] == "task-aligned-challenger-byte-capture/v1"
        and capture["study_id"] == STUDY
        and capture["status"] == "PASS"
        and capture["retry_authorized"] is False,
        "capture identity/status",
    )
    require(capture["source_revision"] == intent["source_revision"], "captured source revision")
    sources, snapshots = spec["sources"], capture["checkpoint_snapshots"]
    require(len(sources) == len(snapshots) == 5, "five unique checkpoint captures required")
    names = [row["name"] for row in sources]
    require(
        names
        == ["champion", "best_apex_fs", "best_apex_stage1_fs", "best_apex_pre_fs", "candidate"],
        "fixed capture source order",
    )
    require(
        len({row["source_path"] for row in snapshots}) == 5
        and len({row["snapshot_path"] for row in snapshots}) == 5,
        "duplicate capture paths",
    )
    for source, snapshot in zip(sources, snapshots):
        require(
            snapshot["artifact_kind"] == "checkpoints"
            and snapshot["source_path"] == source["path"]
            and snapshot["size_bytes"] == source["size_bytes"]
            and snapshot["source_identity"]["size_bytes"] == source["size_bytes"],
            "capture source inventory/size",
        )
        require(_sha(snapshot["sha256"]), "newly captured SHA format")
        if source["expected_sha256"] is not None:
            require(source["expected_sha256"] == snapshot["sha256"], "known captured identity")
        target = Path(snapshot["snapshot_path"])
        require(
            target.is_absolute()
            and target.parent == Path(stage["output"]) / "capture"
            and target.name == snapshot["sha256"] + ".pth",
            "snapshot namespace",
        )
        # Deliberately no exists/stat/hash/open of target or source checkpoint paths.
    require(
        snapshots[0]["sha256"] == CHAMPION_SHA256 and snapshots[-1]["sha256"] == SOURCE_SHA256,
        "frozen champion/candidate",
    )
    require(sum(row["size_bytes"] for row in snapshots) == 34_519_927, "capture bytes")
    local = counters(capture["physical_counters"], "capture physical counters")
    expected = dict.fromkeys(COUNTERS, 0)
    expected.update(
        checkpoint_file_opens=10,
        checkpoint_read_calls=36,
        checkpoint_bytes_reserved=34_519_927,
        checkpoint_bytes_read=34_519_927,
    )
    require(local == expected, "single-pass capture physical counts")
    totals = capture["capture_counters"]
    expected_extra = dict.fromkeys(
        (
            "source_open_attempts",
            "source_open_successes",
            "snapshot_open_attempts",
            "snapshot_open_successes",
            "hash_passes_started",
            "hash_passes_completed",
            "snapshots_completed",
        ),
        5,
    )
    expected_extra.update(hash_bytes=34_519_927, snapshot_bytes_written=34_519_927)
    require(totals == expected_extra, "capture copy/hash completion")
    require(
        events[0]["event"] == "started" and events[-1]["event"] == "completed",
        "capture journal boundaries",
    )
    require(events[0]["declaration"] == spec, "capture started declaration")
    require(
        [row["snapshot"] for row in events if row["event"] == "snapshot_completed"] == snapshots,
        "capture completion inventory",
    )
    require(
        sum(row.get("bytes", 0) for row in events if row["event"] == "read_reserved") == 34_519_927,
        "capture read reservations",
    )
    require(sum(row["event"] == "read_reserved" for row in events) == 36, "capture read-call count")
    require(
        sum(row["event"] == "started" for row in events) == 1
        and sum(row["event"] == "completed" for row in events) == 1
        and all(
            row["event"]
            in {
                "started",
                "completed",
                "source_open_reserved",
                "snapshot_open_reserved",
                "read_reserved",
                "snapshot_completed",
            }
            for row in events
        ),
        "capture restart/failure/unknown event",
    )
    require(events[-1]["capture_counters"] == totals, "capture terminal counters")
    return capture


def validate_handoff(intent: dict, stage: dict, records: Records) -> tuple[dict, dict, dict]:
    """Validate new handoff copies, preserving the old failed enclosing attempt."""
    binding = intent["saved_prefix"]
    require(binding["schema_version"] == "saved-prefix-recovery/v1", "saved-prefix version")
    inventory = json.loads(json.dumps(binding["inventory"]))
    saved_inputs = artifact(stage, "prefix/inputs.json", records)
    input_copy = str(Path(stage["output"]) / "prefix/inputs.json")
    require(
        stage["artifacts"][input_copy] == inventory["inputs"]["sha256"],
        "indirect bindings require authenticated copied inputs first",
    )
    require(
        inventory["e0"]["sha256_from"] == ["inputs", "e0", "sha256"]
        and inventory["config"]["sha256_from"] == ["inputs", "config_sha256"]
        and inventory["config"]["path_from"] == ["inputs", "config_path"],
        "only fixed E0/config indirections are allowed",
    )
    inventory["e0"]["sha256"] = saved_inputs["e0"]["sha256"]
    inventory["config"]["sha256"] = saved_inputs["config_sha256"]
    inventory["config"]["path"] = saved_inputs["config_path"]
    origin = Path(binding["source_output_root"])
    require(
        inventory["e0"]["path"] == str(origin / "freeze/e0.json")
        and saved_inputs["e0"]["path"] == inventory["e0"]["path"]
        and inventory["config"]["within"] == str(origin / "freeze/config")
        and Path(inventory["config"]["path"]).is_relative_to(origin / "freeze/config")
        and Path(inventory["config"]["path"]).suffix in {".yaml", ".yml"}
        and ".." not in Path(inventory["config"]["path"]).parts,
        "indirect metadata path escaped fixed old prefix",
    )
    require(
        binding["metadata_caps"]
        == {"files": 15, "per_file_bytes": 1024**2, "total_bytes": 15 * 1024**2}
        and binding["retry_authorized"] is False,
        "fixed handoff metadata cap",
    )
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
    journals = {"namespace_events", "capture_events", "physical_events"}
    require(set(inventory) == keys, "exact saved-prefix dependency inventory")
    handoff = artifact(stage, "handoff.json", records)
    require(
        handoff["schema_version"] == binding["schema_version"]
        and handoff["status"] == "PASS"
        and handoff["inherited_status"] == "INVALID_STOP"
        and handoff["checkpoint_payload_reauthenticated"] is False
        and handoff["old_capture_completion_created"] is False
        and handoff["retry_authorized"] is False,
        "handoff status or inherited completion forgery",
    )
    copies = handoff["prefix_metadata"]
    require(set(copies) == keys, "copied metadata inventory differs")
    old: dict[str, Any] = {}
    copied_paths: dict[str, str] = {}
    byte_total = 0
    for key in sorted(keys):
        declared, copy = inventory[key], copies[key]
        suffix = ".yaml" if key == "config" else ".jsonl" if key in journals else ".json"
        target = Path(stage["output"]) / "prefix" / (key + suffix)
        require(
            copy["path"] == str(target)
            and copy["source_path"] == declared["path"]
            and copy["sha256"] == declared["sha256"]
            and _sha(copy["sha256"]),
            "prefix copy path/byte identity",
        )
        require(
            type(declared["max_bytes"]) is int
            and type(copy["size_bytes"]) is int
            and 0 < copy["size_bytes"] <= declared["max_bytes"] <= 1024**2,
            "copied metadata byte bound",
        )
        old[key] = artifact(stage, "prefix/" + key + suffix, records)
        require(stage["artifacts"][str(target)] == declared["sha256"], "copy manifest byte binding")
        require(target.stat().st_size == copy["size_bytes"], "copy byte count")
        require(declared["path"] not in copied_paths, "duplicate inherited metadata path")
        copied_paths[declared["path"]] = str(target)
        byte_total += copy["size_bytes"]
        for field, expected in declared.get("required_fields", {}).items():
            require(
                isinstance(old[key], dict) and old[key].get(field) == expected,
                "bound inherited field differs: " + key + "." + field,
            )
    for key in ("source_closeout", "attestation", "failure"):
        require(bool(inventory[key].get("required_fields")), "unbound failure/closure attestation")
    require(byte_total <= 15 * 1024**2, "aggregate inherited metadata cap")
    expected_metadata = {
        "metadata_open_attempts": 15,
        "metadata_read_calls": 15,
        "metadata_bytes": byte_total,
        "metadata_copy_writes": 15,
    }
    require(stage["report"]["metadata_counters"] == expected_metadata, "new metadata accounting")
    old_intent = old["failed_intent"]
    require(
        old_intent["admitted"] is True
        and old_intent["study_id"] == STUDY
        and old_intent["source_revision"] == binding["failed_source_revision"]
        and inventory["failed_intent"]["sha256"] == binding["failed_intent_sha256"],
        "failed attempt identity",
    )
    aliases = {
        "capture/capture.json": "capture",
        "capture/capture-events.jsonl": "capture_events",
        "resolved-intent.json": "resolved_intent",
        "inputs.json": "inputs",
        "freeze/inputs.json": "inputs",
        "namespaces/namespace-materialization.json": "namespaces",
        "namespaces/resolved-namespaces-intent.json": "namespace_intent",
        "namespaces/events.jsonl": "namespace_events",
    }
    inherited = {
        "output": binding["source_output_root"],
        "artifacts": stage["artifacts"],
        "inherited_paths": copied_paths,
        "inherited_aliases": {alias: copies[key]["path"] for alias, key in aliases.items()},
    }
    # This is an explicit historical metadata context, not a synthetic PASS stage.
    capture = validate_capture(old_intent, inherited, records)
    original_producer, original_inputs = validate_inputs(old_intent, capture, inherited, records)
    require(
        old["namespaces"]["counters"] == binding["inherited_metadata_counters"],
        "historical metadata cost changed",
    )
    require(old["failure"]["status"] == "INVALID_STOP", "failed capture relabeled success")
    require(
        old["failure"]["error"] == old["physical"]["error"]
        and old["failure"]["retry_authorized"] is False,
        "failed physical/outer error identity",
    )
    old_cap = next(row for row in old_intent["stages"] if row["id"] == "capture")
    inherited_counts = validate_physical(
        old["physical"], old["physical_events"], old_cap["counter_caps"], inherited_failure=True
    )
    expected_inherited = dict.fromkeys(COUNTERS, 0)
    expected_inherited.update(
        checkpoint_file_opens=16,
        checkpoint_read_calls=42,
        checkpoint_loads=1,
        checkpoint_bytes_reserved=86_308_029,
        checkpoint_bytes_read=86_308_029,
    )
    require(
        inherited_counts
        == expected_inherited
        == binding["inherited_counters"]
        == handoff["inherited_counters"]
        == stage["report"]["inherited_counters"],
        "inherited cost erased, repeated or changed",
    )
    require(stage["report"]["inherited_status"] == "INVALID_STOP", "outer failure status erased")
    require(
        handoff["inherited_metadata_counters"] == binding["inherited_metadata_counters"]
        and handoff["inherited_guarded_seconds"] == binding["inherited_guarded_seconds"],
        "inherited metadata/time summary changed",
    )
    current = dict.fromkeys(COUNTERS, 0)
    current["test_cases"] = 4
    require(stage["report"]["counters"] == current, "handoff performed undeclared numerical work")
    require(
        stage["report"]["costs"]
        == {
            "inherited": inherited_counts,
            "new": current,
            "combined": {key: inherited_counts[key] + current[key] for key in COUNTERS},
        },
        "inherited/new/combined cost separation",
    )
    resolved = artifact(stage, "resolved-intent.json", records)
    inputs = artifact(stage, "inputs.json", records)
    producer = resolved["producer"]
    expected_template = json.loads(json.dumps(old_intent["producer"]))
    expected_producer = json.loads(json.dumps(original_producer))
    for key in ("evaluator_source", "config"):
        expected_template[key] = intent["producer"][key]
        expected_producer[key] = intent["producer"][key]
    require(expected_template == intent["producer"], "new template changed old frozen science")
    require(expected_producer == producer, "unapproved handoff resolved producer drift")
    expected_resolved = json.loads(json.dumps(intent))
    expected_resolved["producer"] = expected_producer
    require(resolved == expected_resolved, "handoff changed new authority fields")
    expected_config = dict(original_producer["config"])
    expected_config["path"] = intent["producer"]["config"]["path"]
    require(producer["config"] == expected_config, "only config path may change; bytes stay fixed")
    executable = producer["evaluator_source"]
    require(
        executable["git_commit"] == intent["source_revision"]
        and executable["closure_sha256"] == digest(executable["source_manifest"])
        and executable["evaluator_sha256"]
        == executable["source_manifest"]["src/scripts/tournament_eval.py"],
        "new executable provenance self-binding",
    )
    for name, sha in executable["source_manifest"].items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts, "source manifest path")
        require(
            intent["source_sha256"].get(str(Path(intent["repo"]) / relative)) == sha,
            "executable source missing from authenticated new closure",
        )
    expected_inputs = json.loads(json.dumps(original_inputs))
    expected_inputs["e0"] = {key: copies["e0"][key] for key in ("path", "sha256")}
    expected_inputs["config_path"] = copies["config"]["path"]
    expected_inputs["producer_sha256"] = digest(producer)
    expected_inputs["serving_contract"]["source_closure_sha256"] = executable["closure_sha256"]
    require(inputs == expected_inputs, "handoff changed unapproved saved input leaf")
    require(
        handoff["checkpoint_snapshots"] == capture["checkpoint_snapshots"], "snapshot substitution"
    )
    expected_rebindings = {
        "original_template_producer_sha256": digest(old_intent["producer"]),
        "new_template_producer_sha256": digest(intent["producer"]),
        "saved_generated_fields_inherited": ["seed_namespaces", "seed_provenance", "serving_plan"],
        "saved_checkpoint_pool_identities_inherited": True,
        "original_producer_sha256": digest(original_producer),
        "executable_producer_sha256": digest(producer),
        "original_evaluator_source": original_producer["evaluator_source"],
        "executable_evaluator_source": executable,
        "original_config_path": original_inputs["config_path"],
        "copied_config_path": inputs["config_path"],
        "original_e0": original_inputs["e0"],
        "inherited_e0_copy": inputs["e0"],
        "input_changed_fields": [
            "e0.path",
            "config_path",
            "producer_sha256",
            "serving_contract.source_closure_sha256",
        ],
    }
    require(handoff["rebindings"] == expected_rebindings, "E0 origin/executable rebindings")
    fixtures = artifact(stage, "handoff-fixtures.json", records)
    cases = fixtures["cases"]
    require(
        fixtures["schema_version"] == 1
        and fixtures["status"] == "PASS"
        and fixtures["case_count"] == stage["report"]["synthetic_case_count"] == 4
        and [row["name"] for row in cases]
        == [
            "tuple-list-builder-write-read-consumer",
            "changed-contract-leaf-rejected",
            "missing-or-tampered-prefix-rejected",
            "inherited-new-counters-separated",
        ]
        and all(row["status"] == "PASS" for row in cases)
        and fixtures["model_or_game_work"] == 0
        and fixtures["synthetic_file_reads"] == 14
        and fixtures["synthetic_file_writes"] == 6
        and fixtures["synthetic_bytes_ceiling"] == 1024**2,
        "four complete new handoff fixtures",
    )
    synthetic = [
        Path(path)
        for path in stage["artifacts"]
        if Path(path).is_relative_to(Path(stage["output"]) / "synthetic-new-run")
    ]
    require(
        len(synthetic) == 5 and sum(path.stat().st_size for path in synthetic) <= 1024**2,
        "synthetic saved metadata bound",
    )
    evidence = {
        "inherited_status": "INVALID_STOP",
        "inherited_counters": inherited_counts,
        "inherited_namespace_counters": old["namespaces"]["counters"],
        "inherited_guarded_seconds": binding["inherited_guarded_seconds"],
        "inherited_closeout_sha256": copies["source_closeout"]["sha256"],
        "inherited_attestation_sha256": copies["attestation"]["sha256"],
        "new_handoff_counters": current,
        "new_handoff_metadata_counters": expected_metadata,
        "old_e0_sha256": copies["e0"]["sha256"],
        "rebindings": expected_rebindings,
        "old_capture_completion_created": False,
        "checkpoint_payload_reads": 0,
        "handoff_fixture_cases": [row["name"] for row in cases],
    }
    return producer, inputs, evidence


def validate_fixtures(intent: dict, stage: dict, records: Records) -> dict:
    """Require all new tests once, including setup/call/teardown; never rerun them."""
    result = artifact(stage, "synthetic-results.json", records)
    expected = intent["qualification"]["expected_test_cases"]
    require(type(expected) is int and expected == 75, "fixed prospective fixture inventory")
    require(
        result["schema_version"] == 1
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
    nodeids: dict[str, list[str]] = {}
    for row in result["results"]:
        require(
            row["outcome"] == "passed" and row["when"] in {"setup", "call", "teardown"},
            "failed/skipped/recovered fixture",
        )
        node = row["nodeid"]
        require(node.split("::", 1)[0] in modules, "unfrozen test module")
        require(type(row["duration"]) in (int, float) and row["duration"] >= 0, "fixture duration")
        nodeids.setdefault(node, []).append(row["when"])
    require(
        len(nodeids) == expected
        and all(parts == ["setup", "call", "teardown"] for parts in nodeids.values()),
        "fixture repeated or missing phase",
    )
    require(stage["report"]["counters"]["test_cases"] == expected, "fixture physical count")
    require(
        stage["report"]["counters"]["episodes"] == 0
        and stage["report"]["counters"]["game_constructions"] == 0,
        "synthetic fixtures constructed gameplay",
    )
    return {"cases": expected, "nodeids_sha256": digest(sorted(nodeids))}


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


def validate_inputs(
    intent: dict, capture: dict, stage: dict, records: Records
) -> tuple[dict, dict]:
    """Tie newly resolved unknown pool hashes and E0 JSON to the capture receipt."""
    resolved = artifact(stage, "resolved-intent.json", records)
    inputs = artifact(stage, "inputs.json", records)
    require(
        {
            key: value
            for key, value in resolved.items()
            if key not in {"producer", "namespace_materialization_receipt", "producer_resolution"}
        }
        == {key: value for key, value in intent.items() if key != "producer"},
        "resolved intent changed outer authority fields",
    )
    for key in (
        "study_id",
        "source_revision",
        "source_sha256",
        "candidate_sha256",
        "stages",
        "qualification",
        "device",
        "frozen_utc",
        "deadline",
        "capture",
    ):
        require(resolved[key] == intent[key], "resolved authority drift: " + key)
    p = resolved["producer"]
    require(inputs["producer_sha256"] == digest(p), "resolved producer binding")
    lookup = {
        row["sha256"]: ["checkpoint", row["snapshot_path"]]
        for row in capture["checkpoint_snapshots"]
    }
    require(inputs["specs"] == lookup, "inputs/captured checkpoint identities")
    source_by_path = {row["source_path"]: row["sha256"] for row in capture["checkpoint_snapshots"]}
    roles = [p["incumbent"], *p["checkpoint_pool"], p["candidate"]]
    require(
        len(roles) == 6
        and [row["path"] for row in roles]
        == [row["reference"] for row in capture["source_agents"]],
        "fixed policy role order",
    )
    require(
        all(source_by_path[row["path"]] == row["sha256"] for row in roles),
        "resolved policy role hashes",
    )
    require(
        p["candidate"]["sha256"] == SOURCE_SHA256 and p["incumbent"]["sha256"] == CHAMPION_SHA256,
        "resolved candidate/incumbent",
    )
    profile = p["profile"]
    require(
        inputs["profile"] == profile and profile["digest"] == digest(profile["descriptor"]),
        "profile identity",
    )
    d, w = profile["descriptor"], profile["descriptor"]["world"]
    require(
        d["name"] == "promotion-v2-watch-rect"
        and d["scored_horizon"] == 5000
        and d["observation_progress_horizon"] == 5000
        and w["num_snakes"] == 6
        and w["initial_food"] == 300
        and w["max_capacity"] == 10400
        and w["max_length"] == 150
        and w["starvation_max_frames"] == 500,
        "fixed declared deployment",
    )
    require(
        w["normalization"] == {"max_frames": 5000.0, "max_length": 150.0, "starvation_max": 500.0}
        and all(type(x) is float for x in w["normalization"].values()),
        "deployment normalization encoding",
    )
    require(
        d["world_digest"] == digest(w) and d["runtime_digest"] == digest(d["runtime"]),
        "profile nested digests",
    )
    e0_path = bound_metadata_path(stage, inputs["e0"]["path"])
    require(str(e0_path) in stage["artifacts"], "E0 omitted from capture artifacts")
    e0 = records.read(e0_path, inputs["e0"]["sha256"])
    require(
        e0["checkpoint_snapshots"] == capture["checkpoint_snapshots"]
        and e0["evaluation_profile"] == profile,
        "E0 captured identities/profile",
    )
    require(
        e0["evaluator"]["git"]
        == {
            "commit": intent["source_revision"],
            "dirty": False,
            "diff_sha256": hashlib.sha256(b"").hexdigest(),
        },
        "E0 clean committed source",
    )
    require(
        e0["evaluator"]["source_manifest"] == p["evaluator_source"]["source_manifest"],
        "E0 source manifest",
    )
    require(
        inputs["config_sha256"] == p["config"]["sha256"] == e0["config"]["sha256"],
        "deployment YAML binding",
    )
    config_path = bound_metadata_path(stage, inputs["config_path"])
    require(str(config_path) in stage["artifacts"], "frozen config omitted from artifacts")
    records.read(config_path, inputs["config_sha256"])
    ns = p["seed_namespaces"]["shakedown"]
    require(
        len(ns) == 4 and len(set(ns)) == 4 and all(type(x) is int and 0 <= x < 2**32 for x in ns),
        "four shakedown IDs",
    )
    require(artifact(stage, "freeze/inputs.json", records) == inputs, "copied input bundle differs")
    freeze = dict.fromkeys(COUNTERS, 0)
    freeze.update(
        checkpoint_file_opens=6,
        checkpoint_read_calls=6,
        checkpoint_loads=1,
        checkpoint_bytes_reserved=51_788_102,
        checkpoint_bytes_read=51_788_102,
    )
    if "inherited_paths" not in stage:
        require(
            stage["report"]["byte_capture_counters"] == capture["physical_counters"]
            and stage["report"]["input_freeze_counters"] == freeze,
            "capture/freeze subphase accounting",
        )
        require(
            stage["report"]["counters"]
            == {key: freeze[key] + capture["physical_counters"][key] for key in COUNTERS},
            "capture/freeze aggregate accounting",
        )
    validate_namespaces(intent, resolved, stage, records)
    original = json.loads(json.dumps(intent["producer"]))
    for key in ("seed_namespaces", "seed_provenance", "serving_plan"):
        require(
            original.get(key) is None or original[key] == p[key],
            "materialized producer replaced a frozen field",
        )
        original[key] = p[key]
    old_roles = [original["incumbent"], *original["checkpoint_pool"], original["candidate"]]
    for old, new in zip(old_roles, roles):
        require(
            old["path"] == new["path"] and old["sha256"] in (None, new["sha256"]),
            "capture selected a different policy",
        )
        old["sha256"] = new["sha256"]
    require(original == p, "resolved producer changed unapproved fields")
    middle = artifact(stage, "namespaces/resolved-namespaces-intent.json", records)
    expected_resolved = json.loads(json.dumps(middle["producer"]))
    middle_roles = [
        expected_resolved["incumbent"],
        *expected_resolved["checkpoint_pool"],
        expected_resolved["candidate"],
    ]
    for role in middle_roles:
        captured_sha = source_by_path[role["path"]]
        require(
            role["sha256"] is None or role["sha256"] == captured_sha,
            "resolved hash replaced a known identity",
        )
        role["sha256"] = captured_sha
    require(expected_resolved == p, "capture resolution changed non-hash producer fields")
    require(
        resolved["producer_resolution"]
        == {
            "schema_version": "task-aligned-captured-producer/v1",
            "original_producer_sha256": digest(middle["producer"]),
            "resolved_producer_sha256": digest(p),
            "capture_snapshots_sha256": digest(capture["checkpoint_snapshots"]),
            "rule": "replace-only-declared-null-checkpoint-hashes-by-exact-source-path",
        },
        "capture producer resolution receipt",
    )
    return p, inputs


def validate_namespaces(intent: dict, resolved: dict, stage: dict, records: Records) -> None:
    """Inspect new namespace receipts, preserving uint64 history without reopening it."""
    receipt = artifact(stage, "namespaces/namespace-materialization.json", records)
    middle = artifact(stage, "namespaces/resolved-namespaces-intent.json", records)
    spec = intent["namespace_materialization"]
    require(
        {
            key: value
            for key, value in middle.items()
            if key not in {"producer", "namespace_materialization_receipt"}
        }
        == {key: value for key, value in intent.items() if key != "producer"},
        "namespace materialization changed outer authority fields",
    )
    require(
        receipt["schema_version"] == "task-aligned-challenger-namespaces/v1"
        and receipt["status"] == "PASS"
        and receipt["namespace_spec_sha256"] == digest(spec)
        and receipt["original_intent_semantic_sha256"] == digest(intent)
        and receipt["original_producer_sha256"] == digest(intent["producer"]),
        "namespace materialization identity",
    )
    require(
        receipt
        == middle["namespace_materialization_receipt"]
        == resolved["namespace_materialization_receipt"],
        "namespace receipt linkage",
    )
    require(
        receipt["resolved_producer_sha256"] == digest(middle["producer"]),
        "namespace producer digest",
    )
    expected_counts = {
        "metadata_file_reads": 4,
        "metadata_read_calls": 4,
        "metadata_bytes": 6_339_153,
        "metadata_hash_passes": 4,
        "checkpoint_loads": 0,
        "model_forwards": 0,
        "optimizer_updates": 0,
    }
    require(
        receipt["counters"] == expected_counts,
        "bounded namespace metadata accounting",
    )
    require(receipt["metadata_bytes_ceiling"] == 11 * 1024**2, "namespace byte cap")
    for role, binding in spec["metadata_sources"].items():
        observed = receipt["metadata_sources"][role]
        require(
            all(observed[key] == binding[key] for key in ("path", "sha256", "size_bytes")),
            "namespace named metadata identity",
        )
    events = artifact(stage, "namespaces/events.jsonl", records)
    require(len(events) == 12, "four exact namespace open/read/authentication sequences")
    reconstructed = dict.fromkeys(expected_counts, 0)
    seen_roles = set()
    for offset in range(0, 12, 3):
        role = events[offset]["role"]
        require(
            role in spec["metadata_sources"] and role not in seen_roles,
            "namespace repeated/unknown metadata role",
        )
        seen_roles.add(role)
        for index, kind in enumerate(
            ("before-metadata-open", "before-metadata-read", "metadata-authenticated")
        ):
            event = events[offset + index]
            require(
                event["event"] == kind and event["role"] == role,
                "namespace metadata sequence failed or changed",
            )
            if index == 0:
                reconstructed["metadata_file_reads"] += 1
            elif index == 1:
                reconstructed["metadata_read_calls"] += 1
            else:
                reconstructed["metadata_bytes"] += spec["metadata_sources"][role]["size_bytes"]
                reconstructed["metadata_hash_passes"] += 1
            require(event["counters"] == reconstructed, "namespace journal counter evolution")
    require(
        reconstructed == expected_counts and seen_roles == set(spec["metadata_sources"]),
        "namespace journal final inventory",
    )
    p = resolved["producer"]
    namespaces, provenance = p["seed_namespaces"], p["seed_provenance"]
    projection = {
        role: {key: binding[key] for key in ("path", "sha256", "fields")}
        for role, binding in spec["metadata_sources"].items()
    }
    require(
        provenance["metadata_sources"] == receipt["validation"]["metadata_sources"] == projection,
        "provenance role/path/hash/field bindings",
    )
    original_middle = json.loads(json.dumps(intent["producer"]))
    for key in ("seed_namespaces", "seed_provenance", "serving_plan"):
        require(
            original_middle.get(key) is None or original_middle[key] == middle["producer"][key],
            "namespace overwrote a frozen producer field",
        )
        original_middle[key] = middle["producer"][key]
    require(
        original_middle == middle["producer"], "namespace changed non-namespace producer fields"
    )
    require(
        namespaces == middle["producer"]["seed_namespaces"]
        and provenance == middle["producer"]["seed_provenance"]
        and digest(namespaces) == receipt["seed_namespaces_sha256"],
        "namespace saved IDs",
    )
    counts = {"development": 16, "shakedown": 4, "pilot": 16, "final": 120, "serving": 50}
    require(
        spec["namespace_counts"] == counts and spec["collision_policy"] == "stop-no-repair",
        "fixed namespace recipe",
    )
    history = namespaces["training"]
    selection = provenance["selection_world_ids"]
    require(
        len(history) == len(set(history)) == 25087
        and len(selection) == len(set(selection)) == 160
        and all(type(x) is int and 0 <= x < 2**64 for x in history + selection),
        "recorded uint64 history inventory",
    )
    used = set(history) | set(selection)
    require(not set(history).intersection(selection), "recorded history overlaps selection")
    for name, count in counts.items():
        expected = [
            int.from_bytes(
                hashlib.sha256(
                    f"task-aligned-challenger-20260924/original6102/v1|{name}|{index}".encode()
                ).digest()[:4],
                "big",
            )
            for index in range(count)
        ]
        require(
            namespaces[name] == expected
            and len(set(expected)) == count
            and not used.intersection(expected),
            "namespace derivation/collision",
        )
        used.update(expected)
    validation = receipt["validation"]
    require(
        validation["training_world_count"] == 25087
        and validation["selection_world_count"] == 160
        and validation["training_world_ids_sha256"] == digest(sorted(history))
        and validation["selection_world_ids_sha256"] == digest(sorted(selection))
        and validation["executable_seed_counts"] == counts,
        "namespace validation summary",
    )
    require(
        provenance["coverage"]
        == validation["coverage"]
        == {
            "training": "completed-three-lineage-task-aligned-union",
            "ancestry": "incomplete",
            "all_history_novelty": False,
            "geometry_novelty": False,
        },
        "unwarranted history coverage claim",
    )
    require(
        p["serving_plan"]
        == [
            {
                "episode_id": f"serving-{index:02d}",
                "serving_seed": seed,
                "mode": "watch" if index == 0 else "play",
            }
            for index, seed in enumerate(namespaces["serving"])
        ],
        "fixed future serving plan",
    )


def validate_rollouts(p: dict, stage: dict, records: Records) -> list[str]:
    """Check twelve completed cells and paired roster identities, not utility."""
    seeds = p["seed_namespaces"]["shakedown"][:2]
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


def pulse(path: Path | None, phase: str) -> None:
    """Update only this stage's declared heartbeat."""
    if path is not None:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"stage_id": "audit", "time": time.time(), "phase": phase}))
        temporary.replace(path)


def audit_qualification(
    intent_path: Path, root: Path, out: Path, heartbeat: Path | None = None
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
        heartbeat is None or heartbeat.resolve() == out.resolve() / "heartbeat.json",
        "audit heartbeat boundary",
    )
    require(
        not (out / "report.json").exists() and not (out / "audit-evidence.json").exists(),
        "audit already attempted",
    )
    pulse(heartbeat, "source-authentication")
    sources = source_authentication(intent)
    records = Records(root)
    stages = validate_stages(intent, intent_sha, records)
    pulse(heartbeat, "saved-prefix-handoff")
    producer, inputs, handoff_evidence = validate_handoff(intent, stages["handoff"], records)
    pulse(heartbeat, "fixtures-and-fourteen-cells")
    fixture_summary = validate_fixtures(intent, stages["fixtures"], records)
    cell_ids = validate_rollouts(producer, stages["shakedown"], records)
    for mode in ("watch", "play"):
        cell_ids.append(validate_serving(producer, inputs, stages[mode], records, mode))
    require(len(cell_ids) == len(set(cell_ids)) == 14, "fixed qualification cell count")
    totals = {
        key: sum(stage["report"]["counters"][key] for stage in stages.values()) for key in COUNTERS
    }
    require(
        totals["episodes"] == 14
        and totals["test_cases"] == 79
        and totals["frame_attempts"] <= 70000
        and totals["optimizer_updates"] == 0,
        "aggregate qualification physical scope",
    )
    require(
        (root / "audit/completed.json").exists() is False,
        "audit cannot certify its own controller closeout",
    )
    evidence = {
        "schema_version": AUDIT_SCHEMA,
        "study_id": STUDY,
        "status": "PASS",
        "intent_sha256": intent_sha,
        "audited_prior_stages": list(STAGES[:-1]),
        "cell_ids": cell_ids,
        "fixtures": fixture_summary,
        "saved_prefix_handoff": handoff_evidence,
        "source_authentication": sources,
        "prior_physical_counters": totals,
        "new_attempt_physical_counters": totals,
        "inherited_failed_prefix_counters": handoff_evidence["inherited_counters"],
        "audit_json_reads": len(records.cache) + len(intent_records.cache),
        "audit_json_bytes": records.bytes_read + intent_records.bytes_read,
        "checkpoint_payload_reads": 0,
        "model_imports": 0,
        "gameplay_replays": 0,
        "receipt_scope": "five prior stages; root must reconcile this audit stage once",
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
    write_once(out / "report.json", report)
    pulse(heartbeat, "audit-complete-pending-root-closeout")
    return report


def main() -> None:
    """Run only in a separately admitted, supervised audit child."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("intent", "root", "out", "heartbeat"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stage-id", choices=("audit",), required=True)
    args = parser.parse_args()
    try:
        audit_qualification(args.intent, args.root, args.out, args.heartbeat)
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
