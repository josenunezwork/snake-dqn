"""Explicit metadata-only saved-prefix recovery; no checkpoint or history access."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from research.task_aligned_challenger_20260924.physical import COUNTERS, PhysicalLedger
from research.task_aligned_challenger_20260924.public_artifacts import json_native

SCHEMA = "saved-prefix-recovery/v1"
STUDY = "task-aligned-bridge-qualification-20260924"
INVENTORY = frozenset(
    {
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
)
JOURNALS = frozenset({"namespace_events", "capture_events", "physical_events"})


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError("saved prefix: " + message)


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def semantic_equal(first: Any, second: Any) -> None:
    require(json_native(first) == json_native(second), "substantive JSON contract differs")


def write_json(path: Path, value: Any) -> None:
    payload = (
        json.dumps(json_native(value), sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def authenticate_bytes(payload: bytes, expected: str) -> None:
    require(hashlib.sha256(payload).hexdigest() == expected, "metadata digest differs")


def inventory_shape(inventory: dict) -> None:
    require(set(inventory) == INVENTORY, "missing or extra saved-prefix dependency")
    paths = [entry["path"] for entry in inventory.values() if "path" in entry]
    require(len(paths) == len(set(paths)), "duplicate inventory paths")
    for key, entry in inventory.items():
        if "path" in entry:
            path = Path(entry["path"])
            require(
                path.is_absolute()
                and path.suffix
                in (
                    {".yaml", ".yml"}
                    if key == "config"
                    else {".jsonl"} if key in JOURNALS else {".json"}
                ),
                "only explicit metadata paths are readable",
            )
        else:
            require(
                key == "config" and entry.get("path_from") == ["inputs", "config_path"],
                "only the saved config path may be indirect",
            )
        if "sha256_from" in entry:
            require(
                (key == "e0" and entry["sha256_from"] == ["inputs", "e0", "sha256"])
                or (key == "config" and entry["sha256_from"] == ["inputs", "config_sha256"]),
                "only saved E0/config digest indirection is permitted",
            )
        require(
            type(entry["max_bytes"]) is int and 0 < entry["max_bytes"] <= 1024**2,
            "bounded metadata allowance required",
        )


def separate_costs(inherited: dict, current: dict) -> dict:
    require(set(inherited) == set(current) == set(COUNTERS), "physical counter inventory")
    require(
        all(type(v) is int and v >= 0 for d in (inherited, current) for v in d.values()),
        "nonnegative physical counters",
    )
    require(
        inherited["optimizer_updates"] == current["optimizer_updates"] == 0,
        "no learning in either prefix",
    )
    return {
        "inherited": dict(inherited),
        "new": dict(current),
        "combined": {key: inherited[key] + current[key] for key in COUNTERS},
    }


def synthetic_handoff(out: Path) -> tuple[dict, dict, dict, dict, Path]:
    """Tiny invented metadata exercises real builder and completed-handoff consumer.

    No checkpoint exists or is accessed. This fixture does not stand in for an
    actual old failure receipt or qualify any candidate.
    """
    root = out / "synthetic-new-run"
    target = root / "handoff/output"
    target.mkdir(parents=True)
    old_out = out / "synthetic-old-output"
    inherited = dict.fromkeys(COUNTERS, 0)
    inherited["checkpoint_loads"] = 1
    snapshots = [
        {
            "source_path": f"/synthetic/source-{index}.pth",
            "sha256": str(index) * 64,
            "snapshot_path": str(old_out / "capture" / (str(index) * 64 + ".pth")),
        }
        for index in range(1, 6)
    ]
    roles = [{"path": row["source_path"], "sha256": row["sha256"]} for row in snapshots]
    producer = {
        "incumbent": roles[0],
        "checkpoint_pool": roles[:4],
        "candidate": roles[4],
        "seed_namespaces": {"training": [1001], "shakedown": [1, 2, 3, 4]},
        "seed_provenance": {"synthetic": True},
        "serving_plan": [],
        "profile": {"synthetic": True},
        "config": {"path": "/synthetic/source.yaml", "sha256": "c" * 64},
        "evaluator_source": {"closure_sha256": "a" * 64},
    }
    template = json_native(producer)
    for row in template["checkpoint_pool"][1:]:
        row["sha256"] = None
    for key in ("seed_namespaces", "seed_provenance", "serving_plan"):
        template[key] = None
    old = {
        "admitted": True,
        "study_id": STUDY,
        "source_revision": "synthetic-source",
        "producer": template,
    }
    namespace = {
        "status": "PASS",
        "original_intent_semantic_sha256": digest(old),
        "seed_namespaces_sha256": digest(producer["seed_namespaces"]),
    }
    resolved = {**old, "producer": producer, "namespace_materialization_receipt": namespace}
    agents = [
        {"kind": "checkpoint", "reference": row["path"]} for row in [roles[0], *roles[:4], roles[4]]
    ]
    inputs = {
        "producer_sha256": digest(producer),
        "profile": producer["profile"],
        "e0": {"path": "/synthetic/e0.json", "sha256": "e" * 64},
        "config_path": "/synthetic/config.yaml",
        "config_sha256": "c" * 64,
        "specs": {row["sha256"]: ["checkpoint", row["snapshot_path"]] for row in snapshots},
        "serving_contract": {
            "source_closure_sha256": "a" * 64,
            "observation": {"descriptor": {"shape": (9, 31, 31)}},
        },
    }
    records = {
        "failed_intent": old,
        "resolved_intent": resolved,
        "namespace_intent": resolved,
        "namespaces": namespace,
        "capture": {"status": "PASS", "checkpoint_snapshots": snapshots, "source_agents": agents},
        "physical": {"status": "INVALID_STOP", "counters": inherited},
        "failure": {"status": "INVALID_STOP"},
        "inputs": inputs,
        "e0": {
            "evaluation_profile": producer["profile"],
            "checkpoint_snapshots": snapshots,
            "source_agents": agents,
        },
    }
    binding = {
        "source_output_root": str(old_out),
        "failed_source_revision": "synthetic-source",
        "inherited_counters": inherited,
        "failed_intent_sha256": "f" * 64,
        "inventory": {
            "failed_intent": {"sha256": "f" * 64},
            "e0": inputs["e0"],
            "config": {"path": inputs["config_path"], "sha256": "c" * 64},
        },
    }
    current = json_native(template)
    current["evaluator_source"] = {"closure_sha256": "b" * 64}
    current["config"]["path"] = "/synthetic/new-source.yaml"
    intent = {
        "saved_prefix": binding,
        "producer": current,
        "qualification": {
            "inputs_path": str(target / "inputs.json"),
            "resolved_intent_path": str(target / "resolved-intent.json"),
        },
    }
    copies = {
        "e0": {"path": str(target / "copied-e0.json"), "sha256": "e" * 64},
        "config": {"path": str(target / "copied-config.yaml"), "sha256": "c" * 64},
    }
    handoff = build_handoff(intent, records, copies, target)
    require(
        json.loads((target / "inputs.json").read_bytes())
        == json_native(inputs_for_handoff(intent, records, copies)[1]),
        "builder return/write boundary differs",
    )
    artifacts = [
        {"path": name, "sha256": hashlib.sha256((target / name).read_bytes()).hexdigest()}
        for name in ("handoff.json", "inputs.json", "resolved-intent.json")
    ]
    report = {"status": "PASS", "stage_id": "handoff", "artifacts": artifacts}
    write_json(target / "report.json", report)
    complete = {
        "intent_sha256": "s" * 64,
        "stage_id": "handoff",
        "report_sha256": hashlib.sha256((target / "report.json").read_bytes()).hexdigest(),
        "artifacts": {str(target / row["path"]): row["sha256"] for row in artifacts},
    }
    write_json(root / "handoff/completed.json", complete)
    consumed = consume_handoff(intent, root, "s" * 64)
    require(
        consumed[1]["specs"] == inputs["specs"]
        and len(consumed[2]) == 5
        and consumed[0]["producer"]["seed_namespaces"] == producer["seed_namespaces"]
        and consumed[0]["producer"]["checkpoint_pool"] == producer["checkpoint_pool"]
        and consumed[1]["producer_sha256"] == digest(consumed[0]["producer"])
        and consumed[1]["config_path"] == copies["config"]["path"]
        and consumed[1]["e0"] == copies["e0"]
        and consumed[1]["serving_contract"]["source_closure_sha256"] == "b" * 64,
        "joined handoff consumer differs",
    )
    return inputs, consumed[1], handoff, intent, root


def run_cases(out: Path, ledger: PhysicalLedger) -> dict:
    """Four newly authored stdlib cases, invoked only inside admitted handoff."""
    rows = []

    def rejected(operation: Any) -> None:
        try:
            operation()
        except ValueError:
            return
        raise ValueError("negative synthetic case did not reject")

    ledger.charge("test_cases")
    original, consumed, _, synthetic_intent, synthetic_root = synthetic_handoff(out)
    semantic_equal(
        original["serving_contract"]["observation"], consumed["serving_contract"]["observation"]
    )
    rows.append({"name": "tuple-list-builder-write-read-consumer", "status": "PASS"})

    ledger.charge("test_cases")
    changed = json_native(consumed["serving_contract"]["observation"])
    changed["descriptor"]["shape"][0] = 8
    rejected(lambda: semantic_equal(original["serving_contract"]["observation"], changed))
    rows.append({"name": "changed-contract-leaf-rejected", "status": "PASS"})

    ledger.charge("test_cases")
    rejected(lambda: inventory_shape({}))
    # Mutate only newly authored synthetic data. The real consumer must reject
    # its original completed receipt's now-mismatched input hash.
    changed_inputs = json_native(consumed)
    changed_inputs["serving_contract"]["observation"]["descriptor"]["shape"][0] = 8
    (synthetic_root / "handoff/output/inputs.json").write_text(json.dumps(changed_inputs))
    rejected(lambda: consume_handoff(synthetic_intent, synthetic_root, "s" * 64))
    rows.append({"name": "missing-or-tampered-prefix-rejected", "status": "PASS"})

    ledger.charge("test_cases")
    inherited, current = dict.fromkeys(COUNTERS, 0), dict.fromkeys(COUNTERS, 0)
    inherited["checkpoint_loads"], current["test_cases"] = 1, 4
    costs = separate_costs(inherited, current)
    require(
        costs["inherited"] == inherited
        and costs["new"] == current
        and costs["combined"]["checkpoint_loads"] == 1
        and costs["new"]["checkpoint_loads"] == 0,
        "inherited cost was reset or replayed",
    )
    rows.append({"name": "inherited-new-counters-separated", "status": "PASS"})
    require(
        sum(path.stat().st_size for path in (out / "synthetic-new-run").rglob("*.json")) <= 1024**2,
        "synthetic fixture aggregate size ceiling",
    )
    result = {
        "schema_version": 1,
        "status": "PASS",
        "cases": rows,
        "case_count": 4,
        "synthetic_file_reads": 14,
        "synthetic_file_writes": 6,
        "synthetic_bytes_ceiling": 1024 * 1024,
        "model_or_game_work": 0,
        "synthetic_limits": "invented metadata; prefix filesystem authentication is not exercised",
    }
    write_json(out / "handoff-fixtures.json", result)
    return result


def load_prefix(binding: dict, out: Path, counters: dict) -> tuple[dict, dict, dict]:
    """Read each exact inventoried metadata file once and preserve identical copies."""
    require(binding["schema_version"] == SCHEMA, "recovery version")
    require(
        binding["metadata_caps"]
        == {"files": 15, "per_file_bytes": 1024**2, "total_bytes": 15 * 1024**2},
        "fixed metadata caps",
    )
    inventory = binding["inventory"]
    inventory_shape(inventory)
    copies, records = {}, {}
    effective_inventory = {}
    destination = out / "prefix"
    destination.mkdir()
    for key in ["inputs", *sorted(INVENTORY - {"inputs"})]:
        entry = dict(inventory[key])

        def indirect(keys: list[str]) -> Any:
            value = records
            for name in keys:
                value = value[name]
            return value

        if "path_from" in entry:
            entry["path"] = indirect(entry["path_from"])
        if "sha256_from" in entry:
            entry["sha256"] = indirect(entry["sha256_from"])
        path = Path(entry["path"])
        if key == "e0":
            require(
                path == Path(binding["source_output_root"]) / "freeze/e0.json",
                "fixed saved E0 path",
            )
        if key == "config":
            boundary = Path(binding["source_output_root"]) / "freeze/config"
            require(
                Path(entry["within"]) == boundary
                and path.is_absolute()
                and path.is_relative_to(boundary)
                and path.suffix in {".yaml", ".yml"}
                and path.resolve() == path,
                "saved config content-addressed boundary",
            )
        effective_inventory[key] = entry
        require(
            not path.is_symlink() and path.resolve() == path, "metadata symlink or path indirection"
        )
        counters["metadata_open_attempts"] += 1
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            require(before.st_size <= entry["max_bytes"], "metadata size exceeds admission")
            counters["metadata_read_calls"] += 1
            payload = stream.read(entry["max_bytes"])
            after = os.fstat(stream.fileno())
        require(
            (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            and len(payload) == before.st_size,
            "metadata changed during read",
        )
        counters["metadata_bytes"] += len(payload)
        authenticate_bytes(payload, entry["sha256"])
        if key != "config" and key not in JOURNALS:
            records[key] = json.loads(payload)
            for field, expected in entry.get("required_fields", {}).items():
                require(
                    records[key].get(field) == expected,
                    "required saved field: " + key + "." + field,
                )
        suffix = ".yaml" if key == "config" else ".jsonl" if key in JOURNALS else ".json"
        target = destination / (key + suffix)
        with target.open("xb") as stream:
            counters["metadata_copy_writes"] += 1
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        copies[key] = {
            "path": str(target),
            "sha256": entry["sha256"],
            "source_path": str(path),
            "size_bytes": len(payload),
        }
    records["_inventory"] = effective_inventory
    return records, copies, counters


def validate_prefix(binding: dict, records: dict) -> dict:
    """Validate saved joins without replaying namespace generation or capture."""
    old, resolved, middle = (
        records[k] for k in ("failed_intent", "resolved_intent", "namespace_intent")
    )
    inventory = records.get("_inventory", binding["inventory"])
    capture, physical, inputs, e0 = (records[k] for k in ("capture", "physical", "inputs", "e0"))
    require(
        old["admitted"] is True
        and old["study_id"] == STUDY
        and old["source_revision"] == binding["failed_source_revision"],
        "failed intent identity",
    )
    require(
        binding["inventory"]["failed_intent"]["sha256"] == binding["failed_intent_sha256"],
        "failed intent byte binding",
    )
    require(
        capture["status"] == "PASS" and records["namespaces"]["status"] == "PASS",
        "reused subphases were not complete",
    )
    require(
        physical["status"] == records["failure"]["status"] == "INVALID_STOP",
        "failed outer stage must remain failed",
    )
    require(physical["counters"] == binding["inherited_counters"], "inherited cost differs")
    require(
        records["namespaces"]
        == middle["namespace_materialization_receipt"]
        == resolved["namespace_materialization_receipt"],
        "namespace receipt join",
    )
    require(
        records["namespaces"]["original_intent_semantic_sha256"] == digest(old),
        "namespace original intent join",
    )
    require(
        records["namespaces"]["seed_namespaces_sha256"]
        == digest(resolved["producer"]["seed_namespaces"]),
        "generated ID set changed",
    )
    for key in ("seed_namespaces", "seed_provenance", "serving_plan"):
        require(
            middle["producer"][key] == resolved["producer"][key],
            "generated namespace field changed",
        )
    require(inputs["producer_sha256"] == digest(resolved["producer"]), "saved producer identity")
    require(
        inputs["profile"] == e0["evaluation_profile"] == resolved["producer"]["profile"],
        "saved evaluation profile join",
    )
    require(
        inputs["e0"]["sha256"] == inventory["e0"]["sha256"]
        and inputs["e0"]["path"] == inventory["e0"]["path"],
        "saved E0 join",
    )
    require(
        inputs["config_sha256"] == inventory["config"]["sha256"]
        and inputs["config_path"] == inventory["config"]["path"],
        "saved config join",
    )
    snapshots = capture["checkpoint_snapshots"]
    require(len(snapshots) == 5 and e0["checkpoint_snapshots"] == snapshots, "five saved snapshots")
    expected_specs = {}
    prefix = Path(binding["source_output_root"]) / "capture"
    for row in snapshots:
        sha = row["sha256"]
        require(
            isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdef" for c in sha),
            "snapshot digest syntax",
        )
        path = str(prefix / (sha + ".pth"))
        require(row["snapshot_path"] == path, "old snapshot path must remain exact")
        expected_specs[sha] = ["checkpoint", path]
    require(len(expected_specs) == 5 and inputs["specs"] == expected_specs, "saved snapshot specs")
    roles = [
        resolved["producer"]["incumbent"],
        *resolved["producer"]["checkpoint_pool"],
        resolved["producer"]["candidate"],
    ]
    require(
        capture["source_agents"]
        == e0["source_agents"]
        == [{"kind": "checkpoint", "reference": row["path"]} for row in roles],
        "saved roster roles",
    )
    require(
        {row["source_path"]: row["sha256"] for row in snapshots}
        == {row["path"]: row["sha256"] for row in roles},
        "saved checkpoint role identities",
    )
    return inputs


def inputs_for_handoff(intent: dict, records: dict, copies: dict) -> tuple[dict, dict, dict]:
    binding = intent["saved_prefix"]
    original = validate_prefix(binding, records)
    old_producer = records["resolved_intent"]["producer"]
    old_template = records["failed_intent"]["producer"]
    require(set(intent["producer"]) == set(old_template), "producer template field inventory")
    producer = json_native(old_producer)
    for key in ("evaluator_source", "config"):
        producer[key] = json_native(intent["producer"][key])
    require(
        producer["config"]["sha256"] == old_producer["config"]["sha256"], "config bytes changed"
    )
    for key in intent["producer"]:
        if key not in {"evaluator_source", "config"}:
            require(
                intent["producer"][key] == old_template[key],
                "new plan changes the original readless producer template",
            )
    resolved = json_native(intent)
    resolved["producer"] = producer
    inputs = json_native(original)
    inputs["e0"] = {key: copies["e0"][key] for key in ("path", "sha256")}
    inputs["config_path"] = copies["config"]["path"]
    inputs["producer_sha256"] = digest(producer)
    inputs["serving_contract"]["source_closure_sha256"] = producer["evaluator_source"][
        "closure_sha256"
    ]
    rebindings = {
        "original_template_producer_sha256": digest(old_template),
        "new_template_producer_sha256": digest(intent["producer"]),
        "saved_generated_fields_inherited": ["seed_namespaces", "seed_provenance", "serving_plan"],
        "saved_checkpoint_pool_identities_inherited": True,
        "original_producer_sha256": digest(old_producer),
        "executable_producer_sha256": digest(producer),
        "original_evaluator_source": old_producer["evaluator_source"],
        "executable_evaluator_source": producer["evaluator_source"],
        "original_config_path": original["config_path"],
        "copied_config_path": inputs["config_path"],
        "original_e0": original["e0"],
        "inherited_e0_copy": inputs["e0"],
        "input_changed_fields": [
            "e0.path",
            "config_path",
            "producer_sha256",
            "serving_contract.source_closure_sha256",
        ],
    }
    return resolved, inputs, rebindings


def build_handoff(intent: dict, records: dict, copies: dict, out: Path) -> dict:
    resolved, inputs, rebindings = inputs_for_handoff(intent, records, copies)
    binding = intent["saved_prefix"]
    write_json(out / "inputs.json", inputs)
    write_json(out / "resolved-intent.json", resolved)
    handoff = {
        "schema_version": SCHEMA,
        "status": "PASS",
        "inherited_status": "INVALID_STOP",
        "prefix_metadata": copies,
        "rebindings": rebindings,
        "checkpoint_snapshots": records["capture"]["checkpoint_snapshots"],
        "inherited_counters": binding["inherited_counters"],
        "inherited_metadata_counters": binding.get("inherited_metadata_counters", {}),
        "inherited_guarded_seconds": binding.get("inherited_guarded_seconds", 0),
        "checkpoint_payload_reauthenticated": False,
        "old_capture_completion_created": False,
        "retry_authorized": False,
    }
    write_json(out / "handoff.json", handoff)
    return handoff


def consume_handoff(intent: dict, root: Path, intent_sha256: str) -> tuple[dict, dict, set[Path]]:
    """Consume only new, controller-authenticated handoff metadata, never the old prefix."""
    out = root / "handoff" / "output"

    def bounded(path: Path) -> bytes:
        require(not path.is_symlink() and path.resolve() == path, "new metadata path or symlink")
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            require(before.st_size <= 32 * 1024**2, "new handoff metadata size")
            payload = stream.read(32 * 1024**2)
            after = os.fstat(stream.fileno())
        require(
            (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            and len(payload) == before.st_size,
            "new metadata changed during read",
        )
        return payload

    for key, name in (
        ("inputs_path", "inputs.json"),
        ("resolved_intent_path", "resolved-intent.json"),
    ):
        require(Path(intent["qualification"][key]) == out / name, "fixed handoff consumer path")
    complete = json.loads(bounded(root / "handoff" / "completed.json"))
    require(
        complete["intent_sha256"] == intent_sha256 and complete["stage_id"] == "handoff",
        "new handoff completion identity",
    )
    payload = bounded(out / "report.json")
    authenticate_bytes(payload, complete["report_sha256"])
    report = json.loads(payload)
    require(report["status"] == "PASS" and report["stage_id"] == "handoff", "new handoff failed")
    manifest = {str(out / a["path"]): a["sha256"] for a in report["artifacts"]}
    require(manifest == complete["artifacts"], "handoff manifest differs")

    def read(name: str) -> dict:
        path = out / name
        payload = bounded(path)
        authenticate_bytes(payload, manifest[str(path)])
        return json.loads(payload)

    handoff, inputs, resolved = (
        read(name) for name in ("handoff.json", "inputs.json", "resolved-intent.json")
    )
    require(
        handoff["status"] == "PASS" and handoff["inherited_status"] == "INVALID_STOP",
        "saved failure status changed",
    )
    expected = {
        row["sha256"]: ["checkpoint", row["snapshot_path"]]
        for row in handoff["checkpoint_snapshots"]
    }
    require(len(expected) == 5 and inputs["specs"] == expected, "handoff snapshot set")
    prefix = Path(intent["saved_prefix"]["source_output_root"]) / "capture"
    for sha, (_, path) in expected.items():
        require(path == str(prefix / (sha + ".pth")), "old checkpoint path changed")
    return resolved, inputs, {Path(row[1]) for row in expected.values()}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("intent", "root", "out", "heartbeat"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stage-id", required=True)
    args = parser.parse_args()
    intent = json.loads(args.intent.read_bytes())
    require(
        intent["admitted"] is True and intent["study_id"] == STUDY and args.stage_id == "handoff",
        "new handoff admission required",
    )
    out, root = args.out.resolve(), args.root.resolve()
    require(
        root == Path(intent["output_root"]).resolve() and out == root / "handoff/output",
        "output boundary",
    )
    stage = next(s for s in intent["stages"] if s["id"] == "handoff")
    ledger = PhysicalLedger(out, stage["counter_caps"], allowed_checkpoints=[])
    stop = threading.Event()

    def beat() -> None:
        while not stop.is_set():
            temporary = args.heartbeat.with_suffix(".tmp")
            temporary.write_text(json.dumps({"stage_id": "handoff", "time": time.time()}))
            temporary.replace(args.heartbeat)
            stop.wait(5)

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    metadata_counts = {
        "metadata_open_attempts": 0,
        "metadata_read_calls": 0,
        "metadata_bytes": 0,
        "metadata_copy_writes": 0,
    }
    try:
        fixtures = run_cases(out, ledger)
        records, copies, metadata_counts = load_prefix(intent["saved_prefix"], out, metadata_counts)
        handoff = build_handoff(intent, records, copies, out)
        stop.set()
        thread.join(timeout=6)
        require(not thread.is_alive(), "heartbeat not stopped")
        physical = ledger.finish("PASS")
        artifacts = [
            {
                "path": str(path.relative_to(out)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in sorted(out.rglob("*"))
            if path.is_file() and path.resolve() != args.heartbeat.resolve()
        ]
        write_json(
            out / "report.json",
            {
                "schema_version": 1,
                "study_id": STUDY,
                "stage_id": "handoff",
                "status": "PASS",
                "counters": physical["counters"],
                "inherited_counters": handoff["inherited_counters"],
                "inherited_status": "INVALID_STOP",
                "inherited_metadata_counters": handoff["inherited_metadata_counters"],
                "inherited_guarded_seconds": handoff["inherited_guarded_seconds"],
                "costs": separate_costs(handoff["inherited_counters"], physical["counters"]),
                "metadata_counters": metadata_counts,
                "synthetic_case_count": fixtures["case_count"],
                "evidence": {
                    "handoff": "handoff.json",
                    "fixtures": "handoff-fixtures.json",
                    "physical_report": "physical-report.json",
                    "physical_events": "physical-events.jsonl",
                },
                "artifacts": artifacts,
            },
        )
    except BaseException as exc:
        if not ledger._closed:
            ledger.finish("INVALID_STOP", repr(exc))
        write_json(
            out / "failure.json",
            {
                "status": "INVALID_STOP",
                "error": repr(exc),
                "metadata_counters": metadata_counts,
                "retry_authorized": False,
            },
        )
        raise
    finally:
        stop.set()
        thread.join(timeout=6)


if __name__ == "__main__":
    main()
