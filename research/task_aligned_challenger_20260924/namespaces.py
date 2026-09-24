"""Bounded, separately admitted metadata materialization; no import-time IO.

Only four named JSON records are opened. Historical IDs remain uint64. Executable
IDs are fixed uint32 SHA prefixes, without collision repair or scientific reuse.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "task-aligned-challenger-namespaces/v1"
DOMAIN = "task-aligned-challenger-20260924/original6102/v1"
COUNTS = {"development": 16, "shakedown": 4, "pilot": 16, "final": 120, "serving": 50}
TOTAL_BYTES = 6_339_153
TOTAL_CEILING = 11 * 1024 * 1024
BASE = "/Users/josenunez/Projects/ml/snake-dqn-artifacts/ongoing-research-20260913/"
ORIGINAL = BASE + "task-aligned-cz-integration-20260924/admission-v2/"
_BINDINGS = {
    "completed_evaluation": {
        "path": ORIGINAL + "run/eval_parent_2026096102/output/evaluation-spec.json",
        "sha256": "ef9eed61a9cd42b508e98bc9459461c008362e37b12d99013da6fcde54bbeb4a",
        "size_bytes": 642843,
    },
    "preview": {
        "path": BASE + "task-aligned-first-lineage-preview-20260924/intent.json",
        "sha256": "a485165ae97658be860f06fab2f1d39d49b217872ba046fc672d63b2e8b73d0a",
        "size_bytes": 33461,
    },
    "training_intent": {
        "path": ORIGINAL + "intent.json",
        "sha256": "9ea0f3b4e7fd449bde4cd95ba91827a6b1b3897770a86ba2db58c72939955099",
        "size_bytes": 41127,
    },
    "cz_report": {
        "path": BASE
        + "solo-food-pqn-enemy-access/training/enemy_visible-seed2026096102/report.json",
        "sha256": "df20feb71c8a31903bfcdbb69b45379d292d3befbd13ba3930544da70a88b244",
        "size_bytes": 5621722,
    },
}


def _digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def namespace_spec() -> dict[str, Any]:
    """Return the complete pre-admission recipe and bindings without reading files."""
    from src.evaluation.seed_provenance import SOURCE_FIELDS

    return {
        "schema_version": SCHEMA,
        "algorithm": "sha256-utf8-prefix4-big-uint32/v1",
        "input_template": DOMAIN + "|{namespace}|{index}",
        "index_origin": 0,
        "namespace_counts": dict(COUNTS),
        "collision_policy": "stop-no-repair",
        "metadata_sources": {
            role: {
                **row,
                "fields": list(SOURCE_FIELDS[role]),
                "byte_ceiling": (8 if role == "cz_report" else 1) * 1024 * 1024,
            }
            for role, row in _BINDINGS.items()
        },
        "metadata_file_reads": 4,
        "expected_metadata_bytes": TOTAL_BYTES,
        "metadata_bytes_ceiling": TOTAL_CEILING,
        "all_history_novelty": False,
        "geometry_novelty": False,
    }


def _write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
        info.st_mode,
    )


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate metadata JSON key")
        result[key] = value
    return result


def _nonfinite(value: str) -> None:
    raise ValueError("nonfinite metadata JSON constant: " + value)


def materialize_namespaces(
    intent: Mapping[str, Any], out: Path, ledger: Any = None
) -> dict[str, Any]:
    """Read the four frozen records once and return an immutable derived intent.

    The caller authenticates the original intent's byte hash before this call.
    metadata-file-reads counts attempted file reads (four on success); read_calls
    separately counts the single bounded read syscall per authenticated file.
    Failure preserves a durable event prefix and actual counters, without retry.
    """
    from src.evaluation.seed_provenance import (
        COVERAGE,
        DERIVATIONS,
        RUN_SEEDS,
        SCHEMA_VERSION,
        SOURCE_CHECKPOINT_SHA256,
        validate_seed_provenance,
    )

    spec = namespace_spec()
    if intent.get("admitted") is not True or intent.get("namespace_materialization") != spec:
        raise ValueError("namespace recipe and exact metadata bindings require frozen admission")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    counters = {
        "metadata_file_reads": 0,
        "metadata_read_calls": 0,
        "metadata_bytes": 0,
        "metadata_hash_passes": 0,
        "checkpoint_loads": 0,
        "model_forwards": 0,
        "optimizer_updates": 0,
    }
    events_path = out / "events.jsonl"
    with events_path.open("x", encoding="utf-8") as events:

        def event(value: Mapping[str, Any]) -> None:
            events.write(json.dumps(dict(value), sort_keys=True, allow_nan=False) + "\n")
            events.flush()
            os.fsync(events.fileno())

        try:
            with ledger.phase("namespace-metadata") if ledger is not None else nullcontext():
                records = {}
                observations = {}
                for role, binding in spec["metadata_sources"].items():
                    counters["metadata_file_reads"] += 1
                    event(
                        {"event": "before-metadata-open", "role": role, "counters": dict(counters)}
                    )
                    fd = os.open(binding["path"], os.O_RDONLY | os.O_NOFOLLOW)
                    try:
                        before = os.fstat(fd)
                        if (
                            not stat.S_ISREG(before.st_mode)
                            or before.st_size != binding["size_bytes"]
                            or before.st_size > binding["byte_ceiling"]
                            or counters["metadata_bytes"] + before.st_size > TOTAL_CEILING
                        ):
                            raise ValueError("metadata file size/type exceeds its fixed binding")
                        counters["metadata_read_calls"] += 1
                        event(
                            {
                                "event": "before-metadata-read",
                                "role": role,
                                "counters": dict(counters),
                            }
                        )
                        payload = os.read(fd, before.st_size)
                        counters["metadata_bytes"] += len(payload)
                        after = os.fstat(fd)
                        current = os.stat(binding["path"], follow_symlinks=False)
                        if (
                            len(payload) != before.st_size
                            or _identity(before) != _identity(after)
                            or _identity(before) != _identity(current)
                        ):
                            raise ValueError("metadata changed or produced a short read")
                    finally:
                        os.close(fd)
                    counters["metadata_hash_passes"] += 1
                    digest = hashlib.sha256(payload).hexdigest()
                    if digest != binding["sha256"]:
                        raise ValueError("metadata bytes differ from the frozen role binding")
                    record = json.loads(
                        payload, object_pairs_hook=_object, parse_constant=_nonfinite
                    )
                    if not isinstance(record, dict):
                        raise ValueError("metadata root must be an object")
                    records[role] = record
                    observations[role] = {
                        "path": binding["path"],
                        "sha256": digest,
                        "size_bytes": len(payload),
                        "identity": list(_identity(before)),
                    }
                    event(
                        {
                            "event": "metadata-authenticated",
                            "role": role,
                            "counters": dict(counters),
                        }
                    )
                if counters["metadata_bytes"] != TOTAL_BYTES:
                    raise ValueError("metadata byte inventory differs from the frozen plan")
                completed, preview = records["completed_evaluation"], records["preview"]
                training = list(completed["training_world_seeds"])
                selection = []
                for profile in ("solo", "food_pressure", "mixed"):
                    selection.extend(completed["world_seeds"][profile])
                for profile in ("solo", "mixed"):
                    selection.extend(preview["profiles"][profile]["world_seeds"])
                namespaces = {"training": training}
                for name, count in COUNTS.items():
                    namespaces[name] = [
                        int.from_bytes(
                            hashlib.sha256(f"{DOMAIN}|{name}|{index}".encode("utf-8")).digest()[:4],
                            "big",
                        )
                        for index in range(count)
                    ]
                descriptor = {
                    "schema_version": SCHEMA_VERSION,
                    "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
                    "serving_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
                    "metadata_sources": {
                        role: {key: binding[key] for key in ("path", "sha256", "fields")}
                        for role, binding in spec["metadata_sources"].items()
                    },
                    "run_seeds": deepcopy(RUN_SEEDS),
                    "selection_world_ids": selection,
                    "coverage": deepcopy(COVERAGE),
                    "derivations": deepcopy(DERIVATIONS),
                }
                callback_roles = []

                def cached_read(path: str, expected: str) -> Mapping[str, Any]:
                    matches = [
                        role
                        for role, binding in spec["metadata_sources"].items()
                        if binding["path"] == path and binding["sha256"] == expected
                    ]
                    if len(matches) != 1 or matches[0] in callback_roles:
                        raise ValueError("validator requested unexpected/repeated cached metadata")
                    role = matches[0]
                    callback_roles.append(role)
                    return records[role]

                validation = validate_seed_provenance(
                    descriptor,
                    seed_namespaces=namespaces,
                    source_checkpoint_sha256=SOURCE_CHECKPOINT_SHA256,
                    serving_checkpoint_sha256=SOURCE_CHECKPOINT_SHA256,
                    read_metadata=cached_read,
                )
                if len(callback_roles) != 4:
                    raise ValueError("provenance validator did not consume all four cached records")
                plan = [
                    {
                        "episode_id": f"serving-{index:02d}",
                        "serving_seed": seed,
                        "mode": "watch" if index == 0 else "play",
                    }
                    for index, seed in enumerate(namespaces["serving"])
                ]
                result = deepcopy(dict(intent))
                producer = result["producer"]
                for key, value in (
                    ("seed_namespaces", namespaces),
                    ("seed_provenance", descriptor),
                    ("serving_plan", plan),
                ):
                    if producer.get(key) is not None and producer[key] != value:
                        raise ValueError(
                            "namespace materialization would overwrite a conflicting declaration"
                        )
                    producer[key] = value
                receipt = {
                    "schema_version": SCHEMA,
                    "status": "PASS",
                    "original_intent_semantic_sha256": _digest(intent),
                    "original_producer_sha256": _digest(intent["producer"]),
                    "namespace_spec_sha256": _digest(spec),
                    "metadata_sources": observations,
                    "counters": dict(counters),
                    "validation": validation,
                    "seed_namespaces_sha256": _digest(namespaces),
                    "resolved_producer_sha256": _digest(producer),
                    "metadata_bytes_ceiling": TOTAL_CEILING,
                }
                result["namespace_materialization_receipt"] = receipt
                _write(out / "resolved-namespaces-intent.json", result)
                _write(out / "namespace-materialization.json", receipt)
                return result
        except Exception as exc:
            event(
                {
                    "event": "failed",
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                    "counters": dict(counters),
                }
            )
            _write(
                out / "failure.json",
                {
                    "schema_version": SCHEMA,
                    "status": "FAIL",
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                    "counters": dict(counters),
                    "retry_authorized": False,
                },
            )
            raise
