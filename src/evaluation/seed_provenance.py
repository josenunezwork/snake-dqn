"""Bounded provenance for the original 6102 strict challenge; no filesystem IO.

The caller authenticates each named JSON file, enforcing METADATA_BYTE_CAPS
by named role before parsing, through read_metadata(path, expected_sha256). Only four metadata
records are read, once each. No checkpoint, gameplay or historical ledger is
opened by this module. Run seeds never stand in for world IDs.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from pathlib import PurePosixPath
from typing import Any

SCHEMA_VERSION = "task-aligned-recorded-world-provenance/v1"
SOURCE_SHA256 = "8d67915ef1ea5dbb0804ffd8bf9874dedb27c95878bacdd5b5e5ae77682aa46f"
SOURCE_CHECKPOINT_SHA256 = SOURCE_SHA256
METADATA_BYTE_CAPS = {
    "completed_evaluation": 1024 * 1024,
    "preview": 1024 * 1024,
    "training_intent": 1024 * 1024,
    "cz_report": 8 * 1024 * 1024,
}
MAX_METADATA_BYTES = max(METADATA_BYTE_CAPS.values())
MAX_TOTAL_METADATA_BYTES = sum(METADATA_BYTE_CAPS.values())
MAX_METADATA_READS = 4
TRAINING_WORLD_COUNT = 25087
MAX_EXECUTABLE_SEEDS = 4096
EXECUTABLE_NAMESPACES = ("development", "shakedown", "pilot", "final", "serving")
SOURCE_FIELDS = {
    "completed_evaluation": [
        "study_id",
        "lineages",
        "training_world_seeds",
        "world_seeds.solo",
        "world_seeds.food_pressure",
        "world_seeds.mixed",
    ],
    "preview": ["study_id", "profiles.solo.world_seeds", "profiles.mixed.world_seeds"],
    "training_intent": [
        "study_id",
        "runtime_seeds.2026096102",
        "parents.2026096102.report_path",
        "parents.2026096102.report_sha256",
    ],
    "cz_report": ["schema", "seed", "config.seed", "config.sgd_seed", "provenance.seed"],
}
COVERAGE = {
    "training": "completed-three-lineage-task-aligned-union",
    "ancestry": "incomplete",
    "all_history_novelty": False,
    "geometry_novelty": False,
}
DERIVATIONS = {
    "task_aligned_world": (
        "sha256-utf8-task-aligned/v1/{collection_root}/"
        "{profile}/world/{env}/{episode}-prefix8-big"
    ),
    "task_aligned_optimizer": "sha256-utf8-task-aligned/v1/{collection_root}/optimizer-prefix8-big",
    "cz_world": "core-derive_seed-u64be-nul-pqn/world/env/{env}/episode/{episode}-prefix8-big",
    "cz_optimizer": "numpy-default_rng-explicit-config.sgd_seed",
}
RUN_SEEDS = [
    {
        "kind": "collection_root",
        "value": 2026092402,
        "source": "training_intent",
        "field": "runtime_seeds.2026096102",
    },
    {"kind": "trainer_run", "value": 2026096102, "source": "cz_report", "field": "config.seed"},
    {"kind": "optimizer", "value": 2027096102, "source": "cz_report", "field": "config.sgd_seed"},
]
_SHA = re.compile(r"[0-9a-f]{64}")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError("seed provenance: " + message)


def _object(value: Any, fields: set[str], label: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping) and set(value) == fields, label + " fields")
    return value


def _sha(value: Any, label: str) -> str:
    _require(isinstance(value, str) and _SHA.fullmatch(value) is not None, label + " digest")
    return value


def _ids(value: Any, bits: int, limit: int, label: str) -> list[int]:
    _require(isinstance(value, list) and 0 < len(value) <= limit, label + " inventory")
    _require(all(type(seed) is int and 0 <= seed < 2**bits for seed in value), label + " width")
    _require(len(set(value)) == len(value), label + " duplicates")
    return list(value)


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _path(value: Any) -> str:
    _require(isinstance(value, str) and 0 < len(value) <= 4096, "metadata path length")
    path = PurePosixPath(value)
    _require(
        path.is_absolute() and ".." not in path.parts and "\x00" not in value,
        "metadata path boundary",
    )
    _require(path.suffix == ".json", "metadata must be JSON, never a model payload")
    return value


def _lookup(value: Mapping[str, Any], field: str) -> Any:
    current: Any = value
    for part in field.split("."):
        _require(isinstance(current, Mapping) and part in current, "missing field " + field)
        current = current[part]
    return current


def validate_seed_provenance(
    value: Any,
    *,
    seed_namespaces: Mapping[str, Any],
    source_checkpoint_sha256: str,
    serving_checkpoint_sha256: str,
    read_metadata: Callable[[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    """Authenticate the fixed source's declared exclusions, without narrowing IDs.

    The reader must hash exact bytes against its second argument, reject files
    larger than the named role's METADATA_BYTE_CAPS limit before parsing, and
    reject malformed/nonfinite JSON. Its implementation belongs to the strict artifact consumer. Returned
    JSON-compatible data is detached; it records known coverage, not all ancestry.
    """
    raw = _object(
        value,
        {
            "schema_version",
            "source_checkpoint_sha256",
            "serving_checkpoint_sha256",
            "metadata_sources",
            "run_seeds",
            "selection_world_ids",
            "coverage",
            "derivations",
        },
        "descriptor",
    )
    _require(raw["schema_version"] == SCHEMA_VERSION, "schema version")
    _require(
        _sha(source_checkpoint_sha256, "source") == SOURCE_SHA256
        and raw["source_checkpoint_sha256"] == SOURCE_SHA256,
        "fixed original6102 source",
    )
    _require(
        raw["serving_checkpoint_sha256"] == _sha(serving_checkpoint_sha256, "serving"),
        "E0 candidate binding",
    )
    _require(
        serving_checkpoint_sha256 == SOURCE_SHA256,
        "this version accepts only the unchanged original6102 serving bytes",
    )
    _require(raw["derivations"] == DERIVATIONS, "unsupported RNG derivation")
    _require(
        raw["coverage"] == COVERAGE
        and raw["coverage"]["all_history_novelty"] is False
        and raw["coverage"]["geometry_novelty"] is False,
        "explicit limited coverage required",
    )
    _require(raw["run_seeds"] == RUN_SEEDS, "typed run/optimizer roots differ")
    # Equality alone accepts bools as ints; explicitly preserve seed value types.
    _require(all(type(row.get("value")) is int for row in raw["run_seeds"]), "run seed type")
    _object(seed_namespaces, {"training", *EXECUTABLE_NAMESPACES}, "namespaces")
    training = _ids(seed_namespaces["training"], 64, TRAINING_WORLD_COUNT, "training")
    _require(len(training) == TRAINING_WORLD_COUNT, "fixed recorded training inventory")
    selection = _ids(raw["selection_world_ids"], 64, 160, "selection")
    _require(len(selection) == 160, "fixed previous selection inventory")
    executable: dict[str, list[int]] = {}
    seen: set[int] = set()
    exclusions = set(training) | set(selection)
    for name in EXECUTABLE_NAMESPACES:
        seeds = _ids(seed_namespaces[name], 32, MAX_EXECUTABLE_SEEDS, name)
        _require(not seen.intersection(seeds), "executable namespace overlap")
        _require(not exclusions.intersection(seeds), "historical world overlap")
        seen.update(seeds)
        executable[name] = seeds
    _require(len(executable["pilot"]) >= 2, "pilot minimum")
    _require(len(executable["serving"]) == 50, "serving requires50")
    sources = _object(raw["metadata_sources"], set(SOURCE_FIELDS), "metadata sources")
    descriptors: dict[str, dict[str, Any]] = {}
    paths: set[str] = set()
    for name, fields in SOURCE_FIELDS.items():
        entry = _object(sources[name], {"path", "sha256", "fields"}, name)
        path = _path(entry["path"])
        _require(path not in paths, "duplicate metadata path")
        paths.add(path)
        _require(entry["fields"] == fields, "metadata field inventory differs: " + name)
        descriptors[name] = {
            "path": path,
            "sha256": _sha(entry["sha256"], name),
            "fields": list(fields),
        }
    # Preflight all declarations before the first callback. Do not dynamically
    # discover sources or let metadata redirect the reader to another path.
    records = {}
    for name, entry in descriptors.items():
        record = read_metadata(entry["path"], entry["sha256"])
        _require(isinstance(record, Mapping), "metadata JSON object required")
        records[name] = record
        for field in SOURCE_FIELDS[name]:
            _lookup(record, field)
    completed, preview = records["completed_evaluation"], records["preview"]
    intent, cz = records["training_intent"], records["cz_report"]
    _require(
        completed["study_id"] == intent["study_id"] == "task-aligned-20260924",
        "completed campaign identity",
    )
    _require(
        completed["lineages"] == [2026096101, 2026096102, 2026096103]
        and all(type(seed) is int for seed in completed["lineages"]),
        "campaign lineages",
    )
    actual_training = _ids(
        completed["training_world_seeds"], 64, TRAINING_WORLD_COUNT, "recorded training"
    )
    _require(
        set(actual_training) == set(training), "training IDs differ from authenticated metadata"
    )
    worlds = _object(
        completed["world_seeds"], {"solo", "food_pressure", "mixed"}, "old held worlds"
    )
    previous_ids: list[int] = []
    for profile in ("solo", "food_pressure", "mixed"):
        ids = _ids(worlds[profile], 64, 32, "old held " + profile)
        _require(len(ids) == 32, "old held count")
        previous_ids.extend(ids)
    _require(
        preview["study_id"] == "task-aligned-first-lineage-preview-20260924", "preview identity"
    )
    profiles = _object(preview["profiles"], {"solo", "mixed"}, "preview profiles")
    for profile in ("solo", "mixed"):
        ids = _ids(_lookup(profiles[profile], "world_seeds"), 64, 32, "preview " + profile)
        _require(len(ids) == 32, "preview held count")
        previous_ids.extend(ids)
    _require(
        len(set(previous_ids)) == 160 and set(previous_ids) == set(selection),
        "selection IDs differ from authenticated metadata",
    )
    _require(not set(actual_training).intersection(previous_ids), "old training/held overlap")
    _require(
        cz["schema"] == "cz-pqn-enemy-access-training/v1"
        and type(cz["seed"]) is int
        and cz["seed"] == 2026096102
        and _lookup(cz, "provenance.seed") == 2026096102,
        "CZ lineage identity",
    )
    parent = _lookup(intent, "parents.2026096102")
    _require(
        _lookup(parent, "report_path") == descriptors["cz_report"]["path"]
        and _lookup(parent, "report_sha256") == descriptors["cz_report"]["sha256"],
        "CZ report differs from bound campaign parent",
    )
    for row in RUN_SEEDS:
        actual = _lookup(records[row["source"]], row["field"])
        _require(type(actual) is int and actual == row["value"], "recorded seed role differs")
    return {
        "schema_version": SCHEMA_VERSION,
        "source_checkpoint_sha256": SOURCE_SHA256,
        "serving_checkpoint_sha256": serving_checkpoint_sha256,
        "metadata_sources": descriptors,
        "run_seeds": [dict(row) for row in RUN_SEEDS],
        "training_world_count": len(training),
        "training_world_ids_sha256": _digest(sorted(training)),
        "selection_world_count": len(selection),
        "selection_world_ids_sha256": _digest(sorted(selection)),
        "executable_seed_counts": {name: len(seeds) for name, seeds in executable.items()},
        "coverage": dict(COVERAGE),
        "derivations": dict(DERIVATIONS),
        "metadata_reads": MAX_METADATA_READS,
        "metadata_bytes_ceiling": MAX_TOTAL_METADATA_BYTES,
        "metadata_role_byte_ceilings": dict(METADATA_BYTE_CAPS),
    }
