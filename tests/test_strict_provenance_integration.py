"""Source-written prospective v3 integration checks; no models or old artifacts.

The seed-provenance module has its own semantic fixtures. These checks cover the
strict caller's version dispatch, bounded authenticated reader and gate ordering.
"""

from __future__ import annotations

import hashlib
import io
import stat
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.evaluation import seed_provenance as provenance
from src.evaluation import strict_promotion as strict


def namespaces() -> dict:
    return {
        "training": list(range(2**63, 2**63 + provenance.TRAINING_WORLD_COUNT)),
        "development": [1],
        "shakedown": [2],
        "pilot": [3, 4],
        "final": list(range(10, 50)),
        "serving": list(range(100, 150)),
    }


def test_v3_uint64_history_does_not_relax_executable_seed_types() -> None:
    seeds = namespaces()
    strict._seed_namespaces(seeds, historical_training_uint64=True)
    with pytest.raises(strict.StrictPromotionArtifactError, match="32-bit"):
        strict._seed_namespaces(seeds)
    seeds["pilot"] = [2**32, 4]
    with pytest.raises(strict.StrictPromotionArtifactError, match="32-bit"):
        strict._seed_namespaces(seeds, historical_training_uint64=True)


@pytest.mark.parametrize("bad", [True, -1, 2**64, 3.5])
def test_v3_training_history_rejects_non_uint64(bad) -> None:
    seeds = namespaces()
    seeds["training"][0] = bad
    with pytest.raises(strict.StrictPromotionArtifactError, match="uint64"):
        strict._seed_namespaces(seeds, historical_training_uint64=True)


def test_v3_exact_id_overlap_is_still_rejected() -> None:
    seeds = namespaces()
    seeds["training"][0] = 1
    with pytest.raises(strict.StrictPromotionArtifactError, match="unique and disjoint"):
        strict._seed_namespaces(seeds, historical_training_uint64=True)


def test_v2_never_invokes_new_metadata_validator(monkeypatch) -> None:
    def forbidden(*args, **kwargs):
        pytest.fail("v2 touched v3 provenance")

    monkeypatch.setattr(provenance, "validate_seed_provenance", forbidden)
    assert (
        strict._seed_provenance_for_request({"schema_version": strict.STRICT_REQUEST_VERSION})
        is None
    )
    assert strict._receipt_provenance_fields(strict.STRICT_REQUEST_VERSION, None) == {
        "schema_version": strict.STRICT_FINAL_RECEIPT_VERSION,
    }


@pytest.mark.parametrize("namespace", ["training", "final"])
def test_v3_count_bounds_precede_roster_or_checkpoint_work(namespace: str) -> None:
    seeds = namespaces()
    seeds[namespace] = (
        seeds[namespace][:-1]
        if namespace == "training"
        else list(range(500, 500 + provenance.MAX_EXECUTABLE_SEEDS + 1))
    )
    with pytest.raises(strict.StrictPromotionArtifactError, match="count"):
        strict._seed_namespaces(seeds, historical_training_uint64=True)


def test_receipt_v3_preserves_coverage_and_cannot_downgrade() -> None:
    summary = {
        "coverage": {
            "ancestry": "incomplete",
            "all_history_novelty": False,
            "geometry_novelty": False,
        }
    }
    fields = strict._receipt_provenance_fields(strict.STRICT_REQUEST_V3_VERSION, summary)
    assert fields == {
        "schema_version": strict.STRICT_FINAL_RECEIPT_V3_VERSION,
        "seed_provenance": summary,
    }
    for version, value in (
        (strict.STRICT_REQUEST_VERSION, summary),
        (strict.STRICT_REQUEST_V3_VERSION, None),
    ):
        with pytest.raises(strict.StrictPromotionArtifactError, match="version mismatch"):
            strict._receipt_provenance_fields(version, value)


def test_authenticated_callback_reads_four_new_json_objects(monkeypatch, tmp_path: Path) -> None:
    paths = []
    for index in range(4):
        path = tmp_path / f"metadata-{index}.json"
        payload = json.dumps({"synthetic": index}).encode()
        path.write_bytes(payload)
        paths.append((str(path), hashlib.sha256(payload).hexdigest()))
    request = {
        "schema_version": strict.STRICT_REQUEST_V3_VERSION,
        "seed_provenance": {
            "metadata_sources": {
                role: {"path": path, "sha256": digest}
                for role, (path, digest) in zip(provenance.METADATA_BYTE_CAPS, paths)
            }
        },
        "seed_namespaces": namespaces(),
        "candidate": {"sha256": provenance.SOURCE_SHA256},
    }
    observed = []
    actual_open = strict._open_json
    limits = []

    def capture_open(path, label, **kwargs):
        limits.append(kwargs["max_bytes"])
        return actual_open(path, label, **kwargs)

    monkeypatch.setattr(strict, "_open_json", capture_open)

    def validator(value, **kwargs):
        assert kwargs["source_checkpoint_sha256"] == provenance.SOURCE_SHA256
        assert kwargs["serving_checkpoint_sha256"] == provenance.SOURCE_SHA256
        for path, digest in paths:
            observed.append(kwargs["read_metadata"](path, digest))
        return {"schema_version": provenance.SCHEMA_VERSION, "synthetic": True}

    monkeypatch.setattr(provenance, "validate_seed_provenance", validator)
    assert strict._seed_provenance_for_request(request)["synthetic"] is True
    assert observed == [{"synthetic": index} for index in range(4)]
    assert limits == list(provenance.METADATA_BYTE_CAPS.values())
    # Same requested identity, changed bytes: no successful summary can be sealed.
    Path(paths[0][0]).write_text('{"synthetic":"changed"}')
    with pytest.raises(strict.StrictPromotionArtifactError, match="bytes changed"):
        strict._seed_provenance_for_request(request)


def test_metadata_ceiling_precedes_json_parsing(tmp_path: Path) -> None:
    path = tmp_path / "oversized.json"
    # A small bound exercises the same bounded-reader branch without allocating4MiB.
    path.write_bytes(b"x" * 33)
    with pytest.raises(strict.StrictPromotionArtifactError, match="byte ceiling"):
        strict._open_json(path, "synthetic metadata", max_bytes=32)


def test_bound_inputs_checks_provenance_before_any_pilot_or_serving(monkeypatch) -> None:
    digest = "a" * 64
    request = {
        "artifact_bindings": dict.fromkeys(("e0", "pilot", "calibration", "serving"), digest)
    }
    opened = strict._OpenedJSON(request, digest, "synthetic.json")
    calls = []
    monkeypatch.setattr(strict, "_request", lambda value: (request, "synthetic-profile"))
    monkeypatch.setattr(strict, "_validate_e0", lambda *args: "synthetic.pth")
    monkeypatch.setattr(
        strict, "_candidate_checkpoint_contracts", lambda *args: calls.append("candidate")
    )

    def reject(_request):
        calls.append("provenance")
        raise strict.StrictPromotionArtifactError("synthetic provenance stop")

    monkeypatch.setattr(strict, "_seed_provenance_for_request", reject)
    for name in ("_pilot", "_calibration", "_serving"):
        monkeypatch.setattr(strict, name, lambda *args: pytest.fail("ran after provenance failure"))
    with pytest.raises(strict.StrictPromotionArtifactError, match="provenance stop"):
        strict._validate_bound_inputs(opened, opened, opened, opened, opened)
    assert calls == ["candidate", "provenance"]


def test_v3_freeze_build_and_validate_with_real_provenance_reader(
    monkeypatch, tmp_path: Path
) -> None:
    """Exercise public version plumbing, not full E0/serving/scientific qualification.

    Real: request v3 schema/seed dispatch, four metadata sources and their hashes,
    provenance validation, request/raw byte tokens, final receipt generation and
    archived equality. Stubbed: source closure, physical profile/roster, E0/model,
    serving, pilot/calibration, raw scientific records and statistical result.
    The stubbed scientific result is negative, so no synthetic authority is granted.

    Prospective bounds: eleven new compact JSON files, aggregate <=1MiB; exactly
    32 JSON opens (12 provenance,20 pipeline); zero checkpoint/model/world calls.
    """
    sizes = []
    digests = {}

    def publish(name: str, value: dict) -> Path:
        path = tmp_path / f"{name}.json"
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        assert sum(sizes) + len(payload) <= 1024**2
        with path.open("xb") as stream:
            stream.write(payload)
        sizes.append(len(payload))
        digests[str(path)] = hashlib.sha256(payload).hexdigest()
        return path

    training = list(range(2**32, 2**32 + provenance.TRAINING_WORLD_COUNT))
    selection = list(range(2**32 + 100000, 2**32 + 100160))
    completed = {
        "study_id": "task-aligned-20260924",
        "lineages": [2026096101, 2026096102, 2026096103],
        "training_world_seeds": training,
        "world_seeds": {
            p: selection[i * 32 : (i + 1) * 32]
            for i, p in enumerate(("solo", "food_pressure", "mixed"))
        },
    }
    cz_path = publish(
        "cz_report",
        {
            "schema": "cz-pqn-enemy-access-training/v1",
            "seed": 2026096102,
            "config": {"seed": 2026096102, "sgd_seed": 2027096102},
            "provenance": {"seed": 2026096102},
        },
    )
    metadata_paths = {
        "cz_report": cz_path,
        "completed_evaluation": publish("completed_evaluation", completed),
        "preview": publish(
            "preview",
            {
                "study_id": "task-aligned-first-lineage-preview-20260924",
                "profiles": {
                    p: {"world_seeds": selection[96 + i * 32 : 128 + i * 32]}
                    for i, p in enumerate(("solo", "mixed"))
                },
            },
        ),
        "training_intent": publish(
            "training_intent",
            {
                "study_id": "task-aligned-20260924",
                "runtime_seeds": {"2026096102": 2026092402},
                "parents": {
                    "2026096102": {
                        "report_path": str(cz_path),
                        "report_sha256": digests[str(cz_path)],
                    }
                },
            },
        ),
    }
    seeds = namespaces()
    seeds["training"] = training
    evidence = {
        name: publish(name, {"synthetic_only": name})
        for name in ("e0", "pilot", "calibration", "serving")
    }
    request = {
        "schema_version": strict.STRICT_REQUEST_V3_VERSION,
        "engine": "live",
        "candidate": {"kind": "checkpoint", "sha256": provenance.SOURCE_SHA256},
        "incumbent": {"kind": "checkpoint", "sha256": "a" * 64},
        "checkpoint_pool": [{"kind": "checkpoint", "sha256": "a" * 64}],
        "scripted_anchors": [
            strict.scripted_agent("greedy_food"),
            strict.scripted_agent("random_safe"),
        ],
        "evaluator_source": {"source_manifest": {"src/evaluation/seed_provenance.py": "b" * 64}},
        "profile": {"synthetic_only": True},
        "seed_namespaces": seeds,
        "artifact_bindings": {name: digests[str(path)] for name, path in evidence.items()},
        "calibration": {
            "absolute_delta_ni": 1.0,
            "mde_by_mix": dict.fromkeys(strict.STRICT_MIXES, 1.0),
            "behavioral_bands": [],
        },
        "serving_contract": {},
        "roster_design": {},
        "materialized_rosters": [],
        "seed_provenance": {
            "schema_version": provenance.SCHEMA_VERSION,
            "source_checkpoint_sha256": provenance.SOURCE_SHA256,
            "serving_checkpoint_sha256": provenance.SOURCE_SHA256,
            "metadata_sources": {
                name: {
                    "path": str(path),
                    "sha256": digests[str(path)],
                    "fields": provenance.SOURCE_FIELDS[name],
                }
                for name, path in metadata_paths.items()
            },
            "run_seeds": provenance.RUN_SEEDS,
            "derivations": provenance.DERIVATIONS,
            "coverage": provenance.COVERAGE,
            "selection_world_ids": selection,
        },
    }
    request_path = publish("request", request)
    raw_path = publish("raw", {"synthetic_only": True})
    monkeypatch.setattr(strict, "_source_closure", lambda value: value)
    monkeypatch.setattr(
        strict,
        "_profile",
        lambda value: (value, SimpleNamespace(world=SimpleNamespace(num_snakes=6))),
    )
    monkeypatch.setattr(strict, "_bands", lambda value: value)
    monkeypatch.setattr(strict, "_serving_contract", lambda *args: None)
    monkeypatch.setattr(strict, "_roster_design", lambda value, **kwargs: value)
    monkeypatch.setattr(strict, "validate_materialized_rosters", lambda *args, **kwargs: None)
    monkeypatch.setattr(strict, "_validate_e0", lambda *args: "never-opened-synthetic.pth")
    monkeypatch.setattr(strict, "_candidate_checkpoint_contracts", lambda *args: None)
    monkeypatch.setattr(strict, "_pilot", lambda *args: {"required_final_worlds": 40})
    monkeypatch.setattr(strict, "_calibration", lambda *args: None)
    monkeypatch.setattr(strict, "_serving", lambda *args: [])
    monkeypatch.setattr(strict, "_raw_worlds", lambda *args: ({}, []))
    monkeypatch.setattr(
        strict,
        "strict_promotion_decision",
        lambda *args, **kwargs: {"valid": True, "passes": False},
    )
    monkeypatch.setattr(strict, "_behavioral_measurements", lambda *args: ([], True))
    actual_open = strict._open_json
    opened_paths = []

    def counted_open(path, label, **kwargs):
        opened_paths.append(str(path))
        return actual_open(path, label, **kwargs)

    monkeypatch.setattr(strict, "_open_json", counted_open)
    paths = {
        "request_path": request_path,
        "e0_receipt_path": evidence["e0"],
        "pilot_artifact_path": evidence["pilot"],
        "calibration_artifact_path": evidence["calibration"],
        "serving_bundle_path": evidence["serving"],
    }
    token = strict.freeze_strict_request(**paths)
    raw_token = strict.bind_strict_raw_world_artifact(token, raw_path)
    receipt = strict.build_strict_final_receipt(
        token, raw_token, raw_world_artifact_path=raw_path, **paths
    )
    receipt_path = publish("receipt", receipt)
    actual = strict.validate_strict_final_receipt(
        receipt_path, token, raw_token, raw_world_artifact_path=raw_path, **paths
    )
    assert actual == receipt
    assert actual["schema_version"] == strict.STRICT_FINAL_RECEIPT_V3_VERSION
    assert actual["strict_authority"] is False and actual["release_action_authorized"] is False
    assert actual["seed_provenance"]["training_world_count"] == 25087
    assert actual["seed_provenance"]["selection_world_count"] == 160
    assert actual["seed_provenance"]["coverage"] == provenance.COVERAGE
    assert actual["strict_request"]["byte_sha256"] == digests[str(request_path)]
    assert len(sizes) == 11 and sum(sizes) <= 1024**2
    assert len(opened_paths) == 32
    assert all(opened_paths.count(str(path)) == 3 for path in metadata_paths.values())


@pytest.mark.parametrize(
    "role, size, accepted",
    [
        ("cz_report", 5621722, True),
        ("cz_report", 8 * 1024**2 + 1, False),
        ("completed_evaluation", 1024**2 + 1, False),
    ],
)
def test_named_metadata_reader_real_size_and_pre_read_cap(
    monkeypatch: pytest.MonkeyPatch, role: str, size: int, accepted: bool
) -> None:
    """Three in-memory opens; only the accepted 5,621,722-byte JSON is read/parsed/hashed.

    No filesystem fixture is created. Oversize cases have no payload allocation
    and must stop on fstat before read. File identity/size are synthetic here;
    bounded read, JSON decoding and SHA256 use the real implementation.
    """
    reads = []
    payload = b"{}" + b" " * (size - 2) if accepted else b""

    class SyntheticFile(io.BytesIO):
        def fileno(self) -> int:
            return 123456

        def read(self, count: int = -1) -> bytes:
            reads.append(count)
            return super().read(count)

    identity = SimpleNamespace(
        st_mode=stat.S_IFREG, st_size=size, st_dev=1, st_ino=1, st_mtime_ns=1
    )
    path = Path("/synthetic/named-provenance-size.json")
    monkeypatch.setattr(Path, "resolve", lambda self, **kwargs: self)
    monkeypatch.setattr(Path, "open", lambda self, mode: SyntheticFile(payload))
    monkeypatch.setattr(Path, "stat", lambda self: identity)
    monkeypatch.setattr(strict.os, "fstat", lambda descriptor: identity)
    cap = provenance.METADATA_BYTE_CAPS[role]
    if accepted:
        opened = strict._open_json(path, "synthetic size", max_bytes=cap)
        assert opened.value == {}
        assert opened.byte_sha256 == hashlib.sha256(payload).hexdigest()
        assert reads == [cap]
    else:
        with pytest.raises(strict.StrictPromotionArtifactError, match="byte ceiling"):
            strict._open_json(path, "synthetic size", max_bytes=cap)
        assert reads == []
