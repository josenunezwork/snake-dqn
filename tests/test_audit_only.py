"""Synthetic contract for the audit-only wrapper over saved admission-v4 evidence.

Every tree here lives under tmp_path. No saved study evidence, checkpoint, model,
game or frozen qualification module is read or run; the audit child is replaced
by a tiny synthetic process and the supervisor by a synthetic helper module.
"""

import dataclasses
import hashlib
import json
import os
import signal
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from research.task_aligned_challenger_20260924 import audit
from research.task_aligned_challenger_20260924 import audit_only as ao

NOW = datetime.now(timezone.utc)
ROOT_FAILURE = {
    "error": audit.ROOT_FAILURE_ERROR,
    "retry_authorized": False,
    "status": "INVALID_STOP",
    "utc": "2026-09-25T20:28:44.583503+00:00",
}
FAKE_SUPERVISOR = """
from pathlib import Path

LOG = Path(__file__).with_suffix(".calls")


def _log(event):
    with LOG.open("a") as stream:
        stream.write(event + "\\n")


def capacity_environment(threads):
    return {"OMP_NUM_THREADS": str(threads), "TORCH_NUM_INTEROP_THREADS": "1"}


def capacity_preflight(reserve_gib):
    _log("preflight")
    return {"reserve_gib": reserve_gib}


def acquire_all_slots():
    _log("acquire")
    return ["slot"]


def close_slots(handles):
    _log("close")
"""
FAKE_CHILD = """
import pathlib, shutil, sys
if len(sys.argv) > 3:
    pathlib.Path(sys.argv[3]).write_text("mutated")
shutil.copyfile(sys.argv[2], sys.argv[1])
"""
SPAWNING_CHILD = """
import shutil, subprocess, sys
subprocess.run([sys.executable, "-c", "import time; time.sleep(0.6)"], check=True)
shutil.copyfile(sys.argv[2], sys.argv[1])
"""


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
    path.write_bytes(payload)
    return sha(payload)


def real_sources() -> dict:
    return {
        str(ao.REPO / name): sha((ao.REPO / name).read_bytes()) for name in ao.AUDIT_SOURCE_RELATIVE
    }


def make_v4(tmp_path: Path, edit_attestation=None) -> SimpleNamespace:
    """A sealed synthetic admission-v4: intent, seal, attestation, stage receipts."""
    admission = tmp_path / "admission-v4"
    run_root = admission / "run"
    frozen = tmp_path / "frozen-repo"
    supervisor = tmp_path / "supervise.py"
    supervisor.parent.mkdir(parents=True, exist_ok=True)
    supervisor.write_text(FAKE_SUPERVISOR)
    v4 = {
        "attempt_id": "admission-v4",
        "output_root": str(run_root),
        "repo": str(frozen),
        "source_revision": ao.V4_SOURCE_REVISION,
        "source_sha256": {str(supervisor): sha(supervisor.read_bytes())},
    }
    v4_sha = write_json(admission / "intent.json", v4)
    started_sha = write_json(run_root / "started.json", {"synthetic": True})
    stages = []
    for name in audit.STAGES[:-1]:
        row = {"stage_id": name}
        for relative, key in ao.COMPLETED_STAGE_ATTESTED.items():
            row[key] = write_json(run_root / name / relative, {"stage": name, "file": relative})
        stages.append(row)
    prior = {}
    for name in ao.PRIOR_FAILURE_RELATIVE:
        path = run_root / name
        if name == ao.ROOT_FAILURE_RELATIVE:
            prior[str(path)] = write_json(path, ROOT_FAILURE)
        elif name == "audit/output/failure.json":
            prior[str(path)] = write_json(path, ao.PRIOR_AUDIT_FAILURE)
        elif name.endswith(".log"):
            path.write_bytes(b"synthetic child log\n")
            prior[str(path)] = sha(path.read_bytes())
        else:
            prior[str(path)] = write_json(path, {"synthetic": name})
    audit_row = {"stage_id": "audit"}
    for relative, key in ao.AUDIT_STAGE_ATTESTED.items():
        audit_row[key] = prior[str(run_root / relative)]
    attestation = {
        "schema": ao.ATTESTATION_SCHEMA,
        "attempt_id": "admission-v4",
        "study_id": audit.STUDY,
        "intent_sha256": v4_sha,
        "source_revision": ao.V4_SOURCE_REVISION,
        "status": ao.V4_SEAL_STATUS,
        "window_status": "CLOSED",
        "audit_completed": False,
        "retry_authorized": False,
        "promotion": False,
        "qualification_claim": False,
        "root_failure": dict(ROOT_FAILURE),
        "root_failure_sha256": prior[str(run_root / ao.ROOT_FAILURE_RELATIVE)],
        "audit_failure": dict(ao.PRIOR_AUDIT_FAILURE),
        "stages": [*stages, audit_row],
    }
    if edit_attestation is not None:
        edit_attestation(attestation)
    attestation_path = admission / "failure-attestation.json"
    attestation_sha = write_json(attestation_path, attestation)
    seal_sha = write_json(
        admission / "final-seal.json",
        {
            "status": ao.V4_SEAL_STATUS,
            "window_status": "CLOSED",
            "bindings": {
                str(admission / "intent.json"): v4_sha,
                str(attestation_path): attestation_sha,
            },
            "source_revision": ao.V4_SOURCE_REVISION,
            "retry_authorized": False,
            "promotion": False,
        },
    )
    return SimpleNamespace(
        admission=admission,
        run_root=run_root,
        v4_sha=v4_sha,
        seal_sha=seal_sha,
        attestation=attestation,
        attestation_sha=attestation_sha,
        started_sha=started_sha,
        prior=prior,
        supervisor=supervisor,
    )


def intent_kwargs(tmp_path: Path, v4: SimpleNamespace) -> dict:
    return dict(
        prepared_utc=(NOW - timedelta(seconds=60)).isoformat(),
        deadline_utc=(NOW + timedelta(seconds=3600)).isoformat(),
        authorization_quote="synthetic test authorization",
        authorization_utc=(NOW - timedelta(seconds=120)).isoformat(),
        v4_intent_sha256=v4.v4_sha,
        v4_final_seal_sha256=v4.seal_sha,
        v4_failure_attestation_sha256=v4.attestation_sha,
        v4_root_started_sha256=v4.started_sha,
        prior_failure_files=v4.prior,
        audit_source_files=real_sources(),
        audit_source_commit="a" * 40,
        supervisor_sha256=sha(v4.supervisor.read_bytes()),
        v4_admission_root=v4.admission,
        output_root=tmp_path / "audit-only-v5",
        python=sys.executable,
        supervisor_source=v4.supervisor,
    )


def make_world(tmp_path: Path, edit_attestation=None, **overrides) -> SimpleNamespace:
    v4 = make_v4(tmp_path, edit_attestation)
    kwargs = intent_kwargs(tmp_path, v4)
    kwargs.update(overrides)
    intent = ao.build_intent(**kwargs)
    output_root = Path(intent["output_root"])
    output_root.mkdir()
    intent_path = output_root / "intent.json"
    intent_sha = ao._durable(intent_path, intent)
    return SimpleNamespace(
        v4=v4,
        intent=intent,
        intent_path=intent_path,
        intent_sha=intent_sha,
        out=output_root / "output",
        supervisor_log=v4.supervisor.with_suffix(".calls"),
        pins=ao.Pins(
            v4.admission, v4.v4_sha, v4.seal_sha, output_root, v4.supervisor, sys.executable
        ),
    )


def child_payload(world: SimpleNamespace, **overrides) -> dict:
    payload = {
        "schema_version": ao.CHILD_SCHEMA,
        "status": "PASS",
        "attempt_id": ao.ATTEMPT_ID,
        "audit_only_intent_sha256": world.intent_sha,
        "audited_intent_sha256": world.v4.v4_sha,
        "v4_final_seal_sha256": world.v4.seal_sha,
        "v4_failure_attestation_sha256": world.v4.attestation_sha,
        "authenticated_files": {"/synthetic/completed.json": "a" * 64},
        "reads": {"json_reads": 9, "json_bytes": 1234, "files": []},
        "forbidden_modules_imported": [],
        "checkpoint_payload_reads": 0,
        "model_constructions": 0,
        "games": 0,
        "pytest_runs": 0,
        "zero_work_basis": ao.ZERO_WORK_BASIS,
        "subtest_provenance": "schema1-structural-inference",
        "fixture_subtest_reports": {"synthetic::node": 3},
    }
    payload.update(overrides)
    return payload


def fake_child(monkeypatch, tmp_path: Path, payload, mutate=None, script=FAKE_CHILD):
    """Replace the audit child with a synthetic process that copies a prepared result."""
    source = tmp_path / "prepared-child-result.json"
    if payload is not None:
        source.write_text(json.dumps(payload))
    extra = [str(mutate)] if mutate is not None else []
    seen = []

    def command(intent, intent_path, intent_sha, result, nonce):
        seen.append(nonce)
        if payload is None:
            return [sys.executable, "-c", "import time; time.sleep(30)"]
        return [sys.executable, "-c", script, str(result), str(source), *extra]

    monkeypatch.setattr(ao, "child_command", command)
    return seen


def fake_validators(fixture: dict, seen: dict | None = None):
    def validate(intent, intent_sha, root, heartbeat, **kwargs):
        if seen is not None:
            seen.update(kwargs, intent_sha=intent_sha, root=root, intent=intent)
        return {
            "sources": {"files": 1},
            "records": kwargs["records"],
            "stages": {},
            "cell_ids": ["cell"],
            "heartbeat_summary": {"cases": 7},
            "carry_evidence": {"carried_fixture_cases": fixture},
            "totals": {},
        }

    return validate


FIXTURE = {"subtest_provenance": "schema1-structural-inference", "subtest_reports": {"n": 3}}


def never_read_evidence(*args, **kwargs):
    raise AssertionError("evidence must not be read")


# ------------------------------------------------------------------ intent binding


def test_build_intent_is_deterministic_and_binds_every_input(tmp_path):
    v4 = make_v4(tmp_path)
    kwargs = intent_kwargs(tmp_path, v4)
    first, second = ao.build_intent(**kwargs), ao.build_intent(**kwargs)
    assert first == second and audit.digest(first) == audit.digest(second)
    assert set(first) == ao.INTENT_KEYS
    assert first["schema"] == "task-aligned-bridge-audit-only/v1"
    assert first["attempt_id"] == "audit-only-v5"
    audited = first["audited"]
    assert audited["v4_intent"]["sha256"] == v4.v4_sha
    assert audited["v4_final_seal"]["sha256"] == v4.seal_sha
    assert audited["v4_failure_attestation"] == {
        "path": str(v4.admission / "failure-attestation.json"),
        "sha256": v4.attestation_sha,
    }
    assert audited["v4_root_started"]["sha256"] == v4.started_sha
    assert first["prior_failure_files"] == v4.prior
    assert first["audit_source"]["files"] == real_sources()
    assert first["caps"]["audit_seconds"] == 300
    assert first["caps"]["handoff_reserve_seconds"] == 120
    assert first["caps"]["max_json_reads"] <= 120
    assert first["caps"]["max_json_bytes"] <= 4 * 1024**2
    assert first["retry_authorized"] is False and first["promotion"] is False
    for key in ("v4_final_seal_sha256", "v4_failure_attestation_sha256", "v4_root_started_sha256"):
        changed = dict(kwargs, **{key: "b" * 64})
        assert audit.digest(ao.build_intent(**changed)) != audit.digest(first)
    ao.validate_intent(json.loads(json.dumps(first)))


def test_intent_rejects_retry_promotion_and_cap_edits(tmp_path):
    world = make_world(tmp_path)
    for key, value in (("retry_authorized", True), ("promotion", True)):
        edited = dict(world.intent, **{key: value})
        with pytest.raises(ValueError, match="retry or promotion"):
            ao.validate_intent(edited)
    edited = json.loads(json.dumps(world.intent))
    edited["caps"]["max_json_reads"] = 121
    with pytest.raises(ValueError, match="fixed caps"):
        ao.validate_intent(edited)
    edited = json.loads(json.dumps(world.intent))
    edited["audited"]["v4_failure_attestation"]["path"] = "/elsewhere/failure-attestation.json"
    with pytest.raises(ValueError, match="audited admission-v4 bindings"):
        ao.validate_intent(edited)


def test_output_root_under_v4_is_rejected(tmp_path):
    v4 = make_v4(tmp_path)
    for bad in (v4.admission / "audit-only-v5", v4.run_root / "audit" / "output", v4.admission):
        kwargs = dict(intent_kwargs(tmp_path, v4), output_root=bad)
        with pytest.raises(ValueError, match="outside admission-v4"):
            ao.build_intent(**kwargs)


def test_symlinked_output_root_into_v4_is_refused_before_any_write(tmp_path):
    v4 = make_v4(tmp_path)
    target = v4.run_root / "audit-only-target"
    target.mkdir()
    link = tmp_path / "audit-only-v5"
    link.symlink_to(target)
    intent = ao.build_intent(**intent_kwargs(tmp_path, v4))
    intent_sha = ao._durable(link / "intent.json", intent)
    pins = ao.Pins(v4.admission, v4.v4_sha, v4.seal_sha, link, v4.supervisor, sys.executable)
    with pytest.raises(ValueError, match="symlink or resolves into admission-v4"):
        ao.run(link / "intent.json", intent_sha, pins=pins)
    assert sorted(path.name for path in target.iterdir()) == ["intent.json"]


def test_run_rejects_intent_that_differs_from_pins(tmp_path):
    world = make_world(tmp_path)
    pins = ao.Pins(
        world.v4.admission, world.v4.v4_sha, "c" * 64, world.pins.output_root, world.v4.supervisor
    )
    with pytest.raises(ValueError, match="pinned admission-v4 identity"):
        ao.run(world.intent_path, world.intent_sha, pins=pins)
    with pytest.raises(ValueError, match="intent identity differs"):
        ao.run(world.intent_path, "d" * 64, pins=world.pins)
    other_python = dataclasses.replace(world.pins, python="/usr/bin/python3")
    with pytest.raises(ValueError, match="pinned supervisor or interpreter"):
        ao.run(world.intent_path, world.intent_sha, pins=other_python)
    assert not world.out.exists()


def test_deadline_too_close_is_rejected(tmp_path):
    v4 = make_v4(tmp_path)
    kwargs = intent_kwargs(tmp_path, v4)
    kwargs["deadline_utc"] = (NOW + timedelta(seconds=300)).isoformat()
    with pytest.raises(ValueError, match="deadline must be prospective"):
        ao.build_intent(**kwargs)
    world = make_world(tmp_path / "second")
    late = datetime.fromisoformat(world.intent["deadline_utc"]) - timedelta(seconds=419)
    with pytest.raises(ValueError, match="do not fit before the deadline"):
        ao.run(world.intent_path, world.intent_sha, pins=world.pins, now=lambda: late)
    assert not world.out.exists()


# ------------------------------------------------------------------ source identity


def test_own_source_tamper_is_rejected_before_any_output(tmp_path):
    sources = real_sources()
    sources[str(ao.REPO / ao.AUDIT_SOURCE_RELATIVE[1])] = "0" * 64
    world = make_world(tmp_path, audit_source_files=sources)
    with pytest.raises(ValueError, match="source byte identity differs"):
        ao.run(world.intent_path, world.intent_sha, pins=world.pins)
    assert not world.out.exists()
    elsewhere = tmp_path / "elsewhere"
    moved = {str(elsewhere / name): "a" * 64 for name in ao.AUDIT_SOURCE_RELATIVE}
    with pytest.raises(ValueError, match="audit-only source closure"):
        make_world(tmp_path / "third", audit_source_files=moved)
    # A self-consistent closure elsewhere is still not the source actually loaded.
    other = make_world(tmp_path / "fourth", audit_source_files=moved, repo=elsewhere)
    with pytest.raises(ValueError, match="loaded audit-only source differs"):
        ao.run(other.intent_path, other.intent_sha, pins=other.pins)
    assert not other.out.exists()


def test_supervisor_executes_verified_bytes_and_child_ignores_bytecode(tmp_path):
    path = tmp_path / "helpers.py"
    path.write_text("VALUE = 'on disk'\n")
    module = ao.load_supervisor(path, b"VALUE = 'verified'\n")
    assert module.VALUE == "verified" and module.__file__ == str(path)
    world = make_world(tmp_path / "world")
    command = ao.child_command(world.intent, world.intent_path, world.intent_sha, Path("r"), "n")
    assert command[1:5] == ["-I", "-B", "-X", f"pycache_prefix={world.out / ao.CHILD_PYCACHE}"]
    assert command[-2:] == ["--nonce", "n"]
    assert {"pytest", "_pytest"} <= set(ao.FORBIDDEN_MODULE_PREFIXES)


# ------------------------------------------------------------------ child guards


def admit_output(world: SimpleNamespace, pid: int, nonce: str = "0" * 32) -> Path:
    world.out.mkdir()
    ao._durable(world.out / "started.json", {"pid": pid})
    ao._durable(world.out / "admitted.json", {"child_nonce": nonce})
    (world.out / "child.log").write_text("")
    return world.out / ao.CHILD_RESULT


def test_child_refuses_foreign_result_path_without_writing(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    monkeypatch.setattr(ao, "audit_saved_evidence", never_read_evidence)
    foreign = world.v4.run_root / "audit/output" / ao.CHILD_RESULT
    assert ao.audit_child(world.intent_path, "e" * 64, foreign, "0" * 32) == 1  # real pins
    assert ao.audit_child(world.intent_path, "e" * 64, foreign, "0" * 32, pins=world.pins) == 1
    assert not foreign.exists()
    assert not world.out.exists()


def test_standalone_child_refuses_without_the_admitted_run(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    monkeypatch.setattr(ao, "audit_saved_evidence", never_read_evidence)
    result = world.out / ao.CHILD_RESULT
    args = (world.intent_path, world.intent_sha, result)
    assert ao.audit_child(*args, "0" * 32, pins=world.pins) == 1  # no output/ yet
    assert not world.out.exists()
    admit_output(world, pid=os.getpid() + 1_000_000)  # not this child's parent
    assert ao.audit_child(*args, "0" * 32, pins=world.pins) == 1
    ao._durable(world.out / "started.json.new", {"pid": os.getppid()})
    os.replace(world.out / "started.json.new", world.out / "started.json")
    assert ao.audit_child(*args, "1" * 32, pins=world.pins) == 1  # wrong nonce
    assert not result.exists()
    result.write_text("{}")  # a result already exists
    assert ao.audit_child(*args, "0" * 32, pins=world.pins) == 1
    assert result.read_text() == "{}"


def test_audit_child_rejects_wrong_intent_hash_and_records_failure(tmp_path):
    world = make_world(tmp_path)
    result = admit_output(world, pid=os.getppid())
    assert ao.audit_child(world.intent_path, "e" * 64, result, "0" * 32, pins=world.pins) == 1
    saved = json.loads(result.read_text())
    assert saved["status"] == "INVALID_STOP" and saved["retry_authorized"] is False
    assert "intent identity differs" in saved["error"] and saved["reads"] is None


def test_child_failure_payload_carries_read_counts(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    result = admit_output(world, pid=os.getppid())
    monkeypatch.setattr(ao, "forbidden_modules", lambda: ["torch"])
    monkeypatch.setattr(audit, "validate_saved_qualification", fake_validators(FIXTURE))
    assert ao.audit_child(world.intent_path, world.intent_sha, result, "0" * 32, pins=world.pins)
    saved = json.loads(result.read_text())
    assert saved["status"] == "INVALID_STOP" and "forbidden modules" in saved["error"]
    assert saved["reads"]["json_reads"] == 3 + len(ao.PRIOR_FAILURE_RELATIVE) + 2 + 20


# ---------------------------------------------------------- prior-failure evidence


def test_prior_failure_sha_mismatch_is_rejected(tmp_path):
    world = make_world(tmp_path)
    (world.v4.run_root / "audit/output/failure.json").write_text('{"tampered": true}\n')
    with pytest.raises(ValueError, match="pinned prior-failure file differs"):
        ao.verify_prior_failure(world.intent, ao.ReadLedger(120, 4 * 1024**2))


def test_missing_prior_failure_file_is_rejected(tmp_path):
    world = make_world(tmp_path)
    (world.v4.run_root / "audit/child.log").unlink()
    with pytest.raises(ValueError, match="pinned prior-failure missing"):
        ao.verify_prior_failure(world.intent, ao.ReadLedger(120, 4 * 1024**2))


def test_unpinned_prior_audit_file_is_rejected(tmp_path):
    world = make_world(tmp_path)
    (world.v4.run_root / "audit/output/report.json").write_text("{}\n")
    with pytest.raises(ValueError, match="unpinned or missing prior audit-failure file"):
        ao.verify_prior_failure(world.intent, ao.ReadLedger(120, 4 * 1024**2))


def test_prior_audit_failure_must_be_the_diagnosed_record(tmp_path):
    world = make_world(tmp_path)
    path = world.v4.run_root / "audit/output/failure.json"
    changed = dict(ao.PRIOR_AUDIT_FAILURE, error="ValueError: something else")
    pinned = json.loads(json.dumps(world.intent))
    pinned["prior_failure_files"][str(path)] = write_json(path, changed)
    with pytest.raises(ValueError, match="diagnosed fixture-phase INVALID_STOP"):
        ao.verify_prior_failure(pinned, ao.ReadLedger(120, 4 * 1024**2))


def stage_intent() -> dict:
    frozen = datetime(2026, 9, 25, 20, 0, tzinfo=timezone.utc)
    return {
        "schema_version": 1,
        "study_id": audit.STUDY,
        "admitted": True,
        "attempt_id": "admission-v4",
        "qualification_only": True,
        "device": "cpu",
        "recovery_seconds": 0,
        "handoff_seconds": 120,
        "elapsed_window_seconds": 7200,
        "candidate_sha256": audit.SOURCE_SHA256,
        "counter_keys": list(audit.COUNTERS),
        "stages": [
            {"id": name, "cap_seconds": cap, "counter_caps": {"optimizer_updates": 0}}
            for name, cap in zip(audit.STAGES, audit.STAGE_SECONDS)
        ],
        "frozen_utc": frozen.isoformat(),
        "deadline": (frozen + timedelta(seconds=7200)).isoformat(),
    }


def stage_root(tmp_path: Path, failure: dict | None = ROOT_FAILURE) -> tuple[Path, str | None]:
    root = tmp_path / "run"
    write_json(
        root / "started.json",
        {"study_id": audit.STUDY, "intent_sha256": "ab" * 32, "utc": "2026-09-25T20:01:00+00:00"},
    )
    return root, write_json(root / "failure.json", failure) if failure is not None else None


def test_old_strict_root_rule_is_unchanged_without_override(tmp_path):
    root, failure_sha = stage_root(tmp_path)
    with pytest.raises(ValueError, match="prior root closeout/recovery"):
        audit.validate_stages(stage_intent(), "ab" * 32, audit.Records(root))
    # The override accepts only the pinned known record, then continues to the stages.
    with pytest.raises(FileNotFoundError, match="heartbeat"):
        audit.validate_stages(
            stage_intent(), "ab" * 32, audit.Records(root), expected_root_failure=failure_sha
        )
    with pytest.raises(ValueError, match="byte identity differs"):
        audit.validate_stages(
            stage_intent(), "ab" * 32, audit.Records(root), expected_root_failure="f" * 64
        )
    (root / "completed.json").write_text("{}\n")
    with pytest.raises(ValueError, match="prior root closeout/recovery"):
        audit.validate_stages(
            stage_intent(), "ab" * 32, audit.Records(root), expected_root_failure=failure_sha
        )


def test_override_requires_known_invalid_stop_content(tmp_path):
    changed = dict(ROOT_FAILURE, error="RuntimeError: something else")
    root, failure_sha = stage_root(tmp_path, changed)
    with pytest.raises(ValueError, match="known INVALID_STOP record"):
        audit.validate_stages(
            stage_intent(), "ab" * 32, audit.Records(root), expected_root_failure=failure_sha
        )
    missing, _ = stage_root(tmp_path / "missing", None)
    with pytest.raises(ValueError, match="pinned prior root failure missing"):
        audit.validate_stages(
            stage_intent(), "ab" * 32, audit.Records(missing), expected_root_failure="a" * 64
        )


def test_source_authentication_default_still_binds_this_audit_file(tmp_path):
    closure = {str(tmp_path / "frozen/audit.py"): "a" * 64}
    intent = {"source_sha256": closure, "repo": str(tmp_path / "frozen")}
    with pytest.raises(ValueError, match="audit source was not frozen"):
        audit.source_authentication(intent)
    with pytest.raises(ValueError, match="pytest configuration was not frozen"):
        audit.source_authentication(intent, audit_source=tmp_path / "frozen/audit.py")


# ------------------------------------------------------------ sealed attestation


def test_tampered_completed_stage_record_is_rejected_before_validation(tmp_path, monkeypatch):
    for relative in ("completed.json", "output/report.json", "supervisor.json"):
        world = make_world(tmp_path / relative.replace("/", "-"))
        # A self-consistent rewrite after the seal: only the attestation can catch it.
        write_json(world.v4.run_root / "watch" / relative, {"rewritten": relative})
        monkeypatch.setattr(audit, "validate_saved_qualification", never_read_evidence)
        monkeypatch.setattr(ao, "forbidden_modules", lambda: [])
        with pytest.raises(ValueError, match="saved JSON byte identity differs"):
            ao.audit_saved_evidence(world.intent)
    world = make_world(tmp_path / "root-started")
    write_json(world.v4.run_root / "started.json", {"rewritten": True})
    with pytest.raises(ValueError, match="saved JSON byte identity differs"):
        ao.audit_saved_evidence(world.intent)


def test_attestation_mismatch_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "validate_saved_qualification", never_read_evidence)
    cases = {
        "root": (lambda row: row.update(root_failure_sha256="f" * 64), "pinned prior failures"),
        "content": (
            lambda row: row["root_failure"].update(utc="2026-09-25T20:29:00+00:00"),
            "differs from the attested record",
        ),
        "audit": (
            lambda row: row["stages"][-1].update(log_sha256="f" * 64),
            "pinned audit-stage file: audit/child.log",
        ),
        "intent": (lambda row: row.update(intent_sha256="f" * 64), "attestation identity"),
        "stages": (lambda row: row["stages"].pop(1), "attestation stage inventory"),
    }
    for name, (edit, message) in cases.items():
        world = make_world(tmp_path / name, edit_attestation=edit)
        with pytest.raises(ValueError, match=message):
            ao.audit_saved_evidence(world.intent)
    world = make_world(tmp_path / "rewritten")
    write_json(world.v4.admission / "failure-attestation.json", {"rewritten": True})
    with pytest.raises(ValueError, match="saved JSON byte identity differs"):
        ao.audit_saved_evidence(world.intent)
    unbound = make_world(tmp_path / "unbound", v4_failure_attestation_sha256="e" * 64)
    with pytest.raises(ValueError, match="not the one bound by the final seal"):
        ao.audit_saved_evidence(unbound.intent)


def test_prepare_pins_are_cross_checked_against_the_attestation(tmp_path):
    v4 = make_v4(tmp_path)
    ao.cross_check_prior_pins(v4.prior, v4.attestation, v4.run_root)
    for relative in (ao.ROOT_FAILURE_RELATIVE, "audit/supervisor.json"):
        prior = dict(v4.prior, **{str(v4.run_root / relative): "f" * 64})
        with pytest.raises(ValueError, match="sealed attestation"):
            ao.cross_check_prior_pins(prior, v4.attestation, v4.run_root)


def test_child_evidence_binds_pins_labels_and_counts_reads(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    seen = {}
    fixture = dict(FIXTURE)
    monkeypatch.setattr(audit, "validate_saved_qualification", fake_validators(fixture, seen))
    monkeypatch.setattr(ao, "forbidden_modules", lambda: [])
    summary = ao.audit_saved_evidence(world.intent)
    assert seen["expected_root_failure"] == world.v4.prior[str(world.v4.run_root / "failure.json")]
    assert seen["audit_source"] == tmp_path / "frozen-repo" / ao.FROZEN_AUDIT_RELATIVE
    assert seen["intent_sha"] == world.v4.v4_sha and seen["root"] == world.v4.run_root
    cached = {str(path): row[0] for path, row in seen["records"].cache.items()}
    completed = str(world.v4.run_root / "play/completed.json")
    attested = world.v4.attestation["stages"][3]["completed_sha256"]
    assert cached[completed] == attested == summary["authenticated_files"][completed]
    assert summary["attested_stage_files"][completed] == attested
    assert summary["v4_failure_attestation_sha256"] == world.v4.attestation_sha
    assert summary["subtest_provenance"] == "schema1-structural-inference"
    assert summary["reads"]["json_reads"] == 3 + len(ao.PRIOR_FAILURE_RELATIVE) + 2 + 20
    fixture["subtest_provenance"] = "none-permitted"
    with pytest.raises(ValueError, match="subtest provenance label"):
        ao.audit_saved_evidence(world.intent)


# --------------------------------------------------------------------- read caps


def test_read_cap_overflow_is_rejected(tmp_path):
    for name in ("a", "b"):
        write_json(tmp_path / f"{name}.json", {"value": name * 20})
    ledger = ao.ReadLedger(1, 4 * 1024**2)
    records = ao.CappedRecords(tmp_path, ledger)
    records.read("a.json")
    records.read("a.json")  # cached: charged once
    with pytest.raises(ValueError, match="read cap exceeded"):
        records.read("b.json")
    tiny = ao.CappedRecords(tmp_path, ao.ReadLedger(10, 8))
    with pytest.raises(ValueError, match="byte cap exceeded"):
        tiny.read("b.json")
    assert tiny.cache == {} and tiny.bytes_read == 0


# -------------------------------------------------------------- supervised run


def test_pass_run_writes_once_and_second_run_refuses(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    nonces = fake_child(monkeypatch, tmp_path, child_payload(world))
    closeout = ao.run(world.intent_path, world.intent_sha, pins=world.pins)
    assert closeout["status"] == "AUDIT_ONLY_PASS", closeout
    assert closeout["child_launches"] == 1 and closeout["v4_tree_unchanged"] is True
    assert closeout["child"]["returncode"] == 0 and "peak_rss_bytes" in closeout["child"]
    assert closeout["child"]["max_descendants"] == 0
    assert closeout["reads"] == {"json_reads": 9, "json_bytes": 1234}
    assert closeout["remaining_seconds_at_launch"] >= closeout["remaining_seconds_at_handoff"]
    assert closeout["remaining_seconds_at_handoff"] >= 120
    admitted = json.loads((world.out / "admitted.json").read_text())
    assert nonces == [admitted["child_nonce"]] and len(nonces[0]) == 32
    evidence = json.loads((world.out / "audit-evidence.json").read_text())
    assert evidence["status"] == "PASS"
    assert evidence["subtest_provenance"] == "schema1-structural-inference"
    assert evidence["v4_seal_status"] == ao.V4_SEAL_STATUS
    assert evidence["zero_work_basis"].startswith("structural guarantees")
    report = json.loads((world.out / "report.json").read_text())
    assert report["artifacts"][0]["sha256"] == sha((world.out / "audit-evidence.json").read_bytes())
    for record in (evidence, report, closeout):
        assert record["behavioral_improvement_claim"] is False
        assert record["gameplay_qualification_claim"] is False
        assert record["promotion_authority"] is False and record["retry_authorized"] is False
        assert record["admission_v4_reopened_or_requalified"] is False
        assert record["v4_seal_status"] == ao.V4_SEAL_STATUS
        assert "Watch/Play" in record["world_scope"]
        assert "interface/accounting" in record["qualification_scope"]
    assert not (world.out / "failure.json").exists()
    assert world.supervisor_log.read_text().split() == [
        "preflight",
        "acquire",
        "preflight",
        "close",
    ]
    before = {path: path.read_bytes() for path in world.out.iterdir()}
    with pytest.raises(FileExistsError):
        ao.run(world.intent_path, world.intent_sha, pins=world.pins)
    assert {path: path.read_bytes() for path in world.out.iterdir()} == before


def test_v4_tree_mutation_is_detected(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    fake_child(monkeypatch, tmp_path, child_payload(world), mutate=world.v4.run_root / "x.json")
    closeout = ao.run(world.intent_path, world.intent_sha, pins=world.pins)
    assert closeout["status"] == "INVALID_STOP"
    assert closeout["v4_tree_unchanged"] is False
    assert "admission-v4 tree changed" in closeout["error"]
    assert not (world.out / "report.json").exists()
    snapshot = ao.tree_snapshot(world.v4.admission)
    os.utime(world.v4.run_root / "started.json", ns=(1, 1))
    assert ao.tree_snapshot(world.v4.admission)["entries"] != snapshot["entries"]
    blocked = world.v4.run_root / "heartbeat"
    blocked.chmod(0)
    try:
        with pytest.raises(PermissionError):
            ao.tree_snapshot(world.v4.admission)
    finally:
        blocked.chmod(0o755)


def test_child_read_cap_overflow_closes_attempt(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    reads = {"json_reads": 121, "json_bytes": 10, "files": []}
    fake_child(monkeypatch, tmp_path, child_payload(world, reads=reads))
    closeout = ao.run(world.intent_path, world.intent_sha, pins=world.pins)
    assert closeout["status"] == "INVALID_STOP" and "read cap exceeded" in closeout["error"]
    assert closeout["reads"] == {"json_reads": 121, "json_bytes": 10}
    failure = json.loads((world.out / "failure.json").read_text())
    assert failure["status"] == "INVALID_STOP" and failure["retry_authorized"] is False
    assert failure["report_written_before_failure"] is False


def test_failed_child_result_still_reports_reads(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    payload = {
        "schema_version": ao.CHILD_SCHEMA,
        "status": "INVALID_STOP",
        "attempt_id": ao.ATTEMPT_ID,
        "error": "ValueError: synthetic",
        "reads": {"json_reads": 5, "json_bytes": 99, "files": []},
        "retry_authorized": False,
    }
    fake_child(monkeypatch, tmp_path, payload)
    closeout = ao.run(world.intent_path, world.intent_sha, pins=world.pins)
    assert closeout["status"] == "INVALID_STOP" and "synthetic" in closeout["error"]
    assert closeout["reads"] == {"json_reads": 5, "json_bytes": 99}


def test_child_descendants_close_attempt(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    fake_child(monkeypatch, tmp_path, child_payload(world), script=SPAWNING_CHILD)
    closeout = ao.run(world.intent_path, world.intent_sha, pins=world.pins)
    assert closeout["status"] == "INVALID_STOP", closeout
    assert closeout["child"]["max_descendants"] >= 1
    assert "descendant processes" in closeout["error"]


def test_timeout_kills_child_and_closes_without_retry(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    fake_child(monkeypatch, tmp_path, None)
    real = ao.supervise_child
    launches = []

    def short(command, **kwargs):
        launches.append(command)
        return real(command, **dict(kwargs, wall_seconds=0.5))

    monkeypatch.setattr(ao, "supervise_child", short)
    closeout = ao.run(world.intent_path, world.intent_sha, pins=world.pins)
    assert len(launches) == 1 and closeout["child_launches"] == 1
    assert closeout["status"] == "INVALID_STOP" and closeout["retry_authorized"] is False
    assert closeout["child"]["cause"] == "wall_timeout"
    assert closeout["child"]["termination"] in {"terminated", "killed"}
    assert closeout["child"]["confirmed_exit"] is True
    assert closeout["v4_tree_unchanged"] is True
    assert closeout["reads"] == "unknown"
    failure = json.loads((world.out / "failure.json").read_text())
    assert "failed or ambiguous audit child" in failure["error"]
    assert failure["retry_authorized"] is False
    assert not (world.out / "report.json").exists()
    assert not (world.out / ao.CHILD_RESULT).exists()
    assert world.supervisor_log.read_text().split().count("acquire") == 1
    with pytest.raises(FileExistsError):
        ao.run(world.intent_path, world.intent_sha, pins=world.pins)


def test_sigterm_to_parent_stops_child_and_closes_with_record(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    fake_child(monkeypatch, tmp_path, None)
    real = ao.supervise_child

    def interrupted(command, **kwargs):
        timer = threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGTERM))
        timer.start()
        try:
            return real(command, **kwargs)
        finally:
            timer.cancel()

    monkeypatch.setattr(ao, "supervise_child", interrupted)
    before = signal.getsignal(signal.SIGTERM)
    closeout = ao.run(world.intent_path, world.intent_sha, pins=world.pins)
    assert signal.getsignal(signal.SIGTERM) is before
    assert closeout["status"] == "INVALID_STOP" and closeout["interrupted_by_signal"] == "SIGTERM"
    assert closeout["child"]["cause"].startswith("watchdog_error: AttemptInterrupted")
    assert closeout["child"]["confirmed_exit"] is True
    failure = json.loads((world.out / "failure.json").read_text())
    assert failure["interrupted_by_signal"] == "SIGTERM" and failure["retry_authorized"] is False
    assert (world.out / "closeout.json").exists()
    assert world.supervisor_log.read_text().split().count("close") == 1
