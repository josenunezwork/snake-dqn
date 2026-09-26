"""Synthetic tests for the strict-challenge pilot-v1 controller (no model, game or checkpoint)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from research.task_aligned_challenger_20260924 import strict_pilot as sp

T0 = datetime(2026, 9, 26, 12, 0, tzinfo=timezone.utc)
DEADLINE = T0 + timedelta(hours=3)

FAKE_SUPERVISOR = b"""
CALLS = []
def capacity_environment(threads):
    CALLS.append(("env", threads))
    return {"OMP_NUM_THREADS": str(threads), "TORCH_NUM_INTEROP_THREADS": "1"}
def capacity_preflight(reserve_gib):
    CALLS.append(("preflight", reserve_gib))
    return {"available_gib": 64.0}
def acquire_all_slots(timeout_seconds=180.0):
    CALLS.append(("acquire",))
    return ["slot-a", "slot-b"]
def close_slots(handles):
    CALLS.append(("close", tuple(handles)))
"""


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write(path: Path, value) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
    path.write_bytes(payload)
    return _sha(payload)


@pytest.fixture
def world(tmp_path):
    """A fake repo, admission-v4, preregistration, supervisor and output root."""
    tmp_path = tmp_path.resolve()
    repo = tmp_path / "repo"
    for relative in sp.SOURCE_RELATIVE:
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# fake {relative}\n")
    (repo / "src").mkdir()
    (repo / "src" / "module.py").write_text("VALUE = 1\n")
    (repo / "configs").mkdir()
    (repo / "configs" / "default.yaml").write_text("seed: 1\n")
    v4 = tmp_path / "admission-v4"
    supervisor = tmp_path / "supervise.py"
    supervisor.write_bytes(FAKE_SUPERVISOR)
    manifest = {
        name: _sha((repo / name).read_bytes())
        for name in ("src/module.py", "configs/default.yaml", *sp.QUALIFIED_RESEARCH)
    }
    v4_sha = _write(
        v4 / "intent.json",
        {
            "source_sha256": {str(supervisor): _sha(FAKE_SUPERVISOR)},
            "producer": {"evaluator_source": {"source_manifest": manifest}},
        },
    )
    seal_sha = _write(v4 / "final-seal.json", {"sealed": True})
    report_sha = _write(
        v4 / sp.V4_SHAKEDOWN_REPORT_RELATIVE,
        {"status": "PASS", "counters": sp.SHAKEDOWN_COUNTERS},
    )
    (v4 / "run" / "heartbeat").mkdir(parents=True)
    prereg = tmp_path / "prereg.md"
    prereg.write_text("# pre-registration\n")
    pins = sp.Pins(
        v4_admission_root=v4,
        v4_intent_sha256=v4_sha,
        v4_final_seal_sha256=seal_sha,
        output_root=tmp_path / "study" / "pilot-v1",
        preregistration=prereg,
        supervisor=supervisor,
        repo=repo,
        python=sys.executable,
    )
    return {
        "pins": pins,
        "repo": repo,
        "v4": v4,
        "report_sha": report_sha,
        "supervisor_sha": _sha(FAKE_SUPERVISOR),
        "prereg_sha": _sha(prereg.read_bytes()),
        "manifest": manifest,
    }


def _intent(world, **overrides):
    pins = world["pins"]
    fields = {
        "pins": pins,
        "prepared_utc": T0.isoformat(),
        "deadline_utc": DEADLINE.isoformat(),
        "authorization_quote": "Try again",
        "authorization_utc": (T0 - timedelta(minutes=5)).isoformat(),
        "preregistration_sha256": world["prereg_sha"],
        "source_files": sp.hash_sources(pins),
        "src_tree": sp.src_tree_sha256(pins.repo),
        "git_commit": "0" * 40,
        "supervisor_sha256": world["supervisor_sha"],
        "shakedown_report_sha256": world["report_sha"],
    }
    fields.update(overrides)
    return sp.build_intent(**fields)


def _admit(world, **overrides):
    """Write the intent once under the fake output root; return (path, sha)."""
    intent = _intent(world, **overrides)
    root = world["pins"].output_root
    root.mkdir(parents=True)
    path = root / "intent.json"
    return path, sp._durable(path, intent)


def _counters(stage: str) -> dict[str, int]:
    episodes = sp.STAGE_EPISODES[stage]
    counters = dict.fromkeys(sp.SHAKEDOWN_COUNTERS, 0)
    counters["episodes"] = episodes
    for name in sp.EXACT_FRAME_COUNTERS:
        counters[name] = sp.HORIZON * episodes
    return counters


def _supervision(returncode: int = 0, **overrides) -> dict:
    row = {
        "cause": None,
        "termination": "natural_exit",
        "returncode": returncode,
        "confirmed_exit": True,
        "elapsed_seconds": 1.0,
        "max_descendants": 0,
    }
    row.update(overrides)
    return row


def write_development(stage_dir: Path, mode: str = "pass") -> int:
    producer = stage_dir / "producer"
    if mode == "stop":
        _write(producer / "stop.json", {"status": "STOP", "reason": "nonpositive_reference_mean"})
        _write(
            stage_dir / "physical-report.json",
            {"status": "FAIL", "counters": _counters("development")},
        )
        _write(stage_dir / "failure.json", {"status": "FAIL", "stage_id": "development"})
        return 1
    if mode == "crash":
        _write(stage_dir / "failure.json", {"status": "FAIL", "stage_id": "development"})
        return 1
    sha = _write(producer / "calibration.json", {"mde_by_mix": dict.fromkeys(sp.MIXES, 1.0)})
    counters = _counters("development")
    _write(stage_dir / "physical-report.json", {"status": "PASS", "counters": counters})
    _write(
        stage_dir / "report.json",
        {
            "status": "PASS",
            "stage_id": "development",
            "counters": counters,
            "details": {},
            "artifacts": [{"path": "producer/calibration.json", "sha256": sha}],
        },
    )
    return 0


def write_pilot(stage_dir: Path, status: str = "PASS", final_n: int = 40) -> int:
    producer = stage_dir / "producer"
    pilot_sha = _write(producer / "pilot.json", {"pairs": []})
    sizing_sha = _write(producer / "sizing.json", {"status": status, "final_n": final_n})
    counters = _counters("pilot")
    _write(stage_dir / "physical-report.json", {"status": "PASS", "counters": counters})
    _write(
        stage_dir / "report.json",
        {
            "status": "PASS",
            "stage_id": "pilot",
            "counters": counters,
            "details": {"status": status, "final_n": final_n},
            "artifacts": [
                {"path": "producer/pilot.json", "sha256": pilot_sha},
                {"path": "producer/sizing.json", "sha256": sizing_sha},
            ],
        },
    )
    return 0


@pytest.fixture
def fakes(monkeypatch):
    """Replace both launchers; record launches; forbid the final/serving producers."""
    from research.task_aligned_challenger_20260924 import public_artifacts

    calls = {"stages": [], "audit": 0, "forbidden": []}
    config = {"development": "pass", "pilot": ("PASS", 40), "audit": "PASS", "hook": None}

    for name in sp.FORBIDDEN_PRODUCERS:

        def forbidden(*args, _name=name, **kwargs):
            calls["forbidden"].append(_name)
            raise AssertionError("forbidden producer called: " + _name)

        monkeypatch.setattr(public_artifacts, name, forbidden)

    def launch_stage(intent, intent_path, intent_sha, stage, nonce, capacity):
        calls["stages"].append(stage)
        stage_dir = Path(intent["output_dir"]) / stage
        admitted = json.loads((Path(intent["output_dir"]) / "admitted.json").read_text())
        assert admitted["child_nonces"][stage] == nonce
        if config["hook"] is not None:
            config["hook"](stage)
        if stage == "development":
            return _supervision(write_development(stage_dir, config["development"]))
        return _supervision(write_pilot(stage_dir, *config["pilot"]))

    def launch_audit(intent, capacity):
        calls["audit"] += 1
        out = Path(intent["output_dir"]) / "audit"
        out.mkdir()
        if config["audit"] == "PASS":
            status, final_n = config["pilot"]
            outcome = config.get("audit_outcome") or (
                "DEVELOPMENT_STOP_NONPOSITIVE_REFERENCE"
                if config["development"] == "stop"
                else (
                    "PILOT_PASS_FINAL_NOT_AUTHORIZED"
                    if status == "PASS"
                    else "PILOT_STOP_INFEASIBLE_AT_FIXED_MDE"
                )
            )
            report = {
                "schema_version": 1,
                "status": "PASS",
                "root": intent["output_root"],
                "producer_outcome": outcome,
                "non_claims": {"retry_authorized": False},
            }
            _write(out / "report.json", report)
            return _supervision(0)
        _write(out / "failure.json", {"status": "FAIL"})
        return _supervision(1)

    monkeypatch.setattr(sp, "_launch_stage", launch_stage)
    monkeypatch.setattr(sp, "_launch_audit", launch_audit)
    return calls, config


def _run(world, **kwargs):
    path, sha = _admit(world)
    return sp.run(path, sha, pins=world["pins"], now=kwargs.pop("now", lambda: T0), **kwargs)


# ------------------------------------------------------------------------ intent


def test_intent_is_deterministic_and_fixed(world):
    first, second = _intent(world), _intent(world)
    assert first == second and sp.digest(first) == sp.digest(second)
    sp.validate_intent(first, world["pins"])
    assert first["science"]["candidate_sha256"] == sp.ORIGINAL_6102
    assert first["inputs"]["v4_intent"]["sha256"] == world["pins"].v4_intent_sha256
    assert first["retry_authorized"] is first["promotion_authorized"] is False
    assert first["final_bank_authorized"] is first["serving_authorized"] is False
    for mutate in (
        lambda i: i.update(retry_authorized=True),
        lambda i: i["caps"]["counters"]["pilot"].update(episodes=97),
        lambda i: i["science"].update(candidate_sha256="f" * 64),
        lambda i: i["audit"]["command"].append("--lenient"),
        lambda i: i.update(deadline_utc=(T0 + timedelta(hours=7)).isoformat()),
    ):
        tampered = _intent(world)
        mutate(tampered)
        with pytest.raises(ValueError):
            sp.validate_intent(tampered, world["pins"])


def test_caps_follow_the_declared_derivation():
    caps = sp.build_caps()
    dev, pilot = caps["counters"]["development"], caps["counters"]["pilot"]
    assert (dev["episodes"], pilot["episodes"]) == (48, 96)
    for name in sp.EXACT_FRAME_COUNTERS:
        assert (dev[name], pilot[name]) == (240000, 480000)
    for name in sp.FORCED_ZERO_COUNTERS:
        assert dev[name] == pilot[name] == 0
    assert (dev["checkpoint_loads"], pilot["checkpoint_loads"]) == (522, 1044)
    # Survival-dependent: bounded by the frame horizon, not the 12-episode sample.
    assert (dev["hero_transition_attempts"], pilot["hero_transition_attempts"]) == (240000, 480000)
    assert caps["counter_derivation"]["horizon_bounded"] == ["hero_transition_attempts"]
    assert dev["model_forwards"] == -(-197175 * 48 * 3 // 24)
    assert (caps["development_seconds"], caps["pilot_seconds"]) == (2400, 4800)
    assert sp.total_remaining_seconds(caps, sp.STAGES) == 2400 + 4800 + 900 + 120


def test_caps_are_accepted_by_physical_ledger(tmp_path):
    from research.task_aligned_challenger_20260924.physical import PhysicalLedger

    for stage in sp.STAGES:
        ledger = PhysicalLedger(
            tmp_path / stage, sp.build_caps()["counters"][stage], allowed_checkpoints=[]
        )
        ledger.finish("PASS")


def test_prepare_writes_once_from_committed_sources(world, monkeypatch):
    repo = world["repo"]
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q"], cwd=repo, check=True)
    subprocess.run([*git, "add", "-A"], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-qm", "fixture"], cwd=repo, check=True)
    kwargs = dict(
        deadline_utc=DEADLINE.isoformat(),
        authorization_quote="Try again",
        authorization_utc=(T0 - timedelta(minutes=1)).isoformat(),
        pins=world["pins"],
        now=lambda: T0,
    )
    path, sha = sp.prepare(**kwargs)
    intent = sp.load_intent(path, sha, world["pins"])
    assert intent["source"]["git_commit"] == sp._git(repo, "rev-parse", "HEAD")
    with pytest.raises(FileExistsError):
        sp.prepare(**kwargs)
    (repo / sp.SOURCE_RELATIVE[0]).write_text("# uncommitted edit\n")
    with pytest.raises(ValueError, match="not committed"):
        sp.prepare(
            **{
                **kwargs,
                "pins": sp.Pins(**{**world["pins"].__dict__, "output_root": repo.parent / "o2"}),
            }
        )


def test_source_tamper_is_refused_before_any_record(world, fakes):
    path, sha = _admit(world)
    (world["repo"] / sp.AUDIT_RELATIVE).write_text("# tampered audit\n")
    with pytest.raises(ValueError, match="byte identity"):
        sp.run(path, sha, pins=world["pins"], now=lambda: T0)
    assert not (world["pins"].output_root / "output").exists()
    assert fakes[0]["stages"] == []


def test_qualified_closure_binds_the_v4_manifest(world):
    repo, manifest = world["repo"], world["manifest"]
    assert sp.verify_qualified_closure(repo, manifest)["qualified_files"] == len(manifest)
    with pytest.raises(ValueError, match="differs from the qualified closure: src/module.py"):
        sp.verify_qualified_closure(repo, {**manifest, "src/module.py": "0" * 64})
    with pytest.raises(ValueError, match="lacks producer files"):
        sp.verify_qualified_closure(
            repo, {k: v for k, v in manifest.items() if not k.endswith("physical.py")}
        )
    (repo / "src" / "unqualified.py").write_text("X = 1\n")
    with pytest.raises(ValueError, match="unqualified python source in a bound tree"):
        sp.verify_qualified_closure(repo, manifest)


def test_config_drift_from_the_qualified_closure_is_refused_before_any_record(world, fakes):
    path, sha = _admit(world)
    (world["repo"] / "configs" / "default.yaml").write_text("seed: 2\n")
    with pytest.raises(ValueError, match="qualified closure: configs/default.yaml"):
        sp.run(path, sha, pins=world["pins"], now=lambda: T0)
    assert not (world["pins"].output_root / "output").exists()
    assert fakes[0]["stages"] == []


class _Supervisor:
    """Stand-in for the verified supervisor module with injectable refusals."""

    def __init__(self, fail: str | None = None):
        self.fail, self.calls = fail, []

    def capacity_environment(self, threads):
        return {"OMP_NUM_THREADS": str(threads), "TORCH_NUM_INTEROP_THREADS": "1"}

    def capacity_preflight(self, reserve_gib):
        self.calls.append("preflight")
        if self.fail == "preflight":
            raise RuntimeError("available RAM below the reserve")
        return {"available_gib": 64.0}

    def acquire_all_slots(self, timeout_seconds=180.0):
        self.calls.append("acquire")
        if self.fail == "acquire":
            raise TimeoutError("shared slots busy")
        return ["slot"]

    def close_slots(self, handles):
        self.calls.append("close")


@pytest.mark.parametrize("fail, error", [("preflight", RuntimeError), ("acquire", TimeoutError)])
def test_capacity_refusal_does_not_spend_the_attempt(world, fakes, monkeypatch, fail, error):
    supervisor = _Supervisor(fail)
    monkeypatch.setattr(sp, "load_verified_supervisor", lambda intent: supervisor)
    path, sha = _admit(world)
    with pytest.raises(error):
        sp.run(path, sha, pins=world["pins"], now=lambda: T0)
    assert not (world["pins"].output_root / "output").exists()
    assert fakes[0]["stages"] == [] and "close" not in supervisor.calls
    # The condition clears: the one attempt is still available and runs normally.
    supervisor.fail = None
    closeout = sp.run(path, sha, pins=world["pins"], now=lambda: T0)
    assert closeout["status"] == "PILOT_PASS_FINAL_NOT_AUTHORIZED"
    assert supervisor.calls.count("acquire") == 1 + (fail == "acquire")
    assert supervisor.calls[-1] == "close"


def test_existing_output_is_refused_before_touching_capacity(world, fakes, monkeypatch):
    supervisor = _Supervisor()
    monkeypatch.setattr(sp, "load_verified_supervisor", lambda intent: supervisor)
    path, sha = _admit(world)
    (world["pins"].output_root / "output").mkdir()
    with pytest.raises(FileExistsError):
        sp.run(path, sha, pins=world["pins"], now=lambda: T0)
    assert supervisor.calls == []


def test_deadline_that_cannot_fit_every_cap_is_refused(world, fakes):
    path, sha = _admit(world)
    late = DEADLINE - timedelta(seconds=2400 + 4800 + 900 + 120 - 1)
    with pytest.raises(ValueError, match="do not fit"):
        sp.run(path, sha, pins=world["pins"], now=lambda: late)
    assert not (world["pins"].output_root / "output").exists()


def test_pilot_is_not_launched_when_its_caps_no_longer_fit(world, fakes):
    calls, config = fakes
    clock = {"now": T0}
    config["hook"] = lambda stage: clock.update(now=DEADLINE - timedelta(seconds=5000))
    closeout = _run(world, now=lambda: clock["now"])
    assert calls["stages"] == ["development"] and calls["audit"] == 0
    assert (
        closeout["status"] == "INVALID_STOP" and "no longer fit before pilot" in closeout["error"]
    )
    assert not (world["pins"].output_root / "output" / "pilot").exists()


# ---------------------------------------------------------------------- outcomes


@pytest.mark.parametrize(
    "pilot, expected",
    [
        (("PASS", 40), "PILOT_PASS_FINAL_NOT_AUTHORIZED"),
        (("PASS", 120), "PILOT_PASS_FINAL_NOT_AUTHORIZED"),
        (("STOP", 121), "PILOT_STOP_INFEASIBLE_AT_FIXED_MDE"),
        (("PASS", 150), "INVALID_STOP"),
        (("STOP", 60), "INVALID_STOP"),
    ],
)
def test_pilot_outcomes_are_classified_and_audited(world, fakes, pilot, expected):
    calls, config = fakes
    config["pilot"] = pilot
    closeout = _run(world)
    assert calls["stages"] == ["development", "pilot"]
    assert closeout["status"] == expected and closeout["producer_outcome"] == expected
    assert calls["audit"] == (0 if expected == "INVALID_STOP" else 1)
    assert closeout["retry_authorized"] is False and closeout["final_bank_run"] is False
    assert closeout["promotion_authority"] is False and calls["forbidden"] == []
    assert closeout["v4_tree_unchanged"] is True
    saved = json.loads((world["pins"].output_root / "output" / "closeout.json").read_text())
    assert saved["status"] == expected
    supervisor = sys.modules["strict_pilot_supervisor_helpers"]
    assert supervisor.CALLS.count(("acquire",)) == 1
    assert supervisor.CALLS[-1] == ("close", ("slot-a", "slot-b"))


def test_development_stop_prevents_pilot(world, fakes):
    calls, config = fakes
    config["development"] = "stop"
    closeout = _run(world)
    assert calls["stages"] == ["development"] and calls["audit"] == 1
    assert closeout["status"] == "DEVELOPMENT_STOP_NONPOSITIVE_REFERENCE"
    assert not (world["pins"].output_root / "output" / "pilot").exists()


def test_development_failure_prevents_pilot_and_audit(world, fakes):
    calls, config = fakes
    config["development"] = "crash"
    closeout = _run(world)
    assert calls["stages"] == ["development"] and calls["audit"] == 0
    assert closeout["status"] == "INVALID_STOP" and closeout["unaudited_producer_outcome"] is None


def test_audit_failure_withholds_the_scientific_outcome(world, fakes):
    calls, config = fakes
    config["audit"] = "FAIL"
    closeout = _run(world)
    assert closeout["status"] == sp.AUDIT_FAILED and closeout["audited"] is False
    assert closeout["unaudited_producer_outcome"] == "PILOT_PASS_FINAL_NOT_AUTHORIZED"
    assert closeout["scientific_outcome"] is None


def test_audit_disagreeing_on_the_outcome_withholds_it(world, fakes):
    calls, config = fakes
    config["audit_outcome"] = "PILOT_STOP_INFEASIBLE_AT_FIXED_MDE"
    closeout = _run(world)
    assert closeout["status"] == sp.AUDIT_FAILED and closeout["audited"] is False
    assert closeout["unaudited_producer_outcome"] == "PILOT_PASS_FINAL_NOT_AUTHORIZED"


def test_v4_snapshot_mutation_is_detected(world, fakes):
    calls, config = fakes
    config["hook"] = lambda stage: (world["v4"] / "run" / "heartbeat" / "new.json").write_text("{}")
    closeout = _run(world)
    assert closeout["status"] == "INVALID_STOP" and closeout["v4_tree_unchanged"] is False
    assert "admission-v4 tree changed" in closeout["error"] and calls["audit"] == 0


def test_second_run_is_refused_and_first_closeout_is_kept(world, fakes):
    path, sha = _admit(world)
    first = sp.run(path, sha, pins=world["pins"], now=lambda: T0)
    closeout = world["pins"].output_root / "output" / "closeout.json"
    before = closeout.read_bytes()
    with pytest.raises(FileExistsError):
        sp.run(path, sha, pins=world["pins"], now=lambda: T0)
    assert closeout.read_bytes() == before and first["child_launches"] == 3
    assert fakes[0]["stages"] == ["development", "pilot"]


def test_supervise_child_times_out_and_kills_the_group(tmp_path):
    with (tmp_path / "log").open("x") as log:
        result = sp.supervise_child(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            cwd=tmp_path,
            env=dict(os.environ),
            log=log,
            wall_seconds=0.3,
            rss_limit_bytes=8 * 1024**3,
            available_floor_bytes=0,
            poll_seconds=0.05,
            term_grace_seconds=2.0,
        )
    assert result["cause"] == "wall_timeout" and result["confirmed_exit"] is True
    assert not sp.clean_exit(result, 0.3)


def test_timeout_is_invalid_stop_without_retry(world, fakes, monkeypatch):
    calls, config = fakes

    def timed_out(intent, intent_path, intent_sha, stage, nonce, capacity):
        calls["stages"].append(stage)
        return _supervision(
            -15, cause="wall_timeout", termination="terminated", elapsed_seconds=2401
        )

    monkeypatch.setattr(sp, "_launch_stage", timed_out)
    closeout = _run(world)
    assert closeout["status"] == "INVALID_STOP" and closeout["retry_authorized"] is False
    assert calls["stages"] == ["development"] and calls["audit"] == 0
    assert closeout["child_launches"] == 1


# ------------------------------------------------------------------- stage child


@pytest.fixture
def child_world(world, monkeypatch):
    """An admitted output tree as the run parent leaves it just before a child launch."""
    import contextlib
    import types

    from research.task_aligned_challenger_20260924.physical import PhysicalLedger

    path, sha = _admit(world)
    out = world["pins"].output_root / "output"
    out.mkdir()
    _write(out / "started.json", {"pid": os.getppid()})
    nonce = "a" * 32
    _write(out / "admitted.json", {"child_nonces": {"development": nonce, "pilot": "b" * 32}})
    stage_dir = out / "development"
    stage_dir.mkdir()
    _write(stage_dir / "started.json", {"stage_id": "development"})
    (stage_dir / "child.log").write_text("")
    producers = types.SimpleNamespace(
        build_final_request=None, run_serving=None, assemble_serving_bundle=None
    )
    # No test file can hash to ORIGINAL 6102, so the real stream hash is aliased for
    # exactly the fixture's untampered candidate bytes; any other bytes hash truly.
    real_stream_sha256 = sp.stream_sha256
    candidate_bytes = b"fake candidate checkpoint"
    incumbent_bytes = b"fake incumbent checkpoint"
    capture = world["pins"].output_root.parent / "capture"
    capture.mkdir(parents=True)
    snapshots = {
        "candidate": (sp.ORIGINAL_6102, capture / f"{sp.ORIGINAL_6102}.pth"),
        "incumbent": (_sha(incumbent_bytes), capture / f"{_sha(incumbent_bytes)}.pth"),
    }
    snapshots["candidate"][1].write_bytes(candidate_bytes)
    snapshots["incumbent"][1].write_bytes(incumbent_bytes)

    def stream_sha256(file):
        digest, size = real_stream_sha256(file)
        return (sp.ORIGINAL_6102 if digest == _sha(candidate_bytes) else digest), size

    monkeypatch.setattr(sp, "stream_sha256", stream_sha256)
    resolved = {
        "producer": {
            "candidate": {"sha256": snapshots["candidate"][0]},
            "incumbent": {"sha256": snapshots["incumbent"][0]},
            "evaluator_source": {"source_manifest": world["manifest"]},
        }
    }
    carried = {"specs": {sha: ["checkpoint", str(file)] for sha, file in snapshots.values()}}
    monkeypatch.setattr(sp, "_load_carried", lambda intent: (resolved, carried, set()))
    monkeypatch.setattr(sp, "_configure_torch", lambda caps: None)
    monkeypatch.setattr(sp, "_producer_module", lambda: producers)
    monkeypatch.setattr(sp, "verify_sources", lambda *args, **kwargs: {})
    monkeypatch.setattr(PhysicalLedger, "instrument", lambda self: contextlib.nullcontext())
    return {
        "path": path,
        "sha": sha,
        "nonce": nonce,
        "stage_dir": stage_dir,
        "producers": producers,
        "snapshots": snapshots,
        "resolved": resolved,
        "resolved_specs": carried["specs"],
    }


def _fake_development(producers):
    def run_development(resolved, inputs, out, ledger):
        ledger.charge_many(_counters("development"))
        path = out / "calibration.json"
        value = {"mde_by_mix": dict.fromkeys(sp.MIXES, 1.0), "absolute_delta_ni": 0.5}
        sha = _write(path, value)
        return {"artifact": {"path": str(path), "sha256": sha}, "value": value}

    return run_development


def test_stage_child_writes_a_report_the_parent_classifies_as_pass(world, child_world):
    child_world["producers"].run_development = _fake_development(child_world["producers"])
    code = sp.stage_child(
        "development",
        child_world["path"],
        child_world["sha"],
        child_world["nonce"],
        pins=world["pins"],
    )
    stage_dir = child_world["stage_dir"]
    assert code == 0, (stage_dir / "failure.json").read_text()
    report = json.loads((stage_dir / "report.json").read_text())
    assert report["status"] == "PASS" and report["counters"]["episodes"] == 48
    paths = {row["path"] for row in report["artifacts"]}
    assert {"producer/calibration.json", "physical-report.json", "physical-events.jsonl"} <= paths
    intent = json.loads(child_world["path"].read_text())
    assert sp.classify_stage("development", _supervision(0), stage_dir, intent) == "PASS"
    checked = report["evidence"]["checkpoints_verified_before_and_after"]
    assert checked["candidate_sha256"] == sp.ORIGINAL_6102
    assert set(checked["snapshot_bytes_by_sha256"]) == set(child_world["resolved_specs"])


def _must_not_run(resolved, inputs, out, ledger):
    raise AssertionError("the producer must not run")


def _child_fails(world, child_world, fragment: str) -> dict:
    code = sp.stage_child(
        "development",
        child_world["path"],
        child_world["sha"],
        child_world["nonce"],
        pins=world["pins"],
    )
    stage_dir = child_world["stage_dir"]
    failure = json.loads((stage_dir / "failure.json").read_text())
    assert code == 1 and fragment in failure["error"], failure["error"]
    assert not (stage_dir / "report.json").exists()
    intent = json.loads(child_world["path"].read_text())
    assert sp.classify_stage("development", _supervision(1), stage_dir, intent) == "INVALID_STOP"
    return failure


def test_stage_child_refuses_a_tampered_snapshot_before_any_load(world, child_world):
    child_world["producers"].run_development = _must_not_run
    child_world["snapshots"]["candidate"][1].write_bytes(b"some other model")
    _child_fails(world, child_world, "snapshot bytes differ from their sha256")
    # Refused before the ledger exists: nothing was charged or instrumented.
    assert not (child_world["stage_dir"] / "physical-report.json").exists()


def test_stage_child_refuses_a_candidate_that_is_not_6102(world, child_world):
    child_world["producers"].run_development = _must_not_run
    child_world["resolved"]["producer"]["candidate"]["sha256"] = "f" * 64
    _child_fails(world, child_world, "resolved candidate is not ORIGINAL 6102")
    assert not (child_world["stage_dir"] / "physical-report.json").exists()


def test_stage_child_detects_a_snapshot_changed_during_the_stage(world, child_world):
    run_development = _fake_development(child_world["producers"])

    def swap_then_run(resolved, inputs, out, ledger):
        child_world["snapshots"]["incumbent"][1].write_bytes(b"swapped mid-stage")
        return run_development(resolved, inputs, out, ledger)

    child_world["producers"].run_development = swap_then_run
    _child_fails(world, child_world, "snapshot bytes differ from their sha256")


def test_stage_child_refuses_drift_from_the_qualified_closure(world, child_world):
    child_world["producers"].run_development = _must_not_run
    manifest = child_world["resolved"]["producer"]["evaluator_source"]["source_manifest"]
    manifest["configs/default.yaml"] = "0" * 64
    _child_fails(world, child_world, "differs from the qualified closure: configs/default.yaml")


def test_stage_child_blocks_final_and_serving_producers(world, child_world):
    producers = child_world["producers"]

    def sneaky(resolved, inputs, out, ledger):
        producers.build_final_request({})

    producers.run_development = sneaky
    code = sp.stage_child(
        "development",
        child_world["path"],
        child_world["sha"],
        child_world["nonce"],
        pins=world["pins"],
    )
    failure = json.loads((child_world["stage_dir"] / "failure.json").read_text())
    assert code == 1 and "forbidden producer entry point: build_final_request" in failure["error"]
    assert failure["retry_authorized"] is False
    assert not (child_world["stage_dir"] / "report.json").exists()


def test_stage_child_refuses_a_wrong_nonce_without_writing(world, child_world):
    code = sp.stage_child(
        "development", child_world["path"], child_world["sha"], "c" * 32, pins=world["pins"]
    )
    assert code == 1 and sorted(p.name for p in child_world["stage_dir"].iterdir()) == [
        "child.log",
        "started.json",
    ]


# -------------------------------------------------------------- cross-lane contract


def _as_controller_stage(stage_dir: Path, stage: str, passed: bool) -> None:
    """Re-shape an audit-lane synthetic stage the way stage_child and PhysicalLedger write it."""
    for name in ("report.json", "failure.json", "physical-report.json"):
        if (stage_dir / name).exists():
            (stage_dir / name).unlink()
    counters = _counters(stage)
    physical = {
        "schema_version": 1,
        "counters": counters,
        "caps": sp.build_caps()["counters"][stage],
        "status": "PASS" if passed else "FAIL",
        "error": None,
    }
    _write(stage_dir / "physical-report.json", physical)
    if not passed:
        _write(
            stage_dir / "failure.json", {"schema_version": 1, "stage_id": stage, "status": "FAIL"}
        )
        return
    details = {}
    if stage == "pilot":
        sizing = json.loads((stage_dir / "producer" / "sizing.json").read_text())
        details = {"status": sizing["status"], "final_n": sizing["final_n"]}
    report = {
        "schema_version": 1,
        "stage_id": stage,
        "status": "PASS",
        "counters": counters,
        "details": details,
        "artifacts": sp._stage_artifacts(stage_dir),
    }
    _write(stage_dir / "report.json", report)


@pytest.mark.parametrize(
    "offsets, scale, expected",
    [
        ({}, {}, "PILOT_PASS_FINAL_NOT_AUTHORIZED"),
        ({}, {"frozen": 2.0}, "PILOT_STOP_INFEASIBLE_AT_FIXED_MDE"),
        ({"scripted": -5.0}, {}, "DEVELOPMENT_STOP_NONPOSITIVE_REFERENCE"),
    ],
)
def test_controller_and_real_audit_agree_on_one_tree(tmp_path, offsets, scale, expected):
    """The controller's classifier and the real isolated audit reach the same outcome."""
    from dataclasses import replace

    from tests import test_strict_pilot_audit as lane

    root = lane.build(tmp_path, offsets=offsets, scale=scale)
    intent = {"caps": sp.build_caps()}
    stop = expected.startswith("DEVELOPMENT")
    development = root / "output" / "development"
    _as_controller_stage(development, "development", not stop)
    outcome = sp.classify_stage("development", _supervision(1 if stop else 0), development, intent)
    if not stop:
        assert outcome == "PASS"
        pilot = root / "output" / "pilot"
        _as_controller_stage(pilot, "pilot", True)
        outcome = sp.classify_stage("pilot", _supervision(0), pilot, intent)
    assert outcome == expected
    pins = replace(
        sp.DEFAULT_PINS,
        repo=Path(sp.__file__).resolve().parents[2],
        python=sys.executable,
        output_root=root,
    )
    command = sp.audit_command(pins)
    assert command[1] == "-I" and command[-1] == str(root / "output" / "audit")
    done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    audit_dir, caps = root / "output" / "audit", intent["caps"]
    supervision = _supervision(done.returncode)
    assert sp.audit_passed(supervision, audit_dir, caps, expected, str(root))
    assert not sp.audit_passed(supervision, audit_dir, caps, "INVALID_STOP", str(root))
    assert not sp.audit_passed(supervision, audit_dir, caps, expected, str(tmp_path))
    assert sp.final_status(expected, True, True) == expected
