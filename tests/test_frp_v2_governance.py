"""FRP-v2 Stage 0 governance seams (review round 1): the ratification, the attempt rule
(guard reruns vs the one mechanical recovery), the fidelity gate before training, the shard
deadline and time box, the campaign registration, the wall-time projection and the
``safety`` exploration filter.

Every episode runner and training run is fatal here; nothing touches the real artifact root,
the shared slot locks or the power/lid/thermal readers (all are monkeypatched).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from research.frp_v2_20261004 import (
    analysis,
    common,
    evaluate,
    fidelity,
    namespaces,
    ratify,
    spec,
    supervise,
    train_driver,
)
from src.training import explore_filter as ef
from src.training import gate_world as gw

OK_STATE = {
    "utc": "t",
    "ac_power": True,
    "lid_open": True,
    "power_ok": True,
    "thermal_reasons": [],
    "thermal_ok": True,
    "ok": True,
}


@pytest.fixture(autouse=True)
def runners_fatal(monkeypatch):
    from src.core import game_config
    from src.scripts import apex_train, tournament_eval
    from src.simd_env import eval_engine

    previous = game_config._current_config

    def boom(*_args, **_kwargs):
        raise AssertionError("an episode runner, training run or real guard was called")

    monkeypatch.setattr(tournament_eval, "rollout", boom)
    monkeypatch.setattr(eval_engine, "run_simd_eval", boom)
    monkeypatch.setattr(apex_train, "train_apex", boom)
    monkeypatch.setattr(common, "acquire_slots", boom)
    monkeypatch.setattr(common, "on_ac_power", boom)
    monkeypatch.setattr(common, "lid_open", boom)
    monkeypatch.setattr(common, "guard_state", boom)
    yield
    game_config._current_config = previous


# ----------------------------------------------------------------- attempt rule
def _result(directory: Path, **row: Any) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "result.json").write_text(json.dumps(row))


def test_attempt_rule_guard_reruns_and_one_recovery(tmp_path):
    base = tmp_path / "run"
    status = common.run_attempt_status
    assert common.next_attempt_dir(base, status) == (base, "first")
    _result(base, status="guard_stopped")
    assert common.next_attempt_dir(base, status) == (base / "recovery-1", "guard_rerun")
    _result(base / "recovery-1", status="guard_stopped")
    assert common.next_attempt_dir(base, status)[1] == "guard_rerun"
    _result(base / "recovery-2", status="failed")
    with pytest.raises(common.AttemptRefused, match="--recovery"):
        common.next_attempt_dir(base, status)
    assert common.next_attempt_dir(base, status, recovery=True) == (
        base / "recovery-3",
        "recovery",
    )
    _result(base / "recovery-3", status="guard_stopped")  # guard stop after the recovery
    assert common.next_attempt_dir(base, status)[1] == "guard_rerun"
    _result(base / "recovery-4", status="failed")
    summary = common.attempt_summary(base, status)
    assert summary["killed"] and summary["non_guard_failures"] == 2
    with pytest.raises(common.AttemptRefused, match="KILL"):
        common.next_attempt_dir(base, status, recovery=True)


def test_attempt_rule_refuses_ok_running_and_the_attempt_cap(tmp_path, monkeypatch):
    base = tmp_path / "run"
    _result(base, status="ok")
    with pytest.raises(common.AttemptRefused, match="already ok"):
        common.next_attempt_dir(base, common.run_attempt_status)
    other = tmp_path / "other"
    other.mkdir()
    (other / "intent.json").write_text(json.dumps({"driver_pid": os.getppid()}))
    assert common.run_attempt_status(other) == "running"
    with pytest.raises(common.AttemptRefused, match="still running"):
        common.next_attempt_dir(other, common.run_attempt_status)
    (other / "intent.json").write_text(json.dumps({"driver_pid": 2**22 + 12345}))
    assert common.run_attempt_status(other) == "incomplete"
    capped = tmp_path / "capped"
    _result(capped, status="guard_stopped")
    for i in range(1, spec.MAX_ATTEMPTS):
        _result(capped / f"recovery-{i}", status="guard_stopped")
    with pytest.raises(common.AttemptRefused, match="limit"):
        common.next_attempt_dir(capped, common.run_attempt_status)


def test_check_attempt_status_reads_guard_stops(tmp_path):
    _result(tmp_path / "a", **{"pass": True})
    _result(tmp_path / "b", **{"pass": False, "guard_stopped": True})
    _result(tmp_path / "c", **{"pass": False})
    assert [common.check_attempt_status(tmp_path / k) for k in "abc"] == [
        "ok",
        "guard_stopped",
        "failed",
    ]


# ----------------------------------------------------------------- ratification
@pytest.fixture
def clean_checkout(monkeypatch):
    monkeypatch.setattr(common, "git_state", lambda: {"commit": "c0ffee", "dirty_paths": ""})
    monkeypatch.setattr(common, "code_dirty_paths", lambda: [])


def test_ratification_write_load_and_bindings(tmp_path, clean_checkout, monkeypatch):
    acks = list(spec.RATIFICATION_ACKS)
    with pytest.raises(ratify.RatificationError, match="no ratification"):
        ratify.load_ratification(tmp_path)
    with pytest.raises(ratify.RatificationError, match="missing"):
        ratify.write_ratification("owner", "route", acks[:-1], root=tmp_path)
    with pytest.raises(ratify.RatificationError, match="--by"):
        ratify.write_ratification(" ", "route", acks, root=tmp_path)
    path = ratify.write_ratification("owner", "route", acks, root=tmp_path)
    assert path == tmp_path / "c0ffee.json"
    doc = ratify.load_ratification(tmp_path)
    assert doc["exploration_filter"] == "route" and doc["sha256"] == common.sha256_file(path)
    assert set(doc["acknowledgements"]) == set(acks)
    record = ratify.ratification_record(doc)
    assert record["commit"] == "c0ffee" and record["by"] == "owner"
    with pytest.raises(FileExistsError):
        ratify.write_ratification("owner", "route", acks, root=tmp_path)
    # A new commit needs its own ratification, with the same filter.
    monkeypatch.setattr(common, "git_state", lambda: {"commit": "beef", "dirty_paths": ""})
    with pytest.raises(ratify.RatificationError, match="no ratification"):
        ratify.load_ratification(tmp_path)
    with pytest.raises(ratify.RatificationError, match="made once"):
        ratify.write_ratification("owner", "safety", acks, root=tmp_path)
    ratify.write_ratification("owner", "route", acks, root=tmp_path)
    # protocol.md must be the ratified one.
    monkeypatch.setattr(common, "sha256_file", lambda p: "0" * 64)
    with pytest.raises(ratify.RatificationError, match="protocol"):
        ratify.load_ratification(tmp_path)


def test_ratification_refuses_a_dirty_checkout_and_after_the_time_box(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "git_state", lambda: {"commit": "c0ffee", "dirty_paths": ""})
    monkeypatch.setattr(common, "code_dirty_paths", lambda: [" M src/game/ai_snake.py"])
    with pytest.raises(ratify.RatificationError, match="not clean"):
        ratify.write_ratification("o", "route", spec.RATIFICATION_ACKS, root=tmp_path)
    monkeypatch.setattr(common, "code_dirty_paths", lambda: [])
    monkeypatch.setattr(spec, "TIME_BOX_END_UTC", "2020-01-01T00:00:00+00:00")
    with pytest.raises(ratify.RatificationError, match="time box"):
        ratify.write_ratification("o", "route", spec.RATIFICATION_ACKS, root=tmp_path)
    with pytest.raises(ratify.RatificationError, match="time box"):
        ratify.load_ratification(tmp_path)


def test_time_box_refusal():
    end = spec.time_box_end()
    assert common.time_box_refusal(end - timedelta(seconds=1)) is None
    assert "time box" in common.time_box_refusal(end)


# ----------------------------------------------------------------- fidelity gate for training
def _fidelity_root(tmp_path: Path, explore_filter: str = "route", **override: Any) -> Path:
    root = tmp_path / "fidelity"
    for check in fidelity.CHECKS:
        directory = root / check
        directory.mkdir(parents=True)
        intent = {
            "git": {"commit": "c0ffee"},
            "step0": {"sha256": "s0"},
            "training_exclusions": {"sha256": "ex"},
            "exploration_filter": explore_filter,
            "ratification": {"sha256": "r"},
        }
        (directory / "intent.json").write_text(json.dumps(intent))
        result: Dict[str, Any] = {"pass": True}
        if check.startswith("hazard-"):
            result["wall_projection"] = {"projected_seconds": 2000.0, "exceeds_cap": False}
        result.update(override.get(check, {}))
        (directory / "result.json").write_text(json.dumps(result))
    return root


STEP0 = {"checkpoint": {"sha256": "s0", "path": "/nonexistent/step0.pth"}}
REPORT = {"training_exclusions": {"sha256": "ex", "path": "/nonexistent/ex.json"}}


def test_fidelity_problems_match_inputs_and_the_ratified_filter(tmp_path):
    snapshot = fidelity.verdict_snapshot(_fidelity_root(tmp_path))
    assert snapshot["stage0_fidelity"] == "PASS"
    assert (
        fidelity.fidelity_problems(snapshot, STEP0, REPORT, {"exploration_filter": "route"}) == []
    )
    problems = fidelity.fidelity_problems(
        snapshot, {"checkpoint": {"sha256": "other"}}, REPORT, {"exploration_filter": "safety"}
    )
    assert len([p for p in problems if "step-0" in p]) == len(fidelity.CHECKS)
    assert sorted(p.split(":")[0] for p in problems if "filter" in p) == sorted(
        fidelity.FILTER_CHECKS
    )
    assert snapshot["wall_projection"]["C"]["projected_seconds"] == 2000.0


def _preflight_inputs(monkeypatch, root: Path, explore_filter: str = "route") -> None:
    from research.frp_v2_20261004 import rescale

    monkeypatch.setattr(
        ratify,
        "load_ratification",
        lambda *a, **k: {
            "exploration_filter": explore_filter,
            "path": "r.json",
            "sha256": "r",
            "commit": "c0ffee",
            "by": "owner",
        },
    )
    monkeypatch.setattr(rescale, "load_step0", lambda *a, **k: STEP0)
    monkeypatch.setattr(namespaces, "load_namespace_report", lambda *a, **k: REPORT)
    monkeypatch.setattr(spec, "pool_paths", lambda *a, **k: ())


def test_training_preflight_requires_fidelity_pass(tmp_path, monkeypatch):
    out = tmp_path / "train" / "arm-C" / "seed-0"
    root = _fidelity_root(tmp_path, **{"f4": {"pass": False}})
    _preflight_inputs(monkeypatch, root)
    with pytest.raises(RuntimeError, match="NOT_PASSED"):
        train_driver.preflight("C", 0, out, fidelity_root=root)
    good = _fidelity_root(tmp_path / "good")
    inputs = train_driver.preflight("C", 0, out, fidelity_root=good)
    assert inputs["fidelity"]["stage0_fidelity"] == "PASS"
    _preflight_inputs(monkeypatch, good, explore_filter="safety")
    with pytest.raises(RuntimeError, match="ratified"):
        train_driver.preflight("C", 0, out, fidelity_root=good)
    over = _fidelity_root(
        tmp_path / "over",
        **{"hazard-M": {"wall_projection": {"projected_seconds": 9000.0, "exceeds_cap": True}}},
    )
    _preflight_inputs(monkeypatch, over)
    train_driver.preflight("C", 0, out, fidelity_root=over)
    with pytest.raises(RuntimeError, match="wall cap"):
        train_driver.preflight("M", 0, out, fidelity_root=over)


def test_training_preflight_requires_the_ratification(tmp_path, monkeypatch):
    def refuse(*_a, **_k):
        raise ratify.RatificationError("no ratification for commit x")

    monkeypatch.setattr(ratify, "load_ratification", refuse)
    with pytest.raises(ratify.RatificationError):
        train_driver.preflight("C", 0, tmp_path / "x", fidelity_root=tmp_path)


# ----------------------------------------------------------------- guard stops in training
def _fake_run_one(monkeypatch, outcomes: List[Dict[str, Any]], tmp_path: Path):
    """run_one with preflight, slots and the child faked; ``outcomes`` drive the children."""
    from research.frp_v2_20261004 import supervise as sup

    calls = []

    def preflight(arm, seed, out, **_k):
        assert not out.exists()
        return {
            "step0": {"checkpoint": {"path": str(tmp_path / "s0.pth"), "sha256": "s0"}},
            "exclusions": {"path": str(tmp_path / "ex.json"), "sha256": "0" * 64},
            "ratification": {
                "exploration_filter": "route",
                "path": "r",
                "sha256": "r",
                "commit": "c",
                "by": "o",
            },
            "fidelity": {"stage0_fidelity": "PASS"},
            "wall_projection": {},
        }

    @contextlib.contextmanager
    def slots(count, timeout):
        yield OK_STATE

    def supervised(cmd, *, log_path, stop_file, **_k):
        calls.append(str(log_path.parent))
        return outcomes[len(calls) - 1]

    (tmp_path / "s0.pth").write_bytes(b"step0")
    monkeypatch.setattr(train_driver, "preflight", preflight)
    monkeypatch.setattr(common, "guarded_slots", slots)
    monkeypatch.setattr(sup, "run_supervised", supervised)
    monkeypatch.setattr(spec, "TRAIN_ROOT", tmp_path / "train")
    return calls


def _outcome(stop=None, code=1):
    return {"returncode": code, "stop_reason": stop, "guard_events": [], "polls": 1}


def test_guard_stop_is_not_a_failure_and_run_all_reruns_it(tmp_path, monkeypatch):
    calls = _fake_run_one(
        monkeypatch, [_outcome("power: ac_power=False lid_open=True"), _outcome()], tmp_path
    )
    monkeypatch.setattr(spec, "RUN_ORDER", (("C", 0),))
    assert train_driver.run_all() == 1  # the rerun failed (no summary): stop, no auto-recovery
    base = spec.train_dir("C", 0)
    assert calls == [str(base), str(base / "recovery-1")]
    first = json.loads((base / "result.json").read_text())
    second = json.loads((base / "recovery-1" / "result.json").read_text())
    assert first["status"] == "guard_stopped" and second["status"] == "failed"
    assert second["attempt_kind"] == "guard_rerun"
    intent = json.loads((base / "recovery-1" / "intent.json").read_text())
    assert intent["driver_pid"] == os.getpid() and "guard-stopped" in intent["attempt_rule"]
    assert train_driver.main(["run", "--arm", "C", "--seed", "0"]) == 2  # needs --recovery


def test_extend_uses_the_attempt_rule(tmp_path, monkeypatch):
    calls = _fake_run_one(monkeypatch, [_outcome("thermal: not ok"), _outcome()], tmp_path)
    monkeypatch.setattr(spec, "SEEDS", (0,))
    base = spec.train_dir("M", 0)
    _result(base, status="ok", marks={str(spec.MAX_UPDATES): {"path": str(tmp_path / "s0.pth")}})
    summary = tmp_path / "p2.json"
    summary.write_text(json.dumps({"decision": {"status": "EXTEND_ONCE", "cell": "M@60000"}}))
    assert train_driver.extend("M", summary) == 1
    ext = train_driver.extension_dir("M", 0)
    assert calls == [str(ext), str(ext / "recovery-1")]
    meta = json.loads((ext / "checkpoint_metadata.json").read_text())
    assert meta["extension_semantics"] == spec.EXTENSION_SEMANTICS


def test_supervisor_does_not_blame_the_guard_for_a_child_that_exited(tmp_path):
    class Child:
        pid = 1

        def __init__(self):
            self.polls = 0

        def poll(self):
            self.polls += 1
            return None if self.polls == 1 else 0  # exits during the first sleep

        def wait(self, timeout=None):
            return 0

    readings = []

    def guard():
        readings.append(1)
        return {**OK_STATE, "power_ok": False, "ac_power": False}

    outcome = supervise.run_supervised(
        ["x"],
        log_path=tmp_path / "log",
        stop_file=tmp_path / "STOP",
        guard=guard,
        popen=lambda *a, **k: Child(),
        sleep=lambda s: None,
        clock=iter(range(100)).__next__,
        caffeinate=False,
    )
    assert outcome["stop_reason"] is None and readings == [] and not (tmp_path / "STOP").exists()


# ----------------------------------------------------------------- shards: deadline, time box
def test_effective_deadline_caps_at_the_time_box_and_refuses_after_it():
    end = spec.time_box_end()
    later = end + timedelta(hours=5)
    assert evaluate.effective_deadline(later, smoke=False, now=end - timedelta(hours=1)) == (
        end,
        None,
    )
    soon = end - timedelta(hours=2)
    assert evaluate.effective_deadline(soon, False, now=end - timedelta(hours=3))[0] == soon
    assert "time box" in evaluate.effective_deadline(later, False, now=end)[1]
    assert "needs --deadline-utc" in evaluate.effective_deadline(None, False)[1]
    assert evaluate.effective_deadline(None, True) == (None, None)


def test_shard_refuses_a_spent_deadline_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ratify,
        "load_ratification",
        lambda *a, **k: {
            "exploration_filter": "route",
            "path": "r",
            "sha256": "r",
            "commit": "c",
            "by": "o",
        },
    )
    past = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    out = tmp_path / "shard-0"
    args = evaluate.parse_args(
        ["run", "--phase", "1", "--shard", "0", "--out", str(out), "--deadline-utc", past]
    )
    assert evaluate.run_shard(args) == 2
    assert not out.exists()


def test_first_unit_budget():
    units = [
        evaluate.Unit("a", "h", 0, "frozen", (1,) * 8, 5000),
        evaluate.Unit("b", "h", 0, "frozen", (1,) * 4, 10000),
    ]
    assert evaluate.first_unit_budget(units) == 240.0
    assert evaluate.first_unit_budget([]) == 0.0


# ----------------------------------------------------------------- campaign registration
def test_campaign_registration(tmp_path):
    ledger = tmp_path / "campaign.json"
    ledger.write_text(json.dumps({"other": 1}))
    with pytest.raises(ValueError, match="no 'training_bet_frp_v2'"):
        namespaces.campaign_registration(ledger)
    ledger.write_text(json.dumps({"training_bet_frp_v2": {"status": "DECIDED_BUILDING"}}))
    with pytest.raises(ValueError, match="does not register"):
        namespaces.campaign_registration(ledger)
    entry = {"status": "DECIDED_BUILDING", **namespaces.campaign_fragment()}
    ledger.write_text(json.dumps({"training_bet_frp_v2": entry}))
    row = namespaces.campaign_registration(ledger)
    assert row["domains_registered"] == list(spec.FRP_DOMAINS) and row["sha256"]
    assert namespaces.build(tmp_path / "ns", campaign=tmp_path / "missing.json") == 2
    assert not (tmp_path / "ns").exists()


def test_register_campaign_adds_only_the_namespaces_key(tmp_path):
    ledger = tmp_path / "campaign.json"
    original = {"a": 1, "training_bet_frp_v2": {"status": "DECIDED_BUILDING"}, "z": [1]}
    ledger.write_text(json.dumps(original, indent=2) + "\n")
    row = namespaces.register_campaign(ledger)
    assert row["changed"] and row["domains_registered"] == list(spec.FRP_DOMAINS)
    text = ledger.read_text()
    data = json.loads(text)
    assert list(data) == ["a", "training_bet_frp_v2", "z"] and text.endswith("}\n")
    assert data["training_bet_frp_v2"]["status"] == "DECIDED_BUILDING"
    assert text == json.dumps(data, indent=2) + "\n"
    assert namespaces.register_campaign(ledger)["changed"] is False
    data["training_bet_frp_v2"]["namespaces"] = {"domains": []}
    ledger.write_text(json.dumps(data, indent=2))
    with pytest.raises(ValueError, match="differs"):
        namespaces.register_campaign(ledger)
    assert list(tmp_path.glob(".campaign-*")) == []


def test_lh1_domains_are_excluded():
    assert namespaces.NEWER_DOMAINS["apex-lh1-calibration-v1"] == ("worlds",)
    assert "apex-lh1-calibration-smoke-v1" in namespaces.NEWER_DOMAINS


# ----------------------------------------------------------------- wall projection, scope
def test_wall_projection():
    summary = {"elapsed_seconds": 1000.0, "gate_world": {"hazard": {"hero_frames": 150000}}}
    row = fidelity.wall_projection("M", summary)
    assert row["transitions_needed"] == spec.train_transitions_needed() == 970000
    assert row["projected_seconds"] == pytest.approx(970000 / 150.0)  # 108 min
    assert row["concern"] and not row["exceeds_cap"]
    assert fidelity.wall_projection("C", {})["available"] is False


def test_decisions_carry_the_kill_scope():
    pooled = {"available": True, "mu": 1.0, "lb90": -3.0, "ub90": 4.0}
    cells = {spec.cell_label(a, m): {"pooled": pooled} for a, m in spec.CELL_ORDER}
    decision = analysis.phase1_decision(cells)
    assert decision["status"] == "KILL_FUTILITY" and decision["scope"] == spec.KILL_SCOPE
    p2 = analysis.phase2_decision(pooled, pooled, {"frozen": 0.0}, None)
    assert p2["status"] == "KILL" and "Adam" in p2["scope"] and "v8" in p2["scope"]
    rules = spec.summary_rules()
    assert rules["extension_semantics"] == spec.EXTENSION_SEMANTICS


# ----------------------------------------------------------------- the safety filter
def _filter_world(monkeypatch, *, v5=None, risky=None, spacious=(True, True, True)):
    from src.evaluation import safety_veto, safety_veto_v3, safety_veto_v5, safety_veto_v6

    calls: Dict[str, int] = {"v5": 0, "head": 0}

    def choice(q, mask, spac, base, landing_ok):
        calls["v5"] += 1
        return v5 if v5 is not None else (base, "kept", "kept")

    def head(snake, threats, grid):
        calls["head"] += 1
        flags = list(risky or [False] * 6)
        return flags, [False] * 6

    monkeypatch.setattr(safety_veto_v5, "boost_aware_choice", choice)
    monkeypatch.setattr(safety_veto_v5, "landing_count", lambda *a: None)
    monkeypatch.setattr(safety_veto, "spacious_directions", lambda f, c, n: list(spacious))
    monkeypatch.setattr(safety_veto_v3, "grid_for", lambda snake: None)
    monkeypatch.setattr(safety_veto_v6, "opponent_head_reach", lambda s, o, g: {})
    monkeypatch.setattr(safety_veto_v6, "head_risky_actions", head)
    snake = SimpleNamespace(
        length=40,
        _logical_length=lambda: 40,
        _get_free_space_features=lambda others: [1.0, 1.0, 1.0],
    )
    return snake, calls


def test_safety_filter_keeps_unless_v5_or_the_head_layer_vetoes(monkeypatch):
    q, mask = [0.0, 1.0, 2.0, 0.5, 0.1, 0.2], [True] * 6
    snake, calls = _filter_world(monkeypatch)
    assert ef.safety_filter_decision(snake, [], q, mask, 0) == (True, "kept")
    snake, _ = _filter_world(monkeypatch, v5=(2, "vetoed", "v2_rule"))
    assert ef.safety_filter_decision(snake, [], q, mask, 0) == (False, "v5_veto")
    risky = [True, False, False, False, False, False]
    snake, _ = _filter_world(monkeypatch, risky=risky)
    assert ef.safety_filter_decision(snake, [], q, mask, 0) == (False, "head_veto")
    assert ef.safety_filter_decision(snake, [], q, mask, 0, head_avoidance=False) == (
        True,
        "kept",
    )
    # Head-risky with no eligible non-risky alternative: v8 would keep it, so keep.
    snake, _ = _filter_world(monkeypatch, risky=[True] * 6)
    assert ef.safety_filter_decision(snake, [], q, mask, 0) == (True, "kept")
    snake, _ = _filter_world(monkeypatch, risky=risky, spacious=(True, False, False))
    only_boost_same_dir = [True, False, False, False, False, False]
    assert ef.safety_filter_decision(snake, [], q, only_boost_same_dir, 0) == (True, "kept")
    counter = ef.SafetyExplorationFilter()
    snake, _ = _filter_world(monkeypatch, v5=(1, "vetoed", "v2_rule"))
    assert counter(snake, [], q, mask, 0) is False and counter.reasons["v5_veto"] == 1


def test_install_exploration_filter():
    snake = SimpleNamespace(exploration_safety_filter="x")
    assert ef.install_exploration_filter(snake, "route") is None
    assert snake.exploration_safety_filter is None
    installed = ef.install_exploration_filter(snake, "safety")
    assert isinstance(installed, ef.SafetyExplorationFilter)
    assert snake.exploration_safety_filter is installed
    with pytest.raises(ValueError):
        ef.install_exploration_filter(snake, "other")


def test_gate_spec_explore_filter_and_exploration_summary(tmp_path):
    pool = (("/tmp/p.pth", "0" * 64),)
    built = gw.GateWorldSpec(horizon=5, pool=pool, seed_domain="d", seed_purpose="p")
    assert built.explore_filter == "route" and built.to_dict()["explore_filter"] == "route"
    safety = gw.GateWorldSpec.from_mapping({**built.to_dict(), "explore_filter": "safety"})
    assert safety.explore_filter == "safety"
    with pytest.raises(ValueError):
        gw.GateWorldSpec.from_mapping({**built.to_dict(), "explore_filter": "x"})
    exclusions = {"path": str(tmp_path / "e.json"), "sha256": "0" * 64}
    spec_dict = train_driver.gate_world_spec("C", 0, exclusions, explore_filter="safety")
    assert spec_dict["explore_filter"] == "safety"
    stats = gw.empty_gate_stats()
    stats["hero_frames"] = 1000
    stats["explore"].update(
        explore_decisions=100,
        routed=100,
        proposal_was_greedy=20,
        final_not_greedy=50,
        final_is_greedy=50,
        changed_by_veto=40,
    )
    row = gw.exploration_summary(0.1, stats)
    assert row["explore_rate"] == 0.1 and row["proposed_nongreedy_rate"] == 0.08
    assert row["effective_nongreedy_rate"] == 0.05 and row["retained_fraction"] == 50 / 80
    assert row["changed_by_veto_fraction"] == 0.4


def test_snake_filter_hook_keeps_or_routes():
    import random

    import torch

    from src.core.game_config import GameConfig
    from src.game.ai_snake import AISnake
    from src.training.apex_policy import ApexPolicy

    class Veto:
        def __init__(self):
            self.calls = 0

        def apply(self, snake, others, q, mask, base):
            self.calls += 1
            return int(base)

    for keep in (True, False):
        random.seed(3)
        policy = ApexPolicy(
            GameConfig.INPUT_SIZE, 32, 6, training=False, device=torch.device("cpu")
        )
        snake = AISnake(0, (255, 0, 0), (400, 300), 10, 800, 600, policy=policy)
        snake.actor_epsilon = 1.0
        snake.safety_veto = veto = Veto()
        snake.veto_filter_exploration = True
        seen = []
        snake.exploration_safety_filter = lambda *a: seen.append(a[-1]) or keep
        snake.update([snake], [(100, 100)])
        counts = snake.explore_veto_counts
        assert len(seen) == 1 and counts["routed"] == 1
        assert counts["kept_by_filter"] == int(keep) and veto.calls == int(not keep)
        assert counts["final_is_greedy"] + counts["final_not_greedy"] == 1
        assert snake._pre_collision_action == seen[0]


def test_ratify_cli_show(capsys):
    assert ratify.main(["show"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert set(shown["acknowledgements"]) == set(spec.RATIFICATION_ACKS)
    assert shown["exploration_filters"] == list(spec.EXPLORATION_FILTERS)


def test_print_campaign_fragment(capsys):
    assert namespaces.main(["--print-campaign-fragment"]) == 0
    fragment = json.loads(capsys.readouterr().out)
    assert fragment["training_bet_frp_v2"]["namespaces"]["domains"] == list(spec.FRP_DOMAINS)


def test_check_phase_inputs_unchanged_for_phase1():
    args = argparse.Namespace(phase="1", smoke_frames=None)
    assert evaluate.check_phase_inputs(args) == {}


def test_training_exploration_reads_completed_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(spec, "RUN_ORDER", (("C", 0), ("M", 0)))
    run = spec.train_dir("C", 0, tmp_path)
    _result(
        run / "recovery-1",
        status="ok",
        exploration_filter="route",
        exploration_by_actor=[{"nominal_epsilon": 0.1, "effective_nongreedy_rate": 0.05}],
        exploration_merged={"retained_fraction": 0.6},
    )
    _result(run, status="guard_stopped")
    out = evaluate.training_exploration(tmp_path)["runs"]
    assert out["C0"]["effective_nongreedy_rate"] == [0.05] and out["C0"]["retained_fraction"] == 0.6
    assert out["M0"]["available"] is False
