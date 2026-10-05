"""FRP-v3 governance seams: the ratification (loop owner only, route filter only, bound to the
README and its pinned decision rule), the attempt rule (guard reruns vs the one mechanical
recovery), the fidelity gate before training (incl. the roster mode), the shard deadline and time
box, the campaign registration (creating the ``training_bet_frp_v3`` entry) and the CLIs.

Every episode runner and training run is fatal here; nothing touches the real artifact root, the
shared slot locks or the power/lid/thermal readers (all are monkeypatched).
"""

from __future__ import annotations

import contextlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import pytest

from research.frp_v3_20261005 import (
    common,
    evaluate,
    fidelity,
    namespaces,
    ratify,
    spec,
    step0,
    supervise,
    train_driver,
)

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


def test_attempt_rule_refuses_ok_running_and_the_attempt_cap(tmp_path):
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
    assert set(acks) == {
        "effective_exploration",
        "optimizer_scale",
        "guard_stop_rule",
        "scripted_opponents",
    }
    with pytest.raises(ratify.RatificationError, match="no ratification"):
        ratify.load_ratification(tmp_path)
    with pytest.raises(ratify.RatificationError, match="missing"):
        ratify.write_ratification("owner", "route", acks[:-1], root=tmp_path)
    with pytest.raises(ratify.RatificationError, match="--by"):
        ratify.write_ratification(" ", "route", acks, root=tmp_path)
    with pytest.raises(ratify.RatificationError, match="exploration filter"):
        ratify.write_ratification("owner", "safety", acks, root=tmp_path)  # route only in v3
    path = ratify.write_ratification("owner", "route", acks, root=tmp_path)
    assert path == tmp_path / "c0ffee.json"
    doc = ratify.load_ratification(tmp_path)
    assert doc["exploration_filter"] == "route" and doc["sha256"] == common.sha256_file(path)
    assert set(doc["acknowledgements"]) == set(acks)
    assert doc["decision_rule_sha256"] == spec.DECISION_RULE_SHA256
    assert doc["protocol_sha256"] == common.sha256_file(spec.PROTOCOL)
    record = ratify.ratification_record(doc)
    assert record["commit"] == "c0ffee" and record["by"] == "owner"
    with pytest.raises(FileExistsError):
        ratify.write_ratification("owner", "route", acks, root=tmp_path)
    # A new commit needs its own ratification.
    monkeypatch.setattr(common, "git_state", lambda: {"commit": "beef", "dirty_paths": ""})
    with pytest.raises(ratify.RatificationError, match="no ratification"):
        ratify.load_ratification(tmp_path)
    ratify.write_ratification("owner", "route", acks, root=tmp_path)
    # README.md must be the ratified one.
    monkeypatch.setattr(common, "sha256_file", lambda p: "0" * 64)
    with pytest.raises(ratify.RatificationError, match="README"):
        ratify.load_ratification(tmp_path)


def test_ratification_refuses_an_altered_decision_rule(tmp_path, clean_checkout, monkeypatch):
    acks = list(spec.RATIFICATION_ACKS)
    ratify.write_ratification("owner", "route", acks, root=tmp_path)
    monkeypatch.setattr(spec, "decision_rule_sha256", lambda text=None: "1" * 64)
    with pytest.raises(ratify.RatificationError, match="pinned"):
        ratify.load_ratification(tmp_path)
    other = tmp_path / "other"
    with pytest.raises(ratify.RatificationError, match="pinned"):
        ratify.write_ratification("owner", "route", acks, root=other)
    assert not other.exists()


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


def test_the_package_never_self_ratifies():
    """Only the loop owner's explicit ``ratify write`` creates a ratification: no other module
    of the package calls it."""
    package = Path(spec.HERE)
    for path in package.glob("*.py"):
        if path.name == "ratify.py":
            continue
        assert "write_ratification" not in path.read_text(), path.name


def test_time_box_refusal():
    end = spec.time_box_end()
    assert common.time_box_refusal(end - timedelta(seconds=1)) is None
    refusal = common.time_box_refusal(end)
    assert "time box" in refusal and "INCOMPLETE" in refusal
    assert end > datetime(2026, 10, 5, tzinfo=timezone.utc)


def test_ratify_cli_show_and_route_only(capsys):
    assert ratify.main(["show"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert set(shown["acknowledgements"]) == set(spec.RATIFICATION_ACKS)
    assert shown["exploration_filters"] == ["route"]
    with pytest.raises(SystemExit):
        ratify.main(["write", "--by", "x", "--exploration-filter", "safety"])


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
            "roster_mode": spec.ROSTER_MODE if check in fidelity.ROSTER_CHECKS else None,
            "ratification": {"sha256": "r"},
        }
        intent.update(override.get(f"{check}.intent", {}))
        (directory / "intent.json").write_text(json.dumps(intent))
        result: Dict[str, Any] = {"pass": True}
        if check == "hazard":
            result["wall_projection"] = {"projected_seconds": 2000.0, "exceeds_cap": False}
        result.update(override.get(check, {}))
        (directory / "result.json").write_text(json.dumps(result))
    return root


STEP0 = {"checkpoint": {"sha256": "s0", "path": "/nonexistent/step0.pth"}}
REPORT = {"training_exclusions": {"sha256": "ex", "path": "/nonexistent/ex.json"}}


RATIFIED = {"exploration_filter": "route", "commit": "c0ffee", "sha256": "r"}


def test_fidelity_problems_match_inputs_filter_and_roster_mode(tmp_path):
    snapshot = fidelity.verdict_snapshot(_fidelity_root(tmp_path))
    assert snapshot["stage0_fidelity"] == "PASS"
    assert fidelity.fidelity_problems(snapshot, STEP0, REPORT, RATIFIED) == []
    problems = fidelity.fidelity_problems(
        snapshot,
        {"checkpoint": {"sha256": "other"}},
        REPORT,
        {**RATIFIED, "exploration_filter": "safety"},
    )
    assert len([p for p in problems if "step-0" in p]) == len(fidelity.CHECKS)
    assert sorted(p.split(":")[0] for p in problems if "filter" in p) == sorted(
        fidelity.FILTER_CHECKS
    )
    assert snapshot["wall_projection"]["M3"]["projected_seconds"] == 2000.0
    frozen = _fidelity_root(
        tmp_path / "frozen", **{"f4.intent": {"roster_mode": "frozen"}, "hazard.intent": {}}
    )
    problems = fidelity.fidelity_problems(
        fidelity.verdict_snapshot(frozen), STEP0, REPORT, RATIFIED
    )
    assert [p.split(":")[0] for p in problems] == ["f4"] and "roster mode" in problems[0]
    assert set(fidelity.ROSTER_CHECKS) == {"f3", "f4", "f5", "f6", "hazard"}
    assert set(fidelity.FILTER_CHECKS) == {"f3", "f5", "f6", "hazard"}


def test_a_fidelity_pass_counts_only_for_the_ratified_commit_and_ratification(tmp_path):
    """A hotfix commit made after the checks passed (and re-ratified) must not inherit the
    old PASS: every passing check's intent has to carry the ratified commit and file."""
    snapshot = fidelity.verdict_snapshot(_fidelity_root(tmp_path))
    assert fidelity.fidelity_problems(snapshot, STEP0, REPORT, RATIFIED) == []
    hotfix = {**RATIFIED, "commit": "deadbeef", "sha256": "r2"}
    problems = fidelity.fidelity_problems(snapshot, STEP0, REPORT, hotfix)
    commit = [p for p in problems if "ran at commit" in p]
    ratification = [p for p in problems if "another ratification" in p]
    assert sorted(p.split(":")[0] for p in commit) == sorted(fidelity.CHECKS)
    assert sorted(p.split(":")[0] for p in ratification) == sorted(fidelity.CHECKS)
    assert "'c0ffee'" in commit[0] and "'deadbeef'" in commit[0]
    # the same commit under another ratification file (re-written, edited) is not the same PASS
    problems = fidelity.fidelity_problems(snapshot, STEP0, REPORT, {**RATIFIED, "sha256": "r2"})
    assert problems and all("another ratification" in p for p in problems)
    # a ratification without a commit or file hash can never match
    assert fidelity.fidelity_problems(snapshot, STEP0, REPORT, {"exploration_filter": "route"})
    # one check run at another commit is named alone
    root = _fidelity_root(tmp_path / "one", **{"f2.intent": {"git": {"commit": "old"}}})
    problems = fidelity.fidelity_problems(fidelity.verdict_snapshot(root), STEP0, REPORT, RATIFIED)
    assert [p.split(":")[0] for p in problems] == ["f2"] and "'old'" in problems[0]
    # a check that did not pass is not judged here (the verdict is NOT_PASSED anyway)
    root = _fidelity_root(tmp_path / "failed", **{"f2": {"pass": False}})
    failed = fidelity.verdict_snapshot(root)
    assert failed["stage0_fidelity"] == "NOT_PASSED"
    assert fidelity.fidelity_problems(failed, STEP0, REPORT, RATIFIED) == []


def test_training_preflight_refuses_a_fidelity_pass_from_another_commit(tmp_path, monkeypatch):
    out = tmp_path / "train" / "arm-M3" / "seed-10"
    _preflight_inputs(monkeypatch)
    old = _fidelity_root(tmp_path / "old", **{"f1.intent": {"git": {"commit": "older"}}})
    with pytest.raises(RuntimeError, match="ran at commit 'older'"):
        train_driver.preflight(10, out, fidelity_root=old)
    assert not out.exists()


def test_fidelity_cli_refuses_cleanly_without_a_ratification(tmp_path, monkeypatch, capsys):
    def refuse(*_a, **_k):
        raise ratify.RatificationError("no ratification for commit x")

    monkeypatch.setattr(ratify, "load_ratification", refuse)
    root = tmp_path / "fid"
    assert fidelity.main(["f2", "--root", str(root)]) == 2
    assert "no ratification for commit x" in capsys.readouterr().err
    assert not (root / "f2" / "intent.json").exists()


def _preflight_inputs(monkeypatch, explore_filter: str = "route") -> None:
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
    monkeypatch.setattr(step0, "load_step0", lambda *a, **k: STEP0)
    monkeypatch.setattr(namespaces, "load_namespace_report", lambda *a, **k: REPORT)
    monkeypatch.setattr(spec, "pool_paths", lambda *a, **k: ())


def test_training_preflight_requires_fidelity_pass(tmp_path, monkeypatch):
    out = tmp_path / "train" / "arm-M3" / "seed-10"
    root = _fidelity_root(tmp_path, **{"f4": {"pass": False}})
    _preflight_inputs(monkeypatch)
    with pytest.raises(RuntimeError, match="NOT_PASSED"):
        train_driver.preflight(10, out, fidelity_root=root)
    good = _fidelity_root(tmp_path / "good")
    inputs = train_driver.preflight(10, out, fidelity_root=good)
    assert inputs["fidelity"]["stage0_fidelity"] == "PASS"
    _preflight_inputs(monkeypatch, explore_filter="safety")
    with pytest.raises(RuntimeError, match="ratified"):
        train_driver.preflight(10, out, fidelity_root=good)
    _preflight_inputs(monkeypatch)
    wrong_mode = _fidelity_root(tmp_path / "mode", **{"f6.intent": {"roster_mode": "frozen"}})
    with pytest.raises(RuntimeError, match="roster mode"):
        train_driver.preflight(10, out, fidelity_root=wrong_mode)
    over = _fidelity_root(
        tmp_path / "over",
        **{"hazard": {"wall_projection": {"projected_seconds": 9000.0, "exceeds_cap": True}}},
    )
    with pytest.raises(RuntimeError, match="wall cap"):
        train_driver.preflight(10, out, fidelity_root=over)


def test_training_preflight_requires_the_ratification(tmp_path, monkeypatch):
    def refuse(*_a, **_k):
        raise ratify.RatificationError("no ratification for commit x")

    monkeypatch.setattr(ratify, "load_ratification", refuse)
    with pytest.raises(ratify.RatificationError):
        train_driver.preflight(10, tmp_path / "x", fidelity_root=tmp_path)


# ----------------------------------------------------------------- guard stops in training
def _fake_run_one(monkeypatch, outcomes: List[Dict[str, Any]], tmp_path: Path):
    """run_one with preflight, slots and the child faked; ``outcomes`` drive the children."""
    calls = []

    def preflight(seed, out, **_k):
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
    monkeypatch.setattr(supervise, "run_supervised", supervised)
    monkeypatch.setattr(spec, "TRAIN_ROOT", tmp_path / "train")
    return calls


def _outcome(stop=None, code=1):
    return {"returncode": code, "stop_reason": stop, "guard_events": [], "polls": 1}


def test_guard_stop_is_not_a_failure_and_run_all_reruns_it(tmp_path, monkeypatch):
    calls = _fake_run_one(
        monkeypatch, [_outcome("power: ac_power=False lid_open=True"), _outcome()], tmp_path
    )
    monkeypatch.setattr(spec, "RUN_ORDER", (("M3", 10),))
    assert train_driver.run_all() == 1  # the rerun failed (no summary): stop, no auto-recovery
    base = spec.train_dir(10)
    assert calls == [str(base), str(base / "recovery-1")]
    first = json.loads((base / "result.json").read_text())
    second = json.loads((base / "recovery-1" / "result.json").read_text())
    assert first["status"] == "guard_stopped" and second["status"] == "failed"
    assert second["attempt_kind"] == "guard_rerun"
    assert first["roster_mode"] == "mix_sampled" and first["exploration_filter"] == "route"
    intent = json.loads((base / "recovery-1" / "intent.json").read_text())
    assert intent["driver_pid"] == os.getpid() and "guard-stopped" in intent["attempt_rule"]
    assert intent["gate_world"]["roster_mode"] == "mix_sampled"
    assert intent["gate_world"]["horizon"] == 10000 and intent["marks"] == [0, 30000, 60000]
    meta = json.loads((base / "recovery-1" / "checkpoint_metadata.json").read_text())
    assert meta["study"] == spec.STUDY_ID and meta["arm"] == "M3" and meta["seed"] == 10
    assert train_driver.main(["run", "--seed", "10"]) == 2  # needs --recovery


def test_run_all_stops_at_the_first_failure_and_skips_ok_runs(tmp_path, monkeypatch):
    calls = _fake_run_one(monkeypatch, [_outcome()], tmp_path)
    base10 = spec.train_dir(10)
    _result(base10, status="ok")
    assert train_driver.run_all() == 1
    assert calls == [str(spec.train_dir(11))]  # seed 10 is ok and skipped; seed 11 fails; stop
    assert not spec.train_dir(12).exists()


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


def test_run_supervised_writes_the_stop_file_on_power_loss(tmp_path):
    class FakeChild:
        def __init__(self, polls_until_exit: int, code: int) -> None:
            self.pid = 4242
            self.left = polls_until_exit
            self.code = code

        def poll(self):
            self.left -= 1
            return None if self.left > 0 else self.code

        def wait(self, timeout=None):
            return self.code

    readings = iter([OK_STATE, {**OK_STATE, "power_ok": False, "ac_power": False}, OK_STATE])
    launched = []

    def popen(cmd, **kwargs):
        launched.append(cmd)
        return FakeChild(5, 1) if len(launched) == 1 else FakeChild(1, 0)

    outcome = supervise.run_supervised(
        ["apex"],
        log_path=tmp_path / "log.txt",
        stop_file=tmp_path / "STOP",
        guard=lambda: next(readings),
        popen=popen,
        sleep=lambda s: None,
        clock=iter(range(100)).__next__,
    )
    assert outcome["returncode"] == 1 and outcome["stop_reason"].startswith("power")
    assert (tmp_path / "STOP").is_file() and launched[1][:3] == ["caffeinate", "-dimsu", "-w"]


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
    args = evaluate.parse_args(["run", "--shard", "0", "--out", str(out), "--deadline-utc", past])
    assert evaluate.run_shard(args) == 2
    assert not out.exists()


def test_shard_refuses_without_a_ratification(tmp_path, monkeypatch):
    def refuse(*_a, **_k):
        raise ratify.RatificationError("no ratification")

    monkeypatch.setattr(ratify, "load_ratification", refuse)
    future = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    out = tmp_path / "shard-1"
    args = evaluate.parse_args(["run", "--shard", "1", "--out", str(out), "--deadline-utc", future])
    assert evaluate.run_shard(args) == 2 and not out.exists()


def test_first_unit_budget():
    units = [
        evaluate.Unit("a", "h", 10, "frozen", (1,) * 8, 5000),
        evaluate.Unit("b", "h", 10, "frozen", (1,) * 4, 10000),
    ]
    assert evaluate.first_unit_budget(units) == 240.0
    assert evaluate.first_unit_budget([]) == 0.0


# ----------------------------------------------------------------- campaign registration
def test_campaign_registration(tmp_path):
    ledger = tmp_path / "campaign.json"
    ledger.write_text(json.dumps({"other": 1}))
    with pytest.raises(ValueError, match="no 'training_bet_frp_v3'"):
        namespaces.campaign_registration(ledger)
    ledger.write_text(json.dumps({"training_bet_frp_v3": {"status": "DECIDED_BUILDING"}}))
    with pytest.raises(ValueError, match="does not register"):
        namespaces.campaign_registration(ledger)
    entry = {"status": "DECIDED_BUILDING", **namespaces.campaign_fragment()}
    ledger.write_text(json.dumps({"training_bet_frp_v3": entry}))
    row = namespaces.campaign_registration(ledger)
    assert row["domains_registered"] == list(spec.FRP_DOMAINS) and row["sha256"]
    assert namespaces.build(tmp_path / "ns", campaign=tmp_path / "missing.json") == 2
    assert not (tmp_path / "ns").exists()
    # FRP-v2's registration does not count for v3
    ledger.write_text(json.dumps({"training_bet_frp_v2": entry}))
    with pytest.raises(ValueError, match="no 'training_bet_frp_v3'"):
        namespaces.campaign_registration(ledger)


def test_register_campaign_creates_the_entry_and_keeps_every_other_byte(tmp_path):
    ledger = tmp_path / "campaign.json"
    original = {
        "a": 1,
        "training_bet_frp_v2": {"status": "GO_L", "namespaces": {"d": [1]}},
        "z": [1],
    }
    for trailing in ("\n", ""):
        ledger.write_text(json.dumps(original, indent=2) + trailing)
        row = namespaces.register_campaign(ledger)
        assert row["changed"] and row["domains_registered"] == list(spec.FRP_DOMAINS)
        text = ledger.read_text()
        data = json.loads(text)
        assert list(data) == ["a", "training_bet_frp_v2", "z", "training_bet_frp_v3"]
        assert text.endswith("}\n") == (trailing == "\n")
        assert {k: data[k] for k in original} == original  # nothing else changed
        assert text == json.dumps(data, indent=2) + trailing
        entry = data["training_bet_frp_v3"]
        assert entry["namespaces"] == namespaces.campaign_fragment()["namespaces"]
        assert entry["status"].startswith("REGISTERED_NAMESPACES")
        assert "FRP-v2" in entry["namespaces"]["excludes"]
        assert namespaces.register_campaign(ledger)["changed"] is False
    assert list(tmp_path.glob(".campaign-*")) == []


def test_register_campaign_adds_only_namespaces_to_an_existing_entry(tmp_path):
    ledger = tmp_path / "campaign.json"
    original = {"a": 1, "training_bet_frp_v3": {"status": "DECIDED_BUILDING"}, "z": [1]}
    ledger.write_text(json.dumps(original, indent=2) + "\n")
    assert namespaces.register_campaign(ledger)["changed"]
    data = json.loads(ledger.read_text())
    assert list(data) == ["a", "training_bet_frp_v3", "z"]
    assert data["training_bet_frp_v3"]["status"] == "DECIDED_BUILDING"
    assert list(data["training_bet_frp_v3"]) == ["status", "namespaces"]
    data["training_bet_frp_v3"]["namespaces"] = {"domains": []}
    ledger.write_text(json.dumps(data, indent=2))
    with pytest.raises(ValueError, match="differs"):
        namespaces.register_campaign(ledger)
    ledger.write_text(json.dumps({"training_bet_frp_v3": 3}))
    with pytest.raises(ValueError, match="not an object"):
        namespaces.register_campaign(ledger)
    assert list(tmp_path.glob(".campaign-*")) == []


def test_the_coordinators_frp_v3_entry_is_used_instead_of_a_second_one(tmp_path):
    """The ledger already carries the coordinator's own ``frp_v3`` progress entry: the
    namespaces go into it (only that key is added) and no second v3 entry is created."""
    ledger = tmp_path / "campaign.json"
    original = {
        "a": 1,
        "frp_v3": {"status": "BUILDING", "phaseR_platform": "x", "budget_hard_stop_usd": 10},
        "z": [1],
    }
    ledger.write_text(json.dumps(original, indent=2) + "\n")
    assert namespaces.campaign_entry_name(original) == "frp_v3"
    with pytest.raises(ValueError, match="'frp_v3' does not register"):
        namespaces.campaign_registration(ledger)
    row = namespaces.register_campaign(ledger)
    assert row["changed"] and row["entry"] == "frp_v3"
    data = json.loads(ledger.read_text())
    assert list(data) == ["a", "frp_v3", "z"]  # no training_bet_frp_v3
    assert list(data["frp_v3"]) == [
        "status",
        "phaseR_platform",
        "budget_hard_stop_usd",
        "namespaces",
    ]
    assert {k: v for k, v in data["frp_v3"].items() if k != "namespaces"} == original["frp_v3"]
    assert data["frp_v3"]["namespaces"] == namespaces.campaign_fragment()["namespaces"]
    assert namespaces.register_campaign(ledger)["changed"] is False
    assert namespaces.campaign_registration(ledger)["entry"] == "frp_v3"
    # a ledger with both entries uses training_bet_frp_v3 (the name this package created first)
    both = {**data, "training_bet_frp_v3": {"status": "x"}}
    assert namespaces.campaign_entry_name(both) == "training_bet_frp_v3"
    assert namespaces.campaign_entry_name({"other": 1}) == "training_bet_frp_v3"
    ledger.write_text(json.dumps({"frp_v3": [1]}))
    with pytest.raises(ValueError, match="not an object"):
        namespaces.register_campaign(ledger)
    ledger.write_text(json.dumps({"frp_v3": None}))
    with pytest.raises(ValueError, match="not an object"):
        namespaces.register_campaign(ledger)
    assert list(tmp_path.glob(".campaign-*")) == []


def test_register_campaign_refuses_a_ledger_that_changes_mid_edit(tmp_path, monkeypatch):
    ledger = tmp_path / "campaign.json"
    ledger.write_text(json.dumps({"a": 1}, indent=2))
    real_tempfile = __import__("tempfile").mkstemp

    def racing(*args, **kwargs):
        descriptor, name = real_tempfile(*args, **kwargs)
        ledger.write_text(json.dumps({"a": 2}, indent=2))  # someone edits the ledger meanwhile
        return descriptor, name

    monkeypatch.setattr("tempfile.mkstemp", racing)
    with pytest.raises(RuntimeError, match="changed during the edit"):
        namespaces.register_campaign(ledger)
    assert json.loads(ledger.read_text()) == {"a": 2}  # the racing edit survives
    assert list(tmp_path.glob(".campaign-*")) == []


def test_print_campaign_fragment(tmp_path, capsys):
    missing = tmp_path / "missing.json"  # no ledger to read: the default entry name
    assert namespaces.main(["--print-campaign-fragment", "--campaign", str(missing)]) == 0
    fragment = json.loads(capsys.readouterr().out)
    assert fragment["training_bet_frp_v3"]["namespaces"]["domains"] == list(spec.FRP_DOMAINS)
    ledger = tmp_path / "campaign.json"
    ledger.write_text(json.dumps({"frp_v3": {"status": "BUILDING"}}))
    assert namespaces.main(["--print-campaign-fragment", "--campaign", str(ledger)]) == 0
    fragment = json.loads(capsys.readouterr().out)
    assert list(fragment) == ["frp_v3"]


def test_namespace_build_refuses_without_registration_or_over_an_existing_dir(tmp_path):
    existing = tmp_path / "ns"
    existing.mkdir()
    assert namespaces.build(existing) == 2  # create-only
    ledger = tmp_path / "campaign.json"
    ledger.write_text(json.dumps({"training_bet_frp_v3": {"status": "x"}}))
    assert namespaces.build(tmp_path / "fresh", campaign=ledger) == 2
    assert not (tmp_path / "fresh").exists()


def test_the_readme_records_the_decision_rule_before_any_code_and_names_what_it_pins():
    readme = spec.PROTOCOL.read_text()
    for needle in (
        "PRE-REGISTERED DECISION RULE",
        "committed **before any v3 code**",
        "apex-frp-v3-train-v1",
        "M3@60000",
        "mass >= 300",
        'roster_mode="mix_sampled"',
    ):
        assert needle in readme
