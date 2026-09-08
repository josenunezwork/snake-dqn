"""Runtime-path tests for the manifest-first H0 diagnostic coordinator."""

from __future__ import annotations

import importlib.util
import itertools
import json
import sys
from pathlib import Path

import pytest
import torch


MODULE_PATH = Path(__file__).parents[1] / "src/scripts/pqn_correctness_diagnostic.py"
SPEC = importlib.util.spec_from_file_location("pqn_correctness_diagnostic", MODULE_PATH)
assert SPEC and SPEC.loader
h0 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = h0
SPEC.loader.exec_module(h0)


class FakeProcess:
    """Small subprocess stand-in whose lifecycle can be controlled by a test."""

    pid = 8675309

    def __init__(self, returncode: int = 0, alive_polls: int = 0) -> None:
        self.returncode = None if alive_polls else returncode
        self._final = returncode
        self._alive_polls = alive_polls
        self.waited = False

    def poll(self) -> int | None:
        if self._alive_polls:
            self._alive_polls -= 1
            return None
        if self.returncode is None:
            self.returncode = self._final
        return self.returncode

    def wait(self, timeout=None) -> int:
        self.waited = True
        self.returncode = self._final
        return self.returncode


class FakeChild:
    def __init__(self, rss: int = 0) -> None:
        self.rss = rss

    class Memory:
        def __init__(self, rss: int) -> None:
            self.rss = rss

    def memory_info(self) -> "FakeChild.Memory":
        return self.Memory(self.rss)


def plan(tmp_path: Path, mode: str = "smoke") -> object:
    return h0.DiagnosticPlan(
        mode=mode, output_dir=tmp_path / "run", requested_seed=42, device="cpu",
        num_envs=1, rollout_len=1, arms=h0.expected_arms(mode, 42, 2),
        limits=h0.DiagnosticLimits(wall_seconds=2, no_heartbeat_seconds=2, poll_seconds=0,
                                   term_grace_seconds=0),
    )


def successful_popen(processes: list[FakeProcess]):
    def start(command, **kwargs):
        assert kwargs["start_new_session"] is True
        assert "-u" in command
        spec = json.loads(Path(command[-1]).read_text())
        arm_dir = Path(spec["arm_dir"])
        arm_dir.mkdir()
        (arm_dir / "initial.pth").write_bytes(b"initial")
        (arm_dir / "final.pth").write_bytes(b"final")
        process = FakeProcess()
        processes.append(process)
        return process
    return start


def accepted_lineage(arm_dir, manifest):
    return True, {"initial_sha256": "initial", "final_sha256": "final"}


def test_modes_freeze_exact_cardinality_and_full_corrected_recipe(tmp_path: Path) -> None:
    assert len(h0.expected_arms("smoke", 1, 3)) == 1
    assert len(h0.expected_arms("shakedown", 1, 3)) == 1
    assert len(h0.expected_arms("screen", 1, 3)) == 5
    candidate = plan(tmp_path)
    config = h0.build_config(candidate, candidate.arms[0])
    assert (config.recipe, config.obs_spec, config.reward_version, config.mechanics_version) == (
        "corrected-v3", "raster31v3", 2, 2
    )
    assert config.flip_augment is False and config.sgd_epochs is None
    assert (config.max_length, config.max_capacity, config.starvation_max, config.kill_scale) == (
        150, 400, 500, 0.3
    )


def test_private_worker_cli_does_not_require_public_run_arguments(tmp_path: Path) -> None:
    parsed = h0.parse_args(["--worker-spec", str(tmp_path / "spec.json")])
    assert parsed.worker_spec == tmp_path / "spec.json" and parsed.mode is None


def test_manifest_is_frozen_before_child_and_has_seed_and_world_truth(tmp_path: Path) -> None:
    candidate = plan(tmp_path)
    manifest = h0.freeze_manifest(candidate)
    assert (candidate.output_dir / "manifest.json").exists()
    assert manifest["world"]["max_length"] == 150
    assert manifest["seed_namespaces"]["batch_sim"]["smoke-1"] == [candidate.arms[0].training_seed]
    assert manifest["seed_namespaces"]["sgd"]["smoke-1"] != candidate.arms[0].training_seed
    with pytest.raises(FileExistsError):
        h0.freeze_manifest(candidate)


def test_worker_runtime_seeds_before_constructor_and_writes_initial_checkpoint(tmp_path: Path, monkeypatch) -> None:
    candidate = plan(tmp_path)
    manifest = h0.freeze_manifest(candidate)
    arm = candidate.arms[0]
    order: list[str] = []

    class Trainer:
        def __init__(self, config, network=None, device=None) -> None:
            assert order == ["seed"]
            assert network is None and str(device) == "cpu"
            self.agent_steps = 0
            self.update_idx = 0

        def checkpoint_state(self):
            return {"dqn_state_dict": {}, "optimizer_state_dict": {}}

    monkeypatch.setattr(h0, "initialize_run_seed", lambda seed: order.append("seed"))
    monkeypatch.setattr(h0, "PQNTrainer", Trainer)
    spec = {
        "arm_dir": str(tmp_path / "worker"), "config": h0.asdict(h0.build_config(candidate, arm)),
        "device": "cpu", "requested_steps": 0, "limits": h0.asdict(candidate.limits),
        "manifest_digest": manifest["manifest_digest"], "manifest_path": str(candidate.output_dir / "manifest.json"),
    }
    spec["worker_spec_digest"] = h0._digest_without(spec, "worker_spec_digest")
    spec_path = tmp_path / "worker.json"
    spec_path.write_text(json.dumps(spec))
    assert h0.worker_main(spec_path) == 0
    assert order == ["seed"]
    assert (tmp_path / "worker" / "initial.pth").exists()
    assert (tmp_path / "worker" / "final.pth").exists()


def test_success_runs_each_screen_arm_once_after_confirmed_exit(tmp_path: Path) -> None:
    candidate = plan(tmp_path, "screen")
    processes: list[FakeProcess] = []
    calls: list[tuple[Path, object]] = []

    def evaluate(arm_dir, manifest, timeout):
        assert processes[-1].waited  # no evaluation while the learner is alive
        calls.append((arm_dir, manifest))
        return True, {"diagnostic": True}

    results = h0.run_plan(candidate, popen=successful_popen(processes), evaluator=evaluate,
                          sleep=lambda _: None, process_factory=lambda _: FakeChild(),
                          checkpoint_inspector=accepted_lineage)
    assert len(results) == len(candidate.arms) == len(calls) == 5
    assert {item["outcome"] for item in results} == {"completed"}
    assert all(item["final"].endswith("final.pth") for item in results)
    assert all(item["evaluation"]["diagnostic"] for item in results)


@pytest.mark.parametrize("kind", ["resource_stop", "wall_stop", "watchdog_timeout"])
def test_external_stop_outcomes_are_retained_and_never_evaluated(tmp_path: Path, monkeypatch, kind: str) -> None:
    candidate = plan(tmp_path)
    if kind == "resource_stop":
        child = FakeChild(rss=candidate.limits.rss_bytes + 1)
        clock = itertools.chain((0.0, 0.0, 0.0, 0.0), itertools.repeat(0.0))
    elif kind == "wall_stop":
        child = FakeChild()
        clock = itertools.chain((0.0, 3.0, 3.0, 3.0), itertools.repeat(3.0))
    else:
        child = FakeChild()
        clock = itertools.chain((0.0, 0.0, 3.0, 3.0), itertools.repeat(3.0))
    process = FakeProcess(alive_polls=99)
    monkeypatch.setattr(h0.os, "killpg", lambda pid, signal: setattr(process, "returncode", -signal))
    monkeypatch.setattr(h0.psutil, "virtual_memory", lambda: type("V", (), {"available": 99 * h0.GIB})())
    evaluated: list[bool] = []
    result = h0.run_plan(candidate, popen=lambda *a, **k: process,
                         evaluator=lambda *a: (evaluated.append(True), ({}) )[1],
                         now=lambda: next(clock), sleep=lambda _: None,
                         process_factory=lambda _: child, checkpoint_inspector=accepted_lineage)
    assert result[0]["outcome"] == kind
    assert evaluated == []
    assert (candidate.output_dir / "smoke-1" / "result.json").exists()


def test_source_drift_prevents_spawn_and_preserves_failed_arm(tmp_path: Path, monkeypatch) -> None:
    candidate = plan(tmp_path)
    original = h0._source_closure
    values = [original(), {"drift": "yes"}]
    monkeypatch.setattr(h0, "_source_closure", lambda: values.pop(0))
    started: list[bool] = []
    results = h0.run_plan(candidate, popen=lambda *a, **k: started.append(True),
                          evaluator=lambda *a: (True, {}))
    assert results == [{"arm": "smoke-1", "outcome": "source_drift"}]
    assert started == []


def test_stop_process_escalates_to_kill_when_term_does_not_exit(monkeypatch) -> None:
    process = FakeProcess(alive_polls=999)
    sent: list[int] = []
    monkeypatch.setattr(h0.os, "killpg", lambda pid, signal: sent.append(signal))
    ticks = iter((0.0, 2.0, 2.0))
    assert h0.stop_process(process, 1, now=lambda: next(ticks), sleeper=lambda _: None) == "killed"
    assert sent == [h0.signal.SIGTERM, h0.signal.SIGKILL]
    assert process.waited


def test_checkpoint_lineage_requires_pair_manifest_and_exact_world(tmp_path: Path) -> None:
    candidate = plan(tmp_path)
    manifest = h0.freeze_manifest(candidate)
    arm_dir = candidate.output_dir / "smoke-1"
    arm_dir.mkdir()
    payload = {"h0_manifest_digest": manifest["manifest_digest"],
               "effective_world_digest": manifest["world_digest"],
               "effective_seed": manifest["configs"]["smoke-1"]["seed"]}
    torch.save(payload, arm_dir / "initial.pth")
    torch.save(payload, arm_dir / "final.pth")
    ok, hashes = h0.checkpoint_lineage(arm_dir, manifest)
    assert ok and {"initial_sha256", "final_sha256"} <= set(hashes)
    torch.save({**payload, "effective_world_digest": "wrong"}, arm_dir / "final.pth")
    assert h0.checkpoint_lineage(arm_dir, manifest)[0] is False


def test_partial_heartbeat_uses_last_complete_record(tmp_path: Path) -> None:
    heartbeat = tmp_path / "heartbeat.jsonl"
    heartbeat.write_text('{"agent_steps": 4}\n{"agent_steps":')
    assert h0._last_heartbeat(heartbeat) == {"agent_steps": 4}


def test_nonzero_workers_are_retained_once_per_arm_without_retry(tmp_path: Path) -> None:
    candidate = plan(tmp_path, "screen")
    starts: list[FakeProcess] = []

    def fail(*args, **kwargs):
        process = FakeProcess(returncode=12)
        starts.append(process)
        return process

    outcomes = h0.run_plan(candidate, popen=fail, evaluator=lambda *a: pytest.fail("must not evaluate"),
                           checkpoint_inspector=accepted_lineage)
    assert len(starts) == len(outcomes) == 5
    assert [item["outcome"] for item in outcomes] == ["learner_exit_failure"] * 5


def test_zero_exit_without_complete_checkpoint_pair_is_not_completed(tmp_path: Path) -> None:
    candidate = plan(tmp_path)
    process = FakeProcess()
    outcomes = h0.run_plan(candidate, popen=lambda *a, **k: process,
                           evaluator=lambda *a: pytest.fail("must not evaluate"))
    assert outcomes[0]["outcome"] == "learner_exit_failure"
    assert outcomes[0]["checkpoint_lineage"]["reason"] == "missing_initial_or_final_checkpoint"


def test_evaluation_failure_is_retained_after_confirmed_learner_exit(tmp_path: Path) -> None:
    candidate = plan(tmp_path)
    processes: list[FakeProcess] = []
    outcomes = h0.run_plan(candidate, popen=successful_popen(processes),
                           evaluator=lambda *a: (False, {"reason": "timeout_or_exit"}),
                           checkpoint_inspector=accepted_lineage)
    assert processes[0].waited
    assert outcomes[0]["outcome"] == "evaluation_failure"


@pytest.mark.parametrize("phase", ["after_learner", "pre_eval", "post_eval"])
def test_boundary_drift_is_visible_at_each_late_phase(tmp_path: Path, monkeypatch, phase: str) -> None:
    candidate = plan(tmp_path)
    calls = iter([None, "source_drift" if phase == "after_learner" else None,
                  "source_drift" if phase == "pre_eval" else None,
                  "source_drift" if phase == "post_eval" else None])
    monkeypatch.setattr(h0, "_verify_boundary", lambda manifest: next(calls))
    processes: list[FakeProcess] = []
    evaluation: list[bool] = []
    outcomes = h0.run_plan(candidate, popen=successful_popen(processes),
                           evaluator=lambda *a: (evaluation.append(True) or True, {}),
                           checkpoint_inspector=accepted_lineage)
    assert outcomes[0]["outcome"] == "source_drift"
    assert evaluation == ([] if phase in {"after_learner", "pre_eval"} else [True])
