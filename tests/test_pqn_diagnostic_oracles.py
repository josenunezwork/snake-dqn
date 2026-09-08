"""Independent orchestration oracles for the bounded H0 diagnostic runner.

These tests exercise the public entry points and injectable process seams.  They
do not construct a real learner subprocess or run the evaluator; the fake child
only supplies lifecycle and checkpoint bytes needed to test coordinator policy.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

MODULE_PATH = Path(__file__).parents[1] / "src/scripts/pqn_correctness_diagnostic.py"
SPEC = importlib.util.spec_from_file_location("h0_diagnostic_oracles", MODULE_PATH)
assert SPEC and SPEC.loader
h0 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = h0
SPEC.loader.exec_module(h0)


class Process:
    """A subprocess-shaped object with a confirmed wait boundary."""

    pid = 2187

    def __init__(self, returncode: int = 0, alive_polls: int = 1) -> None:
        self._final = returncode
        self._alive_polls = alive_polls
        self.returncode: int | None = None if alive_polls else returncode
        self.waited = False

    def poll(self) -> int | None:
        if self._alive_polls:
            self._alive_polls -= 1
            return None
        self.returncode = self._final
        return self.returncode

    def wait(self, **_: Any) -> int:
        self.waited = True
        self.returncode = self._final
        return self.returncode


class Child:
    class Memory:
        rss = 0

    def memory_info(self) -> Memory:
        return self.Memory()


def make_plan(tmp_path: Path, mode: str = "smoke") -> Any:
    return h0.DiagnosticPlan(
        mode=mode,
        output_dir=tmp_path / "run",
        requested_seed=90210,
        device="cpu",
        num_envs=1,
        rollout_len=1,
        arms=h0.expected_arms(mode, 90210, 2),
        limits=h0.DiagnosticLimits(
            wall_seconds=5,
            no_heartbeat_seconds=5,
            poll_seconds=0,
            term_grace_seconds=0,
        ),
    )


def write_lineage_pair(arm_dir: Path, manifest: dict[str, Any], *, seed: int | None = None) -> None:
    arm_dir.mkdir(parents=True, exist_ok=True)
    value = {
        "h0_manifest_digest": manifest["manifest_digest"],
        "effective_world_digest": manifest["world_digest"],
        "effective_seed": seed if seed is not None else manifest["arms"][0]["training_seed"],
    }
    torch.save(value, arm_dir / "initial.pth")
    torch.save(value, arm_dir / "final.pth")


def test_private_worker_dispatch_uses_actual_main_without_public_required_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec_path = tmp_path / "worker.json"
    spec_path.write_text("{}")
    seen: list[Path] = []

    def dispatch(path: Path) -> int:
        seen.append(path)
        return 23

    monkeypatch.setattr(h0, "worker_main", dispatch)
    assert h0.main(["--worker-spec", str(spec_path)]) == 23
    assert seen == [spec_path]


def test_worker_seeds_before_keyword_device_trainer_and_emits_initial_and_final(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate = make_plan(tmp_path)
    manifest = h0.freeze_manifest(candidate)
    arm = candidate.arms[0]
    events: list[str] = []

    class KeywordOnlyTrainer:
        def __init__(self, config: Any, *, device: torch.device) -> None:
            assert events == ["seed"]
            assert config.seed == arm.training_seed
            assert device == torch.device("cpu")
            self.agent_steps = 0
            self.update_idx = 0

        def checkpoint_state(self) -> dict[str, Any]:
            return {
                "effective_seed": arm.training_seed,
                "effective_world_digest": manifest["world_digest"],
            }

    monkeypatch.setattr(h0, "initialize_run_seed", lambda seed: events.append("seed"))
    monkeypatch.setattr(h0, "PQNTrainer", KeywordOnlyTrainer)
    spec = {
        "arm_dir": str(tmp_path / "worker"),
        "config": h0.asdict(h0.build_config(candidate, arm)),
        "device": "cpu",
        "requested_steps": 0,
        "limits": h0.asdict(candidate.limits),
        "manifest_digest": manifest["manifest_digest"],
        "manifest_path": str(candidate.output_dir / "manifest.json"),
    }
    spec["worker_spec_digest"] = h0._digest_without(spec, "worker_spec_digest")
    spec_path = tmp_path / "worker-spec.json"
    spec_path.write_text(json.dumps(spec))

    assert h0.worker_main(spec_path) == 0
    assert events == ["seed"]
    assert (tmp_path / "worker" / "initial.pth").is_file()
    assert (tmp_path / "worker" / "final.pth").is_file()


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda value: value.pop("final.pth"), "missing_initial_or_final_checkpoint"),
        (lambda value: value.update({"effective_world_digest": "wrong"}), "world_lineage_mismatch"),
        (lambda value: value.update({"h0_manifest_digest": "wrong"}), "manifest_lineage_mismatch"),
    ],
)
def test_exit_zero_cannot_evaluate_without_exact_checkpoint_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutate: Any, reason: str
) -> None:
    candidate = make_plan(tmp_path)
    evaluated: list[bool] = []
    monkeypatch.setattr(
        h0.psutil, "virtual_memory", lambda: type("V", (), {"available": 99 * h0.GIB})()
    )

    def zero_exit_with_bad_lineage(command: list[str], **_: Any) -> Process:
        spec = json.loads(Path(command[-1]).read_text())
        manifest = json.loads(Path(spec["manifest_path"]).read_text())
        arm_dir = Path(spec["arm_dir"])
        arm_dir.mkdir()
        payload = {
            "h0_manifest_digest": manifest["manifest_digest"],
            "effective_world_digest": manifest["world_digest"],
            "effective_seed": spec["config"]["seed"],
        }
        if reason == "missing_initial_or_final_checkpoint":
            torch.save(payload, arm_dir / "initial.pth")
        else:
            mutate(payload)
            torch.save(payload, arm_dir / "initial.pth")
            torch.save(payload, arm_dir / "final.pth")
        return Process(returncode=0, alive_polls=0)

    results = h0.run_plan(
        candidate,
        popen=zero_exit_with_bad_lineage,
        evaluator=lambda *args: (evaluated.append(True), {})[1],
        process_factory=lambda _: Child(),
    )
    assert results[0]["outcome"] == "learner_exit_failure"
    assert results[0]["checkpoint_lineage"]["reason"] == reason
    assert evaluated == []


def test_screen_has_exactly_five_single_attempt_arms_and_evaluates_only_after_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate = make_plan(tmp_path, "screen")
    started: list[tuple[str, Process]] = []
    evaluated: list[str] = []

    def popen(command: list[str], **_: Any) -> Process:
        spec = json.loads(Path(command[-1]).read_text())
        arm_dir = Path(spec["arm_dir"])
        arm_dir.mkdir()
        process = Process(returncode=12 if len(started) == 2 else 0)
        started.append((arm_dir.name, process))
        if process._final == 0:
            (arm_dir / "initial.pth").write_bytes(b"initial")
            (arm_dir / "final.pth").write_bytes(b"final")
        return process

    def evaluate(
        arm_dir: Path, _manifest: dict[str, Any], _timeout: float
    ) -> tuple[bool, dict[str, Any]]:
        process = started[-1][1]
        assert process.waited, "evaluation must follow confirmed learner exit"
        evaluated.append(arm_dir.name)
        return True, {"evaluated": arm_dir.name}

    monkeypatch.setattr(
        h0.psutil, "virtual_memory", lambda: type("V", (), {"available": 99 * h0.GIB})()
    )
    results = h0.run_plan(
        candidate,
        popen=popen,
        evaluator=evaluate,
        sleep=lambda _: None,
        process_factory=lambda _: Child(),
        checkpoint_inspector=lambda _arm, _manifest: (True, {"checked": True}),
    )
    assert [name for name, _ in started] == [arm.name for arm in candidate.arms]
    assert len(started) == len(results) == 5
    assert [result["outcome"] for result in results] == [
        "completed",
        "completed",
        "learner_exit_failure",
        "completed",
        "completed",
    ]
    assert evaluated == [candidate.arms[index].name for index in (0, 1, 3, 4)]
    assert all(process.waited for _, process in started)
