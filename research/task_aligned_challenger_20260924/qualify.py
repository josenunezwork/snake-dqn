"""Finite prospective bridge qualification; imports alone perform no numerical work."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from research.task_aligned_challenger_20260924.physical import PhysicalLedger
from research.task_aligned_challenger_20260924.heartbeat import StageHeartbeat

STUDY_ID = "task-aligned-bridge-qualification-20260924"
TEST_MODULES = (
    "tests/test_task_aligned_checkpoint_serving.py",
    "tests/test_task_aligned_live_contract.py",
    "tests/test_task_aligned_profile_bridge.py",
    "tests/test_strict_seed_provenance.py",
    "tests/test_strict_provenance_integration.py",
)


def write_json(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def captured_inputs(intent: dict, root: Path, intent_sha256: str) -> tuple[dict, dict, set[Path]]:
    """Authenticate metadata and allow only five digest-named captured files.

    This never opens or hashes checkpoint payloads. The controller authenticates
    the completed receipt before launching this child; this function checks its
    metadata links and narrows the process-local file boundary to that fixed set.
    """
    capture_out = root / "capture" / "output"

    def read(path: Path, expected: str | None = None) -> tuple[dict, str]:
        if path.is_symlink():
            raise ValueError("Captured metadata cannot be a symlink")
        with path.open("rb") as stream:
            payload = stream.read(32 * 1024**2 + 1)
        if len(payload) > 32 * 1024**2:
            raise ValueError("Captured metadata exceeds its read bound")
        digest = hashlib.sha256(payload).hexdigest()
        if expected is not None and digest != expected:
            raise ValueError("Completed capture metadata hash differs")
        value = json.loads(payload)
        if not isinstance(value, dict):
            raise ValueError("Captured metadata must be an object")
        return value, digest

    complete, _ = read(root / "capture" / "completed.json")
    if complete.get("stage_id") != "capture" or complete.get("intent_sha256") != intent_sha256:
        raise ValueError("Capture completion belongs to another admitted intent")
    report, _ = read(capture_out / "report.json", complete["report_sha256"])
    if report.get("status") != "PASS" or report.get("stage_id") != "capture":
        raise ValueError("Capture did not complete successfully")
    manifest = {
        str((capture_out / row["path"]).resolve()): row["sha256"] for row in report["artifacts"]
    }
    if manifest != complete["artifacts"]:
        raise ValueError("Capture artifact manifests differ")

    def artifact(relative: str) -> dict:
        path = capture_out / relative
        expected = manifest[str(path.resolve())]
        return read(path, expected)[0]

    for key, name in (
        ("inputs_path", "inputs.json"),
        ("resolved_intent_path", "resolved-intent.json"),
    ):
        if Path(intent["qualification"][key]).resolve() != (capture_out / name).resolve():
            raise ValueError("Qualification input path is outside the fixed capture outputs")
    inputs = artifact("inputs.json")
    resolved = artifact("resolved-intent.json")
    capture = artifact("capture/capture.json")
    snapshots = report["checkpoint_snapshots"]
    if capture.get("status") != "PASS" or capture.get("checkpoint_snapshots") != snapshots:
        raise ValueError("Capture snapshot receipts disagree")
    if len(snapshots) != 5 or len(inputs["specs"]) != 5:
        raise ValueError("Live qualification requires exactly five captured checkpoints")
    allowed: set[Path] = set()
    expected_specs = {}
    for row in snapshots:
        digest = row["sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("Invalid captured checkpoint digest")
        expected = capture_out / "capture" / (digest + ".pth")
        path = Path(row["snapshot_path"])
        if path != expected or path.resolve() != expected or path.is_symlink():
            raise ValueError("Checkpoint must be the exact digest-named capture output")
        allowed.add(path)
        expected_specs[digest] = ["checkpoint", str(path)]
    if len(allowed) != 5 or inputs["specs"] != expected_specs:
        raise ValueError("Input specs differ from the five authenticated captured paths")
    return resolved, inputs, allowed


class LiveParityProbe:
    """Check existing live computations; never request an additional forward."""

    def __init__(self, ledger: PhysicalLedger) -> None:
        self.ledger = ledger
        self.pending: dict[Any, Any] = {}
        self.checked: dict[Any, tuple[Any, int]] = {}
        self.samples: list[dict] = []
        self.before: dict[Any, tuple[int, bool, Any]] = {}
        self.deaths = 0
        self.actions = 0

    def forward_observed(
        self, network: Any, obs: Any, args: tuple, result: Any, activation: bool
    ) -> None:
        if type(network).__name__ != "TaskAlignedRasterNetwork" or network in self.checked:
            return
        if activation or len(args) != 2:
            raise ValueError("Live native bridge must use the three-input ordinary forward")
        self.pending[network] = (obs, args[0], args[1], result)

    def prepared(self, policy: Any) -> None:
        network = policy.agent.network
        if network not in self.pending or network in self.checked:
            return
        import numpy as np
        import torch
        from src.core.game_config import GameConfig
        from src.core.runtime_contract import ActionMaskSet
        from src.game.ai_snake import AISnake
        from src.model.raster_network import raster_tensors_from_obs
        from src.simd_env.featurizer import build_observations
        from src.simd_env.live_adapter import game_state_to_obs_inputs

        self.ledger.charge("parity_frames")
        game = policy._game
        snakes = list(game.snakes)
        if policy._normalization != {"max_frames": 5000, "starvation_max": 500, "max_length": 150}:
            raise ValueError("Unexpected declared deployment normalization")
        legal = np.zeros((1, len(snakes), 6), dtype=bool)
        advisory = np.zeros_like(legal)
        dead = np.ones((1, len(snakes)), dtype=bool)
        for row, snake in enumerate(snakes):
            if not snake.is_alive:
                continue
            dead[0, row] = False
            legal[0, row, :3] = True
            legal[0, row, 3:] = snake.length >= GameConfig.MIN_BOOST_LENGTH
            if isinstance(snake, AISnake):
                for action in snake._get_safe_actions(snakes, allow_fallback=False):
                    if 0 <= int(action) < 6:
                        advisory[0, row, int(action)] = True
            else:
                advisory[0, row] = legal[0, row]
        resolved = ActionMaskSet(legal=legal, advisory=advisory, dead=dead).resolved()
        for key, expected in (
            ("legal_mask", legal),
            ("advisory_mask", advisory),
            ("resolved_mask", resolved),
        ):
            if not np.array_equal(policy._cache_obs[key], expected):
                raise ValueError(f"Live mask mismatch: {key}")

        def inputs(horizon: int) -> tuple:
            state = game_state_to_obs_inputs(
                game, max_frames=horizon, starvation_max=500, max_length=150
            )
            obs = build_observations(state, mask=resolved, obs_spec=policy.obs_spec)
            if horizon == 5000:
                for key in ("tactical_uint8", "strategic_uint8", "scalars"):
                    if not np.array_equal(obs[key], policy._cache_obs[key]):
                        raise ValueError(f"Live observation mismatch: {key}")
            tensors = raster_tensors_from_obs(obs, device=policy.device)
            tactical, strategic, scalars = (
                tensors[k] for k in ("tactical", "strategic", "scalars")
            )
            a, b, c = (torch.zeros_like(x) for x in (tactical, strategic, scalars))
            a[:, :6] = tactical[:, :6]
            c[:, [0, 1, 12, 13, 14]] = scalars[:, [0, 1, 12, 13, 14]]
            return a, b, c

        expected, source_progress = inputs(5000), inputs(256)
        actual = self.pending.pop(network)
        if any(not torch.equal(x, y) for x, y in zip(actual[:3], expected)):
            raise ValueError("Actual restricted network input differs from live reconstruction")
        if any(not torch.equal(x, y) for x, y in zip(source_progress, expected)):
            raise ValueError("Masked progress normalization is not invariant")
        if not np.array_equal((actual[3] * 0.1).detach().cpu().numpy(), policy._cache_q):
            raise ValueError("Served Q values do not match the declared 0.1 scaling")
        self.checked[network] = (policy, int(game.frame))
        self.samples.append(
            {
                "sample": len(self.samples),
                "frame": int(game.frame),
                "phase": list(self.ledger._phases),
                "roster_size": len(snakes),
                "masked_input_match": True,
                "masked_progress_invariance": True,
                "q_scale_match": True,
                "raw_observation_denominators_equal": False,
            }
        )

    def before_action(self, snake: Any) -> int | None:
        policy = getattr(snake, "policy", None)
        network = getattr(getattr(policy, "agent", None), "network", None)
        if network not in self.checked or not snake.is_alive:
            return None
        observed_policy, frame = self.checked[network]
        if policy is not observed_policy or policy._game.frame != frame:
            return None
        import numpy as np

        row = policy._cache_id_to_row[int(snake.id)]
        mask = policy._cache_obs["resolved_mask"][0, row]
        if not mask.any():
            raise ValueError("Alive sampled actor has no resolved action")
        self.ledger.charge("parity_actions")
        return int(np.argmax(np.where(mask, policy._cache_q[row], -np.inf)))

    def after_action(self, snake: Any, expected: int) -> None:
        import numpy as np

        policy = snake.policy
        row = policy._cache_id_to_row[int(snake.id)]
        if not np.array_equal(
            snake.current_action_mask, policy._cache_obs["resolved_mask"][0, row]
        ):
            raise ValueError("Recorded live action mask differs from resolved policy mask")
        if int(snake._pre_collision_action) != expected:
            raise ValueError("Live dispatched action differs from masked greedy Q")
        self.actions += 1

    def before_frame(self, game: Any, args: tuple, kwargs: dict) -> None:
        values = {"train_mode": False, "learn": True, "allow_respawn": None}
        values.update(zip(values, args))
        values.update(kwargs)
        respawn = values["allow_respawn"]
        if values["train_mode"] or values["learn"] or respawn is False:
            raise ValueError("Shakedown requires Watch dynamics, no learning, opponent respawn")
        hero = game.snakes[0]
        if getattr(hero, "auto_respawn", True) or any(
            not getattr(s, "auto_respawn", True) for s in game.snakes[1:]
        ):
            raise ValueError("Terminal hero/opponent respawn lifecycle mismatch")
        self.ledger.charge("lifecycle_frames")
        self.before[game] = (int(game.frame), bool(hero.is_alive), hero)

    def after_frame(self, game: Any) -> None:
        frame, alive, hero = self.before.pop(game)
        if game.frame != frame + 1 or game.snakes[0] is not hero or (not alive and hero.is_alive):
            raise ValueError("Frame rewind, hero replacement, or terminal hero resurrection")
        self.deaths += int(alive and not hero.is_alive)

    def report(self) -> dict:
        return {
            "schema_version": 1,
            "status": "PASS",
            "samples": self.samples,
            "sample_count": len(self.samples),
            "action_checks": self.actions,
            "lifecycle_frames": self.ledger.counts["lifecycle_frames"],
            "observed_hero_deaths": self.deaths,
            "hero_resurrections": 0,
            "additional_model_forwards": 0,
            "scope": "first native policy frame per world; lifecycle on every attempted frame",
        }


def run_synthetic(intent: dict, out: Path, ledger: PhysicalLedger) -> dict:
    """Run only the frozen five new modules once; fail on the first failing case."""
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    import pytest

    class Results:
        def __init__(self) -> None:
            self.collected = 0
            self.rows: list[dict] = []

        def pytest_collection_finish(self, session: Any) -> None:
            self.collected = len(session.items)
            if self.collected != intent["qualification"]["expected_test_cases"]:
                raise ValueError("Frozen synthetic case count differs from collection")

        def pytest_runtest_logstart(self, nodeid: str, location: Any) -> None:
            ledger.charge("test_cases")

        def pytest_runtest_logreport(self, report: Any) -> None:
            # Pytest 9 also logs each unittest.subTest through this hook as a
            # SubtestReport "call"; keep its class and context so the audit can
            # tell it from a repeated outer call.
            report_type = type(report).__name__
            subtest = None
            if report_type == "SubtestReport":
                subtest = {
                    "msg": None if report.context.msg is None else str(report.context.msg),
                    "kwargs": {str(k): repr(v) for k, v in report.context.kwargs.items()},
                }
            self.rows.append(
                {
                    "nodeid": report.nodeid,
                    "when": report.when,
                    "outcome": report.outcome,
                    "duration": report.duration,
                    "report_type": report_type,
                    "subtest": subtest,
                }
            )
            ledger.flush()

    results = Results()
    code = pytest.main(
        [
            "-x",
            "-q",
            "-p",
            "no:cacheprovider",
            # An unexpected xfail pass would otherwise log as an ordinary pass.
            "-o",
            "xfail_strict=true",
            "--basetemp",
            str(out / "pytest-tmp"),
            *TEST_MODULES,
        ],
        plugins=[results],
    )
    # A skipped subtest leaves pytest's exit code 0, so rows decide status too.
    passed = int(code) == 0 and all(row["outcome"] == "passed" for row in results.rows)
    result = {
        "schema_version": 2,
        "status": "PASS" if passed else "FAIL",
        "exit_code": int(code),
        "collected": results.collected,
        "modules": list(TEST_MODULES),
        "results": results.rows,
    }
    write_json(out / "synthetic-results.json", result)
    if not passed:
        raise ValueError("Synthetic qualification failed or skipped; no retry authorized")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage-id", choices=("fixtures", "shakedown", "watch", "play"), required=True
    )
    for name in ("intent", "root", "out", "heartbeat"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    intent_bytes = args.intent.read_bytes()
    intent = json.loads(intent_bytes)
    intent_sha256 = hashlib.sha256(intent_bytes).hexdigest()
    if intent.get("admitted") is not True or intent.get("study_id") != STUDY_ID:
        raise ValueError("A separately frozen bridge qualification admission is required")
    stage = next(item for item in intent["stages"] if item["id"] == args.stage_id)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = args.root.resolve()
    if root != Path(intent["output_root"]).resolve() or out != root / args.stage_id / "output":
        raise ValueError("Qualification stage output boundary differs")
    ledger = PhysicalLedger(
        out,
        stage["counter_caps"],
        allowed_checkpoints=[],
        synthetic_root=out / "pytest-tmp" if args.stage_id == "fixtures" else None,
    )
    args.heartbeat.parent.mkdir(parents=True, exist_ok=True)
    heartbeat = StageHeartbeat(args.heartbeat, args.stage_id)
    try:
        heartbeat.start()
        os.environ["SNAKE_DQN_DEVICE"] = "cpu"
        import torch

        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        with ledger.instrument():
            if args.stage_id == "fixtures":
                details = run_synthetic(intent, out, ledger)
            else:
                from research.task_aligned_challenger_20260924 import public_artifacts

                if "remaining_qualification" in intent:
                    from research.task_aligned_challenger_20260924.remaining_qualification import (
                        consume_carried,
                    )

                    resolved, inputs, allowed = consume_carried(intent, root, intent_sha256)
                elif "saved_prefix" in intent:
                    from research.task_aligned_challenger_20260924.saved_prefix import (
                        consume_handoff,
                    )

                    resolved, inputs, allowed = consume_handoff(intent, root, intent_sha256)
                else:
                    resolved, inputs, allowed = captured_inputs(intent, root, intent_sha256)
                ledger.allowed.update(allowed)
                probe = LiveParityProbe(ledger)
                ledger.parity_probe = probe
                if args.stage_id == "shakedown":
                    details = public_artifacts.run_shakedown(
                        resolved, out / "producer", ledger, inputs=inputs
                    )
                else:
                    index = 2 if args.stage_id == "watch" else 3
                    episode = {
                        "episode_id": "shakedown-" + args.stage_id,
                        "mode": args.stage_id,
                        "serving_seed": resolved["producer"]["seed_namespaces"]["shakedown"][index],
                    }
                    details = public_artifacts.run_serving(
                        resolved, inputs, episode, out / "producer", ledger, shakedown=True
                    )
                parity = probe.report()
                expected = 6 if args.stage_id == "shakedown" else 1
                expected_actions = 5 if args.stage_id == "play" else 6
                if (
                    parity["sample_count"] != expected
                    or parity["action_checks"] != expected_actions
                ):
                    raise ValueError("Missing required existing-forward live parity samples")
                write_json(out / "parity-report.json", parity)
        heartbeat.close()
        physical = ledger.finish("PASS")
        artifacts = [
            {
                "path": str(path.relative_to(out)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in sorted(out.rglob("*"))
            if path.is_file()
            and path.suffix in {".json", ".jsonl"}
            and path.resolve() != args.heartbeat.resolve()
            and "pytest-tmp" not in path.relative_to(out).parts
            and path.name != "report.json"
        ]
        write_json(
            out / "report.json",
            {
                "schema_version": 1,
                "study_id": STUDY_ID,
                "stage_id": args.stage_id,
                "status": "PASS",
                "counters": physical["counters"],
                "details": details,
                "artifacts": artifacts,
                "evidence": {
                    "physical_report": "physical-report.json",
                    "physical_events": "physical-events.jsonl",
                    ("fixtures" if args.stage_id == "fixtures" else "parity"): (
                        "synthetic-results.json"
                        if args.stage_id == "fixtures"
                        else "parity-report.json"
                    ),
                },
            },
        )
        return 0
    except BaseException as exc:
        if not ledger._closed:
            ledger.finish("FAIL", repr(exc))
        write_json(
            out / "failure.json",
            {"stage_id": args.stage_id, "error": repr(exc), "retry_authorized": False},
        )
        raise
    finally:
        heartbeat.close(check=False)


if __name__ == "__main__":
    raise SystemExit(main())
