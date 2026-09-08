#!/usr/bin/env python3
"""Run bounded, non-promoting corrected-PQN diagnostics.

The coordinator intentionally uses a fresh learner process for every arm.  A
manifest is frozen before that process constructs a trainer, and evaluation is
only considered after the learner has exited.  This is a diagnostic harness,
not promotion authority: it never passes ``--gate`` to tournament evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import psutil
import torch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.core.runtime_contract import EffectiveWorldConfig, canonical_digest  # noqa: E402
from src.core.seeding import derive_seed, initialize_run_seed  # noqa: E402
from src.model.checkpoint_io import atomic_torch_save  # noqa: E402
from src.model.obs_spec import RASTER31V3  # noqa: E402
from src.training.pqn_trainer import PQNConfig, PQNTrainer, TripwireError  # noqa: E402

EXPERIMENTAL_STATUS = "EXPERIMENTAL_NOT_PROMOTED"
GIB = 1024**3
OUTCOMES = frozenset(
    {
        "completed",
        "tripwire",
        "resource_stop",
        "wall_stop",
        "learner_exit_failure",
        "source_drift",
        "protocol_drift",
        "watchdog_timeout",
        "evaluation_failure",
    }
)


@dataclass(frozen=True)
class DiagnosticLimits:
    """Frozen external limits. RSS and MPS allocation deliberately overlap."""

    rss_bytes: int = 4 * GIB
    available_bytes: int = 6 * GIB
    mps_driver_bytes: int = 8 * GIB
    wall_seconds: float = 600.0
    no_heartbeat_seconds: float = 60.0
    poll_seconds: float = 1.0
    term_grace_seconds: float = 5.0


@dataclass(frozen=True)
class Arm:
    name: str
    training_seed: int
    requested_steps: int


@dataclass(frozen=True)
class DiagnosticPlan:
    mode: str
    output_dir: Path
    requested_seed: int
    device: str
    num_envs: int
    rollout_len: int
    arms: tuple[Arm, ...]
    limits: DiagnosticLimits = field(default_factory=DiagnosticLimits)
    evaluation_seeds: tuple[int, ...] = tuple(range(12))
    mixes: tuple[str, ...] = ("scripted", "mixed")
    opponents: tuple[str, ...] = ("scripted:greedy_food", "scripted:random_safe")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(_json_bytes(value))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _digest_without(value: Mapping[str, Any], key: str) -> str:
    """Hash a JSON payload while excluding its self-referential digest field."""
    copy = dict(value)
    copy.pop(key, None)
    return hashlib.sha256(_json_bytes(copy)).hexdigest()


def _source_closure() -> dict[str, str]:
    """Hash the source closure actually used by the corrected learner/evaluator."""
    root = Path(__file__).resolve().parents[2]
    explicit = [
        Path(__file__).resolve(),
        root / "src/scripts/tournament_eval.py",
        root / "configs/promotion_mechanics_v2.yaml",
    ]
    for package in ("core", "model", "simd_env", "training", "game", "scripts"):
        explicit.extend(sorted((root / "src" / package).rglob("*.py")))
    return {str(item.relative_to(root)): sha256_file(item) for item in explicit if item.exists()}


def corrected_world() -> EffectiveWorldConfig:
    """Return the complete rectangular promotion-v2 world used by H0."""
    return EffectiveWorldConfig(
        width=1450, height=830, segment_size=10, wall_thickness=10,
        arena_type="rectangular", mechanics_version=2, num_snakes=6,
        max_frames=5000, initial_food=250, max_food=300, min_boost_length=5,
        boost_length_cost_frames=3, frame_rate=1, max_length=150,
        starvation_max_frames=500, max_capacity=400, kill_scale=0.3,
        death_value=-3.0,
        normalization={"max_frames": 5000.0, "starvation_max": 500.0, "max_length": 150.0},
    )


def _world_mapping(world: EffectiveWorldConfig) -> dict[str, Any]:
    """Convert the immutable world descriptor without deepcopying its mappingproxy."""
    return {key: (dict(value) if key == "normalization" else value)
            for key, value in world.__dict__.items()}


def build_config(plan: DiagnosticPlan, arm: Arm) -> PQNConfig:
    """Build the fully explicit corrected recipe without parsing a YAML CLI config."""
    world = corrected_world()
    sgd_seed = derive_seed(arm.training_seed, "sgd")
    return PQNConfig(
        num_envs=plan.num_envs, num_snakes=world.num_snakes, rollout_len=plan.rollout_len,
        gamma=0.997, lambda_=0.65, lr=5e-4, adam_eps=1.5e-4, grad_clip=10.0,
        minibatches=4, minibatch_size=256, sgd_epochs=None, hero_frac=0.8,
        pool_capacity=10, pool_add_interval=50, rollout_policy_mode="snapshot_pool",
        eps_decay_steps=arm.requested_steps, flip_augment=False, max_frames=world.max_frames,
        seed=arm.training_seed, sgd_seed=sgd_seed, mechanics_version=2, reward_version=2,
        arena_type="rectangular", game_width=world.width, game_height=world.height,
        segment_size=world.segment_size, wall_thickness=world.wall_thickness,
        initial_food=world.initial_food, max_food=world.max_food,
        min_boost_length=world.min_boost_length,
        boost_length_cost_frames=world.boost_length_cost_frames, frame_rate=world.frame_rate,
        max_length=world.max_length, starvation_max=world.starvation_max_frames,
        max_capacity=world.max_capacity, kill_scale=world.kill_scale, death_value=world.death_value,
        obs_spec=RASTER31V3, recipe="corrected-v3", requested_device=plan.device,
        effective_device=plan.device,
        field_sources={name: "h0_fixed_protocol" for name in PQNConfig.__dataclass_fields__},
        source_revision=os.environ.get("GIT_COMMIT", "unknown"),
    )


def expected_arms(mode: str, seed: int, steps: int) -> tuple[Arm, ...]:
    """Return frozen arm cardinality: smoke/shakedown=1 and screen=5."""
    counts = {"smoke": 1, "shakedown": 1, "screen": 5}
    if mode not in counts:
        raise ValueError("mode must be smoke, shakedown, or screen")
    return tuple(Arm(f"{mode}-{index + 1}", derive_seed(seed, f"training-arm-{index}"), steps)
                 for index in range(counts[mode]))


def freeze_manifest(plan: DiagnosticPlan) -> dict[str, Any]:
    """Freeze all identities before child construction and reject reused destinations."""
    if plan.output_dir.exists() and any(plan.output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty diagnostic destination: {plan.output_dir}")
    if len({arm.name for arm in plan.arms}) != len(plan.arms):
        raise ValueError("arm names must be unique")
    world = corrected_world()
    configs = {arm.name: asdict(build_config(plan, arm)) for arm in plan.arms}
    manifest: dict[str, Any] = {
        "experiment": "pqn_correctness_diagnostic", "evaluation_status": EXPERIMENTAL_STATUS,
        "mode": plan.mode, "arms": [asdict(arm) for arm in plan.arms],
        "limits": asdict(plan.limits), "world": _world_mapping(world), "world_digest": world.digest,
        "configs": configs, "source_hashes": _source_closure(),
        "protocol": {"recipe": "corrected-v3", "obs_spec": RASTER31V3, "reward_version": 2,
                     "mechanics_version": 2, "flip_augment": False, "sampler": "legacy",
                     "optimizer": "Adam+Huber", "pool": "snapshot_pool"},
        "seed_namespaces": {
            "requested": plan.requested_seed,
            "global": {arm.name: derive_seed(arm.training_seed, "global") for arm in plan.arms},
            "training": {arm.name: arm.training_seed for arm in plan.arms},
            "sgd": {arm.name: derive_seed(arm.training_seed, "sgd") for arm in plan.arms},
            "batch_sim": {arm.name: [arm.training_seed + index for index in range(plan.num_envs)] for arm in plan.arms},
            "evaluation_world": {"raw_cli_seeds": list(plan.evaluation_seeds),
                                 "derived_namespaces": [derive_seed(plan.requested_seed, f"evaluation-world-{value}") for value in plan.evaluation_seeds]},
        },
        "evaluation": {"profile": "promotion-v2-watch-rect", "frames": 5000,
                       "seeds": list(plan.evaluation_seeds), "mixes": list(plan.mixes),
                       "opponents": list(plan.opponents), "gate": False},
        "platform": {"python": sys.version, "torch": torch.__version__, "platform": platform.platform(),
                     "mps_rng_state": "not_captured_no_exact_resume"},
    }
    manifest["protocol_digest"] = canonical_digest(manifest["protocol"])
    manifest["manifest_digest"] = _digest_without(manifest, "manifest_digest")
    plan.output_dir.mkdir(parents=True, exist_ok=False)
    _write_json(plan.output_dir / "manifest.json", manifest)
    manifest["_manifest_path"] = str(plan.output_dir / "manifest.json")
    manifest["_manifest_file_sha256"] = sha256_file(plan.output_dir / "manifest.json")
    _write_json(plan.output_dir / "manifest.sha256", {"sha256": manifest["_manifest_file_sha256"]})
    return manifest


def _verify_boundary(manifest: Mapping[str, Any]) -> str | None:
    path = Path(str(manifest.get("_manifest_path", "")))
    if not path.is_file() or sha256_file(path) != manifest.get("_manifest_file_sha256"):
        return "protocol_drift"
    try:
        disk = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return "protocol_drift"
    if disk.get("manifest_digest") != _digest_without(disk, "manifest_digest"):
        return "protocol_drift"
    source = _source_closure()
    if source != manifest["source_hashes"]:
        return "source_drift"
    if canonical_digest(manifest["protocol"]) != manifest["protocol_digest"]:
        return "protocol_drift"
    return None


def _save_child_checkpoint(trainer: PQNTrainer, path: Path, manifest_digest: str) -> None:
    state = trainer.checkpoint_state()
    state.update({"evaluation_status": EXPERIMENTAL_STATUS, "h0_manifest_digest": manifest_digest})
    atomic_torch_save(state, str(path))


def worker_main(spec_path: Path) -> int:
    """Execute one learner arm. Called only in an isolated process group."""
    spec = json.loads(spec_path.read_text())
    if spec.get("worker_spec_digest") != _digest_without(spec, "worker_spec_digest"):
        return 72
    try:
        manifest = json.loads(Path(spec["manifest_path"]).read_text())
    except (OSError, KeyError, json.JSONDecodeError):
        return 72
    if (
        manifest.get("manifest_digest") != spec.get("manifest_digest")
        or manifest.get("manifest_digest") != _digest_without(manifest, "manifest_digest")
        or canonical_digest(manifest.get("protocol", {})) != manifest.get("protocol_digest")
        or manifest.get("source_hashes") != _source_closure()
    ):
        return 72
    arm_dir = Path(spec["arm_dir"])
    arm_dir.mkdir(parents=True, exist_ok=False)
    config = PQNConfig(**spec["config"])
    initialize_run_seed(config.seed)  # must occur before PQNTrainer/network construction
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "2"
    torch.set_num_threads(2)
    device = torch.device(spec["device"])
    trainer = PQNTrainer(config, device=device)
    initial = arm_dir / "initial.pth"
    _save_child_checkpoint(trainer, initial, spec["manifest_digest"])
    heartbeat = arm_dir / "heartbeat.jsonl"
    telemetry = arm_dir / "telemetry.jsonl"
    with heartbeat.open("a") as handle:
        handle.write(json.dumps({"monotonic": time.monotonic(), "agent_steps": 0,
                                 "update_idx": 0, "mps_driver_bytes": None,
                                 "mps_current_bytes": None}, sort_keys=True) + "\n")
        handle.flush()
    try:
        while trainer.agent_steps < spec["requested_steps"]:
            before = trainer.agent_steps
            started = time.monotonic()
            item = trainer.update()
            record = asdict(item)
            record.update({"update_wall_seconds": time.monotonic() - started, "before_hero_steps": before,
                           "after_hero_steps": trainer.agent_steps, "actual_update_index": trainer.update_idx,
                           "useful_hero_steps": trainer.agent_steps - before})
            with telemetry.open("a") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n"); handle.flush()
            if device.type == "mps":
                torch.mps.synchronize()
            driver = int(torch.mps.driver_allocated_memory()) if device.type == "mps" else None
            current = int(torch.mps.current_allocated_memory()) if device.type == "mps" else None
            with heartbeat.open("a") as handle:
                handle.write(json.dumps({"monotonic": time.monotonic(), "agent_steps": trainer.agent_steps,
                                         "update_idx": trainer.update_idx, "mps_driver_bytes": driver,
                                         "mps_current_bytes": current}, sort_keys=True) + "\n"); handle.flush()
            if driver is not None and driver > spec["limits"]["mps_driver_bytes"]:
                return 71
        _save_child_checkpoint(trainer, arm_dir / "final.pth", spec["manifest_digest"])
        return 0
    except TripwireError as exc:
        incident = {"outcome": "tripwire", "message": str(exc), "class": exc.incident_class,
                    "details": exc.incident}
        _write_json(arm_dir / "incident.json", incident)
        if exc.is_finite_alarm:
            trainer.save_incident_checkpoint(str(arm_dir / "incident.pth"), exc)
        return 70


def _last_heartbeat(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    for line in reversed(path.read_text().splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue  # A crash may leave one partial final JSONL line.
        if isinstance(value, dict):
            return value
    return None


def checkpoint_lineage(arm_dir: Path, manifest: Mapping[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Require both immutable paired checkpoints and their frozen world lineage."""
    paths = {"initial": arm_dir / "initial.pth", "final": arm_dir / "final.pth"}
    if any(not path.is_file() for path in paths.values()):
        return False, {"reason": "missing_initial_or_final_checkpoint"}
    try:
        states = {name: torch.load(path, map_location="cpu", weights_only=False)
                  for name, path in paths.items()}
    except (OSError, RuntimeError, ValueError) as exc:
        return False, {"reason": "unreadable_checkpoint", "error": str(exc)}
    for name, state in states.items():
        if not isinstance(state, Mapping) or state.get("h0_manifest_digest") != manifest["manifest_digest"]:
            return False, {"reason": "manifest_lineage_mismatch", "checkpoint": name}
        if state.get("effective_world_digest") != manifest["world_digest"]:
            return False, {"reason": "world_lineage_mismatch", "checkpoint": name}
        expected = manifest["configs"].get(arm_dir.name, {})
        if state.get("effective_seed") != expected.get("seed"):
            return False, {"reason": "seed_lineage_mismatch", "checkpoint": name}
    return True, {"initial_sha256": sha256_file(paths["initial"]), "final_sha256": sha256_file(paths["final"]),
                  "actual_agent_steps": states["final"].get("agent_steps"),
                  "requested_agent_steps": manifest["configs"][arm_dir.name]["eps_decay_steps"]}


def stop_process(process: Any, grace_seconds: float, now: Callable[[], float] = time.monotonic,
                 sleeper: Callable[[float], None] = time.sleep) -> str:
    """TERM the process group, then KILL it, and return confirmed-exit status."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return "already_exited"
    deadline = now() + grace_seconds
    while process.poll() is None and now() < deadline:
        sleeper(min(0.05, max(0.0, deadline - now())))
    killed = False
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
            killed = True
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=max(1.0, grace_seconds))
    except (subprocess.TimeoutExpired, TypeError):
        return "unconfirmed_exit"
    return "killed" if killed else "terminated"


def _run_evaluation(arm_dir: Path, manifest: Mapping[str, Any], timeout: float) -> tuple[bool, dict[str, Any]]:
    output = arm_dir / "evaluation.json"
    snapshots = arm_dir / "evaluation_snapshots"
    evaluation = manifest["evaluation"]
    root = Path(__file__).resolve().parents[2]
    command = [sys.executable, "-u", str(Path(__file__).with_name("tournament_eval.py")),
               str(arm_dir / "final.pth"), "--baseline", str(arm_dir / "initial.pth"), "--engine", "simd",
               "--evaluation-profile", evaluation["profile"], "--frames", str(evaluation["frames"]),
               "--config", str(root / "configs/promotion_mechanics_v2.yaml"), "--seeds", ",".join(map(str, evaluation["seeds"])),
               "--mixes", ",".join(evaluation["mixes"]), "--opponents", ",".join(evaluation["opponents"]),
               "--json-output", str(output), "--snapshot-dir", str(snapshots)]
    if "--gate" in command:
        raise AssertionError("H0 evaluation must never invoke promotion gate")
    # Evaluation has no learner heartbeat, but shares the parent wall/RSS/system
    # enforcement and process-group escalation so it cannot hang after a learner.
    try:
        process = subprocess.Popen(command, start_new_session=True, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, text=True)
        child = psutil.Process(process.pid)
        started = time.monotonic()
        while process.poll() is None:
            if child.memory_info().rss > 4 * GIB or psutil.virtual_memory().available < 6 * GIB:
                return False, {"command": command, "reason": "evaluation_resource_stop",
                               "termination": stop_process(process, 5.0)}
            if time.monotonic() - started > timeout:
                return False, {"command": command, "reason": "evaluation_wall_stop",
                               "termination": stop_process(process, 5.0)}
            time.sleep(0.25)
        process.wait()
    except (OSError, psutil.Error) as exc:
        return False, {"error": str(exc), "command": command}
    return process.returncode == 0, {"command": command, "returncode": process.returncode}


def run_plan(plan: DiagnosticPlan, *, popen: Callable[..., Any] = subprocess.Popen,
             evaluator: Callable[[Path, Mapping[str, Any], float], tuple[bool, dict[str, Any]]] = _run_evaluation,
             now: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
             process_factory: Callable[[int], Any] = psutil.Process,
             checkpoint_inspector: Callable[[Path, Mapping[str, Any]], tuple[bool, dict[str, Any]]] = checkpoint_lineage,
             manifest: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Run every frozen arm exactly once, recording every terminal result."""
    if manifest is None and (plan.output_dir / "manifest.json").is_file():
        # A caller that already froze the manifest may execute that exact plan;
        # this is not a retry path and does not add or replace any planned arm.
        manifest = json.loads((plan.output_dir / "manifest.json").read_text())
        manifest["_manifest_path"] = str(plan.output_dir / "manifest.json")
        manifest["_manifest_file_sha256"] = sha256_file(plan.output_dir / "manifest.json")
    elif manifest is None:
        manifest = freeze_manifest(plan)
    else:
        manifest = dict(manifest)
    results: list[dict[str, Any]] = []
    for arm in plan.arms:
        arm_dir = plan.output_dir / arm.name
        boundary = _verify_boundary(manifest)
        if boundary:
            result = {"arm": arm.name, "outcome": boundary}; results.append(result); continue
        spec_path = plan.output_dir / f"{arm.name}.worker.json"
        worker_spec: dict[str, Any] = {
            "arm_dir": str(arm_dir), "config": manifest["configs"][arm.name],
            "device": plan.device, "requested_steps": arm.requested_steps,
            "limits": asdict(plan.limits), "manifest_digest": manifest["manifest_digest"],
            "manifest_path": str(plan.output_dir / "manifest.json"),
        }
        worker_spec["worker_spec_digest"] = _digest_without(worker_spec, "worker_spec_digest")
        _write_json(spec_path, worker_spec)
        child_env = os.environ.copy()
        child_env.update({name: "2" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")})
        process = popen([sys.executable, "-u", str(Path(__file__)), "--worker-spec", str(spec_path)],
                        start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                        text=True, env=child_env)
        started = now()
        child = process_factory(process.pid) if process.poll() is None else None
        outcome: str | None = None
        incident: dict[str, Any] = {}
        while process.poll() is None:
            heartbeat = _last_heartbeat(arm_dir / "heartbeat.jsonl")
            available = psutil.virtual_memory().available
            if child is None:
                try:
                    child = process_factory(process.pid)
                except psutil.NoSuchProcess:
                    continue
            rss = child.memory_info().rss
            if rss > plan.limits.rss_bytes or available < plan.limits.available_bytes:
                outcome = "resource_stop"; incident = {"rss_bytes": rss, "available_bytes": available}; break
            if now() - started > plan.limits.wall_seconds:
                outcome = "wall_stop"; break
            if heartbeat is None and now() - started > plan.limits.no_heartbeat_seconds:
                outcome = "watchdog_timeout"; break
            if heartbeat and heartbeat.get("mps_driver_bytes") and heartbeat["mps_driver_bytes"] > plan.limits.mps_driver_bytes:
                outcome = "resource_stop"; incident = {"mps_driver_bytes": heartbeat["mps_driver_bytes"]}; break
            sleep(plan.limits.poll_seconds)
        if outcome:
            incident["termination"] = stop_process(process, plan.limits.term_grace_seconds, now, sleep)
        else:
            process.wait()
            outcome = (
                "completed" if process.returncode == 0 else
                ("tripwire" if process.returncode == 70 else
                 ("resource_stop" if process.returncode == 71 else "learner_exit_failure"))
            )
        lineage: dict[str, Any] = {}
        if outcome == "completed":
            complete, lineage = checkpoint_inspector(arm_dir, manifest)
            if not complete:
                outcome = "learner_exit_failure"
        boundary = _verify_boundary(manifest)
        if boundary:
            outcome = boundary
        result = {"arm": arm.name, "outcome": outcome, "returncode": process.returncode,
                  "initial": str(arm_dir / "initial.pth"), "final": str(arm_dir / "final.pth") if outcome == "completed" else None,
                  "incident": incident, "checkpoint_lineage": lineage}
        if outcome == "completed":
            # Learner exit is confirmed above, including when the worker returns quickly.
            before_eval = _verify_boundary(manifest)
            if before_eval:
                result["outcome"] = before_eval
            else:
                ok, receipt = evaluator(arm_dir, manifest, plan.limits.wall_seconds)
                result["evaluation"] = receipt
                post_eval_boundary = _verify_boundary(manifest)
                result["outcome"] = (
                    post_eval_boundary if post_eval_boundary else ("completed" if ok else "evaluation_failure")
                )
        if result["outcome"] not in OUTCOMES:
            raise RuntimeError(f"unknown H0 outcome {result['outcome']!r}")
        _write_json(arm_dir / "result.json", result)
        results.append(result)
    _write_json(plan.output_dir / "results.json", {"evaluation_status": EXPERIMENTAL_STATUS, "results": results})
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "shakedown", "screen"))
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--total-steps", type=int)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--rollout-len", type=int, default=16)
    parser.add_argument("--shakedown-receipt", type=Path,
                        help="Frozen G0 receipt containing observed_wall_seconds; required for screen mode.")
    parser.add_argument("--worker-spec", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.worker_spec is None:
        missing = [name for name in ("mode", "out_dir", "seed", "total_steps") if getattr(args, name) is None]
        if missing:
            parser.error("required outside --worker-spec: " + ", ".join("--" + name.replace("_", "-") for name in missing))
        if args.mode == "screen" and args.shakedown_receipt is None:
            parser.error("--screen requires --shakedown-receipt to freeze the wall projection")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.worker_spec is not None:
        return worker_main(args.worker_spec)
    arms = expected_arms(args.mode, args.seed, args.total_steps)
    # Smoke proves only wiring: one fixed world and scripted mix avoid a 12x5000 matrix.
    evaluation_seeds = (0,) if args.mode == "smoke" else tuple(range(12))
    mixes = ("scripted",) if args.mode == "smoke" else ("scripted", "mixed")
    limits = DiagnosticLimits()
    if args.mode == "screen":
        try:
            receipt = json.loads(args.shakedown_receipt.read_text())
            projection = float(receipt["observed_wall_seconds"])
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise SystemExit(f"invalid --shakedown-receipt: {exc}") from exc
        if projection <= 0:
            raise SystemExit("shakedown observed_wall_seconds must be positive")
        limits = DiagnosticLimits(wall_seconds=min(1800.0, projection * 1.25))
    plan = DiagnosticPlan(args.mode, args.out_dir, args.seed, args.device, args.envs, args.rollout_len,
                          arms, limits=limits, evaluation_seeds=evaluation_seeds, mixes=mixes)
    outcomes = run_plan(plan)
    return 0 if all(item["outcome"] == "completed" for item in outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
