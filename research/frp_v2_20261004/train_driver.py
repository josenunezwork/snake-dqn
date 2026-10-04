#!/usr/bin/env python3
"""FRP-v2 Stage 0 training driver: 2 arms x 5 seeds, one run at a time (Tier-1, Mac only).

Each run is ``src/scripts/apex_train.py`` with the pre-declared FRP-v2 recipe:

* weights-only resume of the step-0 checkpoint (champion_a5 x 0.25 heads; ``rescale.py``),
  learner contract 61/512/6/3/0.99 checked by the learner on load;
* the arm config (``configs/arm_<A>.yaml``: deployment world, A5's June reward unfloored
  x 0.25, death-length cap 2 (C) or 8 (M), Ape-X epsilon 0.1 ... 0.01 over 5 actors);
* gate-world actors (``--gate-world-spec``): full board, food x1.0, frozen ``dev_screen.POOL``
  opponents that respawn (strict frozen-mix rotation), terminal hero, v8 (lambda 8) on the
  hero with veto-routed exploration, hero-only transitions, H5000 (C) / H10000 (M) episodes
  with non-terminal truncation, world seeds from the fresh training stream
  ``apex-frp-v2-train-v1/seed<k>/actor<i>`` skipping every excluded seed;
* ``--max-replay-ratio 16``, ``--max-learner-updates 60000``, marks saved create-only at
  0 / 15000 / 30000 / 60000 updates (u0 = the loaded step-0 weights, F2 in situ);
* run seed ``2026100500 + k`` in both arms (paired PER / torch / actor streams).

Compute policy: the driver holds 3 shared CPU slot locks (pool 3) for the whole child
lifetime; the child runs 5 actors + learner + buffer at 1 thread each (<= 6 threads); AC
power, lid open and pmset thermal state are checked before start and polled fail-closed
during the run (``supervise.py``: power failure -> immediate cooperative stop; thermal
not-ok for > 5 min -> stop); ``caffeinate`` keeps the Mac awake. Outputs are create-only
under ``<root>/arm-<A>/seed-<k>/`` (a failed run is retried only into ``recovery-1``).

After the child exits the driver verifies: exit code 0, exit cause
``learner_update_budget``, every mark saved and hashing to its sidecar, and the u0 weights
bit-identical to the step-0 checkpoint. ``result.json`` records ``status: ok`` or the
failure reasons; ``run-all`` stops at the first failure.

Usage::

    ./venv/bin/python -m research.frp_v2_20261004.train_driver run-all
    ./venv/bin/python -m research.frp_v2_20261004.train_driver run --arm C --seed 0
    ./venv/bin/python -m research.frp_v2_20261004.train_driver plan      # print the commands
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v2_20261004 import common, spec  # noqa: E402

SCHEMA = f"{spec.SCHEMA_PREFIX}/train-run/v1"
STOP_FILE = "STOP"
SLOT_TIMEOUT_SECONDS = 600.0
EXPECTED_EXIT_CAUSE = "learner_update_budget"


def gate_world_spec(
    arm: str,
    seed: int,
    exclusions: Mapping[str, Any],
    *,
    purpose: Optional[str] = None,
    domain: str = spec.TRAIN_DOMAIN,
    horizon: Optional[int] = None,
) -> Dict[str, Any]:
    """The run's gate-world spec (JSON for ``apex_train --gate-world-spec``)."""
    from src.training.gate_world import GateWorldSpec

    built = GateWorldSpec(
        horizon=int(spec.ARM_HORIZON[arm] if horizon is None else horizon),
        pool=spec.pool_paths(),
        seed_domain=domain,
        seed_purpose=spec.train_purpose(seed) if purpose is None else purpose,
        excluded_seeds_path=str(exclusions["path"]),
        excluded_seeds_sha256=str(exclusions["sha256"]),
        roster_width=spec.ROSTER_WIDTH,
        veto=spec.VETO,
        veto_lambda=spec.VETO_LAMBDA,
        explore_through_veto=True,
        profile_digest=spec.PROFILE_DIGEST,
    )
    return built.to_dict()


def apex_train_command(
    arm: str,
    seed: int,
    out: Path,
    resume: Path,
    *,
    max_updates: int = spec.MAX_UPDATES,
    marks: Sequence[int] = spec.SAVED_MARKS,
    learning_off_frames: Optional[int] = None,
) -> List[str]:
    """The exact child command (paths inside ``out``)."""
    cmd = [
        str(spec.PYTHON),
        str(spec.REPO / "src" / "scripts" / "apex_train.py"),
        "--config",
        str(spec.ARM_CONFIGS[arm]),
        "--num-actors",
        str(spec.NUM_ACTORS),
        "--resume",
        str(resume),
        "--resume-mode",
        "weights-only",
        "--seed",
        str(spec.run_seed(seed)),
        "--checkpoint-dir",
        str(out / "checkpoints"),
        "--log-dir",
        str(out / "tensorboard"),
        "--save-interval",
        "1000000000",
        "--log-interval",
        str(spec.LOG_INTERVAL),
        "--actor-env-num-snakes",
        str(spec.ROSTER_WIDTH + 1),
        "--actor-board-scale",
        "1.0",
        "--actor-food-multiplier",
        "1.0",
        "--actor-boost-exploration-rate",
        str(spec.BOOST_EXPLORATION),
        "--actor-danger-exploration-rate",
        str(spec.DANGER_EXPLORATION),
        "--gate-world-spec",
        str(out / "gate_world.json"),
        "--stop-file",
        str(out / STOP_FILE),
        "--run-summary-out",
        str(out / "run_summary.json"),
        "--checkpoint-metadata",
        str(out / "checkpoint_metadata.json"),
        "--max-wall-time-seconds",
        str(spec.TRAIN_WALL_CAP_SECONDS),
    ]
    if learning_off_frames is not None:
        cmd += [
            "--learning-off",
            "--max-environment-transitions",
            str(int(learning_off_frames)),
            "--max-learner-updates",
            "1",
        ]
    else:
        cmd += [
            "--max-learner-updates",
            str(int(max_updates)),
            "--max-replay-ratio",
            str(spec.MAX_REPLAY_RATIO),
            "--save-at-updates",
            ",".join(str(int(m)) for m in marks),
        ]
    return cmd


def verify_u0(u0_path: Path, step0_path: Path) -> Dict[str, Any]:
    """F2 in situ: the u0 mark's online and target weights equal the step-0 online weights."""
    import torch

    u0 = torch.load(u0_path, map_location="cpu", weights_only=False)
    step0 = torch.load(step0_path, map_location="cpu", weights_only=False)
    reference = step0["dqn_state_dict"]
    problems = []
    for key in ("dqn_state_dict", "target_dqn_state_dict"):
        weights = u0.get(key) or {}
        if set(weights) != set(reference):
            problems.append(f"{key}: tensor names differ")
            continue
        for name, tensor in reference.items():
            if not torch.equal(weights[name], tensor):
                problems.append(f"{key}.{name} differs from the step-0 checkpoint")
    for key, expected in spec.CONTRACT.items():
        value = u0.get(key)
        if value is None or (float(value) if key == "gamma" else int(value)) != expected:
            problems.append(f"contract {key}={value!r}")
    if int(u0.get("step_count", -1)) != 0:
        problems.append(f"u0 step_count={u0.get('step_count')!r}")
    return {"identical": not problems, "problems": problems}


def verify_run(
    out: Path, step0_path: Path, marks: Sequence[int], expected_cause: str = EXPECTED_EXIT_CAUSE
) -> Dict[str, Any]:
    """Post-run checks; ``{"ok": bool, "reasons": [...], "marks": {...}, ...}``."""
    reasons: List[str] = []
    summary_path = out / "run_summary.json"
    if not summary_path.is_file():
        return {"ok": False, "reasons": ["run_summary.json missing"], "marks": {}}
    summary = common.read_json(summary_path)
    if summary.get("exit_cause") != expected_cause or not summary.get("completed"):
        reasons.append(
            f"exit cause {summary.get('exit_cause')!r} completed={summary.get('completed')}"
        )
    saved = summary.get("marks_saved") or {}
    marks_out: Dict[str, Any] = {}
    for mark in marks:
        row = saved.get(str(int(mark)))
        if row is None:
            reasons.append(f"mark {mark} not saved")
            continue
        path = Path(row["path"])
        if not path.is_file() or common.sha256_file(path) != row["sha256"]:
            reasons.append(f"mark {mark} does not hash to its recorded sha256")
            continue
        sidecar = Path(f"{path}.sha256")
        if not sidecar.is_file() or sidecar.read_text().split()[0] != row["sha256"]:
            reasons.append(f"mark {mark} sidecar missing or different")
        marks_out[str(int(mark))] = {"path": str(path), "sha256": row["sha256"]}
    u0 = None
    if "0" in marks_out:
        u0 = verify_u0(Path(marks_out["0"]["path"]), step0_path)
        if not u0["identical"]:
            reasons.extend(u0["problems"])
    replay = summary.get("replay") or {}
    ratio = replay.get("replay_ratio")
    if ratio is not None and ratio > spec.MAX_REPLAY_RATIO * 1.0001:
        reasons.append(f"replay ratio {ratio} exceeds the cap {spec.MAX_REPLAY_RATIO}")
    return {
        "ok": not reasons,
        "reasons": reasons,
        "marks": marks_out,
        "u0_check": u0,
        "exit_cause": summary.get("exit_cause"),
        "learner_updates": summary.get("learner_updates"),
        "replay": replay,
        "gate_world_hazard": (summary.get("gate_world") or {}).get("hazard"),
    }


def preflight(arm: str, seed: int, out: Path) -> Dict[str, Any]:
    """Inputs every run needs (raises on any problem; no side effects)."""
    from research.frp_v2_20261004.namespaces import load_namespace_report
    from research.frp_v2_20261004.rescale import load_step0

    if arm not in spec.ARMS or int(seed) not in spec.SEEDS:
        raise ValueError(f"unknown arm/seed {arm}/{seed}")
    if out.exists():
        raise FileExistsError(f"{out} already exists (create-only; retry into recovery-1)")
    step0 = load_step0()
    report = load_namespace_report()
    for path, sha in spec.pool_paths():
        if common.sha256_file(path) != sha:
            raise ValueError(f"pool checkpoint {path} does not match its pinned sha256")
    return {"step0": step0, "exclusions": report["training_exclusions"]}


def run_one(
    arm: str,
    seed: int,
    *,
    out: Optional[Path] = None,
    resume: Optional[Path] = None,
    max_updates: int = spec.MAX_UPDATES,
    marks: Sequence[int] = spec.SAVED_MARKS,
    purpose: Optional[str] = None,
    label: str = "train",
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """One supervised training run; returns (and writes) its ``result.json``."""
    from research.frp_v2_20261004.supervise import child_env, run_supervised

    out = Path(out or spec.train_dir(arm, seed))
    inputs = preflight(arm, seed, out)
    step0_path = Path(inputs["step0"]["checkpoint"]["path"])
    resume = Path(resume or step0_path)
    state = common.guard_state()
    refusal = common.require_guard_ok(state)
    if refusal:
        raise RuntimeError(f"refusing to start: {refusal}")
    slots = common.acquire_slots(spec.TRAIN_SLOTS, SLOT_TIMEOUT_SECONDS)
    try:
        out.mkdir(parents=True)
        gate = gate_world_spec(arm, seed, inputs["exclusions"], purpose=purpose)
        common.write_new_json(out / "gate_world.json", gate)
        metadata = {
            "study": spec.STUDY_ID,
            "label": label,
            "arm": arm,
            "seed": int(seed),
            "run_seed": spec.run_seed(seed),
            "resume": {"path": str(resume), "sha256": common.sha256_file(resume)},
            "step0_sha256": inputs["step0"]["checkpoint"]["sha256"],
            **dict(extra_metadata or {}),
        }
        common.write_new_json(out / "checkpoint_metadata.json", metadata)
        cmd = apex_train_command(arm, seed, out, resume, max_updates=max_updates, marks=marks)
        intent = {
            "schema": SCHEMA,
            "authority": spec.AUTHORITY,
            "created_utc": common.utc_now(),
            "git": common.git_state(),
            "package": common.package_hashes(),
            "arm": arm,
            "seed": int(seed),
            "label": label,
            "command": cmd,
            "command_shell": shlex.join(cmd),
            "env_overrides": dict(sorted(child_env({}).items())),
            "gate_world": gate,
            "metadata": metadata,
            "guard_at_start": state,
            "slots": {"root": str(spec.SLOT_LOCK_ROOT), "held": spec.TRAIN_SLOTS, "pool": 3},
            "marks": [int(m) for m in marks],
            "max_updates": int(max_updates),
        }
        common.write_new_json(out / "intent.json", intent)
        outcome = run_supervised(cmd, log_path=out / "train.log", stop_file=out / STOP_FILE)
    finally:
        common.release_slots(slots)
    check = verify_run(out, step0_path if label == "train" else resume, marks)
    if label != "train" and "0" in check.get("marks", {}):
        # Extension: u0 must equal the resumed checkpoint's weights (not step-0's).
        check["u0_check"] = verify_u0(Path(check["marks"]["0"]["path"]), resume)
    reasons = list(check["reasons"])
    if outcome["returncode"] != 0:
        reasons.insert(0, f"apex_train exit code {outcome['returncode']}")
    if outcome["stop_reason"]:
        reasons.insert(0, f"stopped by guard: {outcome['stop_reason']}")
    result = {
        "schema": SCHEMA,
        "finished_utc": common.utc_now(),
        "status": "ok" if not reasons else "failed",
        "reasons": reasons,
        "arm": arm,
        "seed": int(seed),
        "label": label,
        "supervision": outcome,
        **{k: v for k, v in check.items() if k not in ("ok", "reasons")},
    }
    common.write_new_json(out / "result.json", result)
    print(
        f"[frp-v2] {label} arm {arm} seed {seed}: {result['status']}"
        + (f" ({'; '.join(reasons)})" if reasons else "")
    )
    return result


def run_status(arm: str, seed: int, root: Optional[Path] = None) -> Optional[str]:
    """``ok`` / ``failed`` / ``incomplete`` (dir without result) / ``None`` (not started)."""
    out = spec.train_dir(arm, seed, root)
    recovery = out / "recovery-1"
    for candidate in (recovery, out):
        result = candidate / "result.json"
        if result.is_file():
            return str(common.read_json(result).get("status"))
    return "incomplete" if out.exists() else None


def completed_run_dir(arm: str, seed: int, root: Optional[Path] = None) -> Path:
    """The run dir whose ``result.json`` says ok (the original, else ``recovery-1``)."""
    out = spec.train_dir(arm, seed, root)
    for candidate in (out, out / "recovery-1"):
        result = candidate / "result.json"
        if result.is_file() and common.read_json(result).get("status") == "ok":
            return candidate
    raise FileNotFoundError(f"no completed training run for arm {arm} seed {seed}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan", help="print the 10 run commands (no side effects)")
    one = sub.add_parser("run", help="one run")
    one.add_argument("--arm", choices=spec.ARMS, required=True)
    one.add_argument("--seed", type=int, choices=spec.SEEDS, required=True)
    one.add_argument(
        "--recovery", action="store_true", help="retry a failed run into <run>/recovery-1"
    )
    sub.add_parser("run-all", help="the 10 runs in RUN_ORDER, skipping ok runs, stop on failure")
    sub.add_parser("status", help="print every run's status")
    ext = sub.add_parser("extend", help="the one pre-declared extension (Phase 2 EXTEND_ONCE)")
    ext.add_argument("--arm", choices=spec.ARMS, required=True)
    ext.add_argument("--phase2-summary", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "plan":
        for arm, seed in spec.RUN_ORDER:
            out = spec.train_dir(arm, seed)
            print(shlex.join(apex_train_command(arm, seed, out, spec.STEP0_DIR / spec.STEP0_NAME)))
        return 0
    if args.command == "status":
        for arm, seed in spec.RUN_ORDER:
            print(arm, seed, run_status(arm, seed))
        return 0
    if args.command == "run":
        out = spec.train_dir(args.arm, args.seed)
        if args.recovery:
            if run_status(args.arm, args.seed) == "ok":
                return common.die("refusing: the original run is ok")
            out = out / "recovery-1"
        result = run_one(args.arm, args.seed, out=out)
        return 0 if result["status"] == "ok" else 1
    if args.command == "run-all":
        for arm, seed in spec.RUN_ORDER:
            status = run_status(arm, seed)
            if status == "ok":
                print(f"[frp-v2] arm {arm} seed {seed}: already ok, skipped")
                continue
            if status is not None:
                return common.die(
                    f"arm {arm} seed {seed} is {status}: inspect it, then retry once with "
                    f"'run --arm {arm} --seed {seed} --recovery' (governance: one recovery)",
                    1,
                )
            result = run_one(arm, seed)
            if result["status"] != "ok":
                return 1
        return 0
    if args.command == "extend":
        return extend(args.arm, args.phase2_summary)
    return 2


def extend(arm: str, phase2_summary: Path) -> int:
    """The single pre-declared extension: 60k more updates from each seed's u60000.

    Allowed only when the Phase 2 summary's decision is ``EXTEND_ONCE`` for ``arm``. The
    continuation is weights-only (fresh Adam and replay warm-up; the distributed recipe
    cannot resume its optimizer across a changed beta horizon) on the fresh actor stream
    ``seed<k>/ext/actor<i>``; its marks are u0 (= u60000) and u60000 (= 120k updates total).
    """
    summary = common.read_json(phase2_summary)
    decision = summary.get("decision") or {}
    if decision.get("status") != "EXTEND_ONCE" or decision.get("cell", "").split("@")[0] != arm:
        return common.die(f"refusing: Phase 2 decision is {decision.get('status')!r} for {arm}")
    for seed in spec.SEEDS:
        base = completed_run_dir(arm, seed)
        out = spec.train_dir(arm, seed) / "extension"
        if out.exists() and (out / "result.json").is_file():
            if common.read_json(out / "result.json").get("status") == "ok":
                continue
            return common.die(f"extension for seed {seed} exists and is not ok", 1)
        u60 = Path(common.read_json(base / "result.json")["marks"][str(spec.MAX_UPDATES)]["path"])
        result = run_one(
            arm,
            seed,
            out=out,
            resume=u60,
            max_updates=spec.EXTENSION_UPDATES - spec.MAX_UPDATES,
            marks=(0, spec.EXTENSION_UPDATES - spec.MAX_UPDATES),
            purpose=spec.train_purpose(seed, extension=True),
            label="extension",
            extra_metadata={
                "extension_of": str(base),
                "total_updates_at_last_mark": spec.EXTENSION_UPDATES,
                "phase2_summary_sha256": common.sha256_file(phase2_summary),
            },
        )
        if result["status"] != "ok":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
