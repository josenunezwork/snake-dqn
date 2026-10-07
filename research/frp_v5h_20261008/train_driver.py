#!/usr/bin/env python3
"""FRP-v5-H training driver: arm H5 (decision) and arm C (control), seeds 30-37, on the Mac.

Each run is ``src/scripts/apex_train.py`` with FRP-v4 arm R4's recipe, warm-started weights-only
(fresh Adam, target = online) from the arm's step 0 (``step0.py``):

* **H5** = ``configs/arm_H5.yaml`` (R4 with gamma 0.995 and target period 1000) from frp3-s12
  with its value / advantage output layers x2 and contract gamma 0.995; run seed
  ``2026100800 + seed`` (2026100830 ... 2026100837).
* **C** = ``configs/arm_C.yaml`` (R4 unchanged) from frp3-s12 read in place; run seed
  ``2026100830 + seed`` (2026100860 ... 2026100867).
* Both: gate-world actors with the per-episode sampled frozen / scripted / mixed strict roster,
  v8 (lambda 8) + the route filter, hero-only rows, H10000 episodes with non-terminal
  truncation; world seeds ``apex-frp-v5h-train-v1/seed<k>/actor<i>`` (shared by the two arms of
  a seed) skipping every excluded seed; ``--max-replay-ratio 16``, ``--max-learner-updates
  60000``, marks saved create-only at 0 / 30000 / 60000 updates (u0 = the loaded step-0 weights).

Compute (Mac): a run holds the 3 shared CPU slots (pool 3) for the child's lifetime (5 actors +
learner + buffer at 1 thread each), AC power / lid / pmset thermal are checked before the start
and polled every 15 s (a failing guard stops the child cooperatively: ``guard_stopped``, rerun
fresh), wall cap 2 h. Outputs are create-only under ``<root>/arm-<A>/seed-<k>/`` (attempts ``.``,
``recovery-1``, ...). ``run-all`` runs the 16 runs in ``spec.RUN_ORDER`` (H5 then C per seed), one
at a time.

Before a run starts (``preflight``): a ratification for this clean checkout (time box), both
arms' step-0 checkpoints and the namespace report re-verified, the fidelity verdict PASS
(F1'-F7 and the hazard check), the hazard check's wall projection inside the cap. After the child
exits: exit code 0, exit cause ``learner_update_budget``, every mark saved and hashing to its
sidecar, u0 bit-identical to the arm's step 0 (online and target) with the arm's contract, replay
ratio <= 16, the mixed roster realised, and the runtime horizon contract (learner and every
actor's gamma / n-step / target period = the arm's). The TD-target clamp fraction is recorded per
mark (descriptive).

Usage::

    python -m research.frp_v5h_20261008.train_driver run --arm H5 --seed 30
    python -m research.frp_v5h_20261008.train_driver run-all      # the 16 runs in order
    python -m research.frp_v5h_20261008.train_driver plan [--arm H5]
    python -m research.frp_v5h_20261008.train_driver status
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v5h_20261008 import common, spec  # noqa: E402

SCHEMA = f"{spec.SCHEMA_PREFIX}/train-run/v1"
STOP_FILE = "STOP"
SLOT_TIMEOUT_SECONDS = 600.0
EXPECTED_EXIT_CAUSE = "learner_update_budget"
ATTEMPT_RULE = (
    "guard-stopped attempts (AC, lid, thermal) rerun fresh into recovery-N with the same seeds "
    "and streams; at most one attempt may fail for any other reason (--recovery); a second "
    "such failure is a KILL (no science)"
)


def gate_world_spec(
    seed: int,
    exclusions: Mapping[str, Any],
    *,
    arm: str = spec.ARM_H5,
    purpose: Optional[str] = None,
    domain: str = spec.TRAIN_DOMAIN,
    horizon: Optional[int] = None,
    explore_filter: str = spec.EXPLORATION_FILTER,
    roster_mode: str = spec.ROSTER_MODE,
) -> Dict[str, Any]:
    """The run's gate-world spec (JSON for ``apex_train --gate-world-spec``).

    ``explore_filter`` is the ratified filter (drivers pass it from ``ratify``);
    ``roster_mode`` is ``mix_sampled`` (v3's training roster) unless a check overrides it."""
    from src.training.gate_world import GateWorldSpec

    built = GateWorldSpec(
        horizon=int(spec.HORIZONS[arm] if horizon is None else horizon),
        pool=spec.pool_paths(),
        seed_domain=domain,
        seed_purpose=spec.train_purpose(seed, arm) if purpose is None else purpose,
        excluded_seeds_path=str(exclusions["path"]),
        excluded_seeds_sha256=str(exclusions["sha256"]),
        roster_width=spec.ROSTER_WIDTH,
        veto=spec.VETO,
        veto_lambda=spec.VETO_LAMBDA,
        explore_through_veto=True,
        profile_digest=spec.PROFILE_DIGEST,
        explore_filter=explore_filter,
        roster_mode=roster_mode,
    )
    return built.to_dict()


def apex_train_command(
    seed: int,
    out: Path,
    resume: Path,
    *,
    arm: str = spec.ARM_H5,
    max_updates: int = spec.MAX_UPDATES,
    marks: Sequence[int] = spec.SAVED_MARKS,
    learning_off_frames: Optional[int] = None,
    num_actors: int = spec.NUM_ACTORS,
) -> List[str]:
    """The exact child command (paths inside ``out``)."""
    cmd = [
        str(spec.PYTHON),
        str(spec.REPO / "src" / "scripts" / "apex_train.py"),
        "--config",
        str(spec.ARM_CONFIGS[arm]),
        "--num-actors",
        str(int(num_actors)),
        "--resume",
        str(resume),
        "--resume-mode",
        "weights-only",
        "--seed",
        str(spec.run_seed(seed, arm)),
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
        str(spec.train_wall_cap_seconds()),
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


def verify_u0(u0_path: Path, step0_path: Path, arm: str = spec.ARM_H5) -> Dict[str, Any]:
    """F2 in situ: the u0 mark's online and target weights equal the step-0 online weights, and
    the mark carries ``arm``'s contract (gamma 0.995 for H5, 0.99 for C)."""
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
    for key, expected in spec.contract(arm).items():
        value = u0.get(key)
        if value is None or (float(value) if key == "gamma" else int(value)) != expected:
            problems.append(f"contract {key}={value!r}")
    if int(u0.get("step_count", -1)) != 0:
        problems.append(f"u0 step_count={u0.get('step_count')!r}")
    return {"identical": not problems, "problems": problems}


def roster_realisation_problems(summary: Mapping[str, Any]) -> List[str]:
    """Why a run's ``gate_world.by_mix`` block does not show the mixed roster (empty = realised).

    The counters come from the worlds the actors actually built (not from the sampler's
    formula). A run must show

    * every mix played and a scripted opponent slot seen;
    * the finished episodes' mix shares within ``spec.RUN_ROSTER_SIGMA`` binomial sigmas of 1/3
      (the draw is iid per episode with equal probability; hero-frame shares are not gated, they
      depend on how long each mix's episodes survive);
    * the slot accounting exact: every episode built ``spec.ROSTER_WIDTH`` opponent slots and
      ``spec.SCRIPTED_SLOTS_PER_EPISODE[mix]`` of them scripted (0 / 5 / 2 per frozen / scripted /
      mixed episode), so a roster that is not the strict one, or scripted opponents missing from
      the world, cannot pass;
    * the mean scripted slots per episode within the same sigmas of 7/3 (a scripted-slot share of
      7/15).
    """
    by_mix = (summary.get("gate_world") or {}).get("by_mix")
    if not by_mix:
        return ["run summary has no per-mix block (not a mixed-roster run)"]
    problems = []
    episodes = {m: int((by_mix.get("episodes") or {}).get(m, 0)) for m in spec.MIXES}
    for mix in spec.MIXES:
        if episodes[mix] < 1:
            problems.append(f"mix {mix!r} was never played")
    scripted = int(by_mix.get("scripted_opponent_slots", 0))
    if scripted < 1:
        problems.append("no scripted opponent slot was ever built")
    total = sum(episodes.values())
    if total < 1:
        return problems
    problems += [
        f"episode shares: {p}" for p in common.share_problems(episodes, spec.RUN_ROSTER_SIGMA)
    ]
    slots = int(by_mix.get("opponent_slots", 0))
    if slots != spec.ROSTER_WIDTH * total:
        problems.append(
            f"{slots} opponent slots for {total} episodes, expected {spec.ROSTER_WIDTH} per "
            f"episode ({spec.ROSTER_WIDTH * total})"
        )
    expected_scripted = sum(episodes[m] * spec.SCRIPTED_SLOTS_PER_EPISODE[m] for m in spec.MIXES)
    if scripted != expected_scripted:
        problems.append(
            f"{scripted} scripted opponent slots for episodes {episodes}, expected "
            f"{expected_scripted} ({dict(spec.SCRIPTED_SLOTS_PER_EPISODE)} per episode)"
        )
    problems += [
        f"scripted slots: {p}"
        for p in common.scripted_slot_problems(scripted / total, total, spec.RUN_ROSTER_SIGMA)
    ]
    return problems


def horizon_contract_problems(
    arm: str, summary: Mapping[str, Any], actors_expected: int = spec.NUM_ACTORS
) -> List[str]:
    """Why a run summary does not show ``arm``'s runtime horizon contract (empty = it does):
    the learner's gamma / n-step / target period / clip and every actor process's own gamma /
    n-step (reported by the actor itself), plus a TD-target clamp record."""
    problems: List[str] = []
    learner = summary.get("learner_contract") or {}
    want = {
        "gamma": spec.GAMMAS[arm],
        "n_step": spec.N_STEP,
        "target_update_freq": spec.TARGET_PERIODS[arm],
        "q_value_clip": spec.Q_VALUE_CLIP,
    }
    for key, value in want.items():
        if learner.get(key) is None or float(learner[key]) != float(value):
            problems.append(f"learner {key}={learner.get(key)!r} (expected {value})")
    actors = (summary.get("gate_world") or {}).get("per_actor") or []
    ids = sorted(int(r["actor_id"]) if isinstance(r.get("actor_id"), int) else -1 for r in actors)
    if ids != list(range(int(actors_expected))):
        problems.append(f"per-actor rows for actors {ids}, expected 0..{int(actors_expected) - 1}")
    for row in actors:
        contract = row.get("actor_contract") or {}
        if contract.get("gamma") is None or float(contract["gamma"]) != spec.GAMMAS[arm]:
            problems.append(f"actor {row.get('actor_id')} gamma={contract.get('gamma')!r}")
        if contract.get("n_step") is None or int(contract["n_step"]) != spec.N_STEP:
            problems.append(f"actor {row.get('actor_id')} n_step={contract.get('n_step')!r}")
    if not (summary.get("td_target_clamp") or {}).get("targets"):
        problems.append("no TD-target clamp record")
    return problems


def verify_run(
    out: Path,
    step0_path: Path,
    marks: Sequence[int],
    expected_cause: str = EXPECTED_EXIT_CAUSE,
    arm: str = spec.ARM_H5,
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
        marks_out[str(int(mark))] = {
            "path": str(path),
            "sha256": row["sha256"],
            "td_target_clamp": row.get("td_target_clamp"),
        }
    u0 = None
    if "0" in marks_out:
        u0 = verify_u0(Path(marks_out["0"]["path"]), step0_path, arm=arm)
        if not u0["identical"]:
            reasons.extend(u0["problems"])
    replay = summary.get("replay") or {}
    ratio = replay.get("replay_ratio")
    if ratio is not None and ratio > spec.MAX_REPLAY_RATIO * 1.0001:
        reasons.append(f"replay ratio {ratio} exceeds the cap {spec.MAX_REPLAY_RATIO}")
    reasons.extend(roster_realisation_problems(summary))
    reasons.extend(horizon_contract_problems(arm, summary))
    gate_world = summary.get("gate_world") or {}
    return {
        "ok": not reasons,
        "reasons": reasons,
        "marks": marks_out,
        "u0_check": u0,
        "exit_cause": summary.get("exit_cause"),
        "learner_updates": summary.get("learner_updates"),
        "replay": replay,
        "gate_world_hazard": gate_world.get("hazard"),
        "gate_world_by_mix": gate_world.get("by_mix"),
        "exploration_merged": gate_world.get("exploration"),
        "exploration_by_actor": exploration_by_actor(summary),
        "learner_contract": summary.get("learner_contract"),
        "actor_contracts": [
            {"actor_id": r.get("actor_id"), **(r.get("actor_contract") or {})}
            for r in gate_world.get("per_actor") or []
        ],
        "td_target_clamp": summary.get("td_target_clamp"),
    }


def arm_config_problems(arm: str) -> List[str]:
    """The arm's config, parsed by the project's own loader, carries the pre-declared death-length
    cap (8), reward scale, gamma (0.995 H5 / 0.99 C), n-step 3 and target period (1000 H5 / 2500
    C) in both the training and apex sections (what every spawned actor and the learner load)."""
    from src.core.config_loader import load_config

    config = load_config(str(spec.ARM_CONFIGS[arm]))
    rewards = config.rewards
    problems = []
    for section, key, want in (
        ("training", "gamma", spec.GAMMAS[arm]),
        ("apex", "gamma", spec.GAMMAS[arm]),
        ("apex", "n_step", spec.N_STEP),
        ("training", "target_update_frequency", spec.TARGET_PERIODS[arm]),
        ("apex", "target_update_freq", spec.TARGET_PERIODS[arm]),
    ):
        value = getattr(getattr(config, section), key)
        if float(value) != float(want):
            problems.append(f"{section}.{key} {value} != {want}")
    if float(rewards.death_length_cap) != spec.DEATH_LENGTH_CAPS[arm]:
        problems.append(
            f"death_length_cap {rewards.death_length_cap} != {spec.DEATH_LENGTH_CAPS[arm]}"
        )
    if float(rewards.scale) != spec.REWARD_SCALE:
        problems.append(f"rewards.scale {rewards.scale} != {spec.REWARD_SCALE}")
    return problems


def preflight(
    seed: int,
    out: Path,
    *,
    arm: str = spec.ARM_H5,
    fidelity_root: Path = spec.FIDELITY_ROOT,
) -> Dict[str, Any]:
    """Inputs every run needs (raises on any problem; no side effects).

    Fail closed on: no valid ratification for this clean checkout (or the time box has ended),
    the step-0 checkpoint or namespace report not verifying, a pool checkpoint changing, the
    fidelity verdict not being PASS (F1-F6 and the hazard check, read in-process from their
    result files) or not matching these inputs, the ratified exploration filter and the
    mixed-roster mode, or the hazard check projecting the run past the wall cap.
    """
    from research.frp_v5h_20261008.fidelity import fidelity_problems, verdict_snapshot
    from research.frp_v5h_20261008.namespaces import load_namespace_report
    from research.frp_v5h_20261008.ratify import load_ratification
    from research.frp_v5h_20261008.step0 import load_step0

    if int(seed) not in spec.SEEDS:
        raise ValueError(f"unknown seed {seed}")
    if arm not in spec.ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    config_problems = arm_config_problems(arm)
    if config_problems:
        raise ValueError(f"arm {arm} config: {config_problems}")
    if out.exists():
        raise FileExistsError(f"{out} already exists (create-only)")
    ratification = load_ratification()
    step0_c = load_step0(arm=spec.ARM_C)
    step0_h5 = load_step0(arm=spec.ARM_H5)
    step0 = step0_h5 if arm == spec.ARM_H5 else step0_c
    report = load_namespace_report()
    for path, sha in spec.pool_paths():
        if common.sha256_file(path) != sha:
            raise ValueError(f"pool checkpoint {path} does not match its pinned sha256")
    fidelity = verdict_snapshot(fidelity_root, arm=arm)
    problems = fidelity_problems(
        fidelity, step0_c, report, ratification, arm=arm, step0_h5=step0_h5
    )
    if fidelity["stage0_fidelity"] != "PASS" or problems:
        raise RuntimeError(
            f"refusing: fidelity is {fidelity['stage0_fidelity']} "
            f"(no training before fidelity PASS){'; ' + '; '.join(problems) if problems else ''}"
        )
    projection = (fidelity.get("wall_projection") or {}).get(arm) or {}
    if projection.get("exceeds_cap"):
        raise RuntimeError(
            f"refusing: the hazard check projects the run at "
            f"{projection.get('projected_seconds'):.0f} s, past the "
            f"{spec.train_wall_cap_seconds()} s wall cap (raise it only with a new intent)"
        )
    return {
        "step0": step0,
        "exclusions": report["training_exclusions"],
        "ratification": ratification,
        "fidelity": fidelity,
        "wall_projection": projection,
    }


def exploration_by_actor(summary: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Per-actor effective exploration rows of a run summary's ``gate_world`` block."""
    rows = []
    for row in (summary.get("gate_world") or {}).get("per_actor") or []:
        rows.append({"actor_id": row.get("actor_id"), **(row.get("exploration") or {})})
    return rows


def run_one(
    seed: int,
    *,
    arm: str = spec.ARM_H5,
    out: Optional[Path] = None,
    resume: Optional[Path] = None,
    max_updates: int = spec.MAX_UPDATES,
    marks: Sequence[int] = spec.SAVED_MARKS,
    attempt_kind: str = "first",
) -> Dict[str, Any]:
    """One supervised training run; returns (and writes) its ``result.json``.

    ``status`` is ``ok``, ``guard_stopped`` (the compute guard asked the child to stop: rerun
    fresh, not a failure) or ``failed``.
    """
    from research.frp_v5h_20261008.ratify import ratification_record
    from research.frp_v5h_20261008.supervise import child_env, run_supervised

    out = Path(out or spec.train_dir(seed, arm=arm))
    inputs = preflight(seed, out, arm=arm)
    step0_path = Path(inputs["step0"]["checkpoint"]["path"])
    resume = Path(resume or step0_path)
    explore_filter = inputs["ratification"]["exploration_filter"]
    slots = spec.train_slots()
    with common.guarded_slots(slots, SLOT_TIMEOUT_SECONDS) as state:
        out.mkdir(parents=True)
        gate = gate_world_spec(seed, inputs["exclusions"], arm=arm, explore_filter=explore_filter)
        common.write_new_json(out / "gate_world.json", gate)
        metadata = {
            "study": spec.STUDY_ID,
            "label": "train",
            "arm": arm,
            "seed": int(seed),
            "run_seed": spec.run_seed(seed, arm),
            "resume": {"path": str(resume), "sha256": common.sha256_file(resume)},
            "step0_sha256": inputs["step0"]["checkpoint"]["sha256"],
            "exploration_filter": explore_filter,
            "roster_mode": gate["roster_mode"],
        }
        common.write_new_json(out / "checkpoint_metadata.json", metadata)
        cmd = apex_train_command(seed, out, resume, arm=arm, max_updates=max_updates, marks=marks)
        intent = {
            "schema": SCHEMA,
            "authority": spec.AUTHORITY,
            "created_utc": common.utc_now(),
            "driver_pid": os.getpid(),
            "git": common.git_state(),
            "platform": common.podenv.platform_record(),
            "package": common.package_hashes(),
            "ratification": ratification_record(inputs["ratification"]),
            "fidelity_verdict": inputs["fidelity"],
            "wall_projection": inputs["wall_projection"],
            "arm": arm,
            "seed": int(seed),
            "attempt": {"dir": str(out), "kind": attempt_kind},
            "attempt_rule": ATTEMPT_RULE,
            "command": cmd,
            "command_shell": shlex.join(cmd),
            "env_overrides": dict(sorted(child_env({}).items())),
            "gate_world": gate,
            "metadata": metadata,
            "guard_at_start": state,
            "slots": {
                "root": os.environ.get(common.podenv.SLOT_ROOT_ENV, str(spec.SLOT_LOCK_ROOT)),
                "held": slots,
                "pool": os.environ.get(common.podenv.SLOT_POOL_ENV, spec.SLOT_POOL),
            },
            "wall_cap_seconds": spec.train_wall_cap_seconds(),
            "marks": [int(m) for m in marks],
            "max_updates": int(max_updates),
        }
        common.write_new_json(out / "intent.json", intent)
        outcome = run_supervised(cmd, log_path=out / "train.log", stop_file=out / STOP_FILE)
    check = verify_run(out, step0_path, marks, arm=arm)
    reasons = list(check["reasons"])
    if outcome["returncode"] != 0:
        reasons.insert(0, f"apex_train exit code {outcome['returncode']}")
    if outcome["stop_reason"]:
        reasons.insert(0, f"stopped by guard: {outcome['stop_reason']}")
    status = "ok" if not reasons else ("guard_stopped" if outcome["stop_reason"] else "failed")
    result = {
        "schema": SCHEMA,
        "finished_utc": common.utc_now(),
        "status": status,
        "reasons": reasons,
        "arm": arm,
        "seed": int(seed),
        "attempt_kind": attempt_kind,
        "exploration_filter": explore_filter,
        "roster_mode": gate["roster_mode"],
        "supervision": outcome,
        **{k: v for k, v in check.items() if k not in ("ok", "reasons")},
    }
    common.write_new_json(out / "result.json", result)
    print(
        f"[frp-v5h] train {arm} seed {seed} ({out.name}): {result['status']}"
        + (f" ({'; '.join(reasons)})" if reasons else "")
    )
    return result


def run_status(seed: int, root: Optional[Path] = None, arm: str = spec.ARM_H5) -> Optional[str]:
    """The latest attempt's status (``ok`` / ``failed`` / ``guard_stopped`` / ``incomplete``
    / ``running``), or ``None`` when the run has not started."""
    return common.attempt_summary(spec.train_dir(seed, root, arm), common.run_attempt_status)[
        "latest"
    ]


def completed_attempt_dir(base: Path) -> Path:
    """The attempt under ``base`` whose ``result.json`` says ok."""
    for candidate in common.attempt_dirs(base):
        if common.run_attempt_status(candidate) == "ok":
            return candidate
    raise FileNotFoundError(f"no completed attempt under {base}")


def completed_run_dir(seed: int, root: Optional[Path] = None, arm: str = spec.ARM_H5) -> Path:
    """The training attempt whose ``result.json`` says ok (the original or a recovery-N)."""
    return completed_attempt_dir(spec.train_dir(seed, root, arm))


def start_attempt(base: Path, recovery: bool) -> tuple:
    """``(dir, kind)`` of the next attempt under ``base`` (``common.next_attempt_dir``)."""
    return common.next_attempt_dir(base, common.run_attempt_status, recovery)


def run_all(arm: Optional[str] = None, poll_seconds: float = 60.0) -> int:
    """The runs in ``spec.RUN_ORDER`` (H5 then C per seed; one arm only if ``arm`` is given), one
    at a time: skip ok, rerun guard-stopped, stop on a failure. Before each start it waits (polls)
    until the AC / lid / thermal guard is ok and the 3 shared slots are free (other agents' slot
    locks are respected; never on battery)."""
    import time

    for run_arm, seed in spec.RUN_ORDER:
        if arm is not None and run_arm != arm:
            continue
        base = spec.train_dir(seed, arm=run_arm)
        while True:
            status = run_status(seed, arm=run_arm)
            if status == "ok":
                print(f"[frp-v5h] {run_arm} seed {seed}: ok", flush=True)
                break
            try:
                out, kind = start_attempt(base, recovery=False)
            except common.AttemptRefused as exc:
                return common.die(f"{run_arm} seed {seed}: {exc}", 1)
            common.wait_for_guard(poll_seconds)
            try:
                result = run_one(seed, arm=run_arm, out=out, attempt_kind=kind)
            except TimeoutError as exc:  # the shared slots stayed busy (another agent)
                print(f"[frp-v5h] {run_arm} seed {seed}: waiting for slots ({exc})", flush=True)
                time.sleep(poll_seconds)
                continue
            except RuntimeError as exc:
                if str(exc).startswith("refusing to start:"):  # the guard flipped meanwhile
                    print(f"[frp-v5h] {run_arm} seed {seed}: {exc}; waiting", flush=True)
                    continue
                where = "after it started" if out.exists() else "not started"
                return common.die(f"{run_arm} seed {seed}: {where}: {exc}", 1)
            except Exception as exc:
                where = "after it started" if out.exists() else "not started"
                return common.die(f"{run_arm} seed {seed}: {where}: {exc!r}", 1)
            if result["status"] == "failed":
                return 1
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="print the run commands (no side effects)")
    plan.add_argument("--arm", choices=spec.ARMS, default=None)
    one = sub.add_parser("run", help="one run (the next attempt of that arm and seed)")
    one.add_argument("--arm", choices=spec.ARMS, required=True)
    one.add_argument("--seed", type=int, choices=spec.SEEDS, required=True)
    one.add_argument(
        "--recovery",
        action="store_true",
        help="the one mechanical recovery after a non-guard failure (next recovery-N)",
    )
    every = sub.add_parser("run-all", help="the 16 runs in RUN_ORDER (or one arm's 8)")
    every.add_argument("--arm", choices=spec.ARMS, default=None)
    sub.add_parser("status", help="print every run's attempts")
    args = parser.parse_args(argv)

    if args.command == "plan":
        for arm, seed in spec.RUN_ORDER:
            if args.arm in (None, arm):
                print(
                    shlex.join(
                        apex_train_command(
                            seed, spec.train_dir(seed, arm=arm), spec.step0_path(arm=arm), arm=arm
                        )
                    )
                )
        return 0
    if args.command == "status":
        for arm, seed in spec.RUN_ORDER:
            summary = common.attempt_summary(
                spec.train_dir(seed, arm=arm), common.run_attempt_status
            )
            print(arm, seed, summary["latest"], [r["status"] for r in summary["attempts"]])
        return 0
    if args.command == "run":
        try:
            out, kind = start_attempt(spec.train_dir(args.seed, arm=args.arm), args.recovery)
        except common.AttemptRefused as exc:
            return common.die(f"refusing: {exc}")
        result = run_one(args.seed, arm=args.arm, out=out, attempt_kind=kind)
        return 0 if result["status"] == "ok" else (3 if result["status"] == "guard_stopped" else 1)
    return run_all(args.arm)


if __name__ == "__main__":
    raise SystemExit(main())
