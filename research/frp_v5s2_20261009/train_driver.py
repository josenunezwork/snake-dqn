#!/usr/bin/env python3
"""FRP-v5-S training driver: arm S (decision) and arm C (control), seeds 40-47, on the Mac.

Each run is ``src/scripts/apex_train.py`` with FRP-v5-H arm C's recipe under the recorded horizon
switch (``switch.py``), warm-started weights-only (fresh Adam, target = online) from the arm's
step 0 (``step0.py``):

* **S** = ``configs/arm_S.yaml`` (switch OFF) / ``configs/arm_SH.yaml`` (ON): C's config with
  ``network.input_size`` 67 and ``network.use_sight`` true, from widen(C's step 0); run seed
  ``2026100900 + seed`` (2026100940 ... 2026100947).
* **C** = ``configs/arm_C.yaml`` (OFF, = FRP-v5-H arm C) / ``configs/arm_CH.yaml`` (ON, =
  FRP-v5-H arm H5) from frp3-s12 (OFF) or FRP-v5-H's H5 step 0 (ON), read in place; run seed
  ``2026100950 + seed`` (2026100990 ... 2026100997).
* Both: gate-world actors with the per-episode sampled frozen / scripted / mixed strict roster
  (61-D opponents), v8 (lambda 8) + the route filter, hero-only rows, H10000 episodes with
  non-terminal truncation; world seeds ``apex-frp-v5s2-train-v1/seed<k>/actor<i>`` (shared by the
  two arms of a seed) skipping every excluded seed; ``--max-replay-ratio 16``,
  ``--max-learner-updates 60000``, marks saved create-only at 0 / 30000 / 60000 updates (u0 =
  the loaded step-0 weights).

Compute (Mac): a run holds the 3 shared CPU slots (pool 3) for the child's lifetime (5 actors +
learner + buffer at 1 thread each), AC power / lid / pmset thermal are checked before the start
and polled every 15 s (a failing guard stops the child cooperatively: ``guard_stopped``, rerun
fresh), wall cap 2 h. Outputs are create-only under ``<root>/arm-<A>/seed-<k>/`` (attempts ``.``,
``recovery-1``, ...). ``run-all`` runs the 16 runs in ``spec.RUN_ORDER`` (S then C per seed), one
at a time.

Before a run starts (``preflight``): the horizon switch record (verified, equal to the ratified
one), a ratification for this clean checkout (time box), both arms' step-0 checkpoints and the
namespace report re-verified, the fidelity verdict PASS at the ratified commit under the same
switch record (every check of ``fidelity.CHECKS``), the hazard check's wall projection (measured
on arm S, bounding both arms) inside the cap. After the child exits: exit code 0, exit cause
``learner_update_budget``, every mark saved, hashing to its sidecar and carrying the arm's
``input_size`` (67 / 61), u0 bit-identical to the arm's step 0 (online and target) with the arm's
contract, replay ratio <= 16, the mixed roster realised, and the runtime contract (learner and
every actor's gamma / n-step / target period for the switch; ``input_size`` in the learner, the
replay buffer and every actor). The TD-target clamp fraction and (arm S) the first-layer weight
norm on the sight columns are recorded per mark (descriptive).

Usage::

    python -m research.frp_v5s2_20261009.train_driver run --arm S --seed 40
    python -m research.frp_v5s2_20261009.train_driver run-all      # the 16 runs in order
    python -m research.frp_v5s2_20261009.train_driver plan [--arm S] [--switch OFF]
    python -m research.frp_v5s2_20261009.train_driver status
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

from research.frp_v5s2_20261009 import common, spec  # noqa: E402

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
    arm: str = spec.ARM_S,
    purpose: Optional[str] = None,
    domain: str = spec.TRAIN_DOMAIN,
    horizon: Optional[int] = None,
    explore_filter: str = spec.EXPLORATION_FILTER,
    roster_mode: str = spec.ROSTER_MODE,
) -> Dict[str, Any]:
    """The run's gate-world spec (JSON for ``apex_train --gate-world-spec``); identical for the
    two arms of a seed (the hero's state width comes from its network, not from the spec)."""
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
    arm: str,
    switch: str,
    max_updates: int = spec.MAX_UPDATES,
    marks: Sequence[int] = spec.SAVED_MARKS,
    learning_off_frames: Optional[int] = None,
    num_actors: int = spec.NUM_ACTORS,
) -> List[str]:
    """The exact child command (paths inside ``out``); the config is the arm's under ``switch``."""
    cmd = [
        str(spec.PYTHON),
        str(spec.REPO / "src" / "scripts" / "apex_train.py"),
        "--config",
        str(spec.arm_config(arm, switch)),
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


def contract_value_problems(blob: Mapping[str, Any], arm: str, switch: str) -> List[str]:
    problems = []
    for key, expected in spec.contract(arm, switch).items():
        value = blob.get(key)
        if value is None or (float(value) if key == "gamma" else int(value)) != expected:
            problems.append(f"contract {key}={value!r}")
    return problems


def verify_u0(u0_path: Path, step0_path: Path, arm: str, switch: str) -> Dict[str, Any]:
    """F2 in situ: the u0 mark's online and target weights equal the step-0 online weights, and
    the mark carries ``arm``'s contract under ``switch`` (input_size 67 / 61, gamma per switch)."""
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
    problems += contract_value_problems(u0, arm, switch)
    if int(u0.get("step_count", -1)) != 0:
        problems.append(f"u0 step_count={u0.get('step_count')!r}")
    return {"identical": not problems, "problems": problems}


def sight_weight_norm(state_dict: Mapping[str, Any]) -> Optional[float]:
    """L2 norm of ``feature_layer.0.weight[:, 61:67]`` (``None`` for a 61-wide layer)."""
    weight = state_dict.get("feature_layer.0.weight")
    start, end = spec.SIGHT_COLUMNS
    if weight is None or int(weight.shape[1]) < end:
        return None
    return float(weight[:, start:end].double().norm())


def mark_width_problems(path: Path, arm: str) -> Dict[str, Any]:
    """A saved mark's ``input_size`` and first-layer width (and S's sight-column norm)."""
    import torch

    blob = torch.load(path, map_location="cpu", weights_only=False)
    expected = spec.INPUT_SIZES[arm]
    problems = []
    if int(blob.get("input_size") or -1) != expected:
        problems.append(f"input_size={blob.get('input_size')!r} (expected {expected})")
    for key in ("dqn_state_dict", "target_dqn_state_dict"):
        weight = (blob.get(key) or {}).get("feature_layer.0.weight")
        if weight is None or int(weight.shape[1]) != expected:
            problems.append(f"{key} first layer is not {expected} wide")
    return {
        "problems": problems,
        "sight_weight_norm_online": sight_weight_norm(blob.get("dqn_state_dict") or {}),
    }


def roster_realisation_problems(summary: Mapping[str, Any]) -> List[str]:
    """Why a run's ``gate_world.by_mix`` block does not show the mixed roster (empty = realised).

    As FRP-v5-H: every mix played and a scripted opponent slot seen; the finished episodes' mix
    shares within ``spec.RUN_ROSTER_SIGMA`` binomial sigmas of 1/3; the slot accounting exact
    (``spec.ROSTER_WIDTH`` opponent slots per episode, 0 / 5 / 2 scripted per frozen / scripted /
    mixed episode); the mean scripted slots per episode within the same sigmas of 7/3.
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


def runtime_contract_problems(
    arm: str,
    switch: str,
    summary: Mapping[str, Any],
    actors_expected: int = spec.NUM_ACTORS,
) -> List[str]:
    """Why a run summary does not show ``arm``'s runtime contract under ``switch`` (empty = it
    does): the learner's gamma / n-step / target period / clip / input_size, the replay buffer's
    state size, every actor process's own gamma / n-step / input_size (reported by the actor
    itself), plus a TD-target clamp record."""
    problems: List[str] = []
    learner = summary.get("learner_contract") or {}
    width = spec.INPUT_SIZES[arm]
    want = {
        "gamma": spec.gamma(switch),
        "n_step": spec.N_STEP,
        "target_update_freq": spec.target_period(switch),
        "q_value_clip": spec.Q_VALUE_CLIP,
        "input_size": width,
        "replay_state_size": width,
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
        if contract.get("gamma") is None or float(contract["gamma"]) != spec.gamma(switch):
            problems.append(f"actor {row.get('actor_id')} gamma={contract.get('gamma')!r}")
        if contract.get("n_step") is None or int(contract["n_step"]) != spec.N_STEP:
            problems.append(f"actor {row.get('actor_id')} n_step={contract.get('n_step')!r}")
        actor_width = row.get("actor_input_size")
        if actor_width is None or int(actor_width) != width:
            problems.append(f"actor {row.get('actor_id')} input_size={actor_width!r}")
    if not (summary.get("td_target_clamp") or {}).get("targets"):
        problems.append("no TD-target clamp record")
    return problems


# FRP-v5-H's name for the same check (kept for the forked call sites).
horizon_contract_problems = runtime_contract_problems


def verify_run(
    out: Path,
    step0_path: Path,
    marks: Sequence[int],
    *,
    arm: str,
    switch: str,
    expected_cause: str = EXPECTED_EXIT_CAUSE,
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
        width = mark_width_problems(path, arm)
        reasons.extend(f"mark {mark}: {p}" for p in width["problems"])
        marks_out[str(int(mark))] = {
            "path": str(path),
            "sha256": row["sha256"],
            "td_target_clamp": row.get("td_target_clamp"),
            "sight_weight_norm_online": width["sight_weight_norm_online"],
        }
    u0 = None
    if "0" in marks_out:
        u0 = verify_u0(Path(marks_out["0"]["path"]), step0_path, arm, switch)
        if not u0["identical"]:
            reasons.extend(u0["problems"])
    replay = summary.get("replay") or {}
    ratio = replay.get("replay_ratio")
    if ratio is not None and ratio > spec.MAX_REPLAY_RATIO * 1.0001:
        reasons.append(f"replay ratio {ratio} exceeds the cap {spec.MAX_REPLAY_RATIO}")
    reasons.extend(roster_realisation_problems(summary))
    reasons.extend(runtime_contract_problems(arm, switch, summary))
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
            {
                "actor_id": r.get("actor_id"),
                "input_size": r.get("actor_input_size"),
                **(r.get("actor_contract") or {}),
            }
            for r in gate_world.get("per_actor") or []
        ],
        "td_target_clamp": summary.get("td_target_clamp"),
        "elapsed_seconds": summary.get("elapsed_seconds"),
    }


def arm_config_problems(arm: str, switch: str) -> List[str]:
    """The arm's config under ``switch``, parsed by the project's own loader, carries the
    pre-declared death-length cap (8), reward scale, gamma (0.99 OFF / 0.995 ON), n-step 3, target
    period (2500 OFF / 1000 ON) in both the training and apex sections, and the arm's network
    width (S: input_size 67 with use_sight; C: 61 without)."""
    from src.core.config_loader import load_config

    config = load_config(str(spec.arm_config(arm, switch)))
    rewards = config.rewards
    problems = []
    for section, key, want in (
        ("training", "gamma", spec.gamma(switch)),
        ("apex", "gamma", spec.gamma(switch)),
        ("apex", "n_step", spec.N_STEP),
        ("training", "target_update_frequency", spec.target_period(switch)),
        ("apex", "target_update_freq", spec.target_period(switch)),
        ("network", "input_size", spec.INPUT_SIZES[arm]),
    ):
        value = getattr(getattr(config, section), key)
        if float(value) != float(want):
            problems.append(f"{section}.{key} {value} != {want}")
    sight = bool(getattr(config.network, "use_sight", False))
    if sight != (arm == spec.ARM_S):
        problems.append(f"network.use_sight {sight} for arm {arm}")
    if not bool(config.network.use_free_space):
        problems.append("network.use_free_space is off")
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
    arm: str = spec.ARM_S,
    fidelity_root: Path = spec.FIDELITY_ROOT,
) -> Dict[str, Any]:
    """Inputs every run needs (raises on any problem; no side effects).

    Fail closed on: no verified horizon switch record (or one that differs from the ratified
    one), no valid ratification for this clean checkout (or the time box has ended), a step-0
    checkpoint or the namespace report not verifying, a pool checkpoint changing, the fidelity
    verdict not being PASS or not matching these inputs (commit, ratification, switch record,
    both step-0 checkpoints, exclusion file, filter, roster mode), the arm's config not carrying
    its contract, or the hazard check projecting the run past the wall cap.
    """
    from research.frp_v5s2_20261009.fidelity import fidelity_problems, verdict_snapshot
    from research.frp_v5s2_20261009.namespaces import load_namespace_report
    from research.frp_v5s2_20261009.ratify import load_ratification
    from research.frp_v5s2_20261009.step0 import load_step0
    from research.frp_v5s2_20261009.switch import load_switch

    if int(seed) not in spec.SEEDS:
        raise ValueError(f"unknown seed {seed}")
    if arm not in spec.ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    switch_doc = load_switch()
    switch = switch_doc["value"]
    config_problems = arm_config_problems(arm, switch)
    if config_problems:
        raise ValueError(f"arm {arm} config (switch {switch}): {config_problems}")
    if out.exists():
        raise FileExistsError(f"{out} already exists (create-only)")
    ratification = load_ratification()  # also refuses a switch record other than the ratified one
    step0_c = load_step0(spec.ARM_C, switch_doc)
    step0_s = load_step0(spec.ARM_S, switch_doc)
    step0 = step0_s if arm == spec.ARM_S else step0_c
    report = load_namespace_report()
    for path, sha in spec.pool_paths():
        if common.sha256_file(path) != sha:
            raise ValueError(f"pool checkpoint {path} does not match its pinned sha256")
    fidelity = verdict_snapshot(fidelity_root, arm=arm)
    problems = fidelity_problems(
        fidelity, step0_c, report, ratification, arm=arm, step0_s=step0_s, switch_doc=switch_doc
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
        "switch": switch_doc,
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
    arm: str = spec.ARM_S,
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
    from research.frp_v5s2_20261009.ratify import ratification_record
    from research.frp_v5s2_20261009.supervise import child_env, run_supervised
    from research.frp_v5s2_20261009.switch import switch_record

    out = Path(out or spec.train_dir(seed, arm=arm))
    inputs = preflight(seed, out, arm=arm)
    switch = inputs["switch"]["value"]
    switch_short = switch_record(inputs["switch"])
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
            "horizon_switch": switch_short,
            "input_size": spec.INPUT_SIZES[arm],
        }
        common.write_new_json(out / "checkpoint_metadata.json", metadata)
        cmd = apex_train_command(
            seed, out, resume, arm=arm, switch=switch, max_updates=max_updates, marks=marks
        )
        intent = {
            "schema": SCHEMA,
            "authority": spec.AUTHORITY,
            "created_utc": common.utc_now(),
            "driver_pid": os.getpid(),
            "git": common.git_state(),
            "platform": common.podenv.platform_record(),
            "package": common.package_hashes(),
            "ratification": ratification_record(inputs["ratification"]),
            "horizon_switch": switch_short,
            "fidelity_verdict": inputs["fidelity"],
            "wall_projection": inputs["wall_projection"],
            "arm": arm,
            "seed": int(seed),
            "config": str(spec.arm_config(arm, switch)),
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
    check = verify_run(out, step0_path, marks, arm=arm, switch=switch)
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
        "horizon_switch": switch_short,
        "supervision": outcome,
        **{k: v for k, v in check.items() if k not in ("ok", "reasons")},
    }
    common.write_new_json(out / "result.json", result)
    print(
        f"[frp-v5s2] train {arm} seed {seed} ({out.name}): {result['status']}"
        + (f" ({'; '.join(reasons)})" if reasons else "")
    )
    return result


def run_status(seed: int, root: Optional[Path] = None, arm: str = spec.ARM_S) -> Optional[str]:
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


def completed_run_dir(seed: int, root: Optional[Path] = None, arm: str = spec.ARM_S) -> Path:
    """The training attempt whose ``result.json`` says ok (the original or a recovery-N)."""
    return completed_attempt_dir(spec.train_dir(seed, root, arm))


def start_attempt(base: Path, recovery: bool) -> tuple:
    """``(dir, kind)`` of the next attempt under ``base`` (``common.next_attempt_dir``)."""
    return common.next_attempt_dir(base, common.run_attempt_status, recovery)


def run_all(arm: Optional[str] = None, poll_seconds: float = 60.0) -> int:
    """The runs in ``spec.RUN_ORDER`` (S then C per seed; one arm only if ``arm`` is given), one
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
                print(f"[frp-v5s2] {run_arm} seed {seed}: ok", flush=True)
                break
            try:
                out, kind = start_attempt(base, recovery=False)
            except common.AttemptRefused as exc:
                return common.die(f"{run_arm} seed {seed}: {exc}", 1)
            common.wait_for_guard(poll_seconds)
            try:
                result = run_one(seed, arm=run_arm, out=out, attempt_kind=kind)
            except TimeoutError as exc:  # the shared slots stayed busy (another agent)
                print(f"[frp-v5s2] {run_arm} seed {seed}: waiting for slots ({exc})", flush=True)
                time.sleep(poll_seconds)
                continue
            except RuntimeError as exc:
                if str(exc).startswith("refusing to start:"):  # the guard flipped meanwhile
                    print(f"[frp-v5s2] {run_arm} seed {seed}: {exc}; waiting", flush=True)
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
    plan.add_argument(
        "--switch",
        choices=spec.SWITCH_VALUES,
        default=None,
        help="plan under this switch value (default: the recorded switch)",
    )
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
        switch = args.switch
        if switch is None:
            from research.frp_v5s2_20261009.switch import SwitchError, load_switch

            try:
                switch = load_switch()["value"]
            except SwitchError as exc:
                return common.die(f"no recorded switch ({exc}); pass --switch to plan")
        for arm, seed in spec.RUN_ORDER:
            if args.arm in (None, arm):
                print(
                    shlex.join(
                        apex_train_command(
                            seed,
                            spec.train_dir(seed, arm=arm),
                            spec.step0_path(arm, switch),
                            arm=arm,
                            switch=switch,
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
