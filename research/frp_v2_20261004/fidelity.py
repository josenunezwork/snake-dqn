#!/usr/bin/env python3
"""FRP-v2 Stage 0 fidelity gates F1-F5 and the hazard acceptance check (Tier-1, Mac only).

All must pass before any training run (``train_driver.preflight`` reads the verdict
in-process). Each check writes attempts ``<root>/<check>/``, ``recovery-1``, ...: a hazard
check stopped by the compute guard is rerun fresh; at most one attempt may fail for any
other reason (``--recovery``); a second such failure is a KILL. Every check refuses to start
without the loop owner's ratification for this clean checkout (``ratify.py``), whose
exploration filter the F3 / F5 / hazard actors use.

* **F1** step-0 SIMD records: the step-0 checkpoint + v8(8) reproduces champion + v8(8)
  SIMD H5000 records bit-identically (veto diagnostics minus wall-clock fields) on the
  4 fresh F1 worlds x 3 mixes (24 SIMD episodes, 1 slot, ~6 min).
* **F2** 0-update round trip: the learner's weights-only load of the step-0 checkpoint,
  saved through apex_train's mark writer, is tensor-identical (online and target) to the
  step-0 online weights, stays identical through a second load/save, and the eval loader
  gives the same Q (in-process, no episodes, seconds).
* **F3** reward parity, per arm, on >= 1000 live hero transitions of the arm's training
  world (actor 0, epsilon 0.1, v8 + veto-routed exploration) including >= 1 live hero
  death: every reward equals 0.25 x the June formula recomputed independently from the
  live ``last_reward_breakdown`` (death: ``-12 (1 + 3 min(L/150, cap))`` unfloored; else
  ``clamp(sum terms, -12, 5)``), the death formula is also probed in situ at
  L = 50/150/300/600/1200, and every replay row the actor emits equals the n-step return
  recomputed from the transition log. Term-level parity of the non-death terms rests on the
  reward helpers being unchanged from June (the review found them AST-identical to aeb5695);
  F3 checks the clamping and scaling of the live terms.
* **F4** epsilon = 0 actor decisions: on 3 fresh frozen-mix worlds, the gate-world actor's
  v8 decisions (frame, base, final action, head, length) over a 500-frame prefix equal the
  eval harness's (``tournament_eval.rollout`` + v8 via ``dev_screen.hero_veto_installer``).
* **F5** lifecycle: forced hero deaths end the episode with a terminal row and no n-step row
  spans a death, both without a veto and with v8 + the ratified exploration filter on (arm
  M, whose death rewards must equal the June formula with cap 8); truncation at the horizon
  leaves non-terminal bootstrapped rows (1..n-1 steps); opponents that die respawn; a dead
  hero never respawns (observed on a forced hero death, so the check is exercised).
* **hazard** acceptance (per arm world): ``apex_train --learning-off`` with the exact
  training actors (5 x epsilon 0.1 ... 0.01, v8, veto-routed exploration) for 300k
  frames; PASS iff the hero hazard is <= 0.15 deaths per 1k hero frames; the L >= 400 share,
  the mass >= 500 hazard, each actor's effective exploration (nominal epsilon vs the
  measured non-greedy rate) and a training wall-time projection from the measured actor
  frame rate are reported.

Usage (each writes ``<root>/<check>/`` create-only; exit 0 iff it passed)::

    ./venv/bin/python -m research.frp_v2_20261004.fidelity f2
    ./venv/bin/python -m research.frp_v2_20261004.fidelity f3 --arm C
    ./venv/bin/python -m research.frp_v2_20261004.fidelity f4
    ./venv/bin/python -m research.frp_v2_20261004.fidelity f5
    ./venv/bin/python -m research.frp_v2_20261004.fidelity f1
    ./venv/bin/python -m research.frp_v2_20261004.fidelity hazard --arm C
    ./venv/bin/python -m research.frp_v2_20261004.fidelity verdict
"""

from __future__ import annotations

import os

THREAD_ENV = {
    "SNAKE_DQN_DEVICE": "cpu",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "2",
    "VECLIB_MAXIMUM_THREADS": "2",
}
os.environ.setdefault("SNAKE_DQN_DEVICE", "cpu")
if __name__ == "__main__":  # a run: cap BLAS/OpenMP threads before numpy/torch load
    os.environ.update(THREAD_ENV)

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import queue  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v2_20261004 import common, spec  # noqa: E402

SCHEMA = f"{spec.SCHEMA_PREFIX}/fidelity/v1"
CHECKS = ("f1", "f2", "f3-C", "f3-M", "f4", "f5", "hazard-C", "hazard-M")
# Checks whose actors explore through v8 with the ratified filter (must match it).
FILTER_CHECKS = ("f3-C", "f3-M", "f5", "hazard-C", "hazard-M")
F3_MAX_TRANSITIONS = 60000
F3_TARGET_DEATHS = 2
F3_MIN_DEATHS = 1
F3_PROBE_LENGTHS = (50, 150, 300, 600, 1200)
F5_DEATH_EPISODES = 3
F5_TRUNCATION_HORIZON = 300
F5_RESPAWN_FRAMES = 2000
F5_RESPAWN_WITHIN = 5
SLOT_TIMEOUT_SECONDS = 600.0


# ----------------------------------------------------------------- small pure helpers
def strip_timing(value: Any) -> Any:
    """``value`` without wall-clock fields (any key containing ``seconds``), recursively."""
    if isinstance(value, dict):
        return {k: strip_timing(v) for k, v in value.items() if "seconds" not in str(k)}
    if isinstance(value, list):
        return [strip_timing(v) for v in value]
    return value


def death_reward_expected(length: int, cap: float, scale: float = spec.REWARD_SCALE) -> float:
    """June (pre-f6f763c) death reward, unfloored, x scale: -12 (1 + 3 min(L/150, cap))."""
    return (-12.0 * (1.0 + 3.0 * min(int(length) / 150, float(cap)))) * float(scale)


def nonterminal_expected(breakdown: Mapping[str, float], scale: float = spec.REWARD_SCALE) -> float:
    """``clamp(sum of unscaled non-clamp terms, -12, 5) x scale`` in the live term order."""
    from src.game.snake_reward import REWARD_TERM_KEYS

    raw = 0.0
    for key in REWARD_TERM_KEYS:
        if key in ("clamp_delta", "potential", "death"):
            continue
        raw += float(breakdown.get(key, 0.0)) / float(scale)
    return max(min(raw, 5.0), -12.0) * float(scale)


def reward_problems(row: Mapping[str, Any], cap: float) -> List[str]:
    """Independent parity check of one live hero transition (empty = parity)."""
    problems: List[str] = []
    breakdown = row["breakdown"]
    reward = float(row["reward"])
    total = 0.0
    from src.game.snake_reward import REWARD_TERM_KEYS

    for key in REWARD_TERM_KEYS:
        total += float(breakdown.get(key, 0.0))
    if total != reward:
        problems.append(f"breakdown sums to {total!r}, reward {reward!r}")
    if row["done"]:
        expected = death_reward_expected(row["post_mass"], cap)
        if reward != expected:
            problems.append(f"death at L={row['post_mass']}: {reward!r} != {expected!r}")
        if float(breakdown.get("clamp_delta", 0.0)) != 0.0:
            problems.append("death reward was floored (clamp_delta != 0)")
    else:
        expected = nonterminal_expected(breakdown)
        if reward != expected:
            problems.append(f"non-death reward {reward!r} != {expected!r}")
        if float(breakdown.get("death", 0.0)) != 0.0:
            problems.append("non-death transition carries a death term")
        if float(breakdown.get("survival", 0.0)) not in (0.0, 0.04 * spec.REWARD_SCALE):
            problems.append(f"survival term {breakdown.get('survival')!r}")
        if float(breakdown.get("food", 0.0)) not in (0.0, 1.5 * spec.REWARD_SCALE):
            problems.append(f"food term {breakdown.get('food')!r}")
    return problems


def expected_rows(
    transitions: Sequence[Mapping[str, Any]], n_step: int, gamma: float
) -> List[Dict[str, Any]]:
    """Replay rows an n-step actor must emit for one episode's ordered hero transitions.

    One row per transition (window start): the discounted reward over the next ``n_step``
    transitions, cut at (and including) a terminal one; ``done`` iff the window hit it.
    """
    rows = []
    for start in range(len(transitions)):
        total, power, steps, done = 0.0, 1.0, 0, False
        for row in transitions[start : start + n_step]:
            total += power * float(row["reward"])
            steps += 1
            power *= gamma
            if row["done"]:
                done = True
                break
        rows.append({"reward": total, "done": done, "bootstrap_steps": steps})
    return rows


class RecordingClient:
    """In-process stand-in for ``ActorBufferClient`` that keeps every row sent."""

    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []

    def add_batch(self, **batch: Any) -> None:
        for i in range(len(batch["rewards"])):
            self.rows.append(
                {
                    "reward": float(batch["rewards"][i]),
                    "done": bool(batch["dones"][i]),
                    "bootstrap_steps": int(batch["bootstrap_steps"][i]),
                    "action": int(batch["actions"][i]),
                    "next_state_nonzero": bool(abs(batch["next_states"][i]).sum() > 0),
                }
            )

    def get_stats(self) -> Dict[str, Any]:
        return {}

    def flush(self) -> None:
        return None


def compare_rows(expected: Sequence[Mapping[str, Any]], sent: Sequence[Mapping[str, Any]]):
    problems = []
    if len(expected) != len(sent):
        problems.append(f"{len(sent)} rows sent, {len(expected)} expected")
    for i, (a, b) in enumerate(zip(expected, sent)):
        for key in ("reward", "done", "bootstrap_steps"):
            if a[key] != b[key]:
                problems.append(f"row {i} {key}: sent {b[key]!r}, expected {a[key]!r}")
                break
    return problems[:20]


# ----------------------------------------------------------------- shared setup
def _inputs() -> Dict[str, Any]:
    """Ratification (time box, clean checkout), step-0 and namespaces, all re-verified."""
    from research.frp_v2_20261004.namespaces import load_namespace_report
    from research.frp_v2_20261004.ratify import load_ratification
    from research.frp_v2_20261004.rescale import load_step0

    ratification = load_ratification()
    return {
        "ratification": ratification,
        "step0": load_step0(),
        "namespaces": load_namespace_report(),
    }


def _filter(inputs: Mapping[str, Any]) -> str:
    return str(inputs["ratification"]["exploration_filter"])


def _gate(arm: str, inputs: Mapping[str, Any], purpose: str, **overrides: Any) -> Dict[str, Any]:
    from research.frp_v2_20261004.train_driver import gate_world_spec

    gate = gate_world_spec(
        arm,
        0,
        inputs["namespaces"]["training_exclusions"],
        purpose=purpose,
        domain=spec.FIDELITY_DOMAIN,
        horizon=overrides.pop("horizon", None),
        explore_filter=_filter(inputs),
    )
    gate.update(overrides)
    return gate


def make_actor(
    arm: str,
    gate: Mapping[str, Any],
    step0_path: Path,
    *,
    base_epsilon: float = spec.EPSILON_BASE,
    actor_id: int = 0,
    danger_exploration_rate: float = spec.DANGER_EXPLORATION,
):
    """An in-process gate-world ``ApexActor`` on the step-0 weights (``run`` without the loop)."""
    import torch

    from src.model.apex_network import ApexNetwork
    from src.training.apex_actor import ApexActor

    net = ApexNetwork(
        spec.CONTRACT["input_size"], spec.CONTRACT["hidden_size"], spec.CONTRACT["output_size"]
    )
    blob = torch.load(step0_path, map_location="cpu", weights_only=False)
    net.load_state_dict(blob["dqn_state_dict"])
    client = RecordingClient()
    actor = ApexActor(
        actor_id=actor_id,
        num_actors=spec.NUM_ACTORS,
        shared_network=net,
        buffer_client=client,
        weight_queue=queue.Queue(),
        stats_queue=queue.Queue(),
        stop_event=threading.Event(),
        gamma=spec.CONTRACT["gamma"],
        n_step=spec.CONTRACT["n_step"],
        base_epsilon=base_epsilon,
        epsilon_alpha=spec.EPSILON_ALPHA,
        boost_exploration_rate=spec.BOOST_EXPLORATION,
        danger_exploration_rate=danger_exploration_rate,
        config_path=str(spec.ARM_CONFIGS[arm]),
        base_seed=spec.run_seed(0),
        gate_world=dict(gate),
    )
    actor._initialize_runtime()
    return actor, client


def _start(out: Path, check: str, inputs: Mapping[str, Any], **extra: Any) -> None:
    from research.frp_v2_20261004.ratify import ratification_record

    out.mkdir(parents=True)
    common.write_new_json(
        out / "intent.json",
        {
            "schema": SCHEMA,
            "check": check,
            "authority": spec.AUTHORITY,
            "created_utc": common.utc_now(),
            "driver_pid": os.getpid(),
            "git": common.git_state(),
            "package": common.package_hashes(),
            "ratification": ratification_record(inputs["ratification"]),
            "exploration_filter": _filter(inputs),
            "step0": inputs["step0"]["checkpoint"],
            "training_exclusions": inputs["namespaces"]["training_exclusions"],
            **extra,
        },
    )


def _finish(out: Path, check: str, passed: bool, **details: Any) -> int:
    common.write_new_json(
        out / "result.json",
        {
            "schema": SCHEMA,
            "check": check,
            "finished_utc": common.utc_now(),
            "pass": bool(passed),
            **details,
        },
    )
    print(f"[frp-v2 fidelity] {check}: {'PASS' if passed else 'FAIL'} ({out / 'result.json'})")
    return 0 if passed else 1


@contextlib.contextmanager
def _one_slot() -> Iterator[None]:
    with common.guarded_slots(1, SLOT_TIMEOUT_SECONDS):
        yield


# ----------------------------------------------------------------- F1
def run_f1(out: Path) -> int:
    from research.apex_safety_20260926 import dev_screen as ds
    from research.frp_v2_20261004.namespaces import bank
    from src.core.config_loader import load_and_initialize_config
    from src.evaluation.strict_promotion import _expected_world_identity
    from src.scripts.tournament_eval import evaluation_profile_for_name
    from src.simd_env.eval_engine import run_simd_eval

    inputs = _inputs()
    seeds = bank(spec.FIDELITY_DOMAIN, "f1", spec.F1_WORLDS_PER_MIX)
    if inputs["namespaces"]["banks"]["fidelity/f1"] != seeds:
        raise ValueError("F1 worlds differ from the namespace report")
    with _one_slot():
        common.configure_torch(2)
        if common.sha256_file(ds.DEFAULT_CONFIG) != ds.CONFIG_SHA256:
            raise ValueError("deployment config bytes differ from the pinned config")
        load_and_initialize_config(str(ds.DEFAULT_CONFIG))
        profile = evaluation_profile_for_name(spec.PROFILE_NAME, spec.H5000)
        if profile.digest != spec.PROFILE_DIGEST:
            raise ValueError("profile digest differs from the pinned promotion-v2 digest")
        _start(out, "f1", inputs, worlds=seeds)
        snapshots = ds.snapshot_checkpoints(ds.DEFAULT_CHECKPOINT_DIR, out)
        lookup = ds.agent_lookup(snapshots)
        step0 = ("checkpoint", str(inputs["step0"]["checkpoint"]["path"]))
        heroes = {"champion": lookup[ds.CHAMPION[1]], "step0": step0}
        rows = common.design_rows(seeds)
        results = []
        (out / "records").mkdir()
        for mix in spec.MIXES:
            mix_rows = [r for r in rows if r["mix"] == mix]
            mix_seeds = [int(r["world_seed"]) for r in mix_rows]
            rosters = {
                int(r["world_seed"]): [lookup[s["member_sha256"]] for s in r["slots"]]
                for r in mix_rows
            }
            identities = {int(r["world_seed"]): _expected_world_identity(r) for r in mix_rows}
            records = {}
            for name, hero in heroes.items():
                records[name] = run_simd_eval(
                    hero,
                    rosters[mix_seeds[0]],
                    spec.H5000,
                    mix_seeds,
                    profile=profile,
                    opponent_specs_by_world=rosters,
                    world_identities=identities,
                    mix_id=mix,
                    vector61=True,
                    hero_safety_veto=spec.VETO,
                    vector61_forward=spec.VECTOR61_FORWARD,
                    hero_safety_veto_lambda=spec.VETO_LAMBDA,
                )
            for i, seed in enumerate(mix_seeds):
                a = common.json_safe(strip_timing(records["champion"][i]))
                b = common.json_safe(strip_timing(records["step0"][i]))
                for name, rec in (
                    ("champion", records["champion"][i]),
                    ("step0", records["step0"][i]),
                ):
                    common.write_new_json(out / "records" / f"{name}-{mix}-{seed}.json", rec)
                results.append(
                    {
                        "mix": mix,
                        "world_seed": seed,
                        "identical": common.canonical(a) == common.canonical(b),
                        "mass_integral": a.get("mass_integral"),
                    }
                )
        for sha, path in snapshots.items():
            if common.sha256_file(path) != sha:
                raise RuntimeError(f"snapshot {path} changed during F1")
    identical = sum(r["identical"] for r in results)
    planned = len(spec.MIXES) * spec.F1_WORLDS_PER_MIX
    return _finish(
        out,
        "f1",
        identical == planned and len(results) == planned,
        planned=planned,
        identical=identical,
        results=results,
        rule="every SIMD H5000 record (veto diagnostics minus wall-clock) of step-0 + v8(8) "
        "equals champion + v8(8)",
    )


# ----------------------------------------------------------------- F2
def run_f2(out: Path) -> int:
    import torch

    from research.frp_v2_20261004.rescale import probe_states
    from research.frp_v2_20261004.train_driver import verify_u0
    from src.core.config_loader import load_and_initialize_config
    from src.scripts.apex_train import (
        build_mark_checkpoint_state,
        load_validated_apex_resume_checkpoint,
        write_once_checkpoint,
    )
    from src.scripts.tournament_eval import build_policy_from_checkpoint
    from src.training.apex_buffer import LocalApexBuffer
    from src.training.apex_learner import create_apex_learner

    inputs = _inputs()
    step0_path = Path(inputs["step0"]["checkpoint"]["path"])
    torch.set_num_threads(1)
    load_and_initialize_config(str(spec.ARM_CONFIGS["C"]))
    _start(out, "f2", inputs)
    apex_config = {**spec.CONTRACT}

    def round_trip(source: Path, target: Path) -> str:
        state = load_validated_apex_resume_checkpoint(
            str(source), {}, map_location="cpu", resume_mode="weights-only"
        )
        learner = create_apex_learner(
            input_size=spec.CONTRACT["input_size"],
            hidden_size=spec.CONTRACT["hidden_size"],
            output_size=spec.CONTRACT["output_size"],
            batch_size=256,
            learning_rate=1e-4,
            gamma=spec.CONTRACT["gamma"],
            n_step=spec.CONTRACT["n_step"],
            target_update_freq=2500,
            buffer_client=LocalApexBuffer(capacity=1024, state_size=spec.CONTRACT["input_size"]),
            min_buffer_size=1024,
            use_compile=False,
        )
        learner.load_state_dict(state, resume_mode="weights-only")
        mark = build_mark_checkpoint_state(
            learner.get_state_dict(),
            mark=0,
            apex_checkpoint_config=apex_config,
            seed_manifest={},
            resume_mode="weights-only",
            resume_parent=None,
        )
        return write_once_checkpoint(str(target), mark)

    first = out / "apex_mark_u0.pth"
    second = out / "apex_mark_u0_roundtrip2.pth"
    sha1 = round_trip(step0_path, first)
    sha2 = round_trip(first, second)
    check1 = verify_u0(first, step0_path)
    check2 = verify_u0(second, step0_path)
    states = probe_states(spec.CONTRACT["input_size"])
    with torch.no_grad():
        q_step0 = build_policy_from_checkpoint(str(step0_path)).dqn(states)
        q_mark = build_policy_from_checkpoint(str(first)).dqn(states)
    q_equal = bool(torch.equal(q_step0, q_mark))
    passed = check1["identical"] and check2["identical"] and q_equal
    return _finish(
        out,
        "f2",
        passed,
        first={"sha256": sha1, **check1},
        second={"sha256": sha2, **check2},
        eval_loader_q_equal=q_equal,
        rule="weights-only load + mark save (twice) is tensor-identical to step-0; eval Q equal",
    )


# ----------------------------------------------------------------- F3
def run_f3(out: Path, arm: str) -> int:
    from src.core.game_config import GameConfig

    inputs = _inputs()
    step0_path = Path(inputs["step0"]["checkpoint"]["path"])
    with _one_slot():
        common.configure_torch(1)
        gate = _gate(arm, inputs, f"f3-{arm}")
        _start(out, f"f3-{arm}", inputs, gate_world=gate)
        actor, client = make_actor(arm, gate, step0_path)
        cap = spec.ARM_DEATH_LENGTH_CAP[arm]
        config_ok = (
            GameConfig.REWARD_DEATH_LENGTH_CAP == cap
            and GameConfig.REWARD_DEATH_FLOOR is False
            and GameConfig.REWARD_SCALE == spec.REWARD_SCALE
            and GameConfig.REWARD_VERSION == 1
        )
        transitions: List[Dict[str, Any]] = []
        problems: List[Dict[str, Any]] = []
        row_problems: List[str] = []
        deaths = 0
        episodes = 0
        started = time.monotonic()
        while len(transitions) < F3_MAX_TRANSITIONS and (
            len(transitions) < spec.F3_MIN_TRANSITIONS or deaths < F3_TARGET_DEATHS
        ):
            episode_rows: List[Dict[str, Any]] = []
            before = len(client.rows)
            _, _, pending = actor._run_gate_world_episode(
                stream_to_buffer=True, on_transition=episode_rows.append
            )
            actor._send_experience_batch(pending)
            episodes += 1
            for row in episode_rows:
                issues = reward_problems(row, cap)
                if issues:
                    problems.append({"frame": row["frame"], "issues": issues})
                deaths += int(row["done"])
            transitions.extend(episode_rows)
            row_problems += compare_rows(
                expected_rows(episode_rows, spec.CONTRACT["n_step"], spec.CONTRACT["gamma"]),
                client.rows[before:],
            )
        probe = _death_probe(actor, cap)
    from src.training.gate_world import exploration_summary

    passed = (
        config_ok
        and len(transitions) >= spec.F3_MIN_TRANSITIONS
        and deaths >= F3_MIN_DEATHS
        and not problems
        and not row_problems
        and not probe["problems"]
    )
    return _finish(
        out,
        f"f3-{arm}",
        passed,
        config_knobs_ok=config_ok,
        transitions=len(transitions),
        deaths_observed=deaths,
        deaths_required=F3_MIN_DEATHS,
        episodes=episodes,
        reward_mismatches=problems[:50],
        reward_mismatch_count=len(problems),
        replay_row_mismatches=row_problems[:50],
        death_probe=probe,
        gate_stats=actor.gate_stats,
        exploration=exploration_summary(actor.epsilon, actor.gate_stats),
        seconds=time.monotonic() - started,
        term_parity_basis=(
            "non-death terms: F3 recomputes the clamp and the x0.25 scale from the live "
            "breakdown; the terms themselves rest on the reward helpers being unchanged "
            "from June (independently found AST-identical to aeb5695)"
        ),
        rule="every live hero reward == 0.25 x the June formula (unfloored, cap per arm), "
        f">= {F3_MIN_DEATHS} live hero death(s); every replay row == the recomputed n-step "
        "return",
    )


def _death_probe(actor: Any, cap: float) -> Dict[str, Any]:
    """In situ: the live reward code at L = 50..1200 under the loaded arm config."""
    from src.training.gate_world import release_gate_episode_world

    episode = actor._gate_runner.new_episode(epsilon=0.0)
    hero = episode.hero
    rows = []
    problems = []
    try:
        for length in F3_PROBE_LENGTHS:
            hero.length = int(length)
            reward = hero.calculate_reward(False, True, None, None, [], [])
            expected = death_reward_expected(length, cap)
            rows.append({"length": length, "reward": reward, "expected": expected})
            if reward != expected:
                problems.append(f"L={length}: {reward!r} != {expected!r}")
    finally:
        release_gate_episode_world(episode.game_state)
    return {"rows": rows, "problems": problems}


# ----------------------------------------------------------------- F4
def _recording_v8(log: List[tuple]) -> Callable[[Any], Any]:
    from src.evaluation import safety_veto_v8

    original_install = safety_veto_v8.install_space_and_head_veto

    def install(hero: Any, lam: float = spec.VETO_LAMBDA, **kwargs: Any) -> Any:
        veto = original_install(hero, lam, **kwargs)
        apply = veto.apply

        def recorded(snake, others, q_values, mask, base):
            action = apply(snake, others, q_values, mask, base)
            log.append(
                (
                    int(snake._get_frame()),
                    int(base),
                    int(action),
                    tuple(int(v) for v in snake.head),
                    int(snake.length),
                )
            )
            return action

        veto.apply = recorded
        return veto

    return install


def run_f4(out: Path) -> int:
    import dataclasses

    from research.apex_safety_20260926 import dev_screen as ds
    from research.frp_v2_20261004.namespaces import bank
    from src.evaluation import safety_veto_v8
    from src.evaluation.strict_promotion import _expected_world_identity
    from src.scripts import tournament_eval
    from src.training.gate_world import frozen_roster

    inputs = _inputs()
    step0_path = Path(inputs["step0"]["checkpoint"]["path"])
    seeds = bank(spec.FIDELITY_DOMAIN, "f4", spec.F4_WORLDS)
    if inputs["namespaces"]["banks"]["fidelity/f4"] != seeds:
        raise ValueError("F4 worlds differ from the namespace report")
    rows = [r for r in common.design_rows(seeds) if r["mix"] == "frozen"]
    results = []
    with _one_slot():
        common.configure_torch(1)
        gate = _gate("C", inputs, "f4-unused", horizon=spec.F4_FRAMES)
        _start(out, "f4", inputs, worlds=seeds, gate_world=gate)
        actor, _client = make_actor("C", gate, step0_path, base_epsilon=0.0)
        if actor.epsilon != 0.0:
            raise ValueError("F4 actor epsilon must be 0")
        profile = dataclasses.replace(
            tournament_eval.evaluation_profile_for_name(spec.PROFILE_NAME, spec.H5000),
            scored_horizon=spec.F4_FRAMES,
        )
        pool_sha = {path: sha for path, sha in spec.pool_paths()}
        lookup = {sha: ("checkpoint", path) for path, sha in spec.pool_paths()}
        for row in rows:
            # Actor path (episode index == the row's world index: same frozen rotation).
            actor_log: List[tuple] = []
            patched = _recording_v8(actor_log)
            original = safety_veto_v8.install_space_and_head_veto
            if actor._gate_runner.episodes_built != int(row["world_index"]):
                raise ValueError("F4 rows must be played in world-index order")
            actor_roster = [
                pool_sha[p]
                for p in frozen_roster(
                    actor._gate_runner.pool_paths, int(row["world_index"]), spec.ROSTER_WIDTH
                )
            ]
            safety_veto_v8.install_space_and_head_veto = patched
            try:
                _, steps, _pending = actor._run_gate_world_episode(
                    world_seed=int(row["world_seed"])
                )
            finally:
                safety_veto_v8.install_space_and_head_veto = original
            expected_roster = [s["member_sha256"] for s in row["slots"]]
            # Eval harness path.
            eval_log: List[tuple] = []
            with ds.hero_veto_installer(_recording_v8(eval_log)):
                record = tournament_eval.rollout(
                    ("checkpoint", str(step0_path)),
                    [lookup[s] for s in expected_roster],
                    spec.F4_FRAMES,
                    int(row["world_seed"]),
                    profile=profile,
                    world_identity=_expected_world_identity(row),
                    mix_id="frozen",
                    hero_safety_veto=True,
                )
            results.append(
                {
                    "world_seed": int(row["world_seed"]),
                    "world_index": int(row["world_index"]),
                    "roster_matches": actor_roster == expected_roster,
                    "actor_steps": int(steps),
                    "actor_decisions": len(actor_log),
                    "eval_decisions": len(eval_log),
                    "identical": actor_roster == expected_roster and actor_log == eval_log,
                    "first_difference": next(
                        (
                            {"index": i, "actor": list(a), "eval": list(b)}
                            for i, (a, b) in enumerate(zip(actor_log, eval_log))
                            if a != b
                        ),
                        None,
                    ),
                    "eval_mass_integral": record.get("mass_integral"),
                }
            )
    identical = sum(r["identical"] for r in results)
    return _finish(
        out,
        "f4",
        identical == len(rows) == spec.F4_WORLDS,
        planned=spec.F4_WORLDS,
        identical=identical,
        results=results,
        rule="epsilon=0 gate-world actor v8 decisions (frame, base, action, head, length) over "
        "a 500-frame prefix == tournament_eval.rollout + v8 on the same world and roster",
    )


# ----------------------------------------------------------------- F5
def _forced_death_episodes(
    actor: Any, client: RecordingClient, episodes: int, cap: Optional[float] = None
) -> List[Dict[str, Any]]:
    """Play ``episodes`` forced-death episodes; per episode the lifecycle facts (and, with
    ``cap``, the June reward parity of every transition)."""
    rows = []
    for _ in range(episodes):
        log: List[Dict[str, Any]] = []
        before = len(client.rows)
        _, steps, pending = actor._run_gate_world_episode(on_transition=log.append)
        actor._send_experience_batch(pending)
        sent = client.rows[before:]
        expected = expected_rows(log, spec.CONTRACT["n_step"], spec.CONTRACT["gamma"])
        row = {
            "steps": steps,
            "transitions": len(log),
            "ended_by_death": bool(log) and bool(log[-1]["done"]),
            "deaths_in_log": sum(int(r["done"]) for r in log),
            "terminal_rows": sum(int(r["done"]) for r in sent),
            "max_terminal_window": max(
                (r["bootstrap_steps"] for r in sent if r["done"]), default=0
            ),
            "row_problems": compare_rows(expected, sent),
        }
        if cap is not None:
            death = next((r for r in log if r["done"]), None)
            row["death_length"] = None if death is None else death["post_mass"]
            row["death_reward"] = None if death is None else death["reward"]
            row["death_reward_expected"] = (
                None if death is None else death_reward_expected(death["post_mass"], cap)
            )
            row["reward_problems"] = [issue for r in log for issue in reward_problems(r, cap)][:20]
        rows.append(row)
    return rows


def _lifecycle_ok(rows: Sequence[Mapping[str, Any]]) -> bool:
    return bool(rows) and all(
        r["ended_by_death"]
        and r["deaths_in_log"] == 1
        and r["steps"] == r["transitions"]
        and not r["row_problems"]
        and 1 <= r["terminal_rows"] <= spec.CONTRACT["n_step"]
        and not r.get("reward_problems")
        for r in rows
    )


def run_f5(out: Path) -> int:
    from src.training.gate_world import release_gate_episode_world, step_gate_episode

    inputs = _inputs()
    step0_path = Path(inputs["step0"]["checkpoint"]["path"])
    checks: Dict[str, Any] = {}
    with _one_slot():
        common.configure_torch(1)
        _start(out, "f5", inputs)
        # (a) forced deaths: no veto, epsilon 1, danger exploration 1 -> quick deaths.
        gate = _gate("C", inputs, "f5", veto=None, explore_through_veto=False, horizon=spec.H5000)
        actor, client = make_actor(
            "C", gate, step0_path, base_epsilon=1.0, danger_exploration_rate=1.0
        )
        death_rows = _forced_death_episodes(actor, client, F5_DEATH_EPISODES)
        checks["death_terminal"] = {"episodes": death_rows, "pass": _lifecycle_ok(death_rows)}
        # (c) opponents respawn, (d) a dead hero never respawns: step a world directly with
        # the forced-death hero (epsilon 1, danger exploration 1, no veto) so it dies early.
        runner = actor._gate_runner
        episode = runner.new_episode(epsilon=1.0, danger_exploration_rate=1.0)
        gs, hero = episode.game_state, episode.hero
        opponent_deaths = 0
        respawned_within = []
        dead_since: Dict[int, int] = {}
        hero_dead_frames = 0
        hero_respawned = False
        try:
            for frame in range(F5_RESPAWN_FRAMES):
                step_gate_episode(episode)
                for snake in gs.snakes[1:]:
                    if not snake.is_alive and snake.id not in dead_since:
                        dead_since[snake.id] = frame
                        opponent_deaths += 1
                    elif snake.is_alive and snake.id in dead_since:
                        respawned_within.append(frame - dead_since.pop(snake.id))
                if not hero.is_alive:
                    hero_dead_frames += 1
                elif hero_dead_frames:
                    hero_respawned = True
        finally:
            release_gate_episode_world(gs)
        checks["opponents_respawn"] = {
            "frames": F5_RESPAWN_FRAMES,
            "opponent_deaths": opponent_deaths,
            "respawn_delays": respawned_within,
            "still_dead_at_end": len(dead_since),
            "pass": opponent_deaths >= 1
            and all(d <= F5_RESPAWN_WITHIN for d in respawned_within)
            and all(F5_RESPAWN_FRAMES - 1 - f <= F5_RESPAWN_WITHIN for f in dead_since.values()),
        }
        checks["hero_never_respawns"] = {
            "auto_respawn": bool(getattr(hero, "auto_respawn", True)),
            "hero_dead_frames": hero_dead_frames,
            "exercised": hero_dead_frames > 0,
            "hero_respawned": hero_respawned,
            "pass": getattr(hero, "auto_respawn", True) is False
            and hero_dead_frames > 0
            and not hero_respawned,
        }
        # (b) truncation: v8 + epsilon 0 at a 300-frame horizon (retry if the hero dies).
        gate_t = _gate("C", inputs, "f5", horizon=F5_TRUNCATION_HORIZON)
        actor_t, client_t = make_actor("C", gate_t, step0_path, base_epsilon=0.0)
        trunc: Dict[str, Any] = {"attempts": 0}
        for _ in range(5):
            log: List[Dict[str, Any]] = []
            before = len(client_t.rows)
            _, steps, pending = actor_t._run_gate_world_episode(on_transition=log.append)
            actor_t._send_experience_batch(pending)
            trunc["attempts"] += 1
            if log and not log[-1]["done"]:
                sent = client_t.rows[before:]
                expected = expected_rows(log, spec.CONTRACT["n_step"], spec.CONTRACT["gamma"])
                tail = sent[-spec.CONTRACT["n_step"] :]
                trunc.update(
                    {
                        "steps": steps,
                        "rows": len(sent),
                        "terminal_rows": sum(int(r["done"]) for r in sent),
                        "tail_bootstrap_steps": [r["bootstrap_steps"] for r in tail],
                        "tail_next_state_nonzero": [r["next_state_nonzero"] for r in tail],
                        "row_problems": compare_rows(expected, sent),
                        "truncations": actor_t.gate_stats["truncations"],
                    }
                )
                break
        trunc["pass"] = bool(
            trunc.get("steps") == F5_TRUNCATION_HORIZON
            and trunc.get("rows") == F5_TRUNCATION_HORIZON
            and trunc.get("terminal_rows") == 0
            and trunc.get("tail_bootstrap_steps") == [3, 2, 1]
            and all(trunc.get("tail_next_state_nonzero", [False]))
            and not trunc.get("row_problems")
        )
        checks["truncation_nonterminal"] = trunc
        # (a') forced deaths with the training actors' path on: arm M world, v8 (lambda 8),
        # veto-routed exploration with the ratified filter; epsilon 1 and danger exploration
        # 1 (masked proposals bypass the veto) -> quick deaths whose reward is the June
        # formula with cap 8 x 0.25.
        gate_v = _gate("M", inputs, "f5-v8", horizon=spec.H10000)
        actor_v, client_v = make_actor(
            "M", gate_v, step0_path, base_epsilon=1.0, danger_exploration_rate=1.0
        )
        v8_rows = _forced_death_episodes(
            actor_v, client_v, F5_DEATH_EPISODES, cap=spec.ARM_DEATH_LENGTH_CAP["M"]
        )
        checks["death_terminal_v8_routed"] = {
            "arm": "M",
            "exploration_filter": _filter(inputs),
            "episodes": v8_rows,
            "veto_decisions": actor_v.gate_stats["veto"],
            "explore": actor_v.gate_stats["explore"],
            "pass": _lifecycle_ok(v8_rows)
            and all(r["death_reward"] == r["death_reward_expected"] for r in v8_rows),
        }
    passed = all(row["pass"] for row in checks.values())
    return _finish(out, "f5", passed, checks=checks)


# ----------------------------------------------------------------- hazard acceptance
def wall_projection(arm: str, summary: Mapping[str, Any]) -> Dict[str, Any]:
    """Projected training wall time for ``arm`` from the hazard run's actor frame rate.

    A run needs ``spec.train_transitions_needed()`` pushed (hero) transitions at the replay
    ratio cap; the hazard check measures the same 5 actors on the arm's world with learning
    off (``hero_frames / elapsed_seconds``, startup included, so slightly conservative).
    Assumes the learner does not slow the actors (7 single-thread processes in 3 slots).
    """
    hazard = (summary.get("gate_world") or {}).get("hazard") or {}
    frames = hazard.get("hero_frames") or 0
    elapsed = summary.get("elapsed_seconds") or 0.0
    needed = spec.train_transitions_needed()
    if not frames or not elapsed:
        return {"arm": arm, "available": False}
    fps = float(frames) / float(elapsed)
    projected = needed / fps
    return {
        "arm": arm,
        "available": True,
        "hero_frames": int(frames),
        "elapsed_seconds": float(elapsed),
        "transitions_per_second": fps,
        "transitions_needed": needed,
        "projected_seconds": projected,
        "cap_seconds": spec.TRAIN_WALL_CAP_SECONDS,
        "concern_seconds": spec.TRAIN_WALL_CONCERN_SECONDS,
        "concern": projected > spec.TRAIN_WALL_CONCERN_SECONDS,
        "exceeds_cap": projected > spec.TRAIN_WALL_CAP_SECONDS,
    }


def run_hazard(out: Path, arm: str, frames: int = spec.HAZARD_FRAMES, inputs=None) -> int:
    from research.frp_v2_20261004.supervise import run_supervised
    from research.frp_v2_20261004.train_driver import STOP_FILE, apex_train_command, gate_world_spec

    inputs = inputs or _inputs()
    step0_path = Path(inputs["step0"]["checkpoint"]["path"])
    with common.guarded_slots(spec.TRAIN_SLOTS, SLOT_TIMEOUT_SECONDS):
        gate = gate_world_spec(
            arm,
            0,
            inputs["namespaces"]["training_exclusions"],
            purpose=spec.hazard_purpose(arm),
            domain=spec.HAZARD_DOMAIN,
            explore_filter=_filter(inputs),
        )
        _start(out, f"hazard-{arm}", inputs, gate_world=gate, frames=int(frames))
        common.write_new_json(out / "gate_world.json", gate)
        common.write_new_json(
            out / "checkpoint_metadata.json", {"study": spec.STUDY_ID, "label": "hazard"}
        )
        cmd = apex_train_command(arm, 0, out, step0_path, learning_off_frames=frames)
        outcome = run_supervised(cmd, log_path=out / "train.log", stop_file=out / STOP_FILE)
    summary_path = out / "run_summary.json"
    summary = common.read_json(summary_path) if summary_path.is_file() else {}
    gate_world = summary.get("gate_world") or {}
    hazard = gate_world.get("hazard") or {}
    rate = hazard.get("hazard_per_1k_frames")
    completed = (
        outcome["returncode"] == 0
        and summary.get("completed")
        and summary.get("exit_cause") == "environment_transition_budget"
    )
    guard_stopped = bool(outcome["stop_reason"])
    passed = bool(
        completed and not guard_stopped and rate is not None and rate <= spec.HAZARD_MAX_PER_1K
    )
    return _finish(
        out,
        f"hazard-{arm}",
        passed,
        completed=bool(completed),
        guard_stopped=guard_stopped,
        supervision=outcome,
        hazard=hazard,
        exploration_filter=_filter(inputs),
        exploration=gate_world.get("exploration"),
        exploration_by_actor=[
            {"actor_id": r.get("actor_id"), **(r.get("exploration") or {})}
            for r in gate_world.get("per_actor") or []
        ],
        explore=(gate_world.get("merged") or {}).get("explore"),
        veto=(gate_world.get("merged") or {}).get("veto"),
        per_actor=[
            {"actor_id": r.get("actor_id"), "epsilon": r.get("epsilon"), "hazard": r.get("hazard")}
            for r in gate_world.get("per_actor") or []
        ],
        wall_projection=wall_projection(arm, summary),
        rule=f"pooled hero deaths per 1k hero frames <= {spec.HAZARD_MAX_PER_1K} with learning "
        "off (L >= 400 share reported); a guard-stopped run is rerun, not judged",
    )


# ----------------------------------------------------------------- verdict
def verdict_snapshot(root: Path = spec.FIDELITY_ROOT) -> Dict[str, Any]:
    """Every check's attempts and latest result (read-only), and the Stage 0 verdict.

    ``stage0_fidelity`` is ``PASS`` iff every check's latest attempt passed, ``KILL`` if a
    check failed twice for non-guard reasons (the one mechanical recovery used up), else
    ``NOT_PASSED``. Each row carries what its intent recorded (commit, step-0 and exclusion
    hashes, the ratification and exploration filter) so a consumer can match its inputs.
    """
    checks: Dict[str, Any] = {}
    projection: Dict[str, Any] = {}
    for check in CHECKS:
        summary = common.attempt_summary(Path(root) / check, common.check_attempt_status)
        row: Dict[str, Any] = {
            "status": summary["latest"],
            "killed": summary["killed"],
            "attempts": summary["attempts"],
        }
        if summary["attempts"]:
            latest = Path(summary["attempts"][-1]["path"])
            result_path, intent_path = latest / "result.json", latest / "intent.json"
            if result_path.is_file():
                result = common.read_json(result_path)
                row["result"] = {
                    "path": str(result_path),
                    "sha256": common.sha256_file(result_path),
                }
                if check.startswith("hazard-"):
                    row["wall_projection"] = result.get("wall_projection")
                    row["exploration_by_actor"] = result.get("exploration_by_actor")
                    projection[check.split("-", 1)[1]] = result.get("wall_projection")
            if intent_path.is_file():
                intent = common.read_json(intent_path)
                row["intent"] = {
                    "commit": (intent.get("git") or {}).get("commit"),
                    "step0_sha256": (intent.get("step0") or {}).get("sha256"),
                    "training_exclusions_sha256": (intent.get("training_exclusions") or {}).get(
                        "sha256"
                    ),
                    "ratification": intent.get("ratification"),
                    "exploration_filter": intent.get("exploration_filter"),
                }
        checks[check] = row
    if any(row["killed"] for row in checks.values()):
        status = "KILL"
    elif all(row["status"] == "ok" for row in checks.values()):
        status = "PASS"
    else:
        status = "NOT_PASSED"
    return {
        "root": str(root),
        "read_utc": common.utc_now(),
        "checks": checks,
        "wall_projection": projection,
        "stage0_fidelity": status,
    }


def fidelity_problems(
    snapshot: Mapping[str, Any],
    step0: Mapping[str, Any],
    namespace_report: Mapping[str, Any],
    ratification: Mapping[str, Any],
) -> List[str]:
    """Mismatches between the passed checks' recorded inputs and a run's inputs."""
    problems = []
    step0_sha = step0["checkpoint"]["sha256"]
    exclusions_sha = namespace_report["training_exclusions"]["sha256"]
    for check, row in snapshot["checks"].items():
        intent = row.get("intent")
        if row.get("status") != "ok":
            continue
        if intent is None:
            problems.append(f"{check}: no intent")
            continue
        if intent.get("step0_sha256") != step0_sha:
            problems.append(f"{check}: ran on another step-0 checkpoint")
        if intent.get("training_exclusions_sha256") != exclusions_sha:
            problems.append(f"{check}: ran with another training exclusion file")
        if check in FILTER_CHECKS and intent.get("exploration_filter") != ratification.get(
            "exploration_filter"
        ):
            problems.append(
                f"{check}: exploration filter {intent.get('exploration_filter')!r} is not the "
                f"ratified {ratification.get('exploration_filter')!r}"
            )
    return problems


def verdict(root: Path = spec.FIDELITY_ROOT) -> int:
    snapshot = verdict_snapshot(root)
    view = {
        "checks": {
            k: {"status": v["status"], "killed": v["killed"]} for k, v in snapshot["checks"].items()
        },
        "wall_projection": {
            arm: (
                None
                if not p
                else {
                    k: p.get(k)
                    for k in (
                        "projected_seconds",
                        "transitions_per_second",
                        "concern",
                        "exceeds_cap",
                    )
                }
            )
            for arm, p in snapshot["wall_projection"].items()
        },
        "stage0_fidelity": snapshot["stage0_fidelity"],
    }
    print(json.dumps(view, indent=1))
    return 0 if snapshot["stage0_fidelity"] == "PASS" else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("check", choices=("f1", "f2", "f3", "f4", "f5", "hazard", "verdict"))
    parser.add_argument("--arm", choices=spec.ARMS)
    parser.add_argument("--root", type=Path, default=spec.FIDELITY_ROOT)
    parser.add_argument(
        "--recovery",
        action="store_true",
        help="the one mechanical recovery after a non-guard failure (next recovery-N)",
    )
    parser.add_argument("--hazard-frames", type=int, default=spec.HAZARD_FRAMES)
    args = parser.parse_args(argv)
    if args.check == "verdict":
        return verdict(args.root)
    if args.check in ("f3", "hazard") and args.arm is None:
        parser.error(f"{args.check} needs --arm")
    name = f"{args.check}-{args.arm}" if args.check in ("f3", "hazard") else args.check
    try:
        out, kind = common.next_attempt_dir(
            args.root / name, common.check_attempt_status, args.recovery
        )
    except common.AttemptRefused as exc:
        return common.die(f"refusing: {exc}")
    if args.check == "f1":
        return run_f1(out)
    if args.check == "f2":
        return run_f2(out)
    if args.check == "f3":
        return run_f3(out, args.arm)
    if args.check == "f4":
        return run_f4(out)
    if args.check == "f5":
        return run_f5(out)
    return run_hazard(out, args.arm, args.hazard_frames)


if __name__ == "__main__":
    raise SystemExit(main())
