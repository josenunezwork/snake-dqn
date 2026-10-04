#!/usr/bin/env python3
"""FRP-v2 Stage 0 fidelity gates F1-F5 and the hazard acceptance check (Tier-1, Mac only).

All must pass (after at most one mechanical recovery) before any training run.

* **F1** step-0 SIMD records: the step-0 checkpoint + v8(8) reproduces champion + v8(8)
  SIMD H5000 records bit-identically (veto diagnostics minus wall-clock fields) on the
  4 fresh F1 worlds x 3 mixes (24 SIMD episodes, 1 slot, ~6 min).
* **F2** 0-update round trip: the learner's weights-only load of the step-0 checkpoint,
  saved through apex_train's mark writer, is tensor-identical (online and target) to the
  step-0 online weights, stays identical through a second load/save, and the eval loader
  gives the same Q (in-process, no episodes, seconds).
* **F3** reward parity, per arm, on >= 1000 live hero transitions of the arm's training
  world (actor 0, epsilon 0.1, v8 + veto-routed exploration): every reward equals
  0.25 x the June formula recomputed independently from the live ``last_reward_breakdown``
  (death: ``-12 (1 + 3 min(L/150, cap))`` unfloored; else ``clamp(sum terms, -12, 5)``),
  the death formula is also probed in situ at L = 50/150/300/600/1200, and every replay row
  the actor emits equals the n-step return recomputed from the transition log.
* **F4** epsilon = 0 actor decisions: on 3 fresh frozen-mix worlds, the gate-world actor's
  v8 decisions (frame, base, final action, head, length) over a 500-frame prefix equal the
  eval harness's (``tournament_eval.rollout`` + v8 via ``dev_screen.hero_veto_installer``).
* **F5** lifecycle: forced hero deaths end the episode with a terminal row and no n-step row
  spans a death; truncation at the horizon leaves non-terminal bootstrapped rows (1..n-1
  steps); opponents that die respawn; the hero never respawns.
* **hazard** acceptance (per arm world): ``apex_train --learning-off`` with the exact
  training actors (5 x epsilon 0.1 ... 0.01, v8, veto-routed exploration) for 300k
  frames; PASS iff the hero hazard is <= 0.15 deaths per 1k hero frames; the L >= 400 share,
  the mass >= 500 hazard and the exploration routing counters are reported.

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

os.environ.setdefault("SNAKE_DQN_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse  # noqa: E402
import contextlib  # noqa: E402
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
F3_MAX_TRANSITIONS = 30000
F3_TARGET_DEATHS = 2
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
    from research.frp_v2_20261004.namespaces import load_namespace_report
    from research.frp_v2_20261004.rescale import load_step0

    return {"step0": load_step0(), "namespaces": load_namespace_report()}


def _gate(arm: str, inputs: Mapping[str, Any], purpose: str, **overrides: Any) -> Dict[str, Any]:
    from research.frp_v2_20261004.train_driver import gate_world_spec

    gate = gate_world_spec(
        arm,
        0,
        inputs["namespaces"]["training_exclusions"],
        purpose=purpose,
        domain=spec.FIDELITY_DOMAIN,
        horizon=overrides.pop("horizon", None),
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
    out.mkdir(parents=True)
    common.write_new_json(
        out / "intent.json",
        {
            "schema": SCHEMA,
            "check": check,
            "authority": spec.AUTHORITY,
            "created_utc": common.utc_now(),
            "git": common.git_state(),
            "package": common.package_hashes(),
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
    state = common.guard_state()
    refusal = common.require_guard_ok(state)
    if refusal:
        raise RuntimeError(f"refusing to start: {refusal}")
    slots = common.acquire_slots(1, SLOT_TIMEOUT_SECONDS)
    try:
        yield
    finally:
        common.release_slots(slots)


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
    passed = (
        config_ok
        and len(transitions) >= spec.F3_MIN_TRANSITIONS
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
        episodes=episodes,
        reward_mismatches=problems[:50],
        reward_mismatch_count=len(problems),
        replay_row_mismatches=row_problems[:50],
        death_probe=probe,
        gate_stats=actor.gate_stats,
        seconds=time.monotonic() - started,
        rule="every live hero reward == 0.25 x the June formula (unfloored, cap per arm); "
        "every replay row == the recomputed n-step return",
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
        death_rows = []
        for _ in range(F5_DEATH_EPISODES):
            log: List[Dict[str, Any]] = []
            before = len(client.rows)
            _, steps, pending = actor._run_gate_world_episode(on_transition=log.append)
            actor._send_experience_batch(pending)
            sent = client.rows[before:]
            expected = expected_rows(log, spec.CONTRACT["n_step"], spec.CONTRACT["gamma"])
            death_rows.append(
                {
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
            )
        checks["death_terminal"] = {
            "episodes": death_rows,
            "pass": all(
                r["ended_by_death"]
                and r["deaths_in_log"] == 1
                and r["steps"] == r["transitions"]
                and not r["row_problems"]
                and 1 <= r["terminal_rows"] <= spec.CONTRACT["n_step"]
                for r in death_rows
            ),
        }
        # (b) truncation: v8 + epsilon 0 at a 300-frame horizon (retry if the hero dies).
        gate_t = _gate("C", inputs, "f5", horizon=F5_TRUNCATION_HORIZON)
        actor_t, client_t = make_actor("C", gate_t, step0_path, base_epsilon=0.0)
        trunc: Dict[str, Any] = {"attempts": 0}
        for _ in range(5):
            log = []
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
        # (c) opponents respawn, (d) the hero never does: step a world directly.
        runner = actor_t._gate_runner
        episode = runner.new_episode(epsilon=0.0)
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
            "hero_respawned": hero_respawned,
            "pass": getattr(hero, "auto_respawn", True) is False and not hero_respawned,
        }
    passed = all(row["pass"] for row in checks.values())
    return _finish(out, "f5", passed, checks=checks)


# ----------------------------------------------------------------- hazard acceptance
def run_hazard(out: Path, arm: str, frames: int = spec.HAZARD_FRAMES) -> int:
    from research.frp_v2_20261004.supervise import run_supervised
    from research.frp_v2_20261004.train_driver import STOP_FILE, apex_train_command

    inputs = _inputs()
    step0_path = Path(inputs["step0"]["checkpoint"]["path"])
    state = common.guard_state()
    refusal = common.require_guard_ok(state)
    if refusal:
        raise RuntimeError(f"refusing to start: {refusal}")
    slots = common.acquire_slots(spec.TRAIN_SLOTS, SLOT_TIMEOUT_SECONDS)
    try:
        from research.frp_v2_20261004.train_driver import gate_world_spec

        gate = gate_world_spec(
            arm,
            0,
            inputs["namespaces"]["training_exclusions"],
            purpose=spec.hazard_purpose(arm),
            domain=spec.HAZARD_DOMAIN,
        )
        _start(out, f"hazard-{arm}", inputs, gate_world=gate, frames=int(frames))
        common.write_new_json(out / "gate_world.json", gate)
        common.write_new_json(
            out / "checkpoint_metadata.json", {"study": spec.STUDY_ID, "label": "hazard"}
        )
        cmd = apex_train_command(arm, 0, out, step0_path, learning_off_frames=frames)
        outcome = run_supervised(cmd, log_path=out / "train.log", stop_file=out / STOP_FILE)
    finally:
        common.release_slots(slots)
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
    passed = bool(completed and rate is not None and rate <= spec.HAZARD_MAX_PER_1K)
    return _finish(
        out,
        f"hazard-{arm}",
        passed,
        completed=bool(completed),
        supervision=outcome,
        hazard=hazard,
        explore=(gate_world.get("merged") or {}).get("explore"),
        veto=(gate_world.get("merged") or {}).get("veto"),
        per_actor=[
            {"actor_id": r.get("actor_id"), "epsilon": r.get("epsilon"), "hazard": r.get("hazard")}
            for r in gate_world.get("per_actor") or []
        ],
        rule=f"pooled hero deaths per 1k hero frames <= {spec.HAZARD_MAX_PER_1K} with learning "
        "off (L >= 400 share reported)",
    )


# ----------------------------------------------------------------- verdict
def verdict(root: Path = spec.FIDELITY_ROOT) -> int:
    rows = {}
    for check in CHECKS:
        found = None
        for candidate in (root / check / "recovery-1", root / check):
            path = candidate / "result.json"
            if path.is_file():
                found = common.read_json(path)
                break
        rows[check] = None if found is None else bool(found.get("pass"))
    passed = all(rows.values())
    print({"checks": rows, "stage0_fidelity": "PASS" if passed else "NOT_PASSED"})
    return 0 if passed else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("check", choices=("f1", "f2", "f3", "f4", "f5", "hazard", "verdict"))
    parser.add_argument("--arm", choices=spec.ARMS)
    parser.add_argument("--root", type=Path, default=spec.FIDELITY_ROOT)
    parser.add_argument("--recovery", action="store_true", help="write into <check>/recovery-1")
    parser.add_argument("--hazard-frames", type=int, default=spec.HAZARD_FRAMES)
    args = parser.parse_args(argv)
    if args.check == "verdict":
        return verdict(args.root)
    if args.check in ("f3", "hazard") and args.arm is None:
        parser.error(f"{args.check} needs --arm")
    name = f"{args.check}-{args.arm}" if args.check in ("f3", "hazard") else args.check
    out = args.root / name
    if args.recovery:
        out = out / "recovery-1"
    if out.exists():
        return common.die(f"refusing: {out} already exists (create-only)")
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
