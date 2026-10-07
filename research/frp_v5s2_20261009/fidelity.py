#!/usr/bin/env python3
"""FRP-v5-S fidelity gates (Tier-1, Mac): FRP-v5-H's checks forked onto the v5s domains with S in
place of H5, plus the sight checks (README "Fidelity checks"). All must PASS before any training
run (``train_driver.preflight`` reads the verdict in-process) and at analysis time (a verdict
other than PASS at the ratified commit is INVALID_ANALYSIS). Each check writes attempts
``<root>/<check>/``, ``recovery-1``, ...: a check stopped by the guard (AC, lid, thermal) is rerun
fresh; at most one attempt may fail for any other reason (``--recovery``); a second such failure
is a KILL (no science). Every check refuses to start without the recorded horizon switch
(``switch.py``) and the loop owner's ratification for this clean checkout (``ratify.py``, which
binds the switch record), and records both; C's checks use C's step 0 and config under the
recorded switch, S's checks S's.

* **F1s** exact warm start in situ: S's step 0 + v8(8) and C's step 0 + v8(8) (read in place)
  both reproduce C's step 0 + v8(8) loaded through Phase R's snapshot path: SIMD H5000 records
  identical (veto diagnostics minus wall-clock fields) on the 4 fresh F1 worlds x 3 mixes; and on
  every S hero decision the raw Q row of S's 67-D selection state equals C's Q row on its first 61
  columns bitwise (a read-only wrapper, E0's capture pattern). The same wrapper records F8 (b) and
  (c) (below).
* **F2** 0-update round trip, both arms: the learner's weights-only load of the arm's step-0
  checkpoint (S: 67-D online and target), saved through apex_train's mark writer, is
  tensor-identical to the step-0 online weights with the arm's contract under the switch, stays
  identical through a second load/save, and the eval loader gives the same Q.
* **F3** (arm C) and **F3s** (arm S) reward parity and the n-step accumulator on >= 1000 live hero
  transitions of the training world (mixed roster, actor 0, epsilon 0.1, v8 + route) including
  >= 1 live hero death: every reward equals 0.25 x the June formula, the death formula probed in
  situ at L = 50..1200, and every replay row equals the n-step return recomputed with the
  switch's gamma (0.99 OFF / 0.995 ON, both arms). F3s also requires every replay row (state and
  next state) to be 67 wide and, at every hero state build, columns 0-60 bit-identical to the 61-D
  state of the same snake built just before with the sight inputs off and columns 61-66 equal to
  ``sight_features_for_snake`` on the same world (float32 bits).
* **F4** (arm C's step 0) and **F4s** (arm S's step 0): on 3 fresh worlds per mix, the epsilon = 0
  gate-world actor's v8 decisions over a 500-frame prefix equal the eval harness's; F4s also
  requires every hero state the live actor builds to equal the SIMD runtime's selection state
  (``run_simd_eval`` as Phase R runs it) bit for bit on all 67 columns (per-column mismatch counts
  reported).
* **F5** lifecycle with scripted opponents and **F6** scripted-opponent frequency / no-push: as
  FRP-v4 / v5-H (arm C's step 0 and config under the switch).
* **F7** runtime contract: per arm a real ``apex_train`` run of the arm's config from the arm's
  step 0 (1 actor, learning on, 30 updates, marks 0 / 30, the fidelity domain) records the
  learner's and the actor's gamma / n-step / target period for the switch, ``input_size`` 67 (S)
  / 61 (C) in the learner, the replay buffer and the actor, a TD-target clamp record, u0 identical
  to the step 0 and marks of the arm's width.
* **F8** sight parity and definition match (derived; no episode of its own): (a) F4s's per-column
  live <-> SIMD equality on columns 61-66; (b) at every S hero decision of the F1s worlds the six
  inputs of ``src.game.sight_features.sight_features_for_sim_row`` on the decision-time sim equal
  ``e0.s_features(world, state, e0.action_counts(...))`` built E0's way (float64, exact); (c) the
  share of those decisions whose carried columns 61-66 differ from the decision-time values
  (descriptive). PASS iff F1s and F4s passed, (a) has no mismatch and (b) has none.
* **hazard** acceptance on arm S's config and step 0 (learning off, 300k frames, <= 0.15 hero
  deaths per 1k hero frames); S's actors behave like C's at step 0 and are the slower ones (the
  sight inputs), so its wall projection bounds both arms.

Usage (each writes ``<root>/<check>/`` create-only; exit 0 iff it passed)::

    ./venv/bin/python -m research.frp_v5s2_20261009.fidelity f2
    ... f3 | f3s | f4 | f4s | f5 | f6 | f7 | f1s | f8 | hazard
    ./venv/bin/python -m research.frp_v5s2_20261009.fidelity all
    ./venv/bin/python -m research.frp_v5s2_20261009.fidelity verdict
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
from typing import (  # noqa: E402
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
)

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v5s2_20261009 import common, spec  # noqa: E402

SCHEMA = f"{spec.SCHEMA_PREFIX}/fidelity/v1"
CHECKS = ("f1s", "f2", "f3", "f3s", "f4", "f4s", "f5", "f6", "f7", "f8", "hazard")
ALL_CHECKS = CHECKS
# Checks whose actors explore through v8 with the ratified filter (must match it).
FILTER_CHECKS = ("f3", "f3s", "f5", "f6", "f7", "hazard")
# Checks that build the mixed-roster gate world (their intent must record spec.ROSTER_MODE).
ROSTER_CHECKS = ("f3", "f3s", "f4", "f4s", "f5", "f6", "f7", "hazard")
# Checks that use S's step 0 (their intent must record its sha256; every check records it).
S_CHECKS = ("f1s", "f2", "f3s", "f4s", "f7", "f8", "hazard")
# F8 derives its verdict from these checks' latest passed results.
F8_SOURCES = ("f1s", "f4s")
F7_MARKS = (0, spec.F7_UPDATES)
F3_MAX_TRANSITIONS = 60000
F3_TARGET_DEATHS = 2
F3_MIN_DEATHS = 1
F3_PROBE_LENGTHS = (50, 150, 300, 600, 1200)
F5_DEATH_EPISODES = 3  # forced-death episodes per mix and path
F5_TRUNCATION_HORIZON = 300
F5_RESPAWN_FRAMES = 1500
F5_RESPAWN_WITHIN = 5
F5_FORCED_KILL_FIRST = 40  # frame of the first forced opponent death, then every 60 frames
F5_FORCED_KILL_EVERY = 60
SLOT_TIMEOUT_SECONDS = 600.0
SCRIPTED_SLOTS_MEAN = common.SCRIPTED_SLOTS_MEAN  # (0 + 5 + 2) / 3, defined in common
SCRIPTED_SLOTS_VAR = common.SCRIPTED_SLOTS_VAR
SIGHT_START, SIGHT_END = spec.SIGHT_COLUMNS


# ----------------------------------------------------------------- small pure helpers
def strip_timing(value: Any) -> Any:
    """``value`` without wall-clock fields (any key containing ``seconds``), recursively."""
    if isinstance(value, dict):
        return {k: strip_timing(v) for k, v in value.items() if "seconds" not in str(k)}
    if isinstance(value, list):
        return [strip_timing(v) for v in value]
    return value


def death_reward_expected(
    length: int, cap: float = spec.DEATH_LENGTH_CAPS[spec.ARM_C], scale: float = spec.REWARD_SCALE
) -> float:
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


def reward_problems(
    row: Mapping[str, Any], cap: float = spec.DEATH_LENGTH_CAPS[spec.ARM_C]
) -> List[str]:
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


def _width(row: Any) -> Optional[int]:
    """The last-axis width of one replay row's state (``None`` for a missing one)."""
    if row is None:
        return None
    shape = getattr(row, "shape", None)
    return int(shape[-1]) if shape else len(row)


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
                    "state_width": _width(batch["states"][i]),
                    "next_state_width": _width(batch["next_states"][i]),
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


share_problems = common.share_problems
scripted_slot_problems = common.scripted_slot_problems


# ----------------------------------------------------------------- shared setup
def _inputs() -> Dict[str, Any]:
    """Switch record, ratification (time box, clean checkout, the same switch record), both
    arms' step 0 and the namespaces, all re-verified."""
    from research.frp_v5s2_20261009.namespaces import load_namespace_report
    from research.frp_v5s2_20261009.ratify import load_ratification
    from research.frp_v5s2_20261009.step0 import load_step0
    from research.frp_v5s2_20261009.switch import load_switch

    switch_doc = load_switch()
    ratification = load_ratification()
    return {
        "switch": switch_doc,
        "ratification": ratification,
        "step0": load_step0(spec.ARM_C, switch_doc),
        "step0_s": load_step0(spec.ARM_S, switch_doc),
        "namespaces": load_namespace_report(),
    }


def _filter(inputs: Mapping[str, Any]) -> str:
    return str(inputs["ratification"]["exploration_filter"])


def _switch(inputs: Mapping[str, Any]) -> str:
    return str(inputs["switch"]["value"])


def _step0_path(inputs: Mapping[str, Any], arm: str) -> Path:
    key = "step0_s" if arm == spec.ARM_S else "step0"
    return Path(inputs[key]["checkpoint"]["path"])


def _gate(
    inputs: Mapping[str, Any], purpose: str, arm: str = spec.ARM_C, **overrides: Any
) -> Dict[str, Any]:
    from research.frp_v5s2_20261009.train_driver import gate_world_spec

    gate = gate_world_spec(
        spec.SEEDS[0],
        inputs["namespaces"]["training_exclusions"],
        arm=arm,
        purpose=purpose,
        domain=spec.FIDELITY_DOMAIN,
        horizon=overrides.pop("horizon", None),
        explore_filter=_filter(inputs),
    )
    gate.update(overrides)
    return gate


def make_actor(
    gate: Mapping[str, Any],
    step0_path: Path,
    *,
    arm: str,
    switch: str,
    base_epsilon: float = spec.EPSILON_BASE,
    actor_id: int = 0,
    danger_exploration_rate: float = spec.DANGER_EXPLORATION,
):
    """An in-process gate-world ``ApexActor`` on the step-0 weights (``run`` without the loop):
    the arm's network width, the switch's gamma and the arm's config under the switch."""
    import torch

    from src.model.apex_network import ApexNetwork
    from src.training.apex_actor import ApexActor

    net = ApexNetwork(
        spec.INPUT_SIZES[arm], spec.CONTRACT["hidden_size"], spec.CONTRACT["output_size"]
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
        gamma=spec.gamma(switch),
        n_step=spec.CONTRACT["n_step"],
        base_epsilon=base_epsilon,
        epsilon_alpha=spec.EPSILON_ALPHA,
        boost_exploration_rate=spec.BOOST_EXPLORATION,
        danger_exploration_rate=danger_exploration_rate,
        config_path=str(spec.arm_config(arm, switch)),
        base_seed=spec.run_seed(spec.SEEDS[0], arm),
        gate_world=dict(gate),
    )
    actor._initialize_runtime()
    return actor, client


class EpisodeCapture:
    """Wraps a runner's ``new_episode`` to snapshot what was built (the world is released after)."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.built: List[Dict[str, Any]] = []
        self._original = runner.new_episode
        runner.new_episode = self._new_episode

    def _new_episode(self, **kwargs: Any) -> Any:
        episode = self._original(**kwargs)
        snakes = list(episode.game_state.snakes)
        self.built.append(
            {
                "mix": episode.mix,
                "mix_index": episode.mix_index,
                "roster": list(episode.roster),
                "opponent_kinds": list(episode.opponent_kinds or []),
                "snake_types": [type(s).__name__ for s in snakes],
                "scripted_has_transition_hook": [
                    hasattr(s, "last_transition_frame")
                    for s in snakes
                    if type(s).__name__ == "ScriptedSnake"
                ],
                "hero_is_slot0": episode.hero is snakes[0],
                "world_seed": episode.world_seed,
            }
        )
        return episode

    def restore(self) -> None:
        self.runner.new_episode = self._original


def _start(out: Path, check: str, inputs: Mapping[str, Any], **extra: Any) -> None:
    from research.frp_v5s2_20261009.ratify import ratification_record
    from research.frp_v5s2_20261009.switch import switch_record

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
            "platform": common.podenv.platform_record(),
            "package": common.package_hashes(),
            "ratification": ratification_record(inputs["ratification"]),
            "horizon_switch": switch_record(inputs["switch"]),
            "exploration_filter": _filter(inputs),
            "roster_mode": spec.ROSTER_MODE if check in ROSTER_CHECKS else None,
            "step0": inputs["step0"]["checkpoint"],
            "step0_s": inputs["step0_s"]["checkpoint"],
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
    print(f"[frp-v5s2 fidelity] {check}: {'PASS' if passed else 'FAIL'} ({out / 'result.json'})")
    return 0 if passed else 1


@contextlib.contextmanager
def _one_slot() -> Iterator[None]:
    with common.guarded_slots(1, SLOT_TIMEOUT_SECONDS):
        yield


def _scripted_and_pool_lookup() -> Dict[str, Any]:
    """``member sha256 -> tournament_eval agent spec`` for the pool and the scripted anchors
    (independent of ``gate_roster``'s own lookup)."""
    from src.evaluation.strict_promotion import scripted_agent

    lookup: Dict[str, Any] = {sha: ("checkpoint", path) for path, sha in spec.pool_paths()}
    for name in ("greedy_food", "random_safe"):
        lookup[scripted_agent(name)["sha256"]] = ("scripted", name)
    return lookup


def roster_strings(agents: Sequence[Any]) -> List[str]:
    """``GateEpisode.roster`` spelling of agent specs (checkpoint path / ``scripted:<name>``)."""
    return [a[1] if a[0] == "checkpoint" else f"scripted:{a[1]}" for a in agents]


# ----------------------------------------------------------------- F1s (+ F8 (b), (c))
class SightDecisionProbe:
    """Read-only capture at every 67-D (S) hero decision of a ``run_simd_eval`` call.

    Installed by :func:`sight_decision_probe` around ``Vector61SimdPolicy.actions`` (the original
    runs first and its result is returned unchanged, E0's capture pattern). Per decision row:

    * F1s: the raw Q row of S's network on its 67-D selection state (batch 1, the row-wise call
      shape) equals C's network on the first 61 columns of that state (``torch.equal``);
    * F8 (b): ``sight_features_for_sim_row`` on the decision-time sim equals E0's ``s_features`` on
      E0's world snapshot of the same row (``Sampler.world_state``; exact float64);
    * F8 (c): whether the carried columns 61-66 differ (float32 bits) from the decision-time
      values (descriptive; per column).
    """

    def __init__(self, c_network: Any) -> None:
        self.c_network = c_network
        self.decisions = 0
        self.q_mismatches = 0
        self.first_q_mismatch: Optional[Dict[str, Any]] = None
        self.definition_mismatches = 0
        self.first_definition_mismatch: Optional[Dict[str, Any]] = None
        self.carried_differs = 0
        self.carried_differs_by_column = [0] * (SIGHT_END - SIGHT_START)
        self._sampler: Any = None

    def _e0_world(self, sim: Any, env: int, slot: int):
        from research.train_smarter_e0_20261007 import e0

        if self._sampler is None or self._sampler.sim is not sim:
            sampler = e0.Sampler(1, None)
            sampler.sim = sim
            sampler.meta = {
                "grid_width": int(sim.grid_w),
                "grid_height": int(sim.grid_h),
                "min_boost_length": int(sim.cfg.min_boost_length),
                "boost_cost_frames": int(sim.cfg.boost_length_cost_frames),
                "trail_food": bool(sim.v2),
            }
            self._sampler = sampler
        return self._sampler.world_state(sim, env, slot)

    def capture(self, policy: Any, sim: Any, slots: Any) -> None:
        import numpy as np
        import torch

        from research.train_smarter_e0_20261007 import e0
        from src.game.sight_features import sight_features_for_sim_row

        slots = np.asarray(slots, dtype=np.int64).reshape(-1, 2)
        states, exact = policy.runtime.selection(slots)
        mask = np.asarray(exact, dtype=bool).copy()
        mask[~mask.any(axis=1), :3] = True  # the live fallback (as the policy's own mask)
        x = torch.from_numpy(np.ascontiguousarray(states, dtype=np.float32))
        for i, (env, slot) in enumerate(slots.tolist()):
            self.decisions += 1
            frame = int(sim.frame[env])
            with torch.no_grad():
                q_s = policy.network(x[i : i + 1])
                q_c = self.c_network(x[i : i + 1, :SIGHT_START].contiguous())
            if not torch.equal(q_s, q_c):
                self.q_mismatches += 1
                if self.first_q_mismatch is None:
                    self.first_q_mismatch = {
                        "env": env,
                        "frame": frame,
                        "q_s": q_s.flatten().tolist(),
                        "q_c": q_c.flatten().tolist(),
                    }
            now = [float(v) for v in sight_features_for_sim_row(sim, env, slot)]
            world, state = self._e0_world(sim, env, slot)
            reference = [
                float(v)
                for v in e0.s_features(world, state, e0.action_counts(world, state, mask[i]))
            ]
            if now != reference:
                self.definition_mismatches += 1
                if self.first_definition_mismatch is None:
                    self.first_definition_mismatch = {
                        "env": env,
                        "frame": frame,
                        "package": now,
                        "e0": reference,
                    }
            now32 = np.asarray(now, dtype=np.float64).astype(np.float32)
            carried = np.ascontiguousarray(states[i, SIGHT_START:SIGHT_END], dtype=np.float32)
            differs = carried.view(np.uint32) != now32.view(np.uint32)
            if differs.any():
                self.carried_differs += 1
                for column in np.flatnonzero(differs).tolist():
                    self.carried_differs_by_column[column] += 1

    def report(self) -> Dict[str, Any]:
        from src.game.sight_features import SIGHT_FEATURE_NAMES

        return {
            "decisions": self.decisions,
            "q_mismatches": self.q_mismatches,
            "first_q_mismatch": self.first_q_mismatch,
            "f8_definition": {
                "decisions": self.decisions,
                "mismatches": self.definition_mismatches,
                "first_mismatch": self.first_definition_mismatch,
                "rule": "sight_features_for_sim_row == e0.s_features(E0 world snapshot, "
                "e0.action_counts) at every S hero decision, float64 exact",
            },
            "f8_carried_vs_decision_time": {
                "decisions": self.decisions,
                "differ": self.carried_differs,
                "share": self.carried_differs / self.decisions if self.decisions else None,
                "by_column": dict(zip(SIGHT_FEATURE_NAMES, self.carried_differs_by_column)),
                "role": "descriptive (README 'Computation instant')",
            },
        }


@contextlib.contextmanager
def sight_decision_probe(probe: SightDecisionProbe) -> Iterator[SightDecisionProbe]:
    """Wrap ``Vector61SimdPolicy.actions`` read-only for 67-D policies (restored on exit)."""
    from src.simd_env.vector61_policy import Vector61SimdPolicy

    original = Vector61SimdPolicy.actions
    width = spec.INPUT_SIZES[spec.ARM_S]

    def actions(self, masks, sim, slots):  # type: ignore[no-untyped-def]
        out = original(self, masks, sim, slots)
        if int(self.input_size) == width:
            probe.capture(self, sim, slots)
        return out

    Vector61SimdPolicy.actions = actions
    try:
        yield probe
    finally:
        Vector61SimdPolicy.actions = original


def e0_code_problems() -> Dict[str, Any]:
    """The E0 code F8 (b) compares with must be the pinned E0 code (sha256)."""
    rows = {}
    for name in ("code", "diagnose", "veto_v3_bfs"):
        row = spec.E0_PROVENANCE[name]
        path = spec.REPO / row["path"]
        digest = common.sha256_file(path) if path.is_file() else None
        rows[name] = {"path": row["path"], "sha256": digest, "pinned": row["sha256"]}
    problems = [
        f"{k}: {v['path']} is not the pinned E0 code"
        for k, v in rows.items()
        if v["sha256"] != v["pinned"]
    ]
    return {"files": rows, "problems": problems}


def c_network(step0_path: Path):
    """C's step-0 online network (61-D), eval mode."""
    import torch

    from src.model.apex_network import ApexNetwork

    net = ApexNetwork(
        spec.INPUT_SIZES[spec.ARM_C], spec.CONTRACT["hidden_size"], spec.CONTRACT["output_size"]
    )
    blob = torch.load(step0_path, map_location="cpu", weights_only=False)
    net.load_state_dict(blob["dqn_state_dict"])
    net.eval()
    return net


def run_f1s(out: Path) -> int:
    from research.apex_safety_20260926 import dev_screen as ds
    from research.frp_v5s2_20261009.namespaces import bank
    from src.core.config_loader import load_and_initialize_config
    from src.evaluation.strict_promotion import _expected_world_identity
    from src.scripts.tournament_eval import evaluation_profile_for_name
    from src.simd_env.eval_engine import run_simd_eval

    inputs = _inputs()
    seeds = bank(spec.FIDELITY_DOMAIN, "f1", spec.F1_WORLDS_PER_MIX)
    if inputs["namespaces"]["banks"]["fidelity/f1"] != seeds:
        raise ValueError("F1 worlds differ from the namespace report")
    e0_code = e0_code_problems()
    if e0_code["problems"]:
        raise ValueError(f"E0 code differs from the pinned code: {e0_code['problems']}")
    with _one_slot():
        common.configure_torch(2)
        if common.sha256_file(ds.DEFAULT_CONFIG) != ds.CONFIG_SHA256:
            raise ValueError("deployment config bytes differ from the pinned config")
        load_and_initialize_config(str(ds.DEFAULT_CONFIG))
        profile = evaluation_profile_for_name(spec.PROFILE_NAME, spec.H5000)
        if profile.digest != spec.PROFILE_DIGEST:
            raise ValueError("profile digest differs from the pinned promotion-v2 digest")
        _start(out, "f1s", inputs, worlds=seeds, e0_code=e0_code["files"])
        from research.frp_v5s2_20261009.evaluate import snapshot as eval_snapshot

        snapshots = ds.snapshot_checkpoints(ds.DEFAULT_CHECKPOINT_DIR, out)
        lookup = ds.agent_lookup(snapshots)
        c_sha = inputs["step0"]["checkpoint"]["sha256"]
        c_path = _step0_path(inputs, spec.ARM_C)
        s_path = _step0_path(inputs, spec.ARM_S)
        # C's step 0 exactly as Phase R loads a hero (a sha-verified snapshot copy under out/),
        # against C's and S's step 0 read in place (the files the learner resumes).
        reference_path = eval_snapshot({c_sha: str(c_path)}, out)[c_sha]
        snapshots = {**snapshots, c_sha: reference_path}
        heroes = {
            "c_snapshot": ("checkpoint", reference_path),
            "c_step0": ("checkpoint", str(c_path)),
            "s_step0": ("checkpoint", str(s_path)),
        }
        probe = SightDecisionProbe(c_network(c_path))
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
                context = (
                    sight_decision_probe(probe) if name == "s_step0" else contextlib.nullcontext()
                )
                with context:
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
                ref = common.json_safe(strip_timing(records["c_snapshot"][i]))
                c = common.json_safe(strip_timing(records["c_step0"][i]))
                s = common.json_safe(strip_timing(records["s_step0"][i]))
                for name in heroes:
                    common.write_new_json(
                        out / "records" / f"{name}-{mix}-{seed}.json", records[name][i]
                    )
                c_ok = common.canonical(ref) == common.canonical(c)
                s_ok = common.canonical(ref) == common.canonical(s)
                results.append(
                    {
                        "mix": mix,
                        "world_seed": seed,
                        "identical": c_ok and s_ok,
                        "c_identical": c_ok,
                        "s_identical": s_ok,
                        "mass_integral": ref.get("mass_integral"),
                    }
                )
        for sha, path in snapshots.items():
            if common.sha256_file(path) != sha:
                raise RuntimeError(f"snapshot {path} changed during F1s")
    identical = sum(r["identical"] for r in results)
    planned = len(spec.MIXES) * spec.F1_WORLDS_PER_MIX
    report = probe.report()
    return _finish(
        out,
        "f1s",
        identical == planned
        and len(results) == planned
        and report["decisions"] > 0
        and report["q_mismatches"] == 0,
        planned=planned,
        identical=identical,
        results=results,
        horizon_switch=_switch(inputs),
        **report,
        rule="every SIMD H5000 record (veto diagnostics minus wall-clock) of S's step 0 + v8(8) "
        "(zero-column widening of C's step 0) and of C's step 0 + v8(8) (read in place) equals "
        "C's step 0 + v8(8) loaded through Phase R's snapshot path; at every S hero decision the "
        "raw Q row of the 67-D state equals C's Q row on its first 61 columns (torch.equal)",
        platform=common.podenv.platform_record(),
    )


# ----------------------------------------------------------------- F2
def run_f2(out: Path) -> int:
    import numpy as np
    import torch

    from research.frp_v5s2_20261009.step0 import random_probe
    from research.frp_v5s2_20261009.train_driver import mark_width_problems, verify_u0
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
    switch = _switch(inputs)
    torch.set_num_threads(1)
    _start(out, "f2", inputs)
    arms: Dict[str, Any] = {}
    for arm in (spec.ARM_C, spec.ARM_S):
        step0_path = _step0_path(inputs, arm)
        load_and_initialize_config(str(spec.arm_config(arm, switch)))
        apex_config = dict(spec.contract(arm, switch))
        width = spec.INPUT_SIZES[arm]

        def round_trip(source: Path, target: Path, width: int = width) -> str:
            state = load_validated_apex_resume_checkpoint(
                str(source), {}, map_location="cpu", resume_mode="weights-only"
            )
            learner = create_apex_learner(
                input_size=width,
                hidden_size=spec.CONTRACT["hidden_size"],
                output_size=spec.CONTRACT["output_size"],
                batch_size=256,
                learning_rate=1e-4,
                gamma=spec.gamma(switch),
                n_step=spec.CONTRACT["n_step"],
                target_update_freq=spec.target_period(switch),
                buffer_client=LocalApexBuffer(capacity=1024, state_size=width),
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

        first = out / f"apex_mark_u0_{arm}.pth"
        second = out / f"apex_mark_u0_roundtrip2_{arm}.pth"
        sha1 = round_trip(step0_path, first)
        sha2 = round_trip(first, second)
        check1 = verify_u0(first, step0_path, arm, switch)
        check2 = verify_u0(second, step0_path, arm, switch)
        widths = [mark_width_problems(path, arm) for path in (first, second)]
        x61, sight = random_probe(512)
        states = x61 if arm == spec.ARM_C else np.concatenate([x61, sight], axis=1)
        x = torch.from_numpy(np.ascontiguousarray(states, dtype=np.float32))
        with torch.no_grad():
            q_step0 = build_policy_from_checkpoint(str(step0_path)).dqn(x)
            q_mark = build_policy_from_checkpoint(str(first)).dqn(x)
        q_equal = bool(torch.equal(q_step0, q_mark))
        width_problems = [p for row in widths for p in row["problems"]]
        arms[arm] = {
            "step0": str(step0_path),
            "input_size": width,
            "first": {"sha256": sha1, **check1},
            "second": {"sha256": sha2, **check2},
            "width_problems": width_problems,
            "eval_loader_q_equal": q_equal,
            "pass": bool(
                check1["identical"] and check2["identical"] and q_equal and not width_problems
            ),
        }
    return _finish(
        out,
        "f2",
        all(row["pass"] for row in arms.values()),
        arms=arms,
        horizon_switch=switch,
        rule="per arm: weights-only load + mark save (twice) is tensor-identical to the arm's "
        "step 0 with the arm's contract under the switch (input_size 67 / 61, gamma 0.99 OFF / "
        "0.995 ON); online and target 67 / 61 wide; eval Q equal",
    )


# ----------------------------------------------------------------- F3
def _episode_mix(actor: Any, before: Mapping[str, int]) -> Optional[str]:
    """The mix of the episode an actor just played (the per-mix episode counter that moved)."""
    after = actor.gate_stats["mix"]["episodes"]
    moved = [m for m in spec.MIXES if int(after[m]) == int(before[m]) + 1]
    return moved[0] if len(moved) == 1 else None


class SightStateShadow:
    """F3s: at every state build of a sight snake (the 67-D hero), a shadow 61-D build of the same
    snake just before (sight inputs off, enemy memory not updated) and the six inputs recomputed
    on the same world; the real 67-D state's columns 0-60 must equal the shadow and 61-66 the
    recomputed inputs (float32 bits). The real build runs unchanged and its result is returned."""

    def __init__(self) -> None:
        self.builds = 0
        self.base_mismatches = 0
        self.sight_mismatches = 0
        self.width_problems = 0
        self.first_problem: Optional[Dict[str, Any]] = None

    def _note(self, kind: str, frame: Any) -> None:
        if self.first_problem is None:
            self.first_problem = {"kind": kind, "frame": frame}

    @contextlib.contextmanager
    def installed(self) -> Iterator["SightStateShadow"]:
        import numpy as np

        from src.game.sight_features import sight_features_for_snake
        from src.game.snake_state import SnakeStateMixin

        original = SnakeStateMixin.get_state
        missing = object()
        shadow = self

        def get_state(self, other_snakes, food, update_enemy_memory=True):  # type: ignore
            if not self._uses_sight_inputs():
                return original(self, other_snakes, food, update_enemy_memory)
            previous = self.__dict__.get("sight_inputs", missing)
            self.sight_inputs = False
            try:
                base = original(self, other_snakes, food, update_enemy_memory=False)
            finally:
                if previous is missing:
                    del self.sight_inputs
                else:
                    self.sight_inputs = previous
            full = original(self, other_snakes, food, update_enemy_memory)
            sight = np.asarray(sight_features_for_snake(self, other_snakes, food), np.float64)
            shadow.builds += 1
            frame = getattr(self, "_get_frame", lambda: None)()
            a = np.ascontiguousarray(full.detach().cpu().numpy(), dtype=np.float32)
            b = np.ascontiguousarray(base.detach().cpu().numpy(), dtype=np.float32)
            if a.shape != (SIGHT_END,) or b.shape != (SIGHT_START,):
                shadow.width_problems += 1
                shadow._note(f"widths {a.shape} / {b.shape}", frame)
                return full
            if not np.array_equal(a[:SIGHT_START].view(np.uint32), b.view(np.uint32)):
                shadow.base_mismatches += 1
                shadow._note("columns 0-60 differ from the 61-D build", frame)
            s32 = np.ascontiguousarray(sight.astype(np.float32))
            if not np.array_equal(a[SIGHT_START:].view(np.uint32), s32.view(np.uint32)):
                shadow.sight_mismatches += 1
                shadow._note("columns 61-66 differ from sight_features_for_snake", frame)
            return full

        SnakeStateMixin.get_state = get_state
        try:
            yield self
        finally:
            SnakeStateMixin.get_state = original

    def report(self) -> Dict[str, Any]:
        return {
            "builds": self.builds,
            "base_column_mismatches": self.base_mismatches,
            "sight_column_mismatches": self.sight_mismatches,
            "width_problems": self.width_problems,
            "first_problem": self.first_problem,
            "pass": self.builds > 0
            and not (self.base_mismatches or self.sight_mismatches or self.width_problems),
        }


def row_width_problems(rows: Sequence[Mapping[str, Any]], width: int) -> List[str]:
    """Replay rows whose state or next state is not ``width`` wide (empty = all are)."""
    bad = [
        i
        for i, r in enumerate(rows)
        if r.get("state_width") != width
        or (r.get("next_state_width") is not None and r.get("next_state_width") != width)
    ]
    return [f"{len(bad)} replay rows are not {width} wide (first {bad[:5]})"] if bad else []


def run_f3(out: Path, arm: str = spec.ARM_C) -> int:
    """F3 (arm C) or F3s (arm S: S's step 0 and config, 67-D rows, base/sight column checks);
    both at the switch's gamma."""
    from src.core.game_config import GameConfig
    from src.training.gate_world import exploration_summary

    check = "f3" if arm == spec.ARM_C else "f3s"
    inputs = _inputs()
    switch = _switch(inputs)
    step0_path = _step0_path(inputs, arm)
    gamma = spec.gamma(switch)
    width = spec.INPUT_SIZES[arm]
    shadow = SightStateShadow() if arm == spec.ARM_S else None
    with _one_slot():
        common.configure_torch(1)
        gate = _gate(inputs, check, arm=arm)
        _start(out, check, inputs, gate_world=gate, arm=arm, gamma=gamma, switch=switch)
        actor, client = make_actor(gate, step0_path, arm=arm, switch=switch)
        runtime = {
            "actor_gamma": float(actor.gamma),
            "actor_n_step": int(actor.n_step),
            "actor_input_size": int(actor.local_network.input_size),
            "hero_policy_input_size": int(actor._gate_hero_policy.input_size),
        }
        cap = spec.DEATH_LENGTH_CAPS[arm]
        config_ok = (
            GameConfig.APEX_GAMMA == gamma
            and runtime["actor_gamma"] == gamma
            and runtime["actor_n_step"] == spec.N_STEP
            and runtime["actor_input_size"] == width
            and runtime["hero_policy_input_size"] == width
            and GameConfig.INPUT_SIZE == width
            and bool(GameConfig.USE_SIGHT) == (arm == spec.ARM_S)
            and GameConfig.REWARD_DEATH_LENGTH_CAP == cap
            and GameConfig.REWARD_DEATH_FLOOR is False
            and GameConfig.REWARD_SCALE == spec.REWARD_SCALE
            and GameConfig.REWARD_VERSION == 1
        )
        transitions: List[Dict[str, Any]] = []
        problems: List[Dict[str, Any]] = []
        row_problems: List[str] = []
        by_mix = {m: {"episodes": 0, "transitions": 0, "deaths": 0} for m in spec.MIXES}
        deaths = 0
        episodes = 0
        started = time.monotonic()
        context = shadow.installed() if shadow is not None else contextlib.nullcontext()
        with context:
            while len(transitions) < F3_MAX_TRANSITIONS and (
                len(transitions) < spec.F3_MIN_TRANSITIONS or deaths < F3_TARGET_DEATHS
            ):
                episode_rows: List[Dict[str, Any]] = []
                before_rows = len(client.rows)
                before_mix = dict(actor.gate_stats["mix"]["episodes"])
                _, _, pending = actor._run_gate_world_episode(
                    stream_to_buffer=True, on_transition=episode_rows.append
                )
                actor._send_experience_batch(pending)
                episodes += 1
                mix = _episode_mix(actor, before_mix)
                for row in episode_rows:
                    issues = reward_problems(row, cap)
                    if issues:
                        problems.append({"frame": row["frame"], "mix": mix, "issues": issues})
                    deaths += int(row["done"])
                    if mix is not None:
                        by_mix[mix]["deaths"] += int(row["done"])
                if mix is not None:
                    by_mix[mix]["episodes"] += 1
                    by_mix[mix]["transitions"] += len(episode_rows)
                transitions.extend(episode_rows)
                row_problems += compare_rows(
                    expected_rows(episode_rows, spec.CONTRACT["n_step"], gamma),
                    client.rows[before_rows:],
                )
        probe = _death_probe(actor, cap)
    widths = row_width_problems(client.rows, width)
    shadow_report = shadow.report() if shadow is not None else None
    passed = (
        config_ok
        and len(transitions) >= spec.F3_MIN_TRANSITIONS
        and deaths >= F3_MIN_DEATHS
        and not problems
        and not row_problems
        and not probe["problems"]
        and not widths
        and (shadow_report is None or shadow_report["pass"])
    )
    return _finish(
        out,
        check,
        passed,
        arm=arm,
        gamma=gamma,
        horizon_switch=switch,
        runtime=runtime,
        config_knobs_ok=config_ok,
        transitions=len(transitions),
        replay_rows=len(client.rows),
        replay_row_width_problems=widths,
        sight_state_shadow=shadow_report,
        deaths_observed=deaths,
        deaths_required=F3_MIN_DEATHS,
        episodes=episodes,
        by_mix=by_mix,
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
            "from June (independently found AST-identical to aeb5695 by the FRP-v2 review)"
        ),
        rule="every live hero reward == 0.25 x the June formula (unfloored, cap 8), "
        f">= {F3_MIN_DEATHS} live hero death(s); every replay row == the recomputed n-step "
        "return with the switch's gamma (mixed-roster world); config, actor and hero width and "
        "gamma = the arm's under the switch; every replay row the arm's width; F3s: every hero "
        "state's columns 0-60 == its 61-D build and 61-66 == sight_features_for_snake",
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


@contextlib.contextmanager
def live_hero_states(policy: Any, log: Dict[int, Any]) -> Iterator[Dict[int, Any]]:
    """Record the selection state of every decision of the snake driven by ``policy`` (the
    gate-world hero), keyed by frame (``AISnake.update`` wrapped; the original runs first)."""
    from src.game.ai_snake import AISnake

    original = AISnake.update

    def update(self, other_snakes, food, **kwargs):  # type: ignore[no-untyped-def]
        original(self, other_snakes, food, **kwargs)
        state = getattr(self, "_pre_collision_state", None)
        if getattr(self, "policy", None) is policy and state is not None:
            frame = int(self._get_frame())
            if frame in log:
                raise RuntimeError(f"two hero decisions at frame {frame}")
            log[frame] = state.detach().cpu().numpy().astype("float32").copy()

    AISnake.update = update
    try:
        yield log
    finally:
        AISnake.update = original


def simd_hero_states(
    step0_path: Path,
    agents: Sequence[Any],
    world_seed: int,
    row: Mapping[str, Any],
    mix: str,
    frames: int,
) -> Dict[int, Any]:
    """The SIMD runtime's slot-0 selection state per frame of one world, as Phase R runs it
    (deployment config, ``run_simd_eval(vector61=True)``, v8(8), row-wise forwards)."""
    import dataclasses

    from research.apex_safety_20260926 import dev_screen as ds
    from src.core.config_loader import load_and_initialize_config
    from src.evaluation.strict_promotion import _expected_world_identity
    from src.scripts.tournament_eval import evaluation_profile_for_name
    from src.simd_env.eval_engine import run_simd_eval

    if common.sha256_file(ds.DEFAULT_CONFIG) != ds.CONFIG_SHA256:
        raise ValueError("deployment config bytes differ from the pinned config")
    load_and_initialize_config(str(ds.DEFAULT_CONFIG))
    profile = dataclasses.replace(
        evaluation_profile_for_name(spec.PROFILE_NAME, spec.H5000), scored_horizon=int(frames)
    )
    states: Dict[int, Any] = {}

    def trace(payload: Mapping[str, Any]) -> None:
        if bool(payload["ready"][0, 0]):
            states[int(payload["frame"][0])] = payload["state"][0, 0].copy()

    run_simd_eval(
        ("checkpoint", str(step0_path)),
        list(agents),
        int(frames),
        [int(world_seed)],
        profile=profile,
        opponent_specs_by_world={int(world_seed): list(agents)},
        world_identities={int(world_seed): _expected_world_identity(row)},
        mix_id=mix,
        vector61=True,
        hero_safety_veto=spec.VETO,
        vector61_forward=spec.VECTOR61_FORWARD,
        hero_safety_veto_lambda=spec.VETO_LAMBDA,
        vector61_trace=trace,
    )
    return states


def compare_states(live: Mapping[int, Any], simd: Mapping[int, Any], width: int) -> Dict[str, Any]:
    """Live vs SIMD hero states, bit for bit, on every frame the live hero decided."""
    import numpy as np

    by_column = [0] * int(width)
    missing, wrong_width, compared, rows_differ = [], [], 0, 0
    first = None
    for frame in sorted(live):
        a = np.ascontiguousarray(live[frame], dtype=np.float32)
        b = simd.get(frame)
        if b is None:
            missing.append(frame)
            continue
        b = np.ascontiguousarray(b, dtype=np.float32)
        if a.shape != (width,) or b.shape != (width,):
            wrong_width.append(frame)
            continue
        compared += 1
        differs = a.view(np.uint32) != b.view(np.uint32)
        if differs.any():
            rows_differ += 1
            first = first or {"frame": frame, "columns": np.flatnonzero(differs).tolist()}
            for column in np.flatnonzero(differs).tolist():
                by_column[column] += 1
    return {
        "live_frames": len(live),
        "simd_frames": len(simd),
        "compared": compared,
        "rows_differ": rows_differ,
        "mismatches_by_column": by_column,
        "sight_column_mismatches": by_column[SIGHT_START:SIGHT_END] if width > SIGHT_START else [],
        "missing_in_simd": missing[:20],
        "missing_in_simd_count": len(missing),
        "wrong_width_count": len(wrong_width),
        "first_difference": first,
        "identical": compared == len(live) > 0 and rows_differ == 0,
    }


def run_f4(out: Path, arm: str = spec.ARM_C) -> int:
    """F4 (arm C's step 0) or F4s (arm S's step 0: also live vs SIMD hero states, 67 columns)."""
    import dataclasses

    from research.apex_safety_20260926 import dev_screen as ds
    from research.frp_v5s2_20261009.namespaces import bank
    from src.core.config_loader import load_and_initialize_config
    from src.evaluation import safety_veto_v8
    from src.evaluation.strict_promotion import _expected_world_identity
    from src.scripts import tournament_eval

    check = "f4" if arm == spec.ARM_C else "f4s"
    inputs = _inputs()
    switch = _switch(inputs)
    step0_path = _step0_path(inputs, arm)
    width = spec.INPUT_SIZES[arm]
    seeds = bank(spec.FIDELITY_DOMAIN, "f4", spec.F4_WORLDS)
    if inputs["namespaces"]["banks"]["fidelity/f4"] != seeds:
        raise ValueError("F4 worlds differ from the namespace report")
    rows = common.design_rows(seeds)  # every mix: the strict roster row of each world index
    results = []
    with _one_slot():
        common.configure_torch(1)
        gate = _gate(inputs, f"{check}-unused", arm=arm, horizon=spec.F4_FRAMES)
        _start(out, check, inputs, worlds=seeds, gate_world=gate, arm=arm, switch=switch)
        actor, _client = make_actor(gate, step0_path, arm=arm, switch=switch, base_epsilon=0.0)
        if actor.epsilon != 0.0:
            raise ValueError("F4 actor epsilon must be 0")
        profile = dataclasses.replace(
            tournament_eval.evaluation_profile_for_name(spec.PROFILE_NAME, spec.H5000),
            scored_horizon=spec.F4_FRAMES,
        )
        lookup = _scripted_and_pool_lookup()
        capture = EpisodeCapture(actor._gate_runner)
        for mix in spec.MIXES:
            mix_rows = sorted(
                (r for r in rows if r["mix"] == mix), key=lambda r: int(r["world_index"])
            )
            for row in mix_rows:
                index = int(row["world_index"])
                # Actor path: the mix's per-mix episode counter must equal the world index
                # (same strict rotation as the row).
                if actor._gate_runner.mix_episodes[mix] != index:
                    raise ValueError("F4 rows must be played in per-mix world-index order")
                actor_log: List[tuple] = []
                live_states: Dict[int, Any] = {}
                original = safety_veto_v8.install_space_and_head_veto
                safety_veto_v8.install_space_and_head_veto = _recording_v8(actor_log)
                try:
                    with live_hero_states(actor._gate_hero_policy, live_states):
                        _, steps, _pending = actor._run_gate_world_episode(
                            world_seed=int(row["world_seed"]), gate_mix=mix
                        )
                finally:
                    safety_veto_v8.install_space_and_head_veto = original
                built = capture.built[-1]
                expected_agents = [lookup[s["member_sha256"]] for s in row["slots"]]
                roster_matches = (
                    built["mix"] == mix
                    and built["mix_index"] == index
                    and built["roster"] == roster_strings(expected_agents)
                )
                # Eval harness path (live, under the arm's config).
                eval_log: List[tuple] = []
                with ds.hero_veto_installer(_recording_v8(eval_log)):
                    record = tournament_eval.rollout(
                        ("checkpoint", str(step0_path)),
                        expected_agents,
                        spec.F4_FRAMES,
                        int(row["world_seed"]),
                        profile=profile,
                        world_identity=_expected_world_identity(row),
                        mix_id=mix,
                        hero_safety_veto=True,
                    )
                state_parity = None
                if arm == spec.ARM_S:
                    # SIMD path, as Phase R runs it (deployment config), then back to the arm's.
                    try:
                        simd_states = simd_hero_states(
                            step0_path,
                            expected_agents,
                            int(row["world_seed"]),
                            row,
                            mix,
                            spec.F4_FRAMES,
                        )
                    finally:
                        load_and_initialize_config(str(spec.arm_config(arm, switch)))
                    state_parity = compare_states(live_states, simd_states, width)
                decisions_identical = roster_matches and actor_log == eval_log
                results.append(
                    {
                        "mix": mix,
                        "world_seed": int(row["world_seed"]),
                        "world_index": index,
                        "roster_matches": roster_matches,
                        "actor_steps": int(steps),
                        "actor_decisions": len(actor_log),
                        "eval_decisions": len(eval_log),
                        "decisions_identical": decisions_identical,
                        "hero_states_recorded": len(live_states),
                        "state_parity": state_parity,
                        "identical": decisions_identical
                        and (state_parity is None or state_parity["identical"]),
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
        capture.restore()
    planned = spec.F4_WORLDS * len(spec.MIXES)
    identical = sum(r["identical"] for r in results)
    columns = [0] * width
    for r in results:
        for c, n in enumerate((r["state_parity"] or {}).get("mismatches_by_column") or []):
            columns[c] += int(n)
    return _finish(
        out,
        check,
        identical == len(results) == planned,
        arm=arm,
        horizon_switch=switch,
        planned=planned,
        identical=identical,
        results=results,
        state_mismatches_by_column=columns if arm == spec.ARM_S else None,
        sight_column_mismatches=columns[SIGHT_START:SIGHT_END] if arm == spec.ARM_S else None,
        states_compared=sum((r["state_parity"] or {}).get("compared", 0) for r in results),
        rule="epsilon=0 gate-world actor v8 decisions (frame, base, action, head, length) over "
        "a 500-frame prefix == tournament_eval.rollout + v8 on the same world and strict roster "
        "row, in each of the three mixes (scripted opponents included); F4s: every hero state "
        "the live actor builds == the SIMD runtime's slot-0 selection state on all 67 columns "
        "(float32 bits)",
    )


# ----------------------------------------------------------------- F5
def _forced_death_episodes(
    actor: Any,
    client: RecordingClient,
    episodes: int,
    cap: Optional[float] = None,
    mix: Optional[str] = None,
    gamma: float = spec.CONTRACT["gamma"],
) -> List[Dict[str, Any]]:
    """Play ``episodes`` forced-death episodes (of ``mix``); per episode the lifecycle facts
    (and, with ``cap``, the June reward parity of every transition)."""
    rows = []
    for _ in range(episodes):
        log: List[Dict[str, Any]] = []
        before = len(client.rows)
        _, steps, pending = actor._run_gate_world_episode(on_transition=log.append, gate_mix=mix)
        actor._send_experience_batch(pending)
        sent = client.rows[before:]
        expected = expected_rows(log, spec.CONTRACT["n_step"], gamma)
        row = {
            "mix": mix,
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


def _opponent_respawn_check(runner: Any, mix: str) -> Dict[str, Any]:
    """One forced-death hero episode of ``mix``: opponents (checkpoint and scripted) respawn.

    Every opponent slot is killed once, through the engine's own death path (the food drop and
    ``Snake.die`` that a wall or self collision runs), at frames 40, 100, ...; each must be alive
    again within :data:`F5_RESPAWN_WITHIN` frames and keep its snake class (a scripted opponent
    stays a ``ScriptedSnake``). Natural opponent deaths are tracked the same way. The hero
    (epsilon 1, danger exploration 1, no veto) dies early and must stay dead.
    """
    from src.training.gate_world import release_gate_episode_world, step_gate_episode

    episode = runner.new_episode(epsilon=1.0, danger_exploration_rate=1.0, mix=mix)
    gs, hero = episode.game_state, episode.hero
    classes = [type(s).__name__ for s in gs.snakes]
    forced: Dict[int, Dict[str, Any]] = {}
    schedule = {
        slot: F5_FORCED_KILL_FIRST + F5_FORCED_KILL_EVERY * (slot - 1)
        for slot in range(1, len(gs.snakes))
    }
    natural_deaths = 0
    respawn_delays: List[int] = []
    dead_since: Dict[int, int] = {}
    hero_dead_frames = 0
    hero_respawned = False
    try:
        for frame in range(F5_RESPAWN_FRAMES):
            for slot, due_frame in list(schedule.items()):
                victim = gs.snakes[slot]
                if frame >= due_frame and victim.is_alive:  # a snake that just died waits a frame
                    gs._drop_food_from_snake(victim)
                    victim.die()
                    forced[slot] = {
                        "kind": episode.opponent_kinds[slot - 1],
                        "class": classes[slot],
                        "killed_at": frame,
                        "respawn_delay": None,
                    }
                    dead_since[victim.id] = frame
                    del schedule[slot]
            step_gate_episode(episode)
            for index, snake in enumerate(gs.snakes[1:], start=1):
                if not snake.is_alive and snake.id not in dead_since:
                    dead_since[snake.id] = frame
                    natural_deaths += 1
                elif snake.is_alive and snake.id in dead_since:
                    delay = frame - dead_since.pop(snake.id)
                    respawn_delays.append(delay)
                    if index in forced and forced[index]["respawn_delay"] is None:
                        forced[index]["respawn_delay"] = delay
            if not hero.is_alive:
                hero_dead_frames += 1
            elif hero_dead_frames:
                hero_respawned = True
        final_classes = [type(s).__name__ for s in gs.snakes]
        final_alive = [bool(s.is_alive) for s in gs.snakes]
        # A snake that died within the last F5_RESPAWN_WITHIN frames has not had its respawn
        # window yet (natural opponent deaths happen throughout the scripted mix): it is judged
        # by the delays already seen, not by its state at the end.
        last_frame = F5_RESPAWN_FRAMES - 1
        in_window = {
            snake_id
            for snake_id, since in dead_since.items()
            if last_frame - since < F5_RESPAWN_WITHIN
        }
        overdue = {
            snake_id: since for snake_id, since in dead_since.items() if snake_id not in in_window
        }
        settled_alive = [
            alive
            for snake, alive in zip(gs.snakes[1:], final_alive[1:])
            if snake.id not in in_window
        ]
    finally:
        release_gate_episode_world(gs)
    expected_forced = len(classes) - 1
    return {
        "mix": mix,
        "frames": F5_RESPAWN_FRAMES,
        "classes": classes,
        "classes_unchanged": final_classes == classes,
        "forced": {str(k): v for k, v in sorted(forced.items())},
        "forced_count": len(forced),
        "natural_opponent_deaths": natural_deaths,
        "respawn_delays": respawn_delays,
        "still_dead_at_end": len(dead_since),
        "dead_in_respawn_window_at_end": len(in_window),
        "overdue_at_end": len(overdue),
        "hero_dead_frames": hero_dead_frames,
        "hero_respawned": hero_respawned,
        "hero_auto_respawn": bool(getattr(hero, "auto_respawn", True)),
        "pass_opponents": (
            len(forced) == expected_forced
            and all(
                v["respawn_delay"] is not None and v["respawn_delay"] <= F5_RESPAWN_WITHIN
                for v in forced.values()
            )
            and all(d <= F5_RESPAWN_WITHIN for d in respawn_delays)
            and final_classes == classes
            and all(settled_alive)
            and not overdue
        ),
        "pass_hero": (
            getattr(hero, "auto_respawn", True) is False
            and hero_dead_frames > 0
            and not hero_respawned
            and not final_alive[0]
        ),
    }


def run_f5(out: Path) -> int:
    inputs = _inputs()
    switch = _switch(inputs)
    gamma = spec.gamma(switch)
    step0_path = _step0_path(inputs, spec.ARM_C)
    actor_args = {"arm": spec.ARM_C, "switch": switch}
    checks: Dict[str, Any] = {}
    with _one_slot():
        common.configure_torch(1)
        _start(out, "f5", inputs, arm=spec.ARM_C, switch=switch)
        # (a) forced deaths: no veto, epsilon 1, danger exploration 1 -> quick deaths, per mix.
        gate = _gate(inputs, "f5", veto=None, explore_through_veto=False, horizon=spec.H5000)
        actor, client = make_actor(
            gate, step0_path, base_epsilon=1.0, danger_exploration_rate=1.0, **actor_args
        )
        death_rows = []
        for mix in spec.MIXES:
            death_rows += _forced_death_episodes(
                actor, client, F5_DEATH_EPISODES, mix=mix, gamma=gamma
            )
        checks["death_terminal"] = {"episodes": death_rows, "pass": _lifecycle_ok(death_rows)}
        # (c) opponents (checkpoint and scripted) respawn and (d) a dead hero never respawns,
        # in each mix, on the same runner (forced-death hero).
        runner = actor._gate_runner
        respawn_rows = [_opponent_respawn_check(runner, mix) for mix in spec.MIXES]
        checks["opponents_respawn"] = {
            "per_mix": respawn_rows,
            "scripted_slots_exercised": sum(
                1 for r in respawn_rows for v in r["forced"].values() if v["kind"] == "scripted"
            ),
            "pass": all(r["pass_opponents"] for r in respawn_rows)
            and any(v["kind"] == "scripted" for r in respawn_rows for v in r["forced"].values()),
        }
        checks["hero_never_respawns"] = {
            "per_mix": [
                {
                    k: r[k]
                    for k in ("mix", "hero_auto_respawn", "hero_dead_frames", "hero_respawned")
                }
                for r in respawn_rows
            ],
            "exercised": all(r["hero_dead_frames"] > 0 for r in respawn_rows),
            "pass": all(r["pass_hero"] for r in respawn_rows),
        }
        # (b) truncation: v8 + epsilon 0 at a 300-frame horizon (retry if the hero dies), per mix.
        gate_t = _gate(inputs, "f5", horizon=F5_TRUNCATION_HORIZON)
        actor_t, client_t = make_actor(gate_t, step0_path, base_epsilon=0.0, **actor_args)
        trunc_rows: List[Dict[str, Any]] = []
        for mix in spec.MIXES:
            trunc: Dict[str, Any] = {"mix": mix, "attempts": 0}
            for _ in range(5):
                log: List[Dict[str, Any]] = []
                before = len(client_t.rows)
                _, steps, pending = actor_t._run_gate_world_episode(
                    on_transition=log.append, gate_mix=mix
                )
                actor_t._send_experience_batch(pending)
                trunc["attempts"] += 1
                if log and not log[-1]["done"]:
                    sent = client_t.rows[before:]
                    expected = expected_rows(log, spec.CONTRACT["n_step"], gamma)
                    tail = sent[-spec.CONTRACT["n_step"] :]
                    trunc.update(
                        {
                            "steps": steps,
                            "rows": len(sent),
                            "terminal_rows": sum(int(r["done"]) for r in sent),
                            "tail_bootstrap_steps": [r["bootstrap_steps"] for r in tail],
                            "tail_next_state_nonzero": [r["next_state_nonzero"] for r in tail],
                            "row_problems": compare_rows(expected, sent),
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
            trunc_rows.append(trunc)
        checks["truncation_nonterminal"] = {
            "per_mix": trunc_rows,
            "truncations": actor_t.gate_stats["truncations"],
            "pass": all(t["pass"] for t in trunc_rows),
        }
        # (a') forced deaths with the training actors' path on: v8 (lambda 8), veto-routed
        # exploration with the ratified filter; epsilon 1 and danger exploration 1 (masked
        # proposals bypass the veto) -> quick deaths whose reward is the June formula with
        # cap 8 x 0.25, per mix.
        gate_v = _gate(inputs, "f5-v8", horizon=spec.H10000)
        actor_v, client_v = make_actor(
            gate_v, step0_path, base_epsilon=1.0, danger_exploration_rate=1.0, **actor_args
        )
        v8_rows = []
        for mix in spec.MIXES:
            v8_rows += _forced_death_episodes(
                actor_v,
                client_v,
                F5_DEATH_EPISODES,
                cap=spec.DEATH_LENGTH_CAPS[spec.ARM_C],
                mix=mix,
                gamma=gamma,
            )
        checks["death_terminal_v8_routed"] = {
            "exploration_filter": _filter(inputs),
            "episodes": v8_rows,
            "veto_decisions": actor_v.gate_stats["veto"],
            "explore": actor_v.gate_stats["explore"],
            "pass": _lifecycle_ok(v8_rows)
            and all(r["death_reward"] == r["death_reward_expected"] for r in v8_rows),
        }
    passed = all(row["pass"] for row in checks.values())
    return _finish(out, "f5", passed, checks=checks, arm=spec.ARM_C, horizon_switch=switch)


# ----------------------------------------------------------------- F6
def sampler_checks(
    domain: str, purposes: Sequence[str], draws: int, plan: Any
) -> List[Dict[str, Any]]:
    """F6 (a) and (c) per actor stream: shares and the mean scripted slots per episode."""
    from src.training.gate_roster import mix_stream

    rows = []
    for purpose in purposes:
        stream = mix_stream(domain, purpose, draws)
        again = mix_stream(domain, purpose, draws)
        counts = {m: stream.count(m) for m in spec.MIXES}
        scripted = [plan.scripted_slots(m) for m in stream]
        mean_slots = sum(scripted) / len(scripted)
        issues = share_problems(counts) + scripted_slot_problems(mean_slots, draws)
        if stream != again:
            issues.append("the sampler is not deterministic")
        rows.append(
            {
                "purpose": purpose,
                "draws": draws,
                "counts": counts,
                "shares": {m: counts[m] / draws for m in spec.MIXES},
                "mean_scripted_slots": mean_slots,
                "expected_mean_scripted_slots": SCRIPTED_SLOTS_MEAN,
                "problems": issues,
            }
        )
    return rows


def roster_parity(plan: Any, periods: int) -> Dict[str, Any]:
    """F6 (b): the plan's rosters equal ``dev_screen._design_rows`` for every mix and index."""
    count = int(periods) * plan.period
    rows = common.design_rows(list(range(count)))
    problems = []
    checked = 0
    for row in rows:
        index = int(row["world_index"])
        expected = [s["member_sha256"] for s in row["slots"]]
        actual = plan.members(row["mix"], index)
        checked += 1
        if actual != expected:
            problems.append({"mix": row["mix"], "index": index})
    return {"checked": checked, "indices": count, "problems": problems[:20]}


def run_f6(out: Path) -> int:
    from src.training.gate_roster import StrictRosterPlan

    inputs = _inputs()
    switch = _switch(inputs)
    step0_path = _step0_path(inputs, spec.ARM_C)
    with _one_slot():
        common.configure_torch(1)
        gate = _gate(inputs, "f6", horizon=spec.F6_EPISODE_FRAMES)
        _start(out, "f6", inputs, gate_world=gate, arm=spec.ARM_C, switch=switch)
        plan = StrictRosterPlan(spec.pool_paths(), spec.ROSTER_WIDTH)
        purposes = [
            spec.train_purpose(spec.SEEDS[0]).format(actor_id=i) for i in range(spec.NUM_ACTORS)
        ]
        sampler = sampler_checks(spec.TRAIN_DOMAIN, purposes, spec.F6_SAMPLER_DRAWS, plan)
        parity = roster_parity(plan, spec.F6_ROSTER_PERIODS)
        # (d) real episodes in each mix on the actor path.
        actor, client = make_actor(gate, step0_path, arm=spec.ARM_C, switch=switch)
        capture = EpisodeCapture(actor._gate_runner)
        real: List[Dict[str, Any]] = []
        lookup = _scripted_and_pool_lookup()
        for mix in spec.MIXES:
            stats_before = json.loads(json.dumps(actor.gate_stats["mix"]))
            before_rows = len(client.rows)
            log: List[Dict[str, Any]] = []
            _, steps, pending = actor._run_gate_world_episode(
                stream_to_buffer=True, on_transition=log.append, gate_mix=mix
            )
            actor._send_experience_batch(pending)
            built = capture.built[-1]
            sent = client.rows[before_rows:]
            index = int(built["mix_index"])
            expected_agents = [lookup[sha] for sha in plan.members(mix, index)]
            expected_types = ["AISnake"] + [
                "ScriptedSnake" if kind == "scripted" else "AISnake" for kind, _ in expected_agents
            ]
            mix_stats = actor.gate_stats["mix"]
            scripted_added = int(mix_stats["scripted_opponent_slots"]) - int(
                stats_before["scripted_opponent_slots"]
            )
            problems = []
            if built["snake_types"] != expected_types:
                problems.append(f"snake types {built['snake_types']} != {expected_types}")
            if any(built["scripted_has_transition_hook"]):
                problems.append("a scripted snake has a transition hook")
            if not built["hero_is_slot0"]:
                problems.append("the hero is not slot 0")
            if built["roster"] != roster_strings(expected_agents):
                problems.append("built roster differs from the strict row")
            if not log:
                problems.append("no hero transition was played")
            if len(sent) != len(log):
                problems.append(f"{len(sent)} rows sent for {len(log)} hero transitions")
            if [int(r["action"]) for r in sent] != [int(t["action"]) for t in log]:
                problems.append("sent actions differ from the hero's transition log")
            problems += compare_rows(
                expected_rows(log, spec.CONTRACT["n_step"], spec.gamma(switch)), sent
            )
            if scripted_added != plan.scripted_slots(mix):
                problems.append(
                    f"counters saw {scripted_added} scripted slots, expected "
                    f"{plan.scripted_slots(mix)}"
                )
            if int(mix_stats["episodes"][mix]) != int(stats_before["episodes"][mix]) + 1:
                problems.append("the per-mix episode counter did not move by one")
            real.append(
                {
                    "mix": mix,
                    "mix_index": index,
                    "steps": int(steps),
                    "hero_transitions": len(log),
                    "rows_sent": len(sent),
                    "snake_types": built["snake_types"],
                    "scripted_slots": scripted_added,
                    "problems": problems,
                }
            )
        capture.restore()
    problems_all = (
        [p for row in sampler for p in row["problems"]]
        + list(parity["problems"])
        + [p for row in real for p in row["problems"]]
    )
    return _finish(
        out,
        "f6",
        not problems_all,
        sampler=sampler,
        roster_parity=parity,
        real_episodes=real,
        problems=problems_all[:50],
        rule=f"mix shares within {spec.F6_SIGMA} sigma of 1/3 and mean scripted slots within "
        f"{spec.F6_SIGMA} sigma of 7/3 per actor stream; strict roster rows == dev_screen's; real "
        "episodes: ScriptedSnake exactly in the strict slots without a transition hook, the actor "
        "sends exactly the hero's rows, per-mix counters match",
    )


# ----------------------------------------------------------------- hazard acceptance
def wall_projection(summary: Mapping[str, Any]) -> Dict[str, Any]:
    """Projected training wall time from the hazard run's actor frame rate.

    A run needs ``spec.train_transitions_needed()`` pushed (hero) transitions at the replay
    ratio cap; the hazard check measures arm S's 5 actors (the slower arm: the hero builds the
    sight inputs) on the mixed-roster world with learning off (``hero_frames /
    elapsed_seconds``, startup included, so slightly conservative). Assumes the learner does not
    slow the actors (7 single-thread processes in 3 slots). It bounds both arms.
    """
    hazard = (summary.get("gate_world") or {}).get("hazard") or {}
    frames = hazard.get("hero_frames") or 0
    elapsed = summary.get("elapsed_seconds") or 0.0
    needed = spec.train_transitions_needed()
    if not frames or not elapsed:
        return {"arms": list(spec.ARMS), "available": False}
    fps = float(frames) / float(elapsed)
    projected = needed / fps
    return {
        "arms": list(spec.ARMS),
        "measured_arm": spec.ARM_S,
        "available": True,
        "hero_frames": int(frames),
        "elapsed_seconds": float(elapsed),
        "transitions_per_second": fps,
        "transitions_needed": needed,
        "projected_seconds": projected,
        "cap_seconds": spec.train_wall_cap_seconds(),
        "concern_seconds": spec.train_wall_concern_seconds(),
        "concern": projected > spec.train_wall_concern_seconds(),
        "exceeds_cap": projected > spec.train_wall_cap_seconds(),
        "note": "one run at a time on the Mac's 3 slots; the hazard check measures arm S's "
        "actors (the slower arm: the hero builds the six sight inputs; C's actors behave like "
        "S's at step 0 without that cost), so the projection bounds both arms",
    }


def run_hazard(out: Path, frames: int = spec.HAZARD_FRAMES, inputs=None) -> int:
    from research.frp_v5s2_20261009.supervise import run_supervised
    from research.frp_v5s2_20261009.train_driver import (
        STOP_FILE,
        apex_train_command,
        gate_world_spec,
    )

    inputs = inputs or _inputs()
    switch = _switch(inputs)
    arm = spec.ARM_S
    step0_path = _step0_path(inputs, arm)
    with common.guarded_slots(spec.train_slots(), SLOT_TIMEOUT_SECONDS):
        gate = gate_world_spec(
            spec.SEEDS[0],
            inputs["namespaces"]["training_exclusions"],
            purpose=spec.hazard_purpose(),
            domain=spec.HAZARD_DOMAIN,
            explore_filter=_filter(inputs),
            arm=arm,
        )
        _start(out, "hazard", inputs, gate_world=gate, frames=int(frames), arm=arm)
        common.write_new_json(out / "gate_world.json", gate)
        common.write_new_json(
            out / "checkpoint_metadata.json",
            {"study": spec.STUDY_ID, "label": "hazard", "arm": arm, "horizon_switch": switch},
        )
        cmd = apex_train_command(
            spec.SEEDS[0], out, step0_path, arm=arm, switch=switch, learning_off_frames=frames
        )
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
    widths = [
        r.get("actor_input_size")
        for r in gate_world.get("per_actor") or []
        if r.get("actor_input_size") != spec.INPUT_SIZES[arm]
    ]
    passed = bool(
        completed
        and not guard_stopped
        and rate is not None
        and rate <= spec.HAZARD_MAX_PER_1K
        and not widths
    )
    return _finish(
        out,
        "hazard",
        passed,
        arm=arm,
        horizon_switch=switch,
        completed=bool(completed),
        guard_stopped=guard_stopped,
        supervision=outcome,
        hazard=hazard,
        actor_width_problems=widths,
        by_mix=gate_world.get("by_mix"),
        exploration_filter=_filter(inputs),
        roster_mode=gate["roster_mode"],
        exploration=gate_world.get("exploration"),
        exploration_by_actor=[
            {"actor_id": r.get("actor_id"), **(r.get("exploration") or {})}
            for r in gate_world.get("per_actor") or []
        ],
        explore=(gate_world.get("merged") or {}).get("explore"),
        veto=(gate_world.get("merged") or {}).get("veto"),
        per_actor=[
            {
                "actor_id": r.get("actor_id"),
                "epsilon": r.get("epsilon"),
                "input_size": r.get("actor_input_size"),
                "hazard": r.get("hazard"),
                "by_mix": r.get("by_mix"),
            }
            for r in gate_world.get("per_actor") or []
        ],
        wall_projection=wall_projection(summary),
        rule=f"arm S's config and step 0: pooled hero deaths per 1k hero frames <= "
        f"{spec.HAZARD_MAX_PER_1K} with learning off (L >= 400 share, hazard and exposure by mix "
        "reported; every actor 67 wide); a guard-stopped run is rerun, not judged; the wall "
        "projection bounds both arms",
    )


# ----------------------------------------------------------------- F7 runtime contract
def f7_problems(arm: str, switch: str, summary: Mapping[str, Any]) -> List[str]:
    """Why an F7 run summary does not show ``arm``'s runtime contract under ``switch``."""
    from research.frp_v5s2_20261009.train_driver import runtime_contract_problems

    return runtime_contract_problems(arm, switch, summary, actors_expected=spec.F7_ACTORS)


def run_f7(out: Path) -> int:
    """A short real ``apex_train`` run per arm (1 actor, learning on): the runtime contract."""
    from research.frp_v5s2_20261009.supervise import run_supervised
    from research.frp_v5s2_20261009.train_driver import (
        STOP_FILE,
        apex_train_command,
        gate_world_spec,
        mark_width_problems,
        verify_u0,
    )

    inputs = _inputs()
    switch = _switch(inputs)
    arms: Dict[str, Any] = {}
    with common.guarded_slots(2, SLOT_TIMEOUT_SECONDS):
        _start(out, "f7", inputs, updates=spec.F7_UPDATES, actors=spec.F7_ACTORS, switch=switch)
        for arm in spec.ARMS:
            step0_path = _step0_path(inputs, arm)
            sub = out / f"arm-{arm}"
            sub.mkdir()
            gate = gate_world_spec(
                spec.SEEDS[0],
                inputs["namespaces"]["training_exclusions"],
                arm=arm,
                purpose=f"f7/{arm}/actor{{actor_id}}",
                domain=spec.FIDELITY_DOMAIN,
                explore_filter=_filter(inputs),
            )
            common.write_new_json(sub / "gate_world.json", gate)
            common.write_new_json(
                sub / "checkpoint_metadata.json",
                {"study": spec.STUDY_ID, "label": "f7", "arm": arm, "horizon_switch": switch},
            )
            cmd = apex_train_command(
                spec.SEEDS[0],
                sub,
                step0_path,
                arm=arm,
                switch=switch,
                max_updates=spec.F7_UPDATES,
                marks=F7_MARKS,
                num_actors=spec.F7_ACTORS,
            )
            outcome = run_supervised(cmd, log_path=sub / "train.log", stop_file=sub / STOP_FILE)
            summary_path = sub / "run_summary.json"
            summary = common.read_json(summary_path) if summary_path.is_file() else {}
            problems = f7_problems(arm, switch, summary)
            if outcome["returncode"] != 0:
                problems.insert(0, f"apex_train exit code {outcome['returncode']}")
            if summary.get("exit_cause") != "learner_update_budget":
                problems.append(f"exit cause {summary.get('exit_cause')!r}")
            marks = summary.get("marks_saved") or {}
            u0 = None
            if "0" in marks:
                u0 = verify_u0(Path(marks["0"]["path"]), step0_path, arm, switch)
                if not u0["identical"]:
                    problems.extend(u0["problems"])
            else:
                problems.append("mark 0 not saved")
            if str(spec.F7_UPDATES) not in marks:
                problems.append(f"mark {spec.F7_UPDATES} not saved")
            else:
                last = marks[str(spec.F7_UPDATES)]
                if not (last.get("td_target_clamp") or {}).get("targets"):
                    problems.append("no clamp record at the last mark")
                problems.extend(mark_width_problems(Path(last["path"]), arm)["problems"])
            arms[arm] = {
                "pass": not problems and not outcome["stop_reason"],
                "problems": problems,
                "guard_stopped": bool(outcome["stop_reason"]),
                "supervision": outcome,
                "learner_contract": summary.get("learner_contract"),
                "actor_contracts": [
                    {
                        "actor_id": r.get("actor_id"),
                        "input_size": r.get("actor_input_size"),
                        **(r.get("actor_contract") or {}),
                    }
                    for r in (summary.get("gate_world") or {}).get("per_actor") or []
                ],
                "td_target_clamp": summary.get("td_target_clamp"),
                "marks": marks,
                "u0_check": u0,
            }
            if arms[arm]["guard_stopped"]:
                break
    return _finish(
        out,
        "f7",
        len(arms) == len(spec.ARMS) and all(r["pass"] for r in arms.values()),
        arms=arms,
        horizon_switch=switch,
        guard_stopped=any(r["guard_stopped"] for r in arms.values()),
        rule="per arm, a real apex_train run (1 actor, learning on, 30 updates) records the "
        "learner's gamma / n-step / target period / clip / input_size, the replay state size and "
        "the actor process's own gamma / n-step / input_size equal to the arm's under the switch "
        "(OFF 0.99 / 3 / 2500, ON 0.995 / 3 / 1000; clip 100; S 67, C 61), a TD-target clamp "
        "record at the marks, u0 identical to the arm's step 0 and the marks the arm's width",
    )


# ----------------------------------------------------------------- F8 (derived)
def _latest_passed_result(root: Path, check: str) -> Optional[Dict[str, Any]]:
    """The latest attempt's result of ``check`` if it passed (with its path and sha256)."""
    summary = common.attempt_summary(Path(root) / check, common.check_attempt_status)
    if summary["latest"] != "ok":
        return None
    path = Path(summary["attempts"][-1]["path"]) / "result.json"
    return {**common.read_json(path), "_path": str(path), "_sha256": common.sha256_file(path)}


def f8_verdict(f1s: Optional[Mapping[str, Any]], f4s: Optional[Mapping[str, Any]]) -> Dict:
    """F8 from F1s's and F4s's passed results (pure): (a) no sight-column mismatch live <-> SIMD,
    (b) no definition mismatch vs E0, (c) the carried-vs-decision-time share (reported)."""
    problems = []
    if f1s is None:
        problems.append("F1s has not passed")
    if f4s is None:
        problems.append("F4s has not passed")
    parity = list((f4s or {}).get("sight_column_mismatches") or [])
    compared = int((f4s or {}).get("states_compared") or 0)
    definition = (f1s or {}).get("f8_definition") or {}
    if f4s is not None:
        if len(parity) != SIGHT_END - SIGHT_START or any(int(v) for v in parity):
            problems.append(f"(a) live <-> SIMD sight columns differ: {parity}")
        if compared <= 0:
            problems.append("(a) no hero state was compared")
    if f1s is not None:
        if int(definition.get("decisions") or 0) <= 0:
            problems.append("(b) no S hero decision was checked")
        if int(definition.get("mismatches", 1)) != 0:
            problems.append(f"(b) {definition.get('mismatches')} decisions differ from E0's")
    return {
        "a_live_simd_sight_columns": {"mismatches_by_column": parity, "states_compared": compared},
        "b_definition": definition,
        "c_carried_vs_decision_time": (f1s or {}).get("f8_carried_vs_decision_time"),
        "problems": problems,
        "pass": not problems,
    }


def run_f8(out: Path, root: Optional[Path] = None) -> int:
    """F8: the derived sight parity / definition verdict (reads F1s's and F4s's results)."""
    inputs = _inputs()
    if root is None:
        out_path = Path(out)
        root = out_path.parent.parent if out_path.name.startswith("recovery-") else out_path.parent
    root = Path(root)
    sources = {check: _latest_passed_result(root, check) for check in F8_SOURCES}
    _start(
        out,
        "f8",
        inputs,
        sources={
            k: None if v is None else {"path": v["_path"], "sha256": v["_sha256"]}
            for k, v in sources.items()
        },
    )
    verdict_row = f8_verdict(sources["f1s"], sources["f4s"])
    return _finish(
        out,
        "f8",
        verdict_row["pass"],
        horizon_switch=_switch(inputs),
        **verdict_row,
        rule="(a) F4s: the six inputs bit-identical live <-> SIMD on every recorded hero frame; "
        "(b) F1s: the package's six inputs == e0.s_features at every S hero decision (float64 "
        "exact); (c) the carried-vs-decision-time share is descriptive",
    )


# ----------------------------------------------------------------- verdict
def checks_for(arm: str = spec.ARM_S) -> tuple:
    """The checks an arm's training needs (both arms need every check)."""
    if arm not in spec.ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    return CHECKS


def next_run_mode(base: Path) -> str:
    """How a resumed stage runs one check, by the attempt rule (``common.next_attempt_dir``):
    ``skip`` (its latest attempt is ok), ``run`` (no attempt yet, or the latest was
    guard-stopped: a plain rerun) or ``recovery`` (the latest failed and the one mechanical
    recovery is unused: ``--recovery``). Raises :class:`common.AttemptRefused` otherwise (the
    recovery is used up = KILL, still running, or the attempt limit)."""
    summary = common.attempt_summary(Path(base), common.check_attempt_status)
    if summary["latest"] == "ok":
        return "skip"
    _out, kind = common.next_attempt_dir(Path(base), common.check_attempt_status, recovery=True)
    return "recovery" if kind == "recovery" else "run"


def verdict_snapshot(root: Path = spec.FIDELITY_ROOT, arm: str = spec.ARM_S) -> Dict[str, Any]:
    """Every check's attempts and latest result (read-only), and the fidelity verdict.

    ``stage0_fidelity`` is ``PASS`` iff every check's latest attempt passed, ``KILL`` if a
    check failed twice for non-guard reasons (the one mechanical recovery used up), else
    ``NOT_PASSED``. Each row carries what its intent recorded (commit, both step-0 hashes, the
    horizon switch record, the exclusion hash, the ratification, exploration filter and roster
    mode) so a consumer can match its inputs.
    """
    checks: Dict[str, Any] = {}
    projection: Dict[str, Any] = {}
    for check in checks_for(arm):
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
                if check == "hazard":
                    row["wall_projection"] = result.get("wall_projection")
                    row["exploration_by_actor"] = result.get("exploration_by_actor")
                    row["by_mix"] = result.get("by_mix")
                    # One projection (measured on S, the slower arm) bounds both arms.
                    for each in spec.ARMS:
                        projection[each] = result.get("wall_projection")
            if intent_path.is_file():
                intent = common.read_json(intent_path)
                row["intent"] = {
                    "commit": (intent.get("git") or {}).get("commit"),
                    "step0_sha256": (intent.get("step0") or {}).get("sha256"),
                    "step0_s_sha256": (intent.get("step0_s") or {}).get("sha256"),
                    "horizon_switch_sha256": (intent.get("horizon_switch") or {}).get("sha256"),
                    "training_exclusions_sha256": (intent.get("training_exclusions") or {}).get(
                        "sha256"
                    ),
                    "ratification": intent.get("ratification"),
                    "exploration_filter": intent.get("exploration_filter"),
                    "roster_mode": intent.get("roster_mode"),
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
        "arm": arm,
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
    arm: str = spec.ARM_S,
    step0_s: Optional[Mapping[str, Any]] = None,
    switch_doc: Optional[Mapping[str, Any]] = None,
) -> List[str]:
    """Mismatches between the passed checks' recorded inputs and a run's inputs.

    A check's PASS counts only for the code that is about to train (or that is analysed): its
    intent must record the ratified commit and the ratification file itself, the horizon switch
    record (equal to ``switch_doc`` and to the ratified one), C's step 0 (every check) and S's
    step 0 (required to match for :data:`S_CHECKS`), the training exclusion file, and (for the
    checks that build the world) the ratified exploration filter and the mixed-roster mode. There
    is no commit-equivalence exception.
    """
    problems = []
    step0_sha = step0["checkpoint"]["sha256"]
    exclusions_sha = namespace_report["training_exclusions"]["sha256"]
    ratified_commit = ratification.get("commit")
    ratified_sha = ratification.get("sha256")
    ratified_switch = (ratification.get("horizon_switch") or {}).get("sha256")
    switch_sha = None if switch_doc is None else switch_doc.get("sha256")
    if switch_sha is None or switch_sha != ratified_switch:
        problems.append("the horizon switch record is not the ratified one")
    if snapshot.get("arm", spec.ARM_S) != arm:
        problems.append(f"the fidelity snapshot was read for arm {snapshot.get('arm')!r}")
    missing = [c for c in checks_for(arm) if c not in snapshot["checks"]]
    if missing:
        problems.append(f"checks missing from the snapshot: {missing}")
    for check, row in snapshot["checks"].items():
        intent = row.get("intent")
        if row.get("status") != "ok":
            continue
        if intent is None:
            problems.append(f"{check}: no intent")
            continue
        if not ratified_commit or intent.get("commit") != ratified_commit:
            problems.append(
                f"{check}: ran at commit {intent.get('commit')!r}, not the ratified "
                f"{ratified_commit!r} (rerun it on this commit)"
            )
        recorded = (intent.get("ratification") or {}).get("sha256")
        if not ratified_sha or recorded != ratified_sha:
            problems.append(f"{check}: ran under another ratification file")
        if switch_sha is None or intent.get("horizon_switch_sha256") != switch_sha:
            problems.append(f"{check}: ran under another horizon switch record")
        if intent.get("step0_sha256") != step0_sha:
            problems.append(f"{check}: ran on another C step-0 checkpoint")
        if check in S_CHECKS and (
            step0_s is None or intent.get("step0_s_sha256") != step0_s["checkpoint"]["sha256"]
        ):
            problems.append(f"{check}: ran on another S step-0 checkpoint")
        if intent.get("training_exclusions_sha256") != exclusions_sha:
            problems.append(f"{check}: ran with another training exclusion file")
        if check in FILTER_CHECKS and intent.get("exploration_filter") != ratification.get(
            "exploration_filter"
        ):
            problems.append(
                f"{check}: exploration filter {intent.get('exploration_filter')!r} is not the "
                f"ratified {ratification.get('exploration_filter')!r}"
            )
        if check in ROSTER_CHECKS and intent.get("roster_mode") != spec.ROSTER_MODE:
            problems.append(
                f"{check}: roster mode {intent.get('roster_mode')!r} is not {spec.ROSTER_MODE!r}"
            )
    return problems


def verdict(root: Path = spec.FIDELITY_ROOT, arm: str = spec.ARM_S) -> int:
    snapshot = verdict_snapshot(root, arm)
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


def _runners(
    hazard_frames: int = spec.HAZARD_FRAMES, root: Path = spec.FIDELITY_ROOT
) -> Dict[str, Callable[[Path], int]]:
    return {
        "f1s": run_f1s,
        "f2": run_f2,
        "f3": run_f3,
        "f3s": lambda out: run_f3(out, arm=spec.ARM_S),
        "f4": run_f4,
        "f4s": lambda out: run_f4(out, arm=spec.ARM_S),
        "f5": run_f5,
        "f6": run_f6,
        "f7": run_f7,
        "f8": lambda out: run_f8(out, root),
        "hazard": lambda out: run_hazard(out, hazard_frames),
    }


RUN_ALL_ORDER = ("f2", "f3", "f3s", "f4", "f4s", "f5", "f6", "f7", "f1s", "f8", "hazard")


def _refusals() -> tuple:
    from research.frp_v5s2_20261009.ratify import RatificationError
    from research.frp_v5s2_20261009.step0 import Step0Error
    from research.frp_v5s2_20261009.switch import SwitchError

    return (RatificationError, SwitchError, Step0Error)


def run_all_checks(root: Path = spec.FIDELITY_ROOT, poll_seconds: float = 60.0) -> int:
    """Every check in :data:`RUN_ALL_ORDER`, one at a time (skip ok ones; rerun guard-stopped
    ones; stop at the first failure, which needs a human look and ``--recovery``). Before each
    start it waits for the AC / lid / thermal guard and, on a slot timeout (other agents hold the
    shared slots), waits and retries. Returns the verdict's exit code."""
    import time

    if sorted(RUN_ALL_ORDER) != sorted(CHECKS):
        raise RuntimeError("RUN_ALL_ORDER does not cover CHECKS")
    runners = _runners(root=root)
    for check in RUN_ALL_ORDER:
        base = Path(root) / check
        while True:
            try:
                mode = next_run_mode(base)
            except common.AttemptRefused as exc:
                return common.die(f"[frp-v5s2 fidelity] {check}: {exc}", 1)
            if mode == "skip":
                break
            if mode == "recovery":
                return common.die(
                    f"[frp-v5s2 fidelity] {check} failed: inspect it, then rerun it alone with "
                    "--recovery (one mechanical recovery)",
                    1,
                )
            out, _kind = common.next_attempt_dir(base, common.check_attempt_status, False)
            common.wait_for_guard(poll_seconds)
            try:
                runners[check](out)
            except TimeoutError as exc:  # shared slots busy (another agent): wait, retry
                if out.exists():
                    raise
                print(f"[frp-v5s2 fidelity] {check}: waiting for slots ({exc})", flush=True)
                time.sleep(poll_seconds)
                continue
            except RuntimeError as exc:
                if str(exc).startswith("refusing to start:") and not out.exists():
                    print(f"[frp-v5s2 fidelity] {check}: {exc}; waiting", flush=True)
                    continue
                raise
            status = common.check_attempt_status(out)
            if status == "ok":
                break
            if status == "guard_stopped":
                continue
            return common.die(f"[frp-v5s2 fidelity] {check}: {status} ({out})", 1)
    return verdict(root)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("check", choices=(*ALL_CHECKS, "verdict", "all"))
    parser.add_argument(
        "--arm", choices=spec.ARMS, default=spec.ARM_S, help="verdict: the arm's checks"
    )
    parser.add_argument("--root", type=Path, default=spec.FIDELITY_ROOT)
    parser.add_argument(
        "--recovery",
        action="store_true",
        help="the one mechanical recovery after a non-guard failure (next recovery-N)",
    )
    parser.add_argument("--hazard-frames", type=int, default=spec.HAZARD_FRAMES)
    args = parser.parse_args(argv)
    if args.check == "verdict":
        return verdict(args.root, args.arm)
    refusals = _refusals()
    if args.check == "all":
        try:
            return run_all_checks(args.root)
        except refusals as exc:
            return common.die(f"refusing: {exc}")
    try:
        out, _kind = common.next_attempt_dir(
            args.root / args.check, common.check_attempt_status, args.recovery
        )
    except common.AttemptRefused as exc:
        return common.die(f"refusing: {exc}")
    try:
        return _runners(args.hazard_frames, args.root)[args.check](out)
    except refusals as exc:  # raised by _inputs() before anything is created
        return common.die(f"refusing: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
