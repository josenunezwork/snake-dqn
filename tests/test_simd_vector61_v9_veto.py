"""Parity: the opt-in v9 veto on the SIMD vector61 path vs the live hook.

The reference is the live :class:`src.evaluation.safety_veto_v9.OpponentForecastVeto`
applied to real live ``Snake`` objects on pixel coordinates; the candidate is
``Vector61SimdPolicy._apply_veto`` with ``veto_variant="v9"`` on a BatchSim holding the
same snakes on the cell lattice (the same harness as the v7/v8 parity tests). Every
comparison checks the returned action, the probe record and the deterministic part of
``diagnostics_record()``.

Constructed states only (no episode is played; the runners are fatal by default). The
whole-rollout parity (tiny world, real ``tournament_eval.rollout``) runs only with
``SNAKE_SIMD_ROLLOUT_PARITY=1``.
"""

from __future__ import annotations

import os
import random
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pytest
import torch

from src.simd_env.vector61_policy import (
    SafetyVetoSpec,
    live_veto_hook,
    resolve_safety_veto_spec,
    vector61_provenance,
)
from tests.test_simd_vector61_v7v8_veto import (
    DEPLOYMENT_YAML,
    INVALID_Q,
    SCENARIOS,
    _CountsRuntime,
    batch_worlds,
    deterministic,
    left_body,
    live_counts,
    live_roster,
    masked_row,
    pocket_fuzz_world,
    random_decision,
    random_world,
)


@pytest.fixture
def deployment(setup_config):
    """The gate's deployment config (mechanics v2), as the v7/v8 parity tests' fixture."""
    from src.core.config_loader import load_and_initialize_config
    from src.core.game_config import GameConfig

    load_and_initialize_config(str(DEPLOYMENT_YAML))
    assert GameConfig.MECHANICS_VERSION == 2 and GameConfig.ARENA_TYPE == "rectangular"
    yield
    random.seed()


SPECS = [
    SafetyVetoSpec("v9", 8.0, None, 0, "hard"),
    SafetyVetoSpec("v9", 8.0, 8.0, 2, "hard"),
    SafetyVetoSpec("v9", 8.0, 8.0, 4, "hard"),
    SafetyVetoSpec("v9", 8.0, None, 8, "hard"),
    SafetyVetoSpec("v9", 8.0, 8.0, 16, "hard"),
    SafetyVetoSpec("v9", 8.0, 8.0, 8, "soft"),
    SafetyVetoSpec("v9", 0.0, None, 4, "hard"),
    SafetyVetoSpec("v9", 16.0, 8.0, 4, "soft"),
]


def spec_id(spec: SafetyVetoSpec) -> str:
    ref = "" if spec.reference_lambda is None else f"-ref{spec.reference_lambda:g}"
    return f"l{spec.lam:g}-k{spec.forecast_frames}-{spec.hazard}{ref}"


rollouts_opt_in = os.environ.get("SNAKE_SIMD_ROLLOUT_PARITY") == "1"


@pytest.fixture(autouse=True)
def no_episodes(monkeypatch):
    """Every episode runner is fatal unless the opt-in rollout parity is requested."""
    if rollouts_opt_in:
        yield
        return
    from src.scripts import tournament_eval as te
    from src.simd_env import eval_engine as ee

    def boom(*_args, **_kwargs):
        raise AssertionError("an episode runner was called in a constructed-state test")

    monkeypatch.setattr(te, "rollout", boom)
    monkeypatch.setattr(ee, "run_simd_eval", boom)
    yield


def simd_hook(spec: SafetyVetoSpec, board=(100, 80)):
    """A bare v9 ``Vector61SimdPolicy`` (no checkpoint) on a stand-in runtime."""
    from src.simd_env.vector61_policy import Vector61SimdPolicy

    policy = Vector61SimdPolicy.__new__(Vector61SimdPolicy)
    policy.runtime = _CountsRuntime(board)
    policy._configure_veto(
        (0,), spec.variant, spec.lam, spec.reference_lambda, spec.forecast_frames, spec.hazard
    )
    return policy


def run_both(
    spec: SafetyVetoSpec,
    worlds: Sequence[Sequence[dict]],
    decisions: Sequence[Sequence[Tuple[Sequence[float], Sequence[bool]]]],
    board=(100, 80),
):
    """As the v7/v8 harness: one live hook per env vs one SIMD call per step (all envs)."""
    sim = batch_worlds(worlds, board)
    rosters = [live_roster(w, board) for w in worlds]
    hooks = [live_veto_hook(spec) for _ in worlds]
    policy = simd_hook(spec, board)
    counts = np.array([live_counts(r[0], r) for r in rosters], dtype=np.int64)
    rows = np.array([[e, 0] for e in range(len(worlds))], dtype=np.int64)
    actions: List[List[int]] = [[] for _ in worlds]
    for step in range(max(len(d) for d in decisions)):
        live_rows = [e for e in range(len(worlds)) if step < len(decisions[e])]
        masked_q = np.full((len(live_rows), 6), INVALID_Q, dtype=np.float32)
        masks = np.zeros((len(live_rows), 6), dtype=bool)
        bases = np.zeros(len(live_rows), dtype=np.int64)
        for i, e in enumerate(live_rows):
            q, m, b = masked_row(*decisions[e][step])
            live_action = hooks[e].apply(
                rosters[e][0], rosters[e], torch.tensor(q, dtype=torch.float32), torch.tensor(m), b
            )
            actions[e].append(int(live_action))
            masked_q[i], masks[i], bases[i] = q, m, b
        policy.runtime.counts = counts[live_rows]
        out = policy._apply_veto(sim, rows[live_rows], torch.from_numpy(masked_q), masks, bases)
        simd_actions = [int(a) for a in out]
        assert simd_actions == [actions[e][-1] for e in live_rows], (step, simd_actions)
    for e, hook in enumerate(hooks):
        assert policy.veto_record(e) == hook.record(), e
        assert deterministic(policy.veto_diagnostics(e)) == deterministic(
            hook.diagnostics_record()
        ), e
    return hooks, policy, actions


# ---------------------------------------------------------------------------
# Resolution, provenance and hook construction
# ---------------------------------------------------------------------------
def test_resolve_v9_requires_lambda_k_and_hazard():
    assert resolve_safety_veto_spec("v9", 8, 8, 4, "hard") == SafetyVetoSpec(
        "v9", 8.0, 8.0, 4, "hard"
    )
    assert resolve_safety_veto_spec("v9", 8, None, 0, "soft") == SafetyVetoSpec(
        "v9", 8.0, None, 0, "soft"
    )
    with pytest.raises(ValueError, match="requires a lambda"):
        resolve_safety_veto_spec("v9", None, None, 4, "hard")
    with pytest.raises(ValueError, match="requires forecast_frames and hazard"):
        resolve_safety_veto_spec("v9", 8.0)
    with pytest.raises(ValueError, match="requires forecast_frames and hazard"):
        resolve_safety_veto_spec("v9", 8.0, None, 4)
    for bad_k in (-1, 65, True, 2.5):
        with pytest.raises(ValueError):
            resolve_safety_veto_spec("v9", 8.0, None, bad_k, "hard")
    with pytest.raises(ValueError):
        resolve_safety_veto_spec("v9", 8.0, None, 4, "medium")
    for variant in ("v7", "v8", "v5", True):
        with pytest.raises(ValueError, match="forecast_frames/hazard apply only"):
            resolve_safety_veto_spec(variant, 8.0, None, 4, "hard")
    # The v7/v8 resolutions are unchanged.
    assert resolve_safety_veto_spec("v8", 8, 4) == SafetyVetoSpec("v8", 8.0, 4.0)
    assert SafetyVetoSpec("v8", 8.0, 4.0) == SafetyVetoSpec("v8", 8.0, 4.0, None, None)


def test_provenance_names_the_v9_method():
    from src.evaluation.safety_veto_v9 import method_for

    out = vector61_provenance("rowwise", "v9", 8.0, 8.0, 4, "hard")
    assert out["safety_veto_method"] == method_for(8.0, 4, "hard")
    assert out["safety_veto_reference_lambda"] == 8.0
    assert "safety_veto_reference_lambda" not in vector61_provenance(
        "rowwise", "v9", 8.0, None, 16, "soft"
    )


def test_live_hook_is_the_installer_object():
    from src.evaluation.safety_veto_v9 import OpponentForecastVeto

    hook = live_veto_hook(SafetyVetoSpec("v9", 8.0, 8.0, 4, "soft"))
    assert type(hook) is OpponentForecastVeto
    assert (hook.lam, hook.k, hook.hazard, hook.reference_lambda) == (8.0, 4, "soft", 8.0)
    assert hook.descriptor() == OpponentForecastVeto(8.0, 4, "soft").descriptor()


def test_policy_rejects_bad_v9_arguments_before_loading_a_checkpoint():
    from src.simd_env.vector61_policy import Vector61SimdPolicy

    with pytest.raises(ValueError, match="requires forecast_frames and hazard"):
        Vector61SimdPolicy("unused.pth", None, veto_slots=(0,), veto_variant="v9", veto_lambda=8)
    with pytest.raises(ValueError, match="forecast_frames/hazard apply only"):
        Vector61SimdPolicy(
            "unused.pth", None, veto_variant="v8", veto_lambda=8, veto_forecast_frames=4
        )


# ---------------------------------------------------------------------------
# Constructed scenarios and fuzz
# ---------------------------------------------------------------------------
def gap_world(opponent_length=3, hero_length=10, board=(40, 30)):
    """The live tests' gap world on the lattice (hero right at (16,15), wall x=17)."""
    w, h = board
    return [
        {"cells": [(16 - i, 15) for i in range(hero_length)], "direction": (1, 0)},
        {"cells": [(19 + i, 15) for i in range(opponent_length)], "direction": (-1, 0)},
        {"cells": [(17, y) for y in range(h) if y != 15], "direction": (0, -1)},
    ]


def corridor_world(length=60):
    """An opponent racing the hero toward a large region's only entrance.

    Hero at (50, 40) heading right; straight runs along a 1-wide corridor (walls y=39 and
    y=41 for x 51..58) into the open right side; an opponent head at (56, 36) heading down
    can reach the corridor through a hole in its upper wall at (55, 39).
    """
    walls = [(x, 39) for x in range(51, 59) if x != 55] + [(x, 41) for x in range(51, 59)]
    opponent = [(56, 36 - i) for i in range(4)]
    return [
        {"cells": left_body((50, 40), length), "direction": (1, 0)},
        {"cells": walls, "direction": (1, 0)},
        {"cells": opponent, "direction": (0, 1)},
    ]


V9_SCENARIOS = dict(SCENARIOS)
V9_SCENARIOS["gap-closing"] = (
    gap_world(),
    [([1.0, 5.0, 2.0, -1.0, -1.0, -1.0], [True, True, True, False, False, False])],
)
V9_SCENARIOS["corridor-race"] = (
    corridor_world(),
    [([0.2, 1.0, 0.1, 0.0, 0.9, 0.0], [True] * 6), ([0.2, 1.0, 0.1, 0, 0, 0], [True] * 6)],
)


@pytest.mark.parametrize("spec", SPECS, ids=spec_id)
@pytest.mark.parametrize("name", sorted(V9_SCENARIOS))
def test_scenario_decisions_records_and_diagnostics_match_live(deployment, name, spec):
    world, decisions = V9_SCENARIOS[name]
    board = (40, 30) if name == "gap-closing" else (100, 80)
    run_both(spec, [world], [decisions], board=board)


def test_gap_scenario_switches_on_simd_too(deployment):
    world, decisions = V9_SCENARIOS["gap-closing"]
    _hooks, _policy, actions = run_both(
        SafetyVetoSpec("v9", 8.0, 8.0, 4, "hard"), [world], [decisions], board=(40, 30)
    )
    assert actions == [[2]]
    _hooks, _policy, actions = run_both(
        SafetyVetoSpec("v9", 8.0, 8.0, 0, "hard"), [world], [decisions], board=(40, 30)
    )
    assert actions == [[1]]  # k = 0 is v8: straight into the gap


@pytest.mark.parametrize("spec", SPECS, ids=spec_id)
def test_fuzzed_worlds_match_live_decision_for_decision(deployment, spec):
    rng = random.Random(9000 + SPECS.index(spec))
    totals: Dict[str, int] = {}
    for _ in range(12):
        worlds = [random_world(rng) for _ in range(4)]
        decisions = [[random_decision(rng) for _ in range(rng.randint(1, 4))] for _ in worlds]
        hooks, _policy, _actions = run_both(spec, worlds, decisions, board=(30, 24))
        for hook in hooks:
            diag = hook.diagnostics_record()
            for key in (
                "decisions",
                "no_spacious",
                "rescue_switches",
                "spacious_tightened",
                "forecast_builds",
                "rerank_changes",
                "action_differs_from_reference",
            ):
                totals[key] = totals.get(key, 0) + int(diag[key])
    assert totals["decisions"] >= 100 and totals["no_spacious"] > 0, totals
    if spec.forecast_frames:
        assert totals["forecast_builds"] > 0, totals
        if spec.hazard == "hard":
            assert totals["spacious_tightened"] > 0 and totals["rescue_switches"] > 0, totals
        if spec.reference_lambda is not None:
            assert totals["action_differs_from_reference"] > 0, totals
    else:
        assert totals["forecast_builds"] == totals["rescue_switches"] == 0, totals


@pytest.mark.parametrize("spec", SPECS, ids=spec_id)
def test_pocket_fuzz_matches_live(deployment, spec):
    rng = random.Random(4077 + SPECS.index(spec))
    totals: Dict[str, int] = {}
    for _ in range(15):
        worlds = [pocket_fuzz_world(rng) for _ in range(4)]
        decisions = [[random_decision(rng) for _ in range(3)] for _ in worlds]
        hooks, _policy, _actions = run_both(spec, worlds, decisions, board=(40, 30))
        for hook in hooks:
            diag = hook.diagnostics_record()
            for key in ("rerank_changes", "head_risky_vetoes", "landing_tightened"):
                totals[key] = totals.get(key, 0) + int(diag[key])
    if spec.lam >= 4.0:
        assert totals["rerank_changes"] > 0, totals


def test_k0_simd_equals_live_v8_hook(deployment):
    """v9 at k = 0 on the SIMD path makes the live v8 hook's decisions."""
    rng = random.Random(5)
    v9 = SafetyVetoSpec("v9", 8.0, None, 0, "hard")
    v8 = SafetyVetoSpec("v8", 8.0)
    for _ in range(8):
        worlds = [random_world(rng) for _ in range(4)]
        decisions = [[random_decision(rng) for _ in range(3)] for _ in worlds]
        _h, _p, got = run_both(v9, worlds, decisions, board=(30, 24))
        rosters = [live_roster(w, (30, 24)) for w in worlds]
        for e, world_decisions in enumerate(decisions):
            hook = live_veto_hook(v8)
            expected = []
            for q, mask in world_decisions:
                masked, m, base = masked_row(q, mask)
                expected.append(
                    int(
                        hook.apply(
                            rosters[e][0], rosters[e], torch.tensor(masked), torch.tensor(m), base
                        )
                    )
                )
            assert got[e] == expected


# ---------------------------------------------------------------------------
# Whole rollouts (plays episodes: opt-in only, SNAKE_SIMD_ROLLOUT_PARITY=1)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not rollouts_opt_in, reason="plays episodes; SNAKE_SIMD_ROLLOUT_PARITY=1")
@pytest.mark.parametrize(
    "spec",
    [SafetyVetoSpec("v9", 8.0, 8.0, 4, "hard"), SafetyVetoSpec("v9", 8.0, None, 8, "soft")],
    ids=spec_id,
)
def test_tiny_world_rollouts_match_live(spec, monkeypatch, setup_config, tmp_path):
    """Real ``tournament_eval.rollout`` + the live installer vs ``run_simd_eval``."""
    from research.apex_safety_20260926 import dev_screen
    from src.core.config_loader import load_and_initialize_config
    from src.evaluation.safety_veto_v9 import install_opponent_forecast_veto
    from src.model.apex_network import ApexNetwork
    from src.simd_env import eval_engine as ee
    from src.simd_env.vector61_policy import Vector61SimdPolicy
    from tests.test_simd_vector61_policy import (
        SIMD_ONLY_KEYS,
        TINY_YAML,
        _compare,
        _profile,
        _run_live,
        _tiny_rosters,
    )

    cfg = tmp_path / "tiny_v61.yaml"
    cfg.write_text(TINY_YAML)
    load_and_initialize_config(str(cfg))

    def make(name: str, seed: int):
        torch.manual_seed(seed)
        net = ApexNetwork(input_size=61, hidden_size=32, output_size=6)
        with torch.no_grad():
            for param in net.parameters():
                param.mul_(3.0)
        path = tmp_path / f"{name}.pth"
        torch.save({"dqn_state_dict": net.state_dict(), "input_size": 61, "hidden_size": 32}, path)
        return ("checkpoint", str(path))

    def install(snake: Any):
        return install_opponent_forecast_veto(
            snake,
            spec.lam,
            spec.forecast_frames,
            spec.hazard,
            reference_lambda=spec.reference_lambda,
        )

    seeds = (3, 4, 5, 6)
    frames = 300
    hero, rosters = _tiny_rosters(make, seeds)
    with dev_screen.hero_veto_installer(install) as installed:
        live_records, live_actions, _states, trimmed = _run_live(
            monkeypatch, hero, rosters, frames, seeds, "tiny-v61", True
        )
    assert trimmed == 0 and len(installed) == len(seeds)
    simd_actions: Dict[tuple, int] = {}
    original = Vector61SimdPolicy.actions

    def recording(self, masks, sim, slots):
        out = original(self, masks, sim, slots)
        for (env, slot), action in zip(slots, out):
            simd_actions[(int(seeds[int(env)]), int(sim.frame[int(env)]), int(slot))] = int(action)
        return out

    monkeypatch.setattr(Vector61SimdPolicy, "actions", recording)
    simd_records = ee.run_simd_eval(
        hero,
        rosters[seeds[0]],
        frames,
        list(seeds),
        profile=_profile(frames),
        opponent_specs_by_world=rosters,
        mix_id="tiny-v61",
        vector61=True,
        hero_safety_veto="v9",
        hero_safety_veto_lambda=spec.lam,
        hero_safety_veto_reference_lambda=spec.reference_lambda,
        hero_safety_veto_forecast_frames=spec.forecast_frames,
        hero_safety_veto_hazard=spec.hazard,
    )
    report = _compare(live_actions, simd_actions)
    assert report["first_divergence"] is None, report
    for live, simd, veto in zip(live_records, simd_records, installed):
        assert deterministic(simd["veto_diagnostics"]) == deterministic(veto.diagnostics_record())
        view = {k: v for k, v in simd.items() if k not in SIMD_ONLY_KEYS | {"veto_diagnostics"}}
        assert view == live
