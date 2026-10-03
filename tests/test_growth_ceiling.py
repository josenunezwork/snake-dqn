"""research/growth_ceiling_20261003/growth.py: Tier-0 growth-ceiling diagnostic.

Every test runs with both episode runners (``run_simd_eval`` and ``rollout``) fatal
(autouse fixture). The arm policy is tested on constructed BatchSim worlds (single
``_apply_veto`` calls; no episode). One tiny-world integration test plays short episodes
and runs only with ``SNAKE_GROWTH_TINY_ROLLOUT=1``.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from research.growth_ceiling_20261003 import growth as g
from src.simd_env.vector61_policy import SafetyVetoSpec
from tests.test_simd_vector61_v7v8_veto import (
    INVALID_Q,
    _CountsRuntime,
    batch_worlds,
    left_body,
    live_counts,
    live_roster,
    masked_row,
    pocket_world,
    simd_hook,
)

TINY = os.environ.get("SNAKE_GROWTH_TINY_ROLLOUT") == "1"
V8 = SafetyVetoSpec("v8", 8.0)


@pytest.fixture(autouse=True)
def runners_fatal(request, monkeypatch):
    if request.node.name.startswith("test_tiny_"):  # the opt-in episode test
        yield
        return
    from src.scripts import tournament_eval as te
    from src.simd_env import eval_engine as ee

    def boom(*_args, **_kwargs):
        raise AssertionError("an episode runner was called in a growth-ceiling unit test")

    monkeypatch.setattr(ee, "run_simd_eval", boom)
    monkeypatch.setattr(te, "rollout", boom)
    yield


@pytest.fixture
def v2_world(setup_config):
    from src.core.config_loader import load_and_initialize_config
    from tests.test_simd_vector61_v7v8_veto import DEPLOYMENT_YAML

    load_and_initialize_config(str(DEPLOYMENT_YAML))
    yield


def test_runners_are_fatal():
    from src.simd_env import eval_engine as ee

    with pytest.raises(AssertionError):
        ee.run_simd_eval()


# ---------------------------------------------------------------------------
# Path distances and the oracle
# ---------------------------------------------------------------------------
def grid(gw, gh, blocked=()):
    b = bytearray(gw * gh)
    for x, y in blocked:
        b[x * gh + y] = 1
    return b


def flat(cells, gh):
    return {x * gh + y for x, y in cells}


def test_food_path_distances_landing_bfs_blocked_and_budget():
    gw, gh = 10, 8
    # Head (4, 4) heading right (1); left = up, straight = right, right = down.
    food = flat([(5, 4), (4, 1)], gh)
    out = g.food_path_distances(grid(gw, gh), gw, gh, food, (4, 4), 1)
    assert out["dist"][1] == 1 and out["target"][1] == (5, 4)  # straight lands on food
    assert out["dist"][0] == 3  # up to (4, 3), then two more cells to either pellet
    # Block straight's landing: that direction is None/blocked.
    out = g.food_path_distances(grid(gw, gh, [(5, 4)]), gw, gh, flat([(4, 1)], gh), (4, 4), 1)
    assert out["dist"][1] is None and out["status"][1] == "blocked"
    assert out["dist"][0] == 3 and out["target"][0] == (4, 1)
    # Out of bounds landing.
    out = g.food_path_distances(grid(gw, gh), gw, gh, food, (9, 4), 1)
    assert out["status"][1] == "blocked"
    # Walled-off food is unreachable; a tiny budget reports "budget".
    wall = [(7, y) for y in range(gh)]
    out = g.food_path_distances(grid(gw, gh, wall), gw, gh, flat([(9, 0)], gh), (2, 4), 1)
    assert out["status"] == ["unreachable"] * 3 and out["dist"] == [None] * 3
    out = g.food_path_distances(grid(gw, gh), gw, gh, flat([(9, 0)], gh), (0, 7), 1, budget=3)
    assert "budget" in out["status"]


def test_greedy_chain_rates():
    gw, gh = 20, 5
    food = flat([(x, 2) for x in range(1, 11)], gh)
    out = g.greedy_chain(grid(gw, gh), gw, gh, food, (0, 2), pellets=10)
    assert out == {"eaten": 10, "cells": 10, "rate": 1.0}
    assert len(food) == 10  # the input set is not modified
    sparse = flat([(4, 2), (8, 2)], gh)
    out = g.greedy_chain(grid(gw, gh), gw, gh, sparse, (0, 2), pellets=5)
    assert out == {"eaten": 2, "cells": 8, "rate": 0.25}
    walled = g.greedy_chain(grid(gw, gh, [(2, y) for y in range(gh)]), gw, gh, sparse, (0, 2))
    assert walled == {"eaten": 0, "cells": 0, "rate": None}


# ---------------------------------------------------------------------------
# Arm transforms
# ---------------------------------------------------------------------------
def test_transform_h_is_identity_and_unknown_arm_raises():
    q = np.asarray([0.3, 0.9, -0.1, 0.5, 1.2, INVALID_Q], np.float32)
    m = np.asarray([1, 1, 1, 1, 1, 0], bool)
    out_q, out_m = g.transform_row("H", q, m, [1, 2, 3], 4)
    assert np.array_equal(out_q, q) and np.array_equal(out_m, m)
    with pytest.raises(ValueError):
        g.transform_row("X", q, m, [1, 2, 3], 4)


def test_transform_n_removes_boosts_unless_no_normal_is_legal():
    q = np.asarray([0.3, 0.9, -0.1, 0.5, 1.2, 0.0], np.float32)
    m = np.ones(6, bool)
    out_q, out_m = g.transform_row("N", q, m, [1, 2, 3], 4)
    assert list(out_m) == [True] * 3 + [False] * 3
    assert np.array_equal(out_q[:3], q[:3]) and (out_q[3:] == INVALID_Q).all()
    only_boost = np.asarray([0, 0, 0, 1, 1, 0], bool)
    q2 = np.where(only_boost, q, INVALID_Q).astype(np.float32)
    out_q, out_m = g.transform_row("N", q2, only_boost, [1, 2, 3], 4)
    assert np.array_equal(out_m, only_boost) and np.array_equal(out_q, q2)


def test_transform_g_is_food_greedy_with_straight_left_right_ties():
    m = np.ones(6, bool)
    q = np.asarray([5, -5, 0, 9, 9, 9], np.float32)  # Q is ignored
    out_q, out_m = g.transform_row("G", q, m, [4, 2, 7], 3)
    assert int(np.argmax(out_q)) == 1 and not out_m[3:].any()
    out_q, _ = g.transform_row("G", q, m, [3, 3, 3], 3)
    assert int(np.argmax(out_q)) == 1  # straight wins a tie
    out_q, _ = g.transform_row("G", q, m, [3, 9, 3], 3)
    assert int(np.argmax(out_q)) == 0  # left beats right
    # An unknown direction ranks last but does not flatten the known ones (no FAR).
    out_q, _ = g.transform_row("T", np.asarray([0, 1, 0, 0, 0, 0], np.float32), m, [None, 2, 3], 1)
    assert out_q[0] > -10 and int(np.argmax(out_q)) == 1 and out_q[0] < out_q[2]
    out_q, _ = g.transform_row("G", q, m, [None, None, None], 3)
    assert int(np.argmax(out_q)) == 1 and (out_q[:3] > INVALID_Q).all()
    m2 = np.asarray([1, 0, 1, 0, 0, 0], bool)
    out_q, _ = g.transform_row("G", np.where(m2, q, INVALID_Q), m2, [9, 1, 9], 0)
    assert out_q[1] == INVALID_Q and int(np.argmax(out_q)) == 0


def test_transform_t_food_first_in_mode_q_breaks_ties_other_mode_below():
    m = np.ones(6, bool)
    q = np.asarray([0.0, 1.0, 0.5, 2.0, 0.1, 0.2], np.float32)
    # Network base is 3 (boost-left): boost mode decides; food beats Q there.
    out_q, out_m = g.transform_row("T", q, m, [5, 5, 2], 3)
    assert np.array_equal(out_m, m)
    assert int(np.argmax(out_q)) == 5  # boost-right is nearest food
    assert out_q[3:].min() > out_q[:3].max()  # the other (normal) mode stays below
    assert np.argsort(-out_q[:3]).tolist()[0] == 2  # its own order: food first there too
    # Equal distances: Q decides (boost-left has the best Q).
    out_q, _ = g.transform_row("T", q, m, [4, 4, 4], 3)
    assert int(np.argmax(out_q)) == 3
    # Normal base: normal mode on top; nearest normal food wins over higher Q.
    out_q, _ = g.transform_row("T", q, m, [2, 3, 3], 1)
    assert int(np.argmax(out_q)) == 0 and out_q[:3].min() > out_q[3:].max()
    # Illegal entries stay invalid.
    m2 = np.asarray([0, 1, 1, 0, 0, 0], bool)
    out_q, _ = g.transform_row("T", np.where(m2, q, INVALID_Q), m2, [1, 9, 9], 1)
    assert out_q[0] == INVALID_Q and int(np.argmax(out_q)) == 1


# ---------------------------------------------------------------------------
# The arm policy on constructed worlds
# ---------------------------------------------------------------------------
def growth_policy(arm, recorder, board=(100, 80)):
    cls = g.growth_policy_class(arm, recorder)
    policy = cls.__new__(cls)
    policy.runtime = _CountsRuntime(board)
    policy._configure_veto((0,), "v8", 8.0, None)
    return policy


def with_food(sim, env, cells, corpse=()):
    sim.food_cells[env] = list(cells)
    sim.food_set[env] = set(cells)
    sim.corpse_cells[env] = set(corpse)
    return sim


def one_call(policy, world, q, mask, food, board=(100, 80)):
    sim = with_food(batch_worlds([world], board), 0, food)
    roster = live_roster(world, board)
    policy.runtime.counts = np.array([live_counts(roster[0], roster)], dtype=np.int64)
    masked, m, base = masked_row(q, mask)
    out = policy._apply_veto(
        sim,
        np.array([[0, 0]], np.int64),
        torch.tensor([masked], dtype=torch.float32),
        np.array([m]),
        np.array([base], np.int64),
    )
    return sim, int(out[0]), base


def open_world(length=30):
    return [
        {"cells": left_body((50, 40), length), "direction": (1, 0)},
        {"cells": [(x, 70) for x in range(80, 95)], "direction": (1, 0)},
    ]


@pytest.mark.parametrize(
    "q", [[0.1, 0.9, 0.2, 0.3, 0.4, 0.5], [0.9, 0.1, 0.2, 0.3, 1.4, 0.5], [0, 0, 0, 0, 0, 0]]
)
def test_arm_h_is_bit_identical_to_the_released_v8_path(v2_world, q):
    for world in (open_world(), pocket_world(120)):
        rec = g.GrowthRecorder(1, 10)
        mine = growth_policy("H", rec)
        plain = simd_hook(V8)
        _sim, a, base = one_call(mine, world, q, [True] * 6, [(52, 45)])
        _sim2, b, _ = one_call(plain, world, q, [True] * 6, [(52, 45)])
        assert a == b
        assert mine.veto_record(0) == plain.veto_record(0)
        diag_a, diag_b = mine.veto_diagnostics(0), plain.veto_diagnostics(0)
        strip = lambda d: json.loads(  # noqa: E731
            json.dumps(g.deterministic_view(d), sort_keys=True)
        )
        assert strip(diag_a) == strip(diag_b)
        decision = rec.pending[0]
        assert decision["base"] == decision["net_action"] == base
        assert not decision["transformed"] and decision["final"] == a


def test_arm_g_steers_to_food_in_the_open(v2_world):
    rec = g.GrowthRecorder(1, 10)
    policy = growth_policy("G", rec)
    # Heading right at (50, 40); food below (down = right turn).
    _sim, final, _base = one_call(policy, open_world(), [0, 9, 0, 0, 0, 0], [True] * 6, [(50, 43)])
    assert final == 2
    d = rec.pending[0]
    assert d["base"] == 2 and d["net_action"] == 1 and d["transformed"]
    assert d["min_d"] == 3 and d["final_d"] == 3 and d["food_optimal"]
    assert d["target"] == (50, 43) and not d["final_boost"]


def test_no_reachable_food_is_not_counted_food_optimal(v2_world):
    rec = g.GrowthRecorder(1, 10)
    policy = growth_policy("T", rec)
    one_call(policy, open_world(), [0, 1, 0, 0, 0, 0], [True] * 6, [])
    d = rec.pending[0]
    assert d["min_d"] == g.FAR and not d["food_optimal"] and not d["partial_unknown"]
    assert d["base"] == 1  # all distances equal: Q decides


def test_v8_still_vetoes_a_greedy_move_into_a_small_pocket(v2_world):
    rec = g.GrowthRecorder(1, 10)
    policy = growth_policy("G", rec)
    # Food inside the 91-cell pocket (left = up); a 120-long hero needs 120 cells.
    _sim, final, _ = one_call(policy, pocket_world(120), [0] * 6, [True] * 6, [(50, 37)])
    d = rec.pending[0]
    assert d["base"] == 0  # greedy wants the pocket
    assert final != 0 and d["changed"]  # v8 refuses it
    assert final < 3  # boosts were removed for G
    assert policy.veto_record(0)["counters"]["vetoes_applied"] == 1


def test_arm_t_keeps_the_network_speed_mode(v2_world):
    rec = g.GrowthRecorder(1, 10)
    policy = growth_policy("T", rec)
    q = [0, 0.2, 0, 0, 0.9, 0]  # network: boost straight
    _sim, final, base = one_call(policy, open_world(), q, [True] * 6, [(50, 45)])
    d = rec.pending[0]
    assert base == 4 and d["base"] == 5  # boost-right is nearest food in the boost mode
    assert final >= 3


def test_oracle_sample_on_the_sampling_frame(v2_world):
    rec = g.GrowthRecorder(1, 10)
    policy = growth_policy("H", rec)
    sim = with_food(batch_worlds([open_world()]), 0, [(51, 40), (52, 40), (60, 40)])
    sim.frame[0] = g.ORACLE_EVERY * 3
    roster = live_roster(open_world(), (100, 80))
    policy.runtime.counts = np.array([live_counts(roster[0], roster)], dtype=np.int64)
    masked, m, base = masked_row([0, 1, 0, 0, 0, 0], [True] * 6)
    policy._apply_veto(
        sim, np.array([[0, 0]]), torch.tensor([masked]), np.array([m]), np.array([base])
    )
    sample = rec.oracle[0][0]
    assert sample["frame"] == g.ORACLE_EVERY * 3 and sample["length"] == 30
    assert sample["static"] == {"eaten": 3, "cells": 10, "rate": 0.3}
    assert sample["free"]["rate"] == 0.3


def test_capture_patches_and_restores_and_is_not_reentrant():
    from src.simd_env import eval_engine as ee
    from src.simd_env.vector61_policy import Vector61SimdPolicy

    rec = g.GrowthRecorder(1, 10)
    with g.growth_capture("T", rec) as cls:
        assert ee.Vector61SimdPolicy is cls and issubclass(cls, Vector61SimdPolicy)
        with pytest.raises(RuntimeError):
            with g.growth_capture("H", rec):
                pass
    assert ee.Vector61SimdPolicy is Vector61SimdPolicy
    with pytest.raises(ValueError):
        g.growth_policy_class("Z", rec)


# ---------------------------------------------------------------------------
# Frame observer: attribution and consistency
# ---------------------------------------------------------------------------
class FakeSim:
    """The attributes the observer reads after a step."""

    def __init__(self, heads, food, ate, boosted=None, direction=None, corpse=()):
        self.S = len(heads)
        self._heads = np.asarray([heads], np.int64)
        self.food_set = [set(food)]
        self._last_food_ate = np.asarray([ate], bool)
        self._boosted_this_step = np.asarray([boosted or [False] * self.S], bool)
        self.direction = np.asarray([direction or [1] * self.S], np.int64)
        self.corpse_cells = [set(corpse)]

    def heads(self):
        return self._heads


def payload(t, alive=True, valid=True, food=(), head=(10, 10), ate=False, boosted=False):
    pre = {
        "alive": [alive],
        "heads": [list(head)],
        "logical_mass": [20],
        "food_cells": (tuple(food),),
    }
    post = {
        "alive": [alive],
        "transition_valid": [valid],
        "logical_mass": [21 if ate else 20],
        "boosted": [boosted],
        "food_ate": [ate],
    }
    return {"frame": t, "pre": pre, "post": post}


def decision(target=None, corpse=frozenset()):
    return {
        "min_d": 2,
        "final_d": 2,
        "food_optimal": True,
        "partial_unknown": False,
        "changed": False,
        "transformed": False,
        "final_boost": False,
        "target": target,
        "corpse": corpse,
    }


def test_observer_attributes_vanished_pellets_and_lost_targets():
    rec = g.GrowthRecorder(1, 3)
    # Hero boosts right from (10,10) to (12,10) eating (11,10); opponent 1 eats (10,12);
    # (9,10) vanished and was corpse-class (evicted); (10,8) vanished, not corpse.
    food = [(11, 10), (10, 12), (9, 10), (10, 8), (30, 30)]
    sim = FakeSim(
        heads=[(12, 10), (10, 12)],
        food=[(30, 30)],
        ate=[True, True],
        boosted=[True, False],
        direction=[1, 2],
    )
    rec.sim = sim
    rec.pending[0] = decision(target=(10, 12), corpse=frozenset({(9, 10)}))
    rec.observe_frame(payload(0, food=food, ate=True, boosted=True))
    a = rec.arrays
    assert a["near_hero"][0, 0] == 1 and a["near_opponent"][0, 0] == 1
    assert a["near_other"][0, 0] == 1 and a["near_unexplained"][0, 0] == 1
    assert a["target_opponent"][0, 0] and not a["target_other"][0, 0]
    assert a["nearest"][0, 0] == 1 and a["ate"][0, 0] and a["boosted"][0, 0]


def test_observer_refuses_a_missing_or_extra_decision_and_out_of_order_frames():
    rec = g.GrowthRecorder(1, 3)
    rec.sim = FakeSim(heads=[(10, 10), (0, 0)], food=[], ate=[False, False])
    with pytest.raises(RuntimeError):
        rec.observe_frame(payload(0))  # acted without a decision
    rec = g.GrowthRecorder(1, 3)
    rec.sim = FakeSim(heads=[(10, 10), (0, 0)], food=[], ate=[False, False])
    rec.pending[0] = decision()
    with pytest.raises(RuntimeError):
        rec.observe_frame(payload(0, alive=False))  # a decision for a dead hero
    rec = g.GrowthRecorder(1, 3)
    with pytest.raises(RuntimeError):
        rec.observe_frame(payload(1, alive=False))


def test_record_decision_refuses_two_per_frame_and_a_second_sim():
    rec = g.GrowthRecorder(1, 3)
    sim = object()
    rec.record_decision(sim, 0, decision())
    with pytest.raises(RuntimeError):
        rec.record_decision(sim, 0, decision())
    with pytest.raises(RuntimeError):
        rec.record_decision(object(), 0, decision())


def test_step_cells_adds_the_boost_midpoint():
    sim = FakeSim(
        heads=[(12, 10), (5, 5)], food=[], ate=[0, 0], boosted=[True, False], direction=[1, 0]
    )
    assert g.step_cells(sim, 0, 0) == {(12, 10), (11, 10)}
    assert g.step_cells(sim, 0, 1) == {(5, 5)}


# ---------------------------------------------------------------------------
# Episode metrics and the summary
# ---------------------------------------------------------------------------
def synthetic_arrays(horizon=20, die_at=None, boost=(), ate=(), mass0=48):
    a = {k: np.zeros(horizon, dtype=t) for k, t in g._FRAME_FIELDS.items()}
    a["nearest"][:] = 3
    a["min_d"][:] = 3
    a["final_d"][:] = 3
    mass = mass0
    for t in range(horizon):
        alive = die_at is None or t < die_at
        a["alive_pre"][t] = die_at is None or t <= die_at
        a["acted"][t] = a["alive_pre"][t]
        a["alive_post"][t] = alive
        a["mass_pre"][t] = mass
        if a["acted"][t]:
            if t in ate:
                mass += 1
                a["ate"][t] = True
            if t in boost:
                a["boosted"][t] = True
                mass -= 1 if t % 2 else 0
            a["food_optimal"][t] = True
        a["mass_post"][t] = mass
    return a


def test_episode_metrics_buckets_phases_bouts_and_mass(monkeypatch):
    monkeypatch.setattr(g, "CHECKPOINT_FRAMES", (10, 20))
    monkeypatch.setattr(g, "PHASES", ((0, 10), (10, 20)))
    monkeypatch.setattr(g, "MASS_EVERY", 10)
    a = synthetic_arrays(20, boost=(3, 4, 5, 14), ate=(1, 2, 7, 15), mass0=49)
    m = g.episode_metrics(a, [], 20)
    assert m["food_eaten"] == 4 and m["acting_frames"] == 20 and not m["died"]
    # Pre-move masses at the meals: 49 (t1), 50 (t2), 49 (t7), 50 (t15).
    assert m["by_length"]["0-50"]["food"] == 2 and m["by_length"]["50-100"]["food"] == 2
    assert m["by_length"]["0-50"]["frames"] + m["by_length"]["50-100"]["frames"] == 20
    assert m["by_phase"]["0-10"]["food"] == 3 and m["by_phase"]["10-20"]["food"] == 1
    # Bouts: frames 3-5 (food at 7, within WASTE_AFTER) and 14 (food at 15).
    assert m["boost"]["bouts"] == 2 and m["boost"]["wasted_bouts"] == 0
    assert m["boost"]["burn"] == 2 and m["mass_burned"] == 2
    assert m["mass_at"] == {"10": int(a["mass_post"][9]), "20": int(a["mass_post"][19])}
    assert len(m["mass_every"]) == 2
    # A boost burn and a pellet on the same frame: mass unchanged, burn still 1.
    a = synthetic_arrays(20, boost=(3,), ate=(3,))
    m = g.episode_metrics(a, [], 20)
    assert int(a["mass_post"][3]) == int(a["mass_pre"][3])
    assert m["mass_burned"] == 1 and m["boost"]["burn"] == 1 and m["burn_anomalies"] == 0
    a = synthetic_arrays(30, die_at=12, boost=(0,), ate=())
    m = g.episode_metrics(a, [], 30)
    assert m["died"] and m["death_frame_index"] == 12 and m["acting_frames"] == 13
    assert m["boost"]["wasted_bouts"] == 1 and m["mass_integral"] == pytest.approx(
        float((a["mass_post"] * a["alive_post"]).sum()) / 30
    )


def test_length_bucket_edges():
    assert g.length_bucket(0) == "0-50" and g.length_bucket(49) == "0-50"
    assert g.length_bucket(50) == "50-100" and g.length_bucket(799) == "400-800"
    assert g.length_bucket(800) == "800+" and g.BUCKETS[-1] == "800+"


def fake_entry(arm, mix, seed, food, mass, died=False):
    a = synthetic_arrays(5000, ate=tuple(range(0, 5000, max(1, 5000 // food))), mass0=mass)
    m = g.episode_metrics(
        a,
        [
            {
                "frame": 0,
                "length": mass,
                "static": {"rate": 0.3, "eaten": 3, "cells": 10},
                "free": {"rate": 0.4, "eaten": 4, "cells": 10},
            }
        ],
        5000,
    )
    m["died"] = died
    m["kills"] = 1.0
    return {
        "arm": arm,
        "mix": mix,
        "world_seed": seed,
        "death_cause": "self" if died else None,
        "metrics": m,
    }


def test_summary_paired_deltas_headline_and_oracle_ratio():
    entries = []
    for seed in (1, 2, 3):
        for mix in ("frozen", "scripted"):
            entries.append(fake_entry("H", mix, seed, 500, 100))
            entries.append(fake_entry("G", mix, seed, 1000, 100, died=seed == 3))
    s = g.summarize(entries, boost_cost_frames=10)
    head = s["headline"]
    assert head["H"]["food_per_1000_acting"] == pytest.approx(100.0)
    assert head["G"]["intake_vs_H"] == pytest.approx(2.0)
    died = s["paired_vs_H"]["G"]["died"]["pooled"]
    # Pooled pairs are clustered by world seed (mixes share seeds): seeds 1, 2, 3.
    assert died["n"] == 3 and died["mean"] == pytest.approx(1 / 3)
    food = s["paired_vs_H"]["G"]["food_per_1000_acting"]["frozen"]
    assert food["mean"] == pytest.approx(100.0) and food["ci95"] == [100.0, 100.0]
    bucket = s["by_arm"]["H"]["pooled"]["by_length"]["100-200"]
    assert bucket["oracle_static_rate"] == pytest.approx(0.3)
    assert bucket["intake_over_oracle_static"] == pytest.approx(bucket["intake_per_frame"] / 0.3)
    assert s["by_arm"]["G"]["frozen"]["outcomes"] == {"self": 1, "survived": 2}
    assert s["boost_break_even"]["pellets_per_cell_needed"] == pytest.approx(0.1)


def test_paired_delta_is_deterministic():
    a = g.paired_delta([1.0, 2.0, 3.0, 10.0])
    assert a == g.paired_delta([1.0, 2.0, 3.0, 10.0])
    assert a["ci95"][0] <= a["mean"] <= a["ci95"][1]
    assert g.paired_delta([]) is None


# ---------------------------------------------------------------------------
# Job file, seeds and the CLI (no episodes)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def job():
    return g.build_job("a" * 40)


def test_job_shape_paired_design_and_fanout_keys(job):
    assert g.validate_job(job) == []
    design = g.job_design(job)
    assert design["arms"] == ["G", "H", "N", "T"] and design["mixes"] == list(sorted(g.MIXES))
    assert design["paired"] and len(design["seeds"]) == g.WORLDS_PER_MIX
    assert design["horizons"] == [5000]
    assert len(job["episodes"]) == len(g.ARMS) * len(g.MIXES) * g.WORLDS_PER_MIX
    ep = job["episodes"][0]
    assert set(ep) == g.EPISODE_KEYS
    assert (
        g.episode_key(ep)
        == f"growth-ceiling-v1__h5000__simd/{ep['arm']}-{ep['mix']}-"
        + str(ep["world_seed"])
        + ".json"
    )
    from research.apex_safety_20260926 import dev_screen as ds

    assert ds.CHAMPION[1] in job["checkpoints"]
    assert set(job["checkpoints"]) <= {sha for _, sha in ds.POOL}
    assert job["tier"] == "tier1" and job["schema"] == "runpod-fanout-job/v1"
    # Shards partition the job.
    parts = [g.shard_episodes(job, k, 3) for k in (1, 2, 3)]
    assert sum(len(p) for p in parts) == len(job["episodes"])
    keys = {g.episode_key(e) for p in parts for e in p}
    assert len(keys) == len(job["episodes"])


def test_validate_job_rejects_bad_shapes(job):
    bad = dict(job, purpose="strict gate run")
    assert any("forbidden" in e for e in g.validate_job(bad))
    bad = dict(job, episodes=job["episodes"] + [job["episodes"][0]])
    assert any("duplicate" in e for e in g.validate_job(bad))
    bad = dict(job, episodes=[dict(job["episodes"][0], arm="Q")])
    assert g.validate_job(bad)
    assert g.validate_job({"schema": 1})
    assert any("max_wall" in e for e in g.validate_job(dict(job, max_wall_minutes=2)))
    assert "job_id" in g.validate_job(dict(job, job_id="growth--x"))
    bad_roster = dict(job["episodes"][0], roster_member_sha256s=["x"] * 5)
    assert g.validate_job(dict(job, episodes=[bad_roster]))
    unpaired = dict(job, episodes=job["episodes"][:-1])
    assert not g.job_design(unpaired)["paired"]


def test_seeds_are_fresh_and_disjoint_from_every_earlier_bank():
    seeds = g.world_seeds(g.DOMAIN, g.WORLDS_PER_MIX)
    report = g.disjointness(seeds, g.DOMAIN)
    assert report["disjoint"], report["repo_overlaps"]
    assert "apex-veto-v8-census-v1" in report["repo_domains_checked"]
    assert g.SMOKE_DOMAIN in report["repo_domains_checked"]
    assert len(report["repo_domains_checked"]) > 20
    # The check is not vacuous: the census's own seeds are caught.
    from research.death_census_v8_20261003 import census

    clash = g.disjointness(census.world_seeds(census.DOMAIN, 3), g.DOMAIN)
    assert not clash["disjoint"]


def test_write_entry_is_create_only_and_verifies_duplicates(tmp_path):
    entry = {"a": 1, "wall_seconds": 3.0, "nested": {"x_seconds": 1, "y": 2}}
    assert g.write_entry(tmp_path, "grp/x.json", entry) == "written"
    same = dict(entry, wall_seconds=9.0, fanout={"provider": "pod"})
    assert g.write_entry(tmp_path, "grp/x.json", same) == "duplicate-verified"
    assert g.write_entry(tmp_path, "grp/x.json", dict(entry, a=2)) == "DIVERGENT"
    assert json.loads((tmp_path / "grp/x.json").read_text())["wall_seconds"] == 3.0


def run_args(tmp_path, *extra):
    job_path = tmp_path / "job.json"
    if not job_path.exists():
        job_path.write_text(json.dumps(g.build_job("a" * 40, worlds_per_mix=1)))
    return ["run", "--job", str(job_path), "--root", str(tmp_path / "root"), *extra]


def test_run_refusals(tmp_path, monkeypatch, capsys):
    from research.death_census_v8_20261003 import census

    monkeypatch.setenv("SNAKE_DQN_DEVICE", "cpu")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setenv("MKL_NUM_THREADS", "2")
    monkeypatch.setattr(census, "on_ac_power", lambda: True)
    monkeypatch.setattr(census, "lid_open", lambda: True)
    monkeypatch.setattr(g, "dirty_paths", lambda *_a: [])

    def refused(argv, needle):
        assert g.main(argv) == 2
        err = capsys.readouterr().err
        assert needle in err, err

    refused(run_args(tmp_path, "--shard", "4"), "--shard")
    refused(run_args(tmp_path, "--shard", "1", "--max-episodes", "1"), "smoke-only")
    short = tmp_path / "short.json"
    short.write_text(json.dumps(g.build_job("a" * 40, worlds_per_mix=1, horizon=1000)))
    refused(["run", "--job", str(short), "--shard", "1"], "H5000")
    # A real H5000 job from a commit that is not HEAD's tree is refused.
    job_path = tmp_path / "job5.json"
    job_path.write_text(json.dumps(g.build_job("a" * 40, worlds_per_mix=1)))
    refused(["run", "--job", str(job_path), "--shard", "1"], "commit")
    monkeypatch.setattr(g, "dirty_paths", lambda *_a: ["x.py"])
    refused(["run", "--job", str(job_path), "--shard", "1"], "dirty")
    monkeypatch.setattr(g, "dirty_paths", lambda *_a: [])
    monkeypatch.setattr(census, "on_ac_power", lambda: False)
    refused(run_args(tmp_path, "--shard", "1", "--smoke"), "AC Power")
    monkeypatch.setattr(census, "on_ac_power", lambda: True)
    monkeypatch.setattr(census, "lid_open", lambda: False)
    refused(run_args(tmp_path, "--shard", "1", "--smoke"), "lid")
    monkeypatch.setattr(census, "lid_open", lambda: True)
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    refused(run_args(tmp_path, "--shard", "1", "--smoke"), "environment")


def test_run_refuses_an_existing_shard_without_resume(tmp_path, monkeypatch, capsys):
    from research.death_census_v8_20261003 import census

    monkeypatch.setattr(census, "on_ac_power", lambda: True)
    monkeypatch.setattr(census, "lid_open", lambda: True)
    for k, v in g.REQUIRED_ENV.items():
        monkeypatch.setenv(k, v)
    (tmp_path / "root" / "shard-1").mkdir(parents=True)
    assert g.main(run_args(tmp_path, "--shard", "1", "--smoke")) == 2
    assert "--resume" in capsys.readouterr().err


def test_episode_refuses_a_wrong_thread_environment(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    argv = ["episode", "--spec", str(tmp_path / "s.json"), "--out-root", str(tmp_path)]
    argv += ["--ckpt-dir", str(tmp_path), "--provider", "x", "--job-id", "x", "--commit", "x"]
    assert g.main(argv) == 2
    assert "environment" in capsys.readouterr().err


def test_summarize_refuses_missing_and_mismatched_episodes(tmp_path, capsys):
    job = g.build_job("a" * 40, worlds_per_mix=1, mixes=("frozen",), arms=("H",))
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(job))
    assert g.main(["summarize", "--job", str(job_path), "--root", str(tmp_path)]) == 2
    assert "missing" in capsys.readouterr().err
    ep = job["episodes"][0]
    path = tmp_path / "episodes" / g.episode_key(ep)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"spec_sha256": "0" * 64}))
    assert g.main(["summarize", "--job", str(job_path), "--root", str(tmp_path)]) == 2
    assert "different spec" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Opt-in: tiny real episodes (SNAKE_GROWTH_TINY_ROLLOUT=1)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not TINY, reason="plays episodes; set SNAKE_GROWTH_TINY_ROLLOUT=1")
def test_tiny_episodes_h_identity_determinism_and_all_arms(setup_config):
    from research.apex_safety_20260926 import dev_screen as ds
    from src.simd_env.eval_engine import run_simd_eval

    ds._configure_torch()
    horizon = 200
    job = g.build_job(
        "a" * 40, worlds_per_mix=1, mixes=("frozen",), horizon=horizon, domain=g.SMOKE_DOMAIN
    )
    # The frozen roster includes the champion checkpoint as an opponent (patched class).
    assert ds.CHAMPION[1] in job["episodes"][0]["roster_member_sha256s"]
    lookup = ds.agent_lookup({sha: str(ds.DEFAULT_CHECKPOINT_DIR / n) for n, sha in ds.POOL})
    profile = g.load_profile(horizon)
    entries = {}
    for ep in job["episodes"]:
        entries[ep["arm"]] = g.play_episode(ep, lookup, profile)
        assert entries[ep["arm"]]["metrics"]["competition"]["near_unexplained"] == 0
    ep = job["episodes"][0]
    assert ep["arm"] == "H"
    again = g.play_episode(ep, lookup, profile)
    assert g.deterministic_view(again) == g.deterministic_view(entries["H"])
    seed = ep["world_seed"]
    roster = [lookup[s] for s in ep["roster_member_sha256s"]]
    plain = run_simd_eval(
        lookup[ds.CHAMPION[1]],
        roster,
        horizon,
        [seed],
        profile=profile,
        opponent_specs_by_world={seed: roster},
        mix_id=ep["mix"],
        vector61=True,
        hero_safety_veto="v8",
        vector61_forward="rowwise",
        hero_safety_veto_lambda=8.0,
    )[0]
    assert g.deterministic_view(json.loads(json.dumps(plain))) == g.deterministic_view(
        entries["H"]["record"]
    )
    assert entries["G"]["metrics"]["decisions"]["boost"] == 0
    assert entries["N"]["metrics"]["boost_frames"] == 0
    s = g.summarize(list(entries.values()))
    assert set(s["headline"]) == set(g.ARMS)
