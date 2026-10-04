"""research/oracle_rescue_20261004: Stage 0 oracle-rescue ceiling probe (Tier-0 diagnostic).

Every test that reaches the probe's ``main`` makes the episode runners fatal
(``run_simd_eval``, ``rollout`` and the probe's own ``replay``/``fork``/``drive``). The
override hook is tested on constructed BatchSim worlds (one ``_apply_veto`` call each; no
episode). One tiny-world integration test plays episodes and runs only with
``SNAKE_ORACLE_TINY_ROLLOUT=1``.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from research.death_census_v8_20261003 import census
from research.oracle_rescue_20261004 import analysis as an
from research.oracle_rescue_20261004 import engine, features, probe
from tests.test_simd_vector61_v7v8_veto import (
    ALL,
    SafetyVetoSpec,
    batch_worlds,
    boxed_world,
    head_on_world,
    live_counts,
    live_roster,
    masked_row,
    pocket_world,
    simd_hook,
)

NS = census.REASONS.index("no_spacious")
KEPT = census.REASONS.index("kept")


@pytest.fixture
def runners_fatal(monkeypatch):
    from src.scripts import tournament_eval as te
    from src.simd_env import eval_engine as ee

    def boom(*_args, **_kwargs):
        raise AssertionError("an episode runner was called in an oracle-rescue unit test")

    from research.apex_safety_20260926 import dev_screen as ds

    monkeypatch.setattr(ee, "run_simd_eval", boom)
    monkeypatch.setattr(te, "rollout", boom)
    monkeypatch.setattr(ds, "acquire_cpu_slots", boom)
    monkeypatch.setattr(engine, "replay", boom)
    monkeypatch.setattr(engine, "fork", boom)
    monkeypatch.setattr(engine, "drive", boom)


@pytest.fixture
def v2_world(setup_config):
    from src.core.config_loader import load_and_initialize_config
    from tests.test_simd_vector61_v7v8_veto import DEPLOYMENT_YAML

    load_and_initialize_config(str(DEPLOYMENT_YAML))
    yield


def test_runners_fatal_fixture(runners_fatal):
    from src.simd_env import eval_engine as ee

    for fn in (ee.run_simd_eval, engine.replay, engine.fork, engine.drive):
        with pytest.raises(AssertionError):
            fn()


# ---------------------------------------------------------------------------
# Points, streaks, outcomes
# ---------------------------------------------------------------------------
def test_branch_points_labels_and_skips():
    pts = an.branch_points(100, 109)
    frames = [p["frame"] for p in pts]
    assert frames == sorted(frames)
    labels = {p["label"]: p["frame"] for p in pts}
    assert labels["delta_64"] == 36 and labels["delta_4"] == 96 and "delta_128" not in labels
    assert labels["delta_0"] == 100 and labels["streak_+4"] == 104 and labels["streak_+8"] == 108
    assert "streak_+12" not in labels
    start = [p for p in pts if p["label"] == "delta_0"][0]
    assert start["kind"] == "streak" and start["delta"] == 0 and start["offset"] == 0
    assert [p["frame"] for p in an.branch_points(5, 5)] == [5]  # all pre-entry < 2: skipped
    with pytest.raises(ValueError):
        an.branch_points(10, 9)


def test_scopes():
    pts = {p["label"]: p for p in an.branch_points(200, 212)}
    assert an.in_scope(pts["delta_0"], "in_streak") and an.in_scope(pts["delta_0"], "delta_le_32")
    assert not an.in_scope(pts["streak_+4"], "delta_le_32")
    assert an.in_scope(pts["delta_32"], "delta_le_32") and not an.in_scope(
        pts["delta_64"], "delta_le_32"
    )
    assert an.in_scope(pts["delta_128"], "pre_entry") and not an.in_scope(
        pts["delta_128"], "in_streak"
    )
    assert all(an.in_scope(p, "all") for p in pts.values())
    assert an.in_scope(pts["delta_8"], "delta_8") and not an.in_scope(pts["delta_4"], "delta_8")
    with pytest.raises(ValueError):
        an.in_scope(pts["delta_8"], "bogus")


def test_streak_and_nonfatal_runs():
    frames = list(range(1, 13))
    reasons = [KEPT, NS, NS, KEPT, KEPT, NS, KEPT, KEPT, KEPT, NS, NS, NS]
    assert an.streak_start_from_reasons(frames, reasons, NS) == (10, 3, False)
    assert an.nonfatal_runs(frames, reasons, NS, died=True) == [(2, 3), (6, 6)]
    assert an.nonfatal_runs(frames, reasons, NS, died=False) == [(2, 3), (6, 6), (10, 12)]
    assert an.streak_start_from_reasons([4, 5], [NS, NS], NS) == (4, 2, True)
    with pytest.raises(ValueError):
        an.streak_start_from_reasons(frames, reasons[:-1] + [KEPT], NS)


def test_classify():
    # original death at d=100, window end 400
    assert an.classify(100, 100, 100, 400) == {"rescued": False, "avoid": False, "redeath": None}
    assert an.classify(250, 250, 100, 400) == {"rescued": False, "avoid": True, "redeath": True}
    assert an.classify(401, 401, 100, 400) == {"rescued": True, "avoid": True, "redeath": False}
    assert an.classify(None, 4999, 100, 400) == {"rescued": True, "avoid": True, "redeath": False}
    assert an.classify(None, 50, 100, 400)["avoid"] is None  # censored before d
    assert an.classify(None, 300, 100, 400)["rescued"] is False  # capped before the window end
    assert an.classify(None, 500, None, 500) == {"rescued": True, "avoid": None, "redeath": None}


def test_f3_index_is_deterministic():
    a = an.f3_index("fatal", "frozen", 123, 17)
    assert a == an.f3_index("fatal", "frozen", 123, 17) and 0 <= a < 17
    assert an.f3_index("fatal", "frozen", 123, 0) is None


# ---------------------------------------------------------------------------
# Selection rules and statistics (synthetic episodes)
# ---------------------------------------------------------------------------
def _branch(action, mi, rescued, avoid=True, redeath=False, delta=0.0, stop="death"):
    return {
        "action": action,
        "mi": mi,
        "rescued": rescued,
        "avoid": avoid,
        "redeath": redeath,
        "delta_mi": delta,
        "exact": True,
        "stop_reason": stop,
        "level": 1,
    }


def _point(label_point, q, branches, final=0, features_=None):
    mask = [True] * 6
    decision = {"q": q, "mask": mask, "final": final}
    if features_ is not None:
        decision["features"] = features_
    return {**label_point, "decision": decision, "branches": branches}


def _episode(mix="frozen", seed=1, original=10.0, recursion=None):
    pts = {p["label"]: p for p in an.branch_points(300, 304)}
    q = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    points = [
        _point(pts["delta_8"], q, [_branch(1, 30.0, True), _branch(2, 12.0, False)]),
        _point(
            pts["delta_0"],
            q,
            [_branch(1, 11.0, False, redeath=True), _branch(2, 50.0, True), _branch(3, 9.0, False)],
        ),
        _point(pts["streak_+4"], q, [_branch(1, 20.0, True), _branch(4, 25.0, True)]),
    ]
    ep = {"mix": mix, "world_seed": seed, "original_mi": original, "points": points}
    if recursion is not None:
        ep["recursion"] = recursion
    return ep


def test_best_and_hq_rules():
    ep = _episode()
    point, branch = an.best_branch(ep["points"], "all")
    assert (point["label"], branch["action"]) == ("delta_0", 2)
    point, branch = an.best_branch(ep["points"], "pre_entry")
    assert (point["label"], branch["action"]) == ("delta_8", 1)
    first = an.hq_survivor(ep["points"], "in_streak", "first")
    assert (first[0]["label"], first[1]["action"]) == ("delta_0", 2)
    last = an.hq_survivor(ep["points"], "in_streak", "last")
    assert (last[0]["label"], last[1]["action"]) == ("streak_+4", 1)  # higher Q than action 4
    gains = an.episode_gains(ep)
    assert gains["all"]["best_l1"] == 40.0 and gains["all"]["best_rec"] == 40.0
    assert gains["in_streak"]["hq_last"] == 10.0
    assert gains["delta_64"]["best_l1"] == 0.0  # no point at that label
    ep2 = _episode(recursion={s: {"gain": 77.0} for s in an.RECURSIVE_SCOPES})
    assert an.episode_gains(ep2)["in_streak"]["best_rec"] == 77.0


def test_redeath_branch_share_diagnostic():
    ep = _episode()
    # in-streak avoiders: delta_0 (3 branches, one re-death) and streak_+4 (2 branches)
    assert an.episode_redeath_branch_share(ep, "in_streak") == pytest.approx(1 / 5)
    none = _episode()
    for p in none["points"]:
        for b in p["branches"]:
            b["avoid"] = False
    assert an.episode_redeath_branch_share(none, "all") is None


def test_hero_redeath_uses_the_oracle_selected_rescue():
    ep = _episode()
    # in-streak best-by-mass = delta_0 action 2 (mi 50): avoids and survives the window
    assert an.hero_redeath(ep, "in_streak") is False
    ep["points"][1]["branches"][1]["redeath"] = True  # the selected rescue re-dies
    assert an.hero_redeath(ep, "in_streak") is True
    # many chaotic avoiders re-die, the selected one does not: hero level says False
    chaos = _episode()
    for p in chaos["points"]:
        for b in p["branches"]:
            b["redeath"] = True
    chaos["points"][1]["branches"][1]["redeath"] = False
    assert an.hero_redeath(chaos, "in_streak") is False
    assert an.episode_redeath_branch_share(chaos, "in_streak") == pytest.approx(4 / 5)
    # no gain over the original: the oracle does not intervene -> not a rescued hero
    assert an.hero_redeath(_episode(original=60.0), "in_streak") is None
    # the best branch does not avoid the original death -> not a rescued hero
    dead = _episode()
    dead["points"][1]["branches"][1]["avoid"] = False
    assert an.hero_redeath(dead, "in_streak") is None


def _far_episode(near_best, far_best, original=10.0):
    """Points at Delta 128, 32, 16, 8, 4, 0 with one alternative each (mi = original + g)."""
    pts = {p["label"]: p for p in an.branch_points(400, 400)}
    q = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    points = [_point(pts["delta_128"], q, [_branch(1, original + far_best, far_best > 0)])]
    for label, gain in zip(an.NEAR_LABELS, near_best):
        points.append(
            _point(pts[label], q, [_branch(1, original + gain, gain > 0, avoid=gain > 0)])
        )
    return {"mix": "frozen", "world_seed": 1, "original_mi": original, "points": points}


def test_near_far_contrast():
    ep = _far_episode([10.0, 20.0, 0.0, -5.0, 25.0], far_best=4.0)
    # best gains floored at 0: near mean (10 + 20 + 0 + 0 + 25) / 5 = 11, far 4
    assert an.near_far_contrast(ep) == pytest.approx(7.0)
    assert an.label_best_gain(ep, "delta_4") == 0.0
    assert an.label_best_gain(ep, "delta_64") is None
    no_far = _episode()  # its streak starts at 300: no Delta=128 point in the synthetic grid
    no_far["points"] = [p for p in no_far["points"] if p["label"] != "delta_128"]
    assert an.near_far_contrast(no_far) is None


def test_expected_best_of_k_is_exact():
    assert an.expected_best_of_k([0.0, 10.0, 20.0], 1) == pytest.approx(10.0)
    assert an.expected_best_of_k([20.0, 0.0, 10.0], 2) == pytest.approx((10 + 20 + 20) / 3)
    assert an.expected_best_of_k([0.0, 10.0, 20.0], 3) == pytest.approx(20.0)
    assert an.expected_best_of_k([5.0], 4) == 5.0 and an.expected_best_of_k([], 2) == 0.0
    assert an.expected_best_of_k([1.0, 2.0], 0) == 0.0
    import itertools

    vals = [0.0, 0.0, 3.0, 7.5, 11.0]
    for k in range(1, 6):
        subsets = list(itertools.combinations(vals, k))
        brute = sum(max(s) for s in subsets) / len(subsets)
        assert an.expected_best_of_k(vals, k) == pytest.approx(brute)


def test_matched_k_contrast_draws_the_same_number_at_every_point():
    pts = {p["label"]: p for p in an.branch_points(400, 404)}
    q = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    base = 10.0
    # far point: 3 alternatives, one rescues (+30); near points: one alternative each
    far = _point(
        pts["delta_128"],
        q,
        [_branch(1, base, False), _branch(2, base - 1, False), _branch(3, base + 30, True)],
    )
    near = [_point(pts[label], q, [_branch(1, base + 6.0, True)]) for label in an.NEAR_LABELS]
    streak = _point(pts["streak_+4"], q, [_branch(1, base, False), _branch(2, base + 12, True)])
    ep = {"mix": "frozen", "world_seed": 1, "original_mi": base, "points": [far] + near + [streak]}
    # A1 (unmatched): near best 6 vs far best-of-3 30
    assert an.near_far_contrast_unmatched(ep) == pytest.approx(6.0 - 30.0)
    # A2 (matched, k = 1): near 6 vs far expected single draw 30/3 = 10
    detail = an.near_far_detail(ep)
    assert detail["k"] == 1 and detail["alternatives"]["delta_128"] == 3
    assert an.near_far_contrast(ep) == pytest.approx(6.0 - 10.0)
    # Gamma_in: in-streak points delta_0 (one alternative, +6) and streak_+4 (+0, +12);
    # k = 1: mean(6, 6) - 10
    din = an.in_streak_far_detail(ep)
    assert din["k"] == 1 and set(din["alternatives"]) == {"delta_0", "streak_+4", "delta_128"}
    assert an.in_streak_far_contrast(ep) == pytest.approx(6.0 - 10.0)
    # with k = 2 everywhere the far point's expected best of 2 is (0 + 30 + 30) / 3 = 20
    for point in near + [streak]:
        point["branches"].append(_branch(5, base, False))
    assert an.near_far_detail(ep)["k"] == 2
    assert an.near_far_contrast(ep) == pytest.approx(6.0 - 20.0)
    # streak_+4 now has (0, 12, 0): expected best of 2 = (0 + 12 + 12) / 3 = 8
    assert an.in_streak_far_contrast(ep) == pytest.approx((6.0 + 8.0) / 2 - 20.0)
    # a compared point without alternatives scores 0 and does not set k to 0
    near[0]["branches"] = []
    assert an.near_far_detail(ep)["k"] == 2
    no_far = {**ep, "points": near}
    assert an.near_far_contrast(no_far) is None and an.in_streak_far_contrast(no_far) is None


def _in_streak_episode(start_gains, other_gains, n_points, far_gains, base=10.0):
    """Delta = 128 far point plus ``n_points`` in-streak points (offsets 0, 4, ...)."""
    pts = {p["label"]: p for p in an.branch_points(400, 400 + 4 * (n_points - 1))}
    q = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]

    def alts(gains):
        return [_branch(a + 1, base + g, g > 0) for a, g in enumerate(gains)]

    points = [_point(pts["delta_128"], q, alts(far_gains))]
    for j in range(n_points):
        label = "delta_0" if j == 0 else f"streak_+{4 * j}"
        points.append(_point(pts[label], q, alts(start_gains if j == 0 else other_gains)))
    return {"mix": "frozen", "world_seed": 1, "original_mi": base, "points": points}


def test_gamma_in_uses_the_first_three_in_streak_points():
    """The A2 code review's dilution example: 7 in-streak points, only the streak start
    rescues (1 of 2 alternatives, +200); the far point's 5 alternatives include one +100
    (expected best of 2 = 40). The start beats the far point by 160."""
    ep = _in_streak_episode([200.0, 0.0], [0.0, 0.0], 7, [100.0, 0.0, 0.0, 0.0, 0.0])
    assert an.GAMMA_IN_OFFSETS == (0, 4, 8)
    full = an.in_streak_far_detail_all_points(ep)
    assert full["k"] == 2 and full["value"] == pytest.approx(200.0 / 7 - 40.0)  # -11.43
    early = an.in_streak_far_detail(ep)
    assert set(early["alternatives"]) == {"delta_0", "streak_+4", "streak_+8", "delta_128"}
    assert early["value"] == pytest.approx(200.0 / 3 - 40.0) and early["value"] > 0  # +26.67
    assert an.in_streak_far_contrast(ep) == pytest.approx(early["value"])
    assert an.in_streak_far_detail_start(ep)["value"] == pytest.approx(160.0)
    # a streak with fewer than three points uses what it has
    short = _in_streak_episode([200.0, 0.0], [0.0, 0.0], 2, [100.0, 0.0, 0.0, 0.0, 0.0])
    assert an.in_streak_far_contrast(short) == pytest.approx(100.0 - 40.0)
    # dilution within the first three remains possible (reported via the annotations)
    tight = _in_streak_episode([200.0, 0.0], [0.0, 0.0], 3, [200.0, 0.0, 0.0, 0.0, 0.0])
    assert an.in_streak_far_contrast(tight) == pytest.approx(200.0 / 3 - 80.0)
    assert an.in_streak_far_detail_start(tight)["value"] == pytest.approx(120.0)
    # the summary carries the binding early-subset Gamma_in and both annotations
    keys = [(m, 1) for m in MIXES3]
    ep["recursion"] = {s: {"gain": 200.0} for s in an.RECURSIVE_SCOPES}
    out = an.summarize([ep], [], keys, fidelity_ok=True, provenance_ok=True, missing_episodes=0)
    assert out["near_far_gradient_in_streak"]["mean"] == pytest.approx(200.0 / 3 - 40.0)
    assert out["near_far_gradient_in_streak"]["in_streak_offsets"] == [0, 4, 8]
    notes = out["decision"]["annotations"]
    assert notes["near_far_gradient_in_streak_all_points"]["mean"] == pytest.approx(
        200.0 / 7 - 40.0
    )
    assert notes["near_far_gradient_in_streak_start_only"]["mean"] == pytest.approx(160.0)


def test_cluster_bootstrap_divides_by_the_episodes_drawn():
    # seed 1 carries one episode (10), seed 2 carries three (0): mean 10 / 4
    keys = [("frozen", 1), ("frozen", 2), ("mixed", 2), ("scripted", 2)]
    vals = {("frozen", 1): 10.0}
    a2 = an.cluster_bootstrap_mean(vals, keys, b=4000, seed=3)
    a1 = an.cluster_bootstrap_mean(vals, keys, b=4000, seed=3, resampled_sizes=False)
    assert a2["mean"] == a1["mean"] == pytest.approx(2.5)
    # a draw of seed 1 twice is the mean of the two episodes it drew (10), not 20 / 4
    assert a2["upper95"] == pytest.approx(10.0) and a1["upper95"] == pytest.approx(5.0)
    # equal cluster sizes (the pooled G): A1 and A2 bounds coincide
    eq = [(m, s) for s in (1, 2, 3) for m in MIXES3]
    v = {("frozen", 1): 9.0, ("mixed", 3): 3.0}
    x, y = an.cluster_bootstrap_mean(v, eq), an.cluster_bootstrap_mean(v, eq, resampled_sizes=False)
    assert (x["lower95"], x["upper95"]) == pytest.approx((y["lower95"], y["upper95"]))


def test_recursion_depth_gains():
    ep = _episode(
        recursion={
            s: {"gain": 30.0, "gain_by_depth": {"1": 5.0, "2": 12.0, "3": 30.0, "4": 30.0}}
            for s in an.RECURSIVE_SCOPES
        }
    )
    row = an.episode_gains(ep)["in_streak"]
    assert (row["best_rec_d1"], row["best_rec_d3"], row["best_rec_d4"]) == (5.0, 30.0, 30.0)
    plain = an.episode_gains(_episode())["delta_8"]  # not a recursive scope
    assert plain["best_rec_d2"] == plain["best_l1"] == plain["best_rec"]
    assert plain["hq_first_floored"] == max(0.0, plain["hq_first"])


def test_cluster_bootstrap_and_mde():
    keys = [(m, s) for s in (1, 2, 3, 4) for m in ("frozen", "mixed", "scripted")]
    vals = {("frozen", 1): 12.0, ("mixed", 3): 24.0}
    out = an.cluster_bootstrap_mean(vals, keys, b=500, seed=7)
    assert out["mean"] == pytest.approx(36.0 / 12)
    assert out["lower95"] <= out["mean"] <= out["upper95"]
    assert out == an.cluster_bootstrap_mean(vals, keys, b=500, seed=7)
    assert out["nonzero"] == 2 and out["upper95_seed_t"] > out["mean"]
    assert out["upper95_bca"] is None or out["upper95_bca"] >= out["lower95"]
    assert an.c_final(249) == pytest.approx(2.1734446, abs=1e-6)
    assert an.mde(130.0, boundary=2.1734446) == pytest.approx(
        (2.1734446 + 0.841621) * 130 / math.sqrt(249)
    )
    assert an.t_quantile(0.975, 59) == pytest.approx(2.000995, abs=1e-4)
    assert an.t_quantile(0.975, 10) == pytest.approx(2.228139, abs=2e-3)


def test_mde_gate_includes_the_strict_noise_floor():
    c = 2.1734446
    k = (c + 0.841621) / math.sqrt(249)
    assert an.mde_gate(0.0, "mixed", c) == pytest.approx(k * 124.1)
    assert an.mde_gate(90.0, "frozen", c) == pytest.approx(k * math.hypot(90.0, 136.4))
    assert an.mde_gate(0.0, "unknown-mix", c) == pytest.approx(k * 165.0)  # largest SD
    vals = [0.0] * 50 + [200.0] * 10
    ci = an.gain_mde_ratio_ci(vals, "scripted", c, b=500)
    expected = np.mean(vals) / (k * math.hypot(np.std(vals, ddof=1), 165.0))
    assert ci["ratio"] == pytest.approx(expected)
    assert ci["lower95"] <= ci["ratio"] <= ci["upper95"]


def test_feature_auc_and_rules():
    pts = {p["label"]: p for p in an.branch_points(300, 300)}
    feats = {name: [0, 0, 0, 0, 0, 0] for name in an.FEATURE_NAMES}
    feats["v7_area"] = [1, 9, 2, 0, 0, 0]  # perfect: rescued action 1 highest
    feats["door_slack"] = [5, 5, 5, 5, 5, 5]  # all ties
    feats["q_rank"] = [1, 2, 3, 4, 5, 6]
    q = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    point = _point(
        pts["delta_0"], q, [_branch(1, 30.0, True), _branch(2, 1.0, False)], features_=feats
    )
    ep = {"mix": "frozen", "world_seed": 1, "original_mi": 0.0, "points": [point]}
    auc = an.feature_auc([ep], "in_streak", "v7_area")
    assert auc["auc"] == 1.0 and auc["pairs"] == 2 and auc["top1_rescuing_rate"] == 1.0
    assert auc["top1_chance"] == pytest.approx(1 / 3)
    assert an.feature_auc([ep], "in_streak", "door_slack")["auc"] == 0.5
    assert an.feature_auc([ep], "in_streak", "q")["auc"] == 0.5  # final (q 6) > 1 > 2
    assert an.rule_action(point, "hq_alternative") == 1
    assert an.rule_action(point, "feature:v7_area") == 1
    assert an.rule_action(point, "feature:door_slack") is None  # ties -> highest Q = final
    gains = an.one_shot_gains([ep], 180)
    assert gains["hq_alternative"]["pooled_gain"] == pytest.approx(30.0 / 180)
    assert an.q_rank_of_rescuers([ep], "all") == {"2": 1}


def test_placebo_harm():
    pts = {p["label"]: p for p in an.branch_points(300, 300)}
    feats = {name: [0, 0, 0, 0, 0, 0] for name in an.FEATURE_NAMES}
    point = _point(
        pts["delta_0"],
        [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        [_branch(1, 0.0, False, delta=-4.0), _branch(2, 0.0, True, delta=0.5)],
        features_=feats,
    )
    harm = an.placebo_harm([{"points": [point]}], 180)
    assert harm["random_alternative_by_label"]["delta_0"]["death_in_window_rate"] == 0.5
    hq = harm["by_rule"]["hq_alternative"]
    assert hq["fired"] == 1 and hq["fired_death_in_window_rate"] == 1.0
    assert hq["one_shot_at_run_start_pooled_per_episode"] == pytest.approx(-4.0 / 180)
    assert harm["by_rule"]["feature:v7_area"]["fired"] == 0


MIXES3 = ("frozen", "mixed", "scripted")


def _decide(**overrides):
    base = dict(
        fidelity_ok=True,
        provenance_ok=True,
        missing_episodes=0,
        incomplete_episodes=0,
        capped_share=0.0,
        g_in_streak=5.0,
        g_in_streak_by_mix={m: 5.0 for m in MIXES3},
        mde_gate_by_mix={m: 30.0 for m in MIXES3},
        g_delta_le_32=15.0,
        upper_in_streak=12.0,
        upper_delta_le_32=30.0,
        gradient_lower95=1.0,
        r300=0.3,
        ratio_upper95_by_mix={m: 2.5 for m in MIXES3},
        gradient_in_lower95=1.0,
        gradient_in_upper95=5.0,
    )
    base.update(overrides)
    return an.decide(**base)["outcome"]


def test_decision_rule_order():
    go_a = dict(
        g_in_streak=70.0,
        g_in_streak_by_mix={"frozen": 60.0, "mixed": 61.0, "scripted": 10.0},
        mde_gate_by_mix={m: 30.0 for m in MIXES3},
        upper_in_streak=90.0,
    )
    assert _decide() == "RERUN"
    assert _decide(fidelity_ok=False, g_in_streak=99.0) == "INVALID"
    assert _decide(provenance_ok=False) == "INVALID"
    assert _decide(missing_episodes=1) == "INCOMPLETE"
    assert _decide(incomplete_episodes=1) == "INCOMPLETE"
    assert _decide(capped_share=0.011) == "INCOMPLETE"
    assert _decide(capped_share=0.01) == "RERUN"
    assert _decide(**go_a) == "GO-A"  # two of three mixes clear 2 x MDE_gate
    other_two = {**go_a, "g_in_streak_by_mix": {"frozen": 60.0, "mixed": 59.9, "scripted": 99.0}}
    assert _decide(**other_two) == "GO-A"
    two_short = {**go_a, "g_in_streak_by_mix": {"frozen": 60.0, "mixed": 59.9, "scripted": 1.0}}
    assert _decide(**two_short) == "RERUN"
    assert _decide(**{**go_a, "g_in_streak": 19.9}) == "RERUN"  # pooled +20 still required
    assert _decide(**{**go_a, "r300": 0.5}) == "STOP"  # hero re-death overrides the gains
    assert _decide(**{**go_a, "r300": None}) == "RERUN"
    assert _decide(g_delta_le_32=50.0, upper_delta_le_32=80.0, r300=0.9) == "GO-B"
    assert _decide(g_delta_le_32=50.0, upper_delta_le_32=80.0, gradient_lower95=0.0) == "RERUN"
    assert _decide(g_delta_le_32=50.0, upper_delta_le_32=80.0, gradient_lower95=None) == "RERUN"
    assert (
        _decide(g_delta_le_32=50.0, upper_delta_le_32=80.0, gradient_lower95=-3.0, r300=0.6)
        == "STOP"
    )
    assert _decide(upper_in_streak=9.9, upper_delta_le_32=24.9) == "STOP"
    assert _decide(upper_in_streak=9.9, upper_delta_le_32=25.0) == "RERUN"
    assert _decide(r300=0.5) == "STOP"
    assert _decide(r300=None) == "RERUN"
    checks = an.decide(
        **{
            **dict(
                fidelity_ok=True,
                provenance_ok=True,
                missing_episodes=0,
                incomplete_episodes=0,
                capped_share=0.0,
                g_delta_le_32=0.0,
                upper_delta_le_32=0.0,
                gradient_lower95=None,
                r300=0.1,
                ratio_upper95_by_mix={m: 3.0 for m in MIXES3},
                gradient_in_lower95=2.0,
                gradient_in_upper95=9.0,
            ),
            **go_a,
        }
    )
    assert checks["go_a_mixes_passing"] == ["frozen", "mixed"]
    assert checks["outcome"] == "GO-A" and checks["stop_clauses_holding"] == []


def test_a2_go_a_chaos_guard_and_stop_clauses():
    go_a = dict(
        g_in_streak=70.0,
        g_in_streak_by_mix={"frozen": 60.0, "mixed": 61.0, "scripted": 10.0},
        mde_gate_by_mix={m: 30.0 for m in MIXES3},
        upper_in_streak=90.0,
    )
    assert _decide(**go_a) == "GO-A"
    # (A2) the in-streak chaos guard is a binding GO-A co-condition
    assert _decide(**go_a, gradient_in_lower95=0.0) == "RERUN"  # CI contains 0: uncertain
    assert _decide(**go_a, gradient_in_lower95=None, gradient_in_upper95=None) == "RERUN"
    assert _decide(**go_a, gradient_in_lower95=-4.0, gradient_in_upper95=0.0) == "STOP"  # 5d
    assert _decide(**go_a, gradient_in_lower95=-4.0, gradient_in_upper95=0.1) == "RERUN"
    # (5c) the ratio CI's upper end is below 2 in at least 2 of 3 mixes
    two_low = {"frozen": 1.9, "mixed": 1.99, "scripted": 9.0}
    assert _decide(ratio_upper95_by_mix=two_low) == "STOP"
    one_low = {"frozen": 1.9, "mixed": 2.0, "scripted": 9.0}
    assert _decide(ratio_upper95_by_mix=one_low) == "RERUN"  # mixed straddles 2
    assert _decide(ratio_upper95_by_mix={"frozen": 1.0, "mixed": None, "scripted": None}) == (
        "RERUN"
    )
    # GO-B comes first (5c also states "GO-B does not hold")
    go_b = dict(g_delta_le_32=55.0, upper_delta_le_32=90.0, gradient_lower95=2.0)
    assert _decide(ratio_upper95_by_mix=two_low, **go_b) == "GO-B"
    out = an.decide(
        fidelity_ok=True,
        provenance_ok=True,
        missing_episodes=0,
        incomplete_episodes=0,
        capped_share=0.0,
        g_in_streak=5.0,
        g_in_streak_by_mix={m: 5.0 for m in MIXES3},
        mde_gate_by_mix={m: 30.0 for m in MIXES3},
        upper_in_streak=12.0,
        r300=0.3,
        ratio_upper95_by_mix=two_low,
        gradient_in_lower95=1.0,
        gradient_in_upper95=5.0,
        **go_b,
    )
    assert out["outcome"] == "GO-B" and not out["checks"]["stop_undetectable"]
    assert out["stop_undetectable_mixes"] == ["frozen", "mixed"]
    # a GO-B gain without its chaos guard falls to 5c
    assert _decide(ratio_upper95_by_mix=two_low, **{**go_b, "gradient_lower95": 0.0}) == "STOP"


def test_a2_5d_needs_go_b_closed():
    go_a = dict(
        g_in_streak=70.0,
        g_in_streak_by_mix={"frozen": 60.0, "mixed": 61.0, "scripted": 10.0},
        mde_gate_by_mix={m: 30.0 for m in MIXES3},
        upper_in_streak=90.0,
        gradient_in_lower95=-4.0,
        gradient_in_upper95=-0.5,  # Gamma_in's whole CI <= 0
    )
    # GO-B's gain fails: closed -> 5d STOP
    assert _decide(**go_a, g_delta_le_32=49.9, gradient_lower95=0.0) == "STOP"
    # GO-B's gain holds and its guard is uncertain: open -> RERUN at stage 1
    open_b = dict(g_delta_le_32=60.0, upper_delta_le_32=90.0, gradient_lower95=-1.0)
    assert _decide(**go_a, **open_b, gradient_upper95=3.0) == "RERUN"
    assert _decide(**go_a, **open_b, gradient_upper95=None) == "RERUN"  # unknown: not closed
    # GO-B's guard CI wholly <= 0: closed -> 5d STOP
    assert _decide(**go_a, **open_b, gradient_upper95=0.0) == "STOP"
    out = an.decide(**{**_decide_inputs(), **go_a, **open_b, "gradient_upper95": 3.0})
    assert not out["checks"]["go_b_closed"] and not out["checks"]["stop_chaos"]
    # stage 2 resolves it: GO-B on its pooled point estimate, else STOP
    assert _decide(**go_a, **open_b, gradient_upper95=3.0, gradient_point=1.0, stage=2) == "GO-B"
    assert _decide(**go_a, **open_b, gradient_upper95=3.0, gradient_point=0.0, stage=2) == "STOP"


def _decide_inputs():
    return dict(
        fidelity_ok=True,
        provenance_ok=True,
        missing_episodes=0,
        incomplete_episodes=0,
        capped_share=0.0,
        g_in_streak=5.0,
        g_in_streak_by_mix={m: 5.0 for m in MIXES3},
        mde_gate_by_mix={m: 30.0 for m in MIXES3},
        g_delta_le_32=15.0,
        upper_in_streak=12.0,
        upper_delta_le_32=30.0,
        gradient_lower95=1.0,
        r300=0.3,
        ratio_upper95_by_mix={m: 2.5 for m in MIXES3},
        gradient_in_lower95=1.0,
        gradient_in_upper95=5.0,
    )


def test_terminal_stage_2_resolves_every_rerun():
    """A2 revision: stage 2 (both namespaces pooled) is final; RERUN cannot occur twice."""
    go_a = dict(
        g_in_streak=70.0,
        g_in_streak_by_mix={"frozen": 60.0, "mixed": 61.0, "scripted": 10.0},
        mde_gate_by_mix={m: 30.0 for m in MIXES3},
        upper_in_streak=90.0,
    )
    # the mix count is unsettled: stage 1 RERUN, stage 2 STOP (GO-A's point clause fails)
    assert _decide() == "RERUN" and _decide(stage=2) == "STOP"
    # GO-A's chaos guard uncertain: GO-A on the pooled point estimate of Gamma_in
    assert _decide(**go_a, gradient_in_lower95=-1.0) == "RERUN"
    assert _decide(**go_a, gradient_in_lower95=-1.0, gradient_in_point=2.0, stage=2) == "GO-A"
    assert _decide(**go_a, gradient_in_lower95=-1.0, gradient_in_point=0.0, stage=2) == "STOP"
    assert _decide(**go_a, gradient_in_lower95=-1.0, gradient_in_point=None, stage=2) == "STOP"
    # undefined R300: never GO-A
    assert _decide(**go_a, r300=None, gradient_in_point=2.0, stage=2) == "STOP"
    out = an.decide(**{**_decide_inputs(), **go_a, "gradient_in_lower95": -1.0}, stage=2)
    assert out["stage"] == 2 and out["terminal_resolution"] == {"go_a": False, "go_b": False}
    assert an.decide(**_decide_inputs())["terminal_resolution"] is None
    # stage 2 changes nothing but outcome 6
    assert _decide(**go_a, stage=2) == "GO-A"
    assert _decide(missing_episodes=1, stage=2) == "INCOMPLETE"
    assert _decide(fidelity_ok=False, stage=2) == "INVALID"
    assert _decide(r300=0.5, stage=2) == "STOP"
    with pytest.raises(ValueError):
        _decide(stage=3)


def _rerun_residue(kw):
    """The README's enumeration of what a stage-1 RERUN can mean (rule outcome 6)."""
    mixes_pass = sum(kw["g_in_streak_by_mix"][m] >= 2.0 * kw["mde_gate_by_mix"][m] for m in MIXES3)
    upper_ge_2 = sum(
        kw["ratio_upper95_by_mix"][m] is None or kw["ratio_upper95_by_mix"][m] >= 2.0
        for m in MIXES3
    )
    gin_lo, gin_hi = kw["gradient_in_lower95"], kw["gradient_in_upper95"]
    g_lo, g_hi = kw["gradient_lower95"], kw.get("gradient_upper95")
    if mixes_pass < 2:
        return upper_ge_2 >= 2
    return (
        kw["r300"] is None
        or gin_lo is None
        or (gin_lo <= 0.0 < gin_hi)
        or (
            gin_hi <= 0.0
            and kw["g_delta_le_32"] >= 50.0
            and g_lo is not None
            and g_lo <= 0.0 < (g_hi if g_hi is not None else math.inf)
        )
    )


def test_stage_1_rerun_matches_the_enumerated_residue_and_stage_2_never_reruns():
    rng = np.random.default_rng(7)
    seen = {1: set(), 2: set()}
    for _ in range(4000):
        g_mix = {m: float(rng.choice([10.0, 40.0, 59.0, 61.0, 90.0])) for m in MIXES3}
        undefined = rng.random() < 0.1
        gin_lo = None if undefined else float(rng.choice([-5.0, -1.0, 0.0, 1.0]))
        gin_hi = None if undefined else gin_lo + float(rng.choice([0.0, 0.5, 6.0]))
        g_lo = None if undefined else float(rng.choice([-3.0, 0.0, 2.0]))
        g_hi = None if undefined else g_lo + float(rng.choice([0.0, 0.5, 4.0]))
        g_d32 = float(rng.choice([10.0, 49.9, 50.0, 80.0]))
        kw = dict(
            _decide_inputs(),
            g_in_streak=float(np.mean(list(g_mix.values()))),
            g_in_streak_by_mix=g_mix,
            ratio_upper95_by_mix={m: float(rng.choice([1.5, 1.99, 2.0, 3.0])) for m in MIXES3},
            g_delta_le_32=g_d32,
            upper_delta_le_32=g_d32 + float(rng.choice([0.0, 30.0])),
            upper_in_streak=float(rng.choice([9.0, 50.0, 120.0])),
            r300=rng.choice([None, 0.2, 0.6]),
            gradient_in_lower95=gin_lo,
            gradient_in_upper95=gin_hi,
            gradient_lower95=g_lo,
            gradient_upper95=g_hi,
            gradient_point=None if undefined else float(rng.choice([-1.0, 0.5])),
            gradient_in_point=None if undefined else float(rng.choice([-1.0, 0.5])),
        )
        first = an.decide(**kw)["outcome"]
        second = an.decide(**kw, stage=2)["outcome"]
        seen[1].add(first)
        seen[2].add(second)
        assert second != "RERUN"
        if first == "RERUN":
            assert _rerun_residue(kw), kw
            assert second in ("GO-A", "GO-B", "STOP")
        else:
            assert second == first
    assert seen[1] >= {"GO-A", "GO-B", "STOP", "RERUN"} and "RERUN" not in seen[2]


def _dead_zone_inputs(per_mix_values):
    """Decision inputs from per-mix per-episode in-streak gains (60 each), computed with the
    pre-registered MDE_gate and ratio bootstrap."""
    c = an.c_final(249)
    g = {m: float(np.mean(v)) for m, v in per_mix_values.items()}
    mde = {m: an.mde_gate(float(np.std(v, ddof=1)), m, c) for m, v in per_mix_values.items()}
    ratio = {m: an.gain_mde_ratio_ci(v, m, c) for m, v in per_mix_values.items()}
    pooled = float(np.mean([g[m] for m in MIXES3]))
    common = dict(
        fidelity_ok=True,
        provenance_ok=True,
        missing_episodes=0,
        incomplete_episodes=0,
        capped_share=0.0,
        g_in_streak=pooled,
        g_in_streak_by_mix=g,
        mde_gate_by_mix=mde,
        g_delta_le_32=pooled,
        upper_in_streak=pooled + 20.0,
        upper_delta_le_32=pooled + 20.0,
        gradient_lower95=-1.0,  # GO-B's chaos guard fails
        r300=0.2,
    )
    a2 = dict(
        ratio_upper95_by_mix={m: ratio[m]["upper95"] for m in MIXES3},
        gradient_in_lower95=3.0,
        gradient_in_upper95=12.0,
    )
    return common, a2, ratio


def test_a2_dead_zone_g35_per_mix_is_stop_not_rerun():
    """The statistics review's blocker: G_in_streak[m] = 35 in every mix (9 of 60 episodes
    gaining 233.3 each) was RERUN under A1 and must not be RERUN under A2."""
    vals = [0.0] * 51 + [2100.0 / 9] * 9
    assert float(np.mean(vals)) == pytest.approx(35.0)
    common, a2, ratio = _dead_zone_inputs({m: vals for m in MIXES3})
    uppers = {m: ratio[m]["upper95"] for m in MIXES3}
    assert uppers == pytest.approx(
        {"frozen": 1.7932, "mixed": 1.9013, "scripted": 1.5743}, abs=1e-3
    )
    assert all(ratio[m]["ratio"] < 2.0 for m in MIXES3)
    out = an.decide(**common, **a2)
    assert out["outcome"] == "STOP" and out["outcome"] != "RERUN"
    assert out["checks"]["stop_undetectable"] and out["stop_undetectable_mixes"] == list(MIXES3)
    assert not out["checks"]["stop_ceiling"]  # A1's only gain-based STOP does not fire
    assert an.decide_a1(**common)["outcome"] == "RERUN"  # A1's dead zone


def test_a2_rerun_band_and_go_a_on_the_same_pipeline():
    band = [0.0] * 45 + [240.0] * 15  # G = 60 per mix: point ratio < 2 <= upper95
    common, a2, ratio = _dead_zone_inputs({m: band for m in MIXES3})
    assert all(ratio[m]["ratio"] < 2.0 <= ratio[m]["upper95"] for m in MIXES3)
    assert an.decide(**common, **a2)["outcome"] == "RERUN"
    high = [0.0] * 30 + [240.0] * 30  # G = 120 per mix
    common, a2, ratio = _dead_zone_inputs({m: high for m in MIXES3})
    assert all(ratio[m]["ratio"] >= 2.0 for m in MIXES3)
    assert an.decide(**common, **a2)["outcome"] == "GO-A"
    assert an.decide(**common, **{**a2, "gradient_in_lower95": -1.0})["outcome"] == "RERUN"


def test_hold_mass_full_rescue_is_rerun_then_stop():
    """The A2 code review's upper band: every census death rescued at hold-mass (about
    141 / 152 / 170 per rescued death; 24 / 19 / 26 deaths) gives ratios 1.93 / 1.76 / 2.08
    (one mix passing): RERUN at stage 1. Pooled with an equal second namespace the ratio CI
    still straddles 2 (the first A2 text would RERUN again); stage 2 is final: STOP."""
    deaths = {"frozen": (24, 141.3), "mixed": (19, 151.8), "scripted": (26, 170.5)}
    one = {m: [x] * n + [0.0] * (60 - n) for m, (n, x) in deaths.items()}
    common, a2, ratio = _dead_zone_inputs(one)
    assert [ratio[m]["ratio"] >= 2.0 for m in MIXES3] == [False, False, True]
    assert all(ratio[m]["upper95"] >= 2.0 for m in MIXES3)
    assert an.decide(**common, **a2)["outcome"] == "RERUN"
    pooled = {m: v + v for m, v in one.items()}
    common, a2, ratio = _dead_zone_inputs(pooled)
    assert all(ratio[m]["ratio"] < 2.0 <= ratio[m]["upper95"] for m in ("frozen", "mixed"))
    assert an.decide(**common, **a2)["outcome"] == "RERUN"  # what the first A2 text gave
    out = an.decide(**common, **a2, gradient_in_point=6.0, stage=2)
    assert out["outcome"] == "STOP" and out["terminal_resolution"]["go_a"] is False


def test_original_rule_is_reported_not_binding():
    kwargs = dict(
        fidelity_ok=True,
        provenance_ok=True,
        missing_episodes=0,
        episode_cpu_capped=0,
        capped_share=0.0,
        g_in_streak=25.0,
        g_delta_le_32=10.0,
        upper_in_streak=40.0,
        upper_delta_le_32=30.0,
        mde_probe=5.0,
        r300=0.4,
    )
    assert an.decide_original(**kwargs) == "GO-A"
    assert an.decide_original(**{**kwargs, "r300": 0.9}) == "STOP"
    assert an.decide_original(**{**kwargs, "g_delta_le_32": 50.0, "r300": 0.9}) == "GO-B"


def test_readme_rule_matches_constants():
    text = probe.decision_rule_text()
    flat = " ".join(text.split())
    for token in (
        "Amendment A1",
        "`G_in_streak >= +20`",
        "`G_in_streak[m] >= 2 * MDE_gate[m]` in at least 2 of the 3 mixes",
        "sqrt(SD_probe[m]^2 + SD_strict[m]^2) / sqrt(249)",
        "frozen 136.4, mixed 124.1, scripted 165.0",
        "`R300 < 0.50`",
        "`R300` (hero level)",
        "`G_delta_le_32 >= +50` AND `lower95(Gamma) > 0`",
        "`Delta in {32, 16, 8, 4, 0}`",
        "`upper95(G_in_streak) < +10`",
        "`upper95(G_delta_le_32) < +25`",
        "`R300 >= 0.50`",
        "B = 10000",
        "default_rng(20261004)",
        "sequential_gate_plan(249)",
        "z_0.80 = 0.841621",
        "more than 1% of level-1 branches (both populations)",
        "at most 3 recursive rescues after it",
        "(fatal or placebo)",
        # Amendment A2
        "Amendment A2",
        "`Ratio[m] = G_in_streak[m] / MDE_gate[m]`",
        "B = 10000, numpy `default_rng(20261006)`, a fresh generator with that seed for each mix",
        "`upper95(Ratio[m]) < 2` in at least 2 of the 3 mixes AND GO-B does not hold",
        "`lower95(Gamma_in) > 0` (no qualifying episode fails this clause)",
        "(5d) `upper95(Gamma_in) <= 0`",
        "computed exactly over all `k`-subsets",
        "for `d > 4699` the window ends at loop index 4999",
        "each draw is the mean over the episodes it drew",
        "The descriptive `open_entry` scope (section 3) enters no quantity and no clause",
        "is part of F2 (outcome 1)",
        "is excluded from that scope and reported; it is not a fidelity failure",
        # A2 revision: terminal stage 2, early Gamma_in, 5d's GO-B condition
        "each (namespace, world seed) is one cluster of the cluster bootstrap",
        "The stage-2 outcome is final.",
        "first three in-streak points (`j = 0, 1, 2`, i.e. offsets 0, 4 and 8",
        "AND GO-B is closed (`G_delta_le_32 < +50` or `upper95(Gamma) <= 0`)",
        "at stage 1, `RERUN`: run stage 2",
        "at stage 2, never RERUN (terminal): `GO-A` if `G_in_streak >= +20`, GO-A's mix clause "
        "holds, `R300 < 0.50` and `Gamma_in > 0`; otherwise `GO-B` if `G_delta_le_32 >= +50` "
        "and `Gamma > 0`; otherwise `STOP`.",
    ):
        assert token in flat, token
    assert (an.GO_A_MIN_GAIN, an.GO_A_MDE_MULTIPLE, an.GO_B_MIN_GAIN) == (20.0, 2.0, 50.0)
    assert (an.STOP_IN_STREAK_UPPER, an.STOP_DELTA32_UPPER, an.REDEATH_LIMIT) == (10.0, 25.0, 0.5)
    assert (an.BOOTSTRAP_B, an.BOOTSTRAP_SEED, an.N_GATE) == (10_000, 20261004, 249)
    assert (an.MAX_CAPPED_SHARE, an.MAX_RECURSIVE_RESCUES, an.POWER_Z) == (0.01, 3, 0.841621)
    assert an.SD_STRICT_BY_MIX == {"frozen": 136.4, "mixed": 124.1, "scripted": 165.0}
    assert (an.GO_A_MIXES_REQUIRED, an.GO_B_GRADIENT_LOWER) == (2, 0.0)
    assert (an.RATIO_BOOTSTRAP_B, an.RATIO_BOOTSTRAP_SEED) == (10_000, 20261006)
    assert (an.STOP_RATIO_UPPER, an.STOP_MIXES_REQUIRED) == (2.0, 2)
    assert (an.GO_A_GRADIENT_LOWER, an.STOP_GRADIENT_IN_UPPER) == (0.0, 0.0)
    assert (an.STOP_GO_B_CLOSED_GRADIENT_UPPER, an.TERMINAL_GRADIENT_POINT) == (0.0, 0.0)
    assert an.GAMMA_IN_OFFSETS == (0, 4, 8) and an.STAGES == (1, 2)
    assert an.REDEATH_WINDOW == 300 and an.HORIZON == 5000  # 4699 = 4999 - 300
    assert an.NEAR_LABELS == ("delta_32", "delta_16", "delta_8", "delta_4", "delta_0")
    assert an.FAR_LABEL == "delta_128"
    order = [m.group(1) for m in re.finditer(r"^\d\. `([A-Z-]+)`", text, re.M)]
    assert order == ["INVALID", "INCOMPLETE", "GO-A", "GO-B", "STOP"]
    assert "6. Otherwise:" in text


def test_readme_keeps_the_superseded_rule_verbatim():
    import subprocess

    readme = probe.README.read_text(encoding="utf-8")
    try:
        old = subprocess.run(
            ["git", "show", "3565b5c:research/oracle_rescue_20261004/README.md"],
            capture_output=True,
            text=True,
            check=True,
            cwd=probe.REPO,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("pre-registration commit not available")
    old_rule = old.split(probe.RULE_BEGIN, 1)[1].split(probe.RULE_END, 1)[0].strip()
    section = readme.split("### 6a.", 1)[1].split("```text", 1)[1].split("```", 1)[0].strip()
    assert section == old_rule


def test_readme_keeps_the_a1_rule_verbatim():
    import subprocess

    readme = probe.README.read_text(encoding="utf-8")
    try:
        old = subprocess.run(
            ["git", "show", "6dd4cfe:research/oracle_rescue_20261004/README.md"],
            capture_output=True,
            text=True,
            check=True,
            cwd=probe.REPO,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("A1 commit not available")
    a1_rule = old.split(probe.RULE_BEGIN, 1)[1].split(probe.RULE_END, 1)[0].strip()
    assert a1_rule.startswith("Amendment A1")
    section = readme.split("### 6c.", 1)[1].split("```text", 1)[1].split("```", 1)[0].strip()
    assert section == a1_rule
    assert "Amendment A2" in probe.decision_rule_text()


def test_summarize_end_to_end():
    keys = [(m, s) for s in (1, 2) for m in ("frozen", "mixed", "scripted")]
    fatal = [_episode("frozen", 1), _episode("mixed", 2, original=40.0)]
    for ep in fatal:
        ep["recursion"] = {
            s: {"gain": an.episode_gains(ep)[s]["best_l1"]} for s in an.RECURSIVE_SCOPES
        }
        for p in ep["points"]:
            p["decision"]["features"] = {n: [0] * 6 for n in an.FEATURE_NAMES}
            p["decision"]["features"]["q_rank"] = [1, 2, 3, 4, 5, 6]
    far = _far_episode([30.0, 0.0, 0.0, 0.0, 0.0], far_best=0.0)
    far.update({"mix": "scripted", "world_seed": 1})
    fatal.append(far)
    out = an.summarize(
        fatal, [], keys, fidelity_ok=True, provenance_ok=True, missing_episodes=0, boundary=2.17
    )
    assert out["G"]["all"]["best_l1"]["pooled"]["mean"] == pytest.approx((40.0 + 10.0 + 30.0) / 6)
    assert out["G"]["all"]["best_l1"]["pooled"]["nonzero"] == 3
    assert out["decision"]["outcome"] in an.OUTCOMES
    assert out["G"]["in_streak"]["episodes_any_rescue"] == 2
    # hero-level R300: both synthetic episodes' selected in-streak rescue survives
    assert out["G"]["in_streak"]["r300"] == 0.0 and out["G"]["in_streak"]["r300_episodes"] == 2
    assert out["G"]["in_streak"]["r300_branch_share_diagnostic"] == pytest.approx(0.2)
    assert out["near_far_gradient"]["n"] == 1
    assert out["near_far_gradient"]["mean"] == pytest.approx(6.0)
    assert out["near_far_gradient"]["mean_k"] == 1.0
    assert out["near_far_gradient"]["mean_alternatives_by_label"]["delta_128"] == 1.0
    grad_in = out["near_far_gradient_in_streak"]
    assert grad_in["n"] == 1 and grad_in["mean"] == pytest.approx(0.0)  # delta_0 gains 0
    assert set(grad_in["mean_alternatives_by_label"]) == {"delta_128", "in_streak"}
    decision = out["decision"]
    assert set(decision["inputs"]["Ratio_by_mix"]) == {"frozen", "mixed", "scripted"}
    assert decision["inputs"]["ratio_bootstrap"] == {"b": 10_000, "seed": 20261006}
    assert "go_a_chaos_guard" in decision["checks"] and "stop_undetectable" in decision["checks"]
    assert decision["annotations"]["a1_rule_outcome_not_binding"] in an.OUTCOMES
    assert out["open_entry"]["deaths_with_point"] == 0
    inputs = out["decision"]["inputs"]
    assert set(inputs["MDE_gate_by_mix"]) == {"frozen", "mixed", "scripted"}
    assert inputs["SD_strict_by_mix"]["mixed"] == 124.1
    notes = out["decision"]["annotations"]
    assert notes["original_rule_outcome_not_binding"] in an.OUTCOMES
    assert set(notes["G_in_streak_depth"]) == {"1", "2", "3", "4"}
    json.dumps(out, allow_nan=False)


def test_summarize_counts_placebo_and_recursion_incompleteness():
    keys = [(m, 1) for m in ("frozen", "mixed", "scripted")]
    ep = _episode("frozen", 1)
    ep["flags"] = {"incomplete": True, "recursion_errors": 1}
    pl = _episode("mixed", 1)
    pl["flags"] = {"incomplete": True, "episode_cpu_capped": True}
    for e in (ep, pl):
        for p in e["points"]:
            p["decision"]["features"] = {n: [0] * 6 for n in an.FEATURE_NAMES}
            p["decision"]["features"]["q_rank"] = [1, 2, 3, 4, 5, 6]
    out = an.summarize(
        [ep], [pl], keys, fidelity_ok=True, provenance_ok=True, missing_episodes=0, boundary=2.17
    )
    assert out["decision"]["outcome"] == "INCOMPLETE"
    assert out["decision"]["inputs"]["incomplete_episodes"] == 2
    assert out["decision"]["inputs"]["recursion_errors"] == 1


def _with_features(ep):
    for p in ep["points"]:
        p["decision"]["features"] = {n: [0] * 6 for n in an.FEATURE_NAMES}
        p["decision"]["features"]["q_rank"] = [1, 2, 3, 4, 5, 6]
    ep["recursion"] = {s: {"gain": an.episode_gains(ep)[s]["best_l1"]} for s in an.RECURSIVE_SCOPES}
    return ep


def test_pool_namespaces_and_stage_2_summary():
    keys1 = [(m, s) for s in (1, 2) for m in MIXES3]
    keys2 = [(m, s) for s in (2, 3) for m in MIXES3]  # seed 2 exists in both namespaces
    ns1 = ([_with_features(_episode("frozen", 2))], [], keys1)
    ns2 = ([_with_features(_episode("frozen", 2, original=40.0))], [], keys2)
    fatal, placebo, keys = an.pool_namespaces([ns1, ns2])
    assert len(keys) == 12 and len(set(keys)) == 12
    assert [ep["world_seed"] for ep in fatal] == [2, an.POOL_ID_STRIDE + 2]
    assert [ep["namespace_world_seed"] for ep in fatal] == [2, 2]
    assert ns2[0][0]["world_seed"] == 2  # inputs are not modified
    assert an.pooled_world_id(0, 7) == 7 and an.pooled_world_id(1, 7) == (1 << 32) + 7
    for bad in ((0, -1), (0, 1 << 32), (-1, 3)):
        with pytest.raises(ValueError):
            an.pooled_world_id(*bad)
    with pytest.raises(ValueError):
        an.pool_namespaces([ns1])
    with pytest.raises(ValueError):
        an.pool_namespaces([ns1, ([], [], keys2 + keys2[:1])])  # duplicate census keys
    out = an.summarize(
        fatal, placebo, keys, fidelity_ok=True, provenance_ok=True, missing_episodes=0, stage=2
    )
    assert out["episodes_total"] == 12 and out["stage"] == 2
    assert out["decision"]["stage"] == 2 and out["decision"]["outcome"] != "RERUN"
    # the cluster bootstrap sees 4 clusters (namespace, seed), each with its three episodes
    assert out["G"]["all"]["best_l1"]["pooled"]["n"] == 12
    assert out["G"]["all"]["best_l1"]["pooled"]["mean"] == pytest.approx((40.0 + 10.0) / 12)
    assert out["decision"]["inputs"]["census_episodes"] == 12
    json.dumps(out, allow_nan=False)


# ---------------------------------------------------------------------------
# Write-once helpers, README rule, plan helpers
# ---------------------------------------------------------------------------
def test_write_once(tmp_path):
    path = tmp_path / "a.json"
    probe.write_once_json(path, {"x": np.int64(3), "y": np.arange(2)})
    assert json.loads(path.read_text()) == {"x": 3, "y": [0, 1]}
    with pytest.raises(FileExistsError):
        probe.write_once_json(path, {"x": 4})
    assert json.loads(path.read_text())["x"] == 3
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]  # no temp left behind
    probe.write_once_npz(tmp_path / "b.npz", {"m": np.arange(3)})
    with np.load(tmp_path / "b.npz") as data:
        assert data["m"].tolist() == [0, 1, 2]


def test_decision_rule_text_requires_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("no markers")
    with pytest.raises(ValueError):
        probe.decision_rule_text(readme)


def _fake_census(tmp_path, monkeypatch):
    """Two-shard census with 3 worlds: one death (streak 3), two survivors, one non-fatal run."""
    from research.apex_safety_20260926 import dev_screen as ds

    root = tmp_path / "census"
    seeds = [11, 22, 33]
    for k, worlds in ((1, [(11, True)]), (2, [(22, False), (33, False)])):
        shard = root / f"shard-{k}"
        (shard / "trajectories").mkdir(parents=True)
        intent = {
            "schema_version": probe.CENSUS_SCHEMA,
            "smoke": False,
            "worlds": {"domain": probe.CENSUS_DOMAIN, "seeds": seeds},
            "config": {"sha256": ds.CONFIG_SHA256},
            "profile": {"digest": ds.PROFILE_DIGEST},
            "hero": {"sha256": ds.CHAMPION[1]},
            "veto": {"variant": "v8", "lambda": 8.0},
            "engine": {"vector61_forward": "rowwise"},
            "checkpoint_snapshots": {sha: "x" for _, sha in ds.POOL},
            "git": {"commit": "abc", "dirty_paths": ""},
        }
        (shard / "intent.json").write_text(json.dumps(intent))
        entries = []
        for seed, died in worlds:
            n = 50 if died else 60
            reasons = np.full(n, KEPT)
            if died:
                reasons[-3:] = NS
            elif seed == 22:
                reasons[20:24] = NS
            frames = np.arange(1, n + 1)
            alive = np.ones(5000, bool)
            if died:
                alive[49:] = False
            np.savez(
                shard / "trajectories" / f"frozen-{seed}.npz",
                alive_post=alive,
                mass_post=np.full(5000, 10),
                dec_frame=frames,
                dec_reason=reasons,
                dec_changed=np.zeros(n, bool),
                dec_boost=np.zeros(n, bool),
            )
            entries.append(
                {
                    "mix": "frozen",
                    "world_seed": seed,
                    "died": died,
                    "death_cause": "self" if died else None,
                    "mass_integral": 10.0 * alive.sum() / 5000,
                    "trajectory": {"death_frame_index": 49 if died else None},
                }
            )
        (shard / "episodes.json").write_text(json.dumps(entries))
    return root


def test_build_population_and_shards(tmp_path, monkeypatch):
    root = _fake_census(tmp_path, monkeypatch)
    info = probe.load_census(root)
    assert info["problems"] == [] and info["seeds"] == [11, 22, 33]
    pop = probe.build_population(info)
    fatal = [p for p in pop if p["population"] == "fatal"]
    placebo = [p for p in pop if p["population"] == "placebo"]
    assert len(fatal) == 1 and len(placebo) == 1
    f = fatal[0]
    assert (f["d"], f["F"], f["s"], f["streak_length"], f["W"]) == (49, 50, 48, 3, 349)
    assert [p["label"] for p in f["points"]][-2:] == ["delta_4", "delta_0"]
    pl = placebo[0]
    assert (pl["s"], pl["e"], pl["W"], pl["key"]) == (21, 24, 323, "placebo-frozen-22-s21")
    assignment = probe.assign_shards(pop, 2)
    assert set(assignment) == {p["key"] for p in pop} and set(assignment.values()) <= {1, 2}
    assert assignment == probe.assign_shards(list(reversed(pop)), 2)


# ---------------------------------------------------------------------------
# open_entry (A2): frozen file, plan-time attach, run-time anchor, summary
# ---------------------------------------------------------------------------
DECISIVE_KEYS = {
    "fatal-frozen-2017219618",
    "fatal-frozen-3051452699",
    "fatal-frozen-3989772790",
    "fatal-scripted-3601097931",
    "fatal-frozen-2445192694",
    "fatal-frozen-246892295",
    "fatal-frozen-300769531",
    "fatal-mixed-4232137629",
    "fatal-mixed-2610614101",
}


def test_open_entry_file_is_pinned_and_consistent():
    from research.oracle_rescue_20261004 import build_open_entry as boe

    frozen = probe.load_open_entry()  # sha256 must equal the pinned one
    assert probe.sha256_file(probe.OPEN_ENTRY_FILE) == probe.OPEN_ENTRY_SHA256
    assert frozen["counts"] == probe.EXPECTED_OPEN_ENTRY
    deaths = frozen["deaths"]
    assert len(deaths) == 69 and len({d["key"] for d in deaths}) == 69
    points = [d for d in deaths if not d["censored"]]
    assert len(points) == 61
    assert {d["key"] for d in points if d["class"] == "decisive"} == DECISIVE_KEYS
    for d in points:
        rec = d["decision"]
        assert d["frame"] == d["F"] - d["before_death"] and 2 <= d["frame"] <= d["F"]
        assert [a != -1 for a in d["areas"]] == rec["mask"]
        assert max(d["areas"][a] for a in range(6) if rec["mask"][a]) >= d["cap"]  # open moment
        cls = boe.classify(d["areas"], rec["final"], d["cap"], d["fatal_length"])
        assert cls["class"] == d["class"] and cls["open_actions"] == d["open_actions"]
        assert set(rec) == set(probe.OPEN_ENTRY_RECORD_FIELDS)
    decisive = [d for d in points if d["class"] == "decisive"]
    assert all(d["chosen_area"] < 1.5 * d["fatal_length"] and d["open_actions"] for d in decisive)
    assert sum(d["open_only_in_other_mode"] for d in decisive) == 8
    with pytest.raises(ValueError):
        probe.load_open_entry(sha256="0" * 64)


def _oe_row(key, F, frame, final=1, base=1, mask=None, cls="decisive"):
    mask = mask or [True, True, True, False, False, False]
    areas = [(300 if a == 0 else 10) if mask[a] else -1 for a in range(6)]
    return {
        "key": key,
        "F": F,
        "censored": False,
        "frame": frame,
        "before_death": F - frame,
        "decision": {
            "base": base,
            "final": final,
            "mask": mask,
            "length": 10,
            "v2_counts": [1, 2, 3],
            "q": [1.0, 2.0, 0.5, -1e9, -1e9, -1e9],
        },
        "areas": areas,
        "cap": 32,
        "fatal_length": 10,
        **boe_classify(areas, final, 32, 10, cls),
        "type": "self_own_choice",
        "src": "window",
        "in_census_window": True,
    }


def boe_classify(areas, final, cap, length, cls):
    from research.oracle_rescue_20261004 import build_open_entry as boe

    out = boe.classify(areas, final, cap, length)
    assert out["class"] == cls
    return out


def test_attach_open_entry_checks_against_the_census(tmp_path, monkeypatch):
    from research.oracle_rescue_20261004 import build_open_entry as boe

    root = _fake_census(tmp_path, monkeypatch)
    info = probe.load_census(root)
    row = _oe_row("fatal-frozen-11", 50, 45)
    window = {45: dict(row["decision"])}
    monkeypatch.setattr(boe, "census_window", lambda *a: window)
    pop = probe.build_population(info)
    assert probe.attach_open_entry(pop, {"deaths": [row]}, root) == []
    fatal = [p for p in pop if p["population"] == "fatal"][0]
    assert fatal["open_entry"]["frame"] == 45 and fatal["open_entry"]["class"] == "decisive"
    assert probe.open_entry_frame(fatal) == 45
    assert probe.cost_proxy(fatal) > probe.cost_proxy({**fatal, "open_entry": None})
    # a frozen record that the census window contradicts is refused
    window[45] = {**row["decision"], "final": 2}
    pop = probe.build_population(info)
    problems = probe.attach_open_entry(pop, {"deaths": [row]}, root)
    assert any("census window final" in p for p in problems)
    # the frozen in_census_window flag must agree with the census window
    window[45] = dict(row["decision"])
    pop = probe.build_population(info)
    problems = probe.attach_open_entry(pop, {"deaths": [{**row, "in_census_window": False}]}, root)
    assert any("in_census_window flag" in p for p in problems)
    # outside the window only the decision series is checked: 'changed' flag (final != base)
    window.clear()
    moved = _oe_row("fatal-frozen-11", 50, 45, final=0, base=1, cls="control")
    moved["in_census_window"] = False
    pop = probe.build_population(info)
    problems = probe.attach_open_entry(pop, {"deaths": [moved]}, root)
    assert any("changed" in p for p in problems)
    assert not any("in_census_window" in p for p in problems)
    # missing / unknown / wrong-frame records are refused
    pop = probe.build_population(info)
    assert any(
        "no open_entry record" in p for p in probe.attach_open_entry(pop, {"deaths": []}, root)
    )
    stray = {**row, "key": "fatal-frozen-99"}
    pop = probe.build_population(info)
    assert any(
        "outside the population" in p
        for p in probe.attach_open_entry(pop, {"deaths": [row, stray]}, root)
    )
    pop = probe.build_population(info)
    bad_frame = {**row, "before_death": 7}
    assert any(
        "F - before_death" in p for p in probe.attach_open_entry(pop, {"deaths": [bad_frame]}, root)
    )
    censored = {"key": "fatal-frozen-11", "F": 50, "censored": True}
    pop = probe.build_population(info)
    assert probe.attach_open_entry(pop, {"deaths": [censored]}, root) == []
    fatal = [p for p in pop if p["population"] == "fatal"][0]
    assert fatal["open_entry"] == {"class": "censored", "frame": None}
    assert probe.open_entry_frame(fatal) is None


def test_open_entry_anchor_problems():
    frozen = _oe_row("k", 50, 45)["decision"]
    live = {**frozen, "q": [float(np.float32(x)) for x in frozen["q"]], "reason": 3}
    assert probe.open_entry_anchor_problems(live, frozen) == []
    assert probe.open_entry_anchor_problems(None, frozen) == ["no replayed decision at the frame"]
    for field, value in (
        ("final", 2),
        ("base", 0),
        ("mask", [True] * 6),
        ("length", 11),
        ("v2_counts", [1, 2, 4]),
        ("q", [1.0, 2.0, 0.6, -1e9, -1e9, -1e9]),
    ):
        problems = probe.open_entry_anchor_problems({**live, field: value}, frozen)
        assert len(problems) == 1 and problems[0].startswith(field)


def _oe_episode(key, cls, outcomes, original=10.0, final=1, opens=(0,)):
    """A fatal result with an open_entry block; outcomes: {action: (rescued, gain)}."""
    branches = []
    for action, (rescued, gain) in sorted(outcomes.items()):
        branches.append(
            {
                **_branch(action, original + gain, rescued),
                "open": action in opens,
                "shared": False,
                "death_t": None if rescued else 120,
            }
        )
    feats = {"v7_area": [300, 10, 10, -1, -1, -1], "v7_cap": 32}
    mask = [True, True, True, False, False, False]
    frozen = {
        "decision": {"final": final},
        "areas": [300, 10, 10, -1, -1, -1],
        "cap": 32,
        "open_only_in_other_mode": False,
    }
    return {
        "key": key,
        "mix": "frozen",
        "world_seed": 1,
        "original_mi": original,
        "points": [],
        "open_entry": {
            "class": cls,
            "frame": 100,
            "before_death": 20,
            "frozen": frozen,
            "decision": {"mask": mask, "features": feats, "final": final},
            "branches": branches,
            "complete": True,
        },
    }


def test_open_entry_summary():
    eps = [
        _oe_episode("d1", "decisive", {0: (True, 50.0), 2: (False, -1.0)}),
        _oe_episode("d2", "decisive", {0: (False, -2.0), 2: (False, -1.0)}),
        _oe_episode("c1", "control", {0: (False, -3.0), 2: (False, 0.0)}, final=0, opens=()),
        _oe_episode("c2", "control", {0: (True, 20.0), 2: (False, -1.0)}, final=3),
        _oe_episode("o1", "other", {0: (False, 0.0)}),
        {
            "key": "x",
            "mix": "frozen",
            "world_seed": 2,
            "original_mi": 1.0,
            "points": [],
            "open_entry": {"class": "censored", "frame": None},
        },
        {"key": "y", "mix": "frozen", "world_seed": 3, "original_mi": 1.0, "points": []},
    ]
    gone = _oe_episode("d3", "decisive", {})
    gone["open_entry"].update(
        {"reproduced": False, "anchor": {"frame": 100, "problems": ["final: replay 2 != 1"]}}
    )
    eps.append(gone)
    out = an.open_entry_summary(eps, b=500)
    assert out["deaths_with_point"] == 5 and out["censored"] == 1
    assert out["not_reproduced"] == [
        {"key": "d3", "class": "decisive", "frame": 100, "problems": ["final: replay 2 != 1"]}
    ]
    dec, ctl = out["by_class"]["decisive"], out["by_class"]["control"]
    assert dec["deaths"] == 2 and dec["rescue_open"]["mean"] == pytest.approx(0.5)
    assert dec["rescue_all"]["mean"] == pytest.approx(0.25)
    assert dec["gain_open"]["mean"] == pytest.approx(24.0)
    assert dec["best_gain"]["mean"] == pytest.approx(25.0)
    # control: c1 has no open alternative (excluded from the open metrics), c2's open move rescues
    assert ctl["rescue_open"]["n"] == 1 and ctl["rescue_open"]["mean"] == 1.0
    gap = out["decisive_minus_control"]["rescue_all"]
    assert gap["gap"] == pytest.approx(0.25 - 0.25)
    assert gap["lower95"] <= gap["gap"] <= gap["upper95"]
    modes = out["decisive_speed_modes"]
    assert modes["deaths"] == 2 and modes["same_mode_open_moves"] == 2
    assert modes["rescue_rate_same_mode_open_moves"] == pytest.approx(0.5)
    assert modes["other_mode_open_moves"] == 0
    assert modes["per_death"][0]["open_moves"][0]["mode"] == "normal"
    agree = out["live_v7_area_agreement"]
    assert agree["legal_actions_compared"] == 15 and agree["equal_area"] == 15
    json.dumps(out, allow_nan=False)


def test_load_census_flags_provenance(tmp_path, monkeypatch):
    root = _fake_census(tmp_path, monkeypatch)
    intent_path = root / "shard-2" / "intent.json"
    intent = json.loads(intent_path.read_text())
    intent["veto"]["lambda"] = 4.0
    intent["git"]["commit"] = "zzz"
    intent_path.write_text(json.dumps(intent))
    problems = probe.load_census(root)["problems"]
    assert any("v8(8)" in p for p in problems) and any("different commits" in p for p in problems)


# ---------------------------------------------------------------------------
# CLI refusals (runners fatal)
# ---------------------------------------------------------------------------
def _write_plan(root: Path, **overrides):
    root.mkdir(parents=True, exist_ok=True)
    rule = probe.decision_rule_text()
    plan = {
        "smoke": True,
        "shards": 1,
        "git": {"commit": "abc"},
        "decision_rule_sha256": probe.sha256_bytes(rule.encode("utf-8")),
        "population": [],
        "assignment": {},
        "census": {"root": "x", "problems": [], "seeds": []},
        "census_keys": [],
        "checkpoint_snapshots": {},
    }
    plan.update(overrides)
    (root / "plan.json").write_text(json.dumps(plan))
    return plan


def test_run_refusals(runners_fatal, tmp_path, monkeypatch):
    monkeypatch.setattr(census, "on_ac_power", lambda: True)
    monkeypatch.setattr(census, "lid_open", lambda: True)
    for k, v in probe.REQUIRED_ENV.items():
        monkeypatch.setenv(k, v)
    root = tmp_path / "root"
    assert probe.main(["run", "--root", str(root), "--shard", "1", "--smoke"]) == 2  # no plan
    _write_plan(root)
    assert probe.main(["run", "--root", str(root), "--shard", "1"]) == 2  # smoke mismatch
    assert probe.main(["run", "--root", str(root), "--shard", "2", "--smoke"]) == 2
    _write_plan(root, smoke=False)
    assert probe.main(["run", "--root", str(root), "--shard", "1", "--only", "x"]) == 2
    _write_plan(root, decision_rule_sha256="0" * 64)
    assert probe.main(["run", "--root", str(root), "--shard", "1", "--smoke"]) == 2
    _write_plan(root)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    assert probe.main(["run", "--root", str(root), "--shard", "1", "--smoke"]) == 2
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setattr(census, "on_ac_power", lambda: False)
    assert probe.main(["run", "--root", str(root), "--shard", "1", "--smoke"]) == 2
    monkeypatch.setattr(census, "on_ac_power", lambda: True)
    monkeypatch.setattr(census, "lid_open", lambda: False)
    assert probe.main(["run", "--root", str(root), "--shard", "1", "--smoke"]) == 2
    monkeypatch.setattr(census, "lid_open", lambda: True)
    (root / "shard-1").mkdir()
    (root / "shard-1" / "intent.json").write_text("{}")
    assert probe.main(["run", "--root", str(root), "--shard", "1", "--smoke"]) == 2  # exists
    args = probe.parse_args(["run", "--root", str(root), "--shard", "1", "--smoke", "--resume"])
    args.retry_incomplete = True
    assert "exclusive" in probe.run_refusal(args, probe.load_plan(root))
    assert probe.main(["plan", "--root", str(root)]) == 2  # plan.json exists


def test_real_run_refuses_a_dirty_tree_or_another_commit(runners_fatal, tmp_path, monkeypatch):
    monkeypatch.setattr(census, "on_ac_power", lambda: True)
    monkeypatch.setattr(census, "lid_open", lambda: True)
    for k, v in probe.REQUIRED_ENV.items():
        monkeypatch.setenv(k, v)
    root = tmp_path / "root"
    _write_plan(root, smoke=False)
    monkeypatch.setattr(probe, "_git", lambda: {"commit": "abc", "dirty_paths": "M x"})
    args = probe.parse_args(["run", "--root", str(root), "--shard", "1"])
    assert "dirty" in probe.run_refusal(args, probe.load_plan(root))
    monkeypatch.setattr(probe, "_git", lambda: {"commit": "def", "dirty_paths": ""})
    assert "HEAD differs" in probe.run_refusal(args, probe.load_plan(root))
    monkeypatch.setattr(probe, "_git", lambda: {"commit": "abc", "dirty_paths": ""})
    capped = ["run", "--root", str(root), "--shard", "1", "--episode-cpu-seconds", "9000"]
    assert "--retry-incomplete" in probe.run_refusal(
        probe.parse_args(capped), probe.load_plan(root)
    )
    retry = probe.parse_args(capped + ["--retry-incomplete"])
    assert probe.run_refusal(retry, probe.load_plan(root)) is None
    lower = probe.parse_args(capped[:-1] + ["100", "--retry-incomplete"])
    assert "only raise" in probe.run_refusal(lower, probe.load_plan(root))


def test_real_plan_refuses_a_dirty_tree(runners_fatal, tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "_git", lambda: {"commit": "abc", "dirty_paths": "M x"})
    assert probe.main(["plan", "--root", str(tmp_path / "p")]) == 2
    assert not (tmp_path / "p" / "plan.json").exists()


def _result(key, mix, seed, population="fatal", ok=True):
    ep = _episode(mix, seed)
    ep.update(
        {
            "key": key,
            "population": population,
            "fidelity": {"F1": {"ok": ok}, "ok": ok},
            "flags": {"episode_cpu_capped": False, "incomplete": False, "level1_branches": 7},
            "timing": {"cpu_seconds": 1.0, "wall_seconds": 1.0, "frames_simulated": 10},
            "recursion": {s: {"gain": 1.0} for s in an.RECURSIVE_SCOPES},
        }
    )
    for p in ep["points"]:
        p["decision"]["features"] = {n: [0] * 6 for n in an.FEATURE_NAMES}
        p["decision"]["features"]["q_rank"] = [1, 2, 3, 4, 5, 6]
    return ep


def test_merge(runners_fatal, tmp_path):
    root = tmp_path / "root"
    population = [
        {"key": "fatal-frozen-1"},
        {"key": "fatal-mixed-1"},
    ]
    _write_plan(
        root,
        population=population,
        census_keys=[["frozen", 1], ["mixed", 1], ["scripted", 1]],
    )
    plan_sha = probe.sha256_file(root / "plan.json")
    shard = root / "shard-1"
    (shard / "episodes").mkdir(parents=True)
    intent = {"plan_sha256": plan_sha, "git_commit": "abc", "git": {"dirty_paths": ""}}
    (shard / "intent.json").write_text(json.dumps({**intent, "smoke": True}))
    probe.write_once_json(
        shard / "episodes" / "fatal-frozen-1.json", _result("fatal-frozen-1", "frozen", 1)
    )
    assert probe.main(["merge", "--root", str(root)]) == 2  # smoke flag mismatch
    assert probe.main(["merge", "--root", str(root), "--smoke"]) == 0
    decision = json.loads((root / "merged" / "decision.json").read_text())
    assert decision["outcome"] == "INCOMPLETE"  # fatal-mixed-1 missing
    summary = json.loads((root / "merged" / "summary.json").read_text())
    assert summary["missing"] == ["fatal-mixed-1"]
    assert probe.main(["merge", "--root", str(root), "--smoke"]) == 2  # merged exists
    bad = tmp_path / "bad"
    _write_plan(bad, population=population, census_keys=[["frozen", 1], ["mixed", 1]])
    (bad / "shard-1" / "episodes").mkdir(parents=True)
    sha = probe.sha256_file(bad / "plan.json")
    (bad / "shard-1" / "intent.json").write_text(
        json.dumps(
            {"plan_sha256": sha, "git_commit": "abc", "git": {"dirty_paths": ""}, "smoke": True}
        )
    )
    for key, mix in (("fatal-frozen-1", "frozen"), ("fatal-mixed-1", "mixed")):
        probe.write_once_json(
            bad / "shard-1" / "episodes" / f"{key}.json", _result(key, mix, 1, ok=mix != "mixed")
        )
    assert probe.main(["merge", "--root", str(bad), "--smoke"]) == 0
    assert json.loads((bad / "merged" / "decision.json").read_text())["outcome"] == "INVALID"
    # A2: the merged fidelity table counts open_entry keep forks; exclusions are listed
    assert summary["fidelity"]["F2"]["open_entry_keep_forks_checked"] == 0
    assert summary["open_entry_not_reproduced"] == []
    assert decision["stage"] == 1 and "binding" not in decision


def _pool_root(root, census_root, seeds, outcome, smoke=True, **plan):
    keys = [[m, s] for s in seeds for m in MIXES3]
    population = [{"key": f"fatal-{m}-{seeds[0]}"} for m in MIXES3]
    _write_plan(
        root,
        smoke=smoke,
        population=population,
        census={"root": census_root, "problems": [], "seeds": list(seeds)},
        census_keys=keys,
        **plan,
    )
    episodes = root / "shard-1" / "episodes"
    episodes.mkdir(parents=True)
    for m in MIXES3:
        key = f"fatal-{m}-{seeds[0]}"
        probe.write_once_json(episodes / f"{key}.json", _result(key, m, seeds[0]))
    (root / "merged").mkdir()
    (root / "merged" / "decision.json").write_text(json.dumps({"outcome": outcome, "stage": 1}))


def test_pool_is_the_terminal_stage_2(runners_fatal, tmp_path, capsys):
    one, two = tmp_path / "one", tmp_path / "two"
    _pool_root(one, "census-a", (1, 2), "RERUN")
    _pool_root(two, "census-b", (11, 12), "STOP", stage=2)
    args = ["pool", "--root", str(two), "--stage1-root", str(one)]
    assert probe.main(args) == 2  # smoke flag mismatch
    assert "smoke" in capsys.readouterr().err
    assert probe.main(args + ["--smoke"]) == 0
    decision = json.loads((two / "merged-stage2" / "decision.json").read_text())
    assert decision["stage"] == 2 and decision["binding"] is True
    assert decision["outcome"] in ("GO-A", "GO-B", "STOP")
    summary = json.loads((two / "merged-stage2" / "summary.json").read_text())
    assert summary["episodes_total"] == 12 and summary["fatal_episodes"] == 6
    assert [n["census_root"] for n in summary["namespaces"]] == ["census-a", "census-b"]
    assert probe.main(args + ["--smoke"]) == 2  # create-only
    assert "exists" in capsys.readouterr().err


def test_pool_refusals(runners_fatal, tmp_path, capsys):
    cases = {
        "not_rerun": (("census-a", (1, 2), "STOP"), ("census-b", (11, 12), "STOP"), {}),
        "same_census": (("census-a", (1, 2), "RERUN"), ("census-a", (11, 12), "STOP"), {}),
        "same_seeds": (("census-a", (1, 2), "RERUN"), ("census-b", (1, 2), "STOP"), {}),
        "rule": (
            ("census-a", (1, 2), "RERUN"),
            ("census-b", (11, 12), "STOP"),
            {"decision_rule_sha256": "0" * 64},
        ),
    }
    expected = {
        "not_rerun": "only after a stage-1 RERUN",
        "same_census": "fresh census namespace",
        "same_seeds": "fresh census namespace",
        "rule": "decision rule differs",
    }
    for name, (first, second, plan) in cases.items():
        one, two = tmp_path / f"{name}-1", tmp_path / f"{name}-2"
        _pool_root(one, *first)
        _pool_root(two, *second, **plan)
        args = ["pool", "--root", str(two), "--stage1-root", str(one), "--smoke"]
        assert probe.main(args) == 2, name
        assert expected[name] in capsys.readouterr().err, name
        assert not (two / "merged-stage2").exists()
    lone = tmp_path / "lone"
    _write_plan(lone)
    assert probe.main(["pool", "--root", str(lone), "--stage1-root", str(one), "--smoke"]) == 2
    assert "merged/" in capsys.readouterr().err
    assert probe.main(["pool", "--root", str(one), "--stage1-root", str(one), "--smoke"]) == 2


# ---------------------------------------------------------------------------
# The shard loop, driven by stub runners (no episode, no slot, no pmset)
# ---------------------------------------------------------------------------
class _StubMonitor:
    state = {"ac_power": True, "lid_open": True, "safe": True, "t": 0.0}
    pauses, paused_seconds = 0, 0.0

    def wait_if_unsafe(self):
        pass

    def stop(self):
        pass


class _StubGuard:
    max_slowdown_backoffs = 2

    def __init__(self, ok=True):
        self.ok = ok
        self.checks = 0

    def config(self):
        return {"stub": True}

    def check(self):
        self.checks += 1
        return {"ok": self.ok, "reasons": [] if self.ok else ["stub_hot"], "readings": {}}

    def record_episode(self, key, seconds):
        pass

    def acknowledge_slowdown(self):
        pass


class _FakeSlot:
    name = "/fake/cpu-slot-3.lock"


class _StubRunner:
    script: dict = {}
    calls: list = []

    def __init__(self, spec, checkpoint, args):
        self.spec, self.checkpoint, self.args = spec, checkpoint, args
        self.branch_arrays = {"m": np.zeros(2, np.int32)}

    @classmethod
    def reset(cls, script=None):
        cls.script, cls.calls = dict(script or {}), []

    def run(self):
        key = self.spec["key"]
        _StubRunner.calls.append(key)
        behavior = _StubRunner.script.get(key, "ok")
        if behavior == "invalidate":  # another shard failed meanwhile
            probe.write_sentinel(self.args.root, {"key": "elsewhere"})
        self.checkpoint("point@1")
        result = _result(
            key, self.spec["mix"], self.spec["world_seed"], self.spec["population"], ok=True
        )
        if behavior == "fail":
            result["fidelity"] = {"F2": {"ok": False}, "ok": False}
        if behavior == "incomplete" and self.args.episode_cpu_seconds <= probe.EPISODE_CPU_SECONDS:
            result["flags"].update({"incomplete": True, "episode_cpu_capped": True})
        return result

    def _finish(self, result, ok):
        raise AssertionError("not used")


def _stub_shard_env(tmp_path, monkeypatch, keys, guard_ok=True):
    import contextlib

    from research.apex_safety_20260926 import dev_screen as ds

    monkeypatch.setattr(census, "on_ac_power", lambda: True)
    monkeypatch.setattr(census, "lid_open", lambda: True)
    for k, v in probe.REQUIRED_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(probe, "_git", lambda: {"commit": "abc", "dirty_paths": ""})
    monkeypatch.setattr(ds, "acquire_cpu_slots", lambda *a, **k: [_FakeSlot()])
    monkeypatch.setattr(ds, "release_cpu_slots", lambda handles: None)
    monkeypatch.setattr(probe, "configure_torch", lambda: {"intraop": 2, "interop": 1})
    monkeypatch.setattr(probe, "make_monitor", lambda args, log: _StubMonitor())
    guard = _StubGuard(guard_ok)
    monkeypatch.setattr(probe, "make_guard", lambda: guard)
    monkeypatch.setattr(probe, "load_runtime", lambda plan: {})
    monkeypatch.setattr(probe, "load_episode_inputs", lambda plan, spec: {})
    monkeypatch.setattr(engine, "hooks_installed", contextlib.nullcontext)
    monkeypatch.setattr(
        probe,
        "make_runner",
        lambda spec, runtime, arrays, args, monitor, log, checkpoint: _StubRunner(
            spec, checkpoint, args
        ),
    )
    population = [
        {
            "key": k,
            "population": k.split("-")[0],
            "mix": k.split("-")[1],
            "world_seed": int(k.split("-")[2]),
            "points": [],
            "d": 100 + 10 * i,
            "W": 400 + 10 * i,
            "s": 90,
        }
        for i, k in enumerate(keys)
    ]
    root = tmp_path / "root"
    _write_plan(
        root,
        smoke=False,
        population=population,
        assignment={k: 1 for k in keys},
        census_keys=[[m, 1] for m in ("frozen", "mixed", "scripted")],
    )
    _StubRunner.reset()
    return root, guard


KEYS3 = ["fatal-frozen-1", "fatal-mixed-1", "fatal-scripted-1"]


def _run(root, *extra):
    return probe.main(["run", "--root", str(root), "--shard", "1", *extra])


def test_shard_loop_fidelity_failure_invalidates_the_run(runners_fatal, tmp_path, monkeypatch):
    root, guard = _stub_shard_env(tmp_path, monkeypatch, KEYS3)
    _StubRunner.reset({"fatal-mixed-1": "fail"})
    assert _run(root) == 3
    episodes = root / "shard-1" / "episodes"
    assert (root / "INVALID.json").exists()
    assert _StubRunner.calls == ["fatal-frozen-1", "fatal-mixed-1"]  # stops at once
    assert not (episodes / "fatal-scripted-1.json").exists()
    assert not (root / "shard-1" / "summary.json").exists()
    assert guard.checks >= 4  # per-episode and per-point checks
    assert _run(root, "--resume") == 2  # the sentinel refuses
    (root / "INVALID.json").unlink()
    assert _run(root, "--resume") == 2  # the failed result alone refuses too
    assert _StubRunner.calls == ["fatal-frozen-1", "fatal-mixed-1"]
    assert probe.main(["merge", "--root", str(root)]) == 0  # an INVALID run merges as is
    assert json.loads((root / "merged" / "decision.json").read_text())["outcome"] == "INVALID"


def test_shard_loop_stops_when_another_shard_invalidated(runners_fatal, tmp_path, monkeypatch):
    root, _ = _stub_shard_env(tmp_path, monkeypatch, KEYS3)
    _StubRunner.reset({"fatal-frozen-1": "invalidate"})
    assert _run(root) == 3
    assert list((root / "shard-1" / "episodes").glob("*.json")) == []
    events = (root / "shard-1" / "events.jsonl").read_text()
    assert "stop_invalid" in events


def test_shard_loop_safety_stop_then_resume(runners_fatal, tmp_path, monkeypatch):
    root, guard = _stub_shard_env(tmp_path, monkeypatch, KEYS3, guard_ok=False)
    fast = ["--thermal-backoff-seconds", "0", "--thermal-max-backoffs", "0"]
    assert _run(root, *fast) == 4
    assert _StubRunner.calls == [] and not (root / "shard-1" / "summary.json").exists()
    assert _run(root, *fast) == 2  # started: needs --resume
    guard.ok = True
    assert _run(root, "--resume", *fast) == 0
    assert _StubRunner.calls == KEYS3
    assert (root / "shard-1" / "summary.json").exists()
    assert (root / "shard-1" / "intent-resume-1.json").exists()


def test_shard_lock_refuses_a_second_process(runners_fatal, tmp_path, monkeypatch):
    root, _ = _stub_shard_env(tmp_path, monkeypatch, KEYS3)
    handle = probe.lock_shard(root, 1)
    try:
        assert _run(root) == 2
        assert not (root / "shard-1").exists()
    finally:
        probe.unlock_shard(handle)
    assert _run(root) == 0


def test_needs_retry_flags():
    ok = {"fidelity": {"ok": True}}
    assert not probe.needs_retry({**ok, "flags": {}})
    for name in probe.RETRY_FLAGS:
        assert probe.needs_retry({**ok, "flags": {name: 1}}), name
    # a recursion error alone is deterministic: a retry would reproduce it
    assert not probe.needs_retry({**ok, "flags": {"incomplete": True, "recursion_errors": 1}})
    assert not probe.needs_retry({"fidelity": {"ok": False}, "flags": {"cpu_capped_branches": 2}})
    rows = [
        {"points": [{"branches": [{"stop_reason": "cpu_cap"}, {"stop_reason": "death"}]}]},
        {"points": [{"branches": [{"stop_reason": "window"}, {"stop_reason": "death"}]}]},
    ]
    assert probe.level1_capped_share(rows) == pytest.approx(0.25)


def test_merge_refuses_while_an_episode_needs_a_retry(runners_fatal, tmp_path, monkeypatch, capsys):
    root, _ = _stub_shard_env(tmp_path, monkeypatch, KEYS3)
    assert _run(root) == 0
    episodes = root / "shard-1" / "episodes"
    capped = _result("fatal-mixed-1", "mixed", 1)
    capped["flags"]["open_entry_cpu_capped_branches"] = 1
    probe.write_once_json(episodes / "fatal-mixed-1.attempt-2.json", capped)
    assert probe.main(["merge", "--root", str(root)]) == 2
    err = capsys.readouterr().err
    assert "episodes needing a retry ['fatal-mixed-1']" in err
    assert '"open_entry_cpu_capped_branches": 1' in err
    assert not (root / "merged").exists()
    assert probe.main(["merge", "--root", str(root), "--partial"]) == 0
    summary = json.loads((root / "merged-partial-1" / "summary.json").read_text())
    assert set(summary["episodes_needing_retry"]) == {"fatal-mixed-1"}
    # a level-1 capped share above 1% also refuses
    share = _result("fatal-mixed-1", "mixed", 1)
    share["points"][0]["branches"][0]["stop_reason"] = "cpu_cap"
    share["flags"]["cpu_capped_branches"] = 0  # even if the flag were missing
    probe.write_once_json(episodes / "fatal-mixed-1.attempt-3.json", share)
    assert probe.main(["merge", "--root", str(root)]) == 2
    assert "CPU-capped share" in capsys.readouterr().err
    # recursion errors are named with the code-fix note
    rec = _result("fatal-mixed-1", "mixed", 1)
    rec["flags"].update({"incomplete": True, "recursion_errors": 1})
    probe.write_once_json(episodes / "fatal-mixed-1.attempt-4.json", rec)
    assert probe.main(["merge", "--root", str(root)]) == 2
    assert "new plan" in capsys.readouterr().err


def test_retry_incomplete_and_merge_completeness(runners_fatal, tmp_path, monkeypatch):
    root, _ = _stub_shard_env(tmp_path, monkeypatch, KEYS3)
    _StubRunner.reset({"fatal-mixed-1": "incomplete"})
    assert probe.main(["merge", "--root", str(root)]) == 2  # nothing finished yet
    assert _run(root) == 0
    assert probe.main(["merge", "--root", str(root)]) == 2  # an incomplete episode
    assert not (root / "merged").exists()
    assert probe.main(["merge", "--root", str(root), "--partial"]) == 0
    partial = json.loads((root / "merged-partial-1" / "decision.json").read_text())
    assert partial["outcome"] == "INCOMPLETE"
    assert _run(root, "--retry-incomplete", "--episode-cpu-seconds", "100") == 2  # lower cap
    _StubRunner.reset({"fatal-mixed-1": "incomplete"})
    assert _run(root, "--retry-incomplete", "--episode-cpu-seconds", "14400") == 0
    assert _StubRunner.calls == ["fatal-mixed-1"]  # only the incomplete episode
    episodes = root / "shard-1" / "episodes"
    assert (episodes / "fatal-mixed-1.attempt-2.json").exists()
    assert (root / "shard-1" / "intent-retry-1.json").exists()
    assert probe.latest_attempt(episodes, "fatal-mixed-1")[0] == 2
    assert probe.parse_result_name(episodes / "fatal-mixed-1.attempt-2.json") == (
        "fatal-mixed-1",
        2,
    )
    _StubRunner.reset()
    assert _run(root, "--retry-incomplete", "--episode-cpu-seconds", "14400") == 0
    assert _StubRunner.calls == []  # nothing left to retry
    assert probe.main(["merge", "--root", str(root)]) == 0
    summary = json.loads((root / "merged" / "summary.json").read_text())
    assert summary["attempts_used"] == {"fatal-mixed-1": 2}
    assert summary["decision"]["outcome"] != "INCOMPLETE"
    assert summary["incomplete_episodes"] == []
    assert probe.main(["merge", "--root", str(root)]) == 2  # merged/ is create-only


# ---------------------------------------------------------------------------
# Recursion anchors and errors, F2 (constructed paths; runners fatal)
# ---------------------------------------------------------------------------
def _bare_runner(frames, reasons):
    spec = {"population": "fatal", "key": "fatal-frozen-1"}
    arrays = {
        "alive_post": np.ones(5000, bool),
        "mass_post": np.full(5000, 10),
        "dec_frame": np.asarray(frames),
        "dec_reason": np.asarray(reasons),
    }
    return probe.EpisodeRunner(spec, None, arrays)


def _lineage():
    """Original: no_spacious from frame 81, dies at loop 99. Child forks at 90, stays in
    no_spacious and dies at loop 129 with more mass."""
    frames = np.arange(1, 101)
    reasons = np.where(frames >= 81, NS, KEPT)
    runner = _bare_runner(frames, reasons)
    ma = runner.orig_ma.copy()
    ma[99:] = 0
    runner.orig_ma = ma
    original = probe.Path_({}, ma, 99, frames, reasons, True)
    runner.paths[()] = original
    own_f = np.arange(90, 131)
    child_ma = ma.copy()
    child_ma[89:130] = 20
    child = probe.Path_(
        {90: 2}, child_ma, 129, own_f, np.full(own_f.size, NS), True, original, log_from=90
    )
    runner.paths[child.key] = child
    return runner, original, child


def test_recursion_anchor_uses_the_full_lineage(runners_fatal):
    runner, original, child = _lineage()
    anchor = runner.recursion_anchor(child)
    # the child's own log starts at its fork (90); the true streak began at 81
    assert anchor["no_spacious"] and anchor["s"] == 81 and anchor["streak_length"] == 50
    assert anchor["censored"] is False
    frames, _ = runner.full_log(child)
    assert frames[0] == 1 and frames[-1] == 130 and np.all(np.diff(frames) == 1)
    broken = probe.Path_(
        {90: 2}, child.ma, 140, child.log_frames, child.log_reasons, True, original, 90
    )
    with pytest.raises(engine.FidelityError):
        runner.recursion_anchor(broken)  # its log does not end at its death


def test_recursion_stops_on_a_death_not_in_no_spacious(runners_fatal):
    runner, original, child = _lineage()
    reasons = child.log_reasons.copy()
    reasons[-1] = KEPT  # e.g. a head-on death after v8 kept its action
    kept = probe.Path_({90: 2}, child.ma, 129, child.log_frames, reasons, True, original, 90)
    nxt, step = runner._recurse_once(kept, "in_streak", 2, base=None)
    assert nxt is None and step["stop"] == "death_not_in_no_spacious"
    assert step["death_reason"] == "kept"
    runner.paths[kept.key] = kept
    pts = {p["label"]: p for p in an.branch_points(82, 100)}
    point = _point(pts["streak_+8"], [0.0] * 6, [_branch(2, kept.mi, False)])
    out = runner.recursive_oracle("in_streak", [point], base=None)
    assert out["stopped"] == "death_not_in_no_spacious" and len(out["chain"]) == 1
    gain = kept.mi - original.mi
    assert out["gain"] == pytest.approx(gain)
    assert out["gain_by_depth"] == {str(k): pytest.approx(gain) for k in (1, 2, 3, 4)}
    assert runner.recursion_errors == []


def test_recursion_errors_are_flagged_and_stops_pass_through(runners_fatal, monkeypatch):
    runner, original, child = _lineage()
    pts = {p["label"]: p for p in an.branch_points(82, 100)}
    point = _point(pts["streak_+8"], [0.0] * 6, [_branch(2, child.mi, False)])

    def boom(*_a, **_k):
        raise ValueError("unexpected")

    monkeypatch.setattr(runner, "_recurse_once", boom)
    out = runner.recursive_oracle("all", [point], base=None)
    assert out["stopped"] == "error" and "ValueError" in out["error"]
    assert out["gain"] == pytest.approx(child.mi - original.mi)
    flags = runner._finish({"fidelity": {}, "points": []}, ok=True)["flags"]
    assert flags["incomplete"] and flags["recursion_errors"] == 1
    for exc in (engine.FidelityError("x"), probe.SafetyStop("x"), probe.RunInvalidated("x")):

        def stop(*_a, exc=exc, **_k):
            raise exc

        monkeypatch.setattr(runner, "_recurse_once", stop)
        with pytest.raises(type(exc)):
            runner.recursive_oracle("all", [point], base=None)


def _ctx_from(t_start, alive, mass, death_cause=None, stop="death"):
    ctx = engine.RunContext(t_start=t_start, stop_t=t_start + len(alive) - 1)
    ctx.alive, ctx.mass = list(alive), list(mass)
    ctx.head = [(i, 0) for i in range(t_start, t_start + len(alive))]
    ctx.digests = [f"d{i}" for i in range(t_start, t_start + len(alive))]
    ctx.next_t = t_start + len(alive)
    ctx.stop_reason = stop
    ctx.death_t = ctx.t_stop if not alive[-1] else None
    ctx.death_cause = death_cause
    frames = list(range(t_start + 1, t_start + len(alive) + 1))
    ctx.decisions = {k: list(frames) if k == "frame" else [0] * len(frames) for k in ctx.decisions}
    return ctx


def test_f2_mismatch_checks_death_cause_and_mass():
    alive = [True] * 12 + [False]
    base = _ctx_from(0, alive, [10] * 13, death_cause=1)
    keep = _ctx_from(9, alive[9:], [10] * 4, death_cause=1)
    assert probe.f2_mismatch(keep, base, 10) is None
    other_cause = _ctx_from(9, alive[9:], [10] * 4, death_cause=2)
    assert "death" in probe.f2_mismatch(other_cause, base, 10)
    heavier = _ctx_from(9, alive[9:], [10, 10, 11, 10], death_cause=1)
    assert probe.f2_mismatch(heavier, base, 10) == "t=11 trajectory"
    later = _ctx_from(9, [True] * 4, [10] * 4, stop="window")
    assert probe.f2_mismatch(later, base, 10).startswith("stop")


# ---------------------------------------------------------------------------
# Override hook, run context, snapshots (constructed worlds; no episode)
# ---------------------------------------------------------------------------
def _hook_call(world, q, mask, ctx=None):
    spec = SafetyVetoSpec("v8", 8.0)
    sim = batch_worlds([world])
    sim.frame[:] = 7
    policy = simd_hook(spec)
    roster = live_roster(world)
    policy.runtime.counts = np.array([live_counts(roster[0], roster)], dtype=np.int64)
    masked, m, b = masked_row(q, mask)
    if ctx is not None:
        sim._oracle_ctx = ctx
    args = (
        sim,
        np.array([[0, 0]]),
        torch.tensor([masked], dtype=torch.float32),
        np.array([m]),
        np.array([b]),
    )
    return policy._apply_veto(*args), b


def test_hook_logs_and_overrides(v2_world):
    q = [0.5, 1.0, 0.2, 0.1, 0.9, 0.0]
    world = head_on_world(gap=30)
    plain, base = _hook_call(world, q, ALL)
    with engine.hooks_installed():
        same, _ = _hook_call(world, q, ALL)  # no context: original behavior
        ctx = engine.RunContext(
            t_start=0,
            stop_t=10,
            overrides={7: 4},
            feature_frames=[7],
            feature_fn=features.decision_features,
        )
        forced, _ = _hook_call(world, q, ALL, ctx)
        bad = engine.RunContext(t_start=0, stop_t=10, overrides={7: 3})
        with pytest.raises(engine.FidelityError):
            _hook_call(world, q, [True, True, True, False, True, True], bad)
        other = engine.RunContext(t_start=0, stop_t=10, overrides={8: 4})
        unforced, _ = _hook_call(world, q, ALL, other)
    assert same.tolist() == plain.tolist() == unforced.tolist()
    assert forced.tolist() == [4] and ctx.forced_applied == {7: 4}
    assert ctx.decisions == {
        "frame": [7],
        "reason": [KEPT],
        "base": [base],
        "final": [int(plain[0])],
        "applied": [4],
    }
    record = ctx.points[7]
    assert record["final"] == int(plain[0]) and record["mask"] == ALL
    feats = record["features"]
    assert feats["q_rank"][1] == 1 and len(feats["door_slack"]) == 6
    assert feats["door_slack"][1] > features.DOOR_NONE  # open board ahead
    assert other.forced_applied == {}


def test_census_capture_and_probe_hook_record_the_same_decision(v2_world):
    """The open_entry anchor compares a probe hook record with a census-format record
    (``capture_decisions`` -> ``pack_census_window`` -> ``unpack_census_window`` ->
    ``decision_from_snap``). One decision sent through both must agree field for field."""
    from research.oracle_rescue_20261004 import build_open_entry as boe

    q = [0.5, 1.0, 0.2, 0.1, 0.9, 0.0]
    mask = [True, True, True, False, True, True]
    recorder = census.CensusRecorder(envs=1, horizon=16)
    ctx = engine.RunContext(t_start=0, stop_t=10, feature_frames=[7])
    with engine.hooks_installed():
        with census.census_capture(recorder):
            _hook_call(pocket_world(), q, mask, ctx)
    record = ctx.points[7]
    snaps = census.unpack_census_window(census.pack_census_window(list(recorder.buffers[0])))
    assert len(snaps) == 1
    frozen = boe.decision_from_snap(snaps[0])
    assert frozen["frame"] == record["frame"] == 7
    assert probe.open_entry_anchor_problems(record, frozen) == []
    assert recorder.decisions[0]["reason"] == [record["reason"]]
    # and a one-ulp change of one Q value is caught
    nudged = {**frozen, "q": list(frozen["q"])}
    nudged["q"][1] = float(np.nextafter(np.float32(nudged["q"][1]), np.float32(2.0)))
    assert probe.open_entry_anchor_problems(record, nudged)[0].startswith("q")


def test_hooks_restore_and_refuse_reentry(v2_world):
    from src.simd_env import eval_engine
    from src.simd_env.vector61_policy import Vector61SimdPolicy

    apply, dispatch = Vector61SimdPolicy.__dict__["_apply_veto"], eval_engine._dispatch_actions
    with pytest.raises(ValueError):
        with engine.hooks_installed():
            with pytest.raises(RuntimeError):
                with engine.hooks_installed():
                    pass
            raise ValueError("boom")
    assert Vector61SimdPolicy.__dict__["_apply_veto"] is apply
    assert eval_engine._dispatch_actions is dispatch


def test_features_on_a_boxed_hero(v2_world):
    q = [0.1, 1.0, 0.2, 0.0, 0.5, 0.0]
    with engine.hooks_installed():
        ctx = engine.RunContext(
            t_start=0, stop_t=10, feature_frames=[7], feature_fn=features.decision_features
        )
        _hook_call(boxed_world(), q, ALL, ctx)
    record = ctx.points[7]
    assert record["reason_name"] == "no_spacious"
    feats = record["features"]
    assert all(s == features.DOOR_NONE for s in feats["door_slack"])  # sealed box
    assert all(a <= 49 for a in feats["v7_area"])
    for k in features.V9_KS:
        assert all(x <= y + 1e-9 for x, y in zip(feats[f"v9_soft_k{k}"], feats["v7_area"]))
    pocket = engine.RunContext(
        t_start=0, stop_t=10, feature_frames=[7], feature_fn=features.decision_features
    )
    with engine.hooks_installed():
        _hook_call(pocket_world(), [1.0, 0.5, 0.0, -1.0, -1.0, -1.0], ALL, pocket)
    slack = pocket.points[7]["features"]["door_slack"]
    assert slack[1] > features.DOOR_NONE and slack[2] > features.DOOR_NONE


def test_static_components():
    walls = np.zeros((5, 4), bool)
    walls[2, :] = True
    sizes = features.static_components(walls)
    assert sizes[0, 0] == 8 and sizes[4, 3] == 8 and sizes[2, 1] == 0


class _FakeSim:
    def __init__(self):
        self.alive = np.ones((1, 2), bool)
        self.length = np.array([[5, 7]])
        self.bodies = np.zeros((1, 2, 4, 2), np.int64)
        self.head_ptr = np.zeros((1, 2), np.int64)
        self.frame = np.zeros(1, np.int64)
        self.direction = np.zeros((1, 2), np.int64)
        self.boost_frames = np.zeros((1, 2), np.int64)
        self.seg_count = np.ones((1, 2), np.int64)
        self.food_cells = [[(1, 1)]]

    def heads(self):
        return self.bodies[:, :, 0]

    def get_death_cause(self):
        return np.array([[2, 0]])


def test_run_context_stops_and_snapshots(monkeypatch):
    sim = _FakeSim()
    ctx = engine.RunContext(t_start=3, stop_t=5, snapshot_frames=[6], digest=True)
    ctx.world = (sim, object(), [], [])
    monkeypatch.setattr(engine, "snapshot_world", lambda world: "snap")
    assert ctx.after_frame(sim, 3) is engine.CONTINUE
    assert ctx.after_frame(sim, 4) is engine.CONTINUE and ctx.snapshots == {6: "snap"}
    assert ctx.after_frame(sim, 5) is engine.STOP and ctx.stop_reason == "window"
    with pytest.raises(engine.FidelityError):
        ctx.after_frame(sim, 9)
    dead = engine.RunContext(t_start=0, stop_t=50)
    sim.alive[0, 0] = False
    assert dead.after_frame(sim, 0) is engine.STOP
    assert (dead.death_t, dead.death_cause, dead.stop_reason) == (0, 2, "death")
    capped = engine.RunContext(t_start=0, stop_t=50, cpu_cap=-1.0)
    sim.alive[0, 0] = True
    assert capped.after_frame(sim, 0) is engine.STOP and capped.stop_reason == "cpu_cap"


def test_frame_digest_tracks_state():
    sim = _FakeSim()
    a = engine.frame_digest(sim)
    sim.food_cells[0].append((2, 2))
    b = engine.frame_digest(sim)
    sim.length[0, 1] = 8
    assert len({a, b, engine.frame_digest(sim)}) == 3


def test_snapshot_shares_networks_and_copies_state():
    net = torch.nn.Linear(2, 2)

    class Policy:
        def __init__(self):
            self.network, self._torch, self.live_vetoes, self.runtime = net, torch, {}, None

    sim = _FakeSim()
    sim._oracle_ctx = object()
    runtime = type("R", (), {})()
    runtime.memory = np.zeros(3)
    hero = Policy()
    hero.runtime = runtime
    world = (sim, runtime, [hero], [[hero]])
    snap = engine.snapshot_world(world)
    copy1, copy2 = engine.clone(snap), engine.clone(snap)
    assert copy1[0] is not sim and copy1[0] is not copy2[0]
    assert copy1[0]._oracle_ctx is None
    assert copy1[2][0].network is net and copy1[2][0]._torch is torch
    assert copy1[2][0] is copy1[3][0][0]  # sharing inside the world is preserved
    assert copy1[2][0].runtime is copy1[1]
    copy1[0].length[0, 0] = 99
    assert sim.length[0, 0] == 5 and engine.clone(snap)[0].length[0, 0] == 5


def test_state_digest_ignores_wall_clock():
    class Hook:
        def __init__(self, seconds):
            self.seconds = seconds

        def record(self):
            return {"counters": {"decisions": 3}}

        def diagnostics_record(self):
            return {"apply_seconds_total": self.seconds, "kept": 3, "v7": {"x_seconds": 1.0}}

    class Policy:
        def __init__(self, seconds):
            self.live_vetoes = {0: Hook(seconds)}

    runtime = type("R", (), {})()
    runtime.memory = np.zeros(2)
    a = engine.state_digest((_FakeSim(), runtime, [Policy(0.1)], []))
    b = engine.state_digest((_FakeSim(), runtime, [Policy(9.9)], []))
    sim = _FakeSim()
    sim.boost_frames[0, 0] = 1
    c = engine.state_digest((sim, runtime, [Policy(0.1)], []))
    assert a == b != c


# ---------------------------------------------------------------------------
# Tiny-world integration (plays episodes; opt-in)
# ---------------------------------------------------------------------------
tiny = pytest.mark.skipif(
    os.environ.get("SNAKE_ORACLE_TINY_ROLLOUT") != "1",
    reason="plays tiny SIMD episodes; set SNAKE_ORACLE_TINY_ROLLOUT=1",
)


@tiny
def test_tiny_world_fork_equals_replay(setup_config, tmp_path):
    from src.core.config_loader import load_and_initialize_config
    from src.model.apex_network import ApexNetwork
    from src.simd_env import eval_engine as ee
    from tests.test_simd_vector61_policy import TINY_YAML, _profile, _tiny_rosters

    cfg = tmp_path / "tiny_v61.yaml"
    cfg.write_text(TINY_YAML)
    load_and_initialize_config(str(cfg))

    def make(name, seed):
        torch.manual_seed(seed)
        net = ApexNetwork(input_size=61, hidden_size=32, output_size=6)
        with torch.no_grad():
            for param in net.parameters():
                param.mul_(3.0)
        path = tmp_path / f"{name}.pth"
        torch.save({"dqn_state_dict": net.state_dict(), "input_size": 61, "hidden_size": 32}, path)
        return ("checkpoint", str(path))

    frames = 1500
    profile = _profile(frames)
    seeds = tuple(range(3, 15))
    hero, rosters = _tiny_rosters(make, seeds)
    checked = 0
    open_entry_checked = 0
    with engine.hooks_installed():
        for seed in seeds:
            world = engine.WorldSpec("tiny", seed, hero, tuple(rosters[seed]), profile, frames)
            base = engine.RunContext(t_start=0, stop_t=frames - 1)
            engine.replay(world, base)
            if base.death_t is None or base.death_t < 12:
                continue
            plain = ee.run_simd_eval(
                hero,
                rosters[seed],
                frames,
                [seed],
                profile=profile,
                opponent_specs_by_world={seed: rosters[seed]},
                mix_id="tiny",
                vector61=True,
                hero_safety_veto="v8",
                hero_safety_veto_lambda=8.0,
            )[0]
            traj = base.trajectory()
            mi = float(np.where(traj["alive"], traj["mass"], 0).sum()) / frames
            assert mi == pytest.approx(plain["mass_integral"], abs=1e-9)
            d = base.death_t
            frames_d, reasons = base.decisions["frame"], base.decisions["reason"]
            s = (
                frames_d[-1] - 2
                if reasons[-1] != NS
                else an.streak_start_from_reasons(frames_d, reasons, NS)[0]
            )
            points = [p for p in an.branch_points(s, d + 1, deltas=(16, 4)) if p["frame"] >= 2]
            arrays = {
                "alive_post": np.concatenate([traj["alive"], np.zeros(frames - d - 1, bool)]),
                "mass_post": np.concatenate([traj["mass"], np.zeros(frames - d - 1, np.int64)]),
                "dec_frame": np.asarray(frames_d),
                "dec_reason": np.asarray(reasons),
            }
            # A2 open_entry point: off the level-1 grid in the first world, shared with the
            # streak start (delta_0) in the second. Its frozen record is read from a short
            # replay, as the census windows were recorded from the census run.
            point_frames = {int(p["frame"]) for p in points}
            if checked == 0:
                candidates = [f for f in range(s - 3, 1, -1) if f not in point_frames]
            else:
                candidates = [int(s)]
            oe_record = None
            for oe_frame in candidates[:40]:
                probe_ctx = engine.RunContext(
                    t_start=0,
                    stop_t=oe_frame - 1,
                    feature_frames=[oe_frame],
                    feature_fn=features.decision_features,
                )
                engine.replay(world, probe_ctx)
                rec = probe_ctx.points.get(oe_frame)
                if rec is not None and probe.legal_alternatives(rec):
                    oe_record = rec
                    break
            open_entry = None
            if oe_record is not None:
                alts = probe.legal_alternatives(oe_record)
                feats = oe_record["features"]
                open_entry = {
                    "class": "decisive",
                    "frame": oe_frame,
                    "before_death": d + 1 - oe_frame,
                    "decision": {k: oe_record[k] for k in probe.OPEN_ENTRY_RECORD_FIELDS},
                    "areas": [
                        int(feats["v7_area"][a]) if oe_record["mask"][a] else -1 for a in range(6)
                    ],
                    "cap": int(feats["v7_cap"]),
                    "open_actions": [alts[0]],
                    "open_only_in_other_mode": False,
                }
            spec = {
                "key": f"fatal-tiny-{seed}",
                "population": "fatal",
                "mix": "tiny",
                "world_seed": seed,
                "d": d,
                "F": d + 1,
                "s": s,
                "e": None,
                "W": min(d + 300, frames - 1),
                "streak_length": 1,
                "cause": plain["probes"]["death_cause"],
                "original_mi": plain["mass_integral"],
                "points": points,
                "episode_death_t": d,
                "open_entry": open_entry,
            }
            old_h = probe.HORIZON
            probe.HORIZON = frames
            try:
                runner = probe.EpisodeRunner(
                    spec, world, arrays, max_recursive=1, feature_fn=features.decision_features
                )
                result = runner.run()
            finally:
                probe.HORIZON = old_h
            fid = result["fidelity"]
            assert fid["ok"], json.dumps(fid, default=str)
            assert fid["F3"]["checked"] == 1 and fid["F2"]["checked"] == len(points)
            assert "open_entry_anchor" not in fid["F1"]  # A2 revision: not part of F1
            assert result["flags"]["level1_branches"] > 0 and not result["flags"]["incomplete"]
            if open_entry is not None:
                open_entry_checked += 1
                block = result["open_entry"]
                assert block["anchor"] == {"frame": oe_frame, "problems": [], "reproduced": True}
                assert block["reproduced"] and not result["flags"]["open_entry_not_reproduced"]
                assert block["frame"] == oe_frame and block["complete"]
                assert [b["action"] for b in block["branches"]] == probe.legal_alternatives(
                    oe_record
                )
                for branch in block["branches"]:
                    assert branch["exact"] and branch["stop_reason"] in ("death", "window")
                    assert branch["death_t"] is not None or branch["t_stop"] == frames - 1
                    assert branch["open"] == (branch["action"] == open_entry["open_actions"][0])
                if checked == 0:
                    assert block["shared_label"] is None and block["keep"]["identical"]
                    assert not any(b["shared"] for b in block["branches"])
                    assert fid["F2"]["open_entry_checked"] == 1
                else:
                    assert block["shared_label"] == "delta_0" and block["keep"] is None
                    assert all(b["shared"] for b in block["branches"])
                    assert fid["F2"]["open_entry_checked"] == 0
                assert result["flags"]["open_entry_branches"] == len(block["branches"])
                assert not result["flags"]["open_entry_incomplete"]
                assert not probe.needs_retry(result)
                # the binding level-1 results do not contain the open_entry point
                assert all(p["label"] != "open_entry" for p in result["points"])
                # an anchor that does not reproduce is excluded and reported (A2 revision):
                # no open_entry branch, no keep fork; F1 and the binding results unchanged
                wrong = json.loads(json.dumps(open_entry))
                wrong["decision"]["final"] = probe.legal_alternatives(oe_record)[0]
                probe.HORIZON = frames
                try:
                    bad = probe.EpisodeRunner(
                        {**spec, "open_entry": wrong},
                        world,
                        arrays,
                        max_recursive=1,
                        feature_fn=features.decision_features,
                    ).run()
                finally:
                    probe.HORIZON = old_h
                assert bad["fidelity"]["ok"] and bad["fidelity"]["F1"] == fid["F1"]
                excluded = bad["open_entry"]
                assert excluded["reproduced"] is False and excluded["branches"] == []
                assert excluded["keep"] is None and excluded["anchor"]["problems"]
                assert excluded["anchor"]["problems"][0].startswith("final")
                assert bad["flags"]["open_entry_not_reproduced"] and not probe.needs_retry(bad)
                assert bad["fidelity"]["F2"]["open_entry_checked"] == 0
                assert bad["flags"]["open_entry_branches"] == 0

                def outcomes(res):  # the binding level-1 and recursive results (no timings)
                    rows = [
                        (p["frame"], b["action"], b["t_stop"], b["death_t"], b["mi"])
                        for p in res["points"]
                        for b in p["branches"]
                    ]
                    return rows, {k: v["gain"] for k, v in res["recursion"].items()}

                assert outcomes(bad) == outcomes(result)
                assert an.open_entry_summary([bad])["not_reproduced"][0]["key"] == spec["key"]
            assert sum(b.get("f3", False) for p in result["points"] for b in p["branches"]) == 1
            for rec in result["recursion"].values():
                assert set(rec["gain_by_depth"]) == {"1", "2"}  # max_recursive=1
                assert rec["stopped"] != "error", rec
                for step in rec["steps"]:
                    assert step["no_spacious"] or step["stop"] == "death_not_in_no_spacious"
            # A placebo-style window on the same world (its 300-frame window may cross the
            # hero's death, which exercises the placebo F1 death branch too).
            s_p = max(20, d // 2)
            placebo_spec = {
                **spec,
                "key": f"placebo-tiny-{seed}-s{s_p}",
                "population": "placebo",
                "d": None,
                "F": None,
                "s": s_p,
                "e": s_p + 4,
                "W": min(s_p + 3 + 300, frames - 1),
                "cause": None,
                "points": an.branch_points(s_p, s_p + 4, deltas=(8,)),
                "open_entry": None,
            }
            probe.HORIZON = frames
            try:
                placebo = probe.EpisodeRunner(
                    placebo_spec, world, arrays, feature_fn=features.decision_features
                ).run()
            finally:
                probe.HORIZON = old_h
            assert placebo["fidelity"]["ok"], json.dumps(placebo["fidelity"], default=str)
            assert "recursion" not in placebo
            for point in placebo["points"]:
                for branch in point["branches"]:
                    # A1: every placebo alternative runs to the horizon or death (exact)
                    assert branch["exact"] and branch["stop_reason"] in ("death", "window")
                    assert branch["death_t"] is not None or branch["t_stop"] == frames - 1
            summary = an.summarize(
                [json.loads(json.dumps(result))],
                [json.loads(json.dumps(placebo))],
                [("tiny", seed)],
                fidelity_ok=True,
                provenance_ok=True,
                missing_episodes=0,
            )
            json.dumps(summary, allow_nan=False)
            if open_entry is not None:
                assert summary["open_entry"]["by_class"]["decisive"]["deaths"] == 1
                assert placebo["flags"]["open_entry_branches"] == 0
            checked += 1
            if checked >= 2:
                break
    assert checked >= 1
    assert open_entry_checked >= 1  # the A2 open_entry path was exercised
