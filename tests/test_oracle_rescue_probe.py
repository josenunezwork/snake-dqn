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

    monkeypatch.setattr(ee, "run_simd_eval", boom)
    monkeypatch.setattr(te, "rollout", boom)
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


def test_redeath_fraction():
    ep = _episode()
    # in-streak avoiders: delta_0 (3 branches, one re-death) and streak_+4 (2 branches)
    assert an.episode_redeath(ep, "in_streak") == pytest.approx(1 / 5)
    none = _episode()
    for p in none["points"]:
        for b in p["branches"]:
            b["avoid"] = False
    assert an.episode_redeath(none, "all") is None


def test_cluster_bootstrap_and_mde():
    keys = [(m, s) for s in (1, 2, 3, 4) for m in ("frozen", "mixed", "scripted")]
    vals = {("frozen", 1): 12.0, ("mixed", 3): 24.0}
    out = an.cluster_bootstrap_mean(vals, keys, b=500, seed=7)
    assert out["mean"] == pytest.approx(36.0 / 12)
    assert out["lower95"] <= out["mean"] <= out["upper95"]
    assert out == an.cluster_bootstrap_mean(vals, keys, b=500, seed=7)
    assert an.c_final(249) == pytest.approx(2.1734446, abs=1e-6)
    assert an.mde(130.0, boundary=2.1734446) == pytest.approx(
        (2.1734446 + 0.841621) * 130 / math.sqrt(249)
    )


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


def _decide(**overrides):
    base = dict(
        fidelity_ok=True,
        provenance_ok=True,
        missing_episodes=0,
        episode_cpu_capped=0,
        capped_share=0.0,
        g_in_streak=5.0,
        g_delta_le_32=15.0,
        upper_in_streak=12.0,
        upper_delta_le_32=30.0,
        mde_probe=4.0,
        r300=0.3,
    )
    base.update(overrides)
    return an.decide(**base)["outcome"]


def test_decision_rule_order():
    assert _decide() == "RERUN"
    assert _decide(fidelity_ok=False, g_in_streak=99.0) == "INVALID"
    assert _decide(provenance_ok=False) == "INVALID"
    assert _decide(missing_episodes=1) == "INCOMPLETE"
    assert _decide(episode_cpu_capped=1) == "INCOMPLETE"
    assert _decide(capped_share=0.011) == "INCOMPLETE"
    assert _decide(capped_share=0.01) == "RERUN"
    assert _decide(g_in_streak=20.0, mde_probe=10.0, upper_in_streak=40.0) == "GO-A"
    assert _decide(g_in_streak=20.0, mde_probe=10.01, upper_in_streak=40.0) == "RERUN"
    assert _decide(g_in_streak=25.0, mde_probe=5.0, upper_in_streak=40.0, r300=0.5) == "STOP"
    assert _decide(g_in_streak=25.0, mde_probe=5.0, upper_in_streak=40.0, r300=None) == "RERUN"
    assert _decide(g_delta_le_32=50.0, upper_delta_le_32=80.0, r300=0.9) == "GO-B"
    assert _decide(upper_in_streak=9.9, upper_delta_le_32=24.9) == "STOP"
    assert _decide(upper_in_streak=9.9, upper_delta_le_32=25.0) == "RERUN"
    assert _decide(r300=0.5) == "STOP"
    assert _decide(r300=None) == "RERUN"


def test_readme_rule_matches_constants():
    text = probe.decision_rule_text()
    for token in (
        "`G_in_streak >= +20`",
        "`G_in_streak >= 2 * MDE_probe`",
        "`R300 < 0.50`",
        "`G_delta_le_32 >= +50`",
        "`upper95(G_in_streak) < +10`",
        "`upper95(G_delta_le_32) < +25`",
        "`R300 >= 0.50`",
        "B = 10000",
        "default_rng(20261004)",
        "sequential_gate_plan(249)",
        "z_0.80 = 0.841621",
        "more than 1% of level-1 branches",
        "at most 3 recursive rescues",
    ):
        assert token in text, token
    assert (an.GO_A_MIN_GAIN, an.GO_A_MDE_MULTIPLE, an.GO_B_MIN_GAIN) == (20.0, 2.0, 50.0)
    assert (an.STOP_IN_STREAK_UPPER, an.STOP_DELTA32_UPPER, an.REDEATH_LIMIT) == (10.0, 25.0, 0.5)
    assert (an.BOOTSTRAP_B, an.BOOTSTRAP_SEED, an.N_GATE) == (10_000, 20261004, 249)
    assert (an.MAX_CAPPED_SHARE, an.MAX_RECURSIVE_RESCUES, an.POWER_Z) == (0.01, 3, 0.841621)
    order = [m.group(1) for m in re.finditer(r"^\d\. `([A-Z-]+)`", text, re.M)]
    assert order == ["INVALID", "INCOMPLETE", "GO-A", "GO-B", "STOP"]
    assert "Otherwise `RERUN`" in text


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
    out = an.summarize(
        fatal, [], keys, fidelity_ok=True, provenance_ok=True, missing_episodes=0, boundary=2.17
    )
    assert out["G"]["all"]["best_l1"]["pooled"]["mean"] == pytest.approx((40.0 + 10.0) / 6)
    assert out["decision"]["outcome"] in an.OUTCOMES
    assert out["G"]["in_streak"]["episodes_any_rescue"] == 2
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
    assert probe.main(["run", "--root", str(root), "--shard", "1", "--smoke"]) == 2  # exists
    assert probe.main(["plan", "--root", str(root)]) == 2  # plan.json exists


def test_real_run_refuses_a_dirty_tree_or_another_commit(runners_fatal, tmp_path, monkeypatch):
    monkeypatch.setattr(census, "on_ac_power", lambda: True)
    monkeypatch.setattr(census, "lid_open", lambda: True)
    root = tmp_path / "root"
    _write_plan(root, smoke=False)
    monkeypatch.setattr(probe, "_git", lambda: {"commit": "abc", "dirty_paths": "M x"})
    args = probe.parse_args(["run", "--root", str(root), "--shard", "1"])
    assert "dirty" in probe.run_refusal(args, probe.load_plan(root))
    monkeypatch.setattr(probe, "_git", lambda: {"commit": "def", "dirty_paths": ""})
    assert "HEAD differs" in probe.run_refusal(args, probe.load_plan(root))


def _result(key, mix, seed, population="fatal", ok=True):
    ep = _episode(mix, seed)
    ep.update(
        {
            "key": key,
            "population": population,
            "fidelity": {"F1": {"ok": ok}, "ok": ok},
            "flags": {"episode_cpu_capped": False},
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
            assert result["flags"]["level1_branches"] > 0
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
                    assert branch["exact"] == (branch["death_t"] is not None)
            summary = an.summarize(
                [json.loads(json.dumps(result))],
                [json.loads(json.dumps(placebo))],
                [("tiny", seed)],
                fidelity_ok=True,
                provenance_ok=True,
                missing_episodes=0,
            )
            json.dumps(summary, allow_nan=False)
            checked += 1
            if checked >= 2:
                break
    assert checked >= 1
