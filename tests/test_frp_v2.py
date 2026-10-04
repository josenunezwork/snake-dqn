"""research/frp_v2_20261004: FRP-v2 Stage 0 package (pure logic; every runner is fatal).

Episode runners (``tournament_eval.rollout``, ``run_simd_eval``) and training
(``apex_train.train_apex``) raise in every test of this file. Two tiny opt-in integration
tests play real frames only with ``FRP_TINY_ROLLOUT=1``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import torch

from research.frp_v2_20261004 import (
    analysis,
    common,
    evaluate,
    fidelity,
    namespaces,
    rescale,
    spec,
    supervise,
    train_driver,
)


@pytest.fixture(autouse=True)
def runners_fatal(monkeypatch, request):
    from src.core import game_config

    previous = game_config._current_config
    if not request.node.get_closest_marker("integration"):
        from src.scripts import apex_train, tournament_eval
        from src.simd_env import eval_engine

        def boom(*_args, **_kwargs):
            raise AssertionError("an episode runner or training run was called in a unit test")

        monkeypatch.setattr(tournament_eval, "rollout", boom)
        monkeypatch.setattr(eval_engine, "run_simd_eval", boom)
        monkeypatch.setattr(apex_train, "train_apex", boom)
    yield
    game_config._current_config = previous


# ----------------------------------------------------------------- spec and configs
def test_arm_configs_are_the_deployment_world_with_the_june_reward():
    import yaml

    from src.core.config_loader import load_and_initialize_config
    from src.core.game_config import GameConfig
    from src.scripts.tournament_eval import evaluation_profile_for_name
    from src.training.apex_actor import compute_actor_epsilon

    deployment = yaml.safe_load(spec.DEPLOYMENT_CONFIG.read_text())
    for arm in spec.ARMS:
        raw = yaml.safe_load(spec.ARM_CONFIGS[arm].read_text())
        for section in ("game", "network", "pqn"):
            assert raw[section] == deployment[section]
        load_and_initialize_config(str(spec.ARM_CONFIGS[arm]))
        assert evaluation_profile_for_name(spec.PROFILE_NAME, 5000).digest == spec.PROFILE_DIGEST
        assert GameConfig.REWARD_VERSION == 1 and GameConfig.REWARD_DEATH_FLOOR is False
        assert GameConfig.REWARD_DEATH_LENGTH_CAP == spec.ARM_DEATH_LENGTH_CAP[arm]
        assert GameConfig.REWARD_SCALE == spec.REWARD_SCALE
        assert (GameConfig.REWARD_DEATH, GameConfig.REWARD_FOOD_BASE) == (-12.0, 1.5)
        assert (GameConfig.REWARD_SURVIVAL, GameConfig.REWARD_DEATH_LENGTH_SCALE) == (0.04, 3.0)
        assert (GameConfig.REWARD_BOOST_SEGMENT, GameConfig.REWARD_MAX) == (3.0, 5.0)
        assert GameConfig.REWARD_MIN == -12.0 and GameConfig.MAX_LENGTH == 150
        assert (GameConfig.INPUT_SIZE, GameConfig.HIDDEN_SIZE, GameConfig.OUTPUT_SIZE) == (
            61,
            512,
            6,
        )
        assert (GameConfig.APEX_N_STEP, GameConfig.APEX_GAMMA) == (3, 0.99)
        assert GameConfig.APEX_LEARNING_RATE == 1e-4 and GameConfig.APEX_BATCH_SIZE == 256
        assert GameConfig.APEX_MIN_BUFFER_SIZE == 10000 and GameConfig.APEX_BUFFER_SIZE == 200000
        eps = [
            compute_actor_epsilon(
                i, spec.NUM_ACTORS, GameConfig.APEX_EPSILON_BASE, GameConfig.APEX_EPSILON_ALPHA
            )
            for i in range(spec.NUM_ACTORS)
        ]
        assert eps[0] == pytest.approx(0.1) and eps[-1] == pytest.approx(0.01)


def test_spec_shapes():
    assert spec.RUN_ORDER[:3] == (("C", 0), ("M", 0), ("C", 1)) and len(spec.RUN_ORDER) == 10
    assert len(spec.CELL_ORDER) == 6 and spec.parse_cell("M@30000") == ("M", 30000)
    with pytest.raises(ValueError):
        spec.parse_cell("M@45000")
    assert spec.train_purpose(3).format(actor_id=2) == "seed3/actor2"
    assert spec.train_purpose(3, True).format(actor_id=2) == "seed3/ext/actor2"
    assert spec.run_seed(4) == spec.RUN_SEED_BASE + 4


# ----------------------------------------------------------------- rescale
def _checkpoint(seed: int = 0) -> Dict[str, Any]:
    from src.model.apex_network import ApexNetwork

    torch.manual_seed(seed)
    net = ApexNetwork(61, 512, 6)
    return {
        "policy_type": "apex",
        "dqn_state_dict": net.state_dict(),
        "target_dqn_state_dict": net.state_dict(),
        "optimizer_state_dict": {"state": {}, "param_groups": []},
        **spec.CONTRACT,
    }


def test_rescale_is_exact_and_drops_the_optimizer():
    source = _checkpoint()
    scaled = rescale.rescale_checkpoint(source)
    assert "optimizer_state_dict" not in scaled
    checks = rescale.verify(source, scaled, spec.HEAD_SCALE)
    assert checks["q_batched_equal_scaled"] and checks["argmax_identical"]
    for name in spec.HEAD_KEYS:
        assert torch.equal(scaled["dqn_state_dict"][name], source["dqn_state_dict"][name] * 0.25)
    assert rescale.contract_problems(scaled) == []
    bad = dict(scaled, gamma=0.95)
    assert rescale.contract_problems(bad) == ["gamma=0.95 (expected 0.99)"]
    tampered = rescale.rescale_checkpoint(source)
    tampered["dqn_state_dict"]["feature_layer.0.bias"] = (
        tampered["dqn_state_dict"]["feature_layer.0.bias"] + 1e-3
    )
    with pytest.raises(ValueError):
        rescale.verify(source, tampered, spec.HEAD_SCALE)


def test_rescale_refuses_a_wrong_source(tmp_path):
    source = tmp_path / "not-champion.pth"
    torch.save(_checkpoint(), source)
    out = tmp_path / "step0"
    assert rescale.main(["--source", str(source), "--out-dir", str(out)]) == 2
    assert not out.exists()


# ----------------------------------------------------------------- namespaces
def test_eval_banks_sizes_and_pairwise_disjoint():
    banks = namespaces.eval_banks()
    assert len(banks["phase1/seed0"]) == 16 and len(banks["phase2/seed4"]) == 32
    assert len(banks["fidelity/f1"]) == 4 and len(banks["fidelity/f4"]) == 3
    report = namespaces.disjointness(banks, {})
    assert report["disjoint"] and not report["cross_bank_overlap"]


def test_disjointness_flags_overlaps_and_census_failures():
    banks = {"a": [1, 2, 3], "b": [4, 5]}
    assert not namespaces.disjointness(banks, {"old": [5]})["disjoint"]
    assert not namespaces.disjointness({"a": [1], "b": [1]}, {})["disjoint"]
    assert not namespaces.disjointness({"a": [1, 1]}, {})["disjoint"]
    failing = namespaces.disjointness(banks, {}, census_check=lambda s, n: {"disjoint": n != "b"})
    assert not failing["disjoint"] and failing["banks"]["a"]["census_disjoint"]


def test_repo_domain_literals_include_earlier_banks_not_ours():
    literals = namespaces.repo_domain_literals()
    assert "apex-veto-v8-census-v1" in literals and "apex-veto-v8-screen-v1" in literals
    assert not set(literals) & set(spec.FRP_DOMAINS)


def test_artifact_scan_parsed_regex_and_skip(tmp_path, monkeypatch):
    root = tmp_path / "artifacts"
    (root / "study-a").mkdir(parents=True)
    (root / "study-a" / "x.json").write_text(
        json.dumps({"world_seed": 5, "nested": {"seeds": [7, 8]}, "spawn_seed": 9, "n": 99})
    )
    big = {"rows": [{"action_seed": 11, "x": 1}, {"seeds": [12, 13]}], "pad": "z" * 200}
    (root / "study-a" / "big.json").write_text(json.dumps(big))
    (root / "study-a" / "truncated.json").write_text('{"action_seed": 21, "spawn_seed": [22, 2')
    (root / "frp-own").mkdir()
    (root / "frp-own" / "y.json").write_text(json.dumps({"seed": 1234}))
    monkeypatch.setattr(namespaces, "SCAN_MAX_BYTES", 100)
    monkeypatch.setattr(namespaces, "_CHUNK", 16)
    monkeypatch.setattr(namespaces, "_OVERLAP", 64)
    out = namespaces.scan_artifacts(root, skip=(root / "frp-own",))
    assert set(out) == {"study-a"}
    assert out["study-a"]["seeds"] == [2, 5, 7, 8, 9, 11, 12, 13, 21, 22]
    assert out["study-a"]["large_files_regex_scanned"] == 1
    assert out["study-a"]["regex_fallback"] == [str(root / "study-a" / "truncated.json")]
    assert out["study-a"]["skipped"] == []


def test_stream_prefix_table():
    streams = namespaces.stream_prefixes(prefix=3)
    assert len(streams) == 5 * 2 * 5 + 2 * 5 + 4
    assert all(len(v) == 3 for v in streams.values())
    report = namespaces.stream_report(streams, {next(iter(streams.values()))[0]})
    assert sum(r["skipped"] for r in report.values()) >= 1


# ----------------------------------------------------------------- analysis
def _entry(hero, seed, mix, world, mi, surv=1.0, horizon=5000, prefix=None, stats=None):
    return {
        "hero": hero,
        "seed": seed,
        "mix": mix,
        "world_seed": world,
        "horizon": horizon,
        "record": {"mass_integral": mi, "survival_fraction": surv},
        "prefix_h5000": prefix,
        "frame_stats": stats
        or {"frames": {"ge500": {"pre5000": 1000}}, "deaths": {"ge500": {"pre5000": 1}}},
    }


def test_seed_effect_and_pool():
    effect, variance = analysis.seed_effect({"a": [1.0, 3.0], "b": [10.0, 14.0]})
    assert effect == pytest.approx((2.0 + 12.0) / 2)
    assert variance == pytest.approx((2.0 / 2 + 8.0 / 2) / 4)
    pooled = analysis.pool_effects([10.0, 12.0, 8.0, 11.0, 9.0], [4.0] * 5)
    assert pooled["available"] and pooled["lb90"] < pooled["mu"] < pooled["ub90"]
    two = pooled["ci_two_sided_90"]
    assert two[0] < pooled["lb90"] and two[1] > pooled["ub90"]
    assert not analysis.pool_effects([0.0, 0.0], [0.0, 0.0])["available"]


def test_phase1_decision_rules():
    def cell(mu, ub=1.0):
        return {"pooled": {"available": True, "mu": mu, "lb90": mu - 5, "ub90": ub}}

    labels = [spec.cell_label(a, m) for a, m in spec.CELL_ORDER]
    cells = {label: cell(1.0) for label in labels}
    cells["M@30000"] = cell(7.0)
    decision = analysis.phase1_decision(cells)
    assert decision["status"] == "ADVANCE" and decision["cell"] == "M@30000"
    cells["M@30000"] = cell(4.9)
    assert analysis.phase1_decision(cells)["status"] == "KILL_FUTILITY"
    cells = {label: cell(6.0) for label in labels}  # tie -> CELL_ORDER (C@15000)
    assert analysis.phase1_decision(cells)["cell"] == "C@15000"
    cells["C@60000"] = cell(6.0, ub=-0.1)
    assert analysis.phase1_decision(cells)["destructive_label"] is True
    cells["M@60000"] = {"pooled": {"available": False}}
    assert analysis.phase1_decision(cells)["status"] == "INVALID_ANALYSIS"


def _pool(mu, lb):
    return {"available": True, "mu": mu, "lb90": lb}


def test_phase2_decision_rules():
    ok = {"frozen": 0.0, "scripted": -0.01, "mixed": 0.02}
    rising = {"rising": True}
    d = analysis.phase2_decision(_pool(16, 1), _pool(0, -5), ok, None)
    assert d["status"] == "GO_H5000"
    d = analysis.phase2_decision(_pool(16, 1), _pool(0, -5), {**ok, "mixed": -0.03}, None)
    assert d["status"] == "KILL" and not d["survival_ok"]
    d = analysis.phase2_decision(_pool(5, -10), _pool(31, 1), ok, None)
    assert d["status"] == "GO_L"
    d = analysis.phase2_decision(_pool(5, -16), _pool(31, 1), ok, None)
    assert d["status"] == "KILL"
    d = analysis.phase2_decision(_pool(12, -1), _pool(0, -5), ok, rising)
    assert d["status"] == "EXTEND_ONCE"
    d = analysis.phase2_decision(_pool(12, -1), _pool(0, -5), ok, rising, allow_extension=False)
    assert d["status"] == "KILL"
    d = analysis.phase2_decision(_pool(12, -1), _pool(0, -5), ok, {"rising": False})
    assert d["status"] == "KILL"
    d = analysis.phase2_decision(_pool(15, -1), _pool(0, -5), ok, rising)
    assert d["status"] == "KILL"  # +15 is outside [10, 15) and its LB is not > 0


def test_learning_slope():
    by_mark = {15000: [0.0, 1.0, 2.0], 30000: [3.0, 4.0, 5.5], 60000: [9.0, 10.0, 11.0]}
    slope = analysis.learning_slope(by_mark)
    assert slope["rising"] and len(slope["per_seed_slopes"]) == 3
    flat = analysis.learning_slope({15000: [0.0, 1.0], 30000: [1.0, -1.0], 60000: [0.0, 0.5]})
    assert not flat["rising"]


def test_metric_selection_and_cell_summary():
    nested = _entry(
        "C@60000",
        0,
        "frozen",
        1,
        300.0,
        horizon=10000,
        prefix={"mass_integral": 200.0, "survival_fraction": 0.9},
    )
    assert analysis.metric(nested, "mi5") == 200.0 and analysis.metric(nested, "mi10") == 300.0
    with pytest.raises(ValueError):
        analysis.metric(_entry("x", 0, "frozen", 1, 1.0), "mi10")
    entries = []
    worlds = {s: {m: [10 * s + i for i in range(3)] for m in spec.MIXES} for s in (0, 1)}
    for s in (0, 1):
        for m in spec.MIXES:
            for i, w in enumerate(worlds[s][m]):
                entries.append(_entry("incumbent", s, m, w, 100.0 + i, surv=0.8))
                entries.append(_entry("C@15000", s, m, w, 110.0 + 2 * i + s, surv=0.79))
    index = analysis.index_entries(entries)
    summary = analysis.cell_summary(index, {0: "C@15000", 1: "C@15000"}, worlds, "mi5", "surv5")
    assert [r["effect"] for r in summary["per_seed"]] == pytest.approx([11.0, 12.0])
    assert summary["survival_by_mix"]["frozen"] == pytest.approx(-0.01)
    assert summary["pooled"]["available"]
    hazard = analysis.hazard_ratio(index, "C@15000", worlds)
    assert hazard["rate_ratio"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        analysis.index_entries(entries + entries[:1])


# ----------------------------------------------------------------- evaluate plan
def test_plans_have_the_preregistered_sizes():
    p1 = evaluate.build_units("1")
    assert sum(len(u.worlds) for u in p1) == 1680
    assert sum(len(u.worlds) for u in p1 if u.hero == "incumbent") == 240
    p2 = evaluate.build_units("2", "M@60000")
    assert sum(len(u.worlds) for u in p2 if not u.control) == 960
    controls = [u for u in p2 if u.control]
    assert len(controls) == 6 and all(u.horizon == 5000 and len(u.worlds) == 1 for u in controls)
    assert all(u.horizon == 10000 and u.prefix == 5000 for u in p2 if not u.control)
    ext = evaluate.build_units("ext", "M@120000")
    assert sum(len(u.worlds) for u in ext if not u.control) == 960
    for bad in (("1", "C@15000"), ("2", None), ("2", "M@120000"), ("ext", "M@60000")):
        with pytest.raises(ValueError):
            evaluate.build_units(*bad)


def test_sharding_is_complete_deterministic_and_balanced():
    units = evaluate.build_units("1")
    shards = evaluate.shard_units(units, 3)
    flat = [u.unit_id for s in shards for u in s]
    assert sorted(flat) == sorted(u.unit_id for u in units) and len(set(flat)) == len(flat)
    assert evaluate.shard_units(units, 3) == shards
    loads = [sum(u.cost() for u in s) for s in shards]
    assert max(loads) - min(loads) <= max(u.cost() for u in units)
    names = [n for u in units for n in evaluate.unit_record_names(u)]
    assert len(set(names)) == len(names)
    assert evaluate.plan_digest(units) == evaluate.plan_digest(list(units))


def test_design_rows_carry_world_index():
    seeds = namespaces.bank(spec.SMOKE_DOMAIN, "pytest", 4)
    rows = common.design_rows(seeds)
    assert {r["world_index"] for r in rows if r["mix"] == "frozen"} == {0, 1, 2, 3}
    for row in rows:
        assert seeds[row["world_index"]] == row["world_seed"]


def _payload(frame, pre_alive, mass, post_alive, done, food=0, boost=False, kills=0, cause=0):
    n = len(pre_alive)
    return {
        "frame": frame,
        "pre": {"alive": np.array(pre_alive), "logical_mass": np.array(mass)},
        "post": {
            "alive": np.array(post_alive),
            "logical_mass": np.array(mass),
            "transition_valid": np.array(pre_alive),
            "done": np.array(done),
            "food_ate": np.array([food] * n),
            "boosted": np.array([boost] * n),
            "kills": np.array([kills] * n),
            "death_cause": np.array([cause if d else 0 for d in done]),
        },
    }


def test_frame_stats_prefix_and_hazard():
    from src.evaluation.metrics import EvaluationMetricsAccumulator, PostStepState, StepEvents
    from src.simd_env.eval_engine import _DEATH_CAUSE_LABEL

    death_code = next(code for code, label in _DEATH_CAUSE_LABEL.items() if label == "self")
    observer = evaluate.FrameStats(2, prefix=3)
    frames = [
        _payload(0, [True, True], [20, 600], [True, True], [False, False], food=1),
        _payload(1, [True, True], [21, 600], [True, False], [False, True], cause=death_code),
        _payload(2, [True, False], [22, 600], [True, False], [False, False], boost=True),
        _payload(3, [True, False], [22, 600], [True, False], [False, False]),
    ]
    for payload in frames:
        observer(payload)
    direct = EvaluationMetricsAccumulator(3)
    for payload in frames[:3]:
        direct.observe(
            pre_alive=True,
            post=PostStepState(alive=True, logical_mass=float(payload["post"]["logical_mass"][0])),
            events=StepEvents(
                food_eaten=int(payload["post"]["food_ate"][0]),
                boost_executed=bool(payload["post"]["boosted"][0]),
                kills=0,
                death=False,
                death_cause=None,
            ),
            acted=True,
        )
    assert observer.prefix_result(0) == direct.result()
    assert observer.prefix_result(1)["deaths"] == 1
    stats = observer.stats(1)
    assert stats["frames"]["ge500"]["pre5000"] == 2 and stats["deaths"]["ge500"]["pre5000"] == 1
    assert stats["death"] == {"frame": 2, "mass": 600, "cause": "self"}
    assert evaluate.FrameStats(1).prefix_result(0) is None


def test_prefix_identity_check():
    block = {k: 1 for k in evaluate.PREFIX_KEYS}
    block["probes"] = {"food_eaten": 3}
    nested = {"hero": "h", "seed": 0, "mix": "frozen", "world_seed": 5, "prefix_h5000": block}
    control_record = {**block, "probes": {"food_eaten": 3, "safety_veto": {"x": 1}}, "seed": 5}
    control = {
        "hero": "h",
        "seed": 0,
        "mix": "frozen",
        "world_seed": 5,
        "control": True,
        "record": control_record,
    }
    assert evaluate.prefix_identity([nested, control])["pass"]
    control["record"] = {**control_record, "mass_integral": 2}
    result = evaluate.prefix_identity([nested, control])
    assert not result["pass"] and result["rows"][0]["differences"] == ["mass_integral"]


def test_phase_inputs_must_follow_the_recorded_decision(tmp_path):
    summary = tmp_path / "p1.json"
    summary.write_text(json.dumps({"decision": {"status": "ADVANCE", "cell": "M@30000"}}))
    args = argparse.Namespace(phase="2", smoke_frames=None, phase1_summary=summary, cell="M@30000")
    assert evaluate.check_phase_inputs(args)["phase1_summary"]["sha256"]
    with pytest.raises(ValueError):
        evaluate.check_phase_inputs(argparse.Namespace(**{**vars(args), "cell": "C@30000"}))
    summary2 = tmp_path / "p2.json"
    summary2.write_text(json.dumps({"decision": {"status": "KILL", "cell": "M@30000"}}))
    ext = argparse.Namespace(
        phase="ext", smoke_frames=None, phase2_summary=summary2, cell="M@120000"
    )
    with pytest.raises(ValueError):
        evaluate.check_phase_inputs(ext)


def test_real_shard_needs_a_deadline(tmp_path):
    args = evaluate.parse_args(
        ["run", "--phase", "1", "--shard", "0", "--out", str(tmp_path / "x")]
    )
    assert evaluate.run_shard(args) == 2


def _write_shard(directory: Path, units, entries, heroes):
    (directory / "records").mkdir(parents=True)
    common.write_new_json(
        directory / "intent.json",
        {"plan_digest": evaluate.plan_digest(units), "heroes": heroes},
    )
    for entry in entries:
        common.write_new_json(directory / "records" / evaluate.record_name(entry), entry)


def test_merge_phase1_smoke_plan_end_to_end(tmp_path):
    units = evaluate.build_units("1", None, smoke_frames=10)
    heroes = {}
    entries = []
    rng = np.random.default_rng(0)
    for unit in units:
        sha = f"{abs(hash(unit.hero)) % 10**8:064d}"
        heroes[f"{unit.hero}|s{unit.seed}"] = {"path": "/x", "sha256": sha}
        bump = {"incumbent": 0.0}.get(unit.hero, 20.0 if unit.hero.startswith("M") else 2.0)
        for w in unit.worlds:
            entry = _entry(unit.hero, unit.seed, unit.mix, w, 100.0 + bump + rng.normal(0, 3), 1.0)
            entry["hero_sha256"] = sha
            entries.append(entry)
    _write_shard(tmp_path / "shard-0", units, entries, heroes)
    args = evaluate.parse_args(
        [
            "merge",
            "--phase",
            "1",
            "--smoke-frames",
            "10",
            "--smoke-candidate",
            "/x",
            "--shard-dirs",
            str(tmp_path / "shard-0"),
            "--out",
            str(tmp_path / "merged"),
        ]
    )
    assert evaluate.merge(args) == 0
    summary = common.read_json(tmp_path / "merged" / "summary.json")
    assert summary["decision"] == {"status": "SMOKE_NO_DECISION"} and summary["missing_count"] == 0
    decision = summary["analysis"]["decision"]
    assert decision["status"] == "ADVANCE" and decision["cell"].startswith("M@")
    assert summary["analysis"]["selected_arm_slope"] is not None


def test_merge_reports_missing_records(tmp_path):
    units = evaluate.build_units("2", "M@60000", smoke_frames=10)
    _write_shard(tmp_path / "s", units, [], {})
    args = evaluate.parse_args(
        [
            "merge",
            "--phase",
            "2",
            "--cell",
            "M@60000",
            "--smoke-frames",
            "10",
            "--smoke-candidate",
            "/x",
            "--shard-dirs",
            str(tmp_path / "s"),
            "--out",
            str(tmp_path / "m"),
        ]
    )
    assert evaluate.merge(args) == 0
    summary = common.read_json(tmp_path / "m" / "summary.json")
    assert summary["missing_count"] == sum(len(u.worlds) for u in units)
    assert "analysis" not in summary and not summary["prefix_identity"]["pass"]


def test_phase2_analysis_go_h5000():
    seeds = spec.SEEDS
    entries = []
    rng = np.random.default_rng(1)
    for seed in seeds:
        for mix in spec.MIXES:
            for world in evaluate.seed_bank("2", seed, False):
                base = 300.0 + rng.normal(0, 30)
                for hero, gain in (("incumbent", 0.0), ("M@60000", 25.0)):
                    prefix = {
                        "mass_integral": base + gain + rng.normal(0, 5),
                        "survival_fraction": 0.7,
                    }
                    entries.append(
                        _entry(
                            hero,
                            seed,
                            mix,
                            world,
                            2 * base + 3 * gain,
                            0.4,
                            horizon=10000,
                            prefix=prefix,
                        )
                    )
    phase1 = {"analysis": {"selected_arm_slope": {"rising": False}}}
    result = evaluate.analyze("2", ["M@60000"], entries, seeds, False, phase1)
    assert result["decision"]["status"] == "GO_H5000"
    assert result["cells"]["M@60000"]["h10000"]["pooled"]["mu"] == pytest.approx(75.0, abs=10)
    assert "c2_mi10" in result["lh1_style"]


# ----------------------------------------------------------------- training driver
def test_apex_train_command_flags(tmp_path):
    cmd = train_driver.apex_train_command("M", 2, tmp_path, tmp_path / "step0.pth")
    text = " ".join(cmd)
    for flag in (
        "--gate-world-spec",
        "--max-replay-ratio 16.0",
        "--save-at-updates 0,15000,30000,60000",
        "--max-learner-updates 60000",
        "--num-actors 5",
        "--resume-mode weights-only",
        f"--seed {spec.run_seed(2)}",
        "--actor-board-scale 1.0",
        "--actor-food-multiplier 1.0",
        "--actor-boost-exploration-rate 0.0",
        "--stop-file",
        str(spec.ARM_CONFIGS["M"]),
    ):
        assert flag in text
    off = " ".join(
        train_driver.apex_train_command(
            "C", 0, tmp_path, tmp_path / "s.pth", learning_off_frames=300000
        )
    )
    assert "--learning-off --max-environment-transitions 300000" in off
    assert "--max-replay-ratio" not in off and "--save-at-updates" not in off


def test_gate_world_spec_per_arm(tmp_path):
    from src.training.gate_world import GateWorldSpec

    exclusions = {"path": str(tmp_path / "ex.json"), "sha256": "0" * 64}
    for arm in spec.ARMS:
        built = GateWorldSpec.from_mapping(train_driver.gate_world_spec(arm, 1, exclusions))
        assert built.horizon == spec.ARM_HORIZON[arm] and built.veto == "v8"
        assert built.explore_through_veto and built.veto_lambda == 8.0
        assert built.purpose_for(4) == "seed1/actor4" and built.seed_domain == spec.TRAIN_DOMAIN
        assert built.profile_digest == spec.PROFILE_DIGEST and len(built.pool) == 4


def _write_mark(path: Path, state: Dict[str, Any]) -> str:
    torch.save(state, path)
    sha = common.sha256_file(path)
    Path(f"{path}.sha256").write_text(f"{sha}  {path.name}\n")
    return sha


def test_verify_run_checks_marks_and_u0(tmp_path):
    step0 = _checkpoint(3)
    step0_path = tmp_path / "step0.pth"
    torch.save(step0, step0_path)
    marks = {}
    for mark in spec.SAVED_MARKS:
        state = {
            "dqn_state_dict": step0["dqn_state_dict"],
            "target_dqn_state_dict": step0["dqn_state_dict"],
            "step_count": mark,
            **spec.CONTRACT,
        }
        path = tmp_path / f"apex_mark_u{mark}.pth"
        marks[str(mark)] = {"path": str(path), "sha256": _write_mark(path, state)}
    summary = {
        "exit_cause": "learner_update_budget",
        "completed": True,
        "marks_saved": marks,
        "learner_updates": 60000,
        "replay": {"replay_ratio": 15.9},
        "gate_world": {"hazard": {"hazard_per_1k_frames": 0.1}},
    }
    (tmp_path / "run_summary.json").write_text(json.dumps(summary))
    result = train_driver.verify_run(tmp_path, step0_path, spec.SAVED_MARKS)
    assert result["ok"], result["reasons"]
    other = _checkpoint(4)
    torch.save({**other, "step_count": 0}, tmp_path / "apex_mark_u0.pth")
    result = train_driver.verify_run(tmp_path, step0_path, spec.SAVED_MARKS)
    assert not result["ok"]
    assert any("does not hash" in r for r in result["reasons"])


def test_run_status_and_completed_dir(tmp_path):
    assert train_driver.run_status("C", 0, tmp_path) is None
    run = spec.train_dir("C", 0, tmp_path)
    run.mkdir(parents=True)
    assert train_driver.run_status("C", 0, tmp_path) == "incomplete"
    (run / "result.json").write_text(json.dumps({"status": "guard_stopped"}))
    assert train_driver.run_status("C", 0, tmp_path) == "guard_stopped"
    (run / "recovery-1").mkdir()
    (run / "recovery-1" / "result.json").write_text(json.dumps({"status": "failed"}))
    assert train_driver.run_status("C", 0, tmp_path) == "failed"
    (run / "recovery-2").mkdir()
    (run / "recovery-2" / "result.json").write_text(json.dumps({"status": "ok"}))
    assert train_driver.run_status("C", 0, tmp_path) == "ok"
    assert train_driver.completed_run_dir("C", 0, tmp_path) == run / "recovery-2"
    with pytest.raises(FileNotFoundError):
        train_driver.completed_run_dir("M", 0, tmp_path)


def test_extend_refuses_without_an_extend_decision(tmp_path):
    summary = tmp_path / "p2.json"
    summary.write_text(json.dumps({"decision": {"status": "KILL", "cell": "M@60000"}}))
    assert train_driver.extend("M", summary) == 2


# ----------------------------------------------------------------- supervision
def _state(power=True, thermal=True):
    return {
        "power_ok": power,
        "ac_power": power,
        "lid_open": True,
        "thermal_ok": thermal,
        "thermal_reasons": [] if thermal else ["thermal_warning_level=1"],
    }


def test_guard_poller():
    poller = supervise.GuardPoller(thermal_grace_seconds=100)
    assert poller.observe(_state(), 0) is None
    assert poller.observe(_state(thermal=False), 10) is None
    assert poller.observe(_state(thermal=False), 105) is None
    assert poller.observe(_state(thermal=False), 111).startswith("thermal")
    assert supervise.GuardPoller().observe(_state(power=False), 0).startswith("power")


class FakeChild:
    def __init__(self, polls_until_exit: int, code: int) -> None:
        self.pid = 4242
        self.left = polls_until_exit
        self.code = code

    def poll(self):
        self.left -= 1
        return None if self.left > 0 else self.code

    def wait(self, timeout=None):
        return self.code


def test_run_supervised_writes_the_stop_file_on_power_loss(tmp_path):
    readings = iter([_state(), _state(power=False), _state()])
    launched = []

    def popen(cmd, **kwargs):
        launched.append(cmd)
        return FakeChild(5, 1) if len(launched) == 1 else FakeChild(1, 0)

    outcome = supervise.run_supervised(
        ["apex"],
        log_path=tmp_path / "log.txt",
        stop_file=tmp_path / "STOP",
        guard=lambda: next(readings),
        popen=popen,
        sleep=lambda s: None,
        clock=iter(range(100)).__next__,
    )
    assert outcome["returncode"] == 1 and outcome["stop_reason"].startswith("power")
    assert (tmp_path / "STOP").is_file()
    assert launched[1][:3] == ["caffeinate", "-dimsu", "-w"]


def test_child_env_pins_one_thread():
    env = supervise.child_env({"OMP_NUM_THREADS": "8"})
    assert env["OMP_NUM_THREADS"] == "1" and env["SNAKE_DQN_DEVICE"] == "cpu"


# ----------------------------------------------------------------- fidelity helpers
def test_june_death_formula():
    assert fidelity.death_reward_expected(50, 2.0) == -6.0
    assert fidelity.death_reward_expected(300, 2.0) == -21.0
    assert fidelity.death_reward_expected(600, 2.0) == -21.0
    assert fidelity.death_reward_expected(1200, 8.0) == -75.0
    assert fidelity.death_reward_expected(2000, 8.0) == -75.0


def test_reward_problems_detect_floor_and_clamp():
    death = {
        "reward": -21.0,
        "done": True,
        "post_mass": 300,
        "breakdown": {"death": -21.0, "clamp_delta": 0.0},
    }
    assert fidelity.reward_problems(death, 2.0) == []
    floored = {
        "reward": -3.0,
        "done": True,
        "post_mass": 300,
        "breakdown": {"death": -21.0, "clamp_delta": 18.0},
    }
    assert fidelity.reward_problems(floored, 2.0)
    ok = {
        "reward": 0.01 + 0.025,
        "done": False,
        "post_mass": 20,
        "breakdown": {"survival": 0.01, "food_shaping": 0.025},
    }
    assert fidelity.reward_problems(ok, 2.0) == []
    clamped = {
        "reward": 1.25,
        "done": False,
        "post_mass": 20,
        "breakdown": {"food": 0.375, "kill": 1.25, "clamp_delta": -0.375},
    }
    assert fidelity.reward_problems(clamped, 2.0) == []


def test_expected_rows_death_and_truncation():
    rows = fidelity.expected_rows(
        [
            {"reward": 1.0, "done": False},
            {"reward": 2.0, "done": False},
            {"reward": -5.0, "done": True},
        ],
        3,
        0.5,
    )
    assert rows == [
        {"reward": 1.0 + 1.0 - 1.25, "done": True, "bootstrap_steps": 3},
        {"reward": 2.0 - 2.5, "done": True, "bootstrap_steps": 2},
        {"reward": -5.0, "done": True, "bootstrap_steps": 1},
    ]
    trunc = fidelity.expected_rows([{"reward": 1.0, "done": False}] * 4, 3, 1.0)
    assert [r["bootstrap_steps"] for r in trunc] == [3, 3, 2, 1]
    assert not any(r["done"] for r in trunc)
    assert fidelity.compare_rows(rows, rows) == []
    assert fidelity.compare_rows(rows, rows[:2])


def test_verdict_reads_the_latest_attempts(tmp_path):
    for check in fidelity.CHECKS:
        (tmp_path / check).mkdir()
        (tmp_path / check / "result.json").write_text(json.dumps({"pass": True}))
    assert fidelity.verdict(tmp_path) == 0
    (tmp_path / "f4" / "result.json").write_text(json.dumps({"pass": False}))
    assert fidelity.verdict(tmp_path) == 1
    assert fidelity.verdict_snapshot(tmp_path)["stage0_fidelity"] == "NOT_PASSED"
    (tmp_path / "f4" / "recovery-1").mkdir()
    (tmp_path / "f4" / "recovery-1" / "result.json").write_text(json.dumps({"pass": True}))
    assert fidelity.verdict(tmp_path) == 0
    # A guard-stopped hazard attempt is neither a pass nor a failure; a rerun decides.
    hazard = tmp_path / "hazard-M"
    (hazard / "result.json").write_text(json.dumps({"pass": False, "guard_stopped": True}))
    snapshot = fidelity.verdict_snapshot(tmp_path)
    assert snapshot["checks"]["hazard-M"]["status"] == "guard_stopped"
    assert snapshot["stage0_fidelity"] == "NOT_PASSED"
    (hazard / "recovery-1").mkdir()
    (hazard / "recovery-1" / "result.json").write_text(json.dumps({"pass": True}))
    assert fidelity.verdict_snapshot(tmp_path)["stage0_fidelity"] == "PASS"
    # Two non-guard failures of one check: the recovery is used up -> KILL.
    (tmp_path / "f2" / "result.json").write_text(json.dumps({"pass": False}))
    (tmp_path / "f2" / "recovery-1").mkdir()
    (tmp_path / "f2" / "recovery-1" / "result.json").write_text(json.dumps({"pass": False}))
    assert fidelity.verdict_snapshot(tmp_path)["stage0_fidelity"] == "KILL"


def test_strip_timing():
    assert fidelity.strip_timing({"a": 1, "apply_seconds_total": 2.0, "n": [{"x_seconds": 1}]}) == {
        "a": 1,
        "n": [{}],
    }


# ----------------------------------------------------------------- opt-in integration
@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("FRP_TINY_ROLLOUT") != "1", reason="set FRP_TINY_ROLLOUT=1")
def test_tiny_nested_prefix_identity():
    """SIMD: an H60 episode's 30-frame prefix block == a direct H30 episode (one world)."""
    from research.apex_safety_20260926 import dev_screen as ds
    from src.core.config_loader import load_and_initialize_config
    from src.scripts.tournament_eval import evaluation_profile_for_name

    load_and_initialize_config(str(ds.DEFAULT_CONFIG))
    base = evaluation_profile_for_name(spec.PROFILE_NAME, 5000)
    seeds = namespaces.bank(spec.SMOKE_DOMAIN, "pytest-prefix", 2)
    rows = {(r["mix"], r["world_seed"]): r for r in common.design_rows(seeds)}
    lookup = ds.agent_lookup({sha: str(spec.CHECKPOINT_DIR / name) for name, sha in ds.POOL})
    hero = lookup[ds.CHAMPION[1]]
    for mix in spec.MIXES:
        nested = evaluate.Unit("n", "h", 0, mix, tuple(seeds[:1]), 60, prefix=30)
        direct = evaluate.Unit("d", "h", 0, mix, tuple(seeds[:1]), 30)
        a, _ = evaluate.run_unit(nested, hero, rows, lookup, base)
        b, _ = evaluate.run_unit(direct, hero, rows, lookup, base)
        a[0]["control"], b[0]["control"] = False, True
        assert evaluate.prefix_identity([a[0], b[0]])["pass"]
