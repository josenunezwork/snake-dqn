"""research/frp_v3_20261005: FRP-v3 package (pure logic; every runner is fatal).

Episode runners (``tournament_eval.rollout``, ``run_simd_eval``) and training
(``apex_train.train_apex``) raise in every test of this file. One tiny opt-in integration test
plays real frames only with ``FRP_TINY_ROLLOUT=1``.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

from research.frp_v3_20261005 import (
    analysis,
    common,
    evaluate,
    fidelity,
    namespaces,
    spec,
    step0,
    supervise,
    train_driver,
)
from src.training import gate_roster as gr
from src.training import gate_world as gw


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


# ----------------------------------------------------------------- spec, config, pre-registration
def test_arm_config_is_frp_v2_arm_m_unchanged_in_the_deployment_world():
    import yaml

    from src.core.config_loader import load_and_initialize_config
    from src.core.game_config import GameConfig
    from src.scripts.tournament_eval import evaluation_profile_for_name
    from src.training.apex_actor import compute_actor_epsilon

    raw = yaml.safe_load(spec.ARM_CONFIGS[spec.ARM].read_text())
    assert raw == yaml.safe_load(spec.V2_ARM_M_CONFIG.read_text())  # FRP-v2 arm M, byte for byte
    deployment = yaml.safe_load(spec.DEPLOYMENT_CONFIG.read_text())
    for section in ("game", "network", "pqn"):
        assert raw[section] == deployment[section]
    load_and_initialize_config(str(spec.ARM_CONFIGS[spec.ARM]))
    assert evaluation_profile_for_name(spec.PROFILE_NAME, 5000).digest == spec.PROFILE_DIGEST
    assert GameConfig.REWARD_VERSION == 1 and GameConfig.REWARD_DEATH_FLOOR is False
    assert GameConfig.REWARD_DEATH_LENGTH_CAP == spec.DEATH_LENGTH_CAP == 8.0
    assert GameConfig.REWARD_SCALE == spec.REWARD_SCALE == 0.25
    assert (GameConfig.REWARD_DEATH, GameConfig.REWARD_FOOD_BASE) == (-12.0, 1.5)
    assert (GameConfig.REWARD_SURVIVAL, GameConfig.REWARD_DEATH_LENGTH_SCALE) == (0.04, 3.0)
    assert (GameConfig.REWARD_BOOST_SEGMENT, GameConfig.REWARD_MAX) == (3.0, 5.0)
    assert (GameConfig.INPUT_SIZE, GameConfig.HIDDEN_SIZE, GameConfig.OUTPUT_SIZE) == (61, 512, 6)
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


def test_spec_shapes_match_the_owner_decision():
    assert spec.SEEDS == (10, 11, 12, 13, 14) and spec.ARMS == ("M3",)
    assert spec.RUN_ORDER == tuple(("M3", s) for s in spec.SEEDS)
    assert spec.MARKS == (30000, 60000) and spec.SAVED_MARKS == (0, 30000, 60000)
    assert spec.PRIMARY_MARK == 60000 and spec.MAX_UPDATES == 60000
    assert spec.CELL_ORDER == ("M3@60000", "M3@30000") and spec.parse_cell("M3@30000") == 30000
    with pytest.raises(ValueError):
        spec.parse_cell("M3@15000")
    with pytest.raises(ValueError):
        spec.parse_cell("M@60000")
    assert spec.HORIZON == 10000 and spec.DEATH_LENGTH_CAP == 8.0
    assert spec.EXPLORATION_FILTERS == ("route",) and spec.ROSTER_MODE == "mix_sampled"
    assert spec.train_purpose(11).format(actor_id=2) == "seed11/actor2"
    assert spec.run_seed(10) == 2026100510 and spec.run_seed(14) == 2026100514
    v2 = SimpleNamespace(RUN_SEED_BASE=2026100500, SEEDS=(0, 1, 2, 3, 4))
    assert not {v2.RUN_SEED_BASE + k for k in v2.SEEDS} & {spec.run_seed(k) for k in spec.SEEDS}
    assert set(spec.FRP_DOMAINS) == {
        "apex-frp-v3-train-v1",
        "apex-frp-v3-hazard-v1",
        "apex-frp-v3-fidelity-v1",
        "apex-frp-v3-eval-v1",
        "apex-frp-v3-smoke-v1",
    }
    assert spec.train_dir(12).parts[-2:] == ("arm-M3", "seed-12")
    assert spec.train_transitions_needed() == 970000
    assert spec.STEP0_DIR.parts[-2:] == ("frp-v2-20261004", "step0")
    assert spec.ARTIFACT_ROOT.name == "frp-v3-20261005"


def test_decision_constants_equal_the_pre_registered_rule():
    assert spec.GO_POOLED_DELTA == 25.0 and spec.KILL_POOLED_DELTA == 10.0
    assert spec.SURVIVAL_FLOOR == -0.03 and spec.SCRIPTED_MEAN_FLOOR == 0.0
    assert spec.MIN_POSITIVE_SEEDS == 4 and spec.GO_MI10_DELTA == 20.0
    assert spec.ONE_SIDED == 0.90 and spec.SELECTION_CONFIDENCE == 0.80
    block = spec.decision_rule_block()
    for fragment in (
        "GO-R iff ALL:",
        "pooled H5000 delta >= +25 with HK one-sided 90% lower bound > 0",
        "scripted mix H5000 mean delta >= 0 AND scripted survival delta >= -0.03",
        "frozen and mixed survival delta >= -0.03",
        ">= 4 of 5 seeds with positive pooled H5000 delta",
        "pooled H10000 MI10 delta point >= +20",
        "KILL-v3 iff pooled H5000 delta < +10",
        "Otherwise PARTIAL",
        "ties -> lowest seed index",
    ):
        assert fragment in block


def test_the_readme_decision_rule_block_is_pinned():
    assert spec.decision_rule_sha256() == spec.DECISION_RULE_SHA256
    tampered = spec.PROTOCOL.read_text().replace("+25", "+24", 1)
    assert spec.decision_rule_sha256(tampered) != spec.DECISION_RULE_SHA256
    with pytest.raises(ValueError):
        spec.decision_rule_block("no block here")
    assert spec.summary_rules()["decision_rule_sha256"] == spec.DECISION_RULE_SHA256


# ----------------------------------------------------------------- step 0 (FRP-v2's, read in place)
def _manifest(tmp_path: Path, **override: Any) -> Path:
    checkpoint = tmp_path / spec.STEP0_NAME
    checkpoint.write_bytes(b"x")
    manifest = {
        "checkpoint": {"path": str(checkpoint), "sha256": common.sha256_file(checkpoint)},
        "source": {"sha256": spec.PARENT[1]},
        "factor": spec.HEAD_SCALE,
        "contract": dict(spec.CONTRACT),
    }
    manifest.update(override)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path


def test_load_step0_requires_the_pinned_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="pinned"):
        step0.load_step0(_manifest(tmp_path))  # a different file hashes to another sha


def test_load_step0_checks_manifest_contract_factor_and_hash(tmp_path, monkeypatch):
    directory = _manifest(tmp_path)
    monkeypatch.setattr(spec, "STEP0_SHA256", common.sha256_file(tmp_path / spec.STEP0_NAME))
    assert step0.load_step0(directory)["factor"] == 0.25
    (tmp_path / spec.STEP0_NAME).write_bytes(b"changed")
    with pytest.raises(ValueError, match="no longer matches"):
        step0.load_step0(directory)
    other = tmp_path / "b"
    other.mkdir()
    directory = _manifest(other, factor=0.5)
    monkeypatch.setattr(spec, "STEP0_SHA256", common.sha256_file(other / spec.STEP0_NAME))
    with pytest.raises(ValueError, match="champion x 0.25"):
        step0.load_step0(directory)
    third = tmp_path / "c"
    third.mkdir()
    directory = _manifest(third, contract={**spec.CONTRACT, "gamma": 0.95})
    monkeypatch.setattr(spec, "STEP0_SHA256", common.sha256_file(third / spec.STEP0_NAME))
    with pytest.raises(ValueError, match="contract gamma"):
        step0.load_step0(directory)


@pytest.mark.skipif(not (spec.STEP0_DIR / "manifest.json").exists(), reason="no FRP-v2 step 0")
def test_the_real_frp_v2_step0_verifies():
    manifest = step0.load_step0()
    assert manifest["checkpoint"]["sha256"] == spec.STEP0_SHA256


def test_probe_states_are_frp_v2s():
    states = step0.probe_states(61)
    assert states.shape == (2 * step0.PROBE_RANDOM + 4, 61)
    assert torch.equal(states, step0.probe_states(61))


# ----------------------------------------------------------------- namespaces
def test_eval_banks_sizes_and_pairwise_disjoint():
    banks = namespaces.eval_banks()
    assert [len(banks[f"eval/seed{s}"]) for s in spec.SEEDS] == [32] * 5
    assert len(banks["fidelity/f1"]) == 4 and len(banks["fidelity/f4"]) == 3
    assert set(banks) == {f"eval/seed{s}" for s in spec.SEEDS} | {"fidelity/f1", "fidelity/f4"}
    report = namespaces.disjointness(banks, {})
    assert report["disjoint"] and not report["cross_bank_overlap"]
    assert namespaces.eval_bank(10, 4) == banks["eval/seed10"][:4]


def test_v3_banks_and_streams_are_disjoint_from_frp_v2s():
    from research.frp_v2_20261004 import namespaces as v2ns

    mine = {s for values in namespaces.eval_banks().values() for s in values}
    for values in v2ns.eval_banks().values():
        assert not mine & set(values)
    for values in v2ns.stream_prefixes().values():
        assert not mine & set(values)
    streams = {s for values in namespaces.stream_prefixes(prefix=300).values() for s in values}
    assert not streams & {s for values in v2ns.eval_banks().values() for s in values}


def test_disjointness_flags_overlaps_and_census_failures():
    banks = {"a": [1, 2, 3], "b": [4, 5]}
    assert not namespaces.disjointness(banks, {"old": [5]})["disjoint"]
    assert not namespaces.disjointness({"a": [1], "b": [1]}, {})["disjoint"]
    assert not namespaces.disjointness({"a": [1, 1]}, {})["disjoint"]
    failing = namespaces.disjointness(banks, {}, census_check=lambda s, n: {"disjoint": n != "b"})
    assert not failing["disjoint"] and failing["banks"]["a"]["census_disjoint"]


def test_frp_v2_exclusions_read_its_files_and_refuse_a_changed_one(tmp_path):
    from research.frp_v2_20261004 import spec as v2spec

    exclusions = tmp_path / v2spec.EXCLUSIONS_NAME
    exclusions.write_text(json.dumps([7, 8, 9]))
    report = {"training_exclusions": {"sha256": common.sha256_file(exclusions)}}
    (tmp_path / v2spec.NAMESPACE_REPORT_NAME).write_text(json.dumps(report))
    sets = namespaces.frp_v2_exclusions(tmp_path)
    assert sets["frp-v2 training exclusion file"] == [7, 8, 9]
    assert "frp-v2 bank phase2/seed4" in sets and "frp-v2 bank extension/seed0" in sets
    assert any(k.startswith("frp-v2 stream apex-frp-v2-train-v1/seed4/ext/actor4") for k in sets)
    assert "frp-v2 smoke phaseext/seed1" in sets
    exclusions.write_text(json.dumps([7, 8]))
    with pytest.raises(ValueError, match="does not hash"):
        namespaces.frp_v2_exclusions(tmp_path)
    with pytest.raises(FileNotFoundError):
        namespaces.frp_v2_exclusions(tmp_path / "missing")


def test_repo_domain_literals_include_earlier_banks_and_frp_v2_not_ours():
    literals = namespaces.repo_domain_literals()
    assert "apex-veto-v8-census-v1" in literals and "apex-veto-v8-screen-v1" in literals
    assert "apex-frp-v2-phase2-v1" in literals
    assert not set(literals) & set(spec.FRP_DOMAINS)


def test_lh1_domains_are_excluded():
    assert namespaces.NEWER_DOMAINS["apex-lh1-calibration-v1"] == ("worlds",)
    assert "apex-lh1-calibration-smoke-v1" in namespaces.NEWER_DOMAINS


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


def test_stream_prefix_table():
    streams = namespaces.stream_prefixes(prefix=3)
    assert len(streams) == 5 * spec.NUM_ACTORS + spec.NUM_ACTORS + 5
    assert all(len(v) == 3 for v in streams.values())
    assert "apex-frp-v3-train-v1/seed14/actor4[0:3]" in streams
    assert "apex-frp-v3-fidelity-v1/f6[0:3]" in streams
    report = namespaces.stream_report(streams, {next(iter(streams.values()))[0]})
    assert sum(r["skipped"] for r in report.values()) >= 1


# ----------------------------------------------------------------- analysis
def _hazard(deaths=None, exposure=None):
    table = evaluate.empty_hazard_table()
    for (band, window), n in (deaths or {}).items():
        table["deaths"][band][window] = n
    for (band, window), n in (exposure or {}).items():
        table["exposure"][band][window] = n
    return table


def _entry(hero, seed, mix, world, mi, surv=1.0, horizon=5000, prefix=None, table=None):
    return {
        "hero": hero,
        "seed": seed,
        "mix": mix,
        "world_seed": world,
        "horizon": horizon,
        "record": {"mass_integral": mi, "survival_fraction": surv},
        "prefix_h5000": prefix,
        "frame_stats": {"hazard": table or _hazard()},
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
    with pytest.raises(ValueError):
        analysis.seed_effect({"a": [1.0]})


def test_seed_lower_bound_is_the_two_sided_80_lower_end():
    from src.evaluation.screen_stats import stratified_mean_of_means

    by_mix = {"a": [1.0, 3.0, 5.0], "b": [10.0, 14.0, 9.0], "c": [0.0, 2.0, 4.0]}
    row = analysis.seed_lower_bound(by_mix)
    expected = stratified_mean_of_means(by_mix, confidence=0.80)
    assert row["lb90"] == expected["ci"][0] < row["mean_of_means"]
    assert row["mean_of_means"] == pytest.approx(expected["mean_of_means"])


def _summary5(mu=30.0, lb=5.0, scripted=3.0, surv=None, positive=5, seeds=5, per_seed_lb=None):
    survival = {"frozen": 0.0, "scripted": -0.01, "mixed": 0.01}
    survival.update(surv or {})
    per_seed = [
        {
            "seed": 10 + i,
            "hero": spec.CELL_PRIMARY,
            "effect": 1.0 if i < positive else -1.0,
            "own_world_bound": {"lb90": (per_seed_lb or [0.0] * seeds)[i]},
        }
        for i in range(seeds)
    ]
    return {
        "pooled": {"available": True, "mu": mu, "lb90": lb},
        "survival_by_mix": survival,
        "mean_delta_by_mix": {"frozen": 40.0, "scripted": scripted, "mixed": 30.0},
        "positive_seeds": positive,
        "per_seed": per_seed,
    }


def _pooled10(mu=25.0, lb=0.0):
    return {"pooled": {"available": True, "mu": mu, "lb90": lb}}


def test_decision_go_r_and_every_clause_boundary():
    ok = analysis.phase_r_decision(_summary5(), _pooled10(), True)
    assert ok["status"] == "GO_R" and ok["failed_clauses"] == []
    assert ok["decision_rule_sha256"] == spec.DECISION_RULE_SHA256 and ok["scope"]
    # boundaries are inclusive where the rule says >=, strict where it says > 0
    edge = analysis.phase_r_decision(
        _summary5(
            mu=25.0,
            lb=1e-9,
            scripted=0.0,
            surv={"frozen": -0.03, "scripted": -0.03, "mixed": -0.03},
            positive=4,
        ),
        _pooled10(mu=20.0),
        True,
    )
    assert edge["status"] == "GO_R"
    cases = {
        "c1_pooled_h5000": dict(mu=24.99),
        "c1_pooled_h5000 ": dict(lb=0.0),
        "c2_scripted": dict(scripted=-0.01),
        "c2_scripted ": dict(surv={"scripted": -0.0301}),
        "c3_frozen_mixed_survival": dict(surv={"frozen": -0.0301}),
        "c3_frozen_mixed_survival ": dict(surv={"mixed": -0.0301}),
        "c4_positive_seeds": dict(positive=3),
    }
    for name, kwargs in cases.items():
        d = analysis.phase_r_decision(_summary5(**kwargs), _pooled10(), True)
        assert d["status"] == "PARTIAL", name
        assert d["failed_clauses"] == [name.strip()], name
    d = analysis.phase_r_decision(_summary5(), _pooled10(mu=19.99), True)
    assert d["status"] == "PARTIAL" and d["failed_clauses"] == ["c5_prefix_and_h10000"]
    d = analysis.phase_r_decision(_summary5(), _pooled10(), False)
    assert d["status"] == "PARTIAL" and d["failed_clauses"] == ["c5_prefix_and_h10000"]
    assert "PREFIX_CONTROLS_FAILED" in d["status_qualifier"]
    assert analysis.phase_r_decision(_summary5(), _pooled10(), True)["status_qualifier"] is None


def test_survival_floor_tolerates_the_float_representation_of_minus_0_03():
    exact = (0.9 - 0.03) - 0.9  # -0.030000000000000027 (a delta exactly at the floor)
    assert exact < spec.SURVIVAL_FLOOR
    d = analysis.phase_r_decision(
        _summary5(surv={"frozen": exact, "scripted": exact, "mixed": exact}), _pooled10(), True
    )
    assert d["status"] == "GO_R", d["failed_clauses"]
    assert spec.SURVIVAL_TOLERANCE <= 1e-8
    for value in (-0.03 - 1e-6, -0.0301):  # a real shortfall still fails
        d = analysis.phase_r_decision(_summary5(surv={"scripted": value}), _pooled10(), True)
        assert d["failed_clauses"] == ["c2_scripted"]
    assert spec.summary_rules()["survival_tolerance"] == spec.SURVIVAL_TOLERANCE


def test_metric_refuses_a_record_that_would_be_read_at_the_wrong_horizon():
    lost_block = _entry("M3@60000", 10, "frozen", 1, 300.0, horizon=10000, prefix=None)
    with pytest.raises(ValueError, match="H5000 metric needs"):
        analysis.metric(lost_block, "mi5")
    with pytest.raises(ValueError, match="H5000 metric needs"):
        analysis.metric(lost_block, "surv5")
    direct = _entry("M3@60000", 10, "frozen", 1, 150.0, horizon=5000, prefix=None)
    assert analysis.metric(direct, "mi5") == 150.0  # a direct H5000 record is read as such
    no_horizon = {k: v for k, v in direct.items() if k != "horizon"}
    with pytest.raises(ValueError):
        analysis.metric(no_horizon, "mi5")


def test_decision_kill_v3_is_pooled_h5000_below_plus_10():
    d = analysis.phase_r_decision(_summary5(mu=9.99, lb=-3.0), _pooled10(), True)
    assert d["status"] == "KILL_V3" and "c1_pooled_h5000" in d["failed_clauses"]
    d = analysis.phase_r_decision(_summary5(mu=10.0, lb=-3.0), _pooled10(), True)
    assert d["status"] == "PARTIAL"  # +10 is not below +10
    d = analysis.phase_r_decision(_summary5(mu=-40.0, lb=-60.0), _pooled10(mu=-50), False)
    assert d["status"] == "KILL_V3" and d["status_qualifier"]
    # KILL-v3 is decided on the pooled delta alone, whatever else holds
    d = analysis.phase_r_decision(_summary5(mu=5.0, lb=1.0, scripted=50.0), _pooled10(), True)
    assert d["status"] == "KILL_V3"


def test_decision_invalid_analysis_cases():
    unavailable = _summary5()
    unavailable["pooled"] = {"available": False}
    assert analysis.phase_r_decision(unavailable, _pooled10(), True)["status"] == "INVALID_ANALYSIS"
    assert (
        analysis.phase_r_decision(_summary5(), {"pooled": {"available": False}}, True)["status"]
        == "INVALID_ANALYSIS"
    )
    partial_mixes = _summary5()
    del partial_mixes["survival_by_mix"]["scripted"]
    assert analysis.phase_r_decision(partial_mixes, _pooled10(), True)["status"] == (
        "INVALID_ANALYSIS"
    )


def test_candidate_selection_highest_lower_bound_ties_to_lowest_seed():
    summary = _summary5(per_seed_lb=[1.0, 7.5, -3.0, 7.5, 2.0])
    pick = analysis.candidate_selection(summary)
    assert pick["seed"] == 11 and pick["cell"] == spec.CELL_PRIMARY and pick["lb90"] == 7.5
    assert [r["seed"] for r in pick["ranking"]] == [11, 13, 14, 10, 12]
    assert analysis.candidate_selection(_summary5(per_seed_lb=[0.0] * 5))["seed"] == 10
    best_effect_not_best_bound = _summary5(per_seed_lb=[5.0, 4.0, 3.0, 2.0, 1.0])
    best_effect_not_best_bound["per_seed"][4]["effect"] = 99.0
    assert analysis.candidate_selection(best_effect_not_best_bound)["seed"] == 10


def test_metric_selection_and_cell_summary():
    nested = _entry(
        "M3@60000",
        10,
        "frozen",
        1,
        300.0,
        horizon=10000,
        prefix={"mass_integral": 200.0, "survival_fraction": 0.9},
    )
    assert analysis.metric(nested, "mi5") == 200.0 and analysis.metric(nested, "mi10") == 300.0
    assert analysis.metric(nested, "surv5") == 0.9 and analysis.metric(nested, "surv10") == 1.0
    with pytest.raises(ValueError):
        analysis.metric(_entry("x", 10, "frozen", 1, 1.0), "mi10")
    with pytest.raises(ValueError):
        analysis.metric(nested, "other")
    entries = []
    worlds = {s: {m: [10 * s + i for i in range(3)] for m in spec.MIXES} for s in (10, 11)}
    for s in (10, 11):
        for m in spec.MIXES:
            for i, w in enumerate(worlds[s][m]):
                entries.append(_entry("incumbent", s, m, w, 100.0 + i, surv=0.8))
                entries.append(_entry("M3@60000", s, m, w, 110.0 + 2 * i + (s - 10), surv=0.79))
    index = analysis.index_entries(entries)
    summary = analysis.cell_summary(index, {10: "M3@60000", 11: "M3@60000"}, worlds, "mi5", "surv5")
    assert [r["effect"] for r in summary["per_seed"]] == pytest.approx([11.0, 12.0])
    assert summary["survival_by_mix"]["frozen"] == pytest.approx(-0.01)
    assert summary["positive_seeds"] == 2 and summary["pooled"]["available"]
    assert summary["mean_delta_by_mix"]["scripted"] == pytest.approx(11.5)
    by_mix = summary["pooled_by_mix"]
    assert set(by_mix) == set(spec.MIXES) and by_mix["frozen"]["available"]
    assert by_mix["frozen"]["effects"] == pytest.approx([11.0, 12.0])  # per-seed per-mix means
    assert by_mix["frozen"]["lb90"] < by_mix["frozen"]["mu"] < by_mix["frozen"]["ub90"]
    assert all("lb90" in r["own_world_bound"] for r in summary["per_seed"])
    with pytest.raises(ValueError):
        analysis.index_entries(entries + entries[:1])


def test_mh_rate_ratio_matches_hand_values():
    out = analysis.mh_rate_ratio([(10, 1000, 5, 1000)], confidence=0.95)
    assert out["rate_ratio"] == pytest.approx(2.0)
    se = math.sqrt((15 * 1000 * 1000 / 2000**2) / ((10 * 1000 / 2000) * (5 * 1000 / 2000)))
    assert out["se_log"] == pytest.approx(se)
    z = 1.959963984540054
    assert out["ci"] == pytest.approx([2.0 * math.exp(-z * se), 2.0 * math.exp(z * se)])
    assert out["estimable"] and not out["lower_above_one"] and out["strata_usable"] == 1
    # a stratum only one arm reaches drops out
    two = analysis.mh_rate_ratio([(10, 1000, 5, 1000), (3, 500, 0, 0)])
    assert two["rate_ratio"] == pytest.approx(2.0) and two["strata_usable"] == 1
    assert two["events_candidate_all"] == 13 and two["events_candidate"] == 10
    # two strata: RR = (a1 N0_1/T1 + a2 N0_2/T2) / (b1 N1_1/T1 + b2 N1_2/T2)
    pair = analysis.mh_rate_ratio([(4, 100, 2, 200), (6, 400, 3, 100)])
    r = 4 * 200 / 300 + 6 * 100 / 500
    s = 2 * 100 / 300 + 3 * 400 / 500
    assert pair["rate_ratio"] == pytest.approx(r / s)
    clear = analysis.mh_rate_ratio([(60, 1000, 10, 1000)])
    assert clear["lower_above_one"] and clear["rate_ratio"] == pytest.approx(6.0)
    none = analysis.mh_rate_ratio([(0, 10, 0, 10)])
    assert none["rate_ratio"] is None and not none["estimable"] and none["reason"]
    assert analysis.mh_rate_ratio([(0, 10, 3, 10)])["rate_ratio"] == 0.0
    assert analysis.mh_rate_ratio([(3, 10, 0, 10)])["rate_ratio"] == math.inf
    with pytest.raises(ValueError):
        analysis.mh_rate_ratio([(-1, 10, 1, 10)])


def test_hazard_ratio_pools_world_band_window_strata():
    worlds = {10: {"frozen": [1], "scripted": [2]}}
    entries = []
    for mix, world in (("frozen", 1), ("scripted", 2)):
        cand = _hazard(
            deaths={("500-1000", "pre"): 2, ("300-500", "post"): 1},
            exposure={("500-1000", "pre"): 1000, ("300-500", "post"): 500, ("0-300", "pre"): 9000},
        )
        base = _hazard(
            deaths={("500-1000", "pre"): 1},
            exposure={("500-1000", "pre"): 1000, ("300-500", "post"): 500, ("0-300", "pre"): 9000},
        )
        entries.append(_entry("M3@60000", 10, mix, world, 1.0, table=cand))
        entries.append(_entry("incumbent", 10, mix, world, 1.0, table=base))
    index = analysis.index_entries(entries)
    out = analysis.hazard_ratio(index, {10: "M3@60000"}, worlds)
    # the 0-300 band is not a big-body band; every world adds 8 strata (4 bands x 2 windows)
    assert out["pooled"]["strata"] == 16 and out["bands"] == list(spec.BIG_BANDS_300)
    assert out["pooled"]["events_candidate_all"] == 6 and out["pooled"]["events_baseline_all"] == 2
    assert out["pooled"]["rate_ratio"] == pytest.approx(3.0)
    assert set(out["by_mix"]) == {"frozen", "scripted"} and list(out["by_seed"]) == ["10"]
    ge500 = analysis.hazard_ratio(index, {10: "M3@60000"}, worlds, spec.BIG_BANDS_500)
    assert ge500["pooled"]["events_candidate_all"] == 4 and ge500["pooled"]["strata"] == 12
    assert ge500["pooled"]["rate_ratio"] == pytest.approx(2.0)
    bare = _entry("incumbent", 10, "frozen", 1, 1.0)
    del bare["frame_stats"]
    with pytest.raises(ValueError, match="hazard table"):
        analysis.hazard_table(bare)


def test_learning_change_is_descriptive():
    first = {"per_seed": [{"seed": 10, "effect": 10.0}, {"seed": 11, "effect": 30.0}]}
    second = {"per_seed": [{"seed": 10, "effect": 25.0}, {"seed": 11, "effect": 20.0}]}
    change = analysis.learning_change(second, first)
    assert change["mean_change"] == pytest.approx(2.5) and change["role"] == "descriptive"
    assert change["change_60000_minus_30000"] == {"10": 15.0, "11": -10.0}
    assert analysis.learning_change(second, None) is None


# ----------------------------------------------------------------- evaluate plan
def test_the_plan_has_the_pre_registered_sizes():
    units = evaluate.build_units()
    primary = [u for u in units if u.tier == 1]
    descriptive = [u for u in units if u.tier == 2]
    runs = lambda rows: sum(len(u.worlds) for u in rows if not u.control)  # noqa: E731
    assert runs(primary) == 960 and runs(descriptive) == 480
    assert sum(len(u.worlds) for u in units if u.hero == "incumbent" and not u.control) == 480
    for hero in (spec.CELL_PRIMARY, spec.CELL_DESCRIPTIVE):
        assert sum(len(u.worlds) for u in units if u.hero == hero and not u.control) == 480
    assert {u.hero for u in descriptive} == {spec.CELL_DESCRIPTIVE}
    assert all(u.horizon == 10000 and u.prefix == 5000 for u in units if not u.control)
    controls = [u for u in units if u.control]
    assert len(controls) == 3 + 15 + 3 and all(
        u.horizon == 5000 and len(u.worlds) == 1 and u.prefix is None for u in controls
    )
    by_hero = {}
    for u in controls:
        by_hero.setdefault(u.hero, set()).add(u.seed)
    assert by_hero == {
        "incumbent": {10},
        spec.CELL_PRIMARY: set(spec.SEEDS),
        spec.CELL_DESCRIPTIVE: {10},
    }
    assert all(u.tier == 2 for u in controls if u.hero == spec.CELL_DESCRIPTIVE)
    assert len(units) == 201 and sum(len(u.worlds) for u in units) == 1461


def test_each_seed_plays_only_its_own_worlds_and_the_incumbent_once_per_world():
    units = evaluate.build_units()
    for seed in spec.SEEDS:
        bank = set(namespaces.eval_bank(seed))
        for u in units:
            if u.seed == seed and not u.control:
                assert set(u.worlds) <= bank
    seen = {}
    for u in units:
        if u.hero == "incumbent" and not u.control:
            for w in u.worlds:
                key = (u.seed, u.mix, w)
                assert key not in seen
                seen[key] = u.unit_id
    assert len(seen) == 480
    for u in units:
        if u.control:
            assert u.worlds == (namespaces.eval_bank(u.seed)[0],)


def test_sharding_is_complete_deterministic_balanced_and_tier_one_first():
    units = evaluate.build_units()
    shards = evaluate.shard_units(units, 3)
    flat = [u.unit_id for s in shards for u in s]
    assert sorted(flat) == sorted(u.unit_id for u in units) and len(set(flat)) == len(flat)
    assert evaluate.shard_units(units, 3) == shards
    largest = max(u.cost() for u in units)
    tier1 = [sum(u.cost() for u in s if u.tier == 1) for s in shards]
    total = [sum(u.cost() for u in s) for s in shards]
    assert max(tier1) - min(tier1) <= largest and max(total) - min(total) <= largest
    for rows in shards:
        tiers = [u.tier for u in rows]
        assert tiers == sorted(tiers)
    names = [n for u in units for n in evaluate.unit_record_names(u)]
    assert len(set(names)) == len(names)
    assert evaluate.plan_digest(units) == evaluate.plan_digest(list(units))
    changed = list(units)
    changed[0] = evaluate.Unit(**{**changed[0].__dict__, "horizon": 9999})
    assert evaluate.plan_digest(changed) != evaluate.plan_digest(units)
    summary = evaluate.plan_summary(units, 3)
    assert summary["tiers"]["1"]["episodes"] == 960 and summary["tiers"]["2"]["episodes"] == 480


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


def test_band_of_uses_lh1_bands():
    assert [evaluate.band_of(m) for m in (0, 299, 300, 499, 500, 999, 1000, 1499, 1500, 9000)] == [
        "0-300",
        "0-300",
        "300-500",
        "300-500",
        "500-1000",
        "500-1000",
        "1000-1500",
        "1000-1500",
        "1500+",
        "1500+",
    ]


def test_frame_stats_prefix_and_hazard_table():
    from src.evaluation.metrics import EvaluationMetricsAccumulator, PostStepState, StepEvents
    from src.simd_env.eval_engine import _DEATH_CAUSE_LABEL

    death_code = next(code for code, label in _DEATH_CAUSE_LABEL.items() if label == "self")
    observer = evaluate.FrameStats(2, prefix=3, split=2)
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
    table = stats["hazard"]
    # env 1: alive at frames 0 and 1 (mass 600 -> band 500-1000), died at frame 1 (window pre)
    assert table["exposure"]["500-1000"] == {"pre": 2, "post": 0}
    assert table["deaths"]["500-1000"] == {"pre": 1, "post": 0}
    assert stats["death"] == {"frame": 2, "mass": 600, "cause": "self"}
    assert stats["split_frame"] == 2 and stats["bands"] == list(spec.HAZARD_BANDS)
    # env 0: alive at all four frames (mass 20 -> 0-300); frames 0,1 are pre, 2,3 post
    assert observer.stats(0)["hazard"]["exposure"]["0-300"] == {"pre": 2, "post": 2}
    assert evaluate.FrameStats(1).prefix_result(0) is None
    assert evaluate.FrameStats(1).split == spec.HAZARD_SPLIT


def test_prefix_identity_check():
    block = {k: 1 for k in evaluate.PREFIX_KEYS}
    block["probes"] = {"food_eaten": 3}
    nested = {"hero": "h", "seed": 10, "mix": "frozen", "world_seed": 5, "prefix_h5000": block}
    control_record = {**block, "probes": {"food_eaten": 3, "safety_veto": {"x": 1}}, "seed": 5}
    control = {
        "hero": "h",
        "seed": 10,
        "mix": "frozen",
        "world_seed": 5,
        "control": True,
        "record": control_record,
    }
    assert evaluate.prefix_identity([nested, control])["pass"]
    control["record"] = {**control_record, "mass_integral": 2}
    result = evaluate.prefix_identity([nested, control])
    assert not result["pass"] and result["rows"][0]["differences"] == ["mass_integral"]
    assert not evaluate.prefix_identity([control])["pass"]  # no nested partner
    assert not evaluate.prefix_identity([nested])["pass"]  # no controls at all


def test_real_shard_needs_a_deadline(tmp_path):
    args = evaluate.parse_args(["run", "--shard", "0", "--out", str(tmp_path / "x")])
    assert evaluate.run_shard(args) == 2


def test_smoke_flags_go_together():
    with pytest.raises(SystemExit):
        evaluate.parse_args(["plan", "--smoke-frames", "10"])


def _provenance(commit="c0ffee", ratification_sha="r1", **override):
    """What a real shard's intent records about its code (git, ratification, package, rule)."""
    out = {
        "git": {"commit": commit},
        "ratification": {"sha256": ratification_sha, "commit": commit},
        "package": {"research/frp_v3_20261005/spec.py": "p1"},
        "decision_rule_sha256": spec.DECISION_RULE_SHA256,
    }
    out.update(override)
    return out


def _write_shard(directory: Path, units, entries, heroes, provenance=None):
    (directory / "records").mkdir(parents=True)
    common.write_new_json(
        directory / "intent.json",
        {"plan_digest": evaluate.plan_digest(units), "heroes": heroes, **(provenance or {})},
    )
    for entry in entries:
        common.write_new_json(directory / "records" / evaluate.record_name(entry), entry)


def _fake_records(units, gains, rng, tiers=(1, 2), prefix_ok=True):
    """One record per planned (hero, world, mix); candidates gain ``gains[hero]`` mass."""
    heroes: Dict[str, Any] = {}
    entries: List[Dict[str, Any]] = []
    for unit in units:
        if unit.tier not in tiers:
            continue
        sha = f"{abs(hash(unit.hero)) % 10**8:064d}"
        heroes[f"{unit.hero}|s{unit.seed}"] = {"path": "/x", "sha256": sha}
        for w in unit.worlds:
            base = 100.0 + rng.normal(0, 3)
            mi = base + gains.get(unit.hero, 0.0)
            if unit.control:
                record = {k: 1 for k in evaluate.PREFIX_KEYS}
                record["mass_integral"] = 7.0
                entry = _entry(unit.hero, unit.seed, unit.mix, w, mi, 1.0)
                entry.update({"control": True, "record": record, "prefix_h5000": None})
            else:
                prefix_block = {k: 1 for k in evaluate.PREFIX_KEYS}
                prefix_block.update({"mass_integral": mi, "survival_fraction": 1.0})
                prefix_block["mass_integral"] = mi
                entry = _entry(
                    unit.hero,
                    unit.seed,
                    unit.mix,
                    w,
                    2 * mi,
                    1.0,
                    horizon=unit.horizon,
                    prefix=prefix_block,
                )
            entry["hero_sha256"] = sha
            entries.append(entry)
    return heroes, entries


def test_merge_smoke_plan_end_to_end(tmp_path):
    units = evaluate.build_units(smoke_frames=10)
    rng = np.random.default_rng(0)
    heroes, entries = _fake_records(
        units, {spec.CELL_PRIMARY: 30.0, spec.CELL_DESCRIPTIVE: 10.0}, rng
    )
    # make the controls match their nested partners (the smoke record is the prefix block)
    nested = {
        (e["hero"], e["seed"], e["mix"], e["world_seed"]): e
        for e in entries
        if not e.get("control")
    }
    for e in entries:
        if e.get("control"):
            partner = nested[(e["hero"], e["seed"], e["mix"], e["world_seed"])]
            e["record"] = dict(partner["prefix_h5000"])
    _write_shard(tmp_path / "shard-0", units, entries, heroes)
    args = evaluate.parse_args(
        [
            "merge",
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
    assert summary["decision"] == {"status": "SMOKE_NO_DECISION"}
    assert summary["tier1_complete"] and summary["tier2_complete"]
    assert summary["missing_tier1_count"] == 0 and summary["prefix_identity"]["pass"]
    assert summary["promotion_authorized"] is False
    assert summary["decision_rule_sha256"] == summary["decision_rule_sha256_readme"]
    analysis_block = summary["analysis"]
    assert analysis_block["decision"]["cell"] == spec.CELL_PRIMARY
    assert analysis_block["decision"]["status"] in ("GO_R", "PARTIAL")  # smoke worlds: 2 per mix
    assert analysis_block["candidate_selection"]["seed"] in spec.SEEDS[:2]
    assert "learning_change" in analysis_block and analysis_block["descriptive_complete"]
    cells = analysis_block["cells"]
    assert set(cells) == set(spec.CELL_ORDER)
    assert cells[spec.CELL_PRIMARY]["h5000_prefix"]["pooled"]["mu"] == pytest.approx(30.0, abs=8)
    assert cells[spec.CELL_PRIMARY]["hazard_ge300"]["pooled"]["strata"] > 0


def test_merge_decision_needs_only_tier_one_and_reports_missing_records(tmp_path):
    units = evaluate.build_units(smoke_frames=10)
    rng = np.random.default_rng(1)
    heroes, entries = _fake_records(units, {spec.CELL_PRIMARY: 5.0}, rng, tiers=(1,))
    _write_shard(tmp_path / "s", units, entries, heroes)
    args = evaluate.parse_args(
        [
            "merge",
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
    assert summary["tier1_complete"] and not summary["tier2_complete"]
    assert summary["missing_tier2_count"] > 0 and summary["missing_tier1_count"] == 0
    assert summary["analysis"]["descriptive_complete"] is False
    assert set(summary["analysis"]["cells"]) == {spec.CELL_PRIMARY}
    empty = tmp_path / "e"
    _write_shard(empty, units, [], {})
    args = evaluate.parse_args(
        [
            "merge",
            "--smoke-frames",
            "10",
            "--smoke-candidate",
            "/x",
            "--shard-dirs",
            str(empty),
            "--out",
            str(tmp_path / "m2"),
        ]
    )
    assert evaluate.merge(args) == 0
    summary = common.read_json(tmp_path / "m2" / "summary.json")
    assert "analysis" not in summary and not summary["tier1_complete"]
    assert summary["missing_tier1_count"] > 0 and not summary["prefix_identity"]["pass"]


def test_real_merge_statuses_follow_completeness_and_the_pinned_rule(tmp_path, monkeypatch):
    units = evaluate.build_units(smoke_frames=10)
    smoke_settings = evaluate.phase_settings(10)
    smoke_bank = evaluate.seed_bank
    monkeypatch.setattr(evaluate, "build_units", lambda smoke_frames=None: units)
    monkeypatch.setattr(evaluate, "phase_settings", lambda smoke_frames=None: smoke_settings)
    monkeypatch.setattr(evaluate, "seed_bank", lambda seed, smoke: smoke_bank(seed, True))
    monkeypatch.setattr(evaluate, "training_exploration", lambda root=None: {"runs": {}})
    rng = np.random.default_rng(2)
    heroes, entries = _fake_records(units, {spec.CELL_PRIMARY: 5.0}, rng, tiers=(1,))
    _write_shard(tmp_path / "s", units, entries, heroes, _provenance())

    def merged(name):
        args = evaluate.parse_args(
            ["merge", "--shard-dirs", str(tmp_path / "s"), "--out", str(tmp_path / name)]
        )
        assert evaluate.merge(args) == 0
        return common.read_json(tmp_path / name / "summary.json")

    summary = merged("a")  # a real (non-smoke) merge: tier 1 complete, prefix controls differ
    assert summary["provenance"]["ok"] and summary["provenance"]["commit"] == "c0ffee"
    assert summary["decision"]["status"] in ("KILL_V3", "PARTIAL")
    assert summary["decision"]["clauses"]["c5_prefix_and_h10000"]["prefix_identity_pass"] is False
    assert "PREFIX_CONTROLS_FAILED" in summary["decision"]["status_qualifier"]
    monkeypatch.setattr(spec, "decision_rule_sha256", lambda text=None: "0" * 64)
    summary = merged("b")
    assert summary["decision"]["status"] == "INVALID_ANALYSIS"
    assert "decision rule" in summary["decision"]["reason"]


def _real_merge_env(monkeypatch):
    """Patch the plan and banks to the smoke ones so a real (non-smoke) merge runs on fakes."""
    units = evaluate.build_units(smoke_frames=10)
    smoke_settings = evaluate.phase_settings(10)
    smoke_bank = evaluate.seed_bank
    monkeypatch.setattr(evaluate, "build_units", lambda smoke_frames=None: units)
    monkeypatch.setattr(evaluate, "phase_settings", lambda smoke_frames=None: smoke_settings)
    monkeypatch.setattr(evaluate, "seed_bank", lambda seed, smoke: smoke_bank(seed, True))
    monkeypatch.setattr(evaluate, "training_exploration", lambda root=None: {"runs": {}})
    return units


def _merge(tmp_path, shard_dirs, name, *extra):
    args = evaluate.parse_args(
        ["merge", "--shard-dirs", *map(str, shard_dirs), "--out", str(tmp_path / name), *extra]
    )
    assert evaluate.merge(args) == 0
    return common.read_json(tmp_path / name / "summary.json")


def test_merge_requires_every_shard_to_share_one_commit_and_ratification(tmp_path, monkeypatch):
    units = _real_merge_env(monkeypatch)
    rng = np.random.default_rng(3)
    heroes, entries = _fake_records(units, {spec.CELL_PRIMARY: 40.0}, rng, tiers=(1,))
    nested = {
        (e["hero"], e["seed"], e["mix"], e["world_seed"]): e
        for e in entries
        if not e.get("control")
    }
    for e in entries:  # make the controls match their nested prefixes (prefix identity passes)
        if e.get("control"):
            e["record"] = dict(
                nested[(e["hero"], e["seed"], e["mix"], e["world_seed"])]["prefix_h5000"]
            )
    half = len(entries) // 2
    first, second = entries[:half], entries[half:]
    cases = {
        "same": (_provenance(), _provenance(), None),
        "commit": (_provenance(), _provenance(commit="newer"), "commit"),
        "ratification": (_provenance(), _provenance(ratification_sha="r2"), "ratification_sha256"),
        "package": (_provenance(), _provenance(package={"x": "other"}), "package"),
        "rule": (
            _provenance(),
            _provenance(decision_rule_sha256="0" * 64),
            "decision_rule_sha256",
        ),
    }
    for name, (a, b, differs) in cases.items():
        _write_shard(tmp_path / f"{name}-0", units, first, heroes, a)
        _write_shard(tmp_path / f"{name}-1", units, second, heroes, b)
        summary = _merge(tmp_path, [tmp_path / f"{name}-0", tmp_path / f"{name}-1"], f"m-{name}")
        assert summary["tier1_complete"], name
        if differs is None:
            assert summary["provenance"]["ok"], summary["provenance"]
            assert summary["decision"]["status"] in ("GO_R", "PARTIAL", "KILL_V3")
            assert "decision" in summary["analysis"]
            continue
        problems = summary["provenance"]["problems"]
        assert not summary["provenance"]["ok"] and any(differs in p for p in problems), name
        assert summary["decision"]["status"] == "INVALID_ANALYSIS", name
        assert summary["decision"]["problems"] == problems
        assert "analysis" not in summary  # no number is computed from mixed code


def test_the_decision_uses_tier_one_prefix_controls_only(tmp_path, monkeypatch):
    """Clause (5)'s controls are the incumbent's and M3@60000's. A failed descriptive M3@30000
    control is reported on its own and cannot flip a tier-1 decision (which would otherwise
    depend on whether the descriptive tier had been run before the merge)."""
    units = _real_merge_env(monkeypatch)
    rng = np.random.default_rng(5)
    heroes, entries = _fake_records(
        units, {spec.CELL_PRIMARY: 40.0, spec.CELL_DESCRIPTIVE: 10.0}, rng
    )
    nested = {
        (e["hero"], e["seed"], e["mix"], e["world_seed"]): e
        for e in entries
        if not e.get("control")
    }
    for e in entries:
        if e.get("control"):
            partner = nested[(e["hero"], e["seed"], e["mix"], e["world_seed"])]
            e["record"] = dict(partner["prefix_h5000"])
    controls = [e for e in entries if e.get("control")]
    assert {e["hero"] for e in controls} == {analysis.INCUMBENT, *spec.CELL_ORDER}

    def merged(name, broken_hero=None):
        copies = []
        for e in entries:
            e = json.loads(json.dumps(e))
            if broken_hero and e.get("control") and e["hero"] == broken_hero:
                e["record"]["mass_integral"] += 1.0
            copies.append(e)
        _write_shard(tmp_path / name, units, copies, heroes, _provenance())
        return _merge(tmp_path, [tmp_path / name], f"m-{name}")

    clean = merged("clean")
    assert clean["prefix_identity"]["pass"] and clean["prefix_identity_descriptive"]["pass"]
    assert "descriptive_qualifier" not in clean
    assert clean["decision"]["clauses"]["c5_prefix_and_h10000"]["prefix_identity_pass"] is True
    tier2 = merged("tier2", broken_hero=spec.CELL_DESCRIPTIVE)
    assert tier2["prefix_identity"]["pass"] and not tier2["prefix_identity_descriptive"]["pass"]
    assert "DESCRIPTIVE_PREFIX_CONTROL_FAILED" in tier2["descriptive_qualifier"]
    assert tier2["decision"]["status"] == clean["decision"]["status"]
    assert tier2["decision"]["status_qualifier"] is None
    assert tier2["analysis"]["decision"]["clauses"] == clean["analysis"]["decision"]["clauses"]
    tier1 = merged("tier1", broken_hero=spec.CELL_PRIMARY)
    assert not tier1["prefix_identity"]["pass"]
    assert "PREFIX_CONTROLS_FAILED" in tier1["decision"]["status_qualifier"]
    incumbent = merged("incumbent", broken_hero=analysis.INCUMBENT)
    assert "PREFIX_CONTROLS_FAILED" in incumbent["decision"]["status_qualifier"]
    # analyze() defaults to the same tier-1 controls
    settings = evaluate.phase_settings(10)
    broken = [json.loads(json.dumps(e)) for e in entries]
    for e in broken:
        if e.get("control") and e["hero"] == spec.CELL_DESCRIPTIVE:
            e["record"]["mass_integral"] += 1.0
    result = evaluate.analyze(broken, settings["seeds"], True, True)
    assert result["decision"]["clauses"]["c5_prefix_and_h10000"]["prefix_identity_pass"] is True


def test_merge_provenance_needs_a_ratified_commit_equal_to_the_git_commit(tmp_path, monkeypatch):
    units = _real_merge_env(monkeypatch)
    rng = np.random.default_rng(4)
    heroes, entries = _fake_records(units, {spec.CELL_PRIMARY: 5.0}, rng, tiers=(1,))
    bad = {
        "no-ratification": {"ratification": None},
        "other-ratified-commit": {"ratification": {"sha256": "r1", "commit": "other"}},
        "no-commit": {"git": {}},
    }
    for name, override in bad.items():
        _write_shard(tmp_path / name, units, entries, heroes, _provenance(**override))
        summary = _merge(tmp_path, [tmp_path / name], f"m-{name}")
        assert summary["decision"]["status"] == "INVALID_ANALYSIS", name
        assert not summary["provenance"]["ok"], name
    # a smoke merge needs the shards to agree but not to carry a ratification
    smoke = evaluate.shard_provenance([{"heroes": {}}, {"heroes": {}}], smoke=True)
    assert smoke["ok"] and smoke["commit"] is None and smoke["shards"] == 2
    assert not evaluate.shard_provenance([{"heroes": {}}], smoke=False)["ok"]
    disagree = evaluate.shard_provenance([{"git": {"commit": "a"}}, {"git": {"commit": "b"}}], True)
    assert not disagree["ok"]
    assert evaluate.shard_provenance([], smoke=False)["ok"]  # no shard, nothing to disagree


def test_resume_provenance_problems_flag_code_drift(monkeypatch):
    monkeypatch.setattr(common, "package_hashes", lambda: {"f.py": "h1"})
    previous = {"git": {"commit": "c1"}, "package": {"f.py": "h1"}, "ratification": {"sha256": "r"}}
    assert evaluate.resume_provenance_problems(previous, "c1", "r", smoke=False) == []
    assert evaluate.resume_provenance_problems(previous, "c1", None, smoke=True) == []
    assert any(
        "commit" in p for p in evaluate.resume_provenance_problems(previous, "c2", "r", False)
    )
    assert any(
        "ratification" in p
        for p in evaluate.resume_provenance_problems(previous, "c1", "r2", False)
    )
    monkeypatch.setattr(common, "package_hashes", lambda: {"f.py": "h2"})
    assert any(
        "package" in p for p in evaluate.resume_provenance_problems(previous, "c1", "r", False)
    )


def test_resume_refuses_a_shard_started_at_another_commit(tmp_path, monkeypatch):
    """``evaluate run --resume`` after a code change (a new commit, re-ratified) must not append
    records produced by new code to a shard whose intent names the old code."""
    units = evaluate.build_units(smoke_frames=10)
    out = tmp_path / "shard-0"
    shard_units = evaluate.shard_units(units, 1)[0]
    (out / "records").mkdir(parents=True)
    common.write_new_json(
        out / "intent.json",
        {
            "plan_digest": evaluate.plan_digest(units),
            "my_units": [u.unit_id for u in shard_units],
            "git": {"commit": "old"},
            "package": common.package_hashes(),
        },
    )
    args = evaluate.parse_args(
        [
            "run",
            "--shard",
            "0",
            "--shards",
            "1",
            "--out",
            str(out),
            "--resume",
            "--smoke-frames",
            "10",
            "--smoke-candidate",
            "/x",
        ]
    )
    heroes = {(u.hero, u.seed): ("/x", "0" * 64) for u in units}
    monkeypatch.setattr(common, "git_state", lambda: {"commit": "new", "dirty_paths": ""})
    monkeypatch.setattr(
        evaluate, "snapshot", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran"))
    )
    rc = evaluate._run_shard_body(
        args, out, units, shard_units, evaluate.plan_digest(units), heroes, None, {}, {}, None
    )
    assert rc == 2 and not list((out / "records").iterdir())


def test_resolve_heroes_reads_the_completed_runs(tmp_path, monkeypatch):
    seeds = (10, 11)
    for seed in seeds:
        run = spec.train_dir(seed, tmp_path)
        marks = {}
        for mark in spec.MARKS:
            path = tmp_path / f"s{seed}-u{mark}.pth"
            path.write_bytes(f"{seed}-{mark}".encode())
            marks[str(mark)] = {"path": str(path), "sha256": common.sha256_file(path)}
        (run).mkdir(parents=True)
        (run / "result.json").write_text(json.dumps({"status": "ok", "marks": marks}))
    champion = tmp_path / spec.PARENT[0]
    champion.write_bytes(b"champion")
    monkeypatch.setattr(spec, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setattr(spec, "PARENT", (spec.PARENT[0], common.sha256_file(champion)))
    heroes = evaluate.resolve_heroes(seeds, train_root=tmp_path)
    assert set(heroes) == {(h, s) for s in seeds for h in ("incumbent", *spec.CELL_ORDER)}
    assert heroes[("M3@30000", 11)][0].endswith("s11-u30000.pth")
    assert heroes[(spec.CELL_PRIMARY, 10)][0].endswith("s10-u60000.pth")
    (tmp_path / "s10-u60000.pth").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="does not hash"):
        evaluate.resolve_heroes(seeds, train_root=tmp_path)


def test_training_exploration_reads_completed_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(spec, "RUN_ORDER", (("M3", 10), ("M3", 11)))
    run = spec.train_dir(10, tmp_path)
    (run / "recovery-1").mkdir(parents=True)
    (run / "recovery-1" / "result.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "exploration_filter": "route",
                "roster_mode": "mix_sampled",
                "exploration_by_actor": [
                    {"nominal_epsilon": 0.1, "effective_nongreedy_rate": 0.05}
                ],
                "exploration_merged": {"retained_fraction": 0.6},
                "gate_world_by_mix": {"episodes": {"frozen": 3}},
                "gate_world_hazard": {"hazard_per_1k_frames": 0.1},
            }
        )
    )
    (run / "result.json").write_text(json.dumps({"status": "guard_stopped"}))
    out = evaluate.training_exploration(tmp_path)["runs"]
    assert out["seed10"]["effective_nongreedy_rate"] == [0.05]
    assert out["seed10"]["by_mix"] == {"episodes": {"frozen": 3}}
    assert out["seed10"]["roster_mode"] == "mix_sampled"
    assert out["seed11"]["available"] is False


# ----------------------------------------------------------------- training driver
def test_apex_train_command_flags(tmp_path):
    cmd = train_driver.apex_train_command(12, tmp_path, tmp_path / "step0.pth")
    text = " ".join(cmd)
    for flag in (
        "--gate-world-spec",
        "--max-replay-ratio 16.0",
        "--save-at-updates 0,30000,60000",
        "--max-learner-updates 60000",
        "--num-actors 5",
        "--resume-mode weights-only",
        f"--seed {spec.run_seed(12)}",
        "--actor-board-scale 1.0",
        "--actor-food-multiplier 1.0",
        "--actor-boost-exploration-rate 0.0",
        "--actor-danger-exploration-rate 0.0",
        "--stop-file",
        "--actor-env-num-snakes 6",
        str(spec.ARM_CONFIGS["M3"]),
    ):
        assert flag in text
    off = " ".join(
        train_driver.apex_train_command(
            10, tmp_path, tmp_path / "s.pth", learning_off_frames=300000
        )
    )
    assert "--learning-off --max-environment-transitions 300000" in off
    assert "--max-replay-ratio" not in off and "--save-at-updates" not in off


def test_the_plan_prints_five_runs(capsys):
    assert train_driver.main(["plan"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 5
    for seed, line in zip(spec.SEEDS, lines):
        assert f"--seed {spec.run_seed(seed)}" in line and f"arm-M3/seed-{seed}/" in line


def test_gate_world_spec_is_the_mixed_roster_arm_m_world(tmp_path):
    exclusions = {"path": str(tmp_path / "ex.json"), "sha256": "0" * 64}
    built = gw.GateWorldSpec.from_mapping(train_driver.gate_world_spec(11, exclusions))
    assert built.roster_mode == "mix_sampled" and built.horizon == 10000
    assert built.veto == "v8" and built.explore_through_veto and built.veto_lambda == 8.0
    assert built.explore_filter == "route" and built.roster_width == 5
    assert built.purpose_for(4) == "seed11/actor4" and built.seed_domain == spec.TRAIN_DOMAIN
    assert built.profile_digest == spec.PROFILE_DIGEST and len(built.pool) == 4
    assert len({sha for _, sha in built.pool}) == 4
    frozen = train_driver.gate_world_spec(11, exclusions, roster_mode="frozen")
    assert "roster_mode" not in frozen  # the FRP-v2 spec shape
    assert train_driver.gate_world_spec(11, exclusions, horizon=300)["horizon"] == 300


def _write_mark(path: Path, state: Dict[str, Any]) -> str:
    torch.save(state, path)
    sha = common.sha256_file(path)
    Path(f"{path}.sha256").write_text(f"{sha}  {path.name}\n")
    return sha


def _checkpoint(seed: int = 0) -> Dict[str, Any]:
    from src.model.apex_network import ApexNetwork

    torch.manual_seed(seed)
    net = ApexNetwork(61, 512, 6)
    return {
        "policy_type": "apex",
        "dqn_state_dict": net.state_dict(),
        "target_dqn_state_dict": net.state_dict(),
        **spec.CONTRACT,
    }


def _by_mix(episodes=(5, 4, 6), scripted=None, slots=None):
    """A run summary's ``gate_world.by_mix`` block as the actors build it: every episode has
    ``ROSTER_WIDTH`` opponent slots, 0 / 5 / 2 of them scripted in a frozen / scripted / mixed
    episode (``scripted`` / ``slots`` override the exact counts)."""
    counts = dict(zip(spec.MIXES, episodes))
    expected = sum(counts[m] * spec.SCRIPTED_SLOTS_PER_EPISODE[m] for m in spec.MIXES)
    return {
        "episodes": counts,
        "opponent_slots": spec.ROSTER_WIDTH * sum(episodes) if slots is None else slots,
        "scripted_opponent_slots": expected if scripted is None else scripted,
    }


def test_verify_run_checks_marks_u0_and_the_realised_roster(tmp_path):
    step0_checkpoint = _checkpoint(3)
    step0_path = tmp_path / "step0.pth"
    torch.save(step0_checkpoint, step0_path)
    marks = {}
    for mark in spec.SAVED_MARKS:
        state = {
            "dqn_state_dict": step0_checkpoint["dqn_state_dict"],
            "target_dqn_state_dict": step0_checkpoint["dqn_state_dict"],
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
        "gate_world": {"hazard": {"hazard_per_1k_frames": 0.1}, "by_mix": _by_mix()},
    }
    (tmp_path / "run_summary.json").write_text(json.dumps(summary))
    result = train_driver.verify_run(tmp_path, step0_path, spec.SAVED_MARKS)
    assert result["ok"], result["reasons"]
    assert result["gate_world_by_mix"]["scripted_opponent_slots"] == 4 * 5 + 6 * 2
    # a run whose summary shows a mix never played, or no scripted slot, is not ok
    for by_mix, needle in (
        (_by_mix(episodes=(5, 0, 6)), "'scripted' was never played"),
        (_by_mix(scripted=0), "no scripted opponent slot"),
        (None, "no per-mix block"),
    ):
        broken = {**summary, "gate_world": {"by_mix": by_mix}}
        (tmp_path / "run_summary.json").write_text(json.dumps(broken))
        result = train_driver.verify_run(tmp_path, step0_path, spec.SAVED_MARKS)
        assert not result["ok"] and any(needle in r for r in result["reasons"]), needle
    (tmp_path / "run_summary.json").write_text(json.dumps(summary))
    other = _checkpoint(4)
    torch.save({**other, "step_count": 0}, tmp_path / "apex_mark_u0.pth")
    result = train_driver.verify_run(tmp_path, step0_path, spec.SAVED_MARKS)
    assert not result["ok"] and any("does not hash" in r for r in result["reasons"])


def test_scripted_slot_constants_match_the_strict_roster_plan():
    """The per-run slot accounting rests on 0 / 5 / 2 scripted slots per episode: the real
    strict plan (same table F6 checks against dev_screen) has exactly those."""
    plan = gr.StrictRosterPlan(spec.pool_paths(), spec.ROSTER_WIDTH)
    for mix in spec.MIXES:
        assert plan.scripted_slots(mix) == spec.SCRIPTED_SLOTS_PER_EPISODE[mix]
        for index in range(2 * plan.period):  # constant over the whole rotation
            assert plan.kinds(mix, index).count("scripted") == plan.scripted_slots(mix)
    assert common.SCRIPTED_SLOTS_MEAN == pytest.approx(7 / 3)
    assert common.SCRIPTED_SLOTS_VAR == pytest.approx(38 / 9)
    assert fidelity.share_problems is common.share_problems


def test_roster_realisation_accepts_an_iid_draw_and_gates_frequency_and_accounting():
    problems = train_driver.roster_realisation_problems
    ok = {"gate_world": {"by_mix": _by_mix((100, 98, 105))}}
    assert problems(ok) == []
    # an iid draw's usual fluctuation (about 2 sigma) is not a failure
    assert problems({"gate_world": {"by_mix": _by_mix((120, 90, 90))}}) == []
    # a sampler/actor desync: one mix over-represented far beyond 5 sigma
    skewed = problems({"gate_world": {"by_mix": _by_mix((200, 50, 50))}})
    assert any(p.startswith("episode shares") and "'frozen'" in p for p in skewed)
    assert any(p.startswith("episode shares") and "'scripted'" in p for p in skewed)
    # shares just inside the per-mix 5-sigma bound but the scripted mean outside it
    only_scripted = problems({"gate_world": {"by_mix": _by_mix((60, 140, 100))}})
    assert [p.split(":")[0] for p in only_scripted] == ["scripted slots"]
    # slot accounting is exact: wrong roster width, or scripted slots missing from the worlds
    wide = problems({"gate_world": {"by_mix": _by_mix((100, 98, 105), slots=1000)}})
    assert any("opponent slots for 303 episodes" in p for p in wide)
    fewer = problems({"gate_world": {"by_mix": _by_mix((100, 98, 105), scripted=98 * 5)}})
    assert any("scripted opponent slots for episodes" in p for p in fewer)
    more = problems({"gate_world": {"by_mix": _by_mix((100, 98, 105), scripted=98 * 5 + 211)}})
    assert any("scripted opponent slots for episodes" in p for p in more)
    # presence still reported first; no episodes at all returns only the presence problems
    none = problems({"gate_world": {"by_mix": _by_mix((0, 0, 0))}})
    assert len([p for p in none if "never played" in p]) == 3 and "no scripted" in " ".join(none)
    assert not any(p.startswith("episode shares") for p in none)
    assert problems({"gate_world": {}}) == [
        "run summary has no per-mix block (not a mixed-roster run)"
    ]


def test_roster_realisation_false_alarm_rate_is_negligible_for_the_real_sampler():
    """The real sampler's per-actor streams, finished-episode counts like a real run's (~60 per
    actor, 5 actors): the 5-sigma gate never fires on them."""
    plan = gr.StrictRosterPlan(spec.pool_paths(), spec.ROSTER_WIDTH)
    for seed in spec.SEEDS:
        counts = {m: 0 for m in spec.MIXES}
        for actor in range(spec.NUM_ACTORS):
            purpose = spec.train_purpose(seed).format(actor_id=actor)
            for mix in gr.mix_stream(spec.TRAIN_DOMAIN, purpose, 60):
                counts[mix] += 1
        block = _by_mix(tuple(counts[m] for m in spec.MIXES))
        assert sum(counts.values()) == 300
        assert train_driver.roster_realisation_problems({"gate_world": {"by_mix": block}}) == []
        assert block["scripted_opponent_slots"] == sum(
            counts[m] * plan.scripted_slots(m) for m in spec.MIXES
        )


def test_run_status_and_completed_dir(tmp_path):
    assert train_driver.run_status(10, tmp_path) is None
    run = spec.train_dir(10, tmp_path)
    run.mkdir(parents=True)
    assert train_driver.run_status(10, tmp_path) == "incomplete"
    (run / "result.json").write_text(json.dumps({"status": "guard_stopped"}))
    assert train_driver.run_status(10, tmp_path) == "guard_stopped"
    (run / "recovery-1").mkdir()
    (run / "recovery-1" / "result.json").write_text(json.dumps({"status": "failed"}))
    assert train_driver.run_status(10, tmp_path) == "failed"
    (run / "recovery-2").mkdir()
    (run / "recovery-2" / "result.json").write_text(json.dumps({"status": "ok"}))
    assert train_driver.run_status(10, tmp_path) == "ok"
    assert train_driver.completed_run_dir(10, tmp_path) == run / "recovery-2"
    with pytest.raises(FileNotFoundError):
        train_driver.completed_run_dir(11, tmp_path)


def test_preflight_rejects_unknown_seeds_and_existing_dirs(tmp_path):
    with pytest.raises(ValueError, match="unknown seed"):
        train_driver.preflight(3, tmp_path / "x")
    existing = tmp_path / "there"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        train_driver.preflight(10, existing)


# ----------------------------------------------------------------- supervision
def _state(power=True, thermal=True):
    return {
        "power_ok": power,
        "ac_power": power,
        "lid_open": True,
        "thermal_ok": thermal,
        "thermal_reasons": [] if thermal else ["thermal_warning_level=1"],
    }


def test_guard_poller_and_child_env():
    poller = supervise.GuardPoller(thermal_grace_seconds=100)
    assert poller.observe(_state(), 0) is None
    assert poller.observe(_state(thermal=False), 10) is None
    assert poller.observe(_state(thermal=False), 105) is None
    assert poller.observe(_state(thermal=False), 111).startswith("thermal")
    assert supervise.GuardPoller().observe(_state(power=False), 0).startswith("power")
    env = supervise.child_env({"OMP_NUM_THREADS": "8"})
    assert env["OMP_NUM_THREADS"] == "1" and env["SNAKE_DQN_DEVICE"] == "cpu"
    assert env["PYTHONPATH"] == str(spec.REPO)


# ----------------------------------------------------------------- fidelity helpers
def test_june_death_formula_with_cap_8():
    assert fidelity.death_reward_expected(50) == pytest.approx(-6.0)  # cap 8 is the default
    assert fidelity.death_reward_expected(150, 8.0) == pytest.approx(-12.0)
    assert fidelity.death_reward_expected(1200, 8.0) == -75.0
    assert fidelity.death_reward_expected(2000, 8.0) == -75.0
    assert fidelity.death_reward_expected(300, 2.0) == -21.0


def test_reward_problems_detect_floor_and_clamp():
    death = {
        "reward": -75.0,
        "done": True,
        "post_mass": 1200,
        "breakdown": {"death": -75.0, "clamp_delta": 0.0},
    }
    assert fidelity.reward_problems(death, 8.0) == []
    floored = {
        "reward": -3.0,
        "done": True,
        "post_mass": 300,
        "breakdown": {"death": -21.0, "clamp_delta": 18.0},
    }
    assert fidelity.reward_problems(floored, 8.0)
    ok = {
        "reward": 0.01 + 0.025,
        "done": False,
        "post_mass": 20,
        "breakdown": {"survival": 0.01, "food_shaping": 0.025},
    }
    assert fidelity.reward_problems(ok, 8.0) == []
    clamped = {
        "reward": 1.25,
        "done": False,
        "post_mass": 20,
        "breakdown": {"food": 0.375, "kill": 1.25, "clamp_delta": -0.375},
    }
    assert fidelity.reward_problems(clamped, 8.0) == []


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


def test_share_and_scripted_slot_checks():
    n = 3000
    assert fidelity.share_problems({"frozen": 1000, "scripted": 1000, "mixed": 1000}) == []
    skew = fidelity.share_problems({"frozen": 1300, "scripted": 900, "mixed": 800})
    assert len(skew) >= 1 and any("frozen" in p for p in skew)
    assert fidelity.share_problems({}) == ["no draws"]
    assert fidelity.SCRIPTED_SLOTS_MEAN == pytest.approx(7 / 3)
    assert fidelity.SCRIPTED_SLOTS_VAR == pytest.approx(38 / 9)
    assert fidelity.scripted_slot_problems(7 / 3, n) == []
    assert fidelity.scripted_slot_problems(7 / 3 + 0.14, n) == []  # 3.7 sigma at n = 3000
    assert fidelity.scripted_slot_problems(7 / 3 + 0.2, n)
    assert fidelity.scripted_slot_problems(0.0, n)


def _pool(n=4):
    return tuple((f"/tmp/p{i}.pth", f"{i:064x}") for i in range(n))


def test_sampler_checks_pass_for_the_real_sampler_and_fail_a_biased_one(monkeypatch):
    plan = gr.StrictRosterPlan(spec.pool_paths(), 5)
    purposes = [spec.train_purpose(10).format(actor_id=i) for i in range(5)]
    rows = fidelity.sampler_checks(spec.TRAIN_DOMAIN, purposes, spec.F6_SAMPLER_DRAWS, plan)
    assert len(rows) == 5 and all(r["problems"] == [] for r in rows)
    assert all(abs(r["mean_scripted_slots"] - 7 / 3) < 0.15 for r in rows)
    monkeypatch.setattr(gr, "mix_stream", lambda d, p, n: ["frozen"] * n)
    biased = fidelity.sampler_checks(spec.TRAIN_DOMAIN, purposes[:1], 300, plan)
    assert biased[0]["problems"]


def test_roster_parity_against_dev_screen():
    plan = gr.StrictRosterPlan(spec.pool_paths(), 5)
    assert fidelity.roster_parity(plan, spec.F6_ROSTER_PERIODS) == {
        "checked": 3 * spec.F6_ROSTER_PERIODS * 4,
        "indices": spec.F6_ROSTER_PERIODS * 4,
        "problems": [],
    }

    class Broken(gr.StrictRosterPlan):
        def members(self, mix, index):
            out = super().members(mix, index)
            return out[::-1] if mix == "mixed" and index == 1 else out

    broken = Broken(spec.pool_paths(), 5)
    assert fidelity.roster_parity(broken, 1)["problems"] == [{"mix": "mixed", "index": 1}]


class FakeSnake:
    def __init__(self, name, snake_id, alive=True):
        self.__class__ = type(name, (FakeSnake,), {})
        self.id = snake_id
        self.is_alive = alive
        self.timer = 0
        self.auto_respawn = True

    def die(self):
        self.is_alive = False
        self.timer = 1


def _world(kinds, respawns=True, breaks_class=False):
    snakes = [FakeSnake("AISnake", 0)] + [
        FakeSnake("ScriptedSnake" if kind == "scripted" else "AISnake", i + 1)
        for i, kind in enumerate(kinds)
    ]
    snakes[0].auto_respawn = False  # the hero is terminal
    gs = SimpleNamespace(snakes=snakes, _drop_food_from_snake=lambda s: None)

    def step(episode):
        for snake in episode.game_state.snakes:
            if not snake.is_alive and snake.id != 0 and respawns:
                snake.timer -= 1
                if snake.timer <= 0:
                    snake.is_alive = True
        hero = episode.game_state.snakes[0]
        hero.is_alive = False  # the forced-death hero dies at once and stays dead

    return gs, step


def test_opponent_respawn_check_kills_every_slot_and_requires_class_and_respawn(monkeypatch):
    kinds = ["checkpoint", "scripted"] * 2 + ["checkpoint"]
    gs, step = _world(kinds)
    episode = SimpleNamespace(game_state=gs, hero=gs.snakes[0], opponent_kinds=kinds)
    runner = SimpleNamespace(new_episode=lambda **kw: episode)
    monkeypatch.setattr(gw, "step_gate_episode", step)
    monkeypatch.setattr(gw, "release_gate_episode_world", lambda gs: None)
    row = fidelity._opponent_respawn_check(runner, "mixed")
    assert row["forced_count"] == 5 and row["pass_opponents"] and row["pass_hero"]
    assert {v["kind"] for v in row["forced"].values()} == {"checkpoint", "scripted"}
    assert all(v["respawn_delay"] == 0 for v in row["forced"].values())
    assert row["classes"] == ["AISnake", "AISnake", "ScriptedSnake"] + [
        "AISnake",
        "ScriptedSnake",
        "AISnake",
    ]
    # an opponent that never respawns fails the check
    gs, step = _world(kinds, respawns=False)
    episode = SimpleNamespace(game_state=gs, hero=gs.snakes[0], opponent_kinds=kinds)
    runner = SimpleNamespace(new_episode=lambda **kw: episode)
    monkeypatch.setattr(gw, "step_gate_episode", step)
    assert not fidelity._opponent_respawn_check(runner, "mixed")["pass_opponents"]


def _respawn_row(monkeypatch, die_at=None, stays_dead=False):
    """F5's opponent respawn check on a fake world where an opponent also dies naturally at
    frame ``die_at`` (and never respawns when ``stays_dead``)."""
    kinds = ["checkpoint", "scripted"] * 2 + ["checkpoint"]
    gs, base_step = _world(kinds)
    frames = {"n": 0}

    def step(episode):
        base_step(episode)
        if die_at is not None and frames["n"] == die_at:
            victim = gs.snakes[2]
            victim.die()
            if stays_dead:
                victim.timer = 10**9
        frames["n"] += 1

    episode = SimpleNamespace(game_state=gs, hero=gs.snakes[0], opponent_kinds=kinds)
    runner = SimpleNamespace(new_episode=lambda **kw: episode)
    monkeypatch.setattr(gw, "step_gate_episode", step)
    monkeypatch.setattr(gw, "release_gate_episode_world", lambda gs: None)
    return fidelity._opponent_respawn_check(runner, "scripted")


def test_opponent_respawn_check_gives_a_snake_that_just_died_its_respawn_window(monkeypatch):
    """Natural opponent deaths are frequent in the scripted mix: one on the last frames has not
    had its respawn window yet and must not fail F5; one past the window must."""
    last = fidelity.F5_RESPAWN_FRAMES - 1
    row = _respawn_row(monkeypatch, die_at=last, stays_dead=True)
    assert row["pass_opponents"] and row["dead_in_respawn_window_at_end"] == 1
    assert row["overdue_at_end"] == 0 and row["still_dead_at_end"] == 1
    inside = _respawn_row(
        monkeypatch, die_at=last - fidelity.F5_RESPAWN_WITHIN + 1, stays_dead=True
    )
    assert inside["pass_opponents"] and inside["dead_in_respawn_window_at_end"] == 1
    past = _respawn_row(monkeypatch, die_at=last - fidelity.F5_RESPAWN_WITHIN, stays_dead=True)
    assert not past["pass_opponents"] and past["overdue_at_end"] == 1
    early = _respawn_row(monkeypatch, die_at=700, stays_dead=True)
    assert not early["pass_opponents"] and early["overdue_at_end"] == 1
    assert _respawn_row(monkeypatch, die_at=last)["pass_opponents"]  # respawns normally
    assert _respawn_row(monkeypatch)["pass_opponents"]


def test_episode_capture_snapshots_types_and_restores(monkeypatch):
    gs = SimpleNamespace(
        snakes=[FakeSnake("AISnake", 0), FakeSnake("ScriptedSnake", 1)],
    )
    episode = SimpleNamespace(
        game_state=gs,
        hero=gs.snakes[0],
        mix="scripted",
        mix_index=2,
        roster=["scripted:greedy_food"],
        opponent_kinds=["scripted"],
        world_seed=9,
    )
    runner = SimpleNamespace(new_episode=lambda **kw: episode)
    original = runner.new_episode
    capture = fidelity.EpisodeCapture(runner)
    assert runner.new_episode(epsilon=0.0) is episode
    built = capture.built[0]
    assert built["snake_types"] == ["AISnake", "ScriptedSnake"] and built["hero_is_slot0"]
    assert built["scripted_has_transition_hook"] == [False]
    assert built["mix"] == "scripted" and built["mix_index"] == 2
    capture.restore()
    assert runner.new_episode == original


def test_episode_mix_reads_the_counter_that_moved():
    actor = SimpleNamespace(
        gate_stats={"mix": {"episodes": {"frozen": 3, "scripted": 5, "mixed": 2}}}
    )
    before = {"frozen": 3, "scripted": 4, "mixed": 2}
    assert fidelity._episode_mix(actor, before) == "scripted"
    assert fidelity._episode_mix(actor, {"frozen": 3, "scripted": 5, "mixed": 2}) is None
    assert fidelity._episode_mix(actor, {"frozen": 2, "scripted": 4, "mixed": 2}) is None


def test_verdict_reads_the_latest_attempts(tmp_path):
    assert fidelity.CHECKS == ("f1", "f2", "f3", "f4", "f5", "f6", "hazard")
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
    hazard = tmp_path / "hazard"
    (hazard / "result.json").write_text(json.dumps({"pass": False, "guard_stopped": True}))
    snapshot = fidelity.verdict_snapshot(tmp_path)
    assert snapshot["checks"]["hazard"]["status"] == "guard_stopped"
    assert snapshot["stage0_fidelity"] == "NOT_PASSED"
    (hazard / "recovery-1").mkdir()
    (hazard / "recovery-1" / "result.json").write_text(json.dumps({"pass": True}))
    assert fidelity.verdict_snapshot(tmp_path)["stage0_fidelity"] == "PASS"
    (tmp_path / "f6" / "result.json").write_text(json.dumps({"pass": False}))
    (tmp_path / "f6" / "recovery-1").mkdir()
    (tmp_path / "f6" / "recovery-1" / "result.json").write_text(json.dumps({"pass": False}))
    assert fidelity.verdict_snapshot(tmp_path)["stage0_fidelity"] == "KILL"


def test_wall_projection():
    summary = {"elapsed_seconds": 1000.0, "gate_world": {"hazard": {"hero_frames": 150000}}}
    row = fidelity.wall_projection(summary)
    assert row["transitions_needed"] == spec.train_transitions_needed() == 970000
    assert row["projected_seconds"] == pytest.approx(970000 / 150.0)  # 108 min
    assert row["concern"] and not row["exceeds_cap"] and row["arm"] == "M3"
    assert fidelity.wall_projection({})["available"] is False


def test_strip_timing():
    assert fidelity.strip_timing({"a": 1, "apply_seconds_total": 2.0, "n": [{"x_seconds": 1}]}) == {
        "a": 1,
        "n": [{}],
    }


def test_decisions_carry_the_kill_scope():
    d = analysis.phase_r_decision(_summary5(mu=1.0, lb=-3.0), _pooled10(), True)
    assert d["status"] == "KILL_V3" and "Adam" in d["scope"] and "v8" in d["scope"]
    assert "closes no other line" in spec.KILL_SCOPE
    rules = spec.summary_rules()
    assert rules["go_pooled_delta"] == 25.0 and rules["kill_pooled_delta"] == 10.0
    assert rules["cells"] == ["M3@60000", "M3@30000"]


# ----------------------------------------------------------------- opt-in integration
@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("FRP_TINY_ROLLOUT") != "1", reason="set FRP_TINY_ROLLOUT=1")
def test_tiny_nested_prefix_identity():
    """SIMD: an H60 episode's 30-frame prefix block == a direct H30 episode (one world per mix)."""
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
        nested = evaluate.Unit("n", "h", 10, mix, tuple(seeds[:1]), 60, prefix=30)
        direct = evaluate.Unit("d", "h", 10, mix, tuple(seeds[:1]), 30)
        a, _ = evaluate.run_unit(nested, hero, rows, lookup, base)
        b, _ = evaluate.run_unit(direct, hero, rows, lookup, base)
        a[0]["control"], b[0]["control"] = False, True
        assert evaluate.prefix_identity([a[0], b[0]])["pass"]
        table = a[0]["frame_stats"]["hazard"]
        assert sum(sum(w.values()) for w in table["exposure"].values()) <= 60
