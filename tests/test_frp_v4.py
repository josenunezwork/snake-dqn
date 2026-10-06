"""research/frp_v4_20261007: FRP-v4 package (pure logic; every runner is fatal).

Episode runners (``tournament_eval.rollout``, ``run_simd_eval``) and training
(``apex_train.train_apex``) raise in every test of this file: the Mac is off AC power, so these
tests only check plans, rules, governance and the pod contract.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import yaml

from research.frp_v4_20261007 import (
    analysis,
    common,
    evaluate,
    fidelity,
    namespaces,
    podenv,
    spec,
    step0,
    supervise,
    train_driver,
)

REPO = spec.REPO
MEMO_REF = f"{spec.MEMO['commit']}:{spec.MEMO['path']}"


@pytest.fixture(autouse=True)
def runners_fatal(monkeypatch):
    from src.core import game_config
    from src.scripts import apex_train, tournament_eval
    from src.simd_env import eval_engine

    previous = game_config._current_config

    def boom(*_args, **_kwargs):
        raise AssertionError("an episode runner or training run was called in a unit test")

    monkeypatch.setattr(tournament_eval, "rollout", boom)
    monkeypatch.setattr(eval_engine, "run_simd_eval", boom)
    monkeypatch.setattr(apex_train, "train_apex", boom)
    for key in list(os.environ):
        if key.startswith("FRP_V4_"):
            monkeypatch.delenv(key)
    yield
    game_config._current_config = previous


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
    ).stdout


# ----------------------------------------------------------------- pre-registration
def test_the_readme_decision_rule_block_is_pinned():
    assert spec.decision_rule_sha256() == spec.DECISION_RULE_SHA256


def test_the_decision_rule_is_the_memo_rule_copied_unchanged():
    memo = _git("show", MEMO_REF)
    section = memo.split("## 6. Pre-registered decision rule", 1)[1].split("## 7.", 1)[0]
    block = section.split("```\n", 1)[1].split("\n```\n", 1)[0]
    assert block == spec.decision_rule_block()
    import hashlib

    assert hashlib.sha256(memo.encode()).hexdigest() == spec.MEMO["sha256"]
    readme = spec.PROTOCOL.read_text(encoding="utf-8")
    for heading in ("## 4. Design details", "## 5. Gate sizing"):
        body = memo.split(heading, 1)[1].split("\n", 1)[1].split("\n## ", 1)[0].strip()
        assert body in readme, heading


def test_the_readme_was_committed_before_any_package_code():
    readme = _git(
        "log", "--diff-filter=A", "--format=%H", "--", "research/frp_v4_20261007/README.md"
    ).split()
    assert len(readme) == 1
    code = _git(
        "log", "--diff-filter=A", "--format=%H", "--", "research/frp_v4_20261007/*.py"
    ).split()
    for commit in code:
        assert commit != readme[0]
        base = subprocess.run(
            ["git", "-C", str(REPO), "merge-base", "--is-ancestor", readme[0], commit]
        )
        assert base.returncode == 0, f"{commit} added code without the README before it"


def test_decision_constants_equal_the_pre_registered_rule():
    block = spec.decision_rule_block()
    assert "pooled H5000 delta point >= +20 AND HK one-sided 90% lower bound > 0" in block
    assert spec.GO_POOLED_DELTA == 20.0 and spec.KILL_UPPER_DELTA == 20.0
    assert "UPPER bound of R4's pooled H5000 delta < +20" in block
    assert "scripted survival delta >= -0.03" in block and spec.SURVIVAL_FLOOR == -0.03
    assert ">= 4 of 5 seeds" in block and spec.MIN_POSITIVE_SEEDS == 4
    assert "pooled MI10 delta point >= +20" in block and spec.GO_MI10_DELTA == 20.0
    assert "scripted survival delta point >= -0.05" in block
    assert spec.CHAMPION_GUARD_SCRIPTED_SURVIVAL == -0.05 and spec.CHAMPION_GUARD_DELTA == 0.0
    assert "(600/mix, or 1300/mix" in block and spec.STRICT_CAPS == (600, 1300)
    assert spec.STRICT_CAP_DEFAULT == 600
    assert spec.WINNERS_CURSE_SHRINK == 0.6 and spec.SEQUENTIAL_INFLATION == 1.02
    assert "seed 20's 96 episodes" in block and spec.REFERENCE_SEED == 20


def test_spec_shapes_match_the_user_decision():
    assert spec.SEEDS == (20, 21, 22, 23, 24) and spec.ARMS == ("R4", "B4")
    assert [spec.run_seed(s) for s in spec.SEEDS] == list(range(2026100620, 2026100625))
    assert [spec.run_seed(s, "B4") for s in spec.SEEDS] == list(range(2026100650, 2026100655))
    v3 = set(range(2026100510, 2026100515)) | set(range(2026100500, 2026100505))
    assert not v3 & {spec.run_seed(s, a) for a in spec.ARMS for s in spec.SEEDS}
    assert spec.HORIZONS == {"R4": 10000, "B4": 20000}
    assert spec.DEATH_LENGTH_CAPS == {"R4": 8.0, "B4": 10.0}
    assert spec.MAX_UPDATES == 60000 and spec.MARKS == (30000, 60000)
    assert all(d.startswith("apex-frp-v4-") for d in spec.FRP_DOMAINS)
    assert spec.LANE_CAPS_USD == {"R4": 14.0, "B4": 8.0} and spec.B4_MIN_BALANCE_USD == 36.0
    assert spec.STEP0_SHA256.startswith("eec144bf") and spec.STEP0_SHA256.endswith("3723")
    allow = json.loads(
        (REPO / "research" / "runpod_fanout" / "checkpoint_allowlist.json").read_text()
    )
    shas = {row["sha256"] for row in allow["checkpoints"]}
    from research.apex_safety_20260926 import dev_screen

    assert spec.STEP0_SHA256 in shas and spec.CHAMPION[1] in shas
    assert {sha for _name, sha in dev_screen.POOL} <= shas


# ----------------------------------------------------------------- configs and B4
def _yaml(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def test_r4_config_is_frp_v3_arm_m3_unchanged():
    assert _yaml(spec.ARM_CONFIGS["R4"]) == _yaml(spec.V3_ARM_M3_CONFIG)


def test_b4_config_differs_only_in_the_death_length_cap():
    r4, b4 = _yaml(spec.ARM_CONFIGS["R4"]), _yaml(spec.ARM_CONFIGS["B4"])
    assert b4["rewards"].pop("death_length_cap") == 10.0
    assert r4["rewards"].pop("death_length_cap") == 8.0
    assert r4 == b4


def _death_reward(config: Path, length: int) -> float:
    import torch

    from src.core.config_loader import load_and_initialize_config
    from src.game.ai_snake import AISnake
    from src.training.apex_policy import ApexPolicy

    load_and_initialize_config(str(config))
    policy = ApexPolicy(61, 64, 6, training=False, device=torch.device("cpu"))
    snake = AISnake(
        id=0,
        color=(255, 0, 0),
        start_pos=(100, 100),
        segment_size=10,
        game_width=800,
        game_height=600,
        policy=policy,
    )
    snake.length = int(length)
    return float(snake.calculate_reward(False, True, None, None, [], []))


@pytest.mark.parametrize("length", spec.B4_CLIP_PROBE_LENGTHS)
def test_b4_clamped_nstep_death_target_stays_inside_the_clip(length):
    """B1 resolution: the scaled cap-10 death penalty (<= 93) plus the worst preceding n-step
    rewards stays inside the +-100 Q-target clip, so the clamp never binds on a death row."""
    import torch

    from src.training.td_targets import n_step_td_target

    death = _death_reward(spec.ARM_CONFIGS["B4"], length)
    expected = fidelity.death_reward_expected(length, cap=10.0)
    assert death == expected
    assert abs(death) <= spec.B4_MAX_SCALED_DEATH + 1e-9
    if length >= 1500:
        assert death == pytest.approx(-93.0)
    worst = -12.0 * spec.REWARD_SCALE  # the most negative non-terminal (scaled) reward
    gamma = spec.CONTRACT["gamma"]
    unclamped = worst + gamma * worst + gamma**2 * death
    target = n_step_td_target(
        torch.tensor([unclamped], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([-1000.0], dtype=torch.float64),
        None,
        gamma,
        spec.CONTRACT["n_step"],
        spec.Q_VALUE_CLIP,
    )
    assert float(target[0]) == pytest.approx(unclamped)
    assert abs(unclamped) < spec.Q_VALUE_CLIP


def test_r4_death_saturates_at_1200_like_frp_v3():
    assert _death_reward(spec.ARM_CONFIGS["R4"], 3000) == pytest.approx(-75.0)
    assert _death_reward(spec.ARM_CONFIGS["B4"], 1200) == pytest.approx(-75.0)


def test_gate_world_specs_per_arm(tmp_path):
    exclusions = tmp_path / "ex.json"
    exclusions.write_text("[]")
    ex = {"path": str(exclusions), "sha256": common.sha256_file(exclusions)}
    r4 = train_driver.gate_world_spec(20, ex)
    b4 = train_driver.gate_world_spec(21, ex, arm="B4")
    assert r4["horizon"] == 10000 and b4["horizon"] == 20000
    assert r4["seed_purpose"] == "seed20/actor{actor_id}"
    assert b4["seed_purpose"] == "B4/seed21/actor{actor_id}"
    for gate in (r4, b4):
        assert gate["roster_mode"] == "mix_sampled" and gate["seed_domain"] == spec.TRAIN_DOMAIN
        assert gate["veto"] == "v8" and gate["explore_filter"] == "route"


def test_apex_train_command_per_arm_and_platform(tmp_path, monkeypatch):
    r4 = train_driver.apex_train_command(20, tmp_path, spec.step0_path())
    b4 = train_driver.apex_train_command(22, tmp_path, spec.step0_path(), arm="B4")

    def flag(cmd, name):
        return cmd[cmd.index(name) + 1]

    assert flag(r4, "--config").endswith("arm_R4.yaml") and flag(r4, "--seed") == "2026100620"
    assert flag(b4, "--config").endswith("arm_B4.yaml") and flag(b4, "--seed") == "2026100652"
    assert flag(r4, "--resume-mode") == "weights-only"
    assert flag(r4, "--save-at-updates") == "0,30000,60000"
    assert flag(r4, "--max-learner-updates") == "60000" and flag(r4, "--max-replay-ratio") == "16.0"
    assert flag(r4, "--max-wall-time-seconds") == str(spec.TRAIN_WALL_CAP_SECONDS)
    monkeypatch.setenv(podenv.PLATFORM_ENV, "runpod-pod")
    pod = train_driver.apex_train_command(20, tmp_path, spec.step0_path())
    assert flag(pod, "--max-wall-time-seconds") == str(spec.TRAIN_WALL_CAP_SECONDS_POD)
    assert spec.train_slots() == spec.TRAIN_SLOTS_POD


def test_preflight_rejects_unknown_seed_and_arm(tmp_path):
    with pytest.raises(ValueError):
        train_driver.preflight(10, tmp_path / "x")
    with pytest.raises(ValueError):
        train_driver.preflight(20, tmp_path / "x", arm="M3")


# ----------------------------------------------------------------- step 0
def test_the_real_frp3_s12_step0_verifies():
    path = spec.step0_path()
    if not path.is_file():
        pytest.skip("frp3-s12 is not on this machine")
    row = step0.load_step0()
    assert row["checkpoint"]["sha256"] == spec.STEP0_SHA256
    assert row["contract"]["input_size"] == 61


def test_load_step0_refuses_another_file(tmp_path):
    (tmp_path / spec.STEP0_NAME).write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError):
        step0.load_step0(tmp_path)
    with pytest.raises(FileNotFoundError):
        step0.load_step0(tmp_path / "missing")


# ----------------------------------------------------------------- namespaces
def test_eval_banks_are_fresh_and_disjoint_from_frp_v3s():
    from research.frp_v3_20261005 import namespaces as v3ns

    ours = namespaces.eval_banks()
    assert len(ours) == 7
    seen: set = set()
    for name, seeds in ours.items():
        assert len(seeds) == len(set(seeds))
        assert not seen & set(seeds), name
        seen |= set(seeds)
    v3 = set().union(*map(set, v3ns.eval_banks().values()))
    assert not seen & v3


def test_namespace_exclusions_cover_census_smoke_strict_and_serving():
    for domain in (
        "apex-frp3-census-v1",
        "apex-frp3-census-smoke-v1",
        "apex-lh1-screen-frp3-s12-v1",
        "apex-lh1-screen-frp3-s12-smoke-v1",
        "apex-lh1-calibration-v1",
    ):
        assert domain in namespaces.NEWER_DOMAINS
    assert namespaces.FRP3_STRICT_DOMAINS == (
        "apex-frp3-strict-dev-v1",
        "apex-frp3-strict-final-v1",
    )
    strict = namespaces.frp3_strict_exclusions(prefix=5)
    assert len(strict) == 2 and all(len(v) == 5 for v in strict.values())
    fragment = namespaces.campaign_fragment()["namespaces"]
    assert fragment["domains"] == list(spec.FRP_DOMAINS)
    assert "apex-frp3-census-smoke-v1" in fragment["excludes"]
    assert namespaces.CAMPAIGN_ENTRY == "training_bet_frp_v4"
    assert namespaces.COORDINATOR_ENTRY == "frp_v4"


def test_stream_purposes_include_both_arms_and_b4cap():
    purposes = namespaces.stream_purposes()
    assert (spec.TRAIN_DOMAIN, "seed20/actor0") in purposes
    assert (spec.TRAIN_DOMAIN, "B4/seed24/actor4") in purposes
    assert (spec.FIDELITY_DOMAIN, "b4cap/actor0") in purposes


def test_namespace_preflight_refuses_on_battery_without_approval(monkeypatch, tmp_path):
    monkeypatch.setattr(
        common,
        "guard_state",
        lambda: {"ac_power": False, "lid_open": True, "thermal_ok": True, "ok": False},
    )
    assert namespaces.main(["--out-dir", str(tmp_path / "ns")]) == 2
    assert not (tmp_path / "ns").exists()


def test_frp_v3_exclusions_refuse_a_changed_exclusion_file(tmp_path):
    from research.frp_v3_20261005 import spec as v3spec

    (tmp_path / v3spec.EXCLUSIONS_NAME).write_text("[1, 2]")
    common.write_new_json(
        tmp_path / v3spec.NAMESPACE_REPORT_NAME, {"training_exclusions": {"sha256": "0" * 64}}
    )
    with pytest.raises(ValueError):
        namespaces.frp_v3_exclusions(tmp_path)


# ----------------------------------------------------------------- analysis: rule
def _summary5(mu=30.0, lb=5.0, ub=55.0, scripted=3.0, surv=None, positive=5, seeds=5, sd=None):
    survival = {"frozen": 0.0, "scripted": -0.01, "mixed": 0.01}
    survival.update(surv or {})
    per_seed = [
        {
            "seed": 20 + i,
            "hero": spec.CELL_PRIMARY,
            "effect": 1.0 if i < positive else -1.0,
            "own_world_bound": {"lb90": 0.0},
        }
        for i in range(seeds)
    ]
    return {
        "pooled": {"available": True, "mu": mu, "lb90": lb, "ub90": ub},
        "survival_by_mix": survival,
        "mean_delta_by_mix": {"frozen": 40.0, "scripted": scripted, "mixed": 30.0},
        "positive_seeds": positive,
        "per_seed": per_seed,
        "paired_sd_by_mix": sd or {"frozen": 250.0, "scripted": 311.0, "mixed": 200.0},
    }


def _pooled10(mu=25.0, lb=0.0):
    return {"pooled": {"available": True, "mu": mu, "lb90": lb}}


def _guard(effect=10.0, scripted=0.0):
    return {"h5000_effect": effect, "survival_by_mix": {"scripted": scripted}}


def _decide(mi5=None, mi10=None, prefix=True, guard=None, cap=600):
    return analysis.phase_r_decision(
        mi5 or _summary5(), mi10 or _pooled10(), prefix, guard or _guard(), cap
    )


def test_n_fixed_matches_the_frp3_strict_preregistration_search():
    from research.frp3_strict_20261005 import preregistration as pre

    for sd, mde in ((100.0, 60.0), (311.0, 150.0), (124.0, 45.0)):
        assert analysis.n_fixed(sd, mde) == pre.n_fixed(sd, mde)
    assert analysis.n_fixed(311.0, 0.0) is None and analysis.n_fixed(311.0, -5.0) is None


def test_gate_feasibility_implied_thresholds_match_the_memo():
    # SD* 311: MDE ~44 fits cap 600, ~30 fits 1300 (memo §5).
    ok = analysis.gate_feasibility(_summary5(mu=70.0, lb=45.0), 600)
    assert ok["sd_star"] == 311.0 and ok["mde_star"] == 45.0 and ok["pass"]
    assert ok["n_max"] == math.ceil(1.02 * analysis.n_fixed(311.0, 45.0) - 1e-9) <= 600
    shrink = analysis.gate_feasibility(_summary5(mu=75.0, lb=20.0), 600)
    assert shrink["mde_star"] == pytest.approx(45.0) and shrink["pass"]
    small = analysis.gate_feasibility(_summary5(mu=50.0, lb=28.0), 600)
    assert not small["pass"] and small["n_max"] > 600
    assert analysis.gate_feasibility(_summary5(mu=50.0, lb=31.0), 1300)["pass"]
    assert not analysis.gate_feasibility(_summary5(mu=-5.0, lb=-20.0), 600)["pass"]


def test_decision_go_r_ungateable_kill_and_partial():
    go = _decide(_summary5(mu=80.0, lb=50.0, ub=110.0))
    assert go["status"] == "GO_R" and not go["failed_clauses"]
    ungateable = _decide(_summary5(mu=30.0, lb=8.0, ub=52.0))
    assert ungateable["status"] == "GO_R_UNGATEABLE"
    assert ungateable["failed_clauses"] == ["c7_gate_feasibility"]
    kill = _decide(_summary5(mu=-5.0, lb=-25.0, ub=15.0))
    assert kill["status"] == "KILL_V4"
    partial = _decide(_summary5(mu=15.0, lb=-5.0, ub=35.0))
    assert partial["status"] == "PARTIAL" and "c1_pooled_h5000" in partial["failed_clauses"]
    # a failed guard turns a feasible GO into PARTIAL, never UNGATEABLE
    guarded = _decide(_summary5(mu=80.0, lb=50.0, ub=110.0), guard=_guard(effect=-1.0))
    assert guarded["status"] == "PARTIAL"
    assert guarded["failed_clauses"] == ["c6_champion_guard"]
    for status, row in (("GO_R", go), ("KILL_V4", kill)):
        assert row["default_action"] and row["decision_rule_sha256"] == spec.DECISION_RULE_SHA256


def test_decision_clause_boundaries():
    assert _decide(_summary5(mu=20.0, lb=0.001, ub=40.0))["clauses"]["c1_pooled_h5000"]["pass"]
    assert not _decide(_summary5(mu=19.99, lb=1.0))["clauses"]["c1_pooled_h5000"]["pass"]
    assert not _decide(_summary5(mu=30.0, lb=0.0))["clauses"]["c1_pooled_h5000"]["pass"]
    c2 = _decide(_summary5(scripted=-0.1))["clauses"]["c2_scripted"]
    assert not c2["pass"]
    edge = _decide(_summary5(surv={"scripted": 0.07 - 0.1}))["clauses"]["c2_scripted"]
    assert edge["pass"]  # exactly -0.03 (float noise) passes
    assert not _decide(_summary5(surv={"mixed": -0.031}))["clauses"]["c3_frozen_mixed_survival"][
        "pass"
    ]
    assert _decide(_summary5(positive=4))["clauses"]["c4_positive_seeds"]["pass"]
    assert not _decide(_summary5(positive=3))["clauses"]["c4_positive_seeds"]["pass"]
    assert not _decide(prefix=False)["clauses"]["c5_prefix_and_mi10"]["pass"]
    assert not _decide(mi10=_pooled10(mu=19.9))["clauses"]["c5_prefix_and_mi10"]["pass"]
    assert _decide(guard=_guard(effect=0.0))["clauses"]["c6_champion_guard"]["pass"] is False
    assert _decide(guard=_guard(scripted=-0.05))["clauses"]["c6_champion_guard"]["pass"]
    assert not _decide(guard=_guard(scripted=-0.0501))["clauses"]["c6_champion_guard"]["pass"]
    assert "PREFIX_CONTROLS_FAILED" in _decide(prefix=False)["status_qualifier"]


def test_decision_invalid_inputs():
    bad = _summary5()
    bad["pooled"] = {"available": False}
    assert _decide(bad)["status"] == "INVALID_ANALYSIS"
    assert _decide(cap=900)["status"] == "INVALID_ANALYSIS"


def _hazard(deaths=None, exposure=None):
    table = evaluate.empty_hazard_table()
    for (band, window), n in (deaths or {}).items():
        table["deaths"][band][window] = n
    for (band, window), n in (exposure or {}).items():
        table["exposure"][band][window] = n
    return table


def _entry(hero, seed, mix, world, mi, surv=1.0, horizon=5000, prefix=None, death=None):
    return {
        "hero": hero,
        "seed": seed,
        "mix": mix,
        "world_seed": world,
        "horizon": horizon,
        "record": {"mass_integral": mi, "survival_fraction": surv},
        "prefix_h5000": prefix,
        "frame_stats": {"hazard": _hazard(), "death": death},
    }


def test_champion_guard_and_early_deaths():
    worlds = {m: [1, 2, 3] for m in spec.MIXES}
    entries = []
    for m in spec.MIXES:
        for w in worlds[m]:

            def nested(hero, mi, surv=1.0, death=None):
                block = {"mass_integral": mi, "survival_fraction": surv}
                return _entry(hero, 20, m, w, 2 * mi, surv, 10000, prefix=block, death=death)

            entries.append(nested(spec.CELL_PRIMARY, 110.0 + w, surv=0.9))
            entries.append(nested(spec.CELL_CHAMPION, 100.0))
            death = {"frame": 4000, "mass": 600, "cause": "self"} if w == 1 else None
            entries.append(nested(analysis.INCUMBENT, 105.0, death=death))
    index = analysis.index_entries(entries)
    guard = analysis.champion_guard(index, worlds)
    assert guard["h5000_effect"] == pytest.approx(12.0)
    assert guard["survival_by_mix"]["scripted"] == pytest.approx(-0.1)
    early = analysis.early_deaths(index, {20: spec.CELL_PRIMARY}, {20: worlds})
    assert early["incumbent"] == {"self": 3} and early["candidate"] == {}


# ----------------------------------------------------------------- Phase R plan
def test_the_plan_has_the_pre_registered_sizes():
    units = evaluate.build_units()
    tiers = evaluate.plan_summary(units, 60, (1, 2))["tiers"]
    assert tiers["1"]["episodes"] == 1056 and tiers["1"]["control_episodes"] == 21
    assert tiers["2"]["episodes"] == 480 and tiers["2"]["control_episodes"] == 3
    assert tiers["3"]["episodes"] == 480 and tiers["3"]["control_episodes"] == 3
    champion = [u for u in units if u.hero == spec.CELL_CHAMPION]
    assert {u.seed for u in champion} == {20} and {u.tier for u in champion} == {1}
    assert sum(len(u.worlds) for u in champion if not u.control) == 96
    incumbent = [u for u in units if u.hero == analysis.INCUMBENT and not u.control]
    assert sum(len(u.worlds) for u in incumbent) == 480
    assert {u.horizon for u in units if not u.control} == {10000}
    assert {u.prefix for u in units if not u.control} == {5000}
    assert {u.horizon for u in units if u.control} == {5000}


def test_each_seed_plays_its_own_worlds():
    units = evaluate.build_units()
    banks = {s: set(namespaces.eval_bank(s)) for s in spec.SEEDS}
    for unit in units:
        assert set(unit.worlds) <= banks[unit.seed]


def test_world_groups_never_split_and_tier_one_first():
    units = evaluate.build_units()
    for shards in (1, 7, 48, 60, 64):
        for tiers in ((1, 2), (3,), (1, 2, 3)):
            selected = evaluate.select_tiers(units, tiers)
            split = evaluate.shard_units(selected, shards)
            assert sorted(u.unit_id for s in split for u in s) == sorted(
                u.unit_id for u in selected
            )
            owner: Dict[str, int] = {}
            for k, rows in enumerate(split):
                for u in rows:
                    assert owner.setdefault(u.group, k) == k, (shards, u.group)
                assert [u.tier for u in rows] == sorted(u.tier for u in rows)
    assert evaluate.shard_units(units, 5) == evaluate.shard_units(units, 5)


def test_plan_digest_is_fixed_before_phase_r():
    units = evaluate.build_units()
    assert evaluate.plan_digest(units) == (
        "8118261e45573d532f3fc22f990fdbe42f3ed5e73874ec26396d17cad84231bb"
    )


def test_parse_tiers_and_cli():
    assert evaluate.parse_tiers("2,1") == (1, 2)
    with pytest.raises(ValueError):
        evaluate.parse_tiers("4")
    with pytest.raises(SystemExit):
        evaluate.parse_args(["plan", "--tiers", "0"])
    with pytest.raises(SystemExit):
        evaluate.parse_args(["run", "--shard", "5", "--shards", "5", "--out", "/x"])


def test_real_shard_needs_a_deadline(tmp_path):
    args = evaluate.parse_args(["run", "--shard", "0", "--out", str(tmp_path / "s")])
    assert evaluate.run_shard(args) == 2


# ----------------------------------------------------------------- cap in force and platform
def test_cap_in_force_needs_a_decision_before_every_launch_and_intent(tmp_path):
    gov, ledger, phr = tmp_path / "gov", tmp_path / "ledger.json", tmp_path / "phaseR"
    intents = [{"created_utc": "2026-10-08T10:00:00+00:00"}]

    def cap(rows=intents):
        return evaluate.cap_in_force(rows, gov, ledger, phr)

    assert cap()["cap"] == 600 and "default" in cap()["ignored"]
    gov.mkdir()
    common.write_new_json(
        gov / evaluate.CAP_DECISION_NAME,
        {
            "cap": 1300,
            "by": "owner",
            "approval": "user 2026-10-07: top-up $20",
            "created_utc": "2026-10-07T00:00:00+00:00",
        },
    )
    assert cap()["cap"] == 1300
    assert cap([{"created_utc": "2026-10-06T00:00:00+00:00"}])["cap"] == 600
    common.write_new_json(ledger, {"pods": {"p": {"stage": "phaser-0", "created": 1.0}}})
    assert cap()["cap"] == 600 and "precede" in cap()["ignored"]  # launched before the decision
    ledger.unlink()
    (phr / "run-v1" / "shard-9.recovery-1").mkdir(parents=True)
    common.write_new_json(
        phr / "run-v1" / "shard-9.recovery-1" / "intent.json",
        {"created_utc": "2026-10-06T12:00:00+00:00"},
    )
    assert cap()["cap"] == 600  # an unmerged earlier intent also counts


def test_write_cap_decision_rules(tmp_path):
    gov, ledger, phr = tmp_path / "gov", tmp_path / "l.json", tmp_path / "phr"
    with pytest.raises(ValueError):
        evaluate.write_cap_decision(900, "owner", "", gov, ledger, phr)
    with pytest.raises(ValueError):
        evaluate.write_cap_decision(1300, "owner", " ", gov, ledger, phr)
    with pytest.raises(ValueError):
        evaluate.write_cap_decision(600, " ", "", gov, ledger, phr)
    assert evaluate.cap_decision_problems(gov)
    path = evaluate.write_cap_decision(600, "owner", "", gov, ledger, phr)
    assert path.is_file() and evaluate.cap_decision_problems(gov) == []
    with pytest.raises(FileExistsError):
        evaluate.write_cap_decision(600, "owner", "", gov, ledger, phr)
    common.write_new_json(ledger, {"pods": {"x": {"stage": "phaser-1", "created": 5.0}}})
    with pytest.raises(ValueError):
        evaluate.write_cap_decision(1300, "owner", "ok", tmp_path / "g2", ledger, phr)


def _attempt(directory: Path, units, complete=True, drop=0, summaries=(True,)):
    (directory / "records").mkdir(parents=True)
    common.write_new_json(
        directory / "intent.json",
        {"my_units": [u.unit_id for u in units], "smoke_frames": 10, "created_utc": "x"},
    )
    names = [n for u in units for n in evaluate.unit_record_names(u)]
    for n in names[: len(names) - drop]:
        (directory / "records" / n).write_text("{}")
    for i, flag in enumerate(summaries, start=1):
        common.write_new_json(directory / f"shard-summary-{i}.json", {"complete": flag})


def test_shard_recovery_selects_the_first_complete_attempt_whole(tmp_path):
    units = evaluate.build_units(smoke_frames=10)
    mine = evaluate.shard_units(evaluate.select_tiers(units, (1, 2)), 3)
    root = tmp_path / "run-v1"
    _attempt(root / "shard-0", mine[0], summaries=(False,))
    _attempt(root / "shard-0.recovery-1", mine[0])
    _attempt(root / "shard-1", mine[1])
    _attempt(root / "shard-1.recovery-1", mine[1])
    _attempt(root / "shard-2", mine[2], drop=1)
    assert evaluate.complete_shard_attempt(root, 0) == root / "shard-0.recovery-1"
    assert evaluate.complete_shard_attempt(root, 1) == root / "shard-1"
    assert evaluate.complete_shard_attempt(root, 2) is None
    picked = evaluate.select_shard_dirs(root)
    assert picked["selected"] == [str(root / "shard-0.recovery-1"), str(root / "shard-1")]
    assert picked["without_complete_attempt"] == ["shard-2"]
    _attempt(root / "shard-2.recovery-1", mine[2], summaries=(False, True))
    assert evaluate.complete_shard_attempt(root, 2) == root / "shard-2.recovery-1"


def test_merge_run_root_uses_the_selected_attempts(tmp_path, monkeypatch):
    units = _real_merge_env(monkeypatch)
    rng = np.random.default_rng(5)
    heroes, entries = _fake_records(units, {spec.CELL_PRIMARY: 30.0}, rng, tiers=(1, 2))
    root = tmp_path / "run-v1"
    _write_shard(root / "shard-0", units, entries[:10], heroes, _provenance())  # incomplete
    _write_shard(root / "shard-0.recovery-1", units, entries, heroes, _provenance())
    for d in (root / "shard-0", root / "shard-0.recovery-1"):
        intent = common.read_json(d / "intent.json")
        (d / "intent.json").unlink()
        common.write_new_json(
            d / "intent.json",
            {**intent, "my_units": [u.unit_id for u in units if u.tier in (1, 2)]},
        )
    common.write_new_json(root / "shard-0" / "shard-summary-1.json", {"complete": False})
    common.write_new_json(root / "shard-0.recovery-1" / "shard-summary-1.json", {"complete": True})
    args = evaluate.parse_args(["merge", "--run-root", str(root), "--out", str(tmp_path / "m")])
    assert evaluate.merge(args) == 0
    summary = common.read_json(tmp_path / "m" / "summary.json")
    assert summary["shard_dirs"] == [str(root / "shard-0.recovery-1")]
    assert summary["tier1_complete"] and not summary["duplicates"]
    clause5 = summary["decision"]["clauses"]["c5_prefix_and_mi10"]
    assert clause5["controls_of"] == list(evaluate.DECISION_HEROES)


def test_per_world_platform_rule():
    rows = [
        {"seed": 20, "mix": "frozen", "world_seed": 1, "tier": 1, "platform_cpu": "A"},
        {"seed": 20, "mix": "frozen", "world_seed": 1, "tier": 1, "platform_cpu": "A"},
    ]
    assert evaluate.per_world_platform(rows)["pass"]
    rows.append({"seed": 20, "mix": "frozen", "world_seed": 1, "tier": 1, "platform_cpu": "B"})
    assert not evaluate.per_world_platform(rows)["pass"]
    assert evaluate.per_world_platform(rows, (3,))["pass"]


# ----------------------------------------------------------------- merge end to end (fakes)
def _provenance(commit="c0ffee", ratification_sha="r1", **override):
    out = {
        "git": {"commit": commit},
        "ratification": {"sha256": ratification_sha, "commit": commit},
        "package": {"research/frp_v4_20261007/spec.py": "p1"},
        "decision_rule_sha256": spec.DECISION_RULE_SHA256,
        "created_utc": "2026-10-08T00:00:00+00:00",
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


def _sha_of(hero: str) -> str:
    if hero == analysis.INCUMBENT:
        return spec.STEP0_SHA256
    if hero == spec.CELL_CHAMPION:
        return spec.CHAMPION[1]
    return f"{abs(hash(hero)) % 10**8:064d}"


def _fake_records(units, gains, rng, tiers=(1, 2)):
    heroes: Dict[str, Any] = {}
    entries: List[Dict[str, Any]] = []
    for unit in units:
        if unit.tier not in tiers:
            continue
        sha = _sha_of(unit.hero)
        heroes[f"{unit.hero}|s{unit.seed}"] = {"path": "/x", "sha256": sha}
        for w in unit.worlds:
            mi = 100.0 + rng.normal(0, 3) + gains.get(unit.hero, 0.0)
            block = {k: 1 for k in evaluate.PREFIX_KEYS}
            block.update({"mass_integral": mi, "survival_fraction": 1.0})
            entry = _entry(
                unit.hero, unit.seed, unit.mix, w, 2 * mi, 1.0, horizon=unit.horizon, prefix=block
            )
            entry.update({"tier": unit.tier, "platform_cpu": "EPYC"})
            if unit.control:
                entry.update({"control": True, "prefix_h5000": None, "record": dict(block)})
            entry["hero_sha256"] = sha
            entries.append(entry)
    nested = {
        (e["hero"], e["seed"], e["mix"], e["world_seed"]): e
        for e in entries
        if not e.get("control")
    }
    for e in entries:  # controls equal their nested prefixes (prefix identity passes)
        if e.get("control"):
            e["record"] = dict(
                nested[(e["hero"], e["seed"], e["mix"], e["world_seed"])]["prefix_h5000"]
            )
    return heroes, entries


def _real_merge_env(monkeypatch):
    units = evaluate.build_units(smoke_frames=10)
    smoke_settings = evaluate.phase_settings(10)
    smoke_bank = evaluate.seed_bank
    monkeypatch.setattr(evaluate, "build_units", lambda smoke_frames=None: units)
    monkeypatch.setattr(evaluate, "phase_settings", lambda smoke_frames=None: smoke_settings)
    monkeypatch.setattr(evaluate, "seed_bank", lambda seed, smoke: smoke_bank(seed, True))
    monkeypatch.setattr(evaluate, "training_exploration", lambda root=None: {"runs": {}})
    return units


def _merge(tmp_path, shard_dirs, name):
    args = evaluate.parse_args(
        ["merge", "--shard-dirs", *map(str, shard_dirs), "--out", str(tmp_path / name)]
    )
    assert evaluate.merge(args) == 0
    return common.read_json(tmp_path / name / "summary.json")


def test_merge_end_to_end_decides_from_tier_one(tmp_path, monkeypatch):
    units = _real_merge_env(monkeypatch)
    rng = np.random.default_rng(3)
    gains = {spec.CELL_PRIMARY: 40.0, spec.CELL_CHAMPION: -10.0, spec.CELL_DESCRIPTIVE: 20.0}
    heroes, entries = _fake_records(units, gains, rng, tiers=(1, 2))
    half = len(entries) // 2
    _write_shard(tmp_path / "s0", units, entries[:half], heroes, _provenance())
    _write_shard(tmp_path / "s1", units, entries[half:], heroes, _provenance())
    summary = _merge(tmp_path, [tmp_path / "s0", tmp_path / "s1"], "m")
    assert summary["tier1_complete"] and summary["tiers_complete"] == {
        "1": True,
        "2": True,
        "3": False,
    }
    assert summary["prefix_identity"]["pass"] and summary["strict_cap"]["cap"] == 600
    assert summary["per_world_platform_tiers_1_2"]["pass"]
    decision = summary["decision"]
    assert decision["status"] in ("GO_R", "GO_R_UNGATEABLE", "PARTIAL")
    assert set(decision["clauses"]) == {
        "c1_pooled_h5000",
        "c2_scripted",
        "c3_frozen_mixed_survival",
        "c4_positive_seeds",
        "c5_prefix_and_mi10",
        "c6_champion_guard",
        "c7_gate_feasibility",
    }
    assert not decision["clauses"]["c4_positive_seeds"]["pass"]  # the smoke plan has 2 seeds
    assert summary["analysis"]["champion_guard"]["h5000_effect"] == pytest.approx(50.0, abs=8)
    assert spec.CELL_DESCRIPTIVE in summary["analysis"]["cells"]
    assert spec.CELL_B4 not in summary["analysis"]["cells"]


def test_merge_rejects_wrong_incumbent_sha_mixed_code_and_cpu_split(tmp_path, monkeypatch):
    units = _real_merge_env(monkeypatch)
    rng = np.random.default_rng(4)
    heroes, entries = _fake_records(units, {spec.CELL_PRIMARY: 30.0}, rng, tiers=(1,))
    bad = json.loads(json.dumps(heroes))
    for key in bad:
        if key.startswith("incumbent|"):
            bad[key]["sha256"] = "1" * 64
    _write_shard(tmp_path / "b", units, entries, bad, _provenance())
    summary = _merge(tmp_path, [tmp_path / "b"], "mb")
    assert not summary["tier1_complete"] and summary["decision"]["status"] == "INCOMPLETE"
    half = len(entries) // 2
    _write_shard(tmp_path / "c0", units, entries[:half], heroes, _provenance())
    _write_shard(tmp_path / "c1", units, entries[half:], heroes, _provenance(commit="other"))
    summary = _merge(tmp_path, [tmp_path / "c0", tmp_path / "c1"], "mc")
    assert summary["decision"]["status"] == "INVALID_ANALYSIS" and "analysis" not in summary
    split = [dict(e) for e in entries]
    split[0]["platform_cpu"] = "OTHER"
    _write_shard(tmp_path / "d", units, split, heroes, _provenance())
    summary = _merge(tmp_path, [tmp_path / "d"], "md")
    assert summary["decision"]["status"] == "INVALID_ANALYSIS"
    assert "CPU" in summary["decision"]["reason"]


# ----------------------------------------------------------------- fidelity
def test_fidelity_checks_per_arm_and_problems():
    assert fidelity.checks_for("R4") == fidelity.CHECKS
    assert fidelity.checks_for("B4") == (*fidelity.CHECKS, "b4cap")
    snapshot = {"arm": "R4", "checks": {c: {"status": None} for c in fidelity.CHECKS}}
    problems = fidelity.fidelity_problems(
        snapshot,
        {"checkpoint": {"sha256": spec.STEP0_SHA256}},
        {"training_exclusions": {"sha256": "x"}},
        {"commit": "c", "sha256": "r"},
        arm="B4",
    )
    assert any("arm" in p for p in problems) and any("b4cap" in p for p in problems)


def test_death_reward_expected_defaults_to_the_r4_cap():
    assert fidelity.death_reward_expected(3000) == pytest.approx(-75.0)
    assert fidelity.death_reward_expected(3000, cap=10.0) == pytest.approx(-93.0)


# ----------------------------------------------------------------- the pod contract
def _cloud_env(tmp_path: Path, **extra: str) -> Dict[str, str]:
    env = {
        podenv.PLATFORM_ENV: "runpod-pod",
        podenv.COMMIT_ENV: "a" * 40,
        podenv.ARCHIVE_SHA_ENV: "b" * 64,
        podenv.MANIFEST_ENV: str(tmp_path / "manifest.json"),
        podenv.SLOT_ROOT_ENV: str(tmp_path / "slots"),
        podenv.SLOT_POOL_ENV: "2",
        podenv.STOP_FILE_ENV: str(tmp_path / "STOP"),
        podenv.SOFT_DEADLINE_ENV: str(10**10),
    }
    env.update(extra)
    return env


def test_platform_defaults_to_mac_and_refuses_unknown():
    assert podenv.platform({}) == "mac" and not podenv.on_cloud({})
    with pytest.raises(podenv.PlatformError):
        podenv.platform({podenv.PLATFORM_ENV: "laptop"})
    with pytest.raises(podenv.PlatformError):
        podenv.cloud_commit({podenv.COMMIT_ENV: "abc"})


def test_pod_guard_stop_flag_and_deadline(tmp_path):
    env = _cloud_env(tmp_path)
    state = podenv.cloud_guard_state(env, now=100.0)
    assert state["ok"] and state["power_ok"] and common.require_guard_ok(state) is None
    (tmp_path / "STOP").write_text("balance stop")
    state = podenv.cloud_guard_state(env, now=100.0)
    assert not state["ok"] and "balance stop" in state["pod_stop_reasons"][0]
    assert "pod guard" in common.require_guard_ok(state)
    (tmp_path / "STOP").unlink()
    late = podenv.cloud_guard_state({**env, podenv.SOFT_DEADLINE_ENV: "50"}, now=100.0)
    assert not late["ok"]
    assert not podenv.cloud_guard_state({**env, podenv.STOP_FILE_ENV: ""}, now=1.0)["ok"]
    poller = supervise.GuardPoller()
    assert "pod guard" in poller.observe(late, 0.0)


def test_pod_tree_manifest_detects_changes(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("x = 1\n")
    env = _cloud_env(tmp_path)
    manifest = {
        "archive_sha256": env[podenv.ARCHIVE_SHA_ENV],
        "files": {"src/a.py": podenv.sha256_file(repo / "src" / "a.py")},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert podenv.tree_problems(repo, env) == []
    (repo / "src" / "b.py").write_text("y = 2\n")
    assert podenv.tree_problems(repo, env) == ["untracked src/b.py"]
    (repo / "src" / "b.py").unlink()
    (repo / "src" / "a.py").write_text("x = 2\n")
    assert podenv.tree_problems(repo, env) == ["modified src/a.py"]
    other = {**env, podenv.ARCHIVE_SHA_ENV: "c" * 64}
    assert "differs" in podenv.tree_problems(repo, other)[0]
    assert "unreadable" in podenv.tree_problems(repo, {})[0]


def test_common_uses_the_pod_contract_on_a_pod(tmp_path, monkeypatch):
    env = _cloud_env(tmp_path)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"archive_sha256": env[podenv.ARCHIVE_SHA_ENV], "files": {}})
    )
    monkeypatch.setattr(podenv, "tree_problems", lambda repo, env=None: [])
    git = common.git_state()
    assert git["commit"] == "a" * 40 and git["dirty_paths"] == ""
    assert common.code_dirty_paths() == []
    assert common.guard_state()["platform"] == "runpod-pod"
    held = common.acquire_slots(2, 1.0)
    with pytest.raises(TimeoutError):
        podenv.acquire_cloud_slots(1, 0.6)
    common.release_slots(held)
    assert len(common.acquire_slots(1, 1.0)) == 1
    record = podenv.platform_record()
    assert record["platform"] == "runpod-pod" and record["commit"] == "a" * 40


def test_package_hashes_cover_the_pod_runner_and_configs():
    hashes = common.package_hashes()
    assert "research/frp_v4_20261007/podenv.py" in hashes
    assert "research/frp_v4_20261007/configs/arm_B4.yaml" in hashes
    assert "research/frp_v4_20261007/README.md" in hashes


def test_attempt_liveness_is_pod_aware_and_guard_stop_markers_are_task_scoped(
    tmp_path, monkeypatch
):
    attempt = tmp_path / "a"
    attempt.mkdir()
    platform = {"pod_id": "pod-A", "pod_name": "rpf-frp4-x-1", "task_id": "train-r4-s20"}
    common.write_new_json(
        attempt / "intent.json",
        {
            "driver_pid": os.getppid(),
            "created_utc": "2026-10-08T00:00:00+00:00",
            "platform": platform,
        },
    )
    monkeypatch.setattr(spec, "PODS_ROOT", tmp_path / "pods")
    monkeypatch.setenv("FRP_V4_POD_ID", "pod-B")  # another pod: the PID means nothing
    assert common.run_attempt_status(attempt) == "incomplete"
    monkeypatch.setenv("FRP_V4_POD_ID", "pod-A")  # same pod: a live PID is running
    assert common.run_attempt_status(attempt) == "running"
    monkeypatch.setenv("FRP_V4_POD_ID", "pod-B")
    marker = tmp_path / "pods" / "rpf-frp4-x-1" / common.GUARD_STOP_MARKER
    marker.parent.mkdir(parents=True)
    from datetime import datetime

    epoch = datetime.fromisoformat("2026-10-08T01:00:00+00:00").timestamp()
    marker.write_text(json.dumps({"epoch": epoch, "running": ["other-task"]}))
    assert common.run_attempt_status(attempt) == "incomplete"  # not this attempt's task
    marker.write_text(json.dumps({"epoch": epoch, "running": ["train-r4-s20"]}))
    assert common.run_attempt_status(attempt) == "guard_stopped"
    marker.write_text(json.dumps({"epoch": epoch - 7200, "running": ["train-r4-s20"]}))
    assert common.run_attempt_status(attempt) == "incomplete"  # attempt started after the stop
    marker.write_text(json.dumps({"epoch": epoch, "running": ["train-r4-s20"]}))
    out, kind = common.next_attempt_dir(tmp_path / "a", common.run_attempt_status)
    assert kind == "guard_rerun"
    assert common.pod_guard_stop_marker("../evil") is None


def test_shard_attempts_sort_numerically_and_allow_gaps(tmp_path):
    root = tmp_path / "run-v1"
    for name in ("shard-3", "shard-3.recovery-10", "shard-3.recovery-2", "shard-3.recovery-x"):
        (root / name).mkdir(parents=True)
    got = [p.name for p in evaluate.shard_attempt_dirs(root, 3)]
    assert got == ["shard-3", "shard-3.recovery-2", "shard-3.recovery-10"]


def test_arm_configs_carry_the_pre_declared_caps():
    assert train_driver.arm_config_problems("R4") == []
    assert train_driver.arm_config_problems("B4") == []


def test_task_id_is_recorded_on_pods(monkeypatch):
    monkeypatch.setenv(podenv.PLATFORM_ENV, "runpod-pod")
    monkeypatch.setenv("FRP_V4_TASK_ID", "shard-7")
    assert podenv.platform_record()["task_id"] == "shard-7"
