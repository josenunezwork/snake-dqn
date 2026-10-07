"""FRP-v5-H package tests (research/frp_v5h_20261008): pre-registration, configs, step 0,
runtime horizon contract, the decision rule, the Phase R plan and merge (fakes only)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
import yaml

from research.frp_v5h_20261008 import (
    analysis,
    common,
    evaluate,
    fidelity,
    namespaces,
    spec,
    step0,
    train_driver,
)

REPO = spec.REPO
MEMO_REF = f"{spec.MEMO['commit']}:{spec.MEMO['path']}"
FRP3 = spec.CHECKPOINT_DIR / spec.FRP3_NAME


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
        if key.startswith("FRP_V5H_"):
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


def test_the_decision_rule_is_the_memo_rule_copied_verbatim():
    memo = _git("show", MEMO_REF)
    assert hashlib.sha256(memo.encode()).hexdigest() == spec.MEMO["sha256"]
    start = memo.index("Status precedence: INCOMPLETE")
    end = memo.index("```", start)
    assert memo[start:end].rstrip("\n") == spec.decision_rule_block()


def test_the_readme_was_committed_before_any_package_code():
    readme = _git(
        "log", "--diff-filter=A", "--format=%H", "--", "research/frp_v5h_20261008/README.md"
    ).split()
    assert len(readme) == 1
    code = _git(
        "log", "--diff-filter=A", "--format=%H", "--", "research/frp_v5h_20261008/*.py"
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
    assert spec.GO_POOLED_DELTA == 20.0
    assert "scripted survival delta >= -0.03" in block and spec.SURVIVAL_FLOOR == -0.03
    assert ">= 4 of 5 seeds" in block and spec.MIN_POSITIVE_SEEDS == 6  # 8-seed mapping
    readme = spec.PROTOCOL.read_text()
    assert "**`>= 6 of 8`**" in readme
    assert "pooled MI10 delta point >= +20" in block and spec.GO_MI10_DELTA == 20.0
    assert "scripted survival delta point >= -0.05" in block
    assert spec.CHAMPION_GUARD_SCRIPTED_SURVIVAL == -0.05 and spec.CHAMPION_GUARD_DELTA == 0.0
    assert "<= 600/mix" in block and spec.STRICT_CAPS == (600,)
    assert spec.WINNERS_CURSE_SHRINK == 0.6 and spec.SEQUENTIAL_INFLATION == 1.02
    assert ">= 0 at H5000 AND > 0 at MI10" in block
    assert "MI10 >= +20 AND H5000 >= 0" in block and spec.RECIPE_MI10_DELTA == 20.0
    assert "< +25 at H5000 AND" in block and spec.KILL_H5000_UPPER == 25.0
    assert "< +40 at MI10" in block and spec.KILL_MI10_UPPER == 40.0
    assert "INCOMPLETE / INVALID_ANALYSIS > GO-H > GO-H_RECIPE > KILL-H > PARTIAL" in block
    assert spec.REFERENCE_SEED == 30  # "k = 0"


def test_spec_shapes_match_the_owner_decisions():
    assert spec.SEEDS == tuple(range(30, 38)) and spec.ARMS == ("H5", "C")
    assert [spec.run_seed(s, "H5") for s in spec.SEEDS] == list(range(2026100830, 2026100838))
    assert [spec.run_seed(s, "C") for s in spec.SEEDS] == list(range(2026100860, 2026100868))
    v4 = set(range(2026100620, 2026100625)) | set(range(2026100650, 2026100655))
    assert not v4 & {spec.run_seed(s, a) for a in spec.ARMS for s in spec.SEEDS}
    assert spec.GAMMAS == {"H5": 0.995, "C": 0.99}
    assert spec.TARGET_PERIODS == {"H5": 1000, "C": 2500}
    assert spec.MAX_UPDATES == 60000 and spec.MARKS == (30000, 60000)
    assert all(d.startswith("apex-frp-v5h-") for d in spec.FRP_DOMAINS)
    assert spec.RUN_ORDER[:4] == (("H5", 30), ("C", 30), ("H5", 31), ("C", 31))
    assert len(spec.RUN_ORDER) == 16
    assert spec.train_purpose(31, "H5") == spec.train_purpose(31, "C")
    assert spec.PHASE_R_POD_HARD_STOP_USD == 10.0
    assert spec.TRAIN_SLOTS == 3 and spec.train_slots() == 3


# ----------------------------------------------------------------- configs
def _yaml(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def test_c_config_is_frp_v4_r4_unchanged():
    assert _yaml(spec.ARM_CONFIGS["C"]) == _yaml(spec.V4_ARM_R4_CONFIG)


def test_h5_config_differs_only_in_gamma_and_target_period():
    h5, c = _yaml(spec.ARM_CONFIGS["H5"]), _yaml(spec.ARM_CONFIGS["C"])
    diff = {}
    for section in set(h5) | set(c):
        for key in set(h5.get(section) or {}) | set(c.get(section) or {}):
            if (h5.get(section) or {}).get(key) != (c.get(section) or {}).get(key):
                diff[(section, key)] = (h5.get(section) or {}).get(key)
    assert diff == spec.H5_CONFIG_DELTA


@pytest.mark.parametrize("arm", ["H5", "C"])
def test_arm_configs_carry_the_pre_declared_contract(arm):
    assert train_driver.arm_config_problems(arm) == []


def test_loaded_config_drives_gamma_and_target_period():
    from src.core.config_loader import load_and_initialize_config
    from src.core.game_config import GameConfig

    load_and_initialize_config(str(spec.ARM_CONFIGS["H5"]))
    assert GameConfig.APEX_GAMMA == 0.995 and GameConfig.APEX_TARGET_UPDATE_FREQ == 1000
    load_and_initialize_config(str(spec.ARM_CONFIGS["C"]))
    assert GameConfig.APEX_GAMMA == 0.99 and GameConfig.APEX_TARGET_UPDATE_FREQ == 2500


# ----------------------------------------------------------------- step 0
@pytest.fixture(scope="module")
def frp3_blob():
    if not FRP3.is_file() or common.sha256_file(FRP3) != spec.FRP3_SHA256:
        pytest.skip("frp3-s12 checkpoint not available")
    return torch.load(FRP3, map_location="cpu", weights_only=False)


def test_h5_step0_is_exactly_twice_frp3_with_gamma_rebased(frp3_blob):
    scaled = step0.rescale_checkpoint(frp3_blob)
    checks = step0.verify(frp3_blob, scaled, 2.0)
    assert checks["q_batched_equal_scaled"] and checks["argmax_identical"]
    assert set(checks["contract_gamma_locations"].values()) == {0.995}
    assert step0.contract_problems(scaled, "H5") == []
    assert step0.contract_problems(frp3_blob, "C") == []
    assert step0.contract_problems(scaled, "C") != []
    assert "optimizer_state_dict" not in scaled
    for key in step0.STATE_KEYS:
        if key in frp3_blob:
            for name in spec.HEAD_KEYS:
                assert torch.equal(scaled[key][name], frp3_blob[key][name] * 2.0)


def test_h5_step0_write_and_resume_contract(tmp_path, frp3_blob, monkeypatch):
    from src.scripts.apex_train import load_validated_apex_resume_checkpoint

    monkeypatch.setattr(common, "git_state", lambda: {"commit": "test"})
    out = tmp_path / "step0"
    assert step0.write_step0(FRP3, out) == 0
    manifest = common.read_json(out / "manifest.json")
    path = Path(manifest["checkpoint"]["path"])
    assert manifest["factor"] == 2.0 and manifest["gamma"] == 0.995
    assert manifest["verification"]["eval_loader_q_equal_scaled"]
    ok = load_validated_apex_resume_checkpoint(
        str(path), dict(spec.contract("H5")), map_location="cpu"
    )
    assert ok is not None and float(ok["gamma"]) == 0.995
    blob = torch.load(path, map_location="cpu", weights_only=False)
    assert step0.contract_problems(blob, "H5") == [] and step0.contract_problems(blob, "C")
    assert manifest["stale_metadata_not_read"]["config.target_update_freq"] == 2500
    # The learner validates gamma on a weights-only resume: H5's step 0 loads under gamma 0.995
    # and is refused under 0.99 (so the rebase is required), and frp3-s12 is refused under 0.995.
    from src.training.apex_buffer import LocalApexBuffer
    from src.training.apex_learner import create_apex_learner

    def learner(gamma):
        return create_apex_learner(
            input_size=61,
            hidden_size=512,
            output_size=6,
            batch_size=256,
            learning_rate=1e-4,
            gamma=gamma,
            n_step=3,
            target_update_freq=1000,
            buffer_client=LocalApexBuffer(capacity=64, state_size=61),
            min_buffer_size=64,
            use_compile=False,
        )

    learner(0.995).load_state_dict(ok, resume_mode="weights-only")
    with pytest.raises(ValueError):
        learner(0.99).load_state_dict(ok, resume_mode="weights-only")
    frp3 = load_validated_apex_resume_checkpoint(str(FRP3), {}, map_location="cpu")
    with pytest.raises(ValueError):
        learner(0.995).load_state_dict(frp3, resume_mode="weights-only")


def test_step0_paths_per_arm():
    assert spec.step0_path(arm="C") == spec.CHECKPOINT_DIR / spec.FRP3_NAME
    assert spec.step0_path(arm="H5") == spec.STEP0_DIR / spec.H5_STEP0_NAME
    with pytest.raises(ValueError):
        spec.step0_path(arm="R4")


def test_rebase_docstring_is_honest_about_gamma():
    from src.scripts import rebase_checkpoint

    doc = rebase_checkpoint.__doc__
    assert "byte-identical" in doc and "gamma/n_step/network" not in doc
    assert "changes metadata only" in doc and "run's config" in doc
    assert "REQUIRED" in doc


# ----------------------------------------------------------------- runtime horizon contract
def test_learner_clamp_accounting_and_learner_path_clip():
    from src.core.device_manager import DeviceManager
    from src.training.apex_buffer import LocalApexBuffer
    from src.training.apex_learner import ApexLearner, ApexLearnerConfig

    DeviceManager.override_device(torch.device("cpu"))
    try:
        config = ApexLearnerConfig(
            input_size=8,
            hidden_size=32,
            output_size=6,
            batch_size=16,
            learning_rate=1e-3,
            gamma=0.995,
            target_update_freq=1000,
            min_buffer_size=32,
            log_interval=1000,
            weight_broadcast_interval=10,
        )
        assert config.q_value_clip == spec.Q_VALUE_CLIP
        buf = LocalApexBuffer(capacity=200, alpha=0.6, state_size=8)
        rng = np.random.default_rng(0)
        for i in range(64):
            reward = 500.0 if i % 2 else -500.0  # every target is past the +-100 clip
            buf.add(torch.randn(8), int(rng.integers(0, 6)), reward, torch.randn(8), True)
        learner = ApexLearner(config, buffer_client=buf, device=torch.device("cpu"))
        targets = learner.compute_td_targets(
            torch.tensor([500.0, -500.0, 1.0]),
            torch.randn(3, 8),
            torch.tensor([1.0, 1.0, 1.0]),
        )
        assert targets.tolist() == [100.0, -100.0, 1.0]
        metrics = learner.train_step()
        assert metrics["td_target_clamp_fraction"] == 1.0
        stats = learner.td_clamp_stats()
        assert stats["targets"] == 16 and stats["clamped"] == 16 and stats["fraction"] == 1.0
        assert stats["clamped_low"] + stats["clamped_high"] == 16 and stats["clamped_low"] > 0
        assert learner.config.gamma == 0.995 and learner.config.target_update_freq == 1000
    finally:
        DeviceManager.reset_for_testing()


def test_gate_world_actor_rows_carry_the_actor_contract():
    from src.scripts.apex_train import summarize_gate_world_actor_stats
    from src.training.gate_world import merge_gate_stats

    empty = merge_gate_stats([])
    rows = [
        {"actor_id": 0, "epsilon": 0.1, "gamma": 0.995, "n_step": 3, "gate_world": dict(empty)},
        {"actor_id": 1, "epsilon": 0.05, "gamma": 0.995, "n_step": 3, "gate_world": dict(empty)},
    ]
    out = summarize_gate_world_actor_stats(rows)
    assert [r["actor_contract"] for r in out["per_actor"]] == [{"gamma": 0.995, "n_step": 3}] * 2


def _contract_summary(arm: str, **override: Any) -> Dict[str, Any]:
    summary = {
        "learner_contract": {
            "gamma": spec.GAMMAS[arm],
            "n_step": 3,
            "target_update_freq": spec.TARGET_PERIODS[arm],
            "q_value_clip": 100.0,
        },
        "gate_world": {
            "per_actor": [
                {"actor_id": i, "actor_contract": {"gamma": spec.GAMMAS[arm], "n_step": 3}}
                for i in range(5)
            ]
        },
        "td_target_clamp": {"targets": 100, "clamped": 0, "fraction": 0.0},
    }
    summary.update(override)
    return summary


def test_horizon_contract_problems():
    assert train_driver.horizon_contract_problems("H5", _contract_summary("H5")) == []
    assert train_driver.horizon_contract_problems("C", _contract_summary("C")) == []
    assert train_driver.horizon_contract_problems("H5", _contract_summary("C"))
    bad = _contract_summary("H5")
    bad["gate_world"]["per_actor"][3]["actor_contract"]["gamma"] = 0.99
    assert any("actor 3" in p for p in train_driver.horizon_contract_problems("H5", bad))
    assert train_driver.horizon_contract_problems("H5", _contract_summary("H5", td_target_clamp={}))
    assert any("expected 0..0" in p for p in fidelity.f7_problems("H5", _contract_summary("H5")))
    one = _contract_summary("H5")
    one["gate_world"]["per_actor"] = one["gate_world"]["per_actor"][:1]
    assert fidelity.f7_problems("H5", one) == []
    four = _contract_summary("C")
    four["gate_world"]["per_actor"] = four["gate_world"]["per_actor"][:4]
    assert train_driver.horizon_contract_problems("C", four)


# ----------------------------------------------------------------- training commands
def test_apex_train_command_per_arm(tmp_path):
    cmd = train_driver.apex_train_command(31, tmp_path, Path("/s0.pth"), arm="H5")
    assert cmd[cmd.index("--config") + 1] == str(spec.ARM_CONFIGS["H5"])
    assert cmd[cmd.index("--seed") + 1] == "2026100831"
    assert cmd[cmd.index("--num-actors") + 1] == "5"
    assert cmd[cmd.index("--max-learner-updates") + 1] == "60000"
    assert cmd[cmd.index("--save-at-updates") + 1] == "0,30000,60000"
    cmd = train_driver.apex_train_command(31, tmp_path, Path("/s0.pth"), arm="C", num_actors=1)
    assert cmd[cmd.index("--config") + 1] == str(spec.ARM_CONFIGS["C"])
    assert cmd[cmd.index("--seed") + 1] == "2026100861"
    assert cmd[cmd.index("--num-actors") + 1] == "1"


def test_gate_world_spec_is_shared_by_the_arms_of_a_seed():
    excl = {"path": "/x.json", "sha256": "0" * 64}
    h5 = train_driver.gate_world_spec(33, excl, arm="H5")
    c = train_driver.gate_world_spec(33, excl, arm="C")
    assert h5 == c and h5["seed_purpose"] == "seed33/actor{actor_id}"
    assert h5["seed_domain"] == spec.TRAIN_DOMAIN and h5["horizon"] == 10000


def test_preflight_rejects_unknown_seed_and_arm(tmp_path):
    with pytest.raises(ValueError):
        train_driver.preflight(20, tmp_path / "x", arm="H5")
    with pytest.raises(ValueError):
        train_driver.preflight(30, tmp_path / "x", arm="R4")


# ----------------------------------------------------------------- fidelity bookkeeping
def test_fidelity_checks_and_h5_step0_binding():
    assert fidelity.checks_for("H5") == fidelity.checks_for("C")
    assert {"f1", "f2", "f3", "f3h5", "f7", "hazard"} <= set(fidelity.CHECKS)
    rat = {"commit": "c", "sha256": "r", "exploration_filter": "route"}
    step0_c = {"checkpoint": {"sha256": "s0"}}
    step0_h5 = {"checkpoint": {"sha256": "h5"}}
    report = {"training_exclusions": {"sha256": "e"}}
    rows = {}
    for check in fidelity.CHECKS:
        rows[check] = {
            "status": "ok",
            "intent": {
                "commit": "c",
                "ratification": {"sha256": "r"},
                "step0_sha256": "s0",
                "step0_h5_sha256": "h5",
                "training_exclusions_sha256": "e",
                "exploration_filter": "route",
                "roster_mode": spec.ROSTER_MODE,
            },
        }
    snap = {"arm": "H5", "checks": rows}
    assert fidelity.fidelity_problems(snap, step0_c, report, rat, "H5", step0_h5) == []
    other = {"checkpoint": {"sha256": "zz"}}
    problems = fidelity.fidelity_problems(snap, step0_c, report, rat, "H5", other)
    assert sorted(p.split(":")[0] for p in problems) == sorted(fidelity.H5_CHECKS)


# ----------------------------------------------------------------- namespaces
def test_eval_banks_are_fresh_and_disjoint_from_frp_v4s():
    from research.frp_v4_20261007 import namespaces as v4ns

    mine = namespaces.eval_banks()
    assert set(mine) == {f"eval/seed{s}" for s in spec.SEEDS} | {"fidelity/f1", "fidelity/f4"}
    ours = {s for v in mine.values() for s in v}
    theirs = {s for v in v4ns.eval_banks().values() for s in v}
    assert not ours & theirs
    assert len(ours) == sum(len(v) for v in mine.values())


def test_stream_purposes_cover_both_arms_and_f7():
    purposes = namespaces.stream_purposes()
    train = [p for d, p in purposes if d == spec.TRAIN_DOMAIN]
    assert len(train) == len(spec.SEEDS) * spec.NUM_ACTORS
    fid = {p for d, p in purposes if d == spec.FIDELITY_DOMAIN}
    assert {"f3", "f3h5", "f7/H5/actor0", "f7/C/actor0"} <= fid


def test_frp_v4_exclusions_cover_banks_streams_domains_and_file(tmp_path):
    from research.frp_v4_20261007 import spec as v4spec

    sets = namespaces.frp_v4_exclusions(tmp_path)  # no exclusion file here: analytic only
    assert sets["exclusion_file"]["present"] is False
    names = set(sets["sets"])
    assert any(n.startswith("frp-v4 bank eval/seed20") for n in names)
    assert any("B4/seed20/actor0" in n for n in names)
    for domain in v4spec.FRP_DOMAINS:
        assert any(n.startswith(f"frp-v4 domain {domain}/") for n in names)
    (tmp_path / v4spec.EXCLUSIONS_NAME).write_text("[1, 2]")
    common.write_new_json(
        tmp_path / v4spec.NAMESPACE_REPORT_NAME, {"training_exclusions": {"sha256": "0" * 64}}
    )
    with pytest.raises(ValueError):
        namespaces.frp_v4_exclusions(tmp_path)


def test_e0_domains_are_excluded_by_name():
    assert "apex-train-smarter-e0-v1" in spec.E0_DOMAINS


# ----------------------------------------------------------------- analysis: Welch and rule
def test_welch_contrast_matches_hand_values():
    from src.scripts.eval_stats import student_t_isf

    a, b = [30.0, 10.0, 20.0, 40.0], [5.0, 15.0, 0.0, 10.0]
    row = analysis.welch_contrast(a, b)
    va, vb = np.var(a, ddof=1) / 4, np.var(b, ddof=1) / 4
    df = (va + vb) ** 2 / (va**2 / 3 + vb**2 / 3)
    t = student_t_isf(0.10, df)
    assert row["point"] == pytest.approx(17.5)
    assert row["df"] == pytest.approx(df) and row["ub90"] == pytest.approx(
        17.5 + t * math.sqrt(va + vb)
    )
    assert row["lb90"] == pytest.approx(17.5 - t * math.sqrt(va + vb))
    assert not analysis.welch_contrast([1.0], [2.0, 3.0])["available"]


def _cell(mu=30.0, lb=5.0, ub=55.0, scripted=3.0, surv=None, effects=None, sd=None):
    survival = {"frozen": 0.0, "scripted": -0.01, "mixed": 0.01}
    survival.update(surv or {})
    effects = effects if effects is not None else [mu] * len(spec.SEEDS)
    per_seed = [
        {"seed": s, "hero": spec.CELL_PRIMARY, "effect": e, "own_world_bound": {"lb90": 0.0}}
        for s, e in zip(spec.SEEDS, effects)
    ]
    return {
        "pooled": {"available": True, "mu": mu, "lb90": lb, "ub90": ub},
        "survival_by_mix": survival,
        "mean_delta_by_mix": {"frozen": 40.0, "scripted": scripted, "mixed": 30.0},
        "positive_seeds": sum(1 for e in effects if e > 0),
        "per_seed": per_seed,
        "paired_sd_by_mix": sd or {"frozen": 250.0, "scripted": 311.0, "mixed": 200.0},
    }


def _spread(center: float, half: float = 10.0) -> List[float]:
    return [center + half * (1 if i % 2 else -1) for i in range(len(spec.SEEDS))]


def _guard(effect=10.0, scripted=0.0):
    return {"h5000_effect": effect, "survival_by_mix": {"scripted": scripted}}


def _decide(h5=None, h10=None, c5=None, c10=None, prefix=True, guard=None, cap=600):
    return analysis.phase_r_decision(
        h5 or _cell(effects=_spread(30.0)),
        h10 or _cell(mu=40.0, effects=_spread(40.0)),
        prefix,
        guard or _guard(),
        c5 or _cell(effects=_spread(10.0)),
        c10 or _cell(effects=_spread(10.0)),
        cap,
    )


def test_decision_go_h():
    go = _decide(
        h5=_cell(mu=80.0, lb=60.0, ub=100.0, effects=_spread(80.0)),
        h10=_cell(mu=90.0, effects=_spread(90.0)),
    )
    assert go["status"] == "GO_H" and not go["failed_clauses"]
    assert go["contrasts"]["h5000"]["point"] == pytest.approx(70.0)
    assert go["decision_rule_sha256"] == spec.DECISION_RULE_SHA256


def test_decision_go_h_recipe():
    # H5 vs I fails (1) (point 15) but the contrast is MI10 +25 and H5000 +5: recipe.
    recipe = _decide(
        h5=_cell(mu=15.0, lb=2.0, ub=28.0, effects=_spread(15.0)),
        h10=_cell(mu=35.0, effects=_spread(35.0)),
        c5=_cell(mu=10.0, effects=_spread(10.0)),
        c10=_cell(mu=10.0, effects=_spread(10.0)),
    )
    assert recipe["status"] == "GO_H_RECIPE"
    assert "c1_pooled_h5000" in recipe["failed_clauses"]
    # recipe needs (2), (3), (5-controls) and (6)
    assert (
        _decide(
            h5=_cell(mu=15.0, lb=2.0, ub=28.0, effects=_spread(15.0), surv={"mixed": -0.05}),
            h10=_cell(mu=35.0, effects=_spread(35.0)),
        )["status"]
        != "GO_H_RECIPE"
    )
    no_controls = _decide(
        h5=_cell(mu=15.0, lb=2.0, ub=28.0, effects=_spread(15.0)),
        h10=_cell(mu=35.0, effects=_spread(35.0)),
        prefix=False,
    )
    assert no_controls["status"] != "GO_H_RECIPE"
    assert "PREFIX_CONTROLS_FAILED" in no_controls["status_qualifier"]


def test_decision_kill_h_and_partial():
    kill = _decide(
        h5=_cell(mu=5.0, lb=-5.0, ub=15.0, effects=_spread(5.0, 2.0)),
        h10=_cell(mu=5.0, effects=_spread(5.0, 2.0)),
        c5=_cell(effects=_spread(5.0, 2.0)),
        c10=_cell(effects=_spread(5.0, 2.0)),
    )
    assert kill["status"] == "KILL_H"
    assert kill["kill_h"]["h5000_ub90"] < 25 and kill["kill_h"]["mi10_ub90"] < 40
    # wide contrasts: neither GO, RECIPE nor KILL
    partial = _decide(
        h5=_cell(mu=12.0, lb=-5.0, ub=30.0, effects=_spread(12.0, 40.0)),
        h10=_cell(mu=12.0, effects=_spread(12.0, 60.0)),
        c5=_cell(effects=_spread(5.0, 40.0)),
        c10=_cell(effects=_spread(5.0, 60.0)),
    )
    assert partial["status"] == "PARTIAL" and partial["failed_clauses"]


def test_decision_clause_boundaries():
    clauses = _decide(h5=_cell(mu=20.0, lb=0.001, effects=_spread(20.0)))["clauses"]
    assert clauses["c1_pooled_h5000"]["pass"]
    effects = [5.0] * 6 + [-1.0, -2.0]
    assert _decide(h5=_cell(effects=effects))["clauses"]["c4_positive_seeds"]["pass"]
    effects = [5.0] * 5 + [-1.0, -2.0, -3.0]
    assert not _decide(h5=_cell(effects=effects))["clauses"]["c4_positive_seeds"]["pass"]
    # (8): H5000 contrast exactly 0 passes, MI10 exactly 0 fails
    zero = _decide(
        h5=_cell(effects=_spread(10.0)),
        c5=_cell(effects=_spread(10.0)),
        h10=_cell(mu=30.0, effects=_spread(10.0)),
        c10=_cell(effects=_spread(10.0)),
    )["clauses"]["c8_attribution"]
    assert zero["h5000_point"] == 0.0 and zero["mi10_point"] == 0.0 and not zero["pass"]
    assert not _decide(guard=_guard(effect=0.0))["clauses"]["c6_champion_guard"]["pass"]
    assert _decide(guard=_guard(scripted=-0.05))["clauses"]["c6_champion_guard"]["pass"]


def test_decision_invalid_inputs():
    bad = _cell()
    bad["pooled"] = {"available": False}
    assert _decide(h5=bad)["status"] == "INVALID_ANALYSIS"
    assert _decide(cap=900)["status"] == "INVALID_ANALYSIS"
    short = _cell()
    short["per_seed"] = short["per_seed"][:5]
    assert _decide(c5=short)["status"] == "INVALID_ANALYSIS"


def test_gate_feasibility_thresholds_with_eight_seeds():
    ok = analysis.gate_feasibility(_cell(mu=70.0, lb=45.0), 600)
    assert ok["sd_star"] == 311.0 and ok["pass"]
    assert not analysis.gate_feasibility(_cell(mu=50.0, lb=28.0), 600)["pass"]


# ----------------------------------------------------------------- Phase R plan
def test_the_plan_has_the_pre_registered_sizes():
    units = evaluate.build_units()
    tiers = evaluate.plan_summary(units, 3, (1,))["tiers"]
    assert tiers["1"]["episodes"] == 2400 and tiers["1"]["control_episodes"] == 54
    assert tiers["2"]["episodes"] == 1536 and tiers["2"]["control_episodes"] == 6
    champion = [u for u in units if u.hero == spec.CELL_CHAMPION]
    assert {u.seed for u in champion} == {30} and {u.tier for u in champion} == {1}
    for hero in (analysis.INCUMBENT, spec.CELL_PRIMARY, spec.CELL_CONTROL):
        rows = [u for u in units if u.hero == hero and not u.control]
        assert sum(len(u.worlds) for u in rows) == 768
    assert {u.horizon for u in units if not u.control} == {10000}
    assert {u.horizon for u in units if u.control} == {5000}


def test_each_seed_plays_its_own_worlds_and_groups_never_split():
    units = evaluate.build_units()
    banks = {s: set(namespaces.eval_bank(s)) for s in spec.SEEDS}
    for unit in units:
        assert set(unit.worlds) <= banks[unit.seed]
    for shards in (1, 3, 16):
        split = evaluate.shard_units(evaluate.select_tiers(units, (1,)), shards)
        owner: Dict[str, int] = {}
        for k, rows in enumerate(split):
            for u in rows:
                assert owner.setdefault(u.group, k) == k


def test_plan_digest_is_fixed_before_phase_r():
    assert evaluate.plan_digest(evaluate.build_units()) == (
        "6704b0b8a8fc44266c2fc43cdabf73bb9f676be70a7f4b850dfc98ab75adafc4"
    )


def test_incumbent_is_frp3_s12():
    path, sha = evaluate.hero_checkpoint(analysis.INCUMBENT, 30)
    assert sha == spec.FRP3_SHA256 and path.endswith(spec.FRP3_NAME)


# ----------------------------------------------------------------- merge end to end (fakes)
def _hazard():
    return evaluate.empty_hazard_table()


def _entry(hero, seed, mix, world, mi, surv=1.0, horizon=5000, prefix=None):
    return {
        "hero": hero,
        "seed": seed,
        "mix": mix,
        "world_seed": world,
        "horizon": horizon,
        "record": {"mass_integral": mi, "survival_fraction": surv},
        "prefix_h5000": prefix,
        "frame_stats": {"hazard": _hazard(), "death": None},
    }


def _sha_of(hero: str) -> str:
    if hero == analysis.INCUMBENT:
        return spec.STEP0_SHA256
    if hero == spec.CELL_CHAMPION:
        return spec.CHAMPION[1]
    return hashlib.sha256(hero.encode()).hexdigest()


def _fake_records(units, gains, rng):
    heroes: Dict[str, Any] = {}
    entries: List[Dict[str, Any]] = []
    for unit in units:
        sha = _sha_of(unit.hero)
        heroes[f"{unit.hero}|s{unit.seed}"] = {"path": "/x", "sha256": sha}
        for w in unit.worlds:
            mi = 100.0 + rng.normal(0, 3) + gains.get(unit.hero, 0.0)
            block = {k: 1 for k in evaluate.PREFIX_KEYS}
            block.update({"mass_integral": mi, "survival_fraction": 1.0})
            entry = _entry(unit.hero, unit.seed, unit.mix, w, 2 * mi, 1.0, unit.horizon, block)
            entry.update({"tier": unit.tier, "platform_cpu": "M5", "hero_sha256": sha})
            if unit.control:
                entry.update({"control": True, "prefix_h5000": None, "record": dict(block)})
            entries.append(entry)
    nested = {
        (e["hero"], e["seed"], e["mix"], e["world_seed"]): e
        for e in entries
        if not e.get("control")
    }
    for e in entries:
        if e.get("control"):
            e["record"] = dict(
                nested[(e["hero"], e["seed"], e["mix"], e["world_seed"])]["prefix_h5000"]
            )
    return heroes, entries


def test_merge_end_to_end_decides_with_the_control(tmp_path, monkeypatch):
    units = evaluate.build_units(smoke_frames=10)
    settings = evaluate.phase_settings(10)
    bank = evaluate.seed_bank
    monkeypatch.setattr(evaluate, "build_units", lambda smoke_frames=None: units)
    monkeypatch.setattr(evaluate, "phase_settings", lambda smoke_frames=None: settings)
    monkeypatch.setattr(evaluate, "seed_bank", lambda seed, smoke: bank(seed, True))
    monkeypatch.setattr(evaluate, "training_exploration", lambda root=None: {"runs": {}})
    monkeypatch.setattr(spec, "SEEDS", tuple(settings["seeds"]))
    gains = {spec.CELL_PRIMARY: 40.0, spec.CELL_CONTROL: 15.0, spec.CELL_CHAMPION: -10.0}
    heroes, entries = _fake_records(units, gains, np.random.default_rng(3))
    shard = tmp_path / "s0"
    (shard / "records").mkdir(parents=True)
    common.write_new_json(
        shard / "intent.json",
        {
            "plan_digest": evaluate.plan_digest(units),
            "heroes": heroes,
            "git": {"commit": "c0ffee"},
            "ratification": {"sha256": "r1", "commit": "c0ffee"},
            "package": {"research/frp_v5h_20261008/spec.py": "p1"},
            "decision_rule_sha256": spec.DECISION_RULE_SHA256,
            "created_utc": "2026-10-09T00:00:00+00:00",
        },
    )
    for entry in entries:
        common.write_new_json(shard / "records" / evaluate.record_name(entry), entry)
    args = evaluate.parse_args(["merge", "--shard-dirs", str(shard), "--out", str(tmp_path / "m")])
    assert evaluate.merge(args) == 0
    summary = common.read_json(tmp_path / "m" / "summary.json")
    assert summary["tiers_complete"] == {"1": True, "2": True}
    assert summary["prefix_identity"]["pass"] and summary["strict_cap"]["cap"] == 600
    decision = summary["analysis"]["decision"]
    assert "c8_attribution" in decision["clauses"]
    assert decision["contrasts"]["h5000"]["point"] == pytest.approx(25.0, abs=3.0)
    assert decision["status"] in ("GO_H", "GO_H_RECIPE", "PARTIAL", "KILL_H")
    cells = summary["analysis"]["cells"]
    assert {spec.CELL_PRIMARY, spec.CELL_CONTROL, spec.CELL_DESCRIPTIVE} <= set(cells)
    assert summary["decision"]["status"] == decision["status"]
    assert json.dumps(summary)  # serialisable


def test_guarded_slots_rereads_the_guard_after_the_slot_wait(monkeypatch):
    states = iter([{"ok": True}, {"ok": False}])
    monkeypatch.setattr(common, "guard_state", lambda: next(states))
    monkeypatch.setattr(common, "require_guard_ok", lambda s: None if s["ok"] else "battery")
    released = []
    monkeypatch.setattr(common, "acquire_slots", lambda n, t: ["h"])
    monkeypatch.setattr(common, "release_slots", lambda h: released.append(h))
    with pytest.raises(RuntimeError, match="refusing to start"):
        with common.guarded_slots(3, 1.0):
            raise AssertionError("must not start")
    assert released == [["h"]]


def test_frp_v4_smoke_banks_are_excluded(tmp_path):
    names = set(namespaces.frp_v4_exclusions(tmp_path)["sets"])
    assert {"frp-v4 smoke R/seed20", "frp-v4 smoke R/seed21"} <= names


def test_amendment_a2_skips_the_one_colliding_eval_index():
    from research.apex_safety_20260926 import dev_screen

    assert spec.EVAL_BANK_SKIPPED_INDICES == {35: (30,)}
    raw = dev_screen.screen_seeds(33, spec.EVAL_DOMAIN, "seed35")
    assert raw[30] == 290125039
    assert namespaces.eval_bank(35) == raw[:30] + raw[31:33]
    for seed in spec.SEEDS:
        if seed != 35:
            assert namespaces.eval_bank(seed) == dev_screen.screen_seeds(
                32, spec.EVAL_DOMAIN, f"seed{seed}"
            )
    assert spec.NAMESPACE_DIR.name == "namespaces-r2"
