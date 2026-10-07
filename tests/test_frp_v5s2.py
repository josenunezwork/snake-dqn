"""FRP-v5-S2 package tests (research/frp_v5s2_20261009; FRP-v5-S's tests forked, plus the S2
identity and disjointness tests): pre-registration, configs, the horizon switch, the exact
zero-column step 0, the runtime contract, fidelity bookkeeping, the decision rule and validity,
the Phase R plan and merge (fakes only; no episode, run or check is played)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
import yaml

from research.frp_v5s2_20261009 import (
    analysis,
    common,
    evaluate,
    fidelity,
    namespaces,
    ratify,
    spec,
    step0,
    switch,
    train_driver,
)

REPO = spec.REPO
FRP3 = spec.CHECKPOINT_DIR / spec.FRP3_NAME
E0_BATCHES = spec.E0_SAMPLES_DIR / "batches"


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
        if key.startswith("FRP_V5S2_"):
            monkeypatch.delenv(key)
    yield
    game_config._current_config = previous


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
    ).stdout


# ----------------------------------------------------------------- pre-registration
def test_the_readme_decision_rule_block_is_pinned():
    assert spec.DECISION_RULE_SHA256 == (
        "a225e5b0dc0c507057ff88f6f068cf44cacf6af8fe4b279d8755acc0738a3b06"
    )
    assert spec.decision_rule_sha256() == spec.DECISION_RULE_SHA256
    text = spec.PROTOCOL.read_text(encoding="utf-8")
    block = text.split("<!-- DECISION-RULE-BEGIN -->\n", 1)[1].split(
        "\n<!-- DECISION-RULE-END -->", 1
    )[0]
    assert hashlib.sha256(block.encode()).hexdigest() == spec.DECISION_RULE_SHA256


def test_the_s2_record_was_committed_before_any_package_code():
    record = _git(
        "log",
        "--diff-filter=A",
        "--format=%H",
        "--",
        "research/frp_v5s2_20261009/governance/decisions.md",
    ).split()
    assert len(record) == 1 and record[0].startswith(spec.S2_REGISTRATION_COMMIT)
    code = _git(
        "log", "--diff-filter=A", "--format=%H", "--", "research/frp_v5s2_20261009/*.py"
    ).split()
    for commit in code:
        assert commit != record[0]
        base = subprocess.run(
            ["git", "-C", str(REPO), "merge-base", "--is-ancestor", record[0], commit]
        )
        assert base.returncode == 0, f"{commit} added code without the S2 record before it"
    # FRP-v5-S's own pre-registration (the rule's origin) precedes the S2 record.
    base = subprocess.run(
        [
            "git",
            "-C",
            str(REPO),
            "merge-base",
            "--is-ancestor",
            spec.PREREGISTRATION_COMMIT,
            record[0],
        ]
    )
    assert base.returncode == 0


def test_decision_constants_equal_the_pre_registered_rule():
    block = spec.decision_rule_block()
    assert "pooled H5000 delta point >= +20 AND HK one-sided 90% lower bound > 0" in block
    assert spec.GO_POOLED_DELTA == 20.0
    assert "scripted survival delta >= -0.03" in block and spec.SURVIVAL_FLOOR == -0.03
    assert ">= 6 of 8 seeds" in block and spec.MIN_POSITIVE_SEEDS == 6
    assert "pooled MI10 delta point >= +20" in block and spec.GO_MI10_DELTA == 20.0
    assert "scripted survival delta point >= -0.05" in block
    assert spec.CHAMPION_GUARD_SCRIPTED_SURVIVAL == -0.05 and spec.CHAMPION_GUARD_DELTA == 0.0
    assert "<= 600/mix" in block and spec.STRICT_CAPS == (600,)
    assert spec.WINNERS_CURSE_SHRINK == 0.6 and spec.SEQUENTIAL_INFLATION == 1.02
    assert ">= 0 at H5000 AND > 0 at MI10" in block
    assert "MI10 >= +20 AND H5000 >= 0" in block and spec.RECIPE_MI10_DELTA == 20.0
    assert "< +25 at H5000 AND" in block and spec.KILL_H5000_UPPER == 25.0
    assert "< +40 at MI10" in block and spec.KILL_MI10_UPPER == 40.0
    assert "INCOMPLETE / INVALID_ANALYSIS > GO-S > GO-S_RECIPE > KILL-S > PARTIAL" in block
    assert "seeds 40-47" in block and spec.REFERENCE_SEED == 40  # "k = 0" is seed 40
    assert "closed AT THIS DOSE (60k updates, E0's six inputs, zero-column warm start," in block
    assert spec.KILL_SCOPE.startswith(
        "closed AT THIS DOSE (60k updates, E0's six inputs, zero-column warm start, under the "
        "recorded horizon switch); other inputs or a longer dose need new evidence"
    )


def test_spec_shapes_match_the_owner_decisions():
    assert spec.SEEDS == tuple(range(40, 48)) and spec.ARMS == ("S", "C")
    assert [spec.run_seed(s, "S") for s in spec.SEEDS] == list(range(2026100940, 2026100948))
    assert [spec.run_seed(s, "C") for s in spec.SEEDS] == list(range(2026100990, 2026100998))
    v5h = set(range(2026100830, 2026100838)) | set(range(2026100860, 2026100868))
    assert not v5h & {spec.run_seed(s, a) for a in spec.ARMS for s in spec.SEEDS}
    assert spec.RUN_ORDER[:4] == (("S", 40), ("C", 40), ("S", 41), ("C", 41))
    assert len(spec.RUN_ORDER) == 16
    assert spec.train_purpose(41, "S") == spec.train_purpose(41, "C")
    assert all(d.startswith("apex-frp-v5s2-") for d in spec.FRP_DOMAINS)
    assert spec.INPUT_SIZES == {"S": 67, "C": 61}
    assert spec.contract("S", "OFF")["input_size"] == 67 and spec.contract("C", "ON")["gamma"] == (
        0.995
    )
    assert spec.gamma("OFF") == 0.99 and spec.target_period("ON") == 1000
    assert spec.TIME_BOX_END_UTC == "2026-10-23T07:00:00+00:00"
    assert spec.EVAL_BANK_SKIPPED_INDICES == {43: (30,)}  # S2 amendment B1
    assert spec.NAMESPACE_DIR.name == "namespaces" and spec.FIDELITY_ROOT.name == "fidelity"
    assert spec.ARTIFACT_ROOT == Path(
        "/Users/josenunez/Projects/ml/snake-dqn-artifacts/frp-v5s2-20261009"
    )
    acks = set(spec.RATIFICATION_ACKS)
    from research.frp_v5h_20261008 import spec as v5hspec

    assert acks == (set(v5hspec.RATIFICATION_ACKS) - {"horizon_bundle"}) | {
        "sight_inputs",
        "horizon_switch",
    }
    assert set(ratify.ACK_TEXT) == acks
    assert spec.CELL_PRIMARY == "S@60000" and spec.CELL_CONTROL_DESCRIPTIVE == "C@30000"
    assert spec.E0_PROVENANCE["code"]["sha256"].startswith("2f7c17e3")
    with pytest.raises(ValueError):
        spec.arm_config("H5", "OFF")
    with pytest.raises(ValueError):
        spec.gamma("MAYBE")


def test_e0_code_is_the_pinned_one():
    assert fidelity.e0_code_problems()["problems"] == []


# ----------------------------------------------------------------- configs
def _yaml(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def _diff(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[tuple, Any]:
    out = {}
    for section in set(a) | set(b):
        for key in set(a.get(section) or {}) | set(b.get(section) or {}):
            if (a.get(section) or {}).get(key) != (b.get(section) or {}).get(key):
                out[(section, key)] = (a.get(section) or {}).get(key)
    return out


def test_control_configs_are_v5h_unchanged():
    c, ch = _yaml(spec.arm_config("C", "OFF")), _yaml(spec.arm_config("C", "ON"))
    assert c == _yaml(spec.V5H_ARM_C_CONFIG) == _yaml(spec.V4_ARM_R4_CONFIG)
    assert ch == _yaml(spec.V5H_ARM_H5_CONFIG)
    assert _diff(ch, c) == spec.HORIZON_CONFIG_DELTA


def test_sight_configs_differ_only_in_the_two_sight_keys():
    s, c = _yaml(spec.arm_config("S", "OFF")), _yaml(spec.arm_config("C", "OFF"))
    sh, ch = _yaml(spec.arm_config("S", "ON")), _yaml(spec.arm_config("C", "ON"))
    assert _diff(s, c) == spec.SIGHT_CONFIG_DELTA
    assert _diff(sh, ch) == spec.SIGHT_CONFIG_DELTA
    assert spec.SIGHT_CONFIG_DELTA == {
        ("network", "input_size"): 67,
        ("network", "use_sight"): True,
    }


@pytest.mark.parametrize("arm", ["S", "C"])
@pytest.mark.parametrize("value", ["OFF", "ON"])
def test_arm_configs_load_and_carry_the_contract(arm, value):
    from src.core.config_loader import load_config

    load_config(str(spec.arm_config(arm, value)))  # validates (use_sight needs input 67)
    assert train_driver.arm_config_problems(arm, value) == []
    other = "ON" if value == "OFF" else "OFF"
    assert _yaml(spec.arm_config(arm, value))["apex"]["gamma"] == spec.gamma(value)
    assert _yaml(spec.arm_config(arm, value))["apex"]["gamma"] != spec.gamma(other)


def test_loaded_config_drives_width_gamma_and_target_period():
    from src.core.config_loader import load_and_initialize_config
    from src.core.game_config import GameConfig

    load_and_initialize_config(str(spec.arm_config("S", "ON")))
    assert GameConfig.INPUT_SIZE == 67 and GameConfig.USE_SIGHT is True
    assert GameConfig.APEX_GAMMA == 0.995 and GameConfig.APEX_TARGET_UPDATE_FREQ == 1000
    load_and_initialize_config(str(spec.arm_config("C", "OFF")))
    assert GameConfig.INPUT_SIZE == 61 and GameConfig.USE_SIGHT is False
    assert GameConfig.APEX_GAMMA == 0.99 and GameConfig.APEX_TARGET_UPDATE_FREQ == 2500


# ----------------------------------------------------------------- horizon switch
def _summary(status: str = "GO_H", **override: Any) -> Dict[str, Any]:
    pinned = spec.FRP_V5H_DECISION_RULE_SHA256
    doc = {
        "schema": "frp-v5h-20261008/screen/v1",
        "smoke": False,
        "decision_rule_sha256": pinned,
        "decision_rule_sha256_readme": pinned,
        "rules": {"decision_rule_sha256": pinned},
        "decision": {"status": status},
        "plan_digest": "d",
        "created_utc": "2026-10-12T00:00:00+00:00",
    }
    doc.update(override)
    return doc


@pytest.fixture
def no_git(monkeypatch):
    monkeypatch.setattr(common, "git_state", lambda: {"commit": "test", "dirty_paths": ""})


def _write_summary(tmp_path: Path, doc: Dict[str, Any], name: str = "summary.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(doc))
    return path


@pytest.mark.parametrize(
    "status, value",
    [
        ("GO_H", "ON"),
        ("GO_H_RECIPE", "ON"),
        ("KILL_H", "OFF"),
        ("PARTIAL", "OFF"),
        ("INCOMPLETE", "OFF"),
        ("INVALID_ANALYSIS", "OFF"),
    ],
)
def test_switch_resolves_from_the_v5h_status(tmp_path, no_git, status, value):
    path = _write_summary(tmp_path, _summary(status))
    root = tmp_path / "switch"
    written = switch.write_switch(path, root=root, v5h_root=tmp_path)
    doc = switch.load_switch(root)
    assert doc["value"] == value and doc["summary"]["status"] == status
    assert doc["summary"]["sha256"] == common.sha256_file(path)
    assert doc["sha256"] == common.sha256_file(written) == switch.switch_sha256(root)
    with pytest.raises(switch.SwitchError, match="create-only"):
        switch.write_switch(path, root=root, v5h_root=tmp_path)


@pytest.mark.parametrize(
    "override",
    [
        {"smoke": True},
        {"schema": "frp-v5x-20261008/screen/v1"},
        {"decision_rule_sha256": "0" * 64},
        {"decision_rule_sha256_readme": None},
        {"rules": {}},
        {"decision": {"status": "SMOKE_NO_DECISION"}},
        {"decision": {"status": "GO_S"}},
    ],
)
def test_switch_fails_closed_on_a_bad_summary(tmp_path, no_git, override):
    path = _write_summary(tmp_path, _summary("GO_H", **override))
    with pytest.raises(switch.SwitchError):
        switch.write_switch(path, root=tmp_path / "switch", v5h_root=tmp_path)
    assert not (tmp_path / "switch" / spec.SWITCH_NAME).exists()


def test_switch_missing_summary_and_absent_at_launch(tmp_path, no_git):
    with pytest.raises(switch.SwitchError, match="does not exist"):
        switch.write_switch(tmp_path / "nope.json", root=tmp_path / "s1", v5h_root=tmp_path)
    with pytest.raises(switch.SwitchError, match="exactly one"):
        switch.build_record(None, absent_at_launch=False, v5h_root=tmp_path)
    with pytest.raises(switch.SwitchError):
        switch.load_switch(tmp_path / "s2")  # no record: fail closed
    switch.write_switch(absent_at_launch=True, root=tmp_path / "s2", v5h_root=tmp_path / "v5h")
    doc = switch.load_switch(tmp_path / "s2")
    assert doc["value"] == "OFF" and doc["reason"] == "no FRP-v5-H decision at launch"
    assert doc["summary"] is None
    assert switch.main(["resolve", "--absent-at-launch", "--root", str(tmp_path / "s2")]) != 0


def test_switch_is_fail_closed_against_owner_choice(tmp_path, no_git):
    """Review S1: absent-at-launch needs no decision; --summary must be the only one."""
    v5h = tmp_path / "v5h"
    (v5h / "phaseR" / "merged").mkdir(parents=True)
    (v5h / "phaseR" / "partial").mkdir(parents=True)
    go = _write_summary(v5h / "phaseR" / "merged", _summary("GO_H"))
    with pytest.raises(switch.SwitchError, match="absent-at-launch refused"):
        switch.write_switch(absent_at_launch=True, root=tmp_path / "a", v5h_root=v5h)
    outside = _write_summary(tmp_path, _summary("KILL_H"))
    with pytest.raises(switch.SwitchError, match="not under"):
        switch.write_switch(outside, root=tmp_path / "b", v5h_root=v5h)
    partial = _write_summary(v5h / "phaseR" / "partial", _summary("INCOMPLETE"))
    with pytest.raises(switch.SwitchError, match="only valid"):
        switch.write_switch(partial, root=tmp_path / "c", v5h_root=v5h)
    partial.unlink()
    switch.write_switch(go, root=tmp_path / "d", v5h_root=v5h)
    doc = switch.load_switch(tmp_path / "d")
    assert doc["value"] == "ON"
    assert [c["status"] for c in doc["candidates_at_resolution"]] == ["GO_H"]
    # A smoke summary is not a candidate.
    smoke = v5h / "smoke"
    smoke.mkdir()
    _write_summary(smoke, _summary("KILL_H", smoke=True))
    assert [c["status"] for c in switch.decision_candidates(v5h)] == ["GO_H"]


def test_load_switch_detects_a_changed_summary(tmp_path, no_git):
    path = _write_summary(tmp_path, _summary("GO_H_RECIPE"))
    root = tmp_path / "switch"
    switch.write_switch(path, root=root, v5h_root=tmp_path)
    assert switch.load_switch(root)["value"] == "ON"
    path.write_text(json.dumps(_summary("KILL_H")))
    with pytest.raises(switch.SwitchError, match="changed"):
        switch.load_switch(root)
    path.unlink()
    with pytest.raises(switch.SwitchError, match="missing"):
        switch.load_switch(root)


def test_switch_reads_the_real_v5h_merge_schema():
    """The fields switch.py validates are the ones FRP-v5-H's merge writes."""
    import inspect

    from research.frp_v5h_20261008 import evaluate as v5heval

    source = inspect.getsource(v5heval.merge)
    for field in (
        '"schema": SCHEMA',
        '"smoke": smoke',
        '"decision_rule_sha256": spec.DECISION_RULE_SHA256',
        '"decision_rule_sha256_readme": spec.decision_rule_sha256()',
        '"rules": spec.summary_rules()',
        'summary["decision"] = decision',
    ):
        assert field in source
    assert v5heval.SCHEMA == switch.V5H_SUMMARY_SCHEMA
    from research.frp_v5h_20261008 import spec as v5hspec

    assert v5hspec.DECISION_RULE_SHA256 == spec.FRP_V5H_DECISION_RULE_SHA256


# ----------------------------------------------------------------- step 0
def _synthetic_checkpoint(seed: int = 7, gamma: float = 0.99, hidden: int = 512) -> dict:
    from src.model.apex_network import ApexNetwork

    torch.manual_seed(seed)
    net, target = ApexNetwork(61, hidden, 6), ApexNetwork(61, hidden, 6)
    return {
        "dqn_state_dict": net.state_dict(),
        "target_dqn_state_dict": target.state_dict(),
        "optimizer_state_dict": {"state": {}},
        "input_size": 61,
        "hidden_size": hidden,
        "output_size": 6,
        "gamma": gamma,
        "n_step": 3,
        "apex_config": {"input_size": 61, "gamma": gamma, "reward_contract": {"x": 1}},
        "config": {"input_size": 61},
        "reward_contract": {"death": -12.0},
    }


def _probe(rows: int = 192):
    return step0.random_probe(rows)


def _e0_like(rows: int = 160, seed: int = 3):
    gen = np.random.default_rng(seed)
    return (
        gen.uniform(-1, 1, (rows, 61)).astype(np.float32),
        gen.uniform(0, 2, (rows, 6)).astype(np.float32),
    )


def test_step0_widening_is_exact_on_a_synthetic_checkpoint():
    source = _synthetic_checkpoint()
    widened, summary = step0.widen(source)
    assert summary["padded_tensors"] == 2 and "optimizer_state_dict" in source  # copy, not in place
    checks = step0.verify_widening(source, widened, "OFF", e0=_e0_like(), probe=_probe())
    assert checks["tensors_checked"] == 2 * len(source["dqn_state_dict"])
    q = checks["q"]
    assert q["e0_recorded_states"]["exact"] and q["random_probe"]["exact"]
    assert q["random_probe"]["batched_q_mismatches"] == 0 and q["random_probe"]["rows"] == 192
    assert set(checks["contract"]["input_size_locations"].values()) == {67}
    assert widened["reward_contract"] == source["reward_contract"]
    assert step0.contract_problems(widened, "S", "OFF") == []
    assert step0.contract_problems(widened, "S", "ON")  # gamma 0.99 is not the ON contract


def test_step0_widening_under_switch_on_needs_gamma_0995():
    source = _synthetic_checkpoint(gamma=0.995)
    widened, _ = step0.widen(source)
    step0.verify_widening(source, widened, "ON", probe=_probe(64))
    with pytest.raises(step0.Step0Error, match="source contract"):
        step0.verify_widening(source, widened, "OFF", probe=_probe(64))


def test_step0_verification_rejects_a_nonzero_sight_column_or_a_perturbed_tensor():
    source = _synthetic_checkpoint()
    widened, _ = step0.widen(source)
    bad = copy.deepcopy(widened)
    bad["dqn_state_dict"]["feature_layer.0.weight"][3, 64] = 1e-7
    with pytest.raises(step0.Step0Error, match="sight columns"):
        step0.verify_tensors(source, bad)
    # The Q check alone also catches it on states with a non-zero sight column.
    old, new = step0.networks(source["dqn_state_dict"], bad["dqn_state_dict"])
    assert not step0.compare_q(old, new, *_probe(64))["exact"]
    bad = copy.deepcopy(widened)
    bad["target_dqn_state_dict"]["value_stream.2.bias"] += 1e-6
    with pytest.raises(step0.Step0Error, match="differs from the source"):
        step0.verify_tensors(source, bad)
    bad = copy.deepcopy(widened)
    bad["dqn_state_dict"]["feature_layer.0.weight"][0, 5] += 1e-6
    with pytest.raises(step0.Step0Error, match="columns 0-60"):
        step0.verify_tensors(source, bad)
    bad = copy.deepcopy(widened)
    bad["config"]["input_size"] = 61
    with pytest.raises(step0.Step0Error, match="input_size locations"):
        step0.verify_widened_contract(bad, "OFF")


def test_step0_write_and_loaders_on_a_synthetic_source(tmp_path, monkeypatch, no_git):
    from src.scripts.apex_train import load_validated_apex_resume_checkpoint

    source = _synthetic_checkpoint(seed=11)
    src_path = tmp_path / "c_step0.pth"
    torch.save(source, src_path)
    monkeypatch.setattr(step0, "verify_c_source", lambda path, value: common.sha256_file(path))
    monkeypatch.setattr(step0, "load_e0_states", lambda d: (*_e0_like(96), ["fake.npz"]))
    doc = {"value": "OFF", "sha256": "f" * 64, "path": "/switch.json"}
    out = tmp_path / "step0"
    assert step0.write_step0(src_path, out, doc) == 0
    manifest = common.read_json(out / "manifest.json")
    path = Path(manifest["checkpoint"]["path"])
    assert path.name == spec.S_STEP0_NAMES["OFF"]
    assert (
        manifest["switch"]["sha256"] == "f" * 64 and manifest["e0_samples"]["rows_compared"] == 96
    )
    loaders = manifest["verification"]["loaders"]
    assert loaders["eval_loader_input_size"] == loaders["inference_agent_input_size"] == 67
    assert loaders["eval_loader_q_equal"] and loaders["inference_agent_q_equal"]
    assert manifest["stale_metadata_not_read"]["note"].startswith("copied from C's step 0")
    assert manifest["torch"]["threads"] == 1
    ok = load_validated_apex_resume_checkpoint(
        str(path), dict(spec.contract("S", "OFF")), map_location="cpu"
    )
    assert ok is not None and int(ok["input_size"]) == 67
    blob = torch.load(path, map_location="cpu", weights_only=False)
    assert train_driver.sight_weight_norm(blob["dqn_state_dict"]) == 0.0
    with pytest.raises(FileExistsError):
        step0.write_step0(src_path, out, doc)


@pytest.fixture(scope="module")
def frp3_blob():
    if not FRP3.is_file() or common.sha256_file(FRP3) != spec.FRP3_SHA256:
        pytest.skip("frp3-s12 checkpoint not available")
    return torch.load(FRP3, map_location="cpu", weights_only=False)


def test_real_frp3_widening_dry_verification(frp3_blob):
    """No write: the real frp3-s12 widens exactly (on a slice of E0's recorded states when the
    E0 artifacts are present, and a probe slice)."""
    e0_rows = None
    if E0_BATCHES.is_dir() and any(E0_BATCHES.glob("batch-*.npz")):
        x61, sight, files = step0.load_e0_states(limit=1200)
        assert x61.shape == (1200, 61) and sight.shape == (1200, 6) and files
        assert float(np.abs(sight).sum()) > 0  # real recorded sight inputs, not zeros
        e0_rows = (x61, sight)
    widened, _ = step0.widen(frp3_blob)
    checks = step0.verify_widening(frp3_blob, widened, "OFF", e0=e0_rows, probe=_probe(256))
    assert checks["q"]["random_probe"]["exact"]
    if e0_rows is not None:
        assert checks["q"]["e0_recorded_states"]["exact"]
        assert checks["q"]["e0_recorded_states"]["rows"] == 1200
    assert step0.verify_c_source(FRP3, "OFF") == spec.FRP3_SHA256
    with pytest.raises(step0.Step0Error):
        step0.verify_c_source(FRP3, "ON")  # frp3 is not C's ON step 0


def test_c_step0_per_switch(frp3_blob):
    doc = {"value": "OFF", "sha256": "s", "path": "/x"}
    row = step0.load_step0("C", doc)
    assert row["checkpoint"]["sha256"] == spec.FRP3_SHA256 and row["switch"] == "OFF"
    assert row["provenance"]["file_read"] == {"path": str(FRP3), "sha256": spec.FRP3_SHA256}
    assert row["provenance"]["derived_from"] == "frp3-s12"
    h5 = spec.step0_path("C", "ON")
    if h5.is_file():
        on = step0.load_step0("C", {**doc, "value": "ON"})
        assert on["checkpoint"]["sha256"] == spec.V5H_H5_STEP0_SHA256
        assert on["contract"]["gamma"] == 0.995 and on["contract"]["input_size"] == 61
        # Owner requirement: the provenance names the file actually read, not only frp3-s12.
        assert on["provenance"]["file_read"] == {
            "path": str(h5),
            "sha256": spec.V5H_H5_STEP0_SHA256,
        }
        assert on["provenance"]["derived_from"].startswith("FRP-v5-H H5 step 0")
    assert spec.step0_path("S", "OFF") == spec.STEP0_DIR / "frp3_s12_sight67.pth"
    assert spec.step0_path("C", "OFF") == FRP3
    with pytest.raises(ValueError):
        spec.step0_path("H5", "OFF")


# ----------------------------------------------------------------- runtime contract
def _contract_summary(arm: str, value: str, actors: int = 5, **override: Any) -> Dict[str, Any]:
    width = spec.INPUT_SIZES[arm]
    summary = {
        "learner_contract": {
            "gamma": spec.gamma(value),
            "n_step": 3,
            "target_update_freq": spec.target_period(value),
            "q_value_clip": 100.0,
            "input_size": width,
            "replay_state_size": width,
        },
        "gate_world": {
            "per_actor": [
                {
                    "actor_id": i,
                    "actor_contract": {"gamma": spec.gamma(value), "n_step": 3},
                    "actor_input_size": width,
                }
                for i in range(actors)
            ]
        },
        "td_target_clamp": {"targets": 100, "clamped": 0, "fraction": 0.0},
    }
    summary.update(override)
    return summary


def test_runtime_contract_problems():
    check = train_driver.runtime_contract_problems
    for arm in spec.ARMS:
        for value in spec.SWITCH_VALUES:
            assert check(arm, value, _contract_summary(arm, value)) == []
    assert check("S", "OFF", _contract_summary("C", "OFF"))  # 61-D learner for S
    assert check("C", "ON", _contract_summary("C", "OFF"))  # gamma / target of the other switch
    bad = _contract_summary("S", "ON")
    bad["gate_world"]["per_actor"][3]["actor_input_size"] = 61
    assert any("actor 3 input_size" in p for p in check("S", "ON", bad))
    bad = _contract_summary("S", "ON")
    bad["learner_contract"]["replay_state_size"] = 61
    assert any("replay_state_size" in p for p in check("S", "ON", bad))
    assert check("C", "OFF", _contract_summary("C", "OFF", td_target_clamp={}))
    assert fidelity.f7_problems("S", "OFF", _contract_summary("S", "OFF", actors=1)) == []
    assert any(
        "expected 0..0" in p
        for p in fidelity.f7_problems("S", "OFF", _contract_summary("S", "OFF"))
    )


def test_run_summary_records_the_widths():
    from src.scripts.apex_train import summarize_gate_world_actor_stats
    from src.training.gate_world import merge_gate_stats

    empty = merge_gate_stats([])
    rows = [
        {
            "actor_id": 0,
            "epsilon": 0.1,
            "gamma": 0.99,
            "n_step": 3,
            "input_size": 67,
            "gate_world": dict(empty),
        },
    ]
    out = summarize_gate_world_actor_stats(rows)
    assert out["per_actor"][0]["actor_input_size"] == 67
    assert out["per_actor"][0]["actor_contract"] == {"gamma": 0.99, "n_step": 3}
    import inspect

    from src.scripts import apex_train
    from src.training import apex_actor

    source = inspect.getsource(apex_train)  # train_apex itself is patched by the fixture
    assert '"input_size": int(learner.config.input_size)' in source
    assert '"replay_state_size": int(input_size)' in source
    assert '"input_size": int(getattr(self.local_network, "input_size", 0) or 0)' in (
        inspect.getsource(apex_actor.ApexActor)
    )


def test_u0_and_mark_width_checks(tmp_path):
    source = _synthetic_checkpoint(seed=5, hidden=32)
    source["hidden_size"] = 32
    widened, _ = step0.widen(source)
    step0_path = tmp_path / "s0.pth"
    torch.save(widened, step0_path)
    mark = copy.deepcopy(widened)
    mark["target_dqn_state_dict"] = copy.deepcopy(mark["dqn_state_dict"])  # target = online
    mark["step_count"] = 0
    u0 = tmp_path / "u0.pth"
    torch.save(mark, u0)
    contract = dict(spec.contract("S", "OFF"))
    # hidden 32 in this synthetic: only the contract's hidden size differs
    problems = train_driver.verify_u0(u0, step0_path, "S", "OFF")["problems"]
    assert problems == ["contract hidden_size=32"]
    assert train_driver.mark_width_problems(u0, "S")["problems"] == []
    assert train_driver.mark_width_problems(u0, "C")["problems"]
    assert train_driver.mark_width_problems(u0, "S")["sight_weight_norm_online"] == 0.0
    assert contract["input_size"] == 67


# ----------------------------------------------------------------- training commands
def test_apex_train_command_per_arm_and_switch(tmp_path):
    cmd = train_driver.apex_train_command(41, tmp_path, Path("/s0.pth"), arm="S", switch="OFF")
    assert cmd[cmd.index("--config") + 1] == str(spec.CONFIG_DIR / "arm_S.yaml")
    assert cmd[cmd.index("--seed") + 1] == "2026100941"
    assert cmd[cmd.index("--num-actors") + 1] == "5"
    assert cmd[cmd.index("--max-learner-updates") + 1] == "60000"
    assert cmd[cmd.index("--save-at-updates") + 1] == "0,30000,60000"
    cmd = train_driver.apex_train_command(41, tmp_path, Path("/s0.pth"), arm="C", switch="ON")
    assert cmd[cmd.index("--config") + 1] == str(spec.CONFIG_DIR / "arm_CH.yaml")
    assert cmd[cmd.index("--seed") + 1] == "2026100991"
    cmd = train_driver.apex_train_command(41, tmp_path, Path("/s0.pth"), arm="S", switch="ON")
    assert cmd[cmd.index("--config") + 1] == str(spec.CONFIG_DIR / "arm_SH.yaml")


def test_gate_world_spec_is_shared_by_the_arms_of_a_seed():
    excl = {"path": "/x.json", "sha256": "0" * 64}
    s = train_driver.gate_world_spec(43, excl, arm="S")
    c = train_driver.gate_world_spec(43, excl, arm="C")
    assert s == c and s["seed_purpose"] == "seed43/actor{actor_id}"
    assert s["seed_domain"] == spec.TRAIN_DOMAIN and s["horizon"] == 10000


def test_preflight_rejects_unknown_seed_and_arm(tmp_path):
    with pytest.raises(ValueError):
        train_driver.preflight(30, tmp_path / "x", arm="S")
    with pytest.raises(ValueError):
        train_driver.preflight(40, tmp_path / "x", arm="H5")


# ----------------------------------------------------------------- fidelity bookkeeping
def _snapshot(switch_sha: str = "w") -> Dict[str, Any]:
    rows = {}
    for check in fidelity.CHECKS:
        rows[check] = {
            "status": "ok",
            "intent": {
                "commit": "c",
                "ratification": {"sha256": "r"},
                "step0_sha256": "s0",
                "step0_s_sha256": "s67",
                "horizon_switch_sha256": switch_sha,
                "training_exclusions_sha256": "e",
                "exploration_filter": "route",
                "roster_mode": spec.ROSTER_MODE,
            },
        }
    return {"arm": "S", "checks": rows}


def test_fidelity_checks_and_bindings():
    assert fidelity.checks_for("S") == fidelity.checks_for("C") == fidelity.CHECKS
    assert {"f1s", "f2", "f3", "f3s", "f4", "f4s", "f7", "f8", "hazard"} <= set(fidelity.CHECKS)
    assert sorted(fidelity.RUN_ALL_ORDER) == sorted(fidelity.CHECKS)
    assert fidelity.RUN_ALL_ORDER.index("f8") > max(
        fidelity.RUN_ALL_ORDER.index(c) for c in fidelity.F8_SOURCES
    )
    rat = {
        "commit": "c",
        "sha256": "r",
        "exploration_filter": "route",
        "horizon_switch": {"sha256": "w"},
    }
    c0 = {"checkpoint": {"sha256": "s0"}}
    s0 = {"checkpoint": {"sha256": "s67"}}
    report = {"training_exclusions": {"sha256": "e"}}
    doc = {"sha256": "w", "value": "OFF"}
    problems = fidelity.fidelity_problems(_snapshot(), c0, report, rat, "S", s0, doc)
    assert problems == []
    other = {"checkpoint": {"sha256": "zz"}}
    problems = fidelity.fidelity_problems(_snapshot(), c0, report, rat, "S", other, doc)
    assert sorted(p.split(":")[0] for p in problems) == sorted(fidelity.S_CHECKS)
    problems = fidelity.fidelity_problems(_snapshot("x"), c0, report, rat, "S", s0, doc)
    assert sorted(p.split(":")[0] for p in problems) == sorted(fidelity.CHECKS)
    problems = fidelity.fidelity_problems(
        _snapshot(), c0, report, rat, "S", s0, {"sha256": "new", "value": "ON"}
    )
    assert "the horizon switch record is not the ratified one" in problems


def test_f8_verdict_from_f1s_and_f4s():
    f1s = {
        "f8_definition": {"decisions": 500, "mismatches": 0},
        "f8_carried_vs_decision_time": {"share": 0.01},
    }
    f4s = {"sight_column_mismatches": [0] * 6, "states_compared": 1400}
    assert fidelity.f8_verdict(f1s, f4s)["pass"]
    assert not fidelity.f8_verdict(None, f4s)["pass"]
    assert not fidelity.f8_verdict(f1s, {**f4s, "sight_column_mismatches": [0, 0, 1, 0, 0, 0]})[
        "pass"
    ]
    assert not fidelity.f8_verdict(
        {**f1s, "f8_definition": {"decisions": 9, "mismatches": 1}}, f4s
    )["pass"]
    assert not fidelity.f8_verdict(f1s, {**f4s, "states_compared": 0})["pass"]


def test_compare_states_counts_mismatches_per_column():
    gen = np.random.default_rng(1)
    live = {f: gen.uniform(0, 1, 67).astype(np.float32) for f in range(1, 21)}
    simd = {f: v.copy() for f, v in live.items()}
    row = fidelity.compare_states(live, simd, 67)
    assert row["identical"] and row["compared"] == 20 and sum(row["mismatches_by_column"]) == 0
    simd[5][63] = np.nextafter(simd[5][63], np.float32(2))
    simd[9][3] += 1.0
    del simd[20]
    row = fidelity.compare_states(live, simd, 67)
    assert not row["identical"] and row["rows_differ"] == 2
    assert row["mismatches_by_column"][63] == 1 and row["mismatches_by_column"][3] == 1
    assert row["sight_column_mismatches"] == [0, 0, 1, 0, 0, 0]
    assert row["missing_in_simd_count"] == 1


def test_recording_client_reports_row_widths():
    client = fidelity.RecordingClient()
    client.add_batch(
        states=np.zeros((2, 67), np.float32),
        actions=np.zeros(2, np.int64),
        rewards=np.ones(2),
        next_states=np.ones((2, 67), np.float32),
        dones=np.zeros(2, bool),
        bootstrap_steps=np.ones(2, np.int64),
    )
    assert [r["state_width"] for r in client.rows] == [67, 67]
    assert fidelity.row_width_problems(client.rows, 67) == []
    assert fidelity.row_width_problems(client.rows, 61)


# ----------------------------------------------------------------- gate-world per-snake layout
TINY_YAML = """\
network:
  input_size: 61
  output_size: 6
  use_free_space: true
game:
  mechanics_version: 2
  width: 300
  height: 200
  num_snakes: 4
  initial_food: 40
  max_food: 40
  max_frames: 5000
  frame_rate: 1
  max_length: 150
pqn:
  max_capacity: 400
"""


def test_a_67d_hero_gets_67d_states_and_61d_opponents_keep_61(tmp_path, setup_config):
    """A gate-world-style episode: the hero is driven by a 67-D ApexPolicy (as the training
    actor builds it under arm S's config), every opponent by a 61-D one; a few live frames."""
    from src.core.config_loader import load_and_initialize_config
    from src.core.game_config import get_config, initialize_config
    from src.game.game_state_factory import (
        configure_eval_game_state,
        create_training_game_state,
    )
    from src.training.apex_policy import ApexPolicy

    cfg = tmp_path / "tiny.yaml"
    cfg.write_text(TINY_YAML)
    load_and_initialize_config(str(cfg))
    base = get_config()
    initialize_config(replace(base, network=replace(base.network, use_sight=True, input_size=67)))
    random.seed(3)
    torch.manual_seed(3)
    gs = create_training_game_state(eval_mode=False)
    hero = gs.snakes[0]
    hero.policy = hero.ai = ApexPolicy(67, 32, 6, training=False)
    for snake in gs.snakes[1:]:
        snake.policy = snake.ai = ApexPolicy(61, 32, 6, training=False)
    configure_eval_game_state(gs)
    widths: Dict[int, set] = {}
    log: Dict[int, Any] = {}
    try:
        with fidelity.live_hero_states(hero.policy, log):
            for _ in range(6):
                gs.update(train_mode=False, learn=False, allow_respawn=True)
                for snake in gs.snakes:
                    if snake.is_alive:
                        state = snake.get_state(gs.snakes, gs.food, update_enemy_memory=False)
                        widths.setdefault(snake.id, set()).add(int(state.shape[0]))
    finally:
        random.seed()
    assert widths[hero.id] == {67}
    assert all(w == {61} for sid, w in widths.items() if sid != hero.id) and len(widths) > 1
    assert log and {v.shape for v in log.values()} == {(67,)}
    from src.game.sight_features import sight_features_for_snake

    if hero.is_alive:
        state = hero.get_state(gs.snakes, gs.food, update_enemy_memory=False).numpy()
        expected = np.asarray(sight_features_for_snake(hero, gs.snakes, gs.food)).astype(np.float32)
        assert np.array_equal(state[61:].view(np.uint32), expected.view(np.uint32))


# ----------------------------------------------------------------- namespaces
def test_eval_banks_are_fresh_and_disjoint_from_v4_and_v5h():
    from research.apex_safety_20260926 import dev_screen
    from research.frp_v4_20261007 import namespaces as v4ns
    from research.frp_v5h_20261008 import namespaces as v5hns
    from research.frp_v5s_20261009 import namespaces as v5sns

    mine = namespaces.eval_banks()
    assert set(mine) == {f"eval/seed{s}" for s in spec.SEEDS} | {"fidelity/f1", "fidelity/f4"}
    ours = {s for v in mine.values() for s in v}
    assert len(ours) == sum(len(v) for v in mine.values())
    for other in (v4ns.eval_banks(), v5hns.eval_banks(), v5sns.eval_banks()):
        assert not ours & {s for v in other.values() for s in v}
    for seed in spec.SEEDS:
        skip = spec.EVAL_BANK_SKIPPED_INDICES.get(seed, ())
        raw = dev_screen.screen_seeds(32 + len(skip), spec.EVAL_DOMAIN, f"seed{seed}")
        assert namespaces.eval_bank(seed) == [v for i, v in enumerate(raw) if i not in skip]
    assert (
        namespaces.eval_bank(43)[-1] == dev_screen.screen_seeds(33, spec.EVAL_DOMAIN, "seed43")[32]
    )
    assert 2257643422 not in namespaces.eval_bank(43)


def test_stream_purposes_cover_both_arms_and_the_sight_checks():
    purposes = namespaces.stream_purposes()
    train = [p for d, p in purposes if d == spec.TRAIN_DOMAIN]
    assert len(train) == len(spec.SEEDS) * spec.NUM_ACTORS
    fid = {p for d, p in purposes if d == spec.FIDELITY_DOMAIN}
    assert {"f3", "f3s", "f4s-unused", "f7/S/actor0", "f7/C/actor0"} <= fid


def test_frp_v5h_exclusions_cover_banks_streams_domains_and_files(tmp_path):
    from research.frp_v5h_20261008 import spec as v5hspec

    dirs = (tmp_path / "namespaces", tmp_path / "namespaces-r2")
    out = namespaces.frp_v5h_exclusions(dirs)  # no files here: analytic only
    assert [r["present"] for r in out["exclusion_files"]] == [False, False]
    names = set(out["sets"])
    assert "frp-v5h bank eval/seed35" in names and "frp-v5h raw bank eval/seed35" in names
    assert 290125039 in out["sets"]["frp-v5h raw bank eval/seed35"]  # A2's skipped index
    assert any(n.startswith("frp-v5h stream apex-frp-v5h-train-v1/seed30/actor0") for n in names)
    assert {"frp-v5h smoke R/seed30", "frp-v5h smoke R/seed31"} <= names
    for domain in spec.FRP_V5H_DOMAINS:
        assert any(n.startswith(f"frp-v5h domain {domain}/") for n in names)
    dirs[1].mkdir()
    (dirs[1] / v5hspec.EXCLUSIONS_NAME).write_text("[1, 2]")
    common.write_new_json(
        dirs[1] / v5hspec.NAMESPACE_REPORT_NAME, {"training_exclusions": {"sha256": "0" * 64}}
    )
    with pytest.raises(ValueError):
        namespaces.frp_v5h_exclusions(dirs)
    real = [d for d in spec.FRP_V5H_NAMESPACE_DIRS if (d / v5hspec.EXCLUSIONS_NAME).is_file()]
    if real:
        out = namespaces.frp_v5h_exclusions(spec.FRP_V5H_NAMESPACE_DIRS)
        assert sum(r["present"] for r in out["exclusion_files"]) == len(real)


def test_prior_exclusions_include_v5h_and_e0_domains_by_name():
    import inspect

    source = inspect.getsource(namespaces.prior_exclusions)
    assert "frp_v5h_exclusions()" in source and "spec.FRP_V5H_DOMAINS" in source
    assert "spec.E0_DOMAINS" in source and "frp_v4_exclusions()" in source
    assert "apex-train-smarter-e0-v1" in spec.E0_DOMAINS
    assert spec.FRP_V5H_NAMESPACE_DIRS[1].name == "namespaces-r2"


# ----------------------------------------------------------------- analysis: rule and validity
def test_welch_contrast_matches_hand_values():
    from src.scripts.eval_stats import student_t_isf

    a, b = [30.0, 10.0, 20.0, 40.0], [5.0, 15.0, 0.0, 10.0]
    row = analysis.welch_contrast(a, b)
    va, vb = np.var(a, ddof=1) / 4, np.var(b, ddof=1) / 4
    df = (va + vb) ** 2 / (va**2 / 3 + vb**2 / 3)
    t = student_t_isf(0.10, df)
    assert row["point"] == pytest.approx(17.5)
    assert row["ub90"] == pytest.approx(17.5 + t * math.sqrt(va + vb))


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


def _decide(s5=None, s10=None, c5=None, c10=None, prefix=True, guard=None, cap=600):
    return analysis.phase_r_decision(
        s5 or _cell(effects=_spread(30.0)),
        s10 or _cell(mu=40.0, effects=_spread(40.0)),
        prefix,
        guard or _guard(),
        c5 or _cell(effects=_spread(10.0)),
        c10 or _cell(effects=_spread(10.0)),
        cap,
    )


def test_decision_go_s():
    go = _decide(
        s5=_cell(mu=80.0, lb=60.0, ub=100.0, effects=_spread(80.0)),
        s10=_cell(mu=90.0, effects=_spread(90.0)),
    )
    assert go["status"] == "GO_S" and not go["failed_clauses"]
    assert go["contrasts"]["h5000"]["point"] == pytest.approx(70.0)
    assert go["decision_rule_sha256"] == spec.DECISION_RULE_SHA256
    assert go["scope"] == spec.KILL_SCOPE and "serving obs check" in go["default_action"]


def test_decision_go_s_recipe():
    recipe = _decide(
        s5=_cell(mu=15.0, lb=2.0, ub=28.0, effects=_spread(15.0)),
        s10=_cell(mu=35.0, effects=_spread(35.0)),
    )
    assert recipe["status"] == "GO_S_RECIPE" and "c1_pooled_h5000" in recipe["failed_clauses"]
    assert recipe["go_s_recipe"]["pass"] and "sight inputs" in recipe["default_action"]
    no_controls = _decide(
        s5=_cell(mu=15.0, lb=2.0, ub=28.0, effects=_spread(15.0)),
        s10=_cell(mu=35.0, effects=_spread(35.0)),
        prefix=False,
    )
    assert no_controls["status"] != "GO_S_RECIPE"


def test_decision_kill_s_and_partial():
    kill = _decide(
        s5=_cell(mu=5.0, lb=-5.0, ub=15.0, effects=_spread(5.0, 2.0)),
        s10=_cell(mu=5.0, effects=_spread(5.0, 2.0)),
        c5=_cell(effects=_spread(5.0, 2.0)),
        c10=_cell(effects=_spread(5.0, 2.0)),
    )
    assert kill["status"] == "KILL_S"
    assert kill["kill_s"]["h5000_ub90"] < 25 and kill["kill_s"]["mi10_ub90"] < 40
    assert "E0's six inputs" in kill["default_action"]
    partial = _decide(
        s5=_cell(mu=12.0, lb=-5.0, ub=30.0, effects=_spread(12.0, 40.0)),
        s10=_cell(mu=12.0, effects=_spread(12.0, 60.0)),
        c5=_cell(effects=_spread(5.0, 40.0)),
        c10=_cell(effects=_spread(5.0, 60.0)),
    )
    assert partial["status"] == "PARTIAL" and partial["failed_clauses"]


def test_decision_boundaries_and_invalid_inputs():
    effects = [5.0] * 6 + [-1.0, -2.0]
    assert _decide(s5=_cell(effects=effects))["clauses"]["c4_positive_seeds"]["pass"]
    effects = [5.0] * 5 + [-1.0, -2.0, -3.0]
    assert not _decide(s5=_cell(effects=effects))["clauses"]["c4_positive_seeds"]["pass"]
    assert not _decide(guard=_guard(effect=0.0))["clauses"]["c6_champion_guard"]["pass"]
    bad = _cell()
    bad["pooled"] = {"available": False}
    assert _decide(s5=bad)["status"] == "INVALID_ANALYSIS"
    assert _decide(cap=900)["status"] == "INVALID_ANALYSIS"
    short = _cell()
    short["per_seed"] = short["per_seed"][:5]
    assert _decide(c5=short)["status"] == "INVALID_ANALYSIS"


def test_validity_problems():
    ok = analysis.validity_problems("PASS", [], "w", {"shard 0": "w", "training run S/seed40": "w"})
    assert ok == []
    assert analysis.validity_problems("NOT_PASSED", [], "w", {"shard 0": "w"})
    assert analysis.validity_problems("PASS", ["f2: ran at commit 'x'"], "w", {})
    bad = analysis.validity_problems(
        "PASS", [], "w", {"shard 0": "w", "training run C/seed41": "v"}
    )
    assert bad == ["training run C/seed41: horizon switch record 'v' is not the ratified one"]
    assert analysis.validity_problems("PASS", [], None, {})


def test_early_self_deaths_and_sight_weight_norms():
    def entry(hero, world, death):
        return {
            "hero": hero,
            "seed": 40,
            "mix": "frozen",
            "world_seed": world,
            "frame_stats": {"death": death},
        }

    entries = [
        entry("S@60000", 1, {"frame": 1200, "mass": 450, "cause": "self"}),
        entry("S@60000", 2, {"frame": 6000, "mass": 500, "cause": "self"}),
        entry("S@60000", 3, {"frame": 100, "mass": 120, "cause": "self"}),
        entry("incumbent", 1, {"frame": 900, "mass": 700, "cause": "self"}),
        entry("incumbent", 2, {"frame": 900, "mass": 700, "cause": "wall"}),
        entry("incumbent", 3, None),
    ]
    index = analysis.index_entries(entries)
    row = analysis.early_self_deaths(index, {40: "S@60000"}, {40: {"frozen": [1, 2, 3]}})
    assert row["candidate"] == {"episodes": 3, "self_deaths": 2, "self_deaths_in_band": 1}
    assert row["incumbent"] == {"episodes": 3, "self_deaths": 1, "self_deaths_in_band": 1}
    norms = analysis.sight_weight_norms(
        {
            "S/seed40": {
                "available": True,
                "marks": {
                    "0": {"sight_weight_norm_online": 0.0},
                    "60000": {"sight_weight_norm_online": 1.5},
                },
            },
            "C/seed40": {"available": True, "marks": {"0": {"sight_weight_norm_online": None}}},
        }
    )
    assert norms["by_run"] == {"S/seed40": {"0": 0.0, "60000": 1.5}}


# ----------------------------------------------------------------- Phase R plan
def test_the_plan_has_the_pre_registered_sizes():
    units = evaluate.build_units()
    summary = evaluate.plan_summary(units, 3, (1,))
    tiers = summary["tiers"]
    assert tiers["1"]["episodes"] == 2400 and tiers["1"]["control_episodes"] == 54
    assert tiers["2"]["episodes"] == 1536 and tiers["2"]["control_episodes"] == 6
    champion = [u for u in units if u.hero == spec.CELL_CHAMPION]
    assert {u.seed for u in champion} == {40} and {u.tier for u in champion} == {1}
    for hero in (analysis.INCUMBENT, spec.CELL_PRIMARY, spec.CELL_CONTROL):
        rows = [u for u in units if u.hero == hero and not u.control]
        assert sum(len(u.worlds) for u in rows) == 768
    assert {u.horizon for u in units if not u.control} == {10000}
    assert {u.horizon for u in units if u.control} == {5000}
    assert summary["hero_input_sizes"] == {
        "C@30000": 61,
        "C@60000": 61,
        "S@30000": 67,
        "S@60000": 67,
        "champion": 61,
        "incumbent": 61,
    }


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
    # S2's own digest (FRP-v5-S's 5ae6cc08... with the apex-frp-v5s2-* banks and B1's skip).
    assert evaluate.plan_digest(evaluate.build_units()) == (
        "0eed3852e963349dd4b9dce8b2041f7d77fdebc48e0a3559241a475b8a625c86"
    )


def test_incumbent_is_frp3_s12_and_hero_widths_are_asserted():
    path, sha = evaluate.hero_checkpoint(analysis.INCUMBENT, 40)
    assert sha == spec.FRP3_SHA256 and path.endswith(spec.FRP3_NAME)
    heroes = {
        ("S@60000", 40): ("/s.pth", "a"),
        ("C@60000", 40): ("/c.pth", "b"),
        (analysis.INCUMBENT, 40): ("/i.pth", "c"),
    }
    widths = {"/s.pth": 67, "/c.pth": 61, "/i.pth": 61}
    assert evaluate.hero_width_problems(heroes, widths.get) == []
    widths["/s.pth"] = 61
    assert evaluate.hero_width_problems(heroes, widths.get) == [
        "S@60000/seed40: /s.pth is 61-D, expected 67-D"
    ]
    if FRP3.is_file():
        assert evaluate.checkpoint_input_size(str(FRP3)) == 61


def test_resume_and_shard_provenance_bind_the_switch():
    intent = {
        "git": {"commit": "c"},
        "package": common.package_hashes(),
        "ratification": {"sha256": "r", "commit": "c", "horizon_switch": {"sha256": "w"}},
        "horizon_switch": {"sha256": "w"},
        "decision_rule_sha256": spec.DECISION_RULE_SHA256,
    }
    assert evaluate.resume_provenance_problems(intent, "c", "r", False, "w") == []
    assert evaluate.resume_provenance_problems(intent, "c", "r", False, "v")
    assert evaluate.shard_provenance([intent, intent], False)["ok"]
    other = {**intent, "horizon_switch": {"sha256": "v"}}
    assert not evaluate.shard_provenance([intent, other], False)["ok"]
    assert not evaluate.shard_provenance([other], False)["ok"]


# ----------------------------------------------------------------- merge end to end (fakes)
def _entry(hero, seed, mix, world, mi, surv=1.0, horizon=5000, prefix=None):
    return {
        "hero": hero,
        "seed": seed,
        "mix": mix,
        "world_seed": world,
        "horizon": horizon,
        "record": {"mass_integral": mi, "survival_fraction": surv},
        "prefix_h5000": prefix,
        "frame_stats": {"hazard": evaluate.empty_hazard_table(), "death": None},
    }


def _sha_of(hero: str) -> str:
    if hero == analysis.INCUMBENT:
        return spec.INCUMBENT_SHA256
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


def _merge(tmp_path, monkeypatch, validity_ok: bool, name: str) -> Dict[str, Any]:
    units = evaluate.build_units(smoke_frames=10)
    settings = evaluate.phase_settings(10)
    bank = evaluate.seed_bank
    monkeypatch.setattr(evaluate, "build_units", lambda smoke_frames=None: units)
    monkeypatch.setattr(evaluate, "phase_settings", lambda smoke_frames=None: settings)
    monkeypatch.setattr(evaluate, "seed_bank", lambda seed, smoke: bank(seed, True))
    monkeypatch.setattr(evaluate, "training_exploration", lambda root=None: {"runs": {}})
    seen: Dict[str, Any] = {}

    def validity(intents, exploration, fidelity_root=None):
        seen["intents"] = intents
        problems = [] if validity_ok else ["the fidelity verdict is 'NOT_PASSED', not PASS"]
        return {"ok": validity_ok, "problems": problems}

    monkeypatch.setattr(evaluate, "analysis_validity", validity)
    monkeypatch.setattr(spec, "SEEDS", tuple(settings["seeds"]))
    gains = {spec.CELL_PRIMARY: 40.0, spec.CELL_CONTROL: 15.0, spec.CELL_CHAMPION: -10.0}
    heroes, entries = _fake_records(units, gains, np.random.default_rng(3))
    shard = tmp_path / f"{name}-s0"
    (shard / "records").mkdir(parents=True)
    common.write_new_json(
        shard / "intent.json",
        {
            "plan_digest": evaluate.plan_digest(units),
            "heroes": heroes,
            "git": {"commit": "c0ffee"},
            "ratification": {
                "sha256": "r1",
                "commit": "c0ffee",
                "horizon_switch": {"sha256": "w1"},
            },
            "horizon_switch": {"sha256": "w1", "value": "OFF"},
            "package": {"research/frp_v5s2_20261009/spec.py": "p1"},
            "decision_rule_sha256": spec.DECISION_RULE_SHA256,
            "created_utc": "2026-10-19T00:00:00+00:00",
        },
    )
    for entry in entries:
        common.write_new_json(shard / "records" / evaluate.record_name(entry), entry)
    out = tmp_path / f"{name}-m"
    args = evaluate.parse_args(["merge", "--shard-dirs", str(shard), "--out", str(out)])
    assert evaluate.merge(args) == 0
    assert seen["intents"][0]["horizon_switch"]["sha256"] == "w1"
    return common.read_json(out / "summary.json")


def test_merge_end_to_end_decides_with_the_control(tmp_path, monkeypatch):
    summary = _merge(tmp_path, monkeypatch, True, "ok")
    assert summary["tiers_complete"] == {"1": True, "2": True}
    assert summary["prefix_identity"]["pass"] and summary["strict_cap"]["cap"] == 600
    assert summary["provenance"]["ok"] and summary["provenance"]["horizon_switch_sha256"] == "w1"
    decision = summary["analysis"]["decision"]
    assert "c8_attribution" in decision["clauses"]
    assert decision["contrasts"]["h5000"]["point"] == pytest.approx(25.0, abs=3.0)
    assert decision["status"] in ("GO_S", "GO_S_RECIPE", "PARTIAL", "KILL_S")
    cells = summary["analysis"]["cells"]
    assert {spec.CELL_PRIMARY, spec.CELL_CONTROL, spec.CELL_DESCRIPTIVE} <= set(cells)
    assert "early_self_deaths" in cells[spec.CELL_PRIMARY]
    assert summary["decision"]["status"] == decision["status"]
    assert summary["validity"]["ok"] and json.dumps(summary)


def test_merge_is_invalid_when_validity_fails(tmp_path, monkeypatch):
    summary = _merge(tmp_path, monkeypatch, False, "bad")
    assert summary["decision"]["status"] == "INVALID_ANALYSIS"
    assert "NOT_PASSED" in summary["decision"]["problems"][0]


def test_analysis_validity_fails_closed_without_inputs(tmp_path, monkeypatch):
    from research.frp_v5s2_20261009 import switch as switch_mod

    def missing(*_a, **_k):
        raise switch_mod.SwitchError("no record")

    monkeypatch.setattr(switch_mod, "load_switch", missing)
    out = evaluate.analysis_validity(
        [{"ratification": {"horizon_switch": {"sha256": "w"}}, "horizon_switch": {"sha256": "w"}}],
        {"runs": {"S/seed40": {"horizon_switch_sha256": "w"}}, "all_runs_ok": True},
        tmp_path,
    )
    assert not out["ok"] and any("do not verify" in p for p in out["problems"])


# ----------------------------------------------------------------- governance and guards
def test_ratification_binds_the_switch(tmp_path, monkeypatch, no_git):
    with pytest.raises(ratify.RatificationError, match="no horizon switch record"):
        ratify.write_ratification(
            "owner", "route", list(spec.RATIFICATION_ACKS), switch_root=tmp_path / "none"
        )
    with pytest.raises(ratify.RatificationError, match="acknowledgements"):
        ratify.write_ratification("owner", "route", ["horizon_bundle"], switch_root=tmp_path)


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


def test_decisions_log_records_the_s2_re_registration():
    text = " ".join((spec.HERE / "governance" / "decisions.md").read_text().split())
    assert "re-registration of FRP-v5-S as FRP-v5-S2 (before any code)" in text
    assert '"Fresh version, same rule"' in text and "--recovery" in text
    for heading in ("### Why", "### What changes", "### What does not change", "### Horizon"):
        assert heading in text
    v5s = (REPO / "research" / "frp_v5s_20261009" / "governance" / "decisions.md").read_text()
    assert (
        "FRP-v5-S: fidelity NOT_PASSED (hazard 0.1533), superseded by FRP-v5-S2 per user decision\n"
        "2026-10-07." in v5s
    )
    assert "**D1 " in v5s and "**D8 " in v5s  # S's D1-D8 bind S2 unchanged


# ----------------------------------------------------------------- F1s probe / F3s shadow (pure)
@pytest.fixture
def restore_config():
    from src.core.device_manager import DeviceManager
    from src.core.game_config import get_config, initialize_config

    saved = get_config()
    DeviceManager.override_device(torch.device("cpu"))
    yield
    initialize_config(saved)
    DeviceManager.reset_for_testing()


def test_sight_decision_probe_on_a_simulated_world(restore_config):
    """The F1s / F8 capture on a real BatchSim after a few greedy frames: Q rows equal, E0's
    definition equal, carried columns compared."""
    from types import SimpleNamespace

    from src.model.apex_network import ApexNetwork
    from src.simd_env.batch_sim import BatchSim
    from src.simd_env.vector61_featurizer import Vector61Params
    from src.simd_env.vector61_policy import Vector61Runtime
    from tests.test_simd_vector61 import _CFG_GROW, _install

    _install(_CFG_GROW)
    sim = BatchSim(replace(_CFG_GROW, num_envs=1), seeds=[7], train_mode=True)
    params = Vector61Params.from_game_config(sim.cfg)
    runtime = Vector61Runtime(params=replace(params, use_free_space=True))
    controlled = np.ones((1, _CFG_GROW.num_snakes), dtype=bool)
    sight = np.zeros_like(controlled)
    sight[0, 0] = True
    runtime.bind(sim, controlled, sight=sight)
    torch.manual_seed(0)
    c_net = ApexNetwork(61, 512, 6).eval()  # the real width (BLAS path)
    source = {"dqn_state_dict": c_net.state_dict(), "input_size": 61}
    from src.scripts.widen_input import widen_checkpoint_for_sight

    widened = copy.deepcopy(source)
    widen_checkpoint_for_sight(widened)
    s_net = ApexNetwork(67, 512, 6)
    s_net.load_state_dict(widened["dqn_state_dict"])
    s_net.eval()
    policy = SimpleNamespace(runtime=runtime, network=s_net)
    probe = fidelity.SightDecisionProbe(c_net)
    for _ in range(8):
        runtime.prepare(sim)
        probe.capture(policy, sim, np.array([[0, 0]]))
        sim.step(np.zeros((1, _CFG_GROW.num_snakes), dtype=np.int64) + 1)
        runtime.observe_step(sim)
    report = probe.report()
    assert report["decisions"] == 8 and report["q_mismatches"] == 0
    assert report["f8_definition"]["mismatches"] == 0
    assert report["f8_carried_vs_decision_time"]["decisions"] == 8
    # A sight-reading network is caught.
    bad = copy.deepcopy(s_net)
    with torch.no_grad():
        bad.feature_layer[0].weight[:, 61:] += 1.0
    probe = fidelity.SightDecisionProbe(c_net)
    runtime.prepare(sim)
    probe.capture(SimpleNamespace(runtime=runtime, network=bad), sim, np.array([[0, 0]]))
    assert probe.report()["q_mismatches"] == 1


def test_sight_state_shadow_checks_base_and_sight_columns(restore_config):
    from src.game.snake_state import SnakeStateMixin
    from src.simd_env.parity import PyRefGame
    from tests.test_simd_vector61 import _CFG_GROW, _greedy_grow_actions, _install

    _install(_CFG_GROW)
    random.seed(5)
    ref = PyRefGame(_CFG_GROW, allow_respawn=True)
    for frame in range(1, 30):
        ref.step(_greedy_grow_actions(ref, frame))
    hero, other = [s for s in ref.snakes if s.is_alive][:2]
    hero.sight_inputs = True
    shadow = fidelity.SightStateShadow()
    original = SnakeStateMixin.get_state
    try:
        with shadow.installed():
            wide = hero.get_state(ref.snakes, ref.food, update_enemy_memory=False)
            narrow = other.get_state(ref.snakes, ref.food, update_enemy_memory=False)
        assert SnakeStateMixin.get_state is original
        assert tuple(wide.shape) == (67,) and tuple(narrow.shape) == (61,)
        assert hero.sight_inputs is True  # restored after the shadow build
        report = shadow.report()
        assert report["builds"] == 1 and report["pass"], report
    finally:
        random.seed()


# ----------------------------------------------------------------- S2 = FRP-v5-S, fresh worlds
V5S_DIR = REPO / "research" / "frp_v5s_20261009"
S2_DIR = REPO / "research" / "frp_v5s2_20261009"
# The only spec names S2 may change or add (README header's substitution table).
S2_SPEC_DELTA = {
    "STUDY_ID",
    "SCHEMA_PREFIX",
    "HERE",
    "PROTOCOL",
    "ARTIFACT_ROOT",
    "NAMESPACE_DIR",
    "SWITCH_DIR",
    "STEP0_DIR",
    "FIDELITY_ROOT",
    "TRAIN_ROOT",
    "PHASE_R_ROOT",
    "PODS_ROOT",
    "GOVERNANCE_ROOT",
    "RATIFICATION_DIR",
    "CONFIG_DIR",
    "ARM_CONFIGS",
    "TRAIN_DOMAIN",
    "HAZARD_DOMAIN",
    "FIDELITY_DOMAIN",
    "EVAL_DOMAIN",
    "SMOKE_DOMAIN",
    "FRP_DOMAINS",
    "S2_REGISTRATION_COMMIT",
    "EVAL_BANK_SKIPPED_INDICES",  # amendment B1 (a preflight-found collision; outcome-blind)
    "FRP_V5S_ROOT",
    "FRP_V5S_NAMESPACE_DIR",
    "FRP_V5S_STUDY_ID",
    "FRP_V5S_DOMAINS",
}


def _public_constants(module) -> Dict[str, Any]:
    import types

    return {
        name: value
        for name, value in vars(module).items()
        if name.isupper() and not isinstance(value, types.ModuleType)
    }


def test_s2_rule_and_every_constant_are_frp_v5s_but_the_namespaces():
    from research.frp_v5s_20261009 import spec as v5s

    assert spec.decision_rule_block() == v5s.decision_rule_block()
    assert spec.DECISION_RULE_SHA256 == v5s.DECISION_RULE_SHA256 == spec.decision_rule_sha256()
    assert spec.PREREGISTRATION_COMMIT == v5s.PREREGISTRATION_COMMIT
    mine, theirs = _public_constants(spec), _public_constants(v5s)
    assert set(theirs) - set(mine) == set()
    differ = {n for n in theirs if mine[n] != theirs[n]} | (set(mine) - set(theirs))
    assert differ <= S2_SPEC_DELTA, sorted(differ - S2_SPEC_DELTA)
    # the hazard rule, seeds and decision thresholds explicitly
    assert (spec.HAZARD_FRAMES, spec.HAZARD_MAX_PER_1K) == (300_000, 0.15)
    assert (spec.HAZARD_FRAMES, spec.HAZARD_MAX_PER_1K) == (
        v5s.HAZARD_FRAMES,
        v5s.HAZARD_MAX_PER_1K,
    )
    assert spec.SEEDS == v5s.SEEDS and spec.RUN_SEED_BASES == v5s.RUN_SEED_BASES
    assert spec.summary_rules() == v5s.summary_rules()
    assert spec.STUDY_ID == "frp-v5s2-20261009" and v5s.STUDY_ID == spec.FRP_V5S_STUDY_ID
    assert spec.FRP_V5S_DOMAINS == v5s.FRP_DOMAINS
    assert not set(spec.FRP_DOMAINS) & set(v5s.FRP_DOMAINS)
    assert spec.FRP_V5S_ROOT == v5s.ARTIFACT_ROOT != spec.ARTIFACT_ROOT


def _normalised(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("frp_v5s2_20261009", "frp_v5s_20261009")


def test_s2_decision_code_is_frp_v5s_byte_for_byte_but_the_import_path():
    assert _normalised(S2_DIR / "analysis.py") == (V5S_DIR / "analysis.py").read_text(
        encoding="utf-8"
    )
    for name in ("arm_C.yaml", "arm_S.yaml", "arm_CH.yaml", "arm_SH.yaml"):
        assert (S2_DIR / "configs" / name).read_bytes() == (V5S_DIR / "configs" / name).read_bytes()


def test_s2_readme_is_frp_v5s_protocol_verbatim_after_its_header():
    mine = (S2_DIR / "README.md").read_text(encoding="utf-8")
    theirs = (V5S_DIR / "README.md").read_text(encoding="utf-8")
    assert mine.endswith(theirs) and mine.startswith("# FRP-v5-S2:")


def test_s2_streams_and_banks_are_disjoint_from_frp_v5s_by_construction():
    from research.frp_v5s_20261009 import namespaces as v5sns

    mine = {v for seeds in namespaces.eval_banks().values() for v in seeds}
    mine |= {v for seeds in namespaces.stream_prefixes(50).values() for v in seeds}
    theirs = {v for seeds in v5sns.eval_banks().values() for v in seeds}
    theirs |= {v for seeds in v5sns.stream_prefixes(50).values() for v in seeds}
    assert mine and theirs and not mine & theirs
    # FRP-v5-S's hazard stream is among the recomputed sets the S2 preflight excludes
    labels = set(v5sns.stream_prefixes(1))
    assert any("apex-frp-v5s-hazard-v1/actor0" in label for label in labels)


@pytest.mark.skipif(
    not (spec.FRP_V5S_NAMESPACE_DIR / "training_exclusions.json").is_file(),
    reason="FRP-v5-S's written namespaces are not on this machine",
)
def test_s2_preflight_excludes_everything_frp_v5s_defined_or_played():
    from research.frp_v5s_20261009 import namespaces as v5sns

    out = namespaces.frp_v5s_exclusions()
    sets = out["sets"]
    for name in v5sns.eval_banks():
        assert f"frp-v5s bank {name}" in sets
    for name in v5sns.stream_prefixes():
        assert f"frp-v5s stream {name}" in sets
    hazard = [n for n in sets if n.startswith("frp-v5s stream apex-frp-v5s-hazard-v1/actor")]
    assert len(hazard) == spec.NUM_ACTORS
    assert "frp-v5s training exclusion file" in sets
    assert any(n.startswith("frp-v5s domain apex-frp-v5s-hazard-v1/") for n in sets)
    assert out["exclusion_file"]["count"] == len(sets["frp-v5s training exclusion file"])
    if (spec.FRP_V5S_ROOT / "fidelity" / "hazard" / "result.json").is_file():
        assert sorted(out["hazard_episodes"]) == [f"actor{a}" for a in range(spec.NUM_ACTORS)]
    report = namespaces.disjointness(namespaces.eval_banks(), sets)
    assert report["disjoint"], report["banks"]


def test_s2_preflight_fails_closed_on_a_tampered_frp_v5s_exclusion_file(tmp_path):
    import shutil

    if not (spec.FRP_V5S_NAMESPACE_DIR / "namespace_report.json").is_file():
        pytest.skip("FRP-v5-S's written namespaces are not on this machine")
    copy_dir = tmp_path / "namespaces"
    shutil.copytree(spec.FRP_V5S_NAMESPACE_DIR, copy_dir)
    path = copy_dir / "training_exclusions.json"
    values = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(values[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="does not hash"):
        namespaces.frp_v5s_exclusions(namespace_dir=copy_dir)


def _v5s_copy(tmp_path):
    import shutil

    if not (spec.FRP_V5S_NAMESPACE_DIR / "namespace_report.json").is_file():
        pytest.skip("FRP-v5-S's written namespaces are not on this machine")
    if not (spec.FRP_V5S_ROOT / "fidelity" / "hazard" / "result.json").is_file():
        pytest.skip("FRP-v5-S's hazard result is not on this machine")
    names = tmp_path / "namespaces"
    shutil.copytree(spec.FRP_V5S_NAMESPACE_DIR, names)
    root = tmp_path / "root"
    (root / "fidelity" / "hazard").mkdir(parents=True)
    shutil.copy(
        spec.FRP_V5S_ROOT / "fidelity" / "hazard" / "result.json",
        root / "fidelity" / "hazard" / "result.json",
    )
    return names, root


def test_s2_preflight_fails_closed_without_frp_v5s_hazard_result(tmp_path):
    names, root = _v5s_copy(tmp_path)
    (root / "fidelity" / "hazard" / "result.json").unlink()
    with pytest.raises(FileNotFoundError, match="hazard result"):
        namespaces.frp_v5s_exclusions(namespace_dir=names, root=root)


def test_s2_preflight_fails_closed_if_frp_v5s_hazard_outran_the_prefix(tmp_path):
    names, root = _v5s_copy(tmp_path)
    path = root / "fidelity" / "hazard" / "result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result["per_actor"][0]["by_mix"]["episodes"]["frozen"] = spec.STREAM_PREFIX
    path.write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="usable seeds"):
        namespaces.frp_v5s_exclusions(namespace_dir=names, root=root)


def test_s2_code_names_frp_v5s_only_in_its_exclusion_code():
    allowed = {"spec.py", "namespaces.py"}
    for path in sorted(S2_DIR.rglob("*.py")) + sorted((S2_DIR / "configs").glob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        for needle in ("frp-v5s-", "frp_v5s_20261009", "FRP_V5S_"):
            if needle in text:
                assert path.name in allowed, f"{path.name} names {needle}"
    for line in (S2_DIR / "spec.py").read_text(encoding="utf-8").splitlines():
        if "frp-v5s-" in line or "frp_v5s_20261009" in line:
            assert "FRP_V5S" in line or line.strip().startswith(('"apex-frp-v5s-', "#")), line


def test_s2_governance_record_is_unchanged_since_its_commit():
    committed = _git(
        "show", f"{spec.S2_REGISTRATION_COMMIT}:research/frp_v5s2_20261009/governance/decisions.md"
    )
    now = (spec.HERE / "governance" / "decisions.md").read_text(encoding="utf-8")
    assert now.startswith(committed)  # later entries only append
