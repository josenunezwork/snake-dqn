"""Packaging tests for intruder v2 (prepare -> manifest env, sizing, resume from prior units)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from research.v3_ppo.arena_eval_common import DEFAULT_EVAL_SEED
from research.v3_ppo.arena_eval_policies import load_eval_policy
from research.v3_ppo.intruder_eval import parse_intruder_options
from research.v3_ppo.intruder_v2 import run_intruder_v2_mode
from research.v3_ppo.prepare import prepare_v3_ppo_packet
from tests.test_v3_ppo_arena_eval import _make_tiny_light_checkpoint

_OPTS = {
    "version": 2,
    "seat_counts": [10, 8, 2],
    "worlds": 2,
    "world_block": 1,
    "burnin_ticks": 2,
    "window_ticks": 6,
    "long_total_ticks": 12,
    "dense_arena_radius": 150.0,
}


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    root = tmp_path_factory.mktemp("iv2_ckpts")
    out = []
    for name, seed in (("a", 101), ("b", 202), ("c", 303)):
        p, _ = _make_tiny_light_checkpoint(
            root / name, name=name, num_snakes=24, arena_radius=300.0, seed=seed
        )
        out.append(p)
    return out[0], out[1], out[2]


def _prepare(tmp: Path, name: str, ckpts: tuple[Path, Path, Path], **kw: Any) -> dict[str, Any]:
    a, ref, c = ckpts
    args: dict[str, Any] = dict(
        commit="HEAD",
        mode="eval",
        gpu="L4",
        eval_mode="intruder",
        eval_candidates=[a, c],
        eval_labels=["cand_a", "cand_c"],
        eval_references=[ref],
        anchor_scripted="cut_off,ambusher",
        eval_mode_options=json.dumps(_OPTS),
        assume_ms_per_tick=3.0,
        allow_missing_canary_receipt=True,
        output_dir=tmp / f"{name}-out",
        allow_unmerged_commit=True,
    )
    args.update(kw)
    return prepare_v3_ppo_packet(tmp / name, **args)


def _env(summary: dict[str, Any]) -> dict[str, str]:
    doc = json.loads(Path(summary["manifest_path"]).read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in doc["env"].items()}


def test_v2_packet_env_and_plan(tmp_path: Path, ckpts: tuple[Path, Path, Path]) -> None:
    summary = _prepare(tmp_path, "pkt", ckpts)
    env = _env(summary)
    opts = parse_intruder_options(env["V3_PPO_EVAL_MODE_OPTIONS_JSON"])
    assert opts["version"] == 2 and opts["unit_limit"] == 12
    assert env["V3_PPO_EVAL_NUM_ENVS"] == "1"  # one world block per sim batch
    assert (env["V3_PPO_EVAL_BURNIN_TICKS"], env["V3_PPO_EVAL_WINDOW_TICKS"]) == ("2", "6")
    v2 = summary["eval_plan"]["intruder_v2"]
    assert (v2["units_planned"], v2["units_pending"], v2["units_this_session"]) == (12, 12, 12)
    # 2 blocks x ticks x 3 ms per candidate and leg
    assert v2["gpu_hours_per_candidate_by_leg"]["long"] == pytest.approx(2 * 12 * 3 / 3.6e6, 1e-3)
    assert "intruder v2:" in summary["eval_plan"]["sizing_arithmetic"]
    manifest = json.loads(Path(summary["manifest_path"]).read_text(encoding="utf-8"))
    assert "intruder_v2.py" in {Path(str(p)).name for p in manifest["source_paths"]}


def test_v2_refuses_long_units_and_conflicting_worlds(
    tmp_path: Path, ckpts: tuple[Path, Path, Path]
) -> None:
    big = {**_OPTS, "long_total_ticks": 30000, "burnin_ticks": 3000, "window_ticks": 6000}
    with pytest.raises(ValueError, match="resume"):
        _prepare(tmp_path, "slow", ckpts, eval_mode_options=json.dumps(big), assume_ms_per_tick=90)
    with pytest.raises(ValueError, match="num-envs"):
        _prepare(tmp_path, "envs", ckpts, num_envs=64)


def test_v2_session_split_and_resume_from_prior_units(
    tmp_path: Path, ckpts: tuple[Path, Path, Path]
) -> None:
    a, ref, c = ckpts
    # A 15-minute session at 20 s/tick fits only some units: the rest are left for later.
    small = _prepare(tmp_path, "small", ckpts, assume_ms_per_tick=20000.0, eval_session_minutes=15)
    v2 = small["eval_plan"]["intruder_v2"]
    assert 0 < v2["units_this_session"] < 12 and v2["sessions_needed_estimate"] > 1
    assert parse_intruder_options(_env(small)["V3_PPO_EVAL_MODE_OPTIONS_JSON"])["unit_limit"] == (
        v2["units_this_session"]
    )

    # Verified units from an earlier session are staged and reduce the pending set.
    cands = [load_eval_policy(a, label="cand_a"), load_eval_policy(c, label="cand_c")]
    refs = [load_eval_policy(ref, label="b")]
    prior = tmp_path / "prior"
    opts = parse_intruder_options({**_OPTS, "unit_limit": 3})
    run_intruder_v2_mode(
        cands,
        refs,
        ["cut_off", "ambusher"],
        opts,
        learner_slots=4,
        seed=DEFAULT_EVAL_SEED,
        bootstrap_samples=10,
        output_dir=prior,
    )
    res = _prepare(tmp_path, "resume", ckpts, prior_output_dir=prior)
    v2r = res["eval_plan"]["intruder_v2"]
    assert (v2r["units_pending"], v2r["units_this_session"]) == (9, 9)
    ledger = json.loads(
        (tmp_path / "resume" / "inputs" / "verified-ledger.json").read_text(encoding="utf-8")
    )
    staged = [u["unit_id"] for u in ledger["verified_units"] if u["unit_id"] != "policy_bundle"]
    assert len(staged) == 3 and all(u.startswith("cand:cand_iv2_standard_") for u in staged)

    # Units from another plan (different hold ticks) are refused at prepare time.
    other = tmp_path / "other"
    run_intruder_v2_mode(
        cands,
        refs,
        ["cut_off", "ambusher"],
        parse_intruder_options({**_OPTS, "unit_limit": 1, "top1_hold_ticks": 7}),
        learner_slots=4,
        seed=DEFAULT_EVAL_SEED,
        bootstrap_samples=10,
        output_dir=other,
    )
    with pytest.raises(ValueError, match="reuse key"):
        _prepare(tmp_path, "bad", ckpts, prior_output_dir=other)


def test_v2_job_resumes_staged_units_through_arena_eval(
    tmp_path: Path, ckpts: tuple[Path, Path, Path]
) -> None:
    """The job command (``arena_eval`` on the staged packet) reuses the staged units, plays the
    rest and equals a single uninterrupted run."""
    from research.v3_ppo.arena_eval import main as arena_main

    a, ref, c = ckpts
    cands = [load_eval_policy(a, label="cand_a"), load_eval_policy(c, label="cand_c")]
    refs = [load_eval_policy(ref, label="b")]
    scripted = ["cut_off", "ambusher"]
    kw: dict[str, Any] = dict(learner_slots=4, seed=DEFAULT_EVAL_SEED, bootstrap_samples=10)
    prior = tmp_path / "prior"
    part = parse_intruder_options({**_OPTS, "unit_limit": 4})
    run_intruder_v2_mode(cands, refs, scripted, part, output_dir=prior, **kw)
    full = run_intruder_v2_mode(cands, refs, scripted, parse_intruder_options(_OPTS), **kw)
    summary = _prepare(tmp_path, "job", ckpts, prior_output_dir=prior)
    env = _env(summary)
    inputs = tmp_path / "job" / "inputs"
    out = tmp_path / "job-run"
    argv = [
        "--input-dir", str(inputs),
        "--ledger", str(inputs / "verified-ledger.json"),
        "--mode", env["V3_PPO_EVAL_MODE"],
        "--num-envs", env["V3_PPO_EVAL_NUM_ENVS"],
        "--burnin-ticks", env["V3_PPO_EVAL_BURNIN_TICKS"],
        "--window-ticks", env["V3_PPO_EVAL_WINDOW_TICKS"],
        "--learner-slots", env["V3_PPO_EVAL_LEARNER_SLOTS"],
        "--anchor-scripted", env["V3_PPO_ANCHOR_SCRIPTED"],
        "--mode-options-json", env["V3_PPO_EVAL_MODE_OPTIONS_JSON"],
        "--seed", env["V3_PPO_EVAL_SEED"],
        "--bootstrap-samples", "10",
        "--device", "cpu",
        "--output-dir", str(out),
    ]  # fmt: skip
    assert arena_main(argv) == 0
    res = json.loads((out / "eval_result.json").read_text(encoding="utf-8"))
    assert res["units"] == {"planned": 12, "reused": 4, "computed": 8, "pending": 0}
    assert res["complete"] and (out / "summary.md").is_file()
    assert len(list((out / "candidates").glob("cand_iv2_*.json.complete"))) == 12  # cumulative
    for leg in ("standard", "long", "dense"):
        for key in ("candidates", "paired_vs_baseline"):
            assert res["legs"][leg][key] == json.loads(json.dumps(full["legs"][leg][key]))


def test_v2_canary_times_the_dense_leg(tmp_path: Path, ckpts: tuple[Path, Path, Path]) -> None:
    """A v2 canary packet times one world block of the standard game and of the dense arena."""
    import torch

    from research.v3_ppo.ruler import _canary_stage_eval_smoke

    _prepare(tmp_path, "can", ckpts, mode="canary", output_dir=None)
    pkt = tmp_path / "can"
    env = json.loads((pkt / "dispatch-manifest.json").read_text(encoding="utf-8"))["env"]
    assert env["V3_PPO_EVAL_NUM_ENVS"] == "1"
    out = tmp_path / "can-smoke"
    out.mkdir()
    smoke = _canary_stage_eval_smoke(
        out=out,
        input_dir=pkt / "inputs",
        ledger_path=pkt / "inputs" / "verified-ledger.json",
        resolved_dev=torch.device("cpu"),
        seed=DEFAULT_EVAL_SEED,
        canary_eval_env={**env, "V3_PPO_CANARY_EVAL_TICKS": "8"},
    )
    assert smoke is not None and smoke["smoke_mode"] == "intruder"
    assert smoke["timed_worlds"] == 1 and smoke["intruder_v2_dense_ms_per_tick"] > 0
    assert smoke["intruder_v2_dense_arena_radius"] == 150.0


def test_v2_sizing_uses_the_canary_dense_rate() -> None:
    from types import SimpleNamespace

    from research.v3_ppo.prepare_eval import _size_intruder_v2_session

    opts = parse_intruder_options({**_OPTS, "legs": ["standard", "dense"]})
    layout = {
        "mode_options": opts,
        "intruder_v2_pending_legs": ["standard", "dense"],
        "total_pairs": 2,
    }
    ctx = SimpleNamespace(canary_eval_smoke={"intruder_v2_dense_ms_per_tick": 9.0})
    got = _size_intruder_v2_session(
        layout,
        ctx,  # type: ignore[arg-type]
        base_ms_per_tick=3.0,
        timing_source="canary_measured",
        safety_factor=1.5,
        available_sec=3600.0,
    )
    assert got["ms_per_tick_by_leg"] == {"standard": 3.0, "long": 3.0, "dense": 9.0}
    assert got["session_raw_compute_seconds"] == pytest.approx((8 * 3.0 + 8 * 9.0) / 1000, abs=0.01)
    assert got["dense_rate_source"] == "canary_measured" and got["units_this_session"] == 2


def test_v2_arena_radius_override_prepare_reuse_and_canary_smoke(tmp_path: Path) -> None:
    """Mixed 425/600 checkpoints stage only with --arena-radius and reuse r=600 prior units."""
    import torch

    from research.v3_ppo.arena_eval import main as arena_main
    from research.v3_ppo.ruler import _canary_stage_eval_smoke

    c600, _ = _make_tiny_light_checkpoint(
        tmp_path / "c600", name="c600", num_snakes=24, arena_radius=600.0, seed=401
    )
    r600, _ = _make_tiny_light_checkpoint(
        tmp_path / "r600", name="r600", num_snakes=24, arena_radius=600.0, seed=402
    )
    c425, _ = _make_tiny_light_checkpoint(
        tmp_path / "c425", name="c425", num_snakes=24, arena_radius=425.0, seed=403
    )
    v2_opts = {**_OPTS, "dense_arena_radius": 300.0}

    def prep(name: str, cands: list[Path], labels: list[str], **kw: Any) -> dict[str, Any]:
        base_kw: dict[str, Any] = dict(
            commit="HEAD",
            mode="eval",
            gpu="L4",
            eval_mode="intruder",
            eval_candidates=cands,
            eval_labels=labels,
            eval_references=[r600],
            eval_reference_labels=["r600"],
            anchor_scripted="cut_off,ambusher",
            eval_mode_options=json.dumps(v2_opts),
            assume_ms_per_tick=3.0,
            allow_missing_canary_receipt=True,
            output_dir=None if kw.get("mode") == "canary" else tmp_path / f"{name}-out",
            allow_unmerged_commit=True,
        )
        base_kw.update(kw)
        return prepare_v3_ppo_packet(tmp_path / name, **base_kw)

    # Default packet without --arena-radius has no V3_PPO_EVAL_ARENA_RADIUS and refuses 425 vs 600.
    plain_sum = prep("plain600", [c600], ["cand_600"])
    assert "V3_PPO_EVAL_ARENA_RADIUS" not in _env(plain_sum)
    with pytest.raises(ValueError, match="Incompatible game_config/obs_layout"):
        prep("mixed_no_ov", [c600, c425], ["cand_600", "cand_425"])
    with pytest.raises(ValueError, match="--num-snakes"):
        prep(
            "bad_snakes", [c600, c425], ["cand_600", "cand_425"], arena_radius=600.0, num_snakes=24
        )

    # Earlier r=600 run without --arena-radius produces 6 verified units for cand_600.
    prior = tmp_path / "prior_r600"
    run_intruder_v2_mode(
        [load_eval_policy(c600, label="cand_600")],
        [load_eval_policy(r600, label="r600")],
        ["cut_off", "ambusher"],
        parse_intruder_options(v2_opts),
        learner_slots=4,
        seed=DEFAULT_EVAL_SEED,
        bootstrap_samples=10,
        output_dir=prior,
    )

    # Resuming with cand_425 FIRST and arena_radius=600.0 must derive base_game_cfg from the
    # override (not candidate 0's r=425) and reuse all 6 r=600 units (standard, long, dense).
    res_sum = prep(
        "mixed_resume",
        [c425, c600],
        ["cand_425", "cand_600"],
        arena_radius=600.0,
        prior_output_dir=prior,
    )
    env = _env(res_sum)
    assert env["V3_PPO_EVAL_ARENA_RADIUS"] == "600.0"
    v2p = res_sum["eval_plan"]["intruder_v2"]
    assert (v2p["units_planned"], v2p["units_pending"], v2p["units_this_session"]) == (12, 6, 6)
    res_ledger = json.loads(
        (tmp_path / "mixed_resume" / "inputs" / "verified-ledger.json").read_text(encoding="utf-8")
    )
    staged_ids = [
        u["unit_id"] for u in res_ledger["verified_units"] if u["unit_id"] != "policy_bundle"
    ]
    assert len(staged_ids) == 6
    for leg in ("standard", "long", "dense"):
        assert sum(u.startswith(f"cand:cand_iv2_{leg}_") for u in staged_ids) == 2

    # Negative reuse check: [c600] with --arena-radius 500 must NOT reuse standard/long r=600 units
    # (preflight refuses prior_r600's standard/long reuse keys), whereas r=300 dense units DO reuse
    # leaving standard + long (4 of 6 units) pending.
    with pytest.raises(ValueError, match="reuse key"):
        prep("neg_r500_full", [c600], ["cand_600"], arena_radius=500.0, prior_output_dir=prior)
    prior_dense = tmp_path / "prior_r600_dense"
    run_intruder_v2_mode(
        [load_eval_policy(c600, label="cand_600")],
        [load_eval_policy(r600, label="r600")],
        ["cut_off", "ambusher"],
        parse_intruder_options({**v2_opts, "legs": ["dense"]}),
        learner_slots=4,
        seed=DEFAULT_EVAL_SEED,
        bootstrap_samples=10,
        output_dir=prior_dense,
    )
    neg_dense_sum = prep(
        "neg_r500_dense", [c600], ["cand_600"], arena_radius=500.0, prior_output_dir=prior_dense
    )
    neg_v2p = neg_dense_sum["eval_plan"]["intruder_v2"]
    assert (neg_v2p["units_planned"], neg_v2p["units_pending"], neg_v2p["units_this_session"]) == (
        6,
        4,
        4,
    )

    inputs = tmp_path / "mixed_resume" / "inputs"
    out = tmp_path / "mixed_run_out"
    argv = [
        "--input-dir", str(inputs),
        "--ledger", str(inputs / "verified-ledger.json"),
        "--mode", env["V3_PPO_EVAL_MODE"],
        "--num-envs", env["V3_PPO_EVAL_NUM_ENVS"],
        "--burnin-ticks", env["V3_PPO_EVAL_BURNIN_TICKS"],
        "--window-ticks", env["V3_PPO_EVAL_WINDOW_TICKS"],
        "--learner-slots", env["V3_PPO_EVAL_LEARNER_SLOTS"],
        "--anchor-scripted", env["V3_PPO_ANCHOR_SCRIPTED"],
        "--mode-options-json", env["V3_PPO_EVAL_MODE_OPTIONS_JSON"],
        "--seed", env["V3_PPO_EVAL_SEED"],
        "--arena-radius", env["V3_PPO_EVAL_ARENA_RADIUS"],
        "--bootstrap-samples", "10",
        "--device", "cpu",
        "--output-dir", str(out),
    ]  # fmt: skip
    with pytest.raises(SystemExit):
        arena_main([*argv, "--num-snakes", "24"])
    assert arena_main(argv) == 0
    doc = json.loads((out / "eval_result.json").read_text(encoding="utf-8"))
    assert doc["units"] == {"planned": 12, "reused": 6, "computed": 6, "pending": 0}
    assert "arena_radius" not in doc["intruder_options"]
    assert parse_intruder_options(doc["intruder_options"]) == doc["intruder_options"]
    assert doc["eval_world"] == {"arena_radius": 600.0}
    assert doc["legs"]["standard"]["spec"]["arena_radius"] == 600.0
    assert doc["legs"]["dense"]["spec"]["arena_radius"] == 300.0
    assert {c["label"]: c["training_arena_radius"] for c in doc["candidates"]} == {
        "cand_425": 425.0,
        "cand_600": 600.0,
    }
    assert doc["reference_training_arena_radii"] == {"r600": 600.0}

    # Eval canary packet with cand_425 FIRST (exercising timed_cand = cand_425 against r600).
    can_sum = prep(
        "mixed_can", [c425, c600], ["cand_425", "cand_600"], mode="canary", arena_radius=600.0
    )
    can_env = _env(can_sum)
    assert can_env["V3_PPO_EVAL_ARENA_RADIUS"] == "600.0"
    smoke_out = tmp_path / "mixed_can_smoke"
    smoke_out.mkdir()
    smoke = _canary_stage_eval_smoke(
        out=smoke_out,
        input_dir=tmp_path / "mixed_can" / "inputs",
        ledger_path=tmp_path / "mixed_can" / "inputs" / "verified-ledger.json",
        resolved_dev=torch.device("cpu"),
        seed=DEFAULT_EVAL_SEED,
        canary_eval_env={**can_env, "V3_PPO_CANARY_EVAL_TICKS": "8"},
    )
    assert smoke is not None and smoke["smoke_mode"] == "intruder"
    assert smoke["intruder_v2_dense_arena_radius"] == 300.0
    smoke_doc = json.loads((smoke_out / "eval_result.json").read_text(encoding="utf-8"))
    assert [r["candidate"] for r in smoke_doc["results"]] == ["cand_425"]
    assert smoke_doc["candidate_training_arena_radii"] == {"cand_425": 425.0}
    assert smoke_doc["reference_training_arena_radii"] == {"r600": 600.0}
    assert "arena_radius" not in smoke_doc["intruder_options"]
    assert parse_intruder_options(smoke_doc["intruder_options"]) == smoke_doc["intruder_options"]
