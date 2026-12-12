"""Packaging tests for the search-probe and intruder eval modes (prepare -> manifest env)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from research.v3_ppo.intruder_eval import parse_intruder_options
from research.v3_ppo.prepare import prepare_v3_ppo_packet
from research.v3_ppo.prepare_eval import _search_probe_compute_ms
from research.v3_ppo.search_probe import estimate_search_world_ticks, parse_search_options
from tests.test_v3_ppo_arena_eval import _make_tiny_light_checkpoint


def _manifest_env(summary: dict[str, Any]) -> dict[str, str]:
    doc = json.loads(Path(summary["manifest_path"]).read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in doc["env"].items()}


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("probe_ckpts")
    a, _ = _make_tiny_light_checkpoint(root / "a", name="a", num_snakes=24, arena_radius=300.0)
    b, _ = _make_tiny_light_checkpoint(
        root / "b", name="b", num_snakes=24, arena_radius=300.0, seed=202
    )
    return a, b


def test_parse_options_defaults_and_rejects_unknown_keys() -> None:
    s = parse_search_options(None)
    assert s["horizon"] == 64 and s["search_seats"] == 4 and s["with_control"] is True
    assert parse_search_options('{"world_slice":[0,8]}')["world_slice"] is not None
    with pytest.raises(ValueError):
        parse_search_options('{"bogus":1}')
    i = parse_intruder_options('{"seat_counts":[3,3,3,3,3,2,1,1,1]}')
    assert list(i["seat_counts"]) == [3, 3, 3, 3, 3, 2, 1, 1, 1]
    with pytest.raises(ValueError):
        parse_intruder_options('{"bogus":1}')


def test_search_compute_model_scales_with_rollouts() -> None:
    opts = parse_search_options('{"world_slice":[0,8],"plan_world_chunk":8}')
    wt = estimate_search_world_ticks(opts, num_envs=32, burnin_ticks=3000, window_ticks=2000)
    assert wt["worlds"] == 8
    layout = {"mode_options": opts, "eff_burnin": 3000, "eff_window": 2000, "eff_envs": 32}
    ms, text = _search_probe_compute_ms(layout, 2.0, None)
    # control (5000) + searched-run burn-in (3000) plain ticks, 2000 searched ticks at > plain.
    assert ms > (8000 + 2000) * 2.0 * 5
    assert "modelled" in text
    ms_meas, text_meas = _search_probe_compute_ms(layout, 2.0, 30.0)
    assert ms_meas == pytest.approx(8000 * 2.0 + 2000 * 30.0)
    assert "measured" in text_meas


def test_search_probe_eval_packet_ships_options(tmp_path: Path, ckpts: tuple[Path, Path]) -> None:
    a, _ = ckpts
    opts = '{"world_slice":[0,8],"plan_world_chunk":8}'
    summary = prepare_v3_ppo_packet(
        tmp_path / "pkt",
        commit="HEAD",
        mode="eval",
        gpu="L4",
        eval_mode="search-probe",
        eval_policies=[a],
        eval_mode_options=opts,
        assume_ms_per_tick=2.0,
        allow_missing_canary_receipt=True,
        output_dir=tmp_path / "out",
        allow_unmerged_commit=True,
    )
    env = _manifest_env(summary)
    assert env["V3_PPO_EVAL_MODE"] == "search-probe"
    assert parse_search_options(env["V3_PPO_EVAL_MODE_OPTIONS_JSON"]) == parse_search_options(opts)
    plan = summary["eval_plan"]
    assert plan["mode_options"]["world_slice"] in ([0, 8], (0, 8))
    assert "search-probe:" in plan["sizing_arithmetic"]
    manifest = json.loads(Path(summary["manifest_path"]).read_text(encoding="utf-8"))
    shipped = {Path(str(p)).name for p in manifest["source_paths"]}
    assert {"search_probe.py", "intruder_eval.py"} <= shipped


def test_intruder_eval_packet_sets_anchor_env(tmp_path: Path, ckpts: tuple[Path, Path]) -> None:
    a, b = ckpts
    summary = prepare_v3_ppo_packet(
        tmp_path / "pkt",
        commit="HEAD",
        mode="eval",
        gpu="L4",
        eval_mode="intruder",
        eval_candidates=[a],
        eval_references=[b],
        anchor_scripted="cut_off,ambusher",
        eval_mode_options='{"seat_counts":[10,8,2]}',
        assume_ms_per_tick=3.0,
        allow_missing_canary_receipt=True,
        output_dir=tmp_path / "out",
        allow_unmerged_commit=True,
    )
    env = _manifest_env(summary)
    assert env["V3_PPO_EVAL_MODE"] == "intruder"
    assert env["V3_PPO_ANCHOR_SCRIPTED"] == "cut_off,ambusher"
    assert env["V3_PPO_EVAL_LEARNER_SLOTS"] == "4"
    assert json.loads(env["V3_PPO_EVAL_MODE_OPTIONS_JSON"])["seat_counts"] == [10, 8, 2]


def test_probe_modes_reject_bad_inputs(tmp_path: Path, ckpts: tuple[Path, Path]) -> None:
    a, b = ckpts
    common: dict[str, Any] = dict(
        commit="HEAD",
        mode="eval",
        gpu="L4",
        assume_ms_per_tick=2.0,
        allow_missing_canary_receipt=True,
        output_dir=tmp_path / "out",
        allow_unmerged_commit=True,
    )
    with pytest.raises(ValueError):
        prepare_v3_ppo_packet(
            tmp_path / "p1", eval_mode="search-probe", eval_policies=[a], eval_greedy=True, **common
        )
    with pytest.raises(ValueError):
        prepare_v3_ppo_packet(
            tmp_path / "p2",
            eval_mode="head-to-head",
            eval_policies=[a, b],
            eval_mode_options='{"horizon":8}',
            **common,
        )


def test_search_cost_signature_counts_slice_width_only() -> None:
    from research.v3_ppo.prepare_eval import _search_cost_signature

    a = parse_search_options('{"world_slice":[0,4],"plan_world_chunk":4}')
    b = parse_search_options('{"world_slice":[4,8],"plan_world_chunk":4}')
    c = parse_search_options('{"world_slice":[0,8],"plan_world_chunk":4}')
    full = parse_search_options('{"plan_world_chunk":4}')
    assert _search_cost_signature(a, 32) == _search_cost_signature(b, 32)
    assert _search_cost_signature(a, 32) != _search_cost_signature(c, 32)
    assert _search_cost_signature(full, 8) == _search_cost_signature(c, 32)
    assert _search_cost_signature(a, 32) != _search_cost_signature(
        parse_search_options('{"world_slice":[0,4],"plan_world_chunk":4,"horizon":32}'), 32
    )


def test_intruder_packet_trunk_bf16_is_opt_in(tmp_path: Path, ckpts: tuple[Path, Path]) -> None:
    """``eval_trunk_bf16`` stages a smaller bf16-trunk bundle and says so in the ledger; the
    default packet's ledger and bundle carry no trace of it; amp off is refused."""
    a, b = ckpts
    common: dict[str, Any] = dict(
        commit="HEAD",
        mode="eval",
        gpu="L4",
        eval_mode="intruder",
        eval_candidates=[a],
        eval_references=[b],
        anchor_scripted="cut_off,ambusher",
        eval_mode_options='{"seat_counts":[10,8,2]}',
        assume_ms_per_tick=3.0,
        allow_missing_canary_receipt=True,
        allow_unmerged_commit=True,
    )

    def staged(name: str, **kw: Any) -> tuple[dict[str, Any], int]:
        prepare_v3_ppo_packet(tmp_path / name, output_dir=tmp_path / f"{name}-out", **common, **kw)
        inputs = tmp_path / name / "inputs"
        ledger = json.loads((inputs / "verified-ledger.json").read_text(encoding="utf-8"))
        return ledger, (inputs / "policies_bundle.eval.pt").stat().st_size

    led_def, size_def = staged("def")
    led_16, size_16 = staged("bf16", eval_trunk_bf16=True)
    assert "trunk_bf16" not in led_def["eval_policy_bundle"]
    assert led_16["eval_policy_bundle"]["trunk_bf16"] is True
    assert size_16 < 0.65 * size_def
    # The canary stages the same bundle the eval will (its smoke loads it under bf16 autocast).
    common["mode"] = "canary"
    led_can, size_can = staged("can16", eval_trunk_bf16=True)
    assert led_can["eval_policy_bundle"]["trunk_bf16"] is True and size_can == size_16
    common["mode"] = "eval"
    with pytest.raises(ValueError, match="eval-trunk-bf16"):
        staged("noamp", eval_trunk_bf16=True, amp=False)
