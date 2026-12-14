"""Tests for intruder eval v2 (``research/v3_ppo/intruder_v2.py``) and the unchanged v1 path."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from research.v3_ppo.arena_eval_policies import load_eval_policy
from research.v3_ppo.intruder_eval import (
    evaluate_intruder,
    parse_intruder_options,
    run_intruder_mode,
)
from research.v3_ppo.intruder_v2 import (
    _t_quantile_975,
    format_intruder_v2_markdown,
    paired_share_per_seat,
    plan_units,
    play_unit,
    run_intruder_v2_mode,
    unit_id,
    unit_reuse_key,
)
from tests.test_v3_ppo_arena_eval import _make_tiny_light_checkpoint

_V2 = {
    "version": 2,
    "seat_counts": [2, 2],
    "worlds": 4,
    "world_block": 2,
    "burnin_ticks": 4,
    "window_ticks": 8,
    "long_total_ticks": 20,
    "dense_arena_radius": 60.0,
    "top1_hold_ticks": 3,
}


@pytest.fixture(scope="module")
def pols(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    out: Path = tmp_path_factory.mktemp("iv2")
    paths = [
        _make_tiny_light_checkpoint(out, name=n, seed=s, num_snakes=6, arena_radius=80.0)[0]
        for n, s in (("a", 1), ("b", 2), ("c", 3))
    ]
    a, b, c = (load_eval_policy(p, label=lb) for p, lb in zip(paths, ("cand_a", "ref", "cand_c")))
    return a, b, c


def _opts(**kw: Any) -> dict[str, Any]:
    return parse_intruder_options({**_V2, **kw})


def _strip(res: dict[str, Any]) -> dict[str, Any]:
    drop = {"throughput", "code_commit", "units", "complete", "aborted", "stopped_by"}
    return json.loads(json.dumps({k: v for k, v in res.items() if k not in drop}))


# ----------------------------------------------------------------------- v1 default path


def test_v1_options_unchanged_and_v2_opt_in() -> None:
    v1 = parse_intruder_options('{"seat_counts":[3,3,3,3,3,2,1,1,1]}')
    assert v1 == {"seat_counts": [3, 3, 3, 3, 3, 2, 1, 1, 1], "top1_hold_ticks": 50}
    assert parse_intruder_options({"version": 1, "seat_counts": [1]}) == {
        "seat_counts": [1],
        "top1_hold_ticks": 50,
    }
    with pytest.raises(ValueError):
        parse_intruder_options('{"seat_counts":[1],"worlds":128}')  # v2 keys need version 2
    v2 = parse_intruder_options({"version": 2, "seat_counts": [3, 3]})
    assert v2["legs"] == ["standard", "long", "dense"] and v2["worlds"] == 128
    assert (v2["burnin_ticks"], v2["window_ticks"], v2["long_total_ticks"]) == (3000, 6000, 30000)
    assert v2["dense_arena_radius"] == 300.0
    assert parse_intruder_options({**_V2, "legs": ["dense", "standard"]})["legs"] == [
        "standard",
        "dense",
    ]
    for bad in ({"world_block": 3}, {"legs": ["huge"]}, {"long_total_ticks": 4}, {"bogus": 1}):
        with pytest.raises(ValueError):
            parse_intruder_options({**_V2, **bad})


def _v1_digest(res: dict[str, Any]) -> str:
    roles = [
        {k: v for k, v in r.items() if "sha" not in k and k != "checkpoint_path"}
        for r in res["roles"]
    ]
    doc = {"pw": res["per_world"], "roles": roles, "cfg": res["config"]}
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


@pytest.mark.skipif(
    platform.system() != "Darwin" or platform.machine() != "arm64",
    reason="golden digest recorded on the Mac CPU (float sampling is platform-specific)",
)
def test_v1_evaluate_intruder_byte_identical_to_base(tmp_path: Path) -> None:
    """Digest recorded with ``e1e06176`` (before the v2 refactor) on the Mac CPU."""
    a, _ = _make_tiny_light_checkpoint(tmp_path, name="a", seed=1, num_snakes=6, arena_radius=80.0)
    b, _ = _make_tiny_light_checkpoint(tmp_path, name="b", seed=2, num_snakes=6, arena_radius=80.0)
    cand, ref = load_eval_policy(a, label="cand"), load_eval_policy(b, label="ref")
    res = evaluate_intruder(
        cand,
        [ref],
        ["cut_off"],
        [2, 2],
        num_envs=3,
        learner_slots=2,
        burnin_ticks=10,
        window_ticks=30,
        top1_hold_ticks=5,
        seed=7,
        bootstrap_samples=50,
    )
    assert _v1_digest(res) == "ca92b195a80837a0f72f77853147364ed12b69932a021e98ce55ae00700e30d7"


def test_v1_mode_result_has_no_v2_fields(pols) -> None:  # type: ignore[no-untyped-def]
    a, ref, _ = pols
    res = run_intruder_mode(
        [a],
        [ref],
        ["cut_off"],
        parse_intruder_options('{"seat_counts":[2,2]}'),
        num_envs=2,
        learner_slots=2,
        burnin_ticks=2,
        window_ticks=6,
        seed=5,
        bootstrap_samples=10,
    )
    assert res["schema"] == "v3-ppo-intruder-eval/v1" and "intruder_version" not in res


# ------------------------------------------------------------------------- seat pairing


def _unit(cand, ref, opts, leg, blk, seed=9):  # type: ignore[no-untyped-def]
    key = unit_reuse_key(
        opts=opts,
        leg=leg,
        block=blk,
        base_game_cfg=cand.ckpt_config.game_config,
        learner_slots=2,
        seed=seed,
        candidate_sha256=cand.source_checkpoint_sha256,
        reference_sha256s=[ref.source_checkpoint_sha256],
        scripted=["cut_off"],
    )
    return play_unit(
        cand,
        [ref],
        ["cut_off"],
        opts,
        leg=leg,
        block=blk,
        learner_slots=2,
        seed=seed,
        reuse_key=key,
    )


def test_standard_first_block_reproduces_v1(pols) -> None:  # type: ignore[no-untyped-def]
    a, ref, _ = pols
    opts = _opts()
    u = _unit(a, ref, opts, "standard", (0, 2))
    v1 = evaluate_intruder(
        a,
        [ref],
        ["cut_off"],
        [2, 2],
        num_envs=2,
        learner_slots=2,
        burnin_ticks=4,
        window_ticks=8,
        top1_hold_ticks=3,
        seed=9,
        bootstrap_samples=10,
    )
    for k_v2, k_v1 in (("mass", "mass"), ("kills", "kills"), ("deaths", "deaths")):
        assert u["raw"][k_v2] == v1["per_world"][k_v1]
    assert u["raw"]["first_top1"] == v1["per_world"]["first_top1_tick"]


def test_seat_pairing_is_deterministic_and_candidate_independent(pols) -> None:  # type: ignore
    a, ref, c = pols
    opts = _opts()
    for leg in ("standard", "long", "dense"):
        ua = _unit(a, ref, opts, leg, (2, 4))
        uc = _unit(c, ref, opts, leg, (2, 4))
        assert ua["raw"]["seats"] == uc["raw"]["seats"]  # same seats replaced in every world
        assert ua["raw"] == _unit(a, ref, opts, leg, (2, 4))["raw"]  # deterministic
    # A block's worlds are the matching rows of the whole leg played at once.
    whole = _unit(a, ref, _opts(world_block=4), "dense", (0, 4))
    halves = [_unit(a, ref, opts, "dense", blk) for blk in ((0, 2), (2, 4))]
    assert whole["raw"]["seats"] == halves[0]["raw"]["seats"] + halves[1]["raw"]["seats"]
    # Legs use different worlds (seed streams), and dense plays the smaller arena.
    std, den = _unit(a, ref, opts, "standard", (2, 4)), _unit(a, ref, opts, "dense", (2, 4))
    assert std["reuse_key"]["game_config"]["arena_radius"] == 80.0
    assert den["reuse_key"]["game_config"]["arena_radius"] == 60.0
    assert (
        std["reuse_key"]["leg"]["world_seed_stream"] != den["reuse_key"]["leg"]["world_seed_stream"]
    )


def test_plan_order_and_dedupe() -> None:
    opts = _opts(legs=["standard", "dense"])
    plan = plan_units(["s1", "s2", "s1"], opts)
    assert plan == [
        ("standard", (0, 2), 0),
        ("standard", (0, 2), 1),
        ("standard", (2, 4), 0),
        ("standard", (2, 4), 1),
        ("dense", (0, 2), 0),
        ("dense", (0, 2), 1),
        ("dense", (2, 4), 0),
        ("dense", (2, 4), 1),
    ]
    assert unit_id("long", "ab" * 32, (64, 128)) == "cand_iv2_long_abababababababab_w0064-0128"


# ----------------------------------------------------------------- end to end and resume


def _run(pols, opts, **kw):  # type: ignore[no-untyped-def]
    a, ref, c = pols
    return run_intruder_v2_mode(
        [a, c], [ref], ["cut_off"], opts, learner_slots=2, seed=9, bootstrap_samples=50, **kw
    )


def test_all_three_legs_end_to_end(pols, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    res = _run(pols, _opts(baseline="cand_c"), output_dir=tmp_path)
    assert res["complete"] and res["units"] == {
        "planned": 12,
        "reused": 0,
        "computed": 12,
        "pending": 0,
    }
    assert len(list((tmp_path / "candidates").glob("cand_iv2_*.json.complete"))) == 12
    assert res["baseline"] == "cand_c"
    for leg, ticks in (("standard", (4, 8)), ("long", (4, 16)), ("dense", (4, 8))):
        body = res["legs"][leg]
        assert (
            body["complete"]
            and (body["spec"]["burnin_ticks"], body["spec"]["window_ticks"]) == ticks
        )
        for row in body["candidates"]:
            assert row["worlds"] == 4
            assert row["share_per_seat"] == pytest.approx(row["mass_share"] / (2 / 6), abs=1e-5)
            lo, hi = row["share_per_seat_ci95"]
            assert lo <= row["share_per_seat"] + 1e-6 and row["share_per_seat"] <= hi + 1e-6
            for k in (
                "kills_per_1k_agent_steps",
                "deaths_per_1k_agent_steps",
                "kill_death_ratio_smoothed",
            ):
                assert row[k] >= 0
            assert 0.0 <= row["top1_share_of_window_ticks"] <= 1.0
        (p,) = body["paired_vs_baseline"]
        assert (p["candidate"], p["baseline"], p["paired_worlds"]) == ("cand_a", "cand_c", 4)
        by = {r["label"]: r for r in body["candidates"]}
        assert p["delta_share_per_seat"] == pytest.approx(
            by["cand_a"]["share_per_seat"] - by["cand_c"]["share_per_seat"], abs=2e-6
        )
        assert body["field"]["as_seen_by"] == "cand_a"
    md = format_intruder_v2_markdown(res)
    assert "## dense" in md and "arena radius 60" in md and "cand_a - cand_c" in md


def test_resume_equals_uninterrupted(pols, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    opts = _opts()
    full = _run(pols, opts, output_dir=tmp_path / "full")
    part = _run(pols, _opts(unit_limit=5), output_dir=tmp_path / "s1")
    assert part["stopped_by"] == "unit_limit" and part["units"]["computed"] == 5
    assert not part["complete"] and part["legs"]["standard"]["complete"]
    assert [r["blocks_done"] for r in part["legs"]["long"]["candidates"]] == [1, 0]
    staged = {
        p.stem: p
        for p in (tmp_path / "s1" / "candidates").glob("cand_iv2_*.json")
        if Path(f"{p}.complete").is_file()
    }
    assert len(staged) == 5
    resumed = _run(pols, opts, output_dir=tmp_path / "s2", verified_units=staged)
    assert resumed["units"]["reused"] == 5 and resumed["units"]["computed"] == 7
    assert _strip(resumed) == _strip(full)

    # A cooperative stop between units leaves only whole units and an incomplete result.
    calls = {"n": 0}

    def stop() -> bool:
        calls["n"] += 1
        return calls["n"] > 3

    stopped = _run(pols, opts, should_stop=stop)
    assert stopped["aborted"] and stopped["units"]["computed"] < 12


def test_staged_unit_with_other_plan_is_refused(pols, tmp_path: Path) -> None:  # type: ignore
    _run(pols, _opts(unit_limit=1), output_dir=tmp_path / "s")
    staged = {p.stem: p for p in (tmp_path / "s" / "candidates").glob("cand_iv2_*.json")}
    with pytest.raises(ValueError, match="reuse key"):
        _run(pols, _opts(top1_hold_ticks=4), verified_units=staged)
    with pytest.raises(ValueError, match="do not belong"):
        _run(pols, _opts(legs=["dense"]), verified_units=staged)


def test_paired_stats_on_known_data() -> None:
    seats = np.array([[2, 4]] * 6)
    base = {"mass": np.array([[10, 30]] * 6), "seats": seats}
    cand = {
        "mass": np.array([[20, 20], [20, 20], [20, 20], [10, 30], [10, 30], [10, 30]]),
        "seats": seats,
    }
    p = paired_share_per_seat(cand, base, seed=1, bootstrap_samples=500)
    # pooled shares 0.375 vs 0.25 on a 1/3 parity: +0.375 share per seat.
    assert p["delta_share_per_seat"] == pytest.approx(0.375)
    assert p["mean_world_delta_share_per_seat"] == pytest.approx(0.375)
    lo, hi = p["mean_world_delta_paired_t_ci95"]
    assert lo < 0.375 < hi and lo > -0.5
    assert _t_quantile_975(5) == pytest.approx(2.5706, abs=5e-3)
    assert _t_quantile_975(127) == pytest.approx(1.9788, abs=1e-3)


def _staged(d: Path) -> dict[str, Path]:
    return {
        p.stem: p
        for p in (d / "candidates").glob("cand_iv2_*.json")
        if Path(f"{p}.complete").is_file() and Path(f"{p}.sha256").is_file()
    }


def test_three_sessions_resume_from_last_output_only(pols, tmp_path: Path) -> None:  # type: ignore
    """Each session's output holds every unit done so far (reused ones copied byte for byte), so
    session 3 resumes from session 2's output alone and equals an uninterrupted run."""
    full = _run(pols, _opts())
    s1, s2, s3 = (tmp_path / f"s{i}" for i in (1, 2, 3))
    _run(pols, _opts(unit_limit=4), output_dir=s1)
    _run(pols, _opts(unit_limit=4), output_dir=s2, verified_units=_staged(s1))
    got2 = _staged(s2)
    assert len(got2) == 8 and set(_staged(s1)) <= set(got2)
    for uid, p in _staged(s1).items():
        assert got2[uid].read_bytes() == p.read_bytes()
        assert Path(f"{got2[uid]}.sha256").read_text() == Path(f"{p}.sha256").read_text()
    last = _run(pols, _opts(), output_dir=s3, verified_units=got2)
    assert last["units"] == {"planned": 12, "reused": 8, "computed": 4, "pending": 0}
    assert len(_staged(s3)) == 12
    assert _strip(last) == _strip(full)


def test_duplicate_labels_refused_before_play(pols, tmp_path: Path) -> None:  # type: ignore
    a, ref, _ = pols
    with pytest.raises(ValueError, match="unique"):
        run_intruder_v2_mode(
            [a, a], [ref], ["cut_off"], _opts(), learner_slots=2, seed=9, output_dir=tmp_path
        )
    assert not (tmp_path / "candidates").exists()


def test_prior_kind_eval_candidates_only_for_intruder_v2(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from research.v3_ppo.prepare_prior import _effective_prior_kind

    def kind(mode_options: str | None, eval_mode: str = "intruder") -> str:
        o = SimpleNamespace(
            prior_kind="auto",
            mode="eval",
            wants_anchor=False,
            eval_mode=eval_mode,
            eval_mode_options=mode_options,
        )
        return _effective_prior_kind(o, tmp_path)  # type: ignore[arg-type]

    assert kind('{"seat_counts":[2,2]}') == "eval_pairs"  # v1 keeps its old path
    assert kind('{"version":1,"seat_counts":[2,2]}') == "eval_pairs"
    assert kind(json.dumps(_V2)) == "eval_candidates"
    assert kind(None, eval_mode="head-to-head") == "eval_pairs"


def test_arena_radius_override_reuse_key_validation_and_result_json(tmp_path: Path) -> None:
    """R=600 keeps r=600 unit reuse keys identical; r=425 passes only when --arena-radius is set."""
    from dataclasses import replace

    import torch

    from research.v3_ppo.arena_eval_common import validate_compatible_policies
    from research.v3_ppo.config import V3PPOConfig

    p600, _ = _make_tiny_light_checkpoint(
        tmp_path, name="c600", seed=11, num_snakes=6, arena_radius=600.0
    )
    r600, _ = _make_tiny_light_checkpoint(
        tmp_path, name="r600", seed=12, num_snakes=6, arena_radius=600.0
    )
    p425, _ = _make_tiny_light_checkpoint(
        tmp_path, name="c425", seed=13, num_snakes=6, arena_radius=425.0
    )
    cand_600 = load_eval_policy(p600, label="cand_600")
    ref_600 = load_eval_policy(r600, label="ref_600")
    cand_425 = load_eval_policy(p425, label="cand_425")
    opts = parse_intruder_options(
        {
            **_V2,
            "worlds": 2,
            "world_block": 1,
            "burnin_ticks": 2,
            "window_ticks": 4,
            "long_total_ticks": 8,
            "dense_arena_radius": 300.0,
        }
    )

    # 1. Mixed 425 / 600 fails without override, passes with arena_radius=600.0.
    with pytest.raises(ValueError, match="game_config differs"):
        validate_compatible_policies([cand_600, cand_425, ref_600])
    with pytest.raises(ValueError, match="game_config differs"):
        run_intruder_v2_mode(
            [cand_600, cand_425], [ref_600], ["cut_off"], opts, learner_slots=2, seed=9
        )
    overridden_base = validate_compatible_policies(
        [cand_600, cand_425, ref_600], arena_radius=600.0
    )
    assert overridden_base.arena_radius == 600.0 and overridden_base.num_snakes == 6

    # Non-radius differences (num_snakes, other game_config fields, obs_layout) still fail.
    p_snakes8, _ = _make_tiny_light_checkpoint(
        tmp_path, name="s8", seed=14, num_snakes=8, arena_radius=425.0
    )
    cand_s8 = load_eval_policy(p_snakes8, label="cand_s8")
    with pytest.raises(ValueError, match=r"differ in game_config\.num_snakes"):
        validate_compatible_policies([cand_600, cand_s8], arena_radius=600.0)

    bad_payload = torch.load(p425, map_location="cpu", weights_only=False)
    bad_cfg = V3PPOConfig.from_dict(bad_payload["config"])
    bad_payload["config"] = replace(
        bad_cfg, game_config=replace(bad_cfg.game_config, respawn_delay=10)
    ).to_dict()
    p_bad_game = tmp_path / "bad_game.pt"
    torch.save(bad_payload, p_bad_game)
    cand_bad_game = load_eval_policy(p_bad_game, label="bad_game")
    with pytest.raises(ValueError, match="game_config differs"):
        validate_compatible_policies([cand_600, cand_bad_game], arena_radius=600.0)

    # 2. When R equals existing base radius (600), unit_reuse_key is byte-identical across all legs.
    plain_base = validate_compatible_policies([cand_600, ref_600])
    for leg in ("standard", "long", "dense"):
        rk_plain = unit_reuse_key(
            opts=opts,
            leg=leg,
            block=(0, 1),
            base_game_cfg=plain_base,
            learner_slots=2,
            seed=9,
            candidate_sha256=cand_600.source_checkpoint_sha256,
            reference_sha256s=[ref_600.source_checkpoint_sha256],
            scripted=["cut_off"],
        )
        rk_override = unit_reuse_key(
            opts=opts,
            leg=leg,
            block=(0, 1),
            base_game_cfg=overridden_base,
            learner_slots=2,
            seed=9,
            candidate_sha256=cand_600.source_checkpoint_sha256,
            reference_sha256s=[ref_600.source_checkpoint_sha256],
            scripted=["cut_off"],
        )
        assert rk_override == rk_plain
        want_r = 300.0 if leg == "dense" else 600.0
        assert rk_override["game_config"]["arena_radius"] == want_r

    # 3. Prior r=600 units computed without --arena-radius are reused when --arena-radius 600 adds
    #    a 425-trained candidate, and result JSON records override + training radii honestly.
    prior_dir = tmp_path / "prior600"
    res_plain = run_intruder_v2_mode(
        [cand_600],
        [ref_600],
        ["cut_off"],
        opts,
        learner_slots=2,
        seed=9,
        bootstrap_samples=10,
        output_dir=prior_dir,
    )
    assert "eval_world" not in res_plain
    assert "arena_radius" not in res_plain["intruder_options"]
    assert "reference_training_arena_radii" not in res_plain
    assert res_plain["legs"]["standard"]["spec"]["arena_radius"] is None
    assert "training_arena_radius" not in res_plain["candidates"][0]

    res_ov = run_intruder_v2_mode(
        [cand_600, cand_425],
        [ref_600],
        ["cut_off"],
        opts,
        learner_slots=2,
        seed=9,
        bootstrap_samples=10,
        verified_units=_staged(prior_dir),
        arena_radius=600.0,
    )
    assert res_ov["units"] == {"planned": 12, "reused": 6, "computed": 6, "pending": 0}
    assert "arena_radius" not in res_ov["intruder_options"]
    assert parse_intruder_options(res_ov["intruder_options"]) == opts
    assert res_ov["eval_world"] == {"arena_radius": 600.0}
    assert res_ov["legs"]["standard"]["spec"]["arena_radius"] == 600.0
    assert res_ov["legs"]["long"]["spec"]["arena_radius"] == 600.0
    assert res_ov["legs"]["dense"]["spec"]["arena_radius"] == 300.0
    assert {c["label"]: c["training_arena_radius"] for c in res_ov["candidates"]} == {
        "cand_600": 600.0,
        "cand_425": 425.0,
    }
    assert res_ov["reference_training_arena_radii"] == {"ref_600": 600.0}
    for leg in ("standard", "long", "dense"):
        leg_radii = {
            c["label"]: c["training_arena_radius"] for c in res_ov["legs"][leg]["candidates"]
        }
        assert leg_radii == {"cand_600": 600.0, "cand_425": 425.0}
    md = format_intruder_v2_markdown(res_ov)
    assert "Arena radius override:" in md and "r=425" in md and "arena radius 300" in md

    # v1 intruder mode also keeps intruder_options round-trippable and records mixed ref radii.
    from research.v3_ppo.intruder_eval import run_intruder_mode

    v1_opts = parse_intruder_options({"seat_counts": [1, 1, 2], "top1_hold_ticks": 5})
    v1_res = run_intruder_mode(
        [cand_600],
        [ref_600, cand_425],
        ["cut_off"],
        v1_opts,
        num_envs=1,
        learner_slots=2,
        burnin_ticks=2,
        window_ticks=4,
        seed=9,
        bootstrap_samples=10,
        arena_radius=600.0,
    )
    assert "arena_radius" not in v1_res["intruder_options"]
    assert parse_intruder_options(v1_res["intruder_options"]) == v1_opts
    assert v1_res["eval_world"] == {"arena_radius": 600.0}
    assert v1_res["candidate_training_arena_radii"] == {"cand_600": 600.0}
    assert v1_res["reference_training_arena_radii"] == {"ref_600": 600.0, "cand_425": 425.0}
