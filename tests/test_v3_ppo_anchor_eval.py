"""Fast hermetic tests for anchor evaluation, stronger scripted opponents, and configurable eval."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from research.arena_ppo.runtime import sha256_file
from research.colab_cli import canary as colab_canary
from research.colab_cli import schema as colab_schema
from research.colab_cli import supervisor as colab_supervisor
from research.game_v3.config import NUM_ACTIONS, NUM_TURN_LEVELS, GameV3Config
from research.game_v3.scripted import food_seeking_actions
from research.game_v3.sim import GameV3Sim
from research.v3_ppo import anchor_eval as anchor_eval_mod
from research.v3_ppo.anchor_combine import combine_anchor_results
from research.v3_ppo.anchor_combine import main as anchor_combine_main
from research.v3_ppo.anchor_eval import (
    DEFAULT_ANCHOR_BURNIN_TICKS,
    DEFAULT_ANCHOR_LEARNER_SLOTS,
    DEFAULT_ANCHOR_NUM_ENVS,
    DEFAULT_ANCHOR_SCRIPTED_OPPONENTS,
    DEFAULT_ANCHOR_WINDOW_TICKS,
    V3_ANCHOR_EVAL_SCHEMA,
    _compute_pairwise_anchor_comparisons,
    _summarize_single_anchor_candidate,
    build_anchor_seat_assignment,
    candidate_unit_id,
    evaluate_anchor,
    format_anchor_markdown,
    parse_anchor_scripted_opponents,
)
from research.v3_ppo.arena_eval import (
    DEFAULT_EVAL_SEED,
    V3_WEIGHTS_ONLY_EVAL_BUNDLE_SCHEMA,
    load_eval_policy,
    load_eval_policy_bundle,
)
from research.v3_ppo.arena_eval import main as arena_eval_main
from research.v3_ppo.config import (
    DEFAULT_TRAIN_EVAL_OPPONENTS,
    V3_PPO_NAMESPACE,
    V3PPOConfig,
    assert_resume_config_compatible,
    extract_eval_policy_config_dict,
    extract_recipe_dict,
    obs_layout_from_game_config,
    recipe_overrides_from_default,
)
from research.v3_ppo.eval import _SimWorldSlice, evaluate_policy
from research.v3_ppo.job import build_arg_parser as build_train_arg_parser
from research.v3_ppo.job import resolve_effective_train_config
from research.v3_ppo.net import EgoMultiScaleNet, EgoMultiScaleNetConfig
from research.v3_ppo.prepare import (
    ROOT,
    _estimate_anchor_ms_per_tick,
    _train_eval_cost_scale_vs_default,
    prepare_v3_ppo_packet,
)
from research.v3_ppo.scripted_opponents import (
    SCRIPTED_OPPONENT_REGISTRY,
    TACTICAL_SCRIPTED_OPPONENTS,
    ambusher_actions,
    coiler_actions,
    corpse_vulture_actions,
    cut_off_actions,
    head_evader_actions,
    scripted_multi_opponent_actions,
    wall_pincher_actions,
)
from research.v3_ppo.trainer import seed_everything
from tests.test_v3_ppo_arena_eval import (
    _make_tiny_light_checkpoint,
    _strip_wall_times,
    _write_synthetic_light_checkpoint_fast,
)
from tests.test_v3_ppo_packet import _build_synthetic_canary_receipt
from tools.ops import dispatch as ops_dispatch


def _strip_anchor_nondeterministic_fields(
    cand_entry: dict[str, Any], *, strip_label: bool = False
) -> dict[str, Any]:
    """Strip wall-clock and input-order index fields to compare candidate results bit-for-bit."""
    cleaned = dict(_strip_wall_times(cand_entry))
    cleaned.pop("ms_per_tick", None)
    cleaned.pop("candidate_index", None)
    cleaned.pop("policy", None)
    if strip_label:
        cleaned.pop("label", None)
    return cleaned


def test_scripted_opponents_batched_slice_parity_and_beat_food_seeking() -> None:
    """`head_evader` and `cut_off` have zero host syncs, match slices, and beat `food_seeking`."""
    src_path = ROOT / "research" / "v3_ppo" / "scripted_opponents.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    forbidden_sync_attrs = {"item", "tolist", "numpy", "cpu"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            msg = f"Forbidden sync .{node.func.attr}() at line {node.lineno}"
            assert node.func.attr not in forbidden_sync_attrs, msg

    cfg = GameV3Config(arena_radius=150.0, num_snakes=12)
    sim_a = GameV3Sim(cfg, num_envs=4, device="cpu", seeds=[12345 + i for i in range(4)])
    sim_b = GameV3Sim(cfg, num_envs=4, device="cpu", seeds=[12345 + i for i in range(4)])
    for _ in range(12):
        sim_a.step(food_seeking_actions(sim_a))
        sim_b.step(food_seeking_actions(sim_b))

    for fn in (head_evader_actions, cut_off_actions):
        act_full_1 = fn(sim_a)
        act_full_2 = fn(sim_b)
        assert act_full_1.shape == (4, 12)
        assert int(act_full_1.min().item()) >= 0
        assert int(act_full_1.max().item()) < NUM_ACTIONS
        assert torch.equal(act_full_1, act_full_2)

        sliced_parts = [
            fn(_SimWorldSlice(sim_a, 0, 2)),  # type: ignore[arg-type]
            fn(_SimWorldSlice(sim_a, 2, 4)),  # type: ignore[arg-type]
        ]
        assert torch.equal(act_full_1, torch.cat(sliced_parts, dim=0))

    # Head-to-head mixed-world test vs food_seeking in a dense arena (6v6 rotated across 4 worlds).
    h2h_cfg = GameV3Config(arena_radius=160.0, num_snakes=12)
    for opp_name, opp_fn in (("head_evader", head_evader_actions), ("cut_off", cut_off_actions)):
        sim = GameV3Sim(h2h_cfg, num_envs=4, device="cpu", seeds=[20261113 + i for i in range(4)])
        mask_strong = torch.zeros((4, 12), dtype=torch.bool)
        mask_strong[0::2, :6] = True
        mask_strong[1::2, 6:] = True
        strong_kills = 0
        food_kills = 0
        strong_deaths = 0
        food_deaths = 0
        strong_len_sum = 0
        food_len_sum = 0
        for t in range(360):
            act_s = opp_fn(sim)
            act_f = food_seeking_actions(sim)
            actions = torch.where(mask_strong, act_s, act_f)
            info = sim.step(actions)
            if t >= 60:
                died = info.died
                ks = info.killer_id
                strong_deaths += int((died & mask_strong).sum().item())
                food_deaths += int((died & (~mask_strong)).sum().item())
                valid_k = died & (ks >= 0) & (ks < 12)
                if bool(valid_k.any().item()):
                    killer_is_strong = torch.gather(mask_strong, 1, ks.clamp(0, 11).to(torch.int64))
                    strong_kills += int((valid_k & (~mask_strong) & killer_is_strong).sum().item())
                    food_kills += int((valid_k & mask_strong & (~killer_is_strong)).sum().item())
                alive = sim.alive
                lengths = sim.length.to(torch.int64)
                strong_len_sum += int(lengths[alive & mask_strong].sum().item())
                food_len_sum += int(lengths[alive & (~mask_strong)].sum().item())

        assert strong_kills > food_kills, f"{opp_name} kills {strong_kills} <= {food_kills}"
        assert strong_deaths < food_deaths, f"{opp_name} deaths {strong_deaths} >= {food_deaths}"
        assert strong_len_sum > food_len_sum, f"{opp_name} mass {strong_len_sum} <= {food_len_sum}"


def test_anchor_eval_cpu_determinism_and_candidate_independence(tmp_path: Path) -> None:
    """CPU anchor eval is deterministic and candidate X's score matches alone vs with others."""
    assert DEFAULT_ANCHOR_NUM_ENVS == 24
    assert DEFAULT_ANCHOR_BURNIN_TICKS == 1500
    assert DEFAULT_ANCHOR_WINDOW_TICKS == 6000
    assert DEFAULT_ANCHOR_LEARNER_SLOTS == 8
    assert DEFAULT_ANCHOR_SCRIPTED_OPPONENTS == ("cut_off", "head_evader")
    assert parse_anchor_scripted_opponents("none") == ()

    seat_a = build_anchor_seat_assignment(4, 6, 2, 3, seed=999, device="cpu")
    seat_b = build_anchor_seat_assignment(4, 6, 2, 3, seed=999, device="cpu")
    assert torch.equal(seat_a, seat_b)
    assert torch.all((seat_a == 0).sum(dim=1) == 2)

    ckpt_y, _ = _make_tiny_light_checkpoint(
        tmp_path, name="cand_y", net_size="S", seed=101, arena_radius=75.0, num_snakes=6
    )
    ckpt_x, _ = _make_tiny_light_checkpoint(
        tmp_path, name="cand_x", net_size="S", seed=202, arena_radius=75.0, num_snakes=6
    )
    ckpt_z, _ = _make_tiny_light_checkpoint(
        tmp_path, name="cand_z", net_size="M", seed=303, arena_radius=75.0, num_snakes=6
    )
    ckpt_ref_s, _ = _make_tiny_light_checkpoint(
        tmp_path, name="ref_s", net_size="S", seed=404, arena_radius=75.0, num_snakes=6
    )
    ckpt_ref_m, _ = _make_tiny_light_checkpoint(
        tmp_path, name="ref_m", net_size="M", seed=505, arena_radius=75.0, num_snakes=6
    )

    pol_y = load_eval_policy(ckpt_y, label="cand_y", device="cpu")
    pol_x = load_eval_policy(ckpt_x, label="cand_x", device="cpu")
    pol_z = load_eval_policy(ckpt_z, label="cand_z", device="cpu")
    ref_s = load_eval_policy(ckpt_ref_s, label="ref_s", device="cpu")
    ref_m = load_eval_policy(ckpt_ref_m, label="ref_m", device="cpu")
    y_orig_sha = sha256_file(ckpt_y)
    x_orig_sha = sha256_file(ckpt_x)
    z_orig_sha = sha256_file(ckpt_z)

    # Evaluate X alone twice with the same seed (stochastic sampling) over 50+300 ticks -> identical
    solo_1 = evaluate_anchor(
        [pol_x],
        [ref_s, ref_m],
        scripted_opponents=("cut_off", "head_evader"),
        num_envs=3,
        learner_slots=2,
        burnin_ticks=50,
        window_ticks=300,
        greedy=False,
        seed=20261113,
        bootstrap_samples=200,
    )
    solo_2 = evaluate_anchor(
        [pol_x],
        [ref_s, ref_m],
        scripted_opponents=("cut_off", "head_evader"),
        num_envs=3,
        learner_slots=2,
        burnin_ticks=50,
        window_ticks=300,
        greedy=False,
        seed=20261113,
        bootstrap_samples=200,
    )
    solo_diff_seed = evaluate_anchor(
        [pol_x],
        [ref_s, ref_m],
        scripted_opponents=("cut_off", "head_evader"),
        num_envs=3,
        learner_slots=2,
        burnin_ticks=50,
        window_ticks=300,
        greedy=False,
        seed=20261114,
        bootstrap_samples=200,
    )
    assert solo_1["schema"] == V3_ANCHOR_EVAL_SCHEMA
    assert x_orig_sha in solo_1["results_by_sha256"]
    stripped_solo_1 = _strip_anchor_nondeterministic_fields(solo_1["results_by_sha256"][x_orig_sha])
    stripped_solo_2 = _strip_anchor_nondeterministic_fields(solo_2["results_by_sha256"][x_orig_sha])
    stripped_diff_seed = _strip_anchor_nondeterministic_fields(
        solo_diff_seed["results_by_sha256"][x_orig_sha]
    )
    assert stripped_solo_1 == stripped_solo_2
    assert stripped_solo_1 != stripped_diff_seed
    assert (
        solo_1["results_by_sha256"][x_orig_sha]["metrics"]["time_averaged_length"],
        solo_1["results_by_sha256"][x_orig_sha]["metrics"]["acted_agent_steps"],
    ) != (
        solo_diff_seed["results_by_sha256"][x_orig_sha]["metrics"]["time_averaged_length"],
        solo_diff_seed["results_by_sha256"][x_orig_sha]["metrics"]["acted_agent_steps"],
    )

    # Evaluate [Z, Y, X] in reverse order -> all 3 candidates differ AND X is bit-identical to solo!
    batch_res = evaluate_anchor(
        [pol_z, pol_y, pol_x],
        [ref_s, ref_m],
        scripted_opponents=("cut_off", "head_evader"),
        num_envs=3,
        learner_slots=2,
        burnin_ticks=50,
        window_ticks=300,
        greedy=False,
        seed=20261113,
        bootstrap_samples=200,
    )
    assert set(batch_res["results_by_sha256"].keys()) == {y_orig_sha, x_orig_sha, z_orig_sha}
    stripped_x = _strip_anchor_nondeterministic_fields(batch_res["results_by_sha256"][x_orig_sha])
    stripped_y = _strip_anchor_nondeterministic_fields(batch_res["results_by_sha256"][y_orig_sha])
    stripped_z = _strip_anchor_nondeterministic_fields(batch_res["results_by_sha256"][z_orig_sha])
    assert stripped_x != stripped_y
    assert stripped_x != stripped_z
    assert stripped_y != stripped_z
    assert (
        stripped_x["metrics"]["time_averaged_length"]
        != stripped_y["metrics"]["time_averaged_length"]
    )
    assert (
        stripped_x["metrics"]["time_averaged_length"]
        != stripped_z["metrics"]["time_averaged_length"]
    )
    assert (
        stripped_y["metrics"]["time_averaged_length"]
        != stripped_z["metrics"]["time_averaged_length"]
    )
    assert stripped_x == stripped_solo_1

    def _collect_all_keys(obj: Any) -> set[str]:
        found: set[str] = set()
        if isinstance(obj, dict):
            for k, v in obj.items():
                found.add(str(k))
                found |= _collect_all_keys(v)
        elif isinstance(obj, list):
            for item in obj:
                found |= _collect_all_keys(item)
        return found

    all_keys = _collect_all_keys(batch_res)
    assert not any("binomial" in k for k in all_keys)
    assert not any("final_survivor" in k or "final_survival" in k for k in all_keys)

    # Check metric conservation, friendly-fire exclusion, (K+0.5)/(D+0.5), and CI bounds
    for cand_row in batch_res["candidates"]:
        m = cand_row["metrics"]
        opp_deaths = sum(int(o["candidate_deaths_from"]) for o in cand_row["by_opponent"])
        ff_deaths = int(cand_row["non_opponent_deaths"]["candidate_friendly_fire"]["deaths"])
        wall_deaths = int(cand_row["non_opponent_deaths"]["wall"]["deaths"])
        assert opp_deaths == int(m["deaths_by_opponent"]) == int(m["kill_death_ratio_deaths"])
        assert ff_deaths == int(m["friendly_fire_deaths_and_kills"])
        assert opp_deaths + ff_deaths + wall_deaths == int(m["deaths"])

        opp_kills = sum(int(o["candidate_kills_against"]) for o in cand_row["by_opponent"])
        ff_kills = int(cand_row["non_opponent_deaths"]["candidate_friendly_fire"]["kills"])
        assert ff_kills == ff_deaths
        assert opp_kills == int(m["kills"]) == int(m["kill_death_ratio_kills"])
        assert m["kill_death_ratio"] == round((opp_kills + 0.5) / (opp_deaths + 0.5), 4)

        for opp_row in cand_row["by_opponent"]:
            ok = int(opp_row["candidate_kills_against"])
            od = int(opp_row["candidate_deaths_from"])
            assert opp_row["kill_death_ratio_kills"] == ok
            assert opp_row["kill_death_ratio_deaths"] == od
            assert opp_row["kill_death_ratio"] == round((ok + 0.5) / (od + 0.5), 4)

        lo_len, hi_len = m["time_averaged_length_ci95"]
        assert lo_len <= m["time_averaged_length"] <= hi_len
        lo_alive, hi_alive = m["alive_at_end_rate_ci95"]
        assert 0.0 <= lo_alive <= m["alive_at_end_rate"] <= hi_alive <= 1.0
        lo_alen, hi_alen = m["alive_at_end_length_ci95"]
        assert lo_alen <= m["alive_at_end_length"] <= hi_alen

    # Direct synthetic check for (K+0.5)/(D+0.5) when D > 0 (point & bootstrap) + FF exclusion
    kill_mat_syn = np.zeros((2, 2, 3), dtype=np.int64)
    # World 0: 2 kills vs opp, 1 death from opp, 3 friendly-fire, 2 wall
    kill_mat_syn[0, 1, 0] = 2
    kill_mat_syn[0, 0, 1] = 1
    kill_mat_syn[0, 0, 0] = 3
    kill_mat_syn[0, 0, 2] = 2
    # World 1: 1 kill vs opp, 1 death from opp, 1 friendly-fire, 3 wall
    kill_mat_syn[1, 1, 0] = 1
    kill_mat_syn[1, 0, 1] = 1
    kill_mat_syn[1, 0, 0] = 1
    kill_mat_syn[1, 0, 2] = 3
    syn_summary = _summarize_single_anchor_candidate(
        candidate=pol_x,
        references=[],
        scripted_opponents=("cut_off",),
        game_cfg=GameV3Config(arena_radius=75.0, num_snakes=6),
        num_envs=2,
        learner_slots=2,
        burnin_ticks=0,
        window_ticks=100,
        greedy=True,
        seed=42,
        bootstrap_samples=500,
        wall_seconds=0.1,
        seats_per_world_np=np.array([[2, 4], [2, 4]], dtype=np.int64),
        acted_np=np.array([[200, 400], [200, 400]], dtype=np.int64),
        surv_ticks_np=np.array([[194, 398], [195, 399]], dtype=np.int64),
        surv_len_np=np.array([[2200, 4400], [2100, 4300]], dtype=np.int64),
        deaths_np=np.array([[6, 2], [5, 1]], dtype=np.int64),
        kills_np=np.array([[2, 1], [1, 1]], dtype=np.int64),
        alive_at_end_np=np.array([[2, 4], [1, 4]], dtype=np.int64),
        final_mass_np=np.array([[28, 48], [15, 44]], dtype=np.int64),
        kill_mat_np=kill_mat_syn,
    )
    sm = syn_summary["metrics"]
    assert sm["kills"] == 3
    assert sm["deaths_by_opponent"] == 2
    assert sm["friendly_fire_deaths_and_kills"] == 4
    assert sm["wall_deaths"] == 5
    assert sm["deaths"] == 11
    assert sm["kill_death_ratio_kills"] == 3
    assert sm["kill_death_ratio_deaths"] == 2
    assert sm["kill_death_ratio"] == 1.4  # (3+0.5)/(2+0.5)=1.4, NOT unsmoothed 3/2=1.5
    assert sm["kill_death_ratio_ci95"] == [1.0, 1.8]  # bootstrap (4+0.5)/(2+0.5)=1.8, NOT 4/2=2.0
    assert sm["alive_at_end"] == 3
    assert sm["alive_at_end_length"] == round(43.0 / 3.0, 4)

    md = format_anchor_markdown(batch_res)
    assert "Anchor Evaluation Report" in md
    assert "Alive at End" in md
    assert "Length of Seats Alive at End [95% CI]" in md
    assert "Final Surv" not in md
    assert "binomial" not in md.lower()
    assert "`cand_x`" in md
    assert "`ref_m`" in md


def test_anchor_bundle_dedup_hash_check_and_verified_continuation(tmp_path: Path) -> None:
    """Bundle deduplicates shared policies, checks per-policy SHA256, and skips verified units."""
    ckpt_a, _ = _make_tiny_light_checkpoint(
        tmp_path, name="pol_a", net_size="S", seed=11, arena_radius=70.0, num_snakes=6
    )
    ckpt_b, _ = _make_tiny_light_checkpoint(
        tmp_path, name="pol_b", net_size="M", seed=22, arena_radius=70.0, num_snakes=6
    )
    ckpt_shared, _ = _make_tiny_light_checkpoint(
        tmp_path, name="pol_shared", net_size="S", seed=33, arena_radius=70.0, num_snakes=6
    )
    orig_sha_a = sha256_file(ckpt_a)
    orig_sha_b = sha256_file(ckpt_b)
    orig_sha_shared = sha256_file(ckpt_shared)

    # ckpt_shared appears in BOTH candidates and references -> staged once in bundle!
    pkt_1 = tmp_path / "pkt_anchor_attempt1"
    out_1 = tmp_path / "out_anchor_attempt1"
    prep_1 = prepare_v3_ppo_packet(
        pkt_1,
        commit="HEAD",
        mode="eval",
        gpu="L4",
        eval_mode="anchor",
        eval_candidates=(ckpt_a, ckpt_b, ckpt_shared),
        eval_references=(ckpt_shared,),
        anchor_scripted="cut_off,head_evader",
        num_envs=2,
        learner_slots=2,
        eval_burnin_ticks=6,
        eval_window_ticks=18,
        assume_ms_per_tick=20.0,
        allow_missing_canary_receipt=True,
        output_dir=out_1,
        allow_unmerged_commit=True,
    )
    ledger_1 = json.loads((pkt_1 / "inputs" / "verified-ledger.json").read_text(encoding="utf-8"))
    # 3 distinct checkpoints staged once in policies_bundle.eval.pt
    assert len(ledger_1["eval_policies"]) == 3
    assert ledger_1["anchor_eval"]["candidate_bundle_indices"] == [0, 1, 2]
    assert ledger_1["anchor_eval"]["reference_bundle_indices"] == [2]
    assert prep_1["eval_plan"]["staged_inputs_file_count"] == 2

    # Tamper detection on per-policy policy_sha256 inside bundle
    bundle_path = pkt_1 / "inputs" / "policies_bundle.eval.pt"
    tampered_entries = [dict(e) for e in ledger_1["eval_policies"]]
    tampered_entries[0]["policy_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="policy_sha256 mismatch"):
        load_eval_policy_bundle(
            bundle_path,
            device="cpu",
            expected_bundle_sha256=ledger_1["eval_policy_bundle"]["sha256"],
            expected_policies=tampered_entries,
        )

    # Execute attempt 1 via CLI using --input-dir and --ledger
    rc_1 = arena_eval_main(
        [
            "--input-dir",
            str(pkt_1 / "inputs"),
            "--ledger",
            str(pkt_1 / "inputs" / "verified-ledger.json"),
            "--num-envs",
            "2",
            "--learner-slots",
            "2",
            "--burnin-ticks",
            "6",
            "--window-ticks",
            "18",
            "--bootstrap-samples",
            "100",
            "--device",
            "cpu",
            "--output-dir",
            str(out_1),
        ]
    )
    assert rc_1 == 0
    res_1 = json.loads((out_1 / "eval_result.json").read_text(encoding="utf-8"))
    assert set(res_1["results_by_sha256"].keys()) == {orig_sha_a, orig_sha_b, orig_sha_shared}
    assert res_1["eval_config"]["num_candidates_completed"] == 3
    assert res_1["eval_config"]["num_candidates_reused"] == 0

    # Simulate interrupted run where 2 of 3 candidate units completed with sidecars.
    partial_prior = tmp_path / "prior_partial_out"
    (partial_prior / "candidates").mkdir(parents=True)
    kept_uids = [candidate_unit_id(orig_sha_a), candidate_unit_id(orig_sha_b)]
    for uid in kept_uids:
        for suffix in (".json", ".json.sha256", ".json.complete"):
            shutil.copy2(
                out_1 / "candidates" / f"{uid}{suffix}",
                partial_prior / "candidates" / f"{uid}{suffix}",
            )

    # Refuses continuation if anchor settings (e.g. window_ticks or scripted opponents) changed!
    with pytest.raises(ValueError, match="reuse-key mismatch"):
        prepare_v3_ppo_packet(
            tmp_path / "pkt_anchor_bad_window",
            commit="HEAD",
            mode="eval",
            gpu="L4",
            eval_mode="anchor",
            eval_candidates=(ckpt_a, ckpt_b, ckpt_shared),
            eval_references=(ckpt_shared,),
            anchor_scripted="cut_off,head_evader",
            num_envs=2,
            learner_slots=2,
            eval_burnin_ticks=6,
            eval_window_ticks=24,
            prior_output_dir=partial_prior,
            assume_ms_per_tick=20.0,
            allow_missing_canary_receipt=True,
            output_dir=tmp_path / "out_anchor_bad_window",
            allow_unmerged_commit=True,
        )

    # Valid continuation stages the 2 verified candidate units, skips them, and matches attempt 1!
    pkt_2 = tmp_path / "pkt_anchor_attempt2"
    out_2 = tmp_path / "out_anchor_attempt2"
    prep_2 = prepare_v3_ppo_packet(
        pkt_2,
        commit="HEAD",
        mode="eval",
        gpu="L4",
        eval_mode="anchor",
        eval_candidates=(ckpt_a, ckpt_b, ckpt_shared),
        eval_references=(ckpt_shared,),
        anchor_scripted="cut_off,head_evader",
        num_envs=2,
        learner_slots=2,
        eval_burnin_ticks=6,
        eval_window_ticks=18,
        prior_output_dir=partial_prior,
        assume_ms_per_tick=20.0,
        allow_missing_canary_receipt=True,
        attempt="attempt-02",
        output_dir=out_2,
        allow_unmerged_commit=True,
    )
    assert prep_2["eval_plan"]["reused_candidates"] == 2
    assert prep_2["eval_plan"]["remaining_candidates"] == 1

    rc_2 = arena_eval_main(
        [
            "--input-dir",
            str(pkt_2 / "inputs"),
            "--ledger",
            str(pkt_2 / "inputs" / "verified-ledger.json"),
            "--num-envs",
            "2",
            "--learner-slots",
            "2",
            "--burnin-ticks",
            "6",
            "--window-ticks",
            "18",
            "--bootstrap-samples",
            "100",
            "--device",
            "cpu",
            "--output-dir",
            str(out_2),
        ]
    )
    assert rc_2 == 0
    res_2 = json.loads((out_2 / "eval_result.json").read_text(encoding="utf-8"))
    assert res_2["eval_config"]["num_candidates_reused"] == 2
    assert res_2["eval_config"]["num_candidates_computed"] == 1
    for sha_k in (orig_sha_a, orig_sha_b, orig_sha_shared):
        assert _strip_anchor_nondeterministic_fields(
            res_2["results_by_sha256"][sha_k]
        ) == _strip_anchor_nondeterministic_fields(res_1["results_by_sha256"][sha_k])


def test_prepare_anchor_capacity_print_60min_refusal_and_canary_binding(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`prepare` prints all-S/all-M capacity, refuses >60m packets, and binds canary."""
    base_s = _write_synthetic_light_checkpoint_fast(
        tmp_path / "base_s" / "light_u0000100.pt", net_size="S", seed=4100
    )
    base_m = _write_synthetic_light_checkpoint_fast(
        tmp_path / "base_m" / "light_u0000100.pt", net_size="M", seed=4200
    )
    cands_s: list[Path] = []
    for idx in range(9):
        p = tmp_path / f"run_cand_s_{idx:02d}" / "checkpoints" / "light_u0000100.pt"
        p.parent.mkdir(parents=True)
        shutil.copyfile(base_s, p)
        # Ensure distinct SHA-256 per candidate by re-saving with distinct step counter if needed;
        # note identical copies deduplicate unless distinct files, so mutate 1 metadata int:
        payload = torch.load(p, map_location="cpu", weights_only=False)
        payload["updates_completed"] = 100 + idx
        payload["counters"]["updates_completed"] = 100 + idx
        torch.save(payload, p)
        cands_s.append(p)

    refs_m: list[Path] = []
    for idx in range(2):
        p = tmp_path / f"run_ref_m_{idx:02d}" / "checkpoints" / "light_u0000100.pt"
        p.parent.mkdir(parents=True)
        payload = torch.load(base_m, map_location="cpu", weights_only=False)
        payload["updates_completed"] = 200 + idx
        payload["counters"]["updates_completed"] = 200 + idx
        torch.save(payload, p)
        refs_m.append(p)

    # 1. 4 S candidates + 2 M references at default 7,500 ticks > calibrated 60.0 min -> REFUSED!
    capsys.readouterr()
    with pytest.raises(ValueError, match=r"at most 2 candidates fit 60\.0 min"):
        prepare_v3_ppo_packet(
            tmp_path / "pkt_anchor_4s_refused",
            commit="HEAD",
            mode="eval",
            gpu="L4",
            eval_mode="anchor",
            eval_candidates=cands_s[:4],
            eval_references=refs_m,
            allow_missing_canary_receipt=True,
            output_dir=tmp_path / "out_anchor_4s_refused",
            allow_unmerged_commit=True,
        )
    err_refused = capsys.readouterr().err
    assert "V3_PPO_ANCHOR_CAPACITY" in err_refused
    assert "all_small_at_defaults=" in err_refused
    assert "all_medium_at_defaults=" in err_refused
    assert "fit_by_worlds(24w=" in err_refused
    assert "48w=" in err_refused
    assert "64w=" in err_refused

    # 1b. 2 S candidates + 2 M references at defaults SUCCEEDS and reports 24/48/64w capacity!
    ok_2s = prepare_v3_ppo_packet(
        tmp_path / "pkt_anchor_2s_ok",
        commit="HEAD",
        mode="eval",
        gpu="L4",
        eval_mode="anchor",
        eval_candidates=cands_s[:2],
        eval_references=refs_m,
        allow_missing_canary_receipt=True,
        output_dir=tmp_path / "out_anchor_2s_ok",
        allow_unmerged_commit=True,
    )
    cap_obj = ok_2s["anchor_capacity"]
    assert cap_obj["all_small_at_defaults_with_2S_references"]["fit_effective"] == 3
    assert cap_obj["all_medium_at_defaults_with_2M_references"]["fit_effective"] == 2
    assert cap_obj["by_worlds"]["24"]["small_with_2S_references"]["fit_effective"] == 3
    assert cap_obj["by_worlds"]["48"]["small_with_2S_references"]["fit_effective"] == 2
    assert cap_obj["by_worlds"]["48"]["medium_with_2M_references"]["fit_effective"] == 1
    assert cap_obj["by_worlds"]["64"]["small_with_2S_references"]["fit_effective"] == 1
    assert cap_obj["by_worlds"]["64"]["medium_with_2M_references"]["fit_effective"] == 1

    # 2. Full canary -> receipt -> eval job binding for anchor mode:
    tiny_c1, _ = _make_tiny_light_checkpoint(
        tmp_path, name="tc1", net_size="S", seed=61, arena_radius=60.0, num_snakes=6
    )
    tiny_c2, _ = _make_tiny_light_checkpoint(
        tmp_path, name="tc2", net_size="S", seed=62, arena_radius=60.0, num_snakes=6
    )
    tiny_rm, _ = _make_tiny_light_checkpoint(
        tmp_path, name="trm", net_size="M", seed=63, arena_radius=60.0, num_snakes=6
    )

    capsys.readouterr()
    canary_pkt = prepare_v3_ppo_packet(
        tmp_path / "pkt_canary_anchor",
        commit="HEAD",
        mode="canary",
        gpu="L4",
        eval_mode="anchor",
        eval_candidates=(tiny_c1, tiny_c2),
        eval_references=(tiny_rm,),
        learner_slots=2,
        output_dir=tmp_path / "out_canary_anchor",
        allow_unmerged_commit=True,
    )
    canary_mf = json.loads(Path(canary_pkt["manifest_path"]).read_text(encoding="utf-8"))
    colab_schema.validate_manifest(canary_mf)
    ops_dispatch.require_resume_policy(canary_mf)
    colab_supervisor.validate(canary_mf)
    colab_canary.check(canary_mf, ROOT)

    rcpt_path = _build_synthetic_canary_receipt(canary_mf, "L4")
    smoke_checks = json.loads(
        (Path(canary_mf["output_dir"]) / "exports" / "canary_checks.json").read_text(
            encoding="utf-8"
        )
    )
    assert smoke_checks["eval_canary_smoke"]["smoke_mode"] == "anchor"

    capsys.readouterr()
    eval_pkt = prepare_v3_ppo_packet(
        tmp_path / "pkt_eval_anchor_bound",
        commit="HEAD",
        mode="eval",
        gpu="L4",
        eval_mode="anchor",
        eval_candidates=(tiny_c1, tiny_c2),
        eval_references=(tiny_rm,),
        learner_slots=2,
        eval_burnin_ticks=20,
        eval_window_ticks=60,
        canary_receipt=rcpt_path,
        output_dir=tmp_path / "out_eval_anchor_bound",
        allow_unmerged_commit=True,
    )
    err_ok = capsys.readouterr().err
    assert "V3_PPO_ANCHOR_CAPACITY" in err_ok
    assert "all_small_at_defaults=" in err_ok
    assert "all_medium_at_defaults=" in err_ok

    eval_mf = json.loads(Path(eval_pkt["manifest_path"]).read_text(encoding="utf-8"))
    assert eval_mf["env"]["V3_PPO_EVAL_MODE"] == "anchor"
    assert eval_mf["env"]["V3_PPO_ANCHOR_SCRIPTED"] == "cut_off,head_evader"
    colab_schema.validate_manifest(eval_mf)
    ops_dispatch.require_resume_policy(eval_mf)
    colab_supervisor.validate(eval_mf)
    colab_canary.check(eval_mf, ROOT)


def test_train_eval_config_defaults_unchanged_and_custom_prepare(tmp_path: Path) -> None:
    """Default V3PPOConfig omits `eval_opponents`, legacy loads, and `prepare` sets harder eval."""
    default_cfg = V3PPOConfig()
    assert _train_eval_cost_scale_vs_default(default_cfg) == 1.0
    custom_base = V3PPOConfig(eval_envs=96, eval_burnin_ticks=100, eval_ticks=900)
    assert _train_eval_cost_scale_vs_default(custom_base, default_cfg=custom_base) == 1.0
    doubled_base = V3PPOConfig(eval_envs=192, eval_burnin_ticks=200, eval_ticks=1800)
    assert _train_eval_cost_scale_vs_default(
        doubled_base, default_cfg=custom_base
    ) == pytest.approx(4.0)
    assert (
        default_cfg.eval_opponents
        == DEFAULT_TRAIN_EVAL_OPPONENTS
        == (
            "food_seeking",
            "random_safe",
        )
    )
    default_dict = default_cfg.to_dict()
    assert "eval_opponents" not in default_dict

    # Legacy config dict without eval_opponents loads cleanly
    loaded_legacy = V3PPOConfig.from_dict(default_dict)
    assert loaded_legacy.eval_opponents == ("food_seeking", "random_safe")

    # Custom eval_opponents round-trips and is allowed across checkpoint resume
    hard_cfg = V3PPOConfig(
        game_config=GameV3Config(arena_radius=70.0, num_snakes=6),
        eval_envs=2,
        eval_burnin_ticks=4,
        eval_ticks=10,
        eval_learner_slots=2,
        eval_opponents=("cut_off", "head_evader"),
    )
    hard_dict = hard_cfg.to_dict()
    assert hard_dict["eval_opponents"] == ["cut_off", "head_evader"]
    assert V3PPOConfig.from_dict(hard_dict).eval_opponents == ("cut_off", "head_evader")
    assert_resume_config_compatible(
        V3PPOConfig(game_config=GameV3Config(arena_radius=70.0, num_snakes=6)),
        hard_cfg,
    )

    # CLI override in job.py + evaluate_policy execution
    parsed = build_train_arg_parser().parse_args(
        [
            "--output-dir",
            str(tmp_path / "dummy_job_out"),
            "--eval-opponents",
            "cut_off,head_evader",
            "--eval-burnin-ticks",
            "5",
            "--eval-ticks",
            "12",
        ]
    )
    eff_cfg = resolve_effective_train_config(parsed)
    assert eff_cfg.cfg.eval_opponents == ("cut_off", "head_evader")
    assert eff_cfg.cfg.eval_burnin_ticks == 5
    assert eff_cfg.cfg.eval_ticks == 12

    ckpt_t, trainer = _make_tiny_light_checkpoint(
        tmp_path, name="eval_hard_t", net_size="S", seed=77, arena_radius=70.0, num_snakes=6
    )
    assert ckpt_t.is_file()
    ev_summary = evaluate_policy(trainer.model, hard_cfg, device="cpu")
    assert set(ev_summary["matchups"].keys()) == {"vs_cut_off", "vs_head_evader"}

    # `prepare --mode train` with harder opponents & custom cadence
    pkt_train = prepare_v3_ppo_packet(
        tmp_path / "pkt_train_hard_eval",
        commit="HEAD",
        mode="train",
        gpu="A100",
        hours=8.0,
        net_size="S",
        num_envs=256,
        eval_opponents="cut_off,head_evader",
        eval_envs=256,
        eval_burnin_ticks=500,
        eval_ticks=3000,
        eval_every_minutes=120.0,
        allow_missing_canary_receipt=True,
        output_dir=tmp_path / "out_train_hard_eval",
        allow_unmerged_commit=True,
    )
    train_mf = json.loads(Path(pkt_train["manifest_path"]).read_text(encoding="utf-8"))
    staged_cfg = json.loads(train_mf["env"]["V3_PPO_CONFIG_JSON"])
    assert staged_cfg["eval_opponents"] == ["cut_off", "head_evader"]
    assert staged_cfg["eval_envs"] == 256
    assert staged_cfg["eval_burnin_ticks"] == 500
    assert staged_cfg["eval_ticks"] == 3000
    assert staged_cfg["eval_every_minutes"] == 120.0
    colab_schema.validate_manifest(train_mf)
    ops_dispatch.require_resume_policy(train_mf)
    eff_from_env = resolve_effective_train_config(
        build_train_arg_parser().parse_args(["--output-dir", str(tmp_path / "dummy_env_out")]),
        environ=train_mf["env"],
    )
    assert eff_from_env.cfg.eval_opponents == ("cut_off", "head_evader")
    assert eff_from_env.cfg.eval_envs == 256
    assert eff_from_env.cfg.eval_burnin_ticks == 500
    assert eff_from_env.cfg.eval_ticks == 3000
    assert eff_from_env.cfg.eval_every_minutes == 120.0


def test_anchor_v2_temperatures_telemetry_pairwise_and_multi_temp_independence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Temperatures, opt-in telemetry, paired bootstrap, and multi-temp independence hold."""
    ckpt_x, _ = _make_tiny_light_checkpoint(
        tmp_path, name="cand_x", net_size="S", seed=910, arena_radius=70.0, num_snakes=6
    )
    ckpt_y, _ = _make_tiny_light_checkpoint(
        tmp_path, name="cand_y", net_size="S", seed=920, arena_radius=70.0, num_snakes=6
    )
    ckpt_ref, _ = _make_tiny_light_checkpoint(
        tmp_path, name="ref_r", net_size="S", seed=930, arena_radius=70.0, num_snakes=6
    )
    pol_x = load_eval_policy(ckpt_x, label="cand_x", device="cpu")
    pol_y = load_eval_policy(ckpt_y, label="cand_y", device="cpu")
    ref_r = load_eval_policy(ckpt_ref, label="ref_r", device="cpu")
    sha_x = sha256_file(ckpt_x)
    sha_y = sha256_file(ckpt_y)

    # 0. Telemetry is opt-in (default False): classify_step_deaths is NOT invoked by default.
    def _forbid_classify(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("classify_step_deaths must not run when telemetry=False")

    with monkeypatch.context() as mp:
        mp.setattr(anchor_eval_mod, "classify_step_deaths", _forbid_classify)
        default_no_tel = evaluate_anchor(
            [pol_x],
            [ref_r],
            scripted_opponents=("cut_off",),
            num_envs=3,
            learner_slots=2,
            burnin_ticks=20,
            window_ticks=80,
            greedy=True,
            seed=20261206,
            bootstrap_samples=200,
        )
    assert default_no_tel["telemetry"] is False
    cand_no_tel = default_no_tel["results_by_sha256"][sha_x]
    assert "telemetry" not in cand_no_tel
    assert "window_arena_mass" in cand_no_tel["per_world"]
    assert "boost_agent_steps" not in cand_no_tel["per_world"]
    assert "death_length_sum" not in cand_no_tel["per_world"]
    assert "deaths_by_cause" not in cand_no_tel["per_world"]
    assert "## Candidate Death-Cause & Behaviour Telemetry" not in format_anchor_markdown(
        default_no_tel
    )

    # 1. T=0 + ref_T=0 matches greedy=True bit-for-bit; T=0 alone keeps reference at T=1.0
    greedy_legacy = evaluate_anchor(
        [pol_x],
        [ref_r],
        scripted_opponents=("cut_off",),
        num_envs=3,
        learner_slots=2,
        burnin_ticks=20,
        window_ticks=80,
        greedy=True,
        telemetry=True,
        seed=20261206,
        bootstrap_samples=200,
    )
    assert cand_no_tel["metrics"] == greedy_legacy["results_by_sha256"][sha_x]["metrics"]
    temp_both_zero = evaluate_anchor(
        [pol_x],
        [ref_r],
        scripted_opponents=("cut_off",),
        num_envs=3,
        learner_slots=2,
        burnin_ticks=20,
        window_ticks=80,
        temperature=0.0,
        reference_temperature=0.0,
        telemetry=True,
        seed=20261206,
        bootstrap_samples=200,
    )
    assert (
        greedy_legacy["results_by_sha256"][sha_x]["metrics"]
        == temp_both_zero["results_by_sha256"][sha_x]["metrics"]
    )
    assert (
        greedy_legacy["results_by_sha256"][sha_x]["telemetry"]
        == temp_both_zero["results_by_sha256"][sha_x]["telemetry"]
    )
    assert (
        greedy_legacy["results_by_sha256"][sha_x]["per_world"]
        == temp_both_zero["results_by_sha256"][sha_x]["per_world"]
    )

    # 2. Candidate X alone at T=1.0, T=0.25, and T=0 matches X inside a multi-candidate,
    #    multi-temperature packet (including all telemetry and per_world fields).
    solo_by_t: dict[str, dict[str, Any]] = {}
    for t_val, t_str in ((1.0, "1.0"), (0.25, "0.25"), (0.0, "0")):
        res_solo = evaluate_anchor(
            [pol_x],
            [ref_r],
            scripted_opponents=("cut_off", "head_evader"),
            num_envs=3,
            learner_slots=2,
            burnin_ticks=25,
            window_ticks=120,
            temperature=t_val,
            telemetry=True,
            seed=20261207,
            bootstrap_samples=200,
        )
        solo_by_t[t_str] = _strip_anchor_nondeterministic_fields(
            res_solo["results_by_sha256"][sha_x], strip_label=True
        )

    multi_res_1 = evaluate_anchor(
        [pol_y, pol_x],
        [ref_r],
        scripted_opponents=("cut_off", "head_evader"),
        num_envs=3,
        learner_slots=2,
        burnin_ticks=25,
        window_ticks=120,
        temperatures="1.0,0.25,0",
        telemetry=True,
        seed=20261207,
        bootstrap_samples=200,
    )
    multi_res_2 = evaluate_anchor(
        [pol_y, pol_x],
        [ref_r],
        scripted_opponents=("cut_off", "head_evader"),
        num_envs=3,
        learner_slots=2,
        burnin_ticks=25,
        window_ticks=120,
        temperatures="1.0,0.25,0",
        telemetry=True,
        seed=20261207,
        bootstrap_samples=200,
    )
    assert len(multi_res_1["candidates"]) == 6
    assert set(multi_res_1["results_by_sha256"].keys()) == {sha_x, sha_y}
    for t_str in ("1.0", "0.25", "0"):
        batch_entry = _strip_anchor_nondeterministic_fields(
            multi_res_1["results_by_sha256_and_temperature"][sha_x][t_str],
            strip_label=True,
        )
        assert batch_entry == solo_by_t[t_str]

    # Pairwise comparisons: 6 entries -> 15 pairs, deterministic, exact diff consistency
    pairs_1 = multi_res_1["pairwise_comparisons"]
    pairs_2 = multi_res_2["pairwise_comparisons"]
    assert len(pairs_1) == 15
    assert pairs_1 == pairs_2
    standings_1 = multi_res_1["standings"]
    # Standings sorted by window_arena_mass_share descending by default
    win_shares = [float(s["window_arena_mass_share"]) for s in standings_1]
    assert win_shares == sorted(win_shares, reverse=True)
    for pr in pairs_1:
        assert pr["metric"] == "window_arena_mass_share"
        assert pr["diff_a_minus_b"] == pytest.approx(pr["score_a"] - pr["score_b"], abs=2e-6)
        lo_d, hi_d = pr["diff_ci95"]
        assert lo_d <= pr["diff_a_minus_b"] <= hi_d
        assert pr["worlds_a_ahead"] + pr["worlds_b_ahead"] + pr["worlds_tied"] == 3

    # Telemetry conservation laws for every candidate entry
    for cand_row in multi_res_1["candidates"]:
        m = cand_row["metrics"]
        tel = cand_row["telemetry"]
        assert tel["own_body_lethal_in_sim"] is False
        dbc = tel["deaths_by_cause"]
        assert dbc["own_body"]["deaths"] == 0
        cause_sum = (
            int(dbc["wall"]["deaths"])
            + int(dbc["enemy_body"]["deaths"])
            + int(dbc["own_body"]["deaths"])
            + int(dbc["head_on"]["deaths"])
        )
        assert cause_sum == int(m["deaths"]) == int(tel["deaths_total"])
        assert int(dbc["wall"]["deaths"]) == int(m["wall_deaths"])
        assert int(dbc["enemy_body"]["from_clones"]) + int(dbc["head_on"]["from_clones"]) == int(
            m["friendly_fire_deaths_and_kills"]
        )
        assert int(dbc["enemy_body"]["from_opponents"]) + int(
            dbc["head_on"]["from_opponents"]
        ) == int(m["deaths_by_opponent"])
        dbk = tel["deaths_by_killer_type"]
        killer_sum = (
            int(dbk["reference_policy"]["deaths"])
            + int(dbk["scripted"]["deaths"])
            + int(dbk["clone_candidate"]["deaths"])
            + int(dbk["wall"]["deaths"])
        )
        assert killer_sum == int(m["deaths"])
        assert set(dbk["scripted"]["by_scripted"].keys()) == {"cut_off", "head_evader"}
        assert sum(dbk["scripted"]["by_scripted"].values()) == int(dbk["scripted"]["deaths"])
        ks = tel["kills_split"]
        assert int(ks["kills_of_opponents"]) == int(m["kills"])
        assert int(ks["kills_of_clones"]) == int(m["friendly_fire_deaths_and_kills"])
        bst = tel["boosting"]
        assert 0.0 <= float(bst["boost_tick_share"]) <= 1.0
        lad = tel["length_at_death"]
        if int(m["deaths"]) > 0:
            assert float(lad["mean_length_at_death"]) >= 1.0

    md_win = format_anchor_markdown(multi_res_1)
    assert (
        "| Candidate | Orig SHA256 | Net | Window Mass Share [95% CI] | End Mass Share [95% CI] |"
        in md_win
    )
    assert "## Pairwise Candidate Comparisons — Window Mass Share" in md_win
    assert "## Candidate Death-Cause & Behaviour Telemetry" in md_win

    # Headline metric flag switches headline & sort order cleanly
    final_res = evaluate_anchor(
        [pol_y, pol_x],
        [ref_r],
        scripted_opponents=("cut_off",),
        num_envs=2,
        learner_slots=2,
        burnin_ticks=10,
        window_ticks=30,
        headline_metric="final",
        seed=20261207,
        bootstrap_samples=100,
    )
    assert final_res["headline_metric"] == "final_arena_mass_share"
    md_fin = format_anchor_markdown(final_res)
    assert (
        "| Candidate | Orig SHA256 | Net | End Mass Share [95% CI] | Window Mass Share [95% CI] |"
        in md_fin
    )
    assert "## Pairwise Candidate Comparisons — End Mass Share" in md_fin


def test_prepare_anchor_v2_flags_canary_and_multi_temp_continuation(tmp_path: Path) -> None:
    """`prepare` wires `--anchor-*` flags, passes canary check, and resumes multi-temp units."""
    c1, _ = _make_tiny_light_checkpoint(
        tmp_path, name="mc1", net_size="S", seed=801, arena_radius=65.0, num_snakes=6
    )
    c2, _ = _make_tiny_light_checkpoint(
        tmp_path, name="mc2", net_size="S", seed=802, arena_radius=65.0, num_snakes=6
    )
    r1, _ = _make_tiny_light_checkpoint(
        tmp_path, name="mr1", net_size="S", seed=803, arena_radius=65.0, num_snakes=6
    )
    sha_c1 = sha256_file(c1)

    canary_pkt = prepare_v3_ppo_packet(
        tmp_path / "pkt_v2_canary",
        commit="HEAD",
        mode="canary",
        gpu="L4",
        eval_mode="anchor",
        eval_candidates=(c1, c2),
        eval_references=(r1,),
        anchor_worlds=4,
        anchor_learner_slots=1,
        anchor_seed=20261299,
        anchor_temperatures="1.0,0.25",
        eval_burnin_ticks=8,
        eval_window_ticks=20,
        output_dir=tmp_path / "out_v2_canary",
        allow_unmerged_commit=True,
    )
    canary_mf = json.loads(Path(canary_pkt["manifest_path"]).read_text(encoding="utf-8"))
    colab_schema.validate_manifest(canary_mf)
    ops_dispatch.require_resume_policy(canary_mf)
    colab_supervisor.validate(canary_mf)
    colab_canary.check(canary_mf, ROOT)
    rcpt = _build_synthetic_canary_receipt(canary_mf, "L4")

    eval_pkt = prepare_v3_ppo_packet(
        tmp_path / "pkt_v2_eval1",
        commit="HEAD",
        mode="eval",
        gpu="L4",
        eval_mode="anchor",
        eval_candidates=(c1, c2),
        eval_references=(r1,),
        anchor_worlds=4,
        anchor_learner_slots=1,
        anchor_seed=20261299,
        anchor_temperatures="1.0,0.25",
        eval_burnin_ticks=8,
        eval_window_ticks=20,
        canary_receipt=rcpt,
        output_dir=tmp_path / "out_v2_eval1",
        allow_unmerged_commit=True,
    )
    eval_mf = json.loads(Path(eval_pkt["manifest_path"]).read_text(encoding="utf-8"))
    assert eval_mf["env"]["V3_PPO_EVAL_NUM_ENVS"] == "4"
    assert eval_mf["env"]["V3_PPO_EVAL_LEARNER_SLOTS"] == "1"
    assert eval_mf["env"]["V3_PPO_EVAL_SEED"] == "20261299"
    assert eval_mf["env"]["V3_PPO_ANCHOR_TEMPERATURES"] == "1.0,0.25"
    assert eval_pkt["eval_plan"]["num_candidate_policies"] == 2
    assert eval_pkt["eval_plan"]["num_candidates"] == 4
    colab_schema.validate_manifest(eval_mf)
    ops_dispatch.require_resume_policy(eval_mf)
    colab_supervisor.validate(eval_mf)
    colab_canary.check(eval_mf, ROOT)

    out_1 = tmp_path / "run_v2_eval1"
    rc_1 = arena_eval_main(
        [
            "--input-dir",
            str(tmp_path / "pkt_v2_eval1" / "inputs"),
            "--ledger",
            str(tmp_path / "pkt_v2_eval1" / "inputs" / "verified-ledger.json"),
            "--anchor-worlds",
            "4",
            "--anchor-learner-slots",
            "1",
            "--anchor-seed",
            "20261299",
            "--anchor-temperatures",
            "1,0.25",
            "--burnin-ticks",
            "8",
            "--window-ticks",
            "20",
            "--bootstrap-samples",
            "80",
            "--device",
            "cpu",
            "--output-dir",
            str(out_1),
        ]
    )
    assert rc_1 == 0
    res_1 = json.loads((out_1 / "eval_result.json").read_text(encoding="utf-8"))
    assert res_1["eval_config"]["num_candidates_completed"] == 4
    assert res_1["seed"] == 20261299

    # Copy 2 of 4 units (c1@T=1 and c1@T=0.25) and verify continuation & mismatch rejection
    partial_dir = tmp_path / "prior_v2_partial"
    (partial_dir / "candidates").mkdir(parents=True)
    for t_val in (1.0, 0.25):
        uid = candidate_unit_id(sha_c1, temperature=t_val)
        for suf in (".json", ".json.sha256", ".json.complete"):
            shutil.copy2(
                out_1 / "candidates" / f"{uid}{suf}",
                partial_dir / "candidates" / f"{uid}{suf}",
            )

    # Rejects if temperature list drops 0.25 (orphan prior unit)
    with pytest.raises(ValueError, match="does not belong"):
        prepare_v3_ppo_packet(
            tmp_path / "pkt_v2_bad_temps",
            commit="HEAD",
            mode="eval",
            gpu="L4",
            eval_mode="anchor",
            eval_candidates=(c1, c2),
            eval_references=(r1,),
            anchor_worlds=4,
            anchor_learner_slots=1,
            anchor_seed=20261299,
            anchor_temperatures="1.0,0.5",
            eval_burnin_ticks=8,
            eval_window_ticks=20,
            prior_output_dir=partial_dir,
            assume_ms_per_tick=20.0,
            allow_missing_canary_receipt=True,
            output_dir=tmp_path / "out_v2_bad_temps",
            allow_unmerged_commit=True,
        )

    # Valid continuation reuses 2 units and computes 2 remaining units identically
    pkt_cont = prepare_v3_ppo_packet(
        tmp_path / "pkt_v2_eval2",
        commit="HEAD",
        mode="eval",
        gpu="L4",
        eval_mode="anchor",
        eval_candidates=(c1, c2),
        eval_references=(r1,),
        anchor_worlds=4,
        anchor_learner_slots=1,
        anchor_seed=20261299,
        anchor_temperatures="1.0,0.25",
        eval_burnin_ticks=8,
        eval_window_ticks=20,
        prior_output_dir=partial_dir,
        assume_ms_per_tick=20.0,
        allow_missing_canary_receipt=True,
        attempt="attempt-02",
        output_dir=tmp_path / "out_v2_eval2",
        allow_unmerged_commit=True,
    )
    assert pkt_cont["eval_plan"]["reused_candidates"] == 2
    assert pkt_cont["eval_plan"]["remaining_candidates"] == 2
    out_2 = tmp_path / "run_v2_eval2"
    rc_2 = arena_eval_main(
        [
            "--input-dir",
            str(tmp_path / "pkt_v2_eval2" / "inputs"),
            "--ledger",
            str(tmp_path / "pkt_v2_eval2" / "inputs" / "verified-ledger.json"),
            "--anchor-worlds",
            "4",
            "--anchor-learner-slots",
            "1",
            "--anchor-seed",
            "20261299",
            "--anchor-temperatures",
            "1,0.25",
            "--burnin-ticks",
            "8",
            "--window-ticks",
            "20",
            "--bootstrap-samples",
            "80",
            "--device",
            "cpu",
            "--output-dir",
            str(out_2),
        ]
    )
    assert rc_2 == 0
    res_2 = json.loads((out_2 / "eval_result.json").read_text(encoding="utf-8"))
    assert res_2["eval_config"]["num_candidates_reused"] == 2
    assert res_2["eval_config"]["num_candidates_computed"] == 2
    assert res_2["pairwise_comparisons"] == res_1["pairwise_comparisons"]


def test_anchor_telemetry_opt_in_prepare_passthrough_and_reuse_guard(tmp_path: Path) -> None:
    """`--anchor-telemetry` is off by default, wired through `prepare`, and guards unit reuse."""
    c1, _ = _make_tiny_light_checkpoint(
        tmp_path, name="tel_c1", net_size="S", seed=1201, arena_radius=65.0, num_snakes=6
    )
    c2, _ = _make_tiny_light_checkpoint(
        tmp_path, name="tel_c2", net_size="S", seed=1202, arena_radius=65.0, num_snakes=6
    )
    r1, _ = _make_tiny_light_checkpoint(
        tmp_path, name="tel_r1", net_size="S", seed=1203, arena_radius=65.0, num_snakes=6
    )

    # Default packet omits telemetry env/ledger keys and outputs no telemetry block.
    pkt_off = tmp_path / "pkt_tel_off"
    out_off = tmp_path / "out_tel_off"
    prep_off = prepare_v3_ppo_packet(
        pkt_off,
        commit="HEAD",
        mode="eval",
        gpu="L4",
        eval_mode="anchor",
        eval_candidates=(c1, c2),
        eval_references=(r1,),
        anchor_worlds=2,
        anchor_learner_slots=1,
        eval_burnin_ticks=6,
        eval_window_ticks=12,
        assume_ms_per_tick=20.0,
        allow_missing_canary_receipt=True,
        output_dir=out_off,
        allow_unmerged_commit=True,
    )
    mf_off = json.loads((pkt_off / "dispatch-manifest.json").read_text(encoding="utf-8"))
    ledger_off = json.loads((pkt_off / "verified-ledger.json").read_text(encoding="utf-8"))
    assert "V3_PPO_ANCHOR_TELEMETRY" not in mf_off["env"]
    assert "telemetry" not in ledger_off["anchor_eval"]
    assert "telemetry" not in prep_off["eval_plan"]

    rc_off = arena_eval_main(
        [
            "--input-dir",
            str(pkt_off / "inputs"),
            "--ledger",
            str(pkt_off / "inputs" / "verified-ledger.json"),
            "--anchor-worlds",
            "2",
            "--anchor-learner-slots",
            "1",
            "--burnin-ticks",
            "6",
            "--window-ticks",
            "12",
            "--bootstrap-samples",
            "40",
            "--device",
            "cpu",
            "--output-dir",
            str(out_off),
        ]
    )
    assert rc_off == 0
    res_off = json.loads((out_off / "eval_result.json").read_text(encoding="utf-8"))
    assert res_off["telemetry"] is False
    assert all("telemetry" not in c for c in res_off["candidates"])
    assert "## Candidate Death-Cause & Behaviour Telemetry" not in (
        out_off / "summary.md"
    ).read_text(encoding="utf-8")

    # Refuses reusing a non-telemetry prior unit when --anchor-telemetry is requested.
    with pytest.raises(ValueError, match="lacks 'telemetry' required by --anchor-telemetry"):
        prepare_v3_ppo_packet(
            tmp_path / "pkt_tel_bad_reuse",
            commit="HEAD",
            mode="eval",
            gpu="L4",
            eval_mode="anchor",
            eval_candidates=(c1, c2),
            eval_references=(r1,),
            anchor_worlds=2,
            anchor_learner_slots=1,
            anchor_telemetry=True,
            eval_burnin_ticks=6,
            eval_window_ticks=12,
            prior_output_dir=out_off,
            assume_ms_per_tick=20.0,
            allow_missing_canary_receipt=True,
            output_dir=tmp_path / "out_tel_bad_reuse",
            allow_unmerged_commit=True,
        )

    # Canary + eval with anchor_telemetry=True pass V3_PPO_ANCHOR_TELEMETRY=1 and ledger flag.
    pkt_can_on = tmp_path / "pkt_can_tel_on"
    prepare_v3_ppo_packet(
        pkt_can_on,
        commit="HEAD",
        mode="canary",
        gpu="L4",
        eval_mode="anchor",
        eval_candidates=(c1,),
        eval_references=(r1,),
        anchor_learner_slots=1,
        anchor_telemetry=True,
        output_dir=tmp_path / "out_can_tel_on",
        allow_unmerged_commit=True,
    )
    mf_can_on = json.loads((pkt_can_on / "dispatch-manifest.json").read_text(encoding="utf-8"))
    assert mf_can_on["env"]["V3_PPO_ANCHOR_TELEMETRY"] == "1"

    pkt_on = tmp_path / "pkt_tel_on"
    out_on = tmp_path / "out_tel_on"
    prep_on = prepare_v3_ppo_packet(
        pkt_on,
        commit="HEAD",
        mode="eval",
        gpu="L4",
        eval_mode="anchor",
        eval_candidates=(c1, c2),
        eval_references=(r1,),
        anchor_worlds=2,
        anchor_learner_slots=1,
        anchor_telemetry=True,
        eval_burnin_ticks=6,
        eval_window_ticks=12,
        assume_ms_per_tick=20.0,
        allow_missing_canary_receipt=True,
        output_dir=out_on,
        allow_unmerged_commit=True,
    )
    mf_on = json.loads((pkt_on / "dispatch-manifest.json").read_text(encoding="utf-8"))
    ledger_on = json.loads((pkt_on / "verified-ledger.json").read_text(encoding="utf-8"))
    assert mf_on["env"]["V3_PPO_ANCHOR_TELEMETRY"] == "1"
    assert ledger_on["anchor_eval"]["telemetry"] is True
    assert prep_on["eval_plan"]["telemetry"] is True

    # Ledger telemetry=True activates telemetry in arena_eval even before CLI flag is added.
    rc_on = arena_eval_main(
        [
            "--input-dir",
            str(pkt_on / "inputs"),
            "--ledger",
            str(pkt_on / "inputs" / "verified-ledger.json"),
            "--anchor-worlds",
            "2",
            "--anchor-learner-slots",
            "1",
            "--burnin-ticks",
            "6",
            "--window-ticks",
            "12",
            "--bootstrap-samples",
            "40",
            "--device",
            "cpu",
            "--output-dir",
            str(out_on),
        ]
    )
    assert rc_on == 0
    res_on = json.loads((out_on / "eval_result.json").read_text(encoding="utf-8"))
    assert res_on["telemetry"] is True
    assert all("telemetry" in c for c in res_on["candidates"])
    assert "## Candidate Death-Cause & Behaviour Telemetry" in (out_on / "summary.md").read_text(
        encoding="utf-8"
    )


def test_anchor_pairwise_missing_window_arena_mass_null_ci_and_summary_flag() -> None:
    """Reused legacy results lacking `per_world.window_arena_mass` get `null` CI and a MD flag."""
    cands_full = [
        {
            "label": "legacy_main",
            "checkpoint_sha256": "aa" * 32,
            "temperature": 1.0,
            "net_size": "S",
            "metrics": {
                "window_arena_mass_share": 0.55,
                "window_arena_mass_share_ci95": [0.50, 0.60],
                "final_arena_mass_share": 0.54,
                "final_arena_mass_share_ci95": [0.49, 0.59],
                "time_averaged_length": 40.0,
                "time_averaged_length_ci95": [36.0, 44.0],
                "alive_at_end": 8,
                "candidate_seats_total": 8,
                "alive_at_end_rate": 1.0,
                "alive_at_end_rate_ci95": [1.0, 1.0],
                "alive_at_end_length": 42.0,
                "alive_at_end_length_ci95": [38.0, 46.0],
                "deaths": 2,
                "deaths_per_1k_agent_steps": 1.0,
                "deaths_per_1k_ci95": [0.5, 1.5],
                "deaths_by_opponent": 2,
                "deaths_by_opponent_per_1k_agent_steps": 1.0,
                "deaths_by_opponent_per_1k_ci95": [0.5, 1.5],
                "kills": 3,
                "kills_per_1k_agent_steps": 1.5,
                "kills_per_1k_ci95": [1.0, 2.0],
                "kill_death_ratio": 1.4,
                "kill_death_ratio_ci95": [1.0, 1.8],
                "kill_death_ratio_kills": 3,
                "kill_death_ratio_deaths": 2,
            },
            "by_opponent": [],
            "non_opponent_deaths": {},
            "per_world": {
                "survived_length_sum": [500, 600, 550, 550],
                "window_arena_mass": [1000, 1000, 1000, 1000],
                "final_candidate_mass": [100, 120, 110, 102],
                "final_arena_mass": [200, 200, 200, 200],
            },
        },
        {
            "label": "new_cand_b",
            "checkpoint_sha256": "bb" * 32,
            "temperature": 1.0,
            "net_size": "S",
            "metrics": {
                "window_arena_mass_share": 0.50,
                "window_arena_mass_share_ci95": [0.46, 0.54],
                "final_arena_mass_share": 0.50,
                "final_arena_mass_share_ci95": [0.45, 0.55],
                "time_averaged_length": 36.0,
                "time_averaged_length_ci95": [33.0, 39.0],
                "alive_at_end": 8,
                "candidate_seats_total": 8,
                "alive_at_end_rate": 1.0,
                "alive_at_end_rate_ci95": [1.0, 1.0],
                "alive_at_end_length": 38.0,
                "alive_at_end_length_ci95": [34.0, 42.0],
                "deaths": 2,
                "deaths_per_1k_agent_steps": 1.0,
                "deaths_per_1k_ci95": [0.5, 1.5],
                "deaths_by_opponent": 2,
                "deaths_by_opponent_per_1k_agent_steps": 1.0,
                "deaths_by_opponent_per_1k_ci95": [0.5, 1.5],
                "kills": 2,
                "kills_per_1k_agent_steps": 1.0,
                "kills_per_1k_ci95": [0.5, 1.5],
                "kill_death_ratio": 1.0,
                "kill_death_ratio_ci95": [0.8, 1.2],
                "kill_death_ratio_kills": 2,
                "kill_death_ratio_deaths": 2,
            },
            "by_opponent": [],
            "non_opponent_deaths": {},
            "per_world": {
                "survived_length_sum": [460, 540, 480, 520],
                "window_arena_mass": [1000, 1000, 1000, 1000],
                "final_candidate_mass": [95, 105, 98, 102],
                "final_arena_mass": [200, 200, 200, 200],
            },
        },
        {
            "label": "new_cand_c",
            "checkpoint_sha256": "cc" * 32,
            "temperature": 0.25,
            "net_size": "S",
            "metrics": {
                "window_arena_mass_share": 0.45,
                "window_arena_mass_share_ci95": [0.41, 0.49],
                "final_arena_mass_share": 0.45,
                "final_arena_mass_share_ci95": [0.40, 0.50],
                "time_averaged_length": 32.0,
                "time_averaged_length_ci95": [29.0, 35.0],
                "alive_at_end": 8,
                "candidate_seats_total": 8,
                "alive_at_end_rate": 1.0,
                "alive_at_end_rate_ci95": [1.0, 1.0],
                "alive_at_end_length": 34.0,
                "alive_at_end_length_ci95": [30.0, 38.0],
                "deaths": 3,
                "deaths_per_1k_agent_steps": 1.5,
                "deaths_per_1k_ci95": [1.0, 2.0],
                "deaths_by_opponent": 3,
                "deaths_by_opponent_per_1k_agent_steps": 1.5,
                "deaths_per_1k_agent_steps_opp": 1.5,
                "deaths_by_opponent_per_1k_ci95": [1.0, 2.0],
                "kills": 1,
                "kills_per_1k_agent_steps": 0.5,
                "kills_per_1k_ci95": [0.2, 0.8],
                "kill_death_ratio": 0.43,
                "kill_death_ratio_ci95": [0.2, 0.7],
                "kill_death_ratio_kills": 1,
                "kill_death_ratio_deaths": 3,
            },
            "by_opponent": [],
            "non_opponent_deaths": {},
            "per_world": {
                "survived_length_sum": [420, 480, 440, 460],
                "window_arena_mass": [1000, 1000, 1000, 1000],
                "final_candidate_mass": [88, 92, 90, 90],
                "final_arena_mass": [200, 200, 200, 200],
            },
        },
    ]
    pairs_baseline = _compute_pairwise_anchor_comparisons(
        cands_full,
        headline_metric="window",
        seed=20261112,
        bootstrap_samples=500,
        learner_slots=2,
        num_snakes=6,
    )
    bc_baseline = next(
        p
        for p in pairs_baseline
        if p["candidate_a"] == "new_cand_b" and p["candidate_b"] == "new_cand_c"
    )

    cands_legacy = copy.deepcopy(cands_full)
    del cands_legacy[0]["per_world"]["window_arena_mass"]
    pairs_legacy = _compute_pairwise_anchor_comparisons(
        cands_legacy,
        headline_metric="window",
        seed=20261112,
        bootstrap_samples=500,
        learner_slots=2,
        num_snakes=6,
    )
    assert len(pairs_legacy) == 3
    ab_pair = pairs_legacy[0]
    ac_pair = pairs_legacy[1]
    bc_pair = pairs_legacy[2]

    for null_pr in (ab_pair, ac_pair):
        assert null_pr["diff_ci95"] is None
        assert null_pr["mean_world_diff_a_minus_b"] is None
        assert null_pr["mean_world_diff_ci95"] is None
        assert null_pr["worlds_a_ahead"] is None
        assert null_pr["worlds_b_ahead"] is None
        assert null_pr["worlds_tied"] is None
        assert null_pr["missing_per_world_arena_mass"] == ["legacy_main"]
    assert ab_pair["diff_a_minus_b"] == pytest.approx(0.05)
    assert ac_pair["diff_a_minus_b"] == pytest.approx(0.10)
    # Unaffected pair (B, C) retains its exact paired bootstrap CI!
    assert bc_pair == bc_baseline

    doc_legacy = {
        "code_commit": "test",
        "device": "cpu",
        "greedy": False,
        "headline_metric": "window_arena_mass_share",
        "temperatures": [1.0, 0.25],
        "reference_temperature": 1.0,
        "seed": 20261112,
        "bootstrap_samples": 500,
        "wall_seconds": 1.0,
        "eval_config": {
            "num_envs": 4,
            "burnin_ticks": 10,
            "window_ticks": 30,
            "total_ticks_per_candidate": 40,
            "learner_slots": 2,
            "num_snakes": 6,
            "num_candidates_completed": 3,
            "num_candidates_requested": 3,
        },
        "reference_pool": {"opponents": []},
        "candidates": cands_legacy,
        "pairwise_comparisons": pairs_legacy,
    }
    md_legacy = format_anchor_markdown(doc_legacy)
    assert "[null — missing window_arena_mass]" in md_legacy
    assert (
        "> **Note:** Paired 95% world-bootstrap interval is `null` for pair(s) involving "
        "reused prior result(s) lacking `per_world.window_arena_mass` (`legacy_main`)."
    ) in md_legacy


def test_anchor_combine_cli_cross_session_pairing_and_mismatch_refusal(tmp_path: Path) -> None:
    """`anchor_combine` merges compatible sessions identically to 1 session & refuses mismatches."""
    ckpt_g1, _ = _make_tiny_light_checkpoint(
        tmp_path, name="g1_pol", net_size="S", seed=1301, arena_radius=70.0, num_snakes=6
    )
    ckpt_plat, _ = _make_tiny_light_checkpoint(
        tmp_path, name="plateau_pol", net_size="S", seed=1302, arena_radius=70.0, num_snakes=6
    )
    ckpt_ref1, _ = _make_tiny_light_checkpoint(
        tmp_path, name="ref_1", net_size="S", seed=1303, arena_radius=70.0, num_snakes=6
    )
    ckpt_ref2, _ = _make_tiny_light_checkpoint(
        tmp_path, name="ref_2", net_size="S", seed=1304, arena_radius=70.0, num_snakes=6
    )

    sess_g1 = tmp_path / "sess_g1" / "output" / "exports"
    sess_plat = tmp_path / "sess_plat" / "output" / "exports"
    sess_both = tmp_path / "sess_both"
    common_cli = [
        "--mode",
        "anchor",
        "--references",
        str(ckpt_ref1),
        str(ckpt_ref2),
        "--anchor-scripted",
        "cut_off,head_evader",
        "--anchor-worlds",
        "3",
        "--anchor-learner-slots",
        "2",
        "--burnin-ticks",
        "8",
        "--window-ticks",
        "24",
        "--anchor-temperatures",
        "1.0,0.25",
        "--anchor-seed",
        "20261112",
        "--anchor-telemetry",
        "--bootstrap-samples",
        "120",
        "--device",
        "cpu",
    ]
    assert (
        arena_eval_main(
            [
                *common_cli,
                "--candidates",
                str(ckpt_g1),
                "--labels",
                "g1",
                "--output-dir",
                str(sess_g1),
            ]
        )
        == 0
    )
    assert (
        arena_eval_main(
            [
                *common_cli,
                "--candidates",
                str(ckpt_plat),
                "--labels",
                "plateau",
                "--output-dir",
                str(sess_plat),
            ]
        )
        == 0
    )
    assert (
        arena_eval_main(
            [
                *common_cli,
                "--candidates",
                str(ckpt_g1),
                str(ckpt_plat),
                "--labels",
                "g1",
                "plateau",
                "--output-dir",
                str(sess_both),
            ]
        )
        == 0
    )

    combined_out = tmp_path / "combined_out"
    # Pass top-level session roots (exercising .../output/exports/eval_result.json resolution).
    rc_comb = anchor_combine_main(
        [str(combined_out), str(tmp_path / "sess_g1"), str(tmp_path / "sess_plat")]
    )
    assert rc_comb == 0
    assert (combined_out / "summary.md").is_file()
    assert (combined_out / "summary.md.sha256").is_file()
    assert (combined_out / "summary.md.complete").is_file()
    assert (combined_out / "eval_result.json").is_file()
    assert (combined_out / "eval_result.json.sha256").is_file()
    assert (combined_out / "eval_result.json.complete").is_file()

    comb_doc = json.loads((combined_out / "eval_result.json").read_text(encoding="utf-8"))
    both_doc = json.loads((sess_both / "eval_result.json").read_text(encoding="utf-8"))
    assert comb_doc["standings"] == both_doc["standings"]
    assert comb_doc["pairwise_comparisons"] == both_doc["pairwise_comparisons"]
    assert len(comb_doc["pairwise_comparisons"]) == 6
    # Specifically answers g1@T=0.25 vs plateau@T=1.0!
    cross_pair = [
        p
        for p in comb_doc["pairwise_comparisons"]
        if {p["candidate_a"], p["candidate_b"]} == {"g1@T=0.25", "plateau@T=1.0"}
    ]
    assert len(cross_pair) == 1
    assert cross_pair[0]["diff_ci95"] is not None
    comb_md = (combined_out / "summary.md").read_text(encoding="utf-8")
    assert "`g1@T=0.25`" in comb_md and "`plateau@T=1.0`" in comb_md
    assert "## Candidate Death-Cause & Behaviour Telemetry" in comb_md

    # Refuses overwriting existing output dir artifacts
    with pytest.raises(FileExistsError):
        combine_anchor_results(combined_out, [sess_g1, sess_plat])

    # Refuses mismatched seed, worlds, references, scripted opponents, and aborted sessions
    base_json = json.loads((sess_plat / "eval_result.json").read_text(encoding="utf-8"))
    bad_cases: list[tuple[str, Any, str]] = [
        ("bad_seed", lambda d: d.__setitem__("seed", 999999), "seed"),
        ("bad_worlds", lambda d: d["eval_config"].__setitem__("num_envs", 6), "num_envs"),
        (
            "bad_refs",
            lambda d: d["reference_pool"]["references"].reverse(),
            "reference_sha256s",
        ),
        (
            "bad_scripted",
            lambda d: (
                d["reference_pool"].__setitem__("scripted_opponents", ["cut_off"]),
                d["eval_config"].__setitem__("scripted_opponents", ["cut_off"]),
            ),
            "scripted_opponents",
        ),
        ("bad_aborted", lambda d: d.__setitem__("aborted", True), "aborted=True"),
    ]
    for case_name, mutator, err_sub in bad_cases:
        bad_dir = tmp_path / case_name
        bad_dir.mkdir(parents=True)
        bad_doc = copy.deepcopy(base_json)
        mutator(bad_doc)
        (bad_dir / "eval_result.json").write_text(
            json.dumps(bad_doc, sort_keys=True) + "\n", encoding="utf-8"
        )
        with pytest.raises(ValueError, match=err_sub):
            combine_anchor_results(tmp_path / f"out_{case_name}", [sess_g1, bad_dir])


def test_anchor_cli_temperature_exclusion_and_prepare_api_seed_conflict(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`arena_eval` parser.errors on dual temp flags; `prepare` API catches seed conflicts."""
    c1, _ = _make_tiny_light_checkpoint(
        tmp_path, name="val_c1", net_size="S", seed=1401, arena_radius=65.0, num_snakes=6
    )
    r1, _ = _make_tiny_light_checkpoint(
        tmp_path, name="val_r1", net_size="S", seed=1402, arena_radius=65.0, num_snakes=6
    )

    capsys.readouterr()
    with pytest.raises(SystemExit) as exc_info:
        arena_eval_main(
            [
                "--mode",
                "anchor",
                "--candidates",
                str(c1),
                "--references",
                str(r1),
                "--anchor-temperature",
                "0.5",
                "--anchor-temperatures",
                "1.0,0.25",
                "--device",
                "cpu",
                "--output-dir",
                str(tmp_path / "bad_dual_temp"),
            ]
        )
    assert exc_info.value.code == 2
    err_txt = capsys.readouterr().err
    assert "--anchor-temperatures" in err_txt and "--anchor-temperature" in err_txt

    # Python API catches explicit eval_seed == DEFAULT_EVAL_SEED conflicting with anchor_seed!
    with pytest.raises(ValueError, match="Conflicting eval_seed=20261112 and anchor_seed=20269999"):
        prepare_v3_ppo_packet(
            tmp_path / "pkt_seed_conflict",
            commit="HEAD",
            mode="eval",
            gpu="L4",
            eval_mode="anchor",
            eval_candidates=(c1,),
            eval_references=(r1,),
            anchor_learner_slots=2,
            eval_seed=DEFAULT_EVAL_SEED,
            anchor_seed=20269999,
            assume_ms_per_tick=20.0,
            allow_missing_canary_receipt=True,
            output_dir=tmp_path / "out_seed_conflict",
            allow_unmerged_commit=True,
        )

    # When eval_seed is left unset (None), anchor_seed applies cleanly.
    ok_seed = prepare_v3_ppo_packet(
        tmp_path / "pkt_seed_ok",
        commit="HEAD",
        mode="eval",
        gpu="L4",
        eval_mode="anchor",
        eval_candidates=(c1,),
        eval_references=(r1,),
        anchor_learner_slots=2,
        anchor_seed=20269999,
        assume_ms_per_tick=20.0,
        allow_missing_canary_receipt=True,
        output_dir=tmp_path / "out_seed_ok",
        allow_unmerged_commit=True,
    )
    mf_seed = json.loads(Path(ok_seed["manifest_path"]).read_text(encoding="utf-8"))
    assert mf_seed["env"]["V3_PPO_EVAL_SEED"] == "20269999"


def test_prepare_anchor_scales_canary_timing_to_48_64_worlds_and_notes_model_change(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Measured canary ms/tick scales 48w & 64w capacity rows and notes model estimate change."""
    c1 = _write_synthetic_light_checkpoint_fast(
        tmp_path / "sc_c1" / "light_u0000100.pt", net_size="S", seed=1501
    )
    r1 = _write_synthetic_light_checkpoint_fast(
        tmp_path / "sc_r1" / "light_u0000200.pt", net_size="S", seed=1502
    )

    capsys.readouterr()
    can_info = prepare_v3_ppo_packet(
        tmp_path / "pkt_scale_canary",
        commit="HEAD",
        mode="canary",
        gpu="L4",
        eval_mode="anchor",
        eval_candidates=(c1,),
        eval_references=(r1,),
        output_dir=tmp_path / "out_scale_canary",
        allow_unmerged_commit=True,
    )
    err_can = capsys.readouterr().err
    can_cap = can_info["anchor_capacity"]
    assert can_cap["canary_stage_model_estimate_changed"] is True
    assert "recalibrated eager" in can_cap["estimate_note"]
    assert "canary_stage_model_changed=" in err_can
    w48_model_ms = can_cap["by_worlds"]["48"]["small_with_current_references"]["ms_per_tick"]
    w64_model_ms = can_cap["by_worlds"]["64"]["small_with_current_references"]["ms_per_tick"]
    base_model_ms = can_cap["canary_stage_model_ms_per_tick"]

    # Fast (0.5x) vs slow (1.5x) measured ms/tick scales 48w & 64w proportionally!
    capsys.readouterr()
    fast_info = prepare_v3_ppo_packet(
        tmp_path / "pkt_scale_fast",
        commit="HEAD",
        mode="eval",
        gpu="L4",
        eval_mode="anchor",
        eval_candidates=(c1,),
        eval_references=(r1,),
        assume_ms_per_tick=round(0.5 * base_model_ms, 4),
        allow_missing_canary_receipt=True,
        output_dir=tmp_path / "out_scale_fast",
        allow_unmerged_commit=True,
    )
    err_fast = capsys.readouterr().err
    fast_cap = fast_info["anchor_capacity"]
    assert fast_cap["measured_changed_from_canary_model"] is True
    assert fast_cap["timing_scale_vs_model"] == pytest.approx(0.5, rel=1e-3)
    assert "Canary-stage model estimate changed" in fast_cap["estimate_note"]
    assert "scale=0.500x" in err_fast
    assert fast_cap["by_worlds"]["48"]["small_with_current_references"][
        "ms_per_tick"
    ] == pytest.approx(0.5 * w48_model_ms, rel=1e-3)
    assert fast_cap["by_worlds"]["64"]["small_with_current_references"][
        "ms_per_tick"
    ] == pytest.approx(0.5 * w64_model_ms, rel=1e-3)
    assert (
        fast_cap["by_worlds"]["48"]["small_with_current_references"]["fit_effective"]
        > can_cap["by_worlds"]["48"]["small_with_current_references"]["fit_effective"]
    )
    assert (
        fast_cap["by_worlds"]["64"]["small_with_current_references"]["fit_effective"]
        > can_cap["by_worlds"]["64"]["small_with_current_references"]["fit_effective"]
    )


def _write_deterministic_golden_eval_bundle(
    dst: Path,
    *,
    canonical_src_path: str,
    canonical_src_sha: str,
    seed: int,
    updates: int,
) -> Path:
    seed_everything(seed)
    cfg = V3PPOConfig(game_config=GameV3Config(arena_radius=600.0, num_snakes=24))
    net = EgoMultiScaleNet(
        EgoMultiScaleNetConfig.from_size(
            "S",
            use_channels_last=bool(cfg.use_channels_last),
            use_bf16_autocast=False,
            fast_preprocess=bool(cfg.fast_learner_ops),
        )
    )
    sd = {
        k: v.detach().cpu().clone(memory_format=torch.preserve_format)
        for k, v in net.state_dict().items()
    }
    counters = {
        "updates_completed": updates,
        "world_steps_collected": updates * 64,
        "agent_steps_collected": updates * 1536,
        "learner_steps_collected": updates * 512,
    }
    bundle = {
        "schema": V3_WEIGHTS_ONLY_EVAL_BUNDLE_SCHEMA,
        "namespace": V3_PPO_NAMESPACE,
        "source_checkpoint_path": canonical_src_path,
        "source_checkpoint_sha256": canonical_src_sha,
        "source_checkpoint_size_bytes": 123456,
        "source_checkpoint_schema": "v3-ppo-light-checkpoint/v1",
        "net_size": "S",
        "obs_layout": obs_layout_from_game_config(cfg.game_config).to_dict(),
        "game_config": cfg.game_config.to_dict(),
        "action_space": {
            "num_actions": int(cfg.game_config.num_actions),
            "num_turn_levels": int(NUM_TURN_LEVELS),
        },
        "config": extract_eval_policy_config_dict(cfg),
        "training_recipe": extract_recipe_dict(cfg),
        "recipe_overrides_from_default": recipe_overrides_from_default(cfg),
        "recipe_change_history": [],
        "counters": counters,
        **counters,
        "model_state_dict": sd,
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, dst)
    return dst


def test_default_anchor_packet_matches_main_139433e4_golden_sha256s(tmp_path: Path) -> None:
    """Default-argument anchor packets match golden manifest & ledger SHA256s from main 139433e4."""
    main_commit = "139433e4b1c060e2e3f4173ddd4a2db3cd829f81"
    golden_bundle_sha = "d0ed5c21ef63fbbef41b26c8d8b3d3401f11abd8c2e383309f164aa909cda65a"
    golden_ledger_sha = "43f67a663620f247d21349702533dbd4e0a97045d79f97cc2ee50fba672d2697"
    golden_canary_manifest_sha = "d40e14390aaa1ccd0bf72ab9ed762fd5dee132dcbff8129c049c9a4aef27441e"
    golden_eval_manifest_sha = "8b82a9408aa2030555acc851e15b857720e688e5cc39c2775ffd06cce2a32ee9"

    scratch = tmp_path.resolve()

    def _norm_sha256(path: Path, extra_subs: tuple[tuple[str, str], ...] = ()) -> str:
        txt = path.read_text(encoding="utf-8")
        for s in (str(scratch), str(tmp_path)):
            txt = txt.replace(s, "<SCRATCH>")
        for src_s, dst_s in extra_subs:
            txt = txt.replace(src_s, dst_s)
        return hashlib.sha256(txt.encode("utf-8")).hexdigest()

    c1 = _write_deterministic_golden_eval_bundle(
        scratch / "ckpts" / "cand_a.eval.pt",
        canonical_src_path=(
            "/golden/v3-ppo-train-a100-cand-a/output/exports/checkpoints/light_u0000100.pt"
        ),
        canonical_src_sha="11" * 32,
        seed=101,
        updates=100,
    )
    c2 = _write_deterministic_golden_eval_bundle(
        scratch / "ckpts" / "cand_b.eval.pt",
        canonical_src_path=(
            "/golden/v3-ppo-train-a100-cand-b/output/exports/checkpoints/light_u0000200.pt"
        ),
        canonical_src_sha="22" * 32,
        seed=202,
        updates=200,
    )
    r1 = _write_deterministic_golden_eval_bundle(
        scratch / "ckpts" / "ref_a.eval.pt",
        canonical_src_path=(
            "/golden/v3-ppo-train-l4-ref-a/output/exports/checkpoints/light_u0000300.pt"
        ),
        canonical_src_sha="33" * 32,
        seed=303,
        updates=300,
    )

    canary_pkt = scratch / "pkt_canary"
    canary_out = scratch / "out_canary"
    prepare_v3_ppo_packet(
        canary_pkt,
        commit=main_commit,
        mode="canary",
        eval_candidates=(c1, c2),
        eval_references=(r1,),
        output_dir=canary_out,
    )
    assert _norm_sha256(canary_pkt / "dispatch-manifest.json") == golden_canary_manifest_sha
    assert _norm_sha256(canary_pkt / "verified-ledger.json") == golden_ledger_sha
    assert _norm_sha256(canary_pkt / "inputs" / "verified-ledger.json") == golden_ledger_sha
    assert sha256_file(canary_pkt / "inputs" / "policies_bundle.eval.pt") == golden_bundle_sha

    canary_mf = json.loads((canary_pkt / "dispatch-manifest.json").read_text(encoding="utf-8"))
    exports_dir = canary_out / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    for rel_exp in canary_mf["required_exports"]:
        fp = exports_dir / rel_exp
        fp.parent.mkdir(parents=True, exist_ok=True)
        if rel_exp == "canary_checks.json":
            checks_doc = {
                "eval_canary_smoke": {
                    "smoke_mode": "anchor",
                    "timed_worlds": 24,
                    "ms_per_tick": 92.5,
                }
            }
            fp.write_text(json.dumps(checks_doc, sort_keys=True) + "\n", encoding="utf-8")
        elif rel_exp.endswith(".json"):
            fp.write_text('{"ok": true}\n', encoding="utf-8")
        else:
            fp.write_text("# Canary\n", encoding="utf-8")

    saved_mf = canary_out / "manifest.json"
    saved_mf.write_text(json.dumps(canary_mf, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (canary_out / "upload-measurement.json").write_text(
        json.dumps(
            {
                "elapsed_seconds": 2.0,
                "transfer_seconds": 0.5,
                "source_delivery_seconds": 0.8,
                "staging_completed": True,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (canary_out / "hardware.json").write_text(
        json.dumps({"hardware": {"kind": "L4"}}, sort_keys=True), encoding="utf-8"
    )
    export_inv = [
        {
            "path": fp.relative_to(exports_dir).as_posix(),
            "size": fp.stat().st_size,
            "sha256": sha256_file(fp),
        }
        for fp in sorted(exports_dir.rglob("*"))
        if fp.is_file()
    ]
    colab_schema.validate_export_inventory(canary_mf, export_inv)
    transfers = [
        {
            "direction": "upload",
            "remote": f"/content/snake-cli/gen-golden-01/inputs/{inp['dest']}",
            "status": "verified",
            "size_bytes": Path(inp["path"]).stat().st_size,
            "sha256": inp["sha256"],
        }
        for inp in canary_mf["inputs"]
    ]
    rcpt_obj: dict[str, Any] = {
        "status": "PASS",
        "stop_verified": True,
        "error": None,
        "cleanup_error": None,
        "failure_class": None,
        "commit": canary_mf["commit"],
        "job_id": canary_mf["job_id"],
        "generation": "gen-golden-01",
        "manifest_sha256": sha256_file(saved_mf),
        "exports": export_inv,
        "transfers": transfers,
        "terminal": {
            "job_id": canary_mf["job_id"],
            "generation": "gen-golden-01",
            "returncode": 0,
            "status": "completed",
            "export_scanner": {"name": "runtime._exports", "inventory": export_inv},
            "canary_observations": [
                {
                    "cuda_decisions": 12,
                    "device": "cuda:0",
                    "package": "research/v3_ppo",
                    "caller": "research/v3_ppo/ruler.py:_verify_cardinal6_canary_decisions",
                    "operation": "Tensor.argmax",
                    "shape": [2, 6, 6],
                    "root": "/content/snake-cli/gen-golden-01",
                }
            ],
        },
    }
    rcpt_obj["canary_evidence"] = colab_canary.evidence(canary_mf, rcpt_obj, canary_out, ROOT)
    rcpt_path = canary_out / "receipt.json"
    rcpt_path.write_text(json.dumps(rcpt_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    rcpt_sha = sha256_file(rcpt_path)

    eval_pkt = scratch / "pkt_eval"
    prepare_v3_ppo_packet(
        eval_pkt,
        commit=main_commit,
        mode="eval",
        eval_candidates=(c1, c2),
        eval_references=(r1,),
        canary_receipt=rcpt_path,
        output_dir=scratch / "out_eval",
    )
    assert (
        _norm_sha256(
            eval_pkt / "dispatch-manifest.json",
            ((rcpt_sha, "<SCRATCH_CANARY_RECEIPT_SHA256>"),),
        )
        == golden_eval_manifest_sha
    )
    assert _norm_sha256(eval_pkt / "verified-ledger.json") == golden_ledger_sha
    assert _norm_sha256(eval_pkt / "inputs" / "verified-ledger.json") == golden_ledger_sha
    assert sha256_file(eval_pkt / "inputs" / "policies_bundle.eval.pt") == golden_bundle_sha


def test_new_tactical_bots_slice_parity_multi_opponent_identity_and_beat_food_seeking() -> None:
    """New tactical bots have zero host syncs, slice/multi-frame parity, and beat `food_seeking`."""
    expected_tactical = {
        "head_evader",
        "cut_off",
        "coiler",
        "corpse_vulture",
        "wall_pincher",
        "ambusher",
    }
    assert TACTICAL_SCRIPTED_OPPONENTS == expected_tactical
    assert expected_tactical.issubset(SCRIPTED_OPPONENT_REGISTRY.keys())

    cfg = GameV3Config(arena_radius=180.0, num_snakes=16)
    sim_a = GameV3Sim(cfg, num_envs=4, device="cpu", seeds=[31415 + i for i in range(4)])
    sim_b = GameV3Sim(cfg, num_envs=4, device="cpu", seeds=[31415 + i for i in range(4)])
    for _ in range(25):
        sim_a.step(food_seeking_actions(sim_a))
        sim_b.step(food_seeking_actions(sim_b))

    new_bots = (
        ("coiler", coiler_actions),
        ("corpse_vulture", corpse_vulture_actions),
        ("wall_pincher", wall_pincher_actions),
        ("ambusher", ambusher_actions),
    )
    for name, fn in new_bots:
        act_1 = fn(sim_a)
        act_2 = fn(sim_b)
        assert act_1.shape == (4, 16), name
        assert int(act_1.min().item()) >= 0, name
        assert int(act_1.max().item()) < NUM_ACTIONS, name
        assert torch.equal(act_1, act_2), name
        sliced = torch.cat(
            [
                fn(_SimWorldSlice(sim_a, 0, 2)),  # type: ignore[arg-type]
                fn(_SimWorldSlice(sim_a, 2, 4)),  # type: ignore[arg-type]
            ],
            dim=0,
        )
        assert torch.equal(act_1, sliced), f"{name} failed _SimWorldSlice parity"

    # Shared _TacticalBaseFrame multi-opponent dispatch matches standalone calls bit-for-bit.
    role_masks = {
        "cut_off": torch.zeros((4, 16), dtype=torch.bool),
        "corpse_vulture": torch.zeros((4, 16), dtype=torch.bool),
        "wall_pincher": torch.zeros((4, 16), dtype=torch.bool),
        "ambusher": torch.zeros((4, 16), dtype=torch.bool),
    }
    role_masks["cut_off"][:, 0:3] = True
    role_masks["corpse_vulture"][:, 3:6] = True
    role_masks["wall_pincher"][:, 6:9] = True
    role_masks["ambusher"][:, 9:12] = True
    base_acts = torch.full((4, 16), 2, dtype=torch.long)
    fused_acts = scripted_multi_opponent_actions(sim_a, role_masks, base_acts)
    manual_acts = base_acts.clone()
    for b_name, b_mask in role_masks.items():
        manual_acts = torch.where(b_mask, SCRIPTED_OPPONENT_REGISTRY[b_name](sim_a), manual_acts)
    assert torch.equal(fused_acts, manual_acts)

    # Mixed-world 7v7 head-to-head vs food_seeking across 4 dense worlds.
    h2h_cfg = GameV3Config(arena_radius=140.0, num_snakes=14)
    for opp_name, opp_fn in new_bots:
        sim = GameV3Sim(h2h_cfg, num_envs=4, device="cpu", seeds=[20261220 + i for i in range(4)])
        mask_bot = torch.zeros((4, 14), dtype=torch.bool)
        mask_bot[0::2, :7] = True
        mask_bot[1::2, 7:] = True
        bot_kills = 0
        food_kills = 0
        bot_deaths = 0
        food_deaths = 0
        for t in range(440):
            act_b = opp_fn(sim)
            act_f = food_seeking_actions(sim)
            info = sim.step(torch.where(mask_bot, act_b, act_f))
            if t >= 60:
                died = info.died
                ks = info.killer_id
                bot_deaths += int((died & mask_bot).sum().item())
                food_deaths += int((died & (~mask_bot)).sum().item())
                valid_k = died & (ks >= 0) & (ks < 14)
                if bool(valid_k.any().item()):
                    killer_is_bot = torch.gather(mask_bot, 1, ks.clamp(0, 13).to(torch.int64))
                    bot_kills += int((valid_k & (~mask_bot) & killer_is_bot).sum().item())
                    food_kills += int((valid_k & mask_bot & (~killer_is_bot)).sum().item())
        assert bot_kills > food_kills, f"{opp_name} kills {bot_kills} <= {food_kills}"
        assert bot_deaths < food_deaths, f"{opp_name} deaths {bot_deaths} >= {food_deaths}"


def test_anchor_pool_v2_seat_split_sha_resolution_and_heldout_seed_bank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--anchor-pool v2` & `--anchor-seed-bank heldout` wire cleanly with zero local paths."""
    mac_users_prefix = "/" + "Users/"
    for py_file in sorted((ROOT / "research" / "v3_ppo").glob("*.py")):
        txt = py_file.read_text(encoding="utf-8")
        assert mac_users_prefix not in txt, f"Hard-coded Mac path in {py_file}"

    assert anchor_eval_mod.ANCHOR_HELDOUT_EVAL_SEED != DEFAULT_EVAL_SEED
    assert anchor_eval_mod.ANCHOR_SEED_BANKS == {
        "dev": DEFAULT_EVAL_SEED,
        "heldout": anchor_eval_mod.ANCHOR_HELDOUT_EVAL_SEED,
    }
    assert anchor_eval_mod.ANCHOR_POOL_V2_SCRIPTED_OPPONENTS == (
        "cut_off",
        "corpse_vulture",
        "wall_pincher",
        "ambusher",
    )
    assert anchor_eval_mod.ANCHOR_POOL_V2_OPPONENT_SEAT_COUNTS == (4, 3, 3, 1, 2, 2, 1)
    assert sum(anchor_eval_mod.ANCHOR_POOL_V2_OPPONENT_SEAT_COUNTS) == 16
    assert sum(anchor_eval_mod.ANCHOR_POOL_V2_OPPONENT_SEAT_COUNTS[:3]) == 10  # >50% neural

    # Non-uniform seat assignment check on 24 snakes (8 candidate + 16 pool seats).
    seats_v2 = build_anchor_seat_assignment(
        3,
        24,
        8,
        7,
        seed=20261112,
        opponent_seat_counts=anchor_eval_mod.ANCHOR_POOL_V2_OPPONENT_SEAT_COUNTS,
    )
    expected_role_counts = [8, 4, 3, 3, 1, 2, 2, 1]
    for r_id, exp_c in enumerate(expected_role_counts):
        assert torch.all((seats_v2 == r_id).sum(dim=1) == exp_c)
    with pytest.raises(ValueError, match="sum\\(opponent_seat_counts\\)"):
        build_anchor_seat_assignment(
            2, 24, 8, 7, seed=1, opponent_seat_counts=(4, 3, 3, 1, 2, 2, 2)
        )

    # Build synthetic 24-snake checkpoints (g1, plateau, rwakc2, mnrc1 M, plus unused extra)
    # and monkeypatch ANCHOR_POOL_V2_REFERENCE_SPECS to test full v2 SHA-matching hermetically.
    c_g1, _ = _make_tiny_light_checkpoint(
        tmp_path, name="syn_g1", net_size="S", seed=2101, arena_radius=85.0, num_snakes=24
    )
    c_plat, _ = _make_tiny_light_checkpoint(
        tmp_path, name="syn_plat", net_size="S", seed=2102, arena_radius=85.0, num_snakes=24
    )
    r_rwakc2, _ = _make_tiny_light_checkpoint(
        tmp_path, name="syn_rwakc2", net_size="S", seed=2103, arena_radius=85.0, num_snakes=24
    )
    r_med, _ = _make_tiny_light_checkpoint(
        tmp_path, name="syn_mnrc1", net_size="M", seed=2104, arena_radius=85.0, num_snakes=24
    )
    r_extra, _ = _make_tiny_light_checkpoint(
        tmp_path, name="syn_unused", net_size="S", seed=2105, arena_radius=85.0, num_snakes=24
    )

    syn_specs = (
        anchor_eval_mod.AnchorPoolReferenceSpec("syn_g1", "S", sha256_file(c_g1), 4),
        anchor_eval_mod.AnchorPoolReferenceSpec("syn_rwakc2", "S", sha256_file(r_rwakc2), 3),
        anchor_eval_mod.AnchorPoolReferenceSpec("syn_mnrc1", "M", sha256_file(r_med), 3),
    )
    monkeypatch.setattr(anchor_eval_mod, "ANCHOR_POOL_V2_REFERENCE_SPECS", syn_specs)

    # Missing required reference SHA-256 is refused cleanly.
    with pytest.raises(ValueError, match="missing: syn_mnrc1"):
        prepare_v3_ppo_packet(
            tmp_path / "pkt_v2_missing_ref",
            commit="HEAD",
            mode="eval",
            gpu="L4",
            eval_mode="anchor",
            anchor_pool="v2",
            eval_candidates=(c_g1, c_plat),
            eval_references=(c_g1, r_rwakc2),
            assume_ms_per_tick=30.0,
            allow_missing_canary_receipt=True,
            output_dir=tmp_path / "out_v2_missing_ref",
            allow_unmerged_commit=True,
        )

    # Seed bank conflict with explicit seed is refused on both prepare and arena_eval CLIs.
    with pytest.raises(
        ValueError, match="Conflicting seed=20261112 and anchor_seed_bank='heldout'"
    ):
        prepare_v3_ppo_packet(
            tmp_path / "pkt_bad_bank",
            commit="HEAD",
            mode="eval",
            gpu="L4",
            eval_mode="anchor",
            anchor_pool="v2",
            anchor_seed_bank="heldout",
            anchor_seed=DEFAULT_EVAL_SEED,
            eval_candidates=(c_g1,),
            eval_references=(c_g1, r_rwakc2, r_med),
            assume_ms_per_tick=30.0,
            allow_missing_canary_receipt=True,
            output_dir=tmp_path / "out_bad_bank",
            allow_unmerged_commit=True,
        )

    # Superset + reversed --references list file resolves exact 3 v2 refs & deduplicates c_g1!
    ref_list_txt = tmp_path / "refs_superset.txt"
    ref_list_txt.write_text(f"{r_extra}\n{r_med}\n{r_rwakc2}\n", encoding="utf-8")

    can_pkt = prepare_v3_ppo_packet(
        tmp_path / "pkt_v2_can",
        commit="HEAD",
        mode="canary",
        gpu="L4",
        eval_mode="anchor",
        anchor_pool="v2",
        anchor_seed_bank="heldout",
        eval_candidates=(c_g1, c_plat),
        eval_references=(ref_list_txt,),
        anchor_worlds=2,
        eval_burnin_ticks=4,
        eval_window_ticks=12,
        anchor_telemetry=True,
        output_dir=tmp_path / "out_v2_can",
        allow_unmerged_commit=True,
    )
    can_mf = json.loads(Path(can_pkt["manifest_path"]).read_text(encoding="utf-8"))
    assert can_mf["env"]["V3_PPO_ANCHOR_POOL"] == "v2"
    assert can_mf["env"]["V3_PPO_ANCHOR_SEED_BANK"] == "heldout"
    assert can_mf["env"]["V3_PPO_ANCHOR_SCRIPTED"] == "cut_off,corpse_vulture,wall_pincher,ambusher"
    colab_schema.validate_manifest(can_mf)
    colab_supervisor.validate(can_mf)
    colab_canary.check(can_mf, ROOT)
    rcpt = _build_synthetic_canary_receipt(can_mf, "L4")

    ev_pkt = prepare_v3_ppo_packet(
        tmp_path / "pkt_v2_ev",
        commit="HEAD",
        mode="eval",
        gpu="L4",
        eval_mode="anchor",
        anchor_pool="v2",
        anchor_seed_bank="heldout",
        eval_candidates=(c_g1, c_plat),
        eval_references=(ref_list_txt,),
        anchor_worlds=2,
        eval_burnin_ticks=4,
        eval_window_ticks=12,
        anchor_telemetry=True,
        canary_receipt=rcpt,
        output_dir=tmp_path / "out_v2_ev",
        allow_unmerged_commit=True,
    )
    ev_ledger = json.loads((tmp_path / "pkt_v2_ev" / "verified-ledger.json").read_text())
    # r_extra was filtered out; c_g1 deduplicated -> exactly 4 policies in bundle!
    assert len(ev_ledger["eval_policies"]) == 4
    assert ev_ledger["anchor_eval"]["anchor_pool"] == "v2"
    assert ev_ledger["anchor_eval"]["seed_bank"] == "heldout"
    assert ev_ledger["anchor_eval"]["opponent_seat_counts"] == [4, 3, 3, 1, 2, 2, 1]
    assert ev_ledger["anchor_eval"]["reference_sha256s"] == [
        sha256_file(c_g1),
        sha256_file(r_rwakc2),
        sha256_file(r_med),
    ]
    ev_mf = json.loads(Path(ev_pkt["manifest_path"]).read_text(encoding="utf-8"))
    assert ev_mf["env"]["V3_PPO_EVAL_SEED"] == str(anchor_eval_mod.ANCHOR_HELDOUT_EVAL_SEED)

    # Run staged Colab-style CLI (passing both --seed and --anchor-seed-bank as job.sh does)
    # after deleting original checkpoint files to prove zero local path dependency on Colab!
    moved_dir = tmp_path / "moved_away"
    moved_dir.mkdir()
    for src_f in (c_g1, c_plat, r_rwakc2, r_med, r_extra):
        shutil.move(str(src_f), str(moved_dir / src_f.name))

    capsys.readouterr()
    out_run = tmp_path / "out_v2_run"
    rc = arena_eval_main(
        [
            "--input-dir",
            str(tmp_path / "pkt_v2_ev" / "inputs"),
            "--ledger",
            str(tmp_path / "pkt_v2_ev" / "inputs" / "verified-ledger.json"),
            "--mode",
            "anchor",
            "--anchor-pool",
            "v2",
            "--anchor-seed-bank",
            "heldout",
            "--seed",
            str(anchor_eval_mod.ANCHOR_HELDOUT_EVAL_SEED),
            "--num-envs",
            "2",
            "--burnin-ticks",
            "4",
            "--window-ticks",
            "12",
            "--anchor-telemetry",
            "--bootstrap-samples",
            "50",
            "--device",
            "cpu",
            "--output-dir",
            str(out_run),
        ]
    )
    assert rc == 0
    res_v2 = json.loads((out_run / "eval_result.json").read_text(encoding="utf-8"))
    assert res_v2["anchor_pool"] == "v2"
    assert res_v2["seed_bank"] == "heldout"
    assert res_v2["seed"] == anchor_eval_mod.ANCHOR_HELDOUT_EVAL_SEED
    assert [o["seats_per_world"] for o in res_v2["reference_pool"]["opponents"]] == [
        4.0,
        3.0,
        3.0,
        1.0,
        2.0,
        2.0,
        1.0,
    ]
    md_v2 = (out_run / "summary.md").read_text(encoding="utf-8")
    assert "**Pool:** `v2`" in md_v2
    assert "**Seed Bank:** `heldout`" in md_v2

    # anchor_combine refuses merging v2 session with a modified-pool session.
    bad_v1_dir = tmp_path / "fake_v1_sess"
    bad_v1_dir.mkdir()
    fake_v1 = copy.deepcopy(res_v2)
    fake_v1.pop("anchor_pool", None)
    fake_v1["eval_config"].pop("anchor_pool", None)
    (bad_v1_dir / "eval_result.json").write_text(json.dumps(fake_v1) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="anchor_pool"):
        combine_anchor_results(tmp_path / "comb_bad_pool", [out_run, bad_v1_dir])


def test_anchor_ms_per_tick_weights_tactical_bots_1p3x_cut_off() -> None:
    """Each new tactical bot costs ~1.3x `cut_off`'s per-tick scripted overhead in sizing."""
    common_kw: dict[str, Any] = {
        "num_envs": 24,
        "num_snakes": 24,
        "learner_slots": 8,
        "cand_net_size": "S",
        "ref_net_sizes": (),
    }
    ms_none = _estimate_anchor_ms_per_tick("L4", scripted_opponents=(), **common_kw)
    ms_cut_off = _estimate_anchor_ms_per_tick("L4", scripted_opponents=("cut_off",), **common_kw)
    cut_off_delta = ms_cut_off - ms_none
    assert cut_off_delta > 0.0

    with_refs_kw = {**common_kw, "ref_net_sizes": ("S", "S")}
    ms_cut_off_refs = _estimate_anchor_ms_per_tick(
        "L4", scripted_opponents=("cut_off",), **with_refs_kw
    )
    for bot in ("coiler", "corpse_vulture", "wall_pincher", "ambusher"):
        ms_bot = _estimate_anchor_ms_per_tick("L4", scripted_opponents=(bot,), **common_kw)
        assert (ms_bot - ms_none) == pytest.approx(1.3 * cut_off_delta, rel=1e-3), bot
        ms_bot_refs = _estimate_anchor_ms_per_tick(
            "L4", scripted_opponents=(bot,), **with_refs_kw
        )
        assert (ms_bot_refs - ms_cut_off_refs) == pytest.approx(
            0.3 * cut_off_delta, rel=1e-3
        ), bot

    ms_v1_pair = _estimate_anchor_ms_per_tick(
        "L4", scripted_opponents=("cut_off", "head_evader"), **common_kw
    )
    ms_tactical_pair = _estimate_anchor_ms_per_tick(
        "L4", scripted_opponents=("coiler", "corpse_vulture"), **common_kw
    )
    assert (ms_tactical_pair - ms_none) == pytest.approx(1.3 * (ms_v1_pair - ms_none), rel=1e-3)


def test_anchor_canary_smoke_records_pool_and_scripted_and_refuses_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eval canary smoke records `anchor_pool` & `scripted_opponents`; prepare refuses mismatch."""
    c_g1 = _write_synthetic_light_checkpoint_fast(
        tmp_path / "sm_g1" / "light_u0000100.pt", net_size="S", seed=3101
    )
    r_rw = _write_synthetic_light_checkpoint_fast(
        tmp_path / "sm_rw" / "light_u0000200.pt", net_size="S", seed=3102
    )
    r_md = _write_synthetic_light_checkpoint_fast(
        tmp_path / "sm_md" / "light_u0000300.pt", net_size="M", seed=3103
    )
    syn_specs = (
        anchor_eval_mod.AnchorPoolReferenceSpec("sm_g1", "S", sha256_file(c_g1), 4),
        anchor_eval_mod.AnchorPoolReferenceSpec("sm_rw", "S", sha256_file(r_rw), 3),
        anchor_eval_mod.AnchorPoolReferenceSpec("sm_md", "M", sha256_file(r_md), 3),
    )
    monkeypatch.setattr(anchor_eval_mod, "ANCHOR_POOL_V2_REFERENCE_SPECS", syn_specs)

    can_pkt = prepare_v3_ppo_packet(
        tmp_path / "pkt_can_v2",
        commit="HEAD",
        mode="canary",
        gpu="L4",
        eval_mode="anchor",
        anchor_pool="v2",
        eval_candidates=(c_g1,),
        eval_references=(c_g1, r_rw, r_md),
        anchor_worlds=1,
        eval_burnin_ticks=2,
        eval_window_ticks=6,
        output_dir=tmp_path / "out_can_v2",
        allow_unmerged_commit=True,
    )
    can_mf = json.loads(Path(can_pkt["manifest_path"]).read_text(encoding="utf-8"))
    rcpt_v2 = _build_synthetic_canary_receipt(can_mf, "L4")
    v2_exports = rcpt_v2.parent / "exports"
    checks_doc = json.loads((v2_exports / "canary_checks.json").read_text())
    smoke_doc = checks_doc["eval_canary_smoke"]
    assert smoke_doc["anchor_pool"] == "v2"
    assert smoke_doc["scripted_opponents"] == [
        "cut_off",
        "corpse_vulture",
        "wall_pincher",
        "ambusher",
    ]

    # Refuses sizing a non-v2 (pool=None) anchor eval from a v2 canary receipt.
    with pytest.raises(ValueError, match="anchor_pool='v2' does not match packet anchor_pool=None"):
        prepare_v3_ppo_packet(
            tmp_path / "pkt_mismatch_pool",
            commit="HEAD",
            mode="eval",
            gpu="L4",
            eval_mode="anchor",
            eval_candidates=(c_g1,),
            eval_references=(r_rw,),
            anchor_worlds=1,
            eval_burnin_ticks=2,
            eval_window_ticks=6,
            canary_receipt=rcpt_v2,
            output_dir=tmp_path / "out_mismatch_pool",
            allow_unmerged_commit=True,
        )

    # Build a pool=None receipt with scripted_opponents=["cut_off", "coiler"] and verify a packet
    # requesting default scripted_opponents=["cut_off", "head_evader"] is refused.
    custom_exports_tpl = tmp_path / "custom_exports_tpl"
    shutil.copytree(v2_exports, custom_exports_tpl)
    custom_checks = copy.deepcopy(checks_doc)
    custom_checks["eval_canary_smoke"]["anchor_pool"] = None
    custom_checks["eval_canary_smoke"]["scripted_opponents"] = ["cut_off", "coiler"]
    (custom_exports_tpl / "canary_checks.json").write_text(
        json.dumps(custom_checks, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    can_custom = prepare_v3_ppo_packet(
        tmp_path / "pkt_can_custom",
        commit="HEAD",
        mode="canary",
        gpu="L4",
        eval_mode="anchor",
        anchor_scripted="cut_off,coiler",
        eval_candidates=(c_g1,),
        eval_references=(r_rw,),
        anchor_worlds=1,
        eval_burnin_ticks=2,
        eval_window_ticks=6,
        output_dir=tmp_path / "out_can_custom",
        allow_unmerged_commit=True,
    )
    rcpt_custom = _build_synthetic_canary_receipt(
        json.loads(Path(can_custom["manifest_path"]).read_text(encoding="utf-8")),
        "L4",
        shared_exports_src=custom_exports_tpl,
    )

    with pytest.raises(ValueError, match="scripted_opponents=\\['cut_off', 'coiler'\\]"):
        prepare_v3_ppo_packet(
            tmp_path / "pkt_mismatch_scr",
            commit="HEAD",
            mode="eval",
            gpu="L4",
            eval_mode="anchor",
            eval_candidates=(c_g1,),
            eval_references=(r_rw,),
            anchor_worlds=1,
            eval_burnin_ticks=2,
            eval_window_ticks=6,
            canary_receipt=rcpt_custom,
            output_dir=tmp_path / "out_mismatch_scr",
            allow_unmerged_commit=True,
        )


def test_anchor_pool_refuses_reference_labels(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--anchor-pool` refuses `--reference-labels` in both `prepare` and `arena_eval`."""
    c1 = _write_synthetic_light_checkpoint_fast(
        tmp_path / "rl_c1" / "light_u0000100.pt", net_size="S", seed=3201
    )
    r1 = _write_synthetic_light_checkpoint_fast(
        tmp_path / "rl_r1" / "light_u0000200.pt", net_size="S", seed=3202
    )
    with pytest.raises(ValueError, match="Cannot combine --anchor-pool with --reference-labels"):
        prepare_v3_ppo_packet(
            tmp_path / "pkt_pool_ref_lbl",
            commit="HEAD",
            mode="eval",
            gpu="L4",
            eval_mode="anchor",
            anchor_pool="v2",
            eval_candidates=(c1,),
            eval_references=(r1,),
            eval_reference_labels=("wrong_label",),
            assume_ms_per_tick=30.0,
            allow_missing_canary_receipt=True,
            output_dir=tmp_path / "out_pool_ref_lbl",
            allow_unmerged_commit=True,
        )

    capsys.readouterr()
    with pytest.raises(SystemExit) as exc_info:
        arena_eval_main(
            [
                "--mode",
                "anchor",
                "--anchor-pool",
                "v2",
                "--candidates",
                str(c1),
                "--references",
                str(r1),
                "--reference-labels",
                "wrong_label",
                "--device",
                "cpu",
                "--output-dir",
                str(tmp_path / "out_cli_pool_ref_lbl"),
            ]
        )
    assert exc_info.value.code == 2
    assert "Cannot combine --anchor-pool with --reference-labels" in capsys.readouterr().err


def test_anchor_combine_warns_on_code_commit_mismatch_and_equates_dev_seed_bank_with_20261112(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`anchor_combine` warns (not refuses) on `code_commit` diff & equates `dev`==`20261112`."""
    c1, _ = _make_tiny_light_checkpoint(
        tmp_path, name="cb_c1", net_size="S", seed=3301, arena_radius=65.0, num_snakes=6
    )
    c2, _ = _make_tiny_light_checkpoint(
        tmp_path, name="cb_c2", net_size="S", seed=3302, arena_radius=65.0, num_snakes=6
    )
    r1, _ = _make_tiny_light_checkpoint(
        tmp_path, name="cb_r1", net_size="S", seed=3303, arena_radius=65.0, num_snakes=6
    )
    pol_c1 = load_eval_policy(c1, label="cb_c1", device="cpu")
    pol_c2 = load_eval_policy(c2, label="cb_c2", device="cpu")
    pol_r1 = load_eval_policy(r1, label="cb_r1", device="cpu")

    res_seed = evaluate_anchor(
        [pol_c1],
        [pol_r1],
        scripted_opponents=("cut_off",),
        num_envs=2,
        learner_slots=2,
        burnin_ticks=4,
        window_ticks=12,
        seed=DEFAULT_EVAL_SEED,
        bootstrap_samples=20,
    )
    res_dev = evaluate_anchor(
        [pol_c2],
        [pol_r1],
        scripted_opponents=("cut_off",),
        num_envs=2,
        learner_slots=2,
        burnin_ticks=4,
        window_ticks=12,
        seed=DEFAULT_EVAL_SEED,
        seed_bank="dev",
        bootstrap_samples=20,
    )
    res_seed["code_commit"] = "11111111deadbeef"
    res_dev["code_commit"] = "22222222cafebabe"

    dir_a = tmp_path / "sess_raw_seed"
    dir_b = tmp_path / "sess_dev_bank"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "eval_result.json").write_text(json.dumps(res_seed) + "\n", encoding="utf-8")
    (dir_b / "eval_result.json").write_text(json.dumps(res_dev) + "\n", encoding="utf-8")

    capsys.readouterr()
    comb_info = combine_anchor_results(tmp_path / "comb_dev_ok", [dir_a, dir_b])
    err_out = capsys.readouterr().err
    assert "WARNING [V3_PPO_ANCHOR_COMBINE_COMMIT_MISMATCH]" in err_out
    assert "11111111deadbeef" in err_out and "22222222cafebabe" in err_out
    assert comb_info.get("warnings")
    comb_payload = json.loads((tmp_path / "comb_dev_ok" / "eval_result.json").read_text())
    assert comb_payload["seed"] == DEFAULT_EVAL_SEED
    assert comb_payload["seed_bank"] == "dev"
    assert comb_payload["warnings"]
    comb_md = (tmp_path / "comb_dev_ok" / "summary.md").read_text(encoding="utf-8")
    assert "V3_PPO_ANCHOR_COMBINE_COMMIT_MISMATCH" in comb_md

    # Held-out bank is NOT equated with an unlabelled raw seed.
    dir_h1 = tmp_path / "sess_heldout_bank"
    dir_h2 = tmp_path / "sess_heldout_raw"
    dir_h1.mkdir()
    dir_h2.mkdir()
    doc_h1 = copy.deepcopy(res_dev)
    doc_h1["seed"] = anchor_eval_mod.ANCHOR_HELDOUT_EVAL_SEED
    doc_h1["seed_bank"] = "heldout"
    doc_h1["eval_config"]["seed_bank"] = "heldout"
    doc_h2 = copy.deepcopy(res_seed)
    doc_h2["seed"] = anchor_eval_mod.ANCHOR_HELDOUT_EVAL_SEED
    (dir_h1 / "eval_result.json").write_text(json.dumps(doc_h1) + "\n", encoding="utf-8")
    (dir_h2 / "eval_result.json").write_text(json.dumps(doc_h2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="seed_bank"):
        combine_anchor_results(tmp_path / "comb_heldout_mismatch", [dir_h1, dir_h2])


def test_anchor_pool_v2_nog1_preset_prepare_and_arena_eval_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`v2_nog1` replaces g1 [4] with mnrc1t01 [+2->5], coiler [1], head_evader [1] (16 opp)."""
    spec = anchor_eval_mod.get_anchor_pool_spec("v2_nog1")
    v2_spec = anchor_eval_mod.get_anchor_pool_spec("v2")
    assert "v2_nog1" in anchor_eval_mod.VALID_ANCHOR_POOLS
    assert spec["name"] == "v2_nog1"

    g1_sha = v2_spec["reference_specs"][0].checkpoint_sha256
    ref_specs = spec["reference_specs"]
    assert len(ref_specs) == 2
    assert all(r.checkpoint_sha256 != g1_sha for r in ref_specs)
    assert [(r.role_key, r.net_size, r.seats) for r in ref_specs] == [
        ("rwakc2-a-001:u12232", "S", 3),
        ("mnrc1t01-043:u5360", "M", 5),
    ]
    assert spec["scripted_opponents"] == (
        "cut_off",
        "corpse_vulture",
        "wall_pincher",
        "ambusher",
        "coiler",
        "head_evader",
    )
    assert spec["opponent_seat_counts"] == (3, 5, 1, 2, 2, 1, 1, 1)
    assert sum(spec["opponent_seat_counts"]) == 16

    seats = build_anchor_seat_assignment(
        3,
        24,
        8,
        len(spec["opponent_seat_counts"]),
        seed=20261112,
        opponent_seat_counts=spec["opponent_seat_counts"],
    )
    for r_id, exp_c in enumerate([8, 3, 5, 1, 2, 2, 1, 1, 1]):
        assert torch.all((seats == r_id).sum(dim=1) == exp_c)

    # Hermetic end-to-end prepare + arena_eval CLI test with synthetic checkpoints:
    from research.v3_ppo.trainer import V3PPOTrainer

    def _fast_ckpt(name: str, net_sz: str, seed_i: int) -> Path:
        cfg_c = V3PPOConfig(
            game_config=GameV3Config(arena_radius=75.0, num_snakes=24),
            num_envs=1,
            net_size=net_sz,  # type: ignore[arg-type]
            rollout_len=2,
            minibatch_size=8,
            amp=False,
            use_channels_last=False,
            eval_every_minutes=0.0,
            seed=seed_i,
        )
        p_c = tmp_path / name / "checkpoints" / "light_u0000001.pt"
        V3PPOTrainer(cfg_c, device="cpu").save_light_checkpoint(p_c)
        return p_c

    c_desc = _fast_ckpt("syn_g1_desc", "S", 4101)
    r_rwakc2 = _fast_ckpt("syn_rwakc2", "S", 4102)
    r_mnrc1 = _fast_ckpt("syn_mnrc1", "M", 4103)
    r_g1_extra = _fast_ckpt("syn_g1_unused", "S", 4104)
    syn_nog1_specs = (
        anchor_eval_mod.AnchorPoolReferenceSpec("syn_rwakc2", "S", sha256_file(r_rwakc2), 3),
        anchor_eval_mod.AnchorPoolReferenceSpec("syn_mnrc1", "M", sha256_file(r_mnrc1), 5),
    )
    monkeypatch.setattr(anchor_eval_mod, "ANCHOR_POOL_V2_NOG1_REFERENCE_SPECS", syn_nog1_specs)

    pkt_dir = tmp_path / "pkt_v2_nog1"
    out_dir = tmp_path / "out_v2_nog1"
    prepare_v3_ppo_packet(
        pkt_dir,
        commit="HEAD",
        mode="eval",
        gpu="L4",
        eval_mode="anchor",
        anchor_pool="v2_nog1",
        eval_candidates=(c_desc,),
        eval_references=(r_g1_extra, r_mnrc1, r_rwakc2),
        num_envs=2,
        eval_burnin_ticks=4,
        eval_window_ticks=8,
        assume_ms_per_tick=30.0,
        allow_missing_canary_receipt=True,
        allow_unmerged_commit=True,
        output_dir=out_dir,
    )
    ledger = json.loads((pkt_dir / "inputs" / "verified-ledger.json").read_text(encoding="utf-8"))
    assert ledger["anchor_eval"]["anchor_pool"] == "v2_nog1"
    assert ledger["anchor_eval"]["opponent_seat_counts"] == [3, 5, 1, 2, 2, 1, 1, 1]
    assert ledger["anchor_eval"]["reference_sha256s"] == [
        sha256_file(r_rwakc2),
        sha256_file(r_mnrc1),
    ]
    assert sha256_file(r_g1_extra) not in set(ledger["anchor_eval"]["reference_sha256s"])

    rc = arena_eval_main(
        [
            "--input-dir",
            str(pkt_dir / "inputs"),
            "--ledger",
            str(pkt_dir / "inputs" / "verified-ledger.json"),
            "--mode",
            "anchor",
            "--anchor-pool",
            "v2_nog1",
            "--num-envs",
            "2",
            "--burnin-ticks",
            "4",
            "--window-ticks",
            "8",
            "--bootstrap-samples",
            "20",
            "--device",
            "cpu",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    res_doc = json.loads((out_dir / "eval_result.json").read_text(encoding="utf-8"))
    assert res_doc["anchor_pool"] == "v2_nog1"
    assert [o["seats_per_world"] for o in res_doc["reference_pool"]["opponents"]] == [
        3.0,
        5.0,
        1.0,
        2.0,
        2.0,
        1.0,
        1.0,
        1.0,
    ]
