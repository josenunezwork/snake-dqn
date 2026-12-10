"""Tests for v3_ppo zero-init input adapter, g1 warm-start bit-identity, prepare, and mixed eval."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from research.arena_ppo.runtime import sha256_file
from research.game_v3.config import GameV3Config
from research.game_v3.obs import (
    DEFAULT_OBS_CONFIG,
    NUM_RASTER_CHANNELS,
    NUM_RASTER_CHANNELS_WITH_TTV,
    ObsConfig,
    build_obs,
)
from research.game_v3.scripted import food_seeking_actions
from research.game_v3.sim import GameV3Sim
from research.v3_ppo.anchor_eval import evaluate_anchor
from research.v3_ppo.arena_eval import (
    evaluate_head_to_head,
    evaluate_long_game,
    evaluate_round_robin,
    load_eval_policy,
    load_eval_policy_bundle,
)
from research.v3_ppo.arena_eval import main as arena_eval_main
from research.v3_ppo.arena_eval import (
    write_eval_policy_bundle,
    write_weights_only_eval_bundle,
)
from research.v3_ppo.config import (
    V3PPOConfig,
    assert_resume_config_compatible,
    obs_layout_from_ppo_config,
)
from research.v3_ppo.net import (
    CheckpointChannelMismatchError,
    EgoMultiScaleNet,
    EgoMultiScaleNetConfig,
)
from research.v3_ppo.prepare import prepare_v3_ppo_packet
from research.v3_ppo.trainer import V3PPOTrainer

G1_CKPT_PATH = (
    Path.home()
    / "Projects"
    / "ml"
    / "snake-dqn-artifacts"
    / "big-lever"
    / "exp"
    / "argon-20261026"
    / "v3-ppo-train-a100-g1a-002"
    / "output"
    / "exports"
    / "checkpoints"
    / "light_u0009075.pt"
)


def _make_light_ckpt(
    out_dir: Path,
    *,
    name: str,
    obs_ttv: bool = False,
    obs_cor: bool = False,
    obs_heads: bool = False,
    seed: int = 101,
) -> tuple[Path, V3PPOTrainer]:
    cfg = V3PPOConfig(
        game_config=GameV3Config(arena_radius=75.0, num_snakes=6),
        num_envs=2,
        learner_slots=6,
        net_size="S",
        rollout_len=4,
        ppo_epochs=1,
        minibatch_size=8,
        amp=False,
        use_channels_last=True,
        deterministic=True,
        seed=seed,
        eval_every_minutes=0.0,
        eval_every_updates=0,
        obs_ttv_channels=obs_ttv,
        obs_s16_corpse_lut_fix=obs_cor,
        obs_enemy_head_visibility=obs_heads,
    )
    trainer = V3PPOTrainer(cfg, device="cpu")
    trainer.train_step()
    ckpt_p = out_dir / name / "exports" / "checkpoints" / "light_u0000001.pt"
    trainer.save_light_checkpoint(ckpt_p)
    return ckpt_p, trainer


def test_hermetic_input_adapter_warm_start_bit_identity_and_channel_guards(tmp_path: Path) -> None:
    """13ch checkpoint loaded via adapter gives bit-identical outputs; non-adapter loads fail."""
    ckpt_13_path, trainer_13 = _make_light_ckpt(tmp_path, name="run_13", obs_ttv=False, seed=777)
    ckpt_13 = torch.load(ckpt_13_path, map_location="cpu", weights_only=False)
    sd_13 = ckpt_13["model_state_dict"]

    # Build real GameV3 observations with non-zero TTV channels 13..14 and identical channels 0..12.
    sim = GameV3Sim(GameV3Config(arena_radius=75.0, num_snakes=6), num_envs=3, seeds=[1, 2, 3])
    for _ in range(12):
        sim.step(food_seeking_actions(sim))
    obs_13 = build_obs(sim, obs_config=DEFAULT_OBS_CONFIG)
    obs_15 = build_obs(sim, obs_config=ObsConfig(ttv_channels=True))
    assert int(obs_15.raster_s1[:, :, 13:].max().item()) > 0
    assert torch.equal(obs_13.raster_s1, obs_15.raster_s1[:, :, :13])

    for use_cl in (False, True):
        net_13 = EgoMultiScaleNet(
            EgoMultiScaleNetConfig.from_size(
                "S",
                in_channels=NUM_RASTER_CHANNELS,
                use_channels_last=use_cl,
                use_bf16_autocast=False,
            )
        )
        net_13.load_checkpoint_state_dict(sd_13, allow_input_adapter=False)
        net_13.eval()

        net_15 = EgoMultiScaleNet(
            EgoMultiScaleNetConfig.from_size(
                "S",
                in_channels=NUM_RASTER_CHANNELS_WITH_TTV,
                use_channels_last=use_cl,
                use_bf16_autocast=False,
            )
        )
        # 1. Refuses 13ch -> 15ch load without explicit adapter flag!
        with pytest.raises(CheckpointChannelMismatchError, match="allow_input_adapter=True"):
            net_15.load_state_dict(sd_13)
        with pytest.raises(CheckpointChannelMismatchError, match="allow_input_adapter=True"):
            net_15.load_checkpoint_state_dict(sd_13, allow_input_adapter=False)

        # 2. Explicit adapter path succeeds and produces BIT-IDENTICAL policy_logits & values!
        info = net_15.load_checkpoint_state_dict(sd_13, allow_input_adapter=True)
        assert info == {
            "adapted_input_channels": True,
            "source_in_channels": 13,
            "target_in_channels": 15,
        }
        net_15.eval()

        with torch.no_grad():
            out_13 = net_13(
                obs_13.raster_s1.flatten(0, 1),
                obs_13.raster_s4.flatten(0, 1),
                obs_13.raster_s16.flatten(0, 1),
                obs_13.scalars.flatten(0, 1),
                action_mask=obs_13.action_mask.flatten(0, 1),
            )
            out_15 = net_15(
                obs_15.raster_s1.flatten(0, 1),
                obs_15.raster_s4.flatten(0, 1),
                obs_15.raster_s16.flatten(0, 1),
                obs_15.scalars.flatten(0, 1),
                action_mask=obs_15.action_mask.flatten(0, 1),
            )
        assert torch.equal(out_13.policy_logits, out_15.policy_logits)
        assert torch.equal(out_13.value_logits, out_15.value_logits)
        assert torch.equal(out_13.value, out_15.value)

        # 3. Reverse direction (15ch -> 13ch) is ALWAYS refused even with allow_input_adapter=True!
        sd_15 = net_15.state_dict()
        with pytest.raises(CheckpointChannelMismatchError, match="Cannot adapt 15-channel"):
            net_13.load_checkpoint_state_dict(sd_15, allow_input_adapter=True)

    # 4. Trainer warm-start guard vs allowed warm-start + subsequent 15ch->15ch normal resume:
    cfg_no_ws = V3PPOConfig(
        game_config=trainer_13.cfg.game_config,
        num_envs=2,
        learner_slots=6,
        net_size="S",
        rollout_len=4,
        ppo_epochs=1,
        minibatch_size=8,
        amp=False,
        use_channels_last=True,
        deterministic=True,
        seed=777,
        obs_ttv_channels=True,
        obs_warm_start_adapter=False,
        eval_every_minutes=0.0,
        eval_every_updates=0,
    )
    trainer_no_ws = V3PPOTrainer(cfg_no_ws, device="cpu")
    with pytest.raises(ValueError, match="obs_warm_start_adapter=True"):
        trainer_no_ws.load_checkpoint(ckpt_13_path, allow_recipe_change=True)

    cfg_ws = V3PPOConfig(
        game_config=trainer_13.cfg.game_config,
        num_envs=2,
        learner_slots=6,
        net_size="S",
        rollout_len=4,
        ppo_epochs=1,
        minibatch_size=8,
        amp=False,
        use_channels_last=True,
        deterministic=True,
        seed=777,
        obs_ttv_channels=True,
        obs_s16_corpse_lut_fix=True,
        obs_enemy_head_visibility=True,
        obs_warm_start_adapter=True,
        eval_every_minutes=0.0,
        eval_every_updates=0,
    )
    trainer_ws = V3PPOTrainer(cfg_ws, device="cpu")
    res_ws = trainer_ws.load_checkpoint(ckpt_13_path, allow_recipe_change=True)
    assert res_ws["updates_completed"] == 1
    trainer_ws.train_step()
    assert trainer_ws.updates_completed == 2
    # Adapter weights must receive non-zero gradients and move away from exact 0 after 1 update.
    adap_norm = sum(
        float(trainer_ws.raw_model.state_dict()[k].abs().sum().item())
        for k in EgoMultiScaleNet.input_adapter_parameter_keys()
    )
    assert adap_norm > 0.0

    # Save 15ch checkpoint at u=2 and verify resuming into another 15ch trainer preserves trained
    # adapter weights (does NOT re-zero them even when obs_warm_start_adapter=True remains set!).
    ckpt_15_u2 = tmp_path / "run_15" / "light_u0000002.pt"
    trainer_ws.save_light_checkpoint(ckpt_15_u2)
    trainer_ws_resume = V3PPOTrainer(cfg_ws, device="cpu")
    trainer_ws_resume.load_checkpoint(ckpt_15_u2, allow_recipe_change=False)
    for k in EgoMultiScaleNet.input_adapter_parameter_keys():
        assert torch.equal(
            trainer_ws_resume.raw_model.state_dict()[k],
            trainer_ws.raw_model.state_dict()[k],
        )


@pytest.mark.skipif(not G1_CKPT_PATH.is_file(), reason="Local g1 artifact checkpoint not present")
def test_real_g1_checkpoint_warm_start_bit_identity_on_real_observations() -> None:
    """Load real g1 checkpoint into 15-channel net and prove bit-identical logits & values."""
    ckpt = torch.load(G1_CKPT_PATH, map_location="cpu", weights_only=False)
    g1_cfg = V3PPOConfig.from_dict(ckpt["config"])
    sd_g1 = ckpt["model_state_dict"]

    sim = GameV3Sim(
        GameV3Config(arena_radius=150.0, num_snakes=24),
        num_envs=4,
        device="cpu",
        seeds=[20261206 + i for i in range(4)],
    )
    for _ in range(20):
        sim.step(food_seeking_actions(sim))

    obs_13 = build_obs(sim, obs_config=DEFAULT_OBS_CONFIG)
    obs_15 = build_obs(sim, obs_config=ObsConfig(ttv_channels=True))
    assert int(obs_15.raster_s1[:, :, 13:].max().item()) > 0
    assert int(obs_15.raster_s4[:, :, 13:].max().item()) > 0
    assert int(obs_15.raster_s16[:, :, 13:].max().item()) > 0

    for use_cl in (True, False):
        net_g1 = EgoMultiScaleNet(
            EgoMultiScaleNetConfig.from_size(
                g1_cfg.net_size,
                in_channels=13,
                use_channels_last=use_cl,
                use_bf16_autocast=False,
                fast_preprocess=bool(g1_cfg.fast_learner_ops),
            )
        )
        net_g1.load_checkpoint_state_dict(sd_g1, allow_input_adapter=False)
        net_g1.eval()

        net_ttv = EgoMultiScaleNet(
            EgoMultiScaleNetConfig.from_size(
                g1_cfg.net_size,
                in_channels=15,
                use_channels_last=use_cl,
                use_bf16_autocast=False,
                fast_preprocess=bool(g1_cfg.fast_learner_ops),
            )
        )
        with pytest.raises(CheckpointChannelMismatchError):
            net_ttv.load_checkpoint_state_dict(sd_g1, allow_input_adapter=False)

        adapt_meta = net_ttv.load_checkpoint_state_dict(sd_g1, allow_input_adapter=True)
        assert adapt_meta["adapted_input_channels"] is True
        net_ttv.eval()

        with torch.no_grad():
            out_g1 = net_g1(
                obs_13.raster_s1.flatten(0, 1),
                obs_13.raster_s4.flatten(0, 1),
                obs_13.raster_s16.flatten(0, 1),
                obs_13.scalars.flatten(0, 1),
                action_mask=obs_13.action_mask.flatten(0, 1),
            )
            out_ttv = net_ttv(
                obs_15.raster_s1.flatten(0, 1),
                obs_15.raster_s4.flatten(0, 1),
                obs_15.raster_s16.flatten(0, 1),
                obs_15.scalars.flatten(0, 1),
                action_mask=obs_15.action_mask.flatten(0, 1),
            )
        assert torch.equal(out_g1.policy_logits, out_ttv.policy_logits)
        assert torch.equal(out_g1.value_logits, out_ttv.value_logits)
        assert torch.equal(out_g1.value, out_ttv.value)


def test_prepare_warm_start_and_mixed_15ch_vs_13ch_evaluators(tmp_path: Path) -> None:
    """Verify prepare continuation + anchor/arena eval reading obs layout per checkpoint."""
    ckpt_13, _ = _make_light_ckpt(tmp_path, name="ref_13", obs_ttv=False, seed=111)
    ckpt_15, _ = _make_light_ckpt(
        tmp_path,
        name="cand_15",
        obs_ttv=True,
        obs_cor=True,
        obs_heads=True,
        seed=222,
    )

    # 1. `prepare --mode train` warm-start continuation from 13ch prior output dir:
    prior_13_dir = ckpt_13.parents[2]  # <tmp>/ref_13
    recipe_no_ws = {
        "reward_alive_length_coef": 0.0,
        "reward_death_penalty": 0.25,
        "entropy_coef": 0.001,
        "lr": 0.0001,
        "obs_ttv_channels": True,
        "obs_s16_corpse_lut_fix": True,
        "obs_enemy_head_visibility": True,
    }
    # Without obs_warm_start_adapter=True, prepare refuses 13ch -> 15ch continuation!
    with pytest.raises(ValueError, match="obs_warm_start_adapter=True"):
        prepare_v3_ppo_packet(
            tmp_path / "pkt_bad_ws",
            commit="HEAD",
            mode="train",
            gpu="A100",
            hours=2.0,
            prior_output_dir=prior_13_dir,
            recipe_json=json.dumps(recipe_no_ws),
            allow_recipe_change=True,
            allow_missing_canary_receipt=True,
            allow_unmerged_commit=True,
            output_dir=tmp_path / "out_bad_ws",
        )

    recipe_ws = {**recipe_no_ws, "obs_warm_start_adapter": True}
    prep_train = prepare_v3_ppo_packet(
        tmp_path / "pkt_ok_ws",
        commit="HEAD",
        mode="train",
        gpu="A100",
        hours=2.0,
        prior_output_dir=prior_13_dir,
        recipe_json=json.dumps(recipe_ws),
        allow_recipe_change=True,
        allow_missing_canary_receipt=True,
        allow_unmerged_commit=True,
        output_dir=tmp_path / "out_ok_ws",
    )
    mf_train = json.loads(Path(prep_train["manifest_path"]).read_text(encoding="utf-8"))
    staged_cfg = V3PPOConfig.from_dict(json.loads(mf_train["env"]["V3_PPO_CONFIG_JSON"]))
    assert staged_cfg.obs_ttv_channels is True
    assert staged_cfg.obs_s16_corpse_lut_fix is True
    assert staged_cfg.obs_enemy_head_visibility is True
    assert staged_cfg.obs_warm_start_adapter is True
    assert obs_layout_from_ppo_config(staged_cfg).channels == 15
    assert_resume_config_compatible(
        V3PPOConfig.from_dict(torch.load(ckpt_13, weights_only=False)["config"]),
        staged_cfg,
        allow_recipe_change=True,
    )

    # 2. Policy-only checkpoint & multi-policy bundle preserve 15ch obs_layout and 13ch obs_layout:
    po_15 = tmp_path / "cand_15.eval.pt"
    write_weights_only_eval_bundle(ckpt_15, po_15)
    pol_15 = load_eval_policy(po_15, label="cand_15", device="cpu")
    pol_13 = load_eval_policy(ckpt_13, label="ref_13", device="cpu")
    assert pol_15.obs_layout.channels == 15
    assert pol_15.obs_layout.ttv_channels is True
    assert pol_15.obs_layout.s16_corpse_lut_fix is True
    assert pol_15.obs_layout.enemy_head_visibility is True
    assert pol_13.obs_layout.channels == 13
    assert pol_13.obs_layout.ttv_channels is False

    bundle_p = tmp_path / "mixed_bundle.eval.pt"
    write_eval_policy_bundle([ckpt_15, ckpt_13], bundle_p, weights_only=True)
    loaded_bundle = load_eval_policy_bundle(bundle_p, device="cpu")
    assert [p.obs_layout.channels for p in loaded_bundle] == [15, 13]

    # 3. Anchor eval, head-to-head, round-robin, and long-game all run cleanly on 15ch vs 13ch!
    anc_res = evaluate_anchor(
        [pol_15],
        [pol_13],
        scripted_opponents=("food_seeking",),
        num_envs=2,
        learner_slots=2,
        burnin_ticks=4,
        window_ticks=12,
        seed=42,
        bootstrap_samples=50,
    )
    assert sha256_file(ckpt_15) in anc_res["results_by_sha256"]
    assert anc_res["eval_config"]["obs_layout"]["channels"] == 15

    h2h_res = evaluate_head_to_head(
        [pol_15, pol_13],
        num_envs=2,
        burnin_ticks=4,
        window_ticks=12,
        mass_bin_ticks=8,
        seed=42,
        bootstrap_samples=50,
    )
    assert len(h2h_res["per_policy"]) == 2

    rr_res = evaluate_round_robin(
        [pol_15, pol_13],
        num_envs=2,
        burnin_ticks=4,
        window_ticks=12,
        mass_bin_ticks=8,
        seed=42,
        bootstrap_samples=50,
        batched=True,
    )
    assert len(rr_res["standings"]) == 2

    lg_res = evaluate_long_game(
        pol_15,
        num_envs=2,
        burnin_ticks=4,
        window_ticks=12,
        learner_slots=2,
        opponent_policy="food_seeking",
        num_world_age_bins=6,
        seed=42,
    )
    assert lg_res["policies"][0]["obs_layout"]["channels"] == 15

    # 4. End-to-end `prepare --mode eval --eval-mode anchor` + `arena_eval.main` with 15ch vs 13ch:
    eval_pkt_dir = tmp_path / "pkt_eval_mixed"
    eval_out_dir = tmp_path / "out_eval_mixed"
    prepare_v3_ppo_packet(
        eval_pkt_dir,
        commit="HEAD",
        mode="eval",
        gpu="L4",
        eval_mode="anchor",
        eval_candidates=[ckpt_15],
        eval_references=[ckpt_13],
        learner_slots=2,
        num_envs=2,
        eval_burnin_ticks=4,
        eval_window_ticks=12,
        allow_missing_canary_receipt=True,
        allow_unmerged_commit=True,
        output_dir=eval_out_dir,
    )
    rc = arena_eval_main(
        [
            "--input-dir",
            str(eval_pkt_dir / "inputs"),
            "--ledger",
            str(eval_pkt_dir / "inputs" / "verified-ledger.json"),
            "--num-envs",
            "2",
            "--learner-slots",
            "2",
            "--burnin-ticks",
            "4",
            "--window-ticks",
            "12",
            "--bootstrap-samples",
            "50",
            "--device",
            "cpu",
            "--output-dir",
            str(eval_out_dir),
        ]
    )
    assert rc == 0
    assert (eval_out_dir / "eval_result.json").is_file()


def test_hermetic_mixed_obs_layout_in_league_and_prepare_packet(tmp_path: Path) -> None:
    """15ch ttv learner runs with 13ch historical checkpoints (+ 15ch self-snapshots) and stages."""
    from research.v3_ppo.league import load_historical_pool_members

    ckpt_13, _ = _make_light_ckpt(tmp_path, name="hist_13", obs_ttv=False, seed=303)
    ckpt_15_init, _ = _make_light_ckpt(
        tmp_path, name="hist_15", obs_ttv=True, obs_cor=True, obs_heads=True, seed=404
    )

    for reassign_mode in ("periodic", "respawn"):
        cfg_15 = V3PPOConfig(
            game_config=GameV3Config(arena_radius=75.0, num_snakes=6),
            num_envs=6,
            league_learner_slots=3,
            league_historical_slots=2,
            league_scripted_slots=1,
            league_scripted_opponents=("coiler", "head_evader"),
            league_sampling="uniform",
            league_reassign_mode=reassign_mode,
            league_resample_every_updates=1,
            league_self_snapshot_every_updates=1,
            league_max_pool_size=4,
            net_size="S",
            rollout_len=4,
            ppo_epochs=1,
            minibatch_size=12,
            amp=False,
            use_channels_last=True,
            deterministic=True,
            seed=909,
            eval_every_minutes=0.0,
            eval_every_updates=0,
            obs_ttv_channels=True,
            obs_s16_corpse_lut_fix=True,
            obs_enemy_head_visibility=True,
        )
        # Update 1 with only 13ch staged member -> 1 bootstrap + 2 * rollout_len builds
        tr = V3PPOTrainer(cfg_15, device="cpu", historical_pool=[ckpt_13])
        assert tr.league is not None
        assert tr.obs_layout.channels == 15
        assert [m.obs_layout.channels for m in tr.league.pool] == [13]

        tr.train_step()
        obs_u1 = tr.obs_builds_executed
        assert obs_u1 == 1 + 2 * cfg_15.rollout_len
        assert [m.obs_layout.channels for m in tr.league.pool] == [13, 15]

        if reassign_mode == "respawn":
            # Force a historical snake respawn on the next step to exercise device-side regrouping
            h_slot0 = int(tr.league._hist_slots_by_world[0, 0])
            tr.sim.alive[0, h_slot0] = False
            tr.sim.respawn_timer[0, h_slot0] = 0
            tr.league.resample_worlds(sim=tr.sim)

        # Update 2: both 13ch staged and 15ch self:u1 active -> 3 * rollout_len builds
        tr.train_step()
        assert tr.updates_completed == 2
        active_ch = {
            tr.league.pool[p_i].obs_layout.channels
            for p_i in set(tr.league._world_hist_pool_idx.reshape(-1).tolist())
        }
        assert active_ch == {13, 15}
        assert (tr.obs_builds_executed - obs_u1) == 3 * cfg_15.rollout_len
        total_grp_rows = sum(g.learner_index.count for g in tr.league._active_hist_obs_groups)
        assert total_grp_rows == cfg_15.num_envs * cfg_15.league_historical_slots

        if reassign_mode == "periodic":
            light_mix = tmp_path / "mixed_league_light_u0000002.pt"
            tr.save_light_checkpoint(light_mix)
            tr_res = V3PPOTrainer(
                cfg_15, device="cpu", historical_pool=[ckpt_13, ckpt_15_init]
            )
            tr_res.load_checkpoint(light_mix)
            assert tr_res.league is not None
            assert 13 in [m.obs_layout.channels for m in tr_res.league.pool]
            assert 15 in [m.obs_layout.channels for m in tr_res.league.pool]

    # Spatial geometry mismatch (e.g. fine_size 16 vs 24) is still refused:
    bad_layout = obs_layout_from_ppo_config(cfg_15)
    bad_layout_diff_geom = type(bad_layout)(
        **{**bad_layout.to_dict(), "fine_size": 16, "scales": bad_layout.scales}
    )
    with pytest.raises(ValueError, match="geometry does not match"):
        load_historical_pool_members(
            cfg=cfg_15,
            obs_layout=bad_layout_diff_geom,
            device=torch.device("cpu"),
            checkpoint_paths=[ckpt_13],
        )

    # Packet preparation accepts 13ch --historical-pool in a 15ch ttv training recipe:
    from tests.test_v3_ppo_league import _save_dummy_light_ckpt

    std_13_ckpt = _save_dummy_light_ckpt(
        tmp_path / "std_13_pool.pt", seed=505, game_cfg=GameV3Config()
    )
    train_pkt = tmp_path / "pkt_train_15ch_with_13ch_pool"
    res = prepare_v3_ppo_packet(
        train_pkt,
        commit="HEAD",
        mode="train",
        gpu="L4",
        attempt="mixobs001",
        hours=0.5,
        num_envs=4,
        rollout_len=4,
        eval_every_minutes=0.0,
        historical_pool=[std_13_ckpt],
        recipe_json=json.dumps(
            {
                "league_learner_slots": 16,
                "league_historical_slots": 4,
                "league_scripted_slots": 4,
                "league_reassign_mode": "periodic",
                "minibatch_size": 32,
                "obs_ttv_channels": True,
                "obs_s16_corpse_lut_fix": True,
                "obs_enemy_head_visibility": True,
            }
        ),
        allow_missing_canary_receipt=True,
        allow_unmerged_commit=True,
    )
    assert res["historical_pool_upload"]["num_policies"] == 1


@pytest.mark.skipif(not G1_CKPT_PATH.is_file(), reason="Local g1 checkpoint artifact not present")
def test_real_g1_13ch_as_historical_member_of_ttv_learner_cpu_update(tmp_path: Path) -> None:
    """Real g1 (13-ch) runs as a historical league member of a 15-ch ttv learner for 1 update."""
    cfg_ttv = V3PPOConfig(
        game_config=GameV3Config(),
        num_envs=2,
        league_learner_slots=16,
        league_historical_slots=4,
        league_scripted_slots=4,
        league_scripted_opponents=("coiler", "corpse_vulture", "wall_pincher", "head_evader"),
        league_reassign_mode="periodic",
        league_self_snapshot_every_updates=1,
        league_max_pool_size=4,
        net_size="S",
        rollout_len=2,
        ppo_epochs=1,
        minibatch_size=32,
        amp=False,
        use_channels_last=True,
        deterministic=True,
        seed=1207,
        eval_every_minutes=0.0,
        eval_every_updates=0,
        obs_ttv_channels=True,
        obs_s16_corpse_lut_fix=True,
        obs_enemy_head_visibility=True,
    )
    trainer = V3PPOTrainer(cfg_ttv, device="cpu", historical_pool=[G1_CKPT_PATH])
    assert trainer.league is not None
    assert trainer.obs_layout.channels == 15
    assert len(trainer.league.pool) == 1
    assert trainer.league.pool[0].obs_layout.channels == 13

    trainer.train_step()
    assert trainer.updates_completed == 1
    assert trainer.obs_builds_executed == 1 + 2 * cfg_ttv.rollout_len
    assert trainer.league.pool[0].seat_ticks > 0
    assert [m.obs_layout.channels for m in trainer.league.pool] == [13, 15]


def test_mixed_obs_layout_respawn_reuses_obs_batches_within_same_layout(tmp_path: Path) -> None:
    """Respawning within the same ObsConfig reuses LearnerIndex/ObservationBatch in mixed pools."""
    import numpy as np

    from research.game_v3.sim import StepInfo

    ckpt_13, _ = _make_light_ckpt(tmp_path, name="m2_hist_13", obs_ttv=False, seed=601)
    ckpt_15a, _ = _make_light_ckpt(
        tmp_path, name="m2_hist_15a", obs_ttv=True, obs_cor=True, obs_heads=True, seed=602
    )
    ckpt_15b, _ = _make_light_ckpt(
        tmp_path, name="m2_hist_15b", obs_ttv=True, obs_cor=True, obs_heads=True, seed=603
    )
    cfg = V3PPOConfig(
        game_config=GameV3Config(arena_radius=75.0, num_snakes=6),
        num_envs=4,
        league_learner_slots=3,
        league_historical_slots=2,
        league_scripted_slots=1,
        league_scripted_opponents=("coiler", "head_evader"),
        league_sampling="pfsp",
        league_reassign_mode="respawn",
        net_size="S",
        rollout_len=2,
        ppo_epochs=1,
        minibatch_size=12,
        amp=False,
        use_channels_last=False,
        deterministic=True,
        seed=919,
        eval_every_minutes=0.0,
        eval_every_updates=0,
        obs_ttv_channels=True,
        obs_s16_corpse_lut_fix=True,
        obs_enemy_head_visibility=True,
    )
    tr = V3PPOTrainer(cfg, device="cpu", historical_pool=[ckpt_13, ckpt_15a, ckpt_15b])
    assert tr.league is not None
    league = tr.league

    # Seed an explicit mixed assignment: env 0 gets member 0 (13ch), envs 1..3 get member 1 (15ch)
    league._world_hist_pool_idx = np.array([[0, 0], [1, 1], [1, 1], [1, 2]], dtype=np.int64)
    league._rebuild_device_caches()
    assert len(league._active_hist_obs_groups) == 2
    prev_indices = [g.learner_index for g in league._active_hist_obs_groups]
    prev_batches = [g.obs_batch for g in league._active_hist_obs_groups]

    # Bias PFSP strongly toward member 2 (also 15ch) and member 1 (15ch), ~0 toward member 0 (13ch),
    # then respawn a 15ch seat until it switches from member 1 -> member 2 (same 15ch ObsConfig!).
    league.pool[0].win_rate_ema = 0.95  # score 0.05 -> tiny weight
    league.pool[1].win_rate_ema = 0.95  # score 0.05 -> tiny weight
    league.pool[2].win_rate_ema = 0.00  # score 1.00 -> >99% weight
    league._pool_cdf_cache_key = None

    target_slot = int(league._hist_slots_by_world[1, 0])
    for _ in range(8):
        if int(league._hist_pool_idx_dev[1, 0].item()) == 2:
            break
        ls = torch.zeros((4, 6), dtype=torch.bool)
        ls[1, target_slot] = True
        pl = torch.full((4, 6), 10, dtype=torch.int32)
        league.record_step_stats(
            info=StepInfo(
                alive=torch.ones((4, 6), dtype=torch.bool),
                life_start=ls,
                died=torch.zeros((4, 6), dtype=torch.bool),
                truncated=torch.zeros((4, 6), dtype=torch.bool),
                in_respawn_delay=torch.zeros((4, 6), dtype=torch.bool),
                length=pl,
                prev_length=pl,
                mass_eaten=torch.zeros((4, 6), dtype=torch.int32),
                killer_id=torch.full((4, 6), -1, dtype=torch.int32),
                kill_credit=torch.zeros((4, 6), dtype=torch.int32),
                life_age=torch.ones((4, 6), dtype=torch.int32),
            ),
            acted_es=~ls,
            learner_index=tr.learner_index,
        )
    assert int(league._hist_pool_idx_dev[1, 0].item()) == 2

    world_acts = torch.full((4, 6), 2, dtype=torch.long)
    obs_builds = league.fill_opponent_actions(tr.sim, world_acts)
    assert obs_builds == 2
    assert [g.learner_index for g in league._active_hist_obs_groups] == prev_indices
    assert [g.obs_batch for g in league._active_hist_obs_groups] == prev_batches


def test_mixed_layout_head_to_head_through_deaths_and_respawns(tmp_path: Path) -> None:
    """15ch vs 13ch head-to-head (grouped-layout branch) runs on CPU through deaths and respawns.

    Also checks that the rows each policy acts on equal that seat's own observation, i.e. the
    per-layout all-seat batch selected by ``flat_indices_by_p`` matches a per-seat LearnerIndex
    build for both layouts, including dead and freshly respawned seats.
    """
    from research.game_v3.obs import LearnerIndex, allocate_obs_batch
    from research.v3_ppo.arena_eval_match import build_rotated_seat_assignment

    ckpt_15, _ = _make_light_ckpt(
        tmp_path, name="h2h_mix_15", obs_ttv=True, obs_cor=True, obs_heads=True, seed=303
    )
    ckpt_13, _ = _make_light_ckpt(tmp_path, name="h2h_mix_13", obs_ttv=False, seed=404)
    pol_15 = load_eval_policy(ckpt_15, label="p15", device="cpu")
    pol_13 = load_eval_policy(ckpt_13, label="p13", device="cpu")
    assert pol_15.obs_layout != pol_13.obs_layout

    # 1. Row selection == per-seat observation, across deaths and respawns.
    game_cfg = GameV3Config(arena_radius=75.0, num_snakes=6)
    num_envs = 4
    sim = GameV3Sim(game_cfg, num_envs=num_envs, seeds=[11, 12, 13, 14])
    seat_policy = build_rotated_seat_assignment(num_envs, game_cfg.num_snakes, 2)
    per_layout = [(p_idx, pol.obs_layout.obs_config) for p_idx, pol in enumerate((pol_15, pol_13))]
    gen = torch.Generator().manual_seed(5)
    deaths = respawns = 0
    for _ in range(120):
        for p_idx, obs_cfg in per_layout:
            full = build_obs(sim, obs_config=obs_cfg)
            f_idx = torch.nonzero(seat_policy.reshape(-1) == p_idx).squeeze(1)
            lidx = LearnerIndex(sim, seat_policy == p_idx)
            sub = build_obs(
                sim, learner_index=lidx, out=allocate_obs_batch(sim, lidx, obs_config=obs_cfg)
            )
            for name in ("raster_s1", "raster_s4", "raster_s16", "scalars", "action_mask"):
                assert torch.equal(
                    getattr(full, name).flatten(0, 1).index_select(0, f_idx), getattr(sub, name)
                ), name
        info = sim.step(torch.randint(0, 10, (num_envs, game_cfg.num_snakes), generator=gen))
        deaths += int(info.died.sum())
        respawns += int(info.life_start.sum())
    assert deaths > 0 and respawns > 0

    # 2. The evaluator itself, with deaths in the window and respawned seats acting again.
    kwargs = dict(
        num_envs=num_envs,
        burnin_ticks=20,
        window_ticks=200,
        mass_bin_ticks=40,
        seed=20261112,
        bootstrap_samples=20,
    )
    res = evaluate_head_to_head([pol_15, pol_13], **kwargs)
    per_pol = res["per_policy"]
    assert [p["label"] for p in per_pol] == ["p15", "p13"]
    assert sum(int(p["deaths"]) for p in per_pol) > 0
    assert all(int(p["acted_steps"]) > 0 for p in per_pol)
    res_again = evaluate_head_to_head([pol_15, pol_13], **kwargs)
    assert res_again["per_policy"] == per_pol
