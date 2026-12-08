"""Fast hermetic unit tests for Game V3.1 PPO opponent league, staggered resets, and death modes."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from research.game_v3.config import GameV3Config
from research.game_v3.obs import LearnerIndex, build_obs
from research.game_v3.sim import GameV3Sim, StepInfo
from research.v3_ppo.arena_eval import (
    extract_eval_policy_bundle_record,
    write_eval_policy_bundle,
)
from research.v3_ppo.buffer import compute_gae
from research.v3_ppo.config import (
    EVAL_POLICY_CONFIG_KEYS,
    V3PPOConfig,
    extract_eval_policy_config_dict,
    extract_recipe_dict,
    format_recipe_overrides,
    recipe_overrides_from_default,
    validate_memory_budget,
)
from research.v3_ppo.eval import compute_step_reward
from research.v3_ppo.job import run_training_job
from research.v3_ppo.league import build_league_seat_layout
from research.v3_ppo.net import (
    EgoMultiScaleNet,
    EgoMultiScaleNetConfig,
    symexp,
    symlog,
    two_hot_encode,
)
from research.v3_ppo.prepare import prepare_v3_ppo_packet
from research.v3_ppo.trainer import V3PPOTrainer


def _tiny_game_cfg(num_snakes: int = 8) -> GameV3Config:
    return GameV3Config(arena_radius=120.0, num_snakes=num_snakes)


def _save_dummy_light_ckpt(path: Path, *, seed: int, game_cfg: GameV3Config) -> Path:
    cfg = V3PPOConfig(
        game_config=game_cfg,
        num_envs=2,
        rollout_len=2,
        minibatch_size=16,
        amp=False,
        use_channels_last=False,
        eval_every_minutes=0.0,
        seed=seed,
    )
    trainer = V3PPOTrainer(cfg, device="cpu")
    trainer.save_light_checkpoint(path)
    return path


def test_defaults_unchanged_and_default_to_dict_omits_new_fields() -> None:
    """Default V3PPOConfig keeps pure self-play, flat death penalty, no resets, and clean dicts."""
    cfg = V3PPOConfig()
    assert cfg.league_enabled is False
    assert cfg.learner_slots is None
    assert cfg.league_learner_slots is None
    assert cfg.resolved_learner_slots == 24
    assert cfg.league_historical_slots == 0
    assert cfg.league_scripted_slots == 0
    assert cfg.league_scripted_opponents == ()
    assert cfg.league_sampling == "uniform"
    assert cfg.league_pfsp_power == 2.0
    assert cfg.league_self_snapshot_every_updates == 0
    assert cfg.league_max_pool_size == 12
    assert cfg.league_pool_eviction == "fifo"
    assert cfg.league_reassign_mode == "periodic"
    assert cfg.league_resample_every_updates == 1
    assert cfg.league_historical_per_world is False
    assert cfg.world_reset_age_ticks == 0
    assert cfg.reward_death_mode == "flat"
    assert cfg.reward_death_length_coef == 0.0
    assert cfg.reward_death_min_length is None
    assert cfg.resolved_reward_death_min_length == float(cfg.game_config.start_length)

    omitted_keys = (
        "league_learner_slots",
        "league_historical_slots",
        "league_scripted_slots",
        "league_scripted_opponents",
        "league_sampling",
        "league_pfsp_power",
        "league_self_snapshot_every_updates",
        "league_max_pool_size",
        "league_pool_eviction",
        "league_reassign_mode",
        "league_resample_every_updates",
        "league_historical_per_world",
        "world_reset_age_ticks",
        "reward_death_mode",
        "reward_death_length_coef",
        "reward_death_min_length",
    )
    d = cfg.to_dict()
    eval_d = extract_eval_policy_config_dict(cfg)
    rec_d = extract_recipe_dict(cfg)
    for omitted in omitted_keys:
        assert omitted not in d
        assert omitted not in eval_d
        assert omitted not in rec_d
    assert V3PPOConfig.from_dict(d) == cfg

    # Non-default values round-trip cleanly and appear in eval config + recipe dict
    custom = V3PPOConfig(
        league_learner_slots=12,
        league_historical_slots=6,
        league_scripted_slots=6,
        league_scripted_opponents=("cut_off", "head_evader", "food_seeking"),
        league_sampling="pfsp",
        league_pfsp_power=2.5,
        league_self_snapshot_every_updates=50,
        league_max_pool_size=10,
        league_pool_eviction="reservoir",
        league_reassign_mode="respawn",
        league_resample_every_updates=5,
        league_historical_per_world=True,
        world_reset_age_ticks=9000,
        reward_death_mode="length",
        reward_death_length_coef=0.04,
        reward_death_min_length=12.0,
    )
    assert V3PPOConfig.from_dict(custom.to_dict()) == custom
    custom_eval_d = extract_eval_policy_config_dict(custom)
    custom_rec_d = extract_recipe_dict(custom)
    for k_present in omitted_keys:
        assert k_present in custom_eval_d
        assert k_present in custom_rec_d

    # Invalid seat sum or reassign mode rejected
    with pytest.raises(ValueError, match="must equal num_snakes"):
        V3PPOConfig(league_learner_slots=12, league_historical_slots=6, league_scripted_slots=4)
    with pytest.raises(ValueError, match="league_reassign_mode"):
        V3PPOConfig(league_reassign_mode="invalid")  # type: ignore[arg-type]


def test_eval_identity_and_recipe_log_match_main_when_new_options_default(
    tmp_path: Path,
) -> None:
    """Default eval config, V3_PPO_RECIPE log line, and bundle hashes match main 139433e4."""
    assert len(EVAL_POLICY_CONFIG_KEYS) == 28
    def_cfg = V3PPOConfig()
    eval_cfg_json = json.dumps(extract_eval_policy_config_dict(def_cfg), sort_keys=True)
    assert (
        hashlib.sha256(eval_cfg_json.encode()).hexdigest()
        == "5a83a943ac57c0440335d4ed9ebdd79fb4c444c5ea9b2c7413056ad4a85e772c"
    )
    ov_str = format_recipe_overrides(recipe_overrides_from_default(def_cfg))
    recipe_line = (
        f"V3_PPO_RECIPE overrides={json.dumps(ov_str)} "
        f"recipe={json.dumps(extract_recipe_dict(def_cfg), sort_keys=True)}"
    )
    assert (
        hashlib.sha256(recipe_line.encode()).hexdigest()
        == "a78e57646071cbe7155ab058370b95d2e74d8a2207bafe5b690024b9d8756e0f"
    )

    # Check non-default recipe overrides appear in policy bundle metadata
    g_cfg = _tiny_game_cfg(num_snakes=6)
    ckpt_custom = tmp_path / "custom_light.pt"
    tr_custom = V3PPOTrainer(
        V3PPOConfig(
            game_config=g_cfg,
            num_envs=2,
            rollout_len=2,
            minibatch_size=12,
            reward_death_mode="length",
            reward_death_length_coef=0.04,
            world_reset_age_ticks=9000,
            amp=False,
            use_channels_last=False,
            eval_every_minutes=0.0,
        ),
        device="cpu",
    )
    tr_custom.save_light_checkpoint(ckpt_custom)
    rec_custom = extract_eval_policy_bundle_record(ckpt_custom, weights_only=True)
    assert rec_custom.training_recipe["reward_death_mode"] == "length"
    assert rec_custom.training_recipe["reward_death_length_coef"] == 0.04
    assert rec_custom.training_recipe["world_reset_age_ticks"] == 9000


def test_only_learner_seats_enter_ppo_batch_and_frozen_pool_never_gets_grads(
    tmp_path: Path,
) -> None:
    """Only learner seats enter rollout/PPO/stats; frozen pool stays untouched."""
    g_cfg = _tiny_game_cfg(num_snakes=8)
    ckpt_a = _save_dummy_light_ckpt(tmp_path / "hist_a.pt", seed=101, game_cfg=g_cfg)
    ckpt_b = _save_dummy_light_ckpt(tmp_path / "hist_b.pt", seed=202, game_cfg=g_cfg)

    cfg = V3PPOConfig(
        game_config=g_cfg,
        num_envs=3,
        learner_slots=4,
        league_historical_slots=2,
        league_scripted_slots=2,
        league_scripted_opponents=("cut_off", "food_seeking"),
        league_sampling="pfsp",
        league_reassign_mode="respawn",
        rollout_len=4,
        minibatch_size=12,
        ppo_epochs=2,
        amp=False,
        use_channels_last=False,
        eval_every_minutes=0.0,
        seed=20261206,
    )
    trainer = V3PPOTrainer(cfg, device="cpu", historical_pool=[ckpt_a, ckpt_b])
    assert trainer.league is not None
    layout = trainer.league.seat_layout

    assert trainer.M == 3 * 4
    assert trainer.buffer.actions.shape == (4, 12)
    assert trainer.buffer.rewards.shape == (4, 12)
    assert not bool((layout.learner_mask & layout.historical_mask).any().item())
    assert not bool((layout.learner_mask & layout.scripted_mask).any().item())
    assert not bool((layout.historical_mask & layout.scripted_mask).any().item())
    assert bool((layout.learner_mask | layout.historical_mask | layout.scripted_mask).all().item())
    assert layout.learner_mask.sum(dim=1).tolist() == [4, 4, 4]
    assert layout.historical_mask.sum(dim=1).tolist() == [2, 2, 2]
    assert layout.scripted_mask.sum(dim=1).tolist() == [2, 2, 2]

    frozen_before = [
        {k: v.clone() for k, v in m.model.state_dict().items()} for m in trainer.league.pool
    ]
    learner_before = {k: v.clone() for k, v in trainer.raw_model.state_dict().items()}

    metrics = trainer.train_step()
    assert metrics["agent_steps"] == 4 * 3 * 8
    assert metrics["learner_steps"] == 4 * 12

    valid_idx = trainer.buffer.valid_flat_indices()
    assert int(valid_idx.numel()) <= 4 * 12
    if valid_idx.numel() > 0:
        assert int(valid_idx.max().item()) < 4 * 12

    for m_idx, member in enumerate(trainer.league.pool):
        for p in member.model.parameters():
            assert p.requires_grad is False
            assert p.grad is None
        for k, v_after in member.model.state_dict().items():
            assert torch.equal(v_after, frozen_before[m_idx][k])

    assert any(
        not torch.equal(v_after, learner_before[k])
        for k, v_after in trainer.raw_model.state_dict().items()
    )


def test_pfsp_control_window_credit_attribution_and_inherited_big_body(
    tmp_path: Path,
) -> None:
    """Member inheriting a big body and losing mass gets zero body credit; death counts as loss."""
    g_cfg = _tiny_game_cfg(num_snakes=6)
    ckpts = [
        _save_dummy_light_ckpt(tmp_path / f"m_{i}.pt", seed=500 + i, game_cfg=g_cfg)
        for i in range(2)
    ]
    cfg = V3PPOConfig(
        game_config=g_cfg,
        num_envs=1,
        learner_slots=4,
        league_historical_slots=2,
        league_scripted_slots=0,
        league_sampling="pfsp",
        league_pfsp_power=2.0,
        league_reassign_mode="periodic",
        rollout_len=2,
        minibatch_size=4,
        amp=False,
        use_channels_last=False,
        eval_every_minutes=0.0,
        seed=31415,
    )

    def _run_inherited_window_case(inherited_len_m0: int) -> tuple[float, float, float, float]:
        tr = V3PPOTrainer(cfg, device="cpu", historical_pool=ckpts)
        assert tr.league is not None and tr.league.hist_index is not None
        h_slots = tr.league.hist_index.slot_idx.tolist()
        slot_m0, slot_m1 = int(h_slots[0]), int(h_slots[1])

        # Simulate pre-existing snake lengths BEFORE mid-life seat reassignment:
        # slot_m0 has `inherited_len_m0` (e.g. 500 vs 30), slot_m1 has 10.
        tr.sim.alive.fill_(True)
        tr.sim.length.fill_(10)
        tr.sim.length[0, slot_m0] = inherited_len_m0
        tr.sim.length[0, slot_m1] = 10

        # Reassign seats mid-life and pin seat 0 -> member 0, seat 1 -> member 1
        tr.league.resample_worlds(sim=tr.sim)
        tr.league._world_hist_pool_idx[0, 0] = 0
        tr.league._world_hist_pool_idx[0, 1] = 1
        tr.league._rebuild_device_caches()
        tr.league.begin_rollout_stats()

        # Member 0 shrinks by -20 mass (`inherited -> inherited - 20`) and Member 1 grows +25,
        # while co-world learners hold steady (`10 -> 10`).
        acted = torch.ones((1, 6), dtype=torch.bool)
        prev_l = torch.full((1, 6), 10, dtype=torch.int32)
        post_l = torch.full((1, 6), 10, dtype=torch.int32)
        prev_l[0, slot_m0] = inherited_len_m0
        post_l[0, slot_m0] = inherited_len_m0 - 20
        prev_l[0, slot_m1] = 10
        post_l[0, slot_m1] = 35
        info_step = StepInfo(
            alive=torch.ones((1, 6), dtype=torch.bool),
            life_start=torch.zeros((1, 6), dtype=torch.bool),
            died=torch.zeros((1, 6), dtype=torch.bool),
            truncated=torch.zeros((1, 6), dtype=torch.bool),
            in_respawn_delay=torch.zeros((1, 6), dtype=torch.bool),
            length=post_l,
            prev_length=prev_l,
            mass_eaten=torch.zeros((1, 6), dtype=torch.int32),
            killer_id=torch.full((1, 6), -1, dtype=torch.int32),
            kill_credit=torch.zeros((1, 6), dtype=torch.int32),
            life_age=torch.full((1, 6), 50, dtype=torch.int32),
        )
        tr.league.record_step_stats(info=info_step, acted_es=acted, learner_index=tr.learner_index)
        tr.league.finalize_rollout_stats()

        m0, m1 = tr.league.pool[0], tr.league.pool[1]
        assert m0.member_mass_gained == 0.0
        assert m0.member_mass_lost == 20.0
        assert m0.member_net_mass == -20.0
        assert m1.member_mass_gained == 25.0
        assert m1.member_mass_lost == 0.0
        assert m1.member_net_mass == 25.0
        # Member 0 lost mass -> learner win_rate_ema > 0.5 (weak opponent);
        # Member 1 gained mass -> learner win_rate_ema < 0.5 (strong opponent).
        assert m0.win_rate_ema > 0.5
        assert m1.win_rate_ema < 0.5
        probs = tr.league.sampling_probabilities()
        assert probs[1] > probs[0]
        return m0.member_net_mass, m0.win_rate_ema, float(probs[0]), float(probs[1])

    # Inheriting L=500 and losing 20 mass gives the EXACT same negative score as L=30 -> 10!
    big_body = _run_inherited_window_case(500)
    small_body = _run_inherited_window_case(30)
    assert big_body == small_body

    # Verify death during a member's control window wipes out window growth AND counts as a loss:
    # Member 0 inherits L=500, gains +15 on tick 1 (`500 -> 515`), then dies on tick 2 (`515 -> 0`).
    tr_d = V3PPOTrainer(cfg, device="cpu", historical_pool=ckpts)
    assert tr_d.league is not None and tr_d.league.hist_index is not None
    slot_d0 = int(tr_d.league.hist_index.slot_idx[0].item())
    tr_d.sim.alive.fill_(True)
    tr_d.sim.length.fill_(10)
    tr_d.sim.length[0, slot_d0] = 500
    tr_d.league.resample_worlds(sim=tr_d.sim)
    tr_d.league._world_hist_pool_idx[0, 0] = 0
    tr_d.league._world_hist_pool_idx[0, 1] = 1
    tr_d.league._rebuild_device_caches()
    tr_d.league.begin_rollout_stats()

    acted_all = torch.ones((1, 6), dtype=torch.bool)
    # Tick 1: 500 -> 515 (+15 gain)
    prev_1 = torch.full((1, 6), 10, dtype=torch.int32)
    post_1 = torch.full((1, 6), 10, dtype=torch.int32)
    prev_1[0, slot_d0] = 500
    post_1[0, slot_d0] = 515
    tr_d.league.record_step_stats(
        info=StepInfo(
            alive=torch.ones((1, 6), dtype=torch.bool),
            life_start=torch.zeros((1, 6), dtype=torch.bool),
            died=torch.zeros((1, 6), dtype=torch.bool),
            truncated=torch.zeros((1, 6), dtype=torch.bool),
            in_respawn_delay=torch.zeros((1, 6), dtype=torch.bool),
            length=post_1,
            prev_length=prev_1,
            mass_eaten=torch.zeros((1, 6), dtype=torch.int32),
            killer_id=torch.full((1, 6), -1, dtype=torch.int32),
            kill_credit=torch.zeros((1, 6), dtype=torch.int32),
            life_age=torch.full((1, 6), 51, dtype=torch.int32),
        ),
        acted_es=acted_all,
        learner_index=tr_d.learner_index,
    )
    # Tick 2: dies at 515 -> loses (+15 window gain + 10 start_length) = -25 -> net -10.0
    died_2 = torch.zeros((1, 6), dtype=torch.bool)
    died_2[0, slot_d0] = True
    alive_2 = ~died_2
    prev_2 = post_1.clone()
    post_2 = post_1.clone()
    post_2[0, slot_d0] = 0
    tr_d.league.record_step_stats(
        info=StepInfo(
            alive=alive_2,
            life_start=torch.zeros((1, 6), dtype=torch.bool),
            died=died_2,
            truncated=torch.zeros((1, 6), dtype=torch.bool),
            in_respawn_delay=torch.zeros((1, 6), dtype=torch.bool),
            length=post_2,
            prev_length=prev_2,
            mass_eaten=torch.zeros((1, 6), dtype=torch.int32),
            killer_id=torch.full((1, 6), -1, dtype=torch.int32),
            kill_credit=torch.zeros((1, 6), dtype=torch.int32),
            life_age=torch.full((1, 6), 52, dtype=torch.int32),
        ),
        acted_es=acted_all,
        learner_index=tr_d.learner_index,
    )
    tr_d.league.finalize_rollout_stats()
    m0_dead = tr_d.league.pool[0]
    assert m0_dead.member_deaths == 1
    assert m0_dead.member_net_mass == pytest.approx(-float(g_cfg.start_length))
    assert m0_dead.win_rate_ema > 0.5


def test_league_reassign_mode_respawn_only_changes_on_respawn_or_world_reset(
    tmp_path: Path,
) -> None:
    """In respawn mode, living seats keep their policy across updates until respawn or reset."""
    g_cfg = _tiny_game_cfg(num_snakes=8)
    ckpts = [
        _save_dummy_light_ckpt(tmp_path / f"r_{i}.pt", seed=600 + i, game_cfg=g_cfg)
        for i in range(3)
    ]
    cfg = V3PPOConfig(
        game_config=g_cfg,
        num_envs=3,
        learner_slots=4,
        league_historical_slots=2,
        league_scripted_slots=2,
        league_scripted_opponents=("cut_off", "head_evader", "food_seeking"),
        league_sampling="uniform",
        league_reassign_mode="respawn",
        league_resample_every_updates=1,
        league_self_snapshot_every_updates=0,
        league_max_pool_size=4,
        league_pool_eviction="fifo",
        rollout_len=2,
        minibatch_size=12,
        amp=False,
        use_channels_last=False,
        eval_every_minutes=0.0,
        seed=9090,
    )
    tr = V3PPOTrainer(cfg, device="cpu", historical_pool=ckpts)
    assert tr.league is not None and tr.league.hist_index is not None
    hist_before = tr.league._world_hist_pool_idx.copy()
    script_before = tr.league._world_script_bot_idx.copy()
    reassignments_init = tr.league.seat_reassignments

    # 1. Periodic update hook does NOT reassign any living seats in respawn mode
    for u in range(1, 5):
        tr.league.maybe_step_update_hooks(tr.raw_model, updates_completed=u)
    assert np.array_equal(tr.league._world_hist_pool_idx, hist_before)
    assert np.array_equal(tr.league._world_script_bot_idx, script_before)
    assert tr.league.seat_reassignments == reassignments_init

    # 2. Appending a self-snapshot (pool 3 -> 4, no eviction) keeps exact member_ids on every seat
    member_ids_before = [
        [tr.league.pool[idx].member_id for idx in row]
        for row in tr.league._world_hist_pool_idx.tolist()
    ]
    tr.league.add_self_snapshot(tr.raw_model, updates_completed=5)
    assert len(tr.league.pool) == 4
    member_ids_after_append = [
        [tr.league.pool[idx].member_id for idx in row]
        for row in tr.league._world_hist_pool_idx.tolist()
    ]
    assert member_ids_after_append == member_ids_before

    # 3. FIFO eviction (pool 4 -> 4, evicts old member_id=0 and shifts indices 1->0, 2->1, 3->2):
    # surviving seats whose member was NOT evicted keep their exact member_id!
    old_idx_snapshot = tr.league._world_hist_pool_idx.copy()
    tr.league.add_self_snapshot(tr.raw_model, updates_completed=6)
    for e_i in range(3):
        for h_i in range(2):
            prev_mid = member_ids_after_append[e_i][h_i]
            if prev_mid != 0:
                assert (
                    tr.league.pool[tr.league._world_hist_pool_idx[e_i, h_i]].member_id == prev_mid
                )
            else:
                assert old_idx_snapshot[e_i, h_i] == 0

    # 4. Single snake respawn (`life_start=True` on env 1, hist sub-seat 0 & script sub-seat 1)
    # reassigns ONLY those two respawned seats and leaves all other seats untouched!
    hist_pre_resp = tr.league._world_hist_pool_idx.copy()
    script_pre_resp = tr.league._world_script_bot_idx.copy()
    h_cnt_pre = tr.league._hist_reassign_count.copy()
    s_cnt_pre = tr.league._script_reassign_count.copy()
    target_h_slot = int(tr.league._hist_slots_by_world[1, 0])
    target_s_slot = int(tr.league._script_slots_by_world[1, 1])

    # Set a custom anchor on non-respawning seat (0, 0) and respawning seat (1, 0)
    assert tr.league._hist_anchor_len is not None
    tr.league._hist_anchor_len.fill_(250.0)

    life_start = torch.zeros((3, 8), dtype=torch.bool)
    life_start[1, target_h_slot] = True
    life_start[1, target_s_slot] = True
    post_len = torch.full((3, 8), 10, dtype=torch.int32)
    tr.league.record_step_stats(
        info=StepInfo(
            alive=torch.ones((3, 8), dtype=torch.bool),
            life_start=life_start,
            died=torch.zeros((3, 8), dtype=torch.bool),
            truncated=torch.zeros((3, 8), dtype=torch.bool),
            in_respawn_delay=torch.zeros((3, 8), dtype=torch.bool),
            length=post_len,
            prev_length=post_len,
            mass_eaten=torch.zeros((3, 8), dtype=torch.int32),
            killer_id=torch.full((3, 8), -1, dtype=torch.int32),
            kill_credit=torch.zeros((3, 8), dtype=torch.int32),
            life_age=torch.ones((3, 8), dtype=torch.int32),
        ),
        acted_es=~life_start,
        learner_index=tr.learner_index,
    )
    assert tr.league._hist_reassign_count[1, 0] == h_cnt_pre[1, 0] + 1
    assert tr.league._script_reassign_count[1, 1] == s_cnt_pre[1, 1] + 1
    for e_i in range(3):
        for h_i in range(2):
            if (e_i, h_i) != (1, 0):
                assert tr.league._world_hist_pool_idx[e_i, h_i] == hist_pre_resp[e_i, h_i]
        for s_i in range(2):
            if (e_i, s_i) != (1, 1):
                assert tr.league._world_script_bot_idx[e_i, s_i] == script_pre_resp[e_i, s_i]
    # Anchor on respawned seat (1, 0) -> flat index 2 reset to 10.0; seat (0, 0) stayed 250.0
    assert float(tr.league._hist_anchor_len[2].item()) == 10.0
    assert float(tr.league._hist_anchor_len[0].item()) == 250.0

    # 5. World reset on env 2 reassigns ONLY env 2 seats
    hist_pre_wr = tr.league._world_hist_pool_idx.copy()
    h_cnt_pre_wr = tr.league._hist_reassign_count.copy()
    tr.league.on_worlds_reset([2], tr.sim)
    assert np.array_equal(tr.league._world_hist_pool_idx[:2], hist_pre_wr[:2])
    assert np.all(tr.league._hist_reassign_count[2] == h_cnt_pre_wr[2] + 1)


def test_league_seating_determinism_pfsp_weights_and_pool_eviction(tmp_path: Path) -> None:
    """Seat layout, PFSP weighting, and FIFO/reservoir eviction are deterministic."""
    g_cfg = _tiny_game_cfg(num_snakes=8)
    ckpts = [
        _save_dummy_light_ckpt(tmp_path / f"p_{i}.pt", seed=300 + i, game_cfg=g_cfg)
        for i in range(3)
    ]

    cfg_same_1 = V3PPOConfig(
        game_config=g_cfg,
        num_envs=4,
        learner_slots=4,
        league_historical_slots=2,
        league_scripted_slots=2,
        league_scripted_opponents=("cut_off", "head_evader", "food_seeking"),
        league_sampling="pfsp",
        league_pfsp_power=2.0,
        league_self_snapshot_every_updates=1,
        league_max_pool_size=3,
        league_pool_eviction="fifo",
        rollout_len=2,
        minibatch_size=16,
        amp=False,
        use_channels_last=False,
        eval_every_minutes=0.0,
        seed=777,
    )
    t1 = V3PPOTrainer(cfg_same_1, device="cpu", historical_pool=ckpts)
    assert t1.league is not None
    t1.league.pool[0].win_rate_ema = 0.20  # strong opponent (beats learner)
    t1.league.pool[1].win_rate_ema = 0.50  # even opponent
    t1.league.pool[2].win_rate_ema = 0.85  # weak opponent (beaten by learner)
    probs = t1.league.sampling_probabilities()
    assert probs.shape == (3,)
    assert np.isclose(probs.sum(), 1.0)
    assert probs[0] > probs[1] > probs[2]
    expected_w = np.array([(1.0 - 0.20) ** 2, (1.0 - 0.50) ** 2, (1.0 - 0.85) ** 2])
    assert np.allclose(probs, expected_w / expected_w.sum())

    t1.league.resample_worlds()
    m1 = t1.train_step()

    t2 = V3PPOTrainer(cfg_same_1, device="cpu", historical_pool=ckpts)
    assert t2.league is not None
    assert torch.equal(t1.learner_index.mask, t2.learner_index.mask)
    t2.league.pool[0].win_rate_ema = 0.20
    t2.league.pool[1].win_rate_ema = 0.50
    t2.league.pool[2].win_rate_ema = 0.85
    t2.league.resample_worlds()
    m2 = t2.train_step()
    assert m1["policy_loss"] == m2["policy_loss"]
    assert m1["value_loss"] == m2["value_loss"]
    assert np.array_equal(t1.league._world_hist_pool_idx, t2.league._world_hist_pool_idx)
    assert np.array_equal(t1.league._world_script_bot_idx, t2.league._world_script_bot_idx)
    assert len(t1.league.pool) == 3
    assert t1.league.pool[-1].label == "self:u1"
    assert [m.label for m in t1.league.pool] == [m.label for m in t2.league.pool]

    layout_diff = build_league_seat_layout(
        seed=778,
        num_envs=4,
        num_snakes=8,
        learner_slots=4,
        historical_slots=2,
        scripted_slots=2,
        device=torch.device("cpu"),
    )
    assert not torch.equal(t1.learner_index.mask, layout_diff.learner_mask)

    cfg_res = V3PPOConfig(
        game_config=g_cfg,
        num_envs=2,
        learner_slots=4,
        league_historical_slots=2,
        league_scripted_slots=2,
        league_scripted_opponents=("food_seeking",),
        league_self_snapshot_every_updates=1,
        league_max_pool_size=3,
        league_pool_eviction="reservoir",
        rollout_len=2,
        minibatch_size=8,
        amp=False,
        use_channels_last=False,
        eval_every_minutes=0.0,
        seed=888,
    )
    tr_r1 = V3PPOTrainer(cfg_res, device="cpu", historical_pool=ckpts)
    tr_r2 = V3PPOTrainer(cfg_res, device="cpu", historical_pool=ckpts)
    assert tr_r1.league is not None and tr_r2.league is not None
    for u in range(1, 8):
        tr_r1.league.add_self_snapshot(tr_r1.raw_model, updates_completed=u)
        tr_r2.league.add_self_snapshot(tr_r2.raw_model, updates_completed=u)
        assert len(tr_r1.league.pool) == 3
    assert [m.label for m in tr_r1.league.pool] == [m.label for m in tr_r2.league.pool]


def test_staggered_world_resets_bootstrap_forward_pass_trunc_stats_and_old_full_resume(
    tmp_path: Path,
) -> None:
    """Verify pre-reset bootstrap values, truncated episode stats, and old FULL re-stagger."""
    g_cfg = _tiny_game_cfg(num_snakes=6)
    cfg = V3PPOConfig(
        game_config=g_cfg,
        num_envs=4,
        rollout_len=4,
        minibatch_size=12,
        world_reset_age_ticks=8,
        amp=False,
        use_channels_last=False,
        eval_every_minutes=0.0,
        seed=4242,
    )
    trainer = V3PPOTrainer(cfg, device="cpu")
    init_ages = trainer.sim.world_ticks.tolist()
    assert sorted(init_ages) == [0, 2, 4, 6]
    assert trainer._world_age_cpu is not None
    assert trainer._world_age_cpu.tolist() == init_ages

    # Run rollout 1 + PPO update 1 first so `trainer.model`'s value head has non-zero learned
    # weights (`value != 0` and state-dependent) before testing pre-reset value bootstrapping!
    env_age6 = init_ages.index(6)
    env_age4 = init_ages.index(4)
    env_age2 = init_ages.index(2)
    env_age0 = init_ages.index(0)

    step1 = trainer.train_step()
    ages_after_r1 = trainer.sim.world_ticks.tolist()
    assert ages_after_r1[env_age6] == 2
    assert ages_after_r1[env_age4] == 0
    assert ages_after_r1[env_age2] == 6
    assert ages_after_r1[env_age0] == 4
    assert trainer.world_resets_executed == 2
    assert step1["truncated_episodes_completed"] == trainer.truncated_episodes_completed
    assert step1["truncated_episodes_completed"] > 0

    # Rollout 2: env_age2 starts at age 6 -> hits age_cap=8 at tick t=1 (mid-rollout reset!),
    # and env_age0 starts at age 4 -> hits age_cap=8 at tick t=3.
    # Clone the exact simulator state BEFORE rollout 2 and replay ticks t=0,1 on `shadow_sim`
    # using the exact actions recorded in `trainer.buffer` so we can evaluate `trainer.model`
    # directly on the pre-reset `shadow_sim` observation at t=1!
    shadow_sim = GameV3Sim(g_cfg, num_envs=4, device="cpu", seeds=[1, 2, 3, 4])
    shadow_sim.load_state_dict(trainer.sim.state_dict())
    ep_acc_before_r2 = trainer.episode_return_acc.clone()
    completed_before_r2 = trainer.episodes_completed
    trunc_before_r2 = trainer.truncated_episodes_completed

    trainer.collect_rollout()
    assert trainer.world_resets_executed == 4

    # Step shadow_sim through t=0 and t=1 WITHOUT resetting env_age2 to get exact pre-reset state
    shadow_sim.step(trainer.buffer.actions[0].to(torch.long).view(4, 6), truncate=False)
    shadow_sim.step(trainer.buffer.actions[1].to(torch.long).view(4, 6), truncate=False)

    reset_mask_env2 = torch.zeros((4,), dtype=torch.bool)
    reset_mask_env2[env_age2] = True
    sub_idx_env2 = LearnerIndex(shadow_sim, trainer.learner_index.mask & reset_mask_env2[:, None])
    obs_pre_reset_direct = build_obs(shadow_sim, learner_index=sub_idx_env2)
    with torch.no_grad():
        trainer.model.eval()
        v_direct_pre = trainer.model(
            obs_pre_reset_direct.raster_s1,
            obs_pre_reset_direct.raster_s4,
            obs_pre_reset_direct.raster_s16,
            obs_pre_reset_direct.scalars,
            action_mask=obs_pre_reset_direct.action_mask,
        ).value

    m_env2 = (trainer.learner_index.env_idx == env_age2).nonzero(as_tuple=False).squeeze(-1)
    survived_env2_t1 = trainer.buffer.acted[1, m_env2] & (~trainer.buffer.died[1, m_env2])
    assert bool(survived_env2_t1.any().item())
    assert torch.equal(trainer.buffer.truncated[1, m_env2], survived_env2_t1)

    v_post_reset_t2 = trainer.buffer.values[2, m_env2]
    # Prove value head is genuinely non-zero and distinguishes pre-reset from post-reset obs
    assert bool((v_direct_pre.abs() > 1e-4).any().item())
    assert not torch.allclose(v_direct_pre, v_post_reset_t2, atol=1e-5)

    # Compare GAE bootstrap value used at t=1 directly against `v_direct_pre` forward pass!
    m_surv = m_env2[survived_env2_t1]
    v_direct_surv = v_direct_pre[survived_env2_t1]
    v_boot_from_gae = (
        trainer.buffer.returns[1, m_surv] - trainer.buffer.rewards[1, m_surv]
    ) / cfg.gamma
    assert torch.allclose(v_boot_from_gae, v_direct_surv, atol=1e-6)
    expected_adv_t1 = (
        trainer.buffer.rewards[1, m_surv]
        + cfg.gamma * v_direct_surv
        - trainer.buffer.values[1, m_surv]
    )
    assert torch.allclose(trainer.buffer.advantages[1, m_surv], expected_adv_t1, atol=1e-6)

    # Prove GAE isolation across the reset boundary when post-reset values/rewards are corrupted
    orig_adv_pre = trainer.buffer.advantages[:2, m_env2].clone()
    orig_ret_pre = trainer.buffer.returns[:2, m_env2].clone()
    trunc_boot = torch.zeros_like(trainer.buffer.values)
    trunc_boot[:-1] = trainer.buffer.values[1:]
    last_v_perturbed = torch.full((trainer.M,), 7777.0, dtype=torch.float32)
    trunc_boot[-1] = last_v_perturbed
    trunc_boot[1, m_env2] = v_direct_pre
    pert_values = trainer.buffer.values.clone()
    pert_rewards = trainer.buffer.rewards.clone()
    pert_values[2:, m_env2] = 99999.0
    pert_rewards[2:, m_env2] = -55555.0
    adv_check, ret_check = compute_gae(
        rewards=pert_rewards,
        values=pert_values,
        died=trainer.buffer.died,
        truncated=trainer.buffer.truncated,
        acted=trainer.buffer.acted,
        last_values=last_v_perturbed,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        trunc_bootstrap=trunc_boot,
    )
    assert torch.allclose(adv_check[:2, m_env2], orig_adv_pre, atol=1e-6)
    assert torch.allclose(ret_check[:2, m_env2], orig_ret_pre, atol=1e-6)

    # Item 4: Verify alive learners at world resets (env_age2 at t=1, env_age0 at t=3) were
    # excluded from `episodes_completed` and recorded accurately in truncated episode stats!
    m_env0 = (trainer.learner_index.env_idx == env_age0).nonzero(as_tuple=False).squeeze(-1)
    # Manually trace exact expected truncated episode count and sum across rollout 2
    sim_acc = ep_acc_before_r2.clone()
    exp_trunc_rets: list[float] = []
    exp_completed_deaths = 0
    for tick_i in range(4):
        acted_t = trainer.buffer.acted[tick_i]
        died_t = trainer.buffer.died[tick_i]
        rew_t = trainer.buffer.rewards[tick_i]
        sim_acc = torch.where(acted_t, sim_acc + rew_t, sim_acc)
        exp_completed_deaths += int(died_t.sum().item())
        sim_acc = torch.where(died_t | (~(acted_t & (~died_t))), torch.zeros_like(sim_acc), sim_acc)
        if tick_i == 1:
            surv_e2 = acted_t[m_env2] & (~died_t[m_env2])
            exp_trunc_rets.extend(sim_acc[m_env2][surv_e2].tolist())
            sim_acc[m_env2] = 0.0
        elif tick_i == 3:
            surv_e0 = acted_t[m_env0] & (~died_t[m_env0])
            exp_trunc_rets.extend(sim_acc[m_env0][surv_e0].tolist())
            sim_acc[m_env0] = 0.0
    assert trainer.episodes_completed - completed_before_r2 == exp_completed_deaths
    assert trainer.last_rollout_truncated_episodes == len(exp_trunc_rets)
    assert trainer.truncated_episodes_completed - trunc_before_r2 == len(exp_trunc_rets)
    assert trainer.last_rollout_mean_trunc_ep_return == pytest.approx(
        float(np.mean(exp_trunc_rets)), abs=1e-6
    )

    # Verify LIGHT checkpoint resume staggers world starting phases
    light_path = tmp_path / "stagger_light.pt"
    trainer.save_light_checkpoint(light_path)
    resumed = V3PPOTrainer(cfg, device="cpu")
    resumed.load_checkpoint(light_path)
    assert sorted(resumed.sim.world_ticks.tolist()) == [0, 2, 4, 6]

    # Item 3: Old FULL checkpoint saved WITHOUT resets (`world_reset_age_ticks=0`) where all
    # worlds have `world_ticks == 12 >= 8`, then resumed with `world_reset_age_ticks=8`!
    cfg_no_reset = V3PPOConfig(
        game_config=g_cfg,
        num_envs=4,
        rollout_len=4,
        minibatch_size=12,
        world_reset_age_ticks=0,
        amp=False,
        use_channels_last=False,
        eval_every_minutes=0.0,
        seed=4242,
    )
    old_trainer = V3PPOTrainer(cfg_no_reset, device="cpu")
    for _ in range(3):
        old_trainer.train_step()
    assert old_trainer.sim.world_ticks.tolist() == [12, 12, 12, 12]
    old_full_idx = old_trainer.save_full_checkpoint(tmp_path / "old_full_ckpts")

    resumed_from_old_full = V3PPOTrainer(cfg, device="cpu")
    resumed_from_old_full.load_checkpoint(old_full_idx, allow_recipe_change=True)
    assert resumed_from_old_full._world_age_cpu is not None
    restaggered_ages = resumed_from_old_full._world_age_cpu.tolist()
    assert sorted(restaggered_ages) == [0, 2, 4, 6]
    # Run 1 rollout of 4 ticks: only 2 worlds (ages 6 and 4) reset, NOT all 4 on the first tick!
    resumed_from_old_full.collect_rollout()
    assert resumed_from_old_full.world_resets_executed == 2


def test_exact_full_checkpoint_resume_with_league_opp_gen_pfsp_and_resets(
    tmp_path: Path,
) -> None:
    """FULL checkpoint resume with PFSP league + snapshots + resets matches uninterrupted run."""
    g_cfg = _tiny_game_cfg(num_snakes=8)
    ckpts = [
        _save_dummy_light_ckpt(tmp_path / f"ex_{i}.pt", seed=810 + i, game_cfg=g_cfg)
        for i in range(2)
    ]
    cfg = V3PPOConfig(
        game_config=g_cfg,
        num_envs=3,
        learner_slots=4,
        league_historical_slots=2,
        league_scripted_slots=2,
        league_scripted_opponents=("cut_off", "head_evader", "food_seeking"),
        league_sampling="pfsp",
        league_pfsp_power=2.0,
        league_reassign_mode="respawn",
        league_self_snapshot_every_updates=1,
        league_max_pool_size=3,
        league_pool_eviction="fifo",
        world_reset_age_ticks=6,
        rollout_len=4,
        minibatch_size=12,
        ppo_epochs=2,
        amp=False,
        use_channels_last=False,
        eval_every_minutes=0.0,
        seed=5150,
        deterministic=True,
    )
    t_cont = V3PPOTrainer(cfg, device="cpu", historical_pool=ckpts)
    t_cont.train_step()
    t_cont.train_step()
    full_idx = t_cont.save_full_checkpoint(tmp_path / "full_exact")

    # Continue uninterrupted for 2 more updates
    u3_cont = t_cont.train_step()
    u4_cont = t_cont.train_step()

    # Restore fresh trainer from FULL checkpoint and run the same 2 updates
    t_res = V3PPOTrainer(cfg, device="cpu", historical_pool=ckpts)
    t_res.load_checkpoint(full_idx)
    u3_res = t_res.train_step()
    u4_res = t_res.train_step()

    for key in (
        "policy_loss",
        "value_loss",
        "entropy",
        "approx_kl",
        "grad_norm",
        "mean_ep_return",
        "mean_trunc_ep_return",
        "episodes_completed",
        "truncated_episodes_completed",
        "world_resets_executed",
    ):
        assert u3_res[key] == u3_cont[key], f"Mismatch at u3 on {key}"
        assert u4_res[key] == u4_cont[key], f"Mismatch at u4 on {key}"

    assert t_cont.league is not None and t_res.league is not None
    assert torch.equal(t_res.league.opp_gen.get_state(), t_cont.league.opp_gen.get_state())
    assert np.array_equal(t_res.league._world_hist_pool_idx, t_cont.league._world_hist_pool_idx)
    assert np.array_equal(t_res.league._world_script_bot_idx, t_cont.league._world_script_bot_idx)
    assert [m.label for m in t_res.league.pool] == [m.label for m in t_cont.league.pool]
    assert [m.win_rate_ema for m in t_res.league.pool] == [
        m.win_rate_ema for m in t_cont.league.pool
    ]
    assert [m.member_net_mass for m in t_res.league.pool] == [
        m.member_net_mass for m in t_cont.league.pool
    ]
    for k, v_cont in t_cont.raw_model.state_dict().items():
        assert torch.equal(t_res.raw_model.state_dict()[k], v_cont)


def test_default_cpu_run_matches_main_139433e4_golden_and_value_support_covers_length_death(
    tmp_path: Path,
) -> None:
    """Short default CPU run matches golden losses/stats/hashes recorded on main 139433e4."""
    cfg = V3PPOConfig(
        game_config=GameV3Config(arena_radius=120.0, num_snakes=6),
        num_envs=2,
        rollout_len=4,
        minibatch_size=16,
        ppo_epochs=2,
        amp=False,
        use_channels_last=False,
        eval_every_minutes=0.0,
        seed=20261111,
        deterministic=True,
    )
    trainer = V3PPOTrainer(cfg, device="cpu")
    steps = [trainer.train_step() for _ in range(3)]

    golden_steps = [
        {
            "update": 1,
            "agent_steps": 48,
            "learner_steps": 48,
            "total_agent_steps": 48,
            "total_learner_steps": 48,
            "total_world_steps": 8,
            "episodes_completed": 0,
            "mean_ep_return": 0.048667,
            "policy_loss": -0.008145,
            "value_loss": 5.480819,
            "entropy": 1.609181,
            "approx_kl": 0.000314,
            "epoch0_approx_kl": 7.2e-05,
            "clip_frac": 0.0,
            "grad_norm": 2.801669,
            "valid_learner_rows": 48.0,
            "minibatches": 6.0,
        },
        {
            "update": 2,
            "agent_steps": 48,
            "learner_steps": 48,
            "total_agent_steps": 96,
            "total_learner_steps": 96,
            "total_world_steps": 16,
            "episodes_completed": 0,
            "mean_ep_return": 0.089,
            "policy_loss": -0.000908,
            "value_loss": 5.294169,
            "entropy": 1.608414,
            "approx_kl": 4.7e-05,
            "epoch0_approx_kl": 2.7e-05,
            "clip_frac": 0.0,
            "grad_norm": 3.187254,
            "valid_learner_rows": 48.0,
            "minibatches": 6.0,
        },
        {
            "update": 3,
            "agent_steps": 48,
            "learner_steps": 48,
            "total_agent_steps": 144,
            "total_learner_steps": 144,
            "total_world_steps": 24,
            "episodes_completed": 0,
            "mean_ep_return": 0.129333,
            "policy_loss": -0.006259,
            "value_loss": 5.081115,
            "entropy": 1.608509,
            "approx_kl": 0.000195,
            "epoch0_approx_kl": 3.9e-05,
            "clip_frac": 0.0,
            "grad_norm": 3.425069,
            "valid_learner_rows": 48.0,
            "minibatches": 6.0,
        },
    ]
    assert trainer.obs_builds_executed == 13
    is_darwin_arm64 = sys.platform == "darwin" and platform.machine() == "arm64"
    for got, exp in zip(steps, golden_steps):
        assert "league_pool_size" not in got
        assert "world_resets_executed" not in got
        assert "truncated_episodes_completed" not in got
        for k, exp_v in exp.items():
            if is_darwin_arm64 or isinstance(exp_v, int):
                assert got[k] == exp_v, f"Mismatch at update {exp['update']} key {k}"
            else:
                assert got[k] == pytest.approx(exp_v, abs=1e-5)

    if is_darwin_arm64:
        ckpt_payload = trainer.light_checkpoint_dict()
        ckpt_payload["source_checkpoint_path"] = "hermetic://golden_u3.pt"
        ckpt_payload["source_checkpoint_sha256"] = "a" * 64
        ckpt_payload["source_checkpoint_size_bytes"] = 1_000_000
        ckpt_out = tmp_path / "golden_hermetic.pt"
        torch.save(ckpt_payload, ckpt_out)
        rec = extract_eval_policy_bundle_record(ckpt_out, weights_only=True)
        bundle_meta = write_eval_policy_bundle(
            [ckpt_out], tmp_path / "golden_eval.bundle.pt", weights_only=True
        )
        assert (
            rec.policy_sha256 == "8ca260d574b8c2dd683dc90674b8f712f7b3ac3658c00553bd09166e1efe3040"
        )
        assert (
            bundle_meta["sha256"]
            == "5bd48eef87b234100246434fe1e4a81a36603b4d9c57012fc54e45c416f67f31"
        )

    # Verify value head support (`symlog` bins in [-20, 20] -> `symexp(+-20) ~= +-4.85e8`)
    # covers coordinator length-death rewards (`-23.85` at L=600, `-81.77` at max_length=2048)
    # without clamping and with tight two-hot reconstruction.
    net = EgoMultiScaleNet(EgoMultiScaleNetConfig.from_size("S", use_channels_last=False))
    targets = torch.tensor([-81.77, -23.85, -0.25, 0.0, 25.0, 150.0], dtype=torch.float32)
    z = symlog(targets)
    assert bool((z > net.bin_centers[0]).all().item())
    assert bool((z < net.bin_centers[-1]).all().item())
    dist = two_hot_encode(targets, net.bin_centers)
    decoded = symexp(torch.sum(dist * net.bin_centers, dim=-1))
    assert torch.allclose(decoded, targets, rtol=1e-3, atol=1e-5)


def test_length_scaled_and_potential_death_reward_hand_made_cases() -> None:
    """Verify exact float32 rewards for flat, length, and potential death modes."""
    acted = torch.tensor([[True, True, True, True, False]], dtype=torch.bool)
    died = torch.tensor([[False, True, True, True, True]], dtype=torch.bool)
    prev_len = torch.tensor([[20, 6, 10, 600, 600]], dtype=torch.int32)
    post_len = torch.tensor([[25, 0, 0, 0, 0]], dtype=torch.int32)
    kills = torch.tensor([[1, 0, 2, 1, 3]], dtype=torch.int32)
    info = StepInfo(
        alive=torch.tensor([[True, False, False, False, False]], dtype=torch.bool),
        life_start=torch.zeros_like(died),
        died=died,
        truncated=torch.zeros_like(died),
        in_respawn_delay=torch.tensor([[False, False, False, False, True]], dtype=torch.bool),
        length=post_len,
        prev_length=prev_len,
        mass_eaten=torch.tensor([[5, 0, 0, 0, 0]], dtype=torch.int32),
        killer_id=torch.tensor([[-1, 0, 0, 0, -1]], dtype=torch.int32),
        kill_credit=kills,
        life_age=torch.tensor([[15, 0, 0, 0, 0]], dtype=torch.int32),
    )

    cfg_flat = V3PPOConfig(
        reward_alive_const=0.01,
        reward_alive_length_coef=0.002,
        reward_length_delta_coef=0.1,
        reward_kill_coef=0.2,
        reward_death_penalty=1.0,
        reward_death_mode="flat",
        reward_death_length_coef=0.05,
    )
    rew_flat = compute_step_reward(info, acted, cfg_flat)
    expected_surv = 0.01 + 0.002 * 25.0 + 0.1 * 5.0 + 0.2 * 1.0
    assert torch.allclose(
        rew_flat,
        torch.tensor([[expected_surv, -1.0, -1.0, -1.0, 0.0]], dtype=torch.float32),
        atol=1e-6,
    )

    # Coordinator recipe: base penalty 0.25, kill_coef 0.5, length_coef 0.04 (-23.85 at L=600)
    cfg_len = V3PPOConfig(
        reward_alive_const=0.0,
        reward_alive_length_coef=0.0,
        reward_length_delta_coef=0.1,
        reward_kill_coef=0.5,
        reward_death_penalty=0.25,
        reward_death_mode="length",
        reward_death_length_coef=0.04,
    )
    rew_len = compute_step_reward(info, acted, cfg_len)
    assert torch.allclose(
        rew_len,
        torch.tensor([[1.0, -0.25, -0.25, -23.85, 0.0]], dtype=torch.float32),
        atol=1e-6,
    )

    cfg_len_l0 = V3PPOConfig(
        reward_alive_length_coef=0.0,
        reward_length_delta_coef=0.1,
        reward_kill_coef=0.0,
        reward_death_penalty=0.25,
        reward_death_mode="length",
        reward_death_length_coef=0.01,
        reward_death_min_length=100.0,
    )
    rew_len_l0 = compute_step_reward(info, acted, cfg_len_l0)
    assert torch.allclose(
        rew_len_l0,
        torch.tensor([[0.5, -0.25, -0.25, -(0.25 + 0.01 * 500.0), 0.0]], dtype=torch.float32),
        atol=1e-6,
    )

    # Potential shaping adds c*(gamma*L_t - L_{t-1}) = -c*(1-gamma)*L_t + c*dL_t on surviving
    # ticks, so cruising at constant length has slope [reward_alive_length_coef - c*(1-gamma)]*L_t.
    # For gamma=0.99, c=0.01, c*(1-gamma) = 0.0001; any value < 0.0001 (even > 0) must be refused.
    for bad_alive_coef in (-0.0001, 0.0, 0.00005, 0.000099):
        with pytest.raises(
            ValueError,
            match=r"reward_alive_length_coef >= reward_death_length_coef \* \(1 - gamma\)",
        ):
            V3PPOConfig(
                gamma=0.99,
                reward_alive_const=0.0,
                reward_alive_length_coef=bad_alive_coef,
                reward_length_delta_coef=0.0,
                reward_kill_coef=0.2,
                reward_death_penalty=0.5,
                reward_death_mode="potential",
                reward_death_length_coef=0.01,
            )

    cfg_pot = V3PPOConfig(
        gamma=0.99,
        reward_alive_const=0.0,
        reward_alive_length_coef=0.0001,
        reward_length_delta_coef=0.0,
        reward_kill_coef=0.2,
        reward_death_penalty=0.5,
        reward_death_mode="potential",
        reward_death_length_coef=0.01,
    )
    rew_pot = compute_step_reward(info, acted, cfg_pot)
    exp_pot_surv = 0.0001 * 25.0 + 0.2 * 1.0 + 0.01 * (0.99 * 25.0 - 20.0)
    assert torch.allclose(
        rew_pot,
        torch.tensor(
            [[exp_pot_surv, -(0.5 + 0.06), -(0.5 + 0.10), -(0.5 + 6.0), 0.0]],
            dtype=torch.float32,
        ),
        atol=1e-6,
    )
    # At the exact offsetting boundary alpha == c*(1-gamma) == 0.0001, cruising at constant
    # length (dL=0, kills=0, alive_const=0) imposes zero length tax at both L=10 and L=600.
    cruise_len = torch.tensor([[10, 600]], dtype=torch.int32)
    cruise_info = StepInfo(
        alive=torch.ones((1, 2), dtype=torch.bool),
        life_start=torch.zeros((1, 2), dtype=torch.bool),
        died=torch.zeros((1, 2), dtype=torch.bool),
        truncated=torch.zeros((1, 2), dtype=torch.bool),
        in_respawn_delay=torch.zeros((1, 2), dtype=torch.bool),
        length=cruise_len,
        prev_length=cruise_len,
        mass_eaten=torch.zeros((1, 2), dtype=torch.int32),
        killer_id=torch.full((1, 2), -1, dtype=torch.int32),
        kill_credit=torch.zeros((1, 2), dtype=torch.int32),
        life_age=torch.full((1, 2), 20, dtype=torch.int32),
    )
    rew_cruise = compute_step_reward(
        cruise_info, torch.ones((1, 2), dtype=torch.bool), cfg_pot
    )
    assert torch.allclose(rew_cruise, torch.zeros((1, 2), dtype=torch.float32), atol=1e-7)


def test_prepare_stages_historical_pool_and_refuses_vram_or_upload_overflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """prepare stages historical_pool.bundle.pt for train jobs and refuses cap overflows."""
    g_cfg = GameV3Config()
    pool_ckpts = [
        _save_dummy_light_ckpt(tmp_path / f"pool_{i}.pt", seed=900 + i, game_cfg=g_cfg)
        for i in range(2)
    ]
    recipe = {
        "league_learner_slots": 12,
        "league_historical_slots": 6,
        "league_scripted_slots": 6,
        "league_scripted_opponents": ["cut_off", "head_evader", "food_seeking"],
        "league_sampling": "pfsp",
        "league_reassign_mode": "respawn",
        "league_max_pool_size": 4,
        "world_reset_age_ticks": 64,
        "reward_death_mode": "length",
        "reward_death_length_coef": 0.04,
    }

    with pytest.raises(ValueError, match="exceeding league_max_pool_size"):
        validate_memory_budget(
            V3PPOConfig(
                learner_slots=12,
                league_historical_slots=6,
                league_scripted_slots=6,
                league_max_pool_size=1,
            ),
            "L4",
            historical_pool_net_sizes=("S", "S"),
        )

    with pytest.raises(ValueError, match="exceeds L4 memory budget"):
        validate_memory_budget(
            V3PPOConfig(
                num_envs=128,
                net_size="M",
                learner_slots=12,
                league_historical_slots=6,
                league_scripted_slots=6,
                league_self_snapshot_every_updates=10,
                league_max_pool_size=2000,
            ),
            "L4",
        )

    import research.v3_ppo.prepare as prep_mod

    pkt_dir = tmp_path / "pkt_ok"
    out_dir = tmp_path / "out_ok"
    summary = prepare_v3_ppo_packet(
        pkt_dir,
        commit="HEAD",
        mode="train",
        gpu="L4",
        hours=0.5,
        num_envs=2,
        rollout_len=2,
        eval_every_minutes=0.0,
        log_update_times=True,
        recipe_json=json.dumps({**recipe, "minibatch_size": 12}),
        historical_pool=pool_ckpts,
        allow_missing_canary_receipt=True,
        allow_unmerged_commit=True,
        output_dir=out_dir,
    )
    assert "historical_pool_upload" in summary
    assert summary["historical_pool_upload"]["num_policies"] == 2
    bundle_file = pkt_dir / "inputs" / "historical_pool.bundle.pt"
    ledger_file = pkt_dir / "inputs" / "verified-ledger.json"
    assert bundle_file.is_file()
    assert ledger_file.is_file()

    manifest = json.loads((pkt_dir / "dispatch-manifest.json").read_text(encoding="utf-8"))
    assert manifest["env"].get("V3_PPO_LOG_UPDATE_TIMES") == "1"
    cfg_loaded = V3PPOConfig.from_dict(json.loads(manifest["env"]["V3_PPO_CONFIG_JSON"]))
    cfg_run = V3PPOConfig.from_dict(
        {
            **cfg_loaded.to_dict(),
            "total_updates": 1,
            "amp": False,
            "use_channels_last": False,
            "eval_every_minutes": 0.0,
        }
    )
    job_res = run_training_job(
        cfg=cfg_run,
        output_dir=out_dir,
        work_dir=tmp_path / "work_ok",
        device="cpu",
        input_dir=pkt_dir / "inputs",
        ledger_path=ledger_file,
        log_update_times=True,
    )
    assert job_res["status"] == "PASS"
    assert job_res["updates_completed"] == 1
    assert "league_stats" in job_res
    assert job_res["league_stats"]["pool_size"] == 2
    assert job_res["league_stats"]["reassign_mode"] == "respawn"
    assert "truncated_episodes_completed" in job_res

    monkeypatch.setattr(prep_mod.colab_transfer_policy, "DEFAULT_TRANSFER_SECONDS", 58.0)
    with pytest.raises(ValueError, match="exceeding the 58.0 s Colab CLI transfer cap"):
        prepare_v3_ppo_packet(
            tmp_path / "pkt_over_upload",
            commit="HEAD",
            mode="train",
            gpu="L4",
            hours=2.0,
            num_envs=2,
            rollout_len=2,
            recipe_json=json.dumps({**recipe, "minibatch_size": 12}),
            historical_pool=pool_ckpts,
            allow_missing_canary_receipt=True,
            allow_unmerged_commit=True,
            output_dir=tmp_path / "out_over_upload",
        )


def test_respawn_scripted_seats_refresh_role_masks_across_rollouts_after_finalize(
    tmp_path: Path,
) -> None:
    """Respawning scripted seats + finalize_rollout_stats keeps role masks & actions exact."""
    from research.v3_ppo.eval import scripted_opponent_actions

    g_cfg = _tiny_game_cfg(num_snakes=12)
    ckpts = [
        _save_dummy_light_ckpt(tmp_path / f"b1_h_{i}.pt", seed=1400 + i, game_cfg=g_cfg)
        for i in range(3)
    ]
    bots = ("coiler", "corpse_vulture", "wall_pincher", "head_evader")
    cfg = V3PPOConfig(
        game_config=g_cfg,
        num_envs=3,
        learner_slots=4,
        league_historical_slots=4,
        league_scripted_slots=4,
        league_scripted_opponents=bots,
        league_sampling="pfsp",
        league_reassign_mode="respawn",
        rollout_len=3,
        minibatch_size=12,
        ppo_epochs=1,
        amp=False,
        use_channels_last=False,
        eval_every_minutes=0.0,
        seed=20261208,
    )
    tr = V3PPOTrainer(cfg, device="cpu", historical_pool=ckpts)
    assert tr.league is not None
    league = tr.league
    script_slots = league._script_slots_by_world

    def _assert_scripted_actions_match_current_bots(world_actions: torch.Tensor) -> None:
        cur_assign = league._world_script_bot_idx_cpu
        ref_by_bot = [scripted_opponent_actions(tr.sim, b_name) for b_name in bots]
        for env_i in range(3):
            for sub_s in range(4):
                slot_i = int(script_slots[env_i, sub_s])
                bot_i = int(cur_assign[env_i, sub_s])
                assert int(world_actions[env_i, slot_i].item()) == int(
                    ref_by_bot[bot_i][env_i, slot_i].item()
                ), f"Stale action at rollout seat (env={env_i}, sub={sub_s}, slot={slot_i})"

    # Run 5 rollouts: respawn scripted seats -> finalize_rollout_stats() -> fill_opponent_actions
    for rollout_idx in range(5):
        league.begin_rollout_stats()
        # Force scripted respawns (all seats on even rollouts, staggered subset on odd rollouts)
        for rep in range(2 if rollout_idx % 2 == 1 else 4):
            ls = torch.zeros((3, 12), dtype=torch.bool)
            for env_i in range(3):
                for sub_s, slot_s in enumerate(script_slots[env_i]):
                    if rollout_idx % 2 == 0 or ((env_i + sub_s + rep + rollout_idx) % 2 == 0):
                        ls[env_i, int(slot_s)] = True
            pl = torch.full((3, 12), 10, dtype=torch.int32)
            league.record_step_stats(
                info=StepInfo(
                    alive=torch.ones((3, 12), dtype=torch.bool),
                    life_start=ls,
                    died=torch.zeros((3, 12), dtype=torch.bool),
                    truncated=torch.zeros((3, 12), dtype=torch.bool),
                    in_respawn_delay=torch.zeros((3, 12), dtype=torch.bool),
                    length=pl,
                    prev_length=pl,
                    mass_eaten=torch.zeros((3, 12), dtype=torch.int32),
                    killer_id=torch.full((3, 12), -1, dtype=torch.int32),
                    kill_credit=torch.zeros((3, 12), dtype=torch.int32),
                    life_age=torch.ones((3, 12), dtype=torch.int32),
                ),
                acted_es=~ls,
                learner_index=tr.learner_index,
            )
        assert league._device_seats_dirty is True
        league.finalize_rollout_stats()
        assert league._device_seats_dirty is False

        # Drive multiple post-finalize ticks without new respawns and verify every scripted seat
        for _ in range(2):
            world_acts = torch.full((3, 12), 2, dtype=torch.long)
            league.fill_opponent_actions(tr.sim, world_acts)
            _assert_scripted_actions_match_current_bots(world_acts)
            tr.sim.step(world_acts, truncate=False)

        # Every cached mask must also match _script_bot_en_dev after finalize_rollout_stats()
        for b_idx, b_name in enumerate(bots):
            cur_mask = league._script_bot_en_dev == b_idx
            cached_mask = league._script_role_masks_dev.get(b_name)
            if cached_mask is None:
                assert not bool(cur_mask.any().item()), f"{b_name} missing from cached masks"
            else:
                assert torch.equal(cached_mask, cur_mask), f"{b_name} cached mask is stale"


def test_league_shared_tactical_frame_device_respawn_per_world_batching_and_compiled_pool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify per-seat vs opt-in per-world periodic, compiled pool, and multi-rollout respawn."""
    from dataclasses import replace

    from research.game_v3.rng import rng_u63_np
    import research.v3_ppo.scripted_opponents as scripted_mod
    from research.v3_ppo.eval import scripted_opponent_actions
    from research.v3_ppo.league import LEAGUE_SAMPLE_STREAM_ID

    g_cfg = _tiny_game_cfg(num_snakes=12)
    ckpts = [
        _save_dummy_light_ckpt(tmp_path / f"fast_h_{i}.pt", seed=1400 + i, game_cfg=g_cfg)
        for i in range(4)
    ]
    tactical_bots = ("coiler", "corpse_vulture", "wall_pincher", "head_evader")

    # 1a. Default periodic (`league_historical_per_world=False`) preserves legacy per-seat draws
    cfg_periodic_default = V3PPOConfig(
        game_config=g_cfg,
        num_envs=4,
        learner_slots=4,
        league_historical_slots=4,
        league_scripted_slots=4,
        league_scripted_opponents=tactical_bots,
        league_sampling="uniform",
        league_reassign_mode="periodic",
        league_resample_every_updates=8,
        rollout_len=2,
        minibatch_size=16,
        ppo_epochs=1,
        amp=False,
        use_channels_last=False,
        eval_every_minutes=0.0,
        seed=20261207,
    )
    assert cfg_periodic_default.league_historical_per_world is False
    tr_def = V3PPOTrainer(cfg_periodic_default, device="cpu", historical_pool=ckpts)
    assert tr_def.league is not None
    salt_base = int(tr_def.league.resample_counter) * 1_000_003
    exp_draws = rng_u63_np(
        cfg_periodic_default.seed,
        LEAGUE_SAMPLE_STREAM_ID,
        (salt_base + np.arange(4, dtype=np.int64))[:, None],
        np.arange(4, dtype=np.int64)[None, :],
    )
    exp_cdf = np.cumsum(tr_def.league.sampling_probabilities())
    exp_cdf[-1] = 1.0
    exp_per_seat = np.clip(
        np.searchsorted(exp_cdf, exp_draws.astype(np.float64) / float(1 << 63), side="right"),
        0,
        len(ckpts) - 1,
    )
    assert np.array_equal(tr_def.league._world_hist_pool_idx, exp_per_seat)
    assert any(len(set(row)) > 1 for row in tr_def.league._world_hist_pool_idx.tolist())

    # 1b. Opt-in `league_historical_per_world=True`: 1 historical member/world, 1 tactical frame
    cfg_periodic = replace(
        cfg_periodic_default,
        league_sampling="pfsp",
        league_historical_per_world=True,
        league_self_snapshot_every_updates=1,
        league_max_pool_size=6,
        compile_model=True,
    )
    tr_per = V3PPOTrainer(cfg_periodic, device="cpu", historical_pool=ckpts)
    assert tr_per.league is not None
    for m in tr_per.league.pool:
        assert m.model.is_compiled is True

    # Each world gets 1 historical policy across its 4 historical seats when opt-in key is True
    for env_i in range(4):
        row_vals = tr_per.league._world_hist_pool_idx[env_i].tolist()
        assert len(set(row_vals)) == 1

    # Count _build_tactical_base_frame calls during fill_opponent_actions: must be 1, not 4!
    orig_build_base = scripted_mod._build_tactical_base_frame
    base_frame_calls = 0

    def _counted_build_base(sim_arg: GameV3Sim) -> object:
        nonlocal base_frame_calls
        base_frame_calls += 1
        return orig_build_base(sim_arg)

    monkeypatch.setattr(scripted_mod, "_build_tactical_base_frame", _counted_build_base)
    world_acts = torch.full((4, 12), 2, dtype=torch.long)
    tr_per.league.fill_opponent_actions(tr_per.sim, world_acts)
    assert base_frame_calls == 1

    # Verify scripted seat actions match individual per-bot reference actions bit-for-bit
    script_Assign = tr_per.league._world_script_bot_idx
    script_slots = tr_per.league._script_slots_by_world
    for b_idx, b_name in enumerate(tactical_bots):
        ref_acts = scripted_opponent_actions(tr_per.sim, b_name)
        env_p, sub_p = np.nonzero(script_Assign == b_idx)
        for e_v, s_v in zip(env_p.tolist(), sub_p.tolist()):
            slot_v = int(script_slots[e_v, s_v])
            assert int(world_acts[e_v, slot_v].item()) == int(ref_acts[e_v, slot_v].item())

    # Step 1 update (triggers self-snapshot at u=1 -> new snapshot is also compiled!)
    tr_per.train_step()
    assert tr_per.league.pool[-1].origin == "self_snapshot"
    assert tr_per.league.pool[-1].model.is_compiled is True

    # 2. Respawn mode across 4 rollouts with finalize_rollout_stats() in between:
    #    - 0 _rebuild_device_caches() calls during per-tick respawns + rollout finalizations
    #    - 1 tactical base frame per tick
    #    - exact parity on CPU (fp64 CDF, single ObsConfig, uncompiled fp32) against a shadow
    #      reference trainer using CPU _reassign_*_seats_mask + _rebuild_device_caches + per-bot
    #      scripted_opponent_actions across all 4 rollouts and finalizations!
    cfg_resp = V3PPOConfig(
        game_config=g_cfg,
        num_envs=3,
        learner_slots=4,
        league_historical_slots=4,
        league_scripted_slots=4,
        league_scripted_opponents=tactical_bots,
        league_sampling="pfsp",
        league_reassign_mode="respawn",
        rollout_len=3,
        minibatch_size=12,
        ppo_epochs=1,
        amp=False,
        use_channels_last=False,
        eval_every_minutes=0.0,
        seed=20261208,
        deterministic=True,
    )
    tr_resp = V3PPOTrainer(cfg_resp, device="cpu", historical_pool=ckpts[:3])
    tr_ref = V3PPOTrainer(cfg_resp, device="cpu", historical_pool=ckpts[:3])
    assert tr_resp.league is not None and tr_ref.league is not None
    L_fast = tr_resp.league
    L_ref = tr_ref.league

    rebuild_calls = 0
    orig_rebuild = L_fast._rebuild_device_caches

    def _counted_rebuild() -> None:
        nonlocal rebuild_calls
        rebuild_calls += 1
        orig_rebuild()

    monkeypatch.setattr(L_fast, "_rebuild_device_caches", _counted_rebuild)

    def _ref_cpu_respawn(info_ref: StepInfo, acted_ref: torch.Tensor) -> None:
        # Run stats accumulation without device-side respawn, then execute CPU mask reassignment
        saved_mode = L_ref.reassign_mode
        L_ref.reassign_mode = "periodic"
        L_ref.record_step_stats(
            info=info_ref, acted_es=acted_ref, learner_index=tr_ref.learner_index
        )
        L_ref.reassign_mode = saved_mode
        ls_cpu = info_ref.life_start.detach().cpu().numpy()
        changed_h = L_ref._reassign_hist_seats_mask(
            ls_cpu[L_ref._hist_env_grid, L_ref._hist_slots_by_world]
        )
        changed_s = L_ref._reassign_script_seats_mask(
            ls_cpu[L_ref._script_env_grid, L_ref._script_slots_by_world]
        )
        if changed_h or changed_s:
            L_ref._rebuild_device_caches()

    def _ref_fill_opponent_actions(sim_ref: GameV3Sim, out_acts: torch.Tensor) -> None:
        # Historical forward via reference caches, scripted actions via standalone per-bot calls
        saved_script_slots = L_ref.scripted_slots
        L_ref.scripted_slots = 0
        L_ref.fill_opponent_actions(sim_ref, out_acts)
        L_ref.scripted_slots = saved_script_slots
        assign_cpu = L_ref._world_script_bot_idx
        for b_i, b_nm in enumerate(tactical_bots):
            bot_full = scripted_opponent_actions(sim_ref, b_nm)
            ep, sp = np.nonzero(assign_cpu == b_i)
            for ev, sv in zip(ep.tolist(), sp.tolist()):
                sl = int(L_ref._script_slots_by_world[ev, sv])
                out_acts[ev, sl] = bot_full[ev, sl]

    total_forced_reassignments = 0
    for r_idx in range(4):
        L_fast.begin_rollout_stats()
        L_ref.begin_rollout_stats()
        for t_idx in range(cfg_resp.rollout_len):
            # Force historical + scripted deaths before stepping on tick 1 of each rollout so real
            # simulator respawns (or explicit life_start ticks) occur across every rollout!
            base_frame_calls = 0
            acts_fast = torch.full((3, 12), 2, dtype=torch.long)
            L_fast.fill_opponent_actions(tr_resp.sim, acts_fast)
            assert base_frame_calls == 1

            acts_ref = torch.full((3, 12), 2, dtype=torch.long)
            _ref_fill_opponent_actions(tr_ref.sim, acts_ref)
            assert torch.equal(
                acts_fast, acts_ref
            ), f"Action mismatch at rollout={r_idx} tick={t_idx}"

            acted_fast = tr_resp.sim.alive & (~tr_resp.sim.truncated_pending)
            acted_ref = tr_ref.sim.alive & (~tr_ref.sim.truncated_pending)
            is_end = t_idx == (cfg_resp.rollout_len - 1)
            info_f = tr_resp.sim.step(acts_fast, truncate=is_end)
            info_r = tr_ref.sim.step(acts_ref, truncate=is_end)

            # Inject deterministic seat respawns on every tick so assignments mutate continuously
            forced_ls = info_f.life_start.clone()
            h_e = (r_idx + t_idx) % 3
            h_sub = (r_idx * 2 + t_idx) % 4
            s_e = (r_idx + t_idx + 1) % 3
            s_sub = (r_idx + t_idx * 3) % 4
            forced_ls[h_e, int(L_fast._hist_slots_by_world[h_e, h_sub])] = True
            forced_ls[s_e, int(L_fast._script_slots_by_world[s_e, s_sub])] = True
            for sub_extra in range(4):
                if r_idx % 2 == 0:
                    extra_e = (s_e + 1) % 3
                    extra_slot = int(L_fast._script_slots_by_world[extra_e, sub_extra])
                    forced_ls[extra_e, extra_slot] = True
            total_forced_reassignments += int(
                forced_ls[L_fast._hist_env_grid, L_fast._hist_slots_by_world].sum().item()
                + forced_ls[L_fast._script_env_grid, L_fast._script_slots_by_world].sum().item()
            )
            info_f_mod = StepInfo(
                alive=info_f.alive | forced_ls,
                life_start=forced_ls,
                died=info_f.died & (~forced_ls),
                truncated=info_f.truncated,
                in_respawn_delay=info_f.in_respawn_delay,
                length=torch.where(forced_ls, torch.full_like(info_f.length, 10), info_f.length),
                prev_length=info_f.prev_length,
                mass_eaten=info_f.mass_eaten,
                killer_id=info_f.killer_id,
                kill_credit=info_f.kill_credit,
                life_age=info_f.life_age,
            )
            info_r_mod = StepInfo(
                alive=info_r.alive | forced_ls,
                life_start=forced_ls.clone(),
                died=info_r.died & (~forced_ls),
                truncated=info_r.truncated,
                in_respawn_delay=info_r.in_respawn_delay,
                length=torch.where(forced_ls, torch.full_like(info_r.length, 10), info_r.length),
                prev_length=info_r.prev_length,
                mass_eaten=info_r.mass_eaten,
                killer_id=info_r.killer_id,
                kill_credit=info_r.kill_credit,
                life_age=info_r.life_age,
            )
            L_fast.record_step_stats(
                info=info_f_mod,
                acted_es=acted_fast & (~forced_ls),
                learner_index=tr_resp.learner_index,
            )
            _ref_cpu_respawn(info_r_mod, acted_ref & (~forced_ls))

        L_fast.finalize_rollout_stats()
        L_ref.finalize_rollout_stats()
        assert rebuild_calls == 0
        assert L_fast.seat_reassignments == L_ref.seat_reassignments
        assert np.array_equal(L_fast._world_hist_pool_idx, L_ref._world_hist_pool_idx)
        assert np.array_equal(L_fast._world_script_bot_idx, L_ref._world_script_bot_idx)
        assert [m.win_rate_ema for m in L_fast.pool] == pytest.approx(
            [m.win_rate_ema for m in L_ref.pool], abs=1e-12
        )
        assert [m.member_net_mass for m in L_fast.pool] == pytest.approx(
            [m.member_net_mass for m in L_ref.pool], abs=1e-6
        )

    assert total_forced_reassignments >= 36


def test_self_snapshots_survive_light_checkpoint_continuation_in_compact_bf16(
    tmp_path: Path,
) -> None:
    """LIGHT checkpoints persist compact bf16 actor-only self-snapshots and restore them."""
    from dataclasses import replace

    g_cfg = _tiny_game_cfg(num_snakes=8)
    staged_ckpt = _save_dummy_light_ckpt(tmp_path / "staged_0.pt", seed=2101, game_cfg=g_cfg)

    # 1. Mixed staged + self-snapshot pool: train 2 updates so self:u1 and self:u2 are added
    cfg = V3PPOConfig(
        game_config=g_cfg,
        num_envs=3,
        learner_slots=4,
        league_historical_slots=2,
        league_scripted_slots=2,
        league_scripted_opponents=("cut_off", "head_evader"),
        league_sampling="pfsp",
        league_reassign_mode="periodic",
        league_resample_every_updates=1,
        league_self_snapshot_every_updates=1,
        league_max_pool_size=5,
        rollout_len=2,
        minibatch_size=12,
        ppo_epochs=1,
        amp=False,
        use_channels_last=False,
        eval_every_minutes=0.0,
        seed=20261209,
    )
    tr1 = V3PPOTrainer(cfg, device="cpu", historical_pool=[staged_ckpt])
    tr1.train_step()
    tr1.train_step()
    assert tr1.league is not None
    assert [m.label for m in tr1.league.pool] == [
        tr1.league.pool[0].label,
        "self:u1",
        "self:u2",
    ]
    orig_pool_labels = [m.label for m in tr1.league.pool]
    orig_pool_ids = [m.member_id for m in tr1.league.pool]
    orig_win_emas = [m.win_rate_ema for m in tr1.league.pool]
    orig_seat_ticks = [m.seat_ticks for m in tr1.league.pool]
    orig_snap_sds = {
        m.label: {
            k: v.detach().clone()
            for k, v in m.model.state_dict().items()
            if not k.startswith("value_head.")
        }
        for m in tr1.league.pool
        if m.origin == "self_snapshot"
    }

    light_p = tmp_path / "snap_light_u2.pt"
    tr1.save_light_checkpoint(light_p)
    raw_ckpt = torch.load(light_p, map_location="cpu", weights_only=False)
    assert "league_self_snapshots" in raw_ckpt
    saved_snaps = raw_ckpt["league_self_snapshots"]
    assert len(saved_snaps) == 2
    for snap_entry in saved_snaps:
        assert snap_entry["actor_dtype"] == "bfloat16"
        asd = snap_entry["actor_state_dict"]
        assert asd
        assert not any(k.startswith("value_head.") for k in asd)
        for t_val in asd.values():
            if t_val.is_floating_point():
                assert t_val.dtype == torch.bfloat16

    # Resume into a LIGHT continuation (even with changed num_envs=2!) and verify round-trip
    cfg_cont = replace(cfg, num_envs=2)
    tr2 = V3PPOTrainer(cfg_cont, device="cpu", historical_pool=[staged_ckpt])
    tr2.load_checkpoint(light_p)
    assert tr2.league is not None
    assert [m.label for m in tr2.league.pool] == orig_pool_labels
    assert [m.member_id for m in tr2.league.pool] == orig_pool_ids
    assert [m.win_rate_ema for m in tr2.league.pool] == pytest.approx(orig_win_emas)
    assert [m.seat_ticks for m in tr2.league.pool] == orig_seat_ticks
    for m in tr2.league.pool:
        if m.origin == "self_snapshot":
            restored_sd = m.model.state_dict()
            for k, orig_v in orig_snap_sds[m.label].items():
                exp_v = orig_v.to(torch.bfloat16).to(restored_sd[k].dtype)
                assert torch.equal(restored_sd[k], exp_v), (m.label, k)

    # Step 1 more update: self:u3 appends cleanly with distinct member_id
    tr2.train_step()
    assert [m.label for m in tr2.league.pool] == [*orig_pool_labels, "self:u3"]
    assert len({m.member_id for m in tr2.league.pool}) == 4

    # 2. Self-snapshot-only league (zero staged historical_pool) round-trips via run_training_job
    out_s1 = tmp_path / "self_only_s1"
    cfg_self_only = replace(cfg, total_updates=2)
    res_s1 = run_training_job(
        cfg=cfg_self_only,
        output_dir=out_s1,
        work_dir=tmp_path / "work_s1",
        device="cpu",
    )
    assert res_s1["status"] == "PASS"
    assert [m["label"] for m in res_s1["league_stats"]["members"]] == ["self:u1", "self:u2"]

    pkt_s2 = tmp_path / "pkt_self_only_s2"
    out_s2 = tmp_path / "self_only_s2"
    prepare_v3_ppo_packet(
        pkt_s2,
        commit="HEAD",
        mode="train",
        gpu="L4",
        hours=0.5,
        prior_output_dir=out_s1,
        prior_kind="checkpoint",
        allow_missing_canary_receipt=True,
        allow_unmerged_commit=True,
        output_dir=out_s2,
    )
    res_s2 = run_training_job(
        cfg=replace(cfg_self_only, total_updates=3),
        output_dir=out_s2,
        work_dir=tmp_path / "work_s2",
        device="cpu",
        input_dir=pkt_s2 / "inputs",
        ledger_path=pkt_s2 / "inputs" / "verified-ledger.json",
    )
    assert res_s2["status"] == "PASS"
    assert [m["label"] for m in res_s2["league_stats"]["members"]] == [
        "self:u1",
        "self:u2",
        "self:u3",
    ]
