"""Fast hermetic unit tests for Game V3.1 PPO opponent league, staggered resets, and death modes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from research.game_v3.config import GameV3Config
from research.game_v3.sim import StepInfo
from research.v3_ppo.buffer import compute_gae
from research.v3_ppo.config import (
    V3PPOConfig,
    validate_memory_budget,
)
from research.v3_ppo.eval import compute_step_reward
from research.v3_ppo.job import run_training_job
from research.v3_ppo.league import build_league_seat_layout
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
    """Default V3PPOConfig keeps pure self-play, flat death penalty, no resets, and clean dict."""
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
    assert cfg.league_resample_every_updates == 1
    assert cfg.world_reset_age_ticks == 0
    assert cfg.reward_death_mode == "flat"
    assert cfg.reward_death_length_coef == 0.0
    assert cfg.reward_death_min_length is None
    assert cfg.resolved_reward_death_min_length == float(cfg.game_config.start_length)

    d = cfg.to_dict()
    for omitted in (
        "league_learner_slots",
        "league_historical_slots",
        "league_scripted_slots",
        "league_scripted_opponents",
        "league_sampling",
        "league_pfsp_power",
        "league_self_snapshot_every_updates",
        "league_max_pool_size",
        "league_pool_eviction",
        "league_resample_every_updates",
        "world_reset_age_ticks",
        "reward_death_mode",
        "reward_death_length_coef",
        "reward_death_min_length",
    ):
        assert omitted not in d
    assert V3PPOConfig.from_dict(d) == cfg

    # Non-default values round-trip cleanly through to_dict / from_dict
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
        league_resample_every_updates=5,
        world_reset_age_ticks=4096,
        reward_death_mode="length",
        reward_death_length_coef=0.008,
        reward_death_min_length=12.0,
    )
    assert V3PPOConfig.from_dict(custom.to_dict()) == custom

    # Invalid seat sum rejected
    with pytest.raises(ValueError, match="must equal num_snakes"):
        V3PPOConfig(league_learner_slots=12, league_historical_slots=6, league_scripted_slots=4)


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

    # Exact disjoint partition of (E=3, N=8) into 4 learner + 2 historical + 2 scripted per world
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

    # Snapshot frozen opponent weights and learner weights before step
    frozen_before = [
        {k: v.clone() for k, v in m.model.state_dict().items()} for m in trainer.league.pool
    ]
    learner_before = {k: v.clone() for k, v in trainer.raw_model.state_dict().items()}

    metrics = trainer.train_step()
    assert metrics["agent_steps"] == 4 * 3 * 8
    assert metrics["learner_steps"] == 4 * 12

    # Valid flat indices strictly bounded by T * M = 48 learner transitions
    valid_idx = trainer.buffer.valid_flat_indices()
    assert int(valid_idx.numel()) <= 4 * 12
    if valid_idx.numel() > 0:
        assert int(valid_idx.max().item()) < 4 * 12

    # Frozen pool models received zero gradients and zero parameter updates
    for m_idx, member in enumerate(trainer.league.pool):
        for p in member.model.parameters():
            assert p.requires_grad is False
            assert p.grad is None
        for k, v_after in member.model.state_dict().items():
            assert torch.equal(v_after, frozen_before[m_idx][k])

    # Learner model did update
    assert any(
        not torch.equal(v_after, learner_before[k])
        for k, v_after in trainer.raw_model.state_dict().items()
    )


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
    # PFSP weights favor opponents the learner beats least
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

    # Construct t2 fresh (re-seeding global RNG identically) and verify exact reproducibility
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

    # Different seed changes seat permutation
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

    # Reservoir eviction stays bounded by league_max_pool_size and is deterministic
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


def test_staggered_world_resets_exact_ticks_light_resume_and_gae_isolation(
    tmp_path: Path,
) -> None:
    """Worlds reset at exact staggered ages (incl. LIGHT resume) and GAE never crosses resets."""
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

    # Track which world has initial age 6 (resets after 2 ticks, i.e., t=1 of rollout 1)
    # and initial age 4 (resets after 4 ticks, i.e., t=3 of rollout 1).
    env_age6 = init_ages.index(6)
    env_age4 = init_ages.index(4)
    env_age2 = init_ages.index(2)
    env_age0 = init_ages.index(0)

    trainer.collect_rollout()
    # After 4 ticks:
    # - env_age6 hit 8 at tick 2 (t=1), reset to 0, then stepped 2 more ticks -> age 2
    # - env_age4 hit 8 at tick 4 (t=3), reset to 0 -> age 0
    # - env_age2 advanced 2 -> 6
    # - env_age0 advanced 0 -> 4
    ages_after_r1 = trainer.sim.world_ticks.tolist()
    assert ages_after_r1[env_age6] == 2
    assert ages_after_r1[env_age4] == 0
    assert ages_after_r1[env_age2] == 6
    assert ages_after_r1[env_age0] == 4
    assert trainer.world_resets_executed == 2

    # On step t=1 (where env_age6 reset) and t=3 (where env_age4 reset), surviving learners
    # in those worlds must be marked truncated, and episode_return_acc on env_age4 (reset on
    # the last step t=3) must be strictly 0.0!
    m_env6 = (trainer.learner_index.env_idx == env_age6).nonzero(as_tuple=False).squeeze(-1)
    m_env4 = (trainer.learner_index.env_idx == env_age4).nonzero(as_tuple=False).squeeze(-1)
    survived_env6_t1 = trainer.buffer.acted[1, m_env6] & (~trainer.buffer.died[1, m_env6])
    assert torch.equal(trainer.buffer.truncated[1, m_env6], survived_env6_t1)
    assert torch.all(trainer.episode_return_acc[m_env4] == 0.0)

    # Prove GAE does NOT bootstrap across the mid-rollout reset at t=1 for env_age6:
    # Corrupting post-reset values/rewards/last_values at t >= 2 for env_age6 must leave
    # advantages[:2, m_env6] and returns[:2, m_env6] bit-for-bit identical!
    orig_adv_pre = trainer.buffer.advantages[:2, m_env6].clone()
    orig_ret_pre = trainer.buffer.returns[:2, m_env6].clone()

    # Reconstruct exact trunc_bootstrap for t=1 from stored return[1] = r[1] + gamma * V_boot
    # (for acted & ~died seats) and verify invariance when post-reset t=2,3 and last_values
    # arewildly perturbed.
    v_boot_recovered = (
        trainer.buffer.returns[1, m_env6] - trainer.buffer.rewards[1, m_env6]
    ) / cfg.gamma
    trunc_boot = torch.zeros_like(trainer.buffer.values)
    trunc_boot[:-1] = trainer.buffer.values[1:]
    last_v_perturbed = torch.full((trainer.M,), 7777.0, dtype=torch.float32)
    trunc_boot[-1] = last_v_perturbed
    trunc_boot[1, m_env6] = v_boot_recovered

    pert_values = trainer.buffer.values.clone()
    pert_rewards = trainer.buffer.rewards.clone()
    pert_values[2:, m_env6] = 99999.0
    pert_rewards[2:, m_env6] = -55555.0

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
    assert torch.equal(adv_check[:2, m_env6], orig_adv_pre)
    assert torch.equal(ret_check[:2, m_env6], orig_ret_pre)

    # Second rollout of 4 ticks resets env_age2 (at t=1) and env_age0 (at t=3) -> 4 total resets
    trainer.ppo_update()
    trainer.collect_rollout()
    assert trainer.world_resets_executed == 4

    # Verify LIGHT checkpoint resume ALSO staggers world starting phases so worlds do not all
    # restart at tick 0 together!
    light_path = tmp_path / "stagger_light.pt"
    trainer.save_light_checkpoint(light_path)
    resumed = V3PPOTrainer(cfg, device="cpu")
    resumed.load_checkpoint(light_path)
    resumed_ages = resumed.sim.world_ticks.tolist()
    assert sorted(resumed_ages) == [0, 2, 4, 6]
    assert len(set(resumed_ages)) == 4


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

    # 1. Flat mode (default): dying seats pay -reward_death_penalty regardless of length or kills
    cfg_flat = V3PPOConfig(
        reward_alive_const=0.01,
        reward_alive_length_coef=0.002,
        reward_length_delta_coef=0.1,
        reward_kill_coef=0.2,
        reward_death_penalty=1.0,
        reward_death_mode="flat",
        reward_death_length_coef=0.05,  # ignored in flat mode
    )
    rew_flat = compute_step_reward(info, acted, cfg_flat)
    expected_surv = 0.01 + 0.002 * 25.0 + 0.1 * 5.0 + 0.2 * 1.0
    assert torch.allclose(
        rew_flat,
        torch.tensor([[expected_surv, -1.0, -1.0, -1.0, 0.0]], dtype=torch.float32),
        atol=1e-6,
    )

    # 2. Length mode with default L0 = start_length (10)
    cfg_len = V3PPOConfig(
        reward_alive_const=0.0,
        reward_alive_length_coef=0.0,
        reward_length_delta_coef=0.1,
        reward_kill_coef=0.2,
        reward_death_penalty=1.0,
        reward_death_mode="length",
        reward_death_length_coef=0.008,
    )
    rew_len = compute_step_reward(info, acted, cfg_len)
    # Seat 0: alive, +5 len, 1 kill -> 0.5 + 0.2 = 0.7
    # Seat 1: died at L=6 (< L0=10) -> -(1.0 + 0) = -1.0
    # Seat 2: died at L=10 (== L0=10, simultaneous 2 kills ignored on death) -> -1.0
    # Seat 3: died at L=600 -> -(1.0 + 0.008 * 590) = -5.72
    # Seat 4: ~acted -> 0.0
    assert torch.allclose(
        rew_len,
        torch.tensor([[0.7, -1.0, -1.0, -5.72, 0.0]], dtype=torch.float32),
        atol=1e-6,
    )

    # Custom L0 = 100.0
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

    # 3. Potential mode: survive adds c * (gamma * L' - L), death pays -(d0 + c * L)
    cfg_pot = V3PPOConfig(
        gamma=0.99,
        reward_alive_const=0.0,
        reward_alive_length_coef=0.0,
        reward_length_delta_coef=0.0,
        reward_kill_coef=0.2,
        reward_death_penalty=0.5,
        reward_death_mode="potential",
        reward_death_length_coef=0.01,
    )
    rew_pot = compute_step_reward(info, acted, cfg_pot)
    exp_pot_surv = 0.2 * 1.0 + 0.01 * (0.99 * 25.0 - 20.0)
    assert torch.allclose(
        rew_pot,
        torch.tensor(
            [[exp_pot_surv, -(0.5 + 0.06), -(0.5 + 0.10), -(0.5 + 6.0), 0.0]],
            dtype=torch.float32,
        ),
        atol=1e-6,
    )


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
        "league_max_pool_size": 4,
        "world_reset_age_ticks": 64,
        "reward_death_mode": "length",
        "reward_death_length_coef": 0.008,
    }

    # 1. Pool count > league_max_pool_size refused cleanly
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

    # 2. Oversized GPU pool VRAM refused cleanly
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

    # 3. Valid train packet stages historical_pool.bundle.pt and runs via run_training_job
    import research.v3_ppo.prepare as prep_mod

    pkt_dir = tmp_path / "pkt_ok"
    out_dir = tmp_path / "out_ok"
    summary = prepare_v3_ppo_packet(
        pkt_dir,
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
        output_dir=out_dir,
    )
    assert "historical_pool_upload" in summary
    assert summary["historical_pool_upload"]["num_policies"] == 2
    bundle_file = pkt_dir / "inputs" / "historical_pool.bundle.pt"
    ledger_file = pkt_dir / "inputs" / "verified-ledger.json"
    assert bundle_file.is_file()
    assert ledger_file.is_file()

    manifest = json.loads((pkt_dir / "dispatch-manifest.json").read_text(encoding="utf-8"))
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
    )
    assert job_res["status"] == "PASS"
    assert job_res["updates_completed"] == 1
    assert "league_stats" in job_res
    assert job_res["league_stats"]["pool_size"] == 2

    # 4. Upload cap overflow refused cleanly with exact fitting count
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
