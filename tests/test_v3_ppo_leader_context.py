"""Tests for opt-in leader-context scalars, the zero-init scalar adapter and the leader bonus."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from research.game_v3.config import GameV3Config
from research.game_v3.obs import (
    DEFAULT_OBS_CONFIG,
    NUM_SCALAR_FEATURES,
    NUM_SCALAR_FEATURES_WITH_LEADER,
    SCALAR_ALIVE_FRAC,
    SCALAR_IS_LEADER,
    SCALAR_LEADER_LEN_RATIO,
    SCALAR_MASS_SHARE,
    SCALAR_RANK_FRAC,
    SCALAR_RIVAL_BEARING_COS,
    SCALAR_RIVAL_BEARING_SIN,
    SCALAR_RIVAL_DIST,
    LearnerIndex,
    ObsConfig,
    build_obs,
    build_obs_reference,
)
from research.game_v3.reference import ReferenceWorld
from research.game_v3.scripted import food_seeking_actions
from research.game_v3.sim import GameV3Sim, StepInfo
from research.v3_ppo.anchor_eval import evaluate_anchor
from research.v3_ppo.arena_eval import (
    evaluate_head_to_head,
    evaluate_long_game,
    evaluate_round_robin,
    load_eval_policy,
    load_eval_policy_bundle,
    write_eval_policy_bundle,
)
from research.v3_ppo.config import (
    V3PPOConfig,
    assert_resume_config_compatible,
    obs_layout_from_ppo_config,
    parse_recipe_overrides,
)
from research.v3_ppo.eval import compute_step_reward, strict_leader_mask
from research.v3_ppo.net import (
    CheckpointChannelMismatchError,
    EgoMultiScaleNet,
    EgoMultiScaleNetConfig,
)
from research.v3_ppo.trainer import V3PPOTrainer

LC = ObsConfig(leader_context=True)
_GAME = GameV3Config(arena_radius=75.0, num_snakes=6)


def _cfg(**kw: object) -> V3PPOConfig:
    base: dict[str, object] = dict(
        game_config=_GAME,
        num_envs=2,
        learner_slots=6,
        net_size="S",
        rollout_len=4,
        ppo_epochs=1,
        minibatch_size=8,
        amp=False,
        use_channels_last=True,
        deterministic=True,
        seed=101,
        eval_every_minutes=0.0,
        eval_every_updates=0,
    )
    base.update(kw)
    return V3PPOConfig(**base)  # type: ignore[arg-type]


def _make_light_ckpt(out_dir: Path, name: str, **kw: object) -> tuple[Path, V3PPOTrainer]:
    trainer = V3PPOTrainer(_cfg(**kw), device="cpu")
    trainer.train_step()
    ckpt_p = out_dir / name / "exports" / "checkpoints" / "light_u0000001.pt"
    trainer.save_light_checkpoint(ckpt_p)
    return ckpt_p, trainer


def _played_sim(num_envs: int = 3, ticks: int = 20) -> GameV3Sim:
    sim = GameV3Sim(_GAME, num_envs=num_envs, seeds=list(range(1, num_envs + 1)))
    for _ in range(ticks):
        sim.step(food_seeking_actions(sim))
    return sim


def _forward(net: EgoMultiScaleNet, obs) -> object:  # type: ignore[no-untyped-def]
    with torch.no_grad():
        return net(
            obs.raster_s1.flatten(0, 1),
            obs.raster_s4.flatten(0, 1),
            obs.raster_s16.flatten(0, 1),
            obs.scalars.flatten(0, 1),
            action_mask=obs.action_mask.flatten(0, 1),
        )


# ----------------------------------------------------------------------------- default path


def test_default_path_unchanged_obs_layout_net_and_config() -> None:
    """Option off: 8 scalars, no adapter, no new config/layout keys; on: first 8 scalars equal."""
    assert DEFAULT_OBS_CONFIG.leader_context is False
    assert DEFAULT_OBS_CONFIG.num_scalars == NUM_SCALAR_FEATURES == 8
    assert LC.num_scalars == NUM_SCALAR_FEATURES_WITH_LEADER == 16
    assert not LC.is_default

    cfg = _cfg()
    d = cfg.to_dict()
    assert "obs_leader_context" not in d and "reward_leader_bonus" not in d
    lay = obs_layout_from_ppo_config(cfg)
    assert lay.scalar_dim == 8 and "leader_context" not in lay.to_dict()
    lay_lc = obs_layout_from_ppo_config(_cfg(obs_leader_context=True))
    assert lay_lc.scalar_dim == 16 and lay_lc.to_dict()["leader_context"] is True
    assert lay_lc.geometry_key() == lay.geometry_key()
    assert type(lay).from_dict(lay_lc.to_dict()) == lay_lc
    # A ttv-only layout dict keeps its exact pre-existing key set.
    lay_ttv = obs_layout_from_ppo_config(_cfg(obs_ttv_channels=True))
    assert "leader_context" not in lay_ttv.to_dict()

    net = EgoMultiScaleNet(EgoMultiScaleNetConfig.from_size("S", use_bf16_autocast=False))
    assert net.scalar_adapter is None
    assert not any(k.startswith("scalar_adapter") for k in net.state_dict())
    assert tuple(net.scalar_stem[0].weight.shape) == (64, 8)

    sim = _played_sim()
    obs_def = build_obs(sim)
    obs_lc = build_obs(sim, obs_config=LC)
    assert tuple(obs_def.scalars.shape) == (3, 6, 8)
    assert tuple(obs_lc.scalars.shape) == (3, 6, 16)
    assert torch.equal(obs_def.scalars, obs_lc.scalars[..., :8])
    assert torch.equal(obs_def.raster_s1, obs_lc.raster_s1)
    assert torch.equal(obs_def.raster_s16, obs_lc.raster_s16)
    assert torch.equal(obs_def.action_mask, obs_lc.action_mask)


# ----------------------------------------------------------------------------- scalars


def _hand_world() -> GameV3Sim:
    """1 world, 6 slots: lengths [40, 20, 40, 10, 80(dead), 30]; slot 4 dead."""
    sim = GameV3Sim(_GAME, num_envs=1, seeds=[7])
    alive = torch.tensor([[True, True, True, True, False, True]])
    length = torch.tensor([[40, 20, 40, 10, 80, 30]], dtype=sim.length.dtype)
    one = int(_GAME.arena_radius_fp) // 10  # 1/10 arena radius in fp units
    pos = torch.tensor(
        [[[0, 0], [3 * one, 0], [0, 4 * one], [-one, 0], [5 * one, 5 * one], [0, -2 * one]]],
        dtype=sim.head_pos.dtype,
    )
    sim.alive.copy_(alive)
    sim.length.copy_(length)
    sim.head_pos.copy_(pos)
    sim.theta.zero_()  # heading +x for everyone
    return sim


def test_leader_context_scalars_on_hand_built_world() -> None:
    """Each of the 8 scalars matches a hand computation (incl. ties, dead seats, rival choice)."""
    sim = _hand_world()
    sc = build_obs(sim, obs_config=LC).scalars[0]
    one = int(_GAME.arena_radius_fp) // 10
    diam = 2.0 * float(_GAME.arena_radius_fp)
    total = 40 + 20 + 40 + 10 + 30

    def row(i: int) -> list[float]:
        return [float(v) for v in sc[i, 8:].tolist()]

    # Slot 0 (len 40, tied top with slot 2): rank 0, no strict leader, rival = slot 2 at +y.
    r0 = row(0)
    assert r0[SCALAR_RANK_FRAC - 8] == 0.0
    assert r0[SCALAR_LEADER_LEN_RATIO - 8] == 1.0
    assert r0[SCALAR_MASS_SHARE - 8] == pytest.approx(40 / total, abs=1e-7)
    assert r0[SCALAR_ALIVE_FRAC - 8] == pytest.approx(5 / 6, abs=1e-7)
    # heading +x, target straight +y: forward component 0, lateral = -1 in this convention
    assert r0[SCALAR_RIVAL_BEARING_SIN - 8] == pytest.approx(-1.0, abs=1e-6)
    assert r0[SCALAR_RIVAL_BEARING_COS - 8] == pytest.approx(0.0, abs=1e-6)
    assert r0[SCALAR_RIVAL_DIST - 8] == pytest.approx(4 * one / diam, abs=1e-6)
    assert r0[SCALAR_IS_LEADER - 8] == 0.0

    # Slot 1 (len 20): 3 alive heavier (0, 2, 5) -> 3/5; rival = slot 0 (tie 0/2 -> lowest).
    r1 = row(1)
    assert r1[SCALAR_RANK_FRAC - 8] == pytest.approx(3 / 5, abs=1e-7)
    assert r1[SCALAR_LEADER_LEN_RATIO - 8] == pytest.approx(0.5, abs=1e-7)
    assert r1[SCALAR_RIVAL_BEARING_SIN - 8] == pytest.approx(0.0, abs=1e-6)
    assert r1[SCALAR_RIVAL_BEARING_COS - 8] == pytest.approx(-1.0, abs=1e-6)  # rival behind
    assert r1[SCALAR_RIVAL_DIST - 8] == pytest.approx(3 * one / diam, abs=1e-6)

    # Slot 3 (len 10): last of 5 alive -> 4/5; rival slot 0 straight ahead at distance 1.
    r3 = row(3)
    assert r3[SCALAR_RANK_FRAC - 8] == pytest.approx(4 / 5, abs=1e-7)
    assert r3[SCALAR_RIVAL_BEARING_COS - 8] == pytest.approx(1.0, abs=1e-6)
    assert r3[SCALAR_IS_LEADER - 8] == 0.0

    # Dead slot 4 (len 80) is ignored by everyone and its own row is all zero.
    assert row(4) == [0.0] * 8

    # Make slot 2 the strict leader: only it gets the flag; its rival is the runner-up slot 0.
    sim.length[0, 2] = 50
    sc2 = build_obs(sim, obs_config=LC).scalars[0]
    assert [float(v) for v in sc2[:, SCALAR_IS_LEADER]] == [0, 0, 1, 0, 0, 0]
    assert float(sc2[2, SCALAR_RANK_FRAC]) == 0.0
    assert float(sc2[2, SCALAR_RIVAL_BEARING_SIN]) == pytest.approx(1.0, abs=1e-6)  # 0 at -y
    assert float(sc2[0, SCALAR_LEADER_LEN_RATIO]) == pytest.approx(40 / 50, abs=1e-7)

    # Learner-subset build returns the same rows as the all-seat build.
    mask = torch.tensor([[False, True, True, False, False, True]])
    sub = build_obs(sim, learner_index=LearnerIndex(sim, mask), obs_config=LC)
    assert torch.equal(sub.scalars, sc2[mask[0]])


def test_leader_context_matches_numpy_reference_after_play() -> None:
    """GPU-path leader scalars agree with the plain-Python reference on a played world."""
    sim = GameV3Sim(_GAME, num_envs=1, seeds=[4242])
    ref = ReferenceWorld(_GAME, seed=4242)
    for _ in range(40):
        act = food_seeking_actions(sim)
        sim.step(act)
        ref.step(act.numpy()[0])
    obs = build_obs(sim, obs_config=LC)
    obs_ref = build_obs_reference(ref, obs_config=LC)
    assert obs_ref.scalars.shape == (6, 16)
    np.testing.assert_array_equal(obs.scalars[0, :, :8].numpy(), obs_ref.scalars[:, :8])
    np.testing.assert_allclose(obs.scalars[0].numpy(), obs_ref.scalars, rtol=0, atol=2e-6)
    assert float(obs_ref.scalars[:, SCALAR_ALIVE_FRAC].max()) > 0.0
    assert all(math.isfinite(float(v)) for v in obs.scalars.flatten())


# ----------------------------------------------------------------------------- net adapter


@pytest.mark.parametrize("size", ["S", "M"])
def test_scalar_adapter_warm_start_bit_identical_at_step0(size: str) -> None:
    """An 8-scalar S/M state dict warm-started into a 16-scalar net gives identical outputs."""
    torch.manual_seed(3)
    net_8 = EgoMultiScaleNet(EgoMultiScaleNetConfig.from_size(size, use_bf16_autocast=False))
    # Make the trained weights non-trivial (value head is zero-init at construction).
    with torch.no_grad():
        for p in net_8.value_head.parameters():
            p.normal_(0.0, 0.05)
    net_8.eval()
    sd_8 = net_8.state_dict()

    net_16 = EgoMultiScaleNet(
        EgoMultiScaleNetConfig.from_size(
            size, scalar_dim=NUM_SCALAR_FEATURES_WITH_LEADER, use_bf16_autocast=False
        )
    )
    assert net_16.scalar_adapter is not None
    with pytest.raises(CheckpointChannelMismatchError, match="allow_input_adapter=True"):
        net_16.load_checkpoint_state_dict(sd_8, allow_input_adapter=False)
    info = net_16.load_checkpoint_state_dict(sd_8, allow_input_adapter=True)
    assert info["adapted_scalars"] is True and info["adapted_input_channels"] is False
    assert info["source_scalar_dim"] == 8 and info["target_scalar_dim"] == 16
    assert float(net_16.scalar_adapter.weight.detach().abs().sum()) == 0.0
    net_16.eval()

    sim = _played_sim()
    obs_8 = build_obs(sim)
    obs_16 = build_obs(sim, obs_config=LC)
    assert float(obs_16.scalars[..., 8:].abs().sum()) > 0.0
    out_8 = _forward(net_8, obs_8)
    out_16 = _forward(net_16, obs_16)
    assert torch.equal(out_8.policy_logits, out_16.policy_logits)  # type: ignore[attr-defined]
    assert torch.equal(out_8.value_logits, out_16.value_logits)  # type: ignore[attr-defined]
    assert torch.equal(out_8.value, out_16.value)  # type: ignore[attr-defined]

    # Reverse direction (16-scalar state into an 8-scalar net) is refused.
    with pytest.raises(CheckpointChannelMismatchError, match="extra-scalar adapter"):
        net_8.load_checkpoint_state_dict(net_16.state_dict(), allow_input_adapter=True)


def test_scalar_adapter_gets_gradients_and_combines_with_ttv_adapter() -> None:
    """13ch/8-scalar -> 15ch/16-scalar warm start is identical; the adapter then learns."""
    torch.manual_seed(5)
    net_a = EgoMultiScaleNet(EgoMultiScaleNetConfig.from_size("S", use_bf16_autocast=False))
    net_a.eval()
    net_b = EgoMultiScaleNet(
        EgoMultiScaleNetConfig.from_size(
            "S", in_channels=15, scalar_dim=16, use_bf16_autocast=False
        )
    )
    info = net_b.load_checkpoint_state_dict(net_a.state_dict(), allow_input_adapter=True)
    assert info["adapted_input_channels"] is True and info["adapted_scalars"] is True
    net_b.eval()
    sim = _played_sim()
    out_a = _forward(net_a, build_obs(sim))
    obs_b = build_obs(sim, obs_config=ObsConfig(ttv_channels=True, leader_context=True))
    out_b = _forward(net_b, obs_b)
    assert torch.equal(out_a.policy_logits, out_b.policy_logits)  # type: ignore[attr-defined]
    assert torch.equal(out_a.value, out_b.value)  # type: ignore[attr-defined]

    net_b.train()
    out = net_b(
        obs_b.raster_s1.flatten(0, 1),
        obs_b.raster_s4.flatten(0, 1),
        obs_b.raster_s16.flatten(0, 1),
        obs_b.scalars.flatten(0, 1),
        action_mask=obs_b.action_mask.flatten(0, 1),
    )
    (out.policy_logits.logsumexp(-1).sum() + out.value.sum()).backward()
    assert net_b.scalar_adapter is not None and net_b.scalar_adapter.weight.grad is not None
    assert float(net_b.scalar_adapter.weight.grad.abs().sum()) > 0.0


# ----------------------------------------------------------------------------- reward


def _info(alive: list[list[bool]], length: list[list[int]], died: list[list[bool]]) -> StepInfo:
    a = torch.tensor(alive)
    z = torch.zeros_like(a)
    ln = torch.tensor(length, dtype=torch.int32)
    return StepInfo(
        alive=a,
        life_start=z,
        died=torch.tensor(died),
        truncated=z,
        in_respawn_delay=z,
        length=ln,
        prev_length=ln.clone(),
        mass_eaten=torch.zeros_like(ln),
        killer_id=torch.full_like(ln, -1),
        kill_credit=torch.zeros_like(ln),
        life_age=torch.zeros_like(ln),
    )


def test_leader_bonus_fires_only_for_strict_leader() -> None:
    """World 0: strict leader slot 1; world 1: tie at top -> none; dead seats never pay."""
    info = _info(
        alive=[[True, True, True, False], [True, True, True, False]],
        length=[[30, 50, 20, 0], [40, 40, 10, 0]],
        died=[[False, False, False, True], [False, False, False, True]],
    )
    # prev_length of the dying seat is large: a dead seat must never count as the leader.
    info.prev_length[0, 3] = 500
    assert strict_leader_mask(info).tolist() == [
        [False, True, False, False],
        [False, False, False, False],
    ]
    acted = torch.ones((2, 4), dtype=torch.bool)
    base = _cfg(reward_death_mode="length", reward_death_length_coef=0.04)
    bonus = _cfg(
        reward_death_mode="length", reward_death_length_coef=0.04, reward_leader_bonus=0.01
    )
    r0 = compute_step_reward(info, acted, base)
    r1 = compute_step_reward(info, acted, bonus)
    diff = (r1 - r0).tolist()
    assert diff[0][1] == pytest.approx(0.01, abs=1e-7)
    assert [d for i, d in enumerate(diff[0]) if i != 1] == [0.0, 0.0, 0.0]
    assert diff[1] == [0.0, 0.0, 0.0, 0.0]
    # Death penalty is unchanged (seat 3 died in both worlds).
    assert torch.equal(r0[:, 3], r1[:, 3])
    # Zero bonus is bit-identical to the default path.
    r_def = compute_step_reward(info, acted, _cfg())
    assert torch.equal(compute_step_reward(info, acted, _cfg(reward_leader_bonus=0.0)), r_def)


# ----------------------------------------------------------------------------- config + trainer


def test_config_recipe_keys_and_resume_guard() -> None:
    """Recipe JSON accepts the new keys; an 8->16 scalar continuation needs the adapter flag."""
    parsed = parse_recipe_overrides(
        {"obs_leader_context": True, "obs_warm_start_adapter": True, "reward_leader_bonus": 0.002}
    )
    assert parsed == {
        "obs_leader_context": True,
        "obs_warm_start_adapter": True,
        "reward_leader_bonus": 0.002,
    }
    old = _cfg()
    new_no = _cfg(obs_leader_context=True)
    new_ok = _cfg(obs_leader_context=True, obs_warm_start_adapter=True, reward_leader_bonus=0.002)
    with pytest.raises(ValueError, match="leader-context scalar adapter"):
        assert_resume_config_compatible(old, new_no, allow_recipe_change=True)
    assert_resume_config_compatible(old, new_ok, allow_recipe_change=True)
    with pytest.raises(ValueError):
        assert_resume_config_compatible(new_ok, old, allow_recipe_change=True)
    rt = V3PPOConfig.from_dict(json.loads(json.dumps(new_ok.to_dict())))
    assert rt == new_ok
    with pytest.raises(ValueError, match="reward_leader_bonus must be finite"):
        _cfg(reward_leader_bonus=float("nan"))


def test_trainer_warm_start_from_8_scalar_checkpoint(tmp_path: Path) -> None:
    """Trainer resumes an 8-scalar light checkpoint into a 16-scalar net with the bonus on."""
    ckpt_8, tr_8 = _make_light_ckpt(tmp_path, "base8", seed=777)
    cfg_16 = _cfg(
        seed=777, obs_leader_context=True, obs_warm_start_adapter=True, reward_leader_bonus=0.01
    )
    tr_no = V3PPOTrainer(_cfg(seed=777, obs_leader_context=True), device="cpu")
    with pytest.raises(ValueError, match="obs_warm_start_adapter=True"):
        tr_no.load_checkpoint(ckpt_8, allow_recipe_change=True)

    tr_16 = V3PPOTrainer(cfg_16, device="cpu")
    tr_16.load_checkpoint(ckpt_8, allow_recipe_change=True)
    assert tr_16.updates_completed == 1
    tr_8.raw_model.eval()
    tr_16.raw_model.eval()
    sim = _played_sim()
    out_8 = _forward(tr_8.raw_model, build_obs(sim))
    out_16 = _forward(tr_16.raw_model, build_obs(sim, obs_config=LC))
    assert torch.equal(out_8.policy_logits, out_16.policy_logits)  # type: ignore[attr-defined]
    assert torch.equal(out_8.value, out_16.value)  # type: ignore[attr-defined]

    tr_16.raw_model.train()
    tr_16.train_step()
    assert tr_16.updates_completed == 2
    assert tr_16.raw_model.scalar_adapter is not None
    assert float(tr_16.raw_model.scalar_adapter.weight.detach().abs().sum()) > 0.0

    # 16 -> 16 resume of its own checkpoint is a plain load.
    p16 = tmp_path / "lc16.pt"
    tr_16.save_light_checkpoint(p16)
    tr_back = V3PPOTrainer(cfg_16, device="cpu")
    tr_back.load_checkpoint(p16)
    assert torch.equal(
        tr_back.raw_model.scalar_adapter.weight,  # type: ignore[union-attr]
        tr_16.raw_model.scalar_adapter.weight,  # type: ignore[union-attr]
    )


# ----------------------------------------------------------------------------- mixed eval/league


def test_mixed_scalar_layouts_in_eval_paths_and_league(tmp_path: Path) -> None:
    """16-scalar and 8-scalar checkpoints load side by side; each gets obs for its own layout."""
    ckpt_8, _ = _make_light_ckpt(tmp_path, "ref8", seed=111)
    ckpt_16, _ = _make_light_ckpt(
        tmp_path, "cand16", seed=222, obs_leader_context=True, reward_leader_bonus=0.01
    )
    pol_16 = load_eval_policy(ckpt_16, label="cand16", device="cpu")
    pol_8 = load_eval_policy(ckpt_8, label="ref8", device="cpu")
    assert pol_16.obs_layout.scalar_dim == 16 and pol_16.obs_layout.leader_context
    assert pol_8.obs_layout.scalar_dim == 8
    assert pol_16.model.cfg.scalar_dim == 16

    bundle_p = tmp_path / "mixed.eval.pt"
    write_eval_policy_bundle([ckpt_16, ckpt_8], bundle_p, weights_only=True)
    assert [p.obs_layout.scalar_dim for p in load_eval_policy_bundle(bundle_p, device="cpu")] == [
        16,
        8,
    ]

    common = dict(num_envs=2, burnin_ticks=4, window_ticks=12, seed=42, bootstrap_samples=50)
    h2h = evaluate_head_to_head(
        [pol_16, pol_8], mass_bin_ticks=8, **common  # type: ignore[arg-type]
    )
    assert len(h2h["per_policy"]) == 2
    rr = evaluate_round_robin(
        [pol_16, pol_8], mass_bin_ticks=8, batched=True, **common  # type: ignore[arg-type]
    )
    assert len(rr["standings"]) == 2
    anc = evaluate_anchor(
        [pol_16],
        [pol_8],
        scripted_opponents=("food_seeking",),
        learner_slots=2,
        **common,  # type: ignore[arg-type]
    )
    assert anc["eval_config"]["obs_layout"]["scalar_dim"] == 16
    lg = evaluate_long_game(
        pol_16,
        num_envs=2,
        burnin_ticks=4,
        window_ticks=12,
        learner_slots=2,
        opponent_policy="food_seeking",
        num_world_age_bins=6,
        seed=42,
    )
    assert lg["policies"][0]["obs_layout"]["scalar_dim"] == 16

    # League: 16-scalar learner with an 8-scalar staged member and 16-scalar self-snapshots.
    cfg_l = _cfg(
        num_envs=4,
        learner_slots=None,
        league_learner_slots=3,
        league_historical_slots=2,
        league_scripted_slots=1,
        league_scripted_opponents=("coiler",),
        league_self_snapshot_every_updates=1,
        league_max_pool_size=4,
        minibatch_size=12,
        seed=909,
        obs_leader_context=True,
        reward_leader_bonus=0.01,
    )
    tr = V3PPOTrainer(cfg_l, device="cpu", historical_pool=[ckpt_8])
    assert tr.league is not None
    assert [m.obs_layout.scalar_dim for m in tr.league.pool] == [8]
    tr.train_step()
    tr.train_step()
    assert sorted({m.obs_layout.scalar_dim for m in tr.league.pool}) == [8, 16]
    assert all(m.model.cfg.scalar_dim == m.obs_layout.scalar_dim for m in tr.league.pool)
