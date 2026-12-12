"""`L` net preset and function-preserving `M` -> `L` widening for Game V3.1 PPO."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from research.game_v3.config import GameV3Config
from research.game_v3.obs import NUM_RASTER_CHANNELS, NUM_RASTER_CHANNELS_WITH_TTV
from research.v3_ppo.config import (
    NET_PRESETS,
    V3PPOConfig,
    estimate_training_memory,
    extract_recipe_dict,
    immutable_config_diff,
    parse_recipe_overrides,
)
from research.v3_ppo.net import (
    EgoMultiScaleNet,
    EgoMultiScaleNetConfig,
    GroupedLayerNorm,
    build_ego_multiscale_net,
    widen_state_dict,
)
from research.v3_ppo.trainer import V3PPOTrainer

# sha256 of ``repr(build_ego_multiscale_net(size, in_channels=ch))`` on `main` before `L` was
# added: module types, shapes, GroupNorm groups and LayerNorm eps (and so the seeded init order).
_BASE_REPR_SHA256: dict[tuple[str, int], str] = {
    ("S", 13): "763ac80c2b4ab0cfa583fa842a71fb82bf5bb67dbc68c4f580761f0fa95b01be",
    ("S", 15): "8d19dfcda4e15ea6a7704589a3466801b80f065651b653969b3e9d8c88174fe7",
    ("M", 13): "9af2a6df08f5a690d8096d13c2f9df126d485dd5d3fc34cecee389b59ab3d85b",
    ("M", 15): "228eb6d0e2529582adc7d34299a52afd5e727978e9664d1fb35ba8313006c5a9",
}


def _perturbed_m(*, in_channels: int = NUM_RASTER_CHANNELS, seed: int = 0) -> EgoMultiScaleNet:
    """Return an `M` net whose norms and zero-init value head are randomized (trained-like)."""
    torch.manual_seed(seed)
    net = EgoMultiScaleNet(
        EgoMultiScaleNetConfig.from_size("M", in_channels=in_channels, use_bf16_autocast=False)
    )
    with torch.no_grad():
        for name, param in net.named_parameters():
            if param.ndim == 1:
                param.add_(0.1 * torch.randn_like(param))
        net.value_head[-1].weight.normal_(0.0, 0.05)
        net.value_head[-1].bias.normal_(0.0, 0.05)
    return net


def _random_obs(batch: int, channels: int, seed: int) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator().manual_seed(seed)
    r1 = torch.randint(0, 256, (batch, channels, 64, 64), dtype=torch.uint8, generator=gen)
    r4 = torch.randint(0, 256, (batch, channels, 32, 32), dtype=torch.uint8, generator=gen)
    r16 = torch.randint(0, 256, (batch, channels, 32, 32), dtype=torch.uint8, generator=gen)
    scalars = torch.randn(batch, 8, generator=gen)
    mask = torch.rand(batch, 10, generator=gen) > 0.3
    return r1, r4, r16, scalars, mask


def _widened_l(m_net: EgoMultiScaleNet, *, in_channels: int, use_cl: bool) -> EgoMultiScaleNet:
    l_net = EgoMultiScaleNet(
        EgoMultiScaleNetConfig.from_size(
            "L", in_channels=in_channels, use_channels_last=use_cl, use_bf16_autocast=False
        )
    )
    l_net.load_checkpoint_state_dict(
        widen_state_dict(m_net.state_dict(), src_size="M", dst_net=l_net),
        allow_input_adapter=in_channels != m_net.cfg.in_channels,
    )
    return l_net


def _tiny_cfg(net_size: str, **kw: object) -> V3PPOConfig:
    base = {
        "game_config": GameV3Config(arena_radius=75.0, num_snakes=6),
        "num_envs": 2,
        "learner_slots": 6,
        "net_size": net_size,
        "rollout_len": 4,
        "ppo_epochs": 1,
        "minibatch_size": 8,
        "amp": False,
        "use_channels_last": True,
        "deterministic": True,
        "seed": 4242,
        "eval_every_minutes": 0.0,
        "eval_every_updates": 0,
    }
    base.update(kw)
    return V3PPOConfig(**base)  # type: ignore[arg-type]


def test_s_and_m_architecture_unchanged_by_default() -> None:
    """S and M build the same modules (and so the same seeded weights) as before `L` existed."""
    for (size, in_ch), want in _BASE_REPR_SHA256.items():
        net = build_ego_multiscale_net(size, in_channels=in_ch)  # type: ignore[arg-type]
        assert hashlib.sha256(repr(net).encode()).hexdigest() == want, (size, in_ch)
        assert not any(isinstance(mod, GroupedLayerNorm) for mod in net.modules())
    assert NET_PRESETS["S"].exact_param_count == 1_008_657
    assert NET_PRESETS["M"].exact_param_count == 4_927_841
    default_cfg = V3PPOConfig()
    assert default_cfg.net_warm_start_widen is False
    assert "net_warm_start_widen" not in default_cfg.to_dict()
    assert "net_warm_start_widen" not in extract_recipe_dict(default_cfg)


def test_l_preset_param_count_and_norm_grouping() -> None:
    """L builds ~17.8M params with M-sized norm groups in the stems and trunk."""
    preset = NET_PRESETS["L"]
    net = build_ego_multiscale_net("L")
    assert net.parameter_count() == preset.exact_param_count == 17_757_465
    assert 15_000_000 <= net.parameter_count() <= 20_000_000
    assert preset.widen_parent == "M"
    assert net.stem_s1.net[-2].num_groups == 32
    assert net.stem_s4.net[-2].num_groups == 32
    fusion_norm = net.fusion[1]
    assert isinstance(fusion_norm, GroupedLayerNorm)
    assert (fusion_norm.groups, fusion_norm.group_dim) == (2, NET_PRESETS["M"].trunk_dim)
    assert len(net.fusion) == 3 + preset.trunk_blocks
    # GroupedLayerNorm with one group equals nn.LayerNorm.
    x = torch.randn(5, 64)
    one = GroupedLayerNorm(64, 1)
    ref = nn.LayerNorm(64)
    with torch.no_grad():
        one.weight.normal_()
        one.bias.normal_()
        ref.weight.copy_(one.weight)
        ref.bias.copy_(one.bias)
    torch.testing.assert_close(one(x), ref(x))


@pytest.mark.parametrize("use_cl", [False, True])
def test_widened_l_matches_m_logits_and_value(use_cl: bool) -> None:
    """Widened L reproduces M's policy logits, value logits and value on random observations."""
    m_net = _perturbed_m(seed=11)
    l_net = _widened_l(m_net, in_channels=NUM_RASTER_CHANNELS, use_cl=use_cl)
    m_net.eval()
    l_net.eval()
    r1, r4, r16, sc, mask = _random_obs(48, NUM_RASTER_CHANNELS, seed=5)
    with torch.no_grad():
        out_m = m_net(r1, r4, r16, sc, action_mask=mask)
        out_l = l_net(r1, r4, r16, sc, action_mask=mask)
        acts = out_m.policy_logits.argmax(dim=-1)
        ev_m = m_net.evaluate_actions(r1, r4, r16, sc, acts, action_mask=mask)
        ev_l = l_net.evaluate_actions(r1, r4, r16, sc, acts, action_mask=mask)
    assert float(out_m.value.abs().max()) > 0.1  # value head is not trivially zero
    torch.testing.assert_close(out_l.policy_logits, out_m.policy_logits, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(out_l.value_logits, out_m.value_logits, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(out_l.value, out_m.value, atol=1e-5, rtol=1e-6)
    torch.testing.assert_close(ev_l.log_probs, ev_m.log_probs, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(ev_l.entropy, ev_m.entropy, atol=1e-5, rtol=0.0)

    # New units are live: one backward reaches the new trunk rows and new residual blocks.
    l_net.train()
    out = l_net(r1, r4, r16, sc, action_mask=mask)
    (
        out.policy_logits.masked_fill(~mask, 0.0).square().mean() + out.value.square().mean()
    ).backward()
    d_m = NET_PRESETS["M"].trunk_dim
    assert float(l_net.fusion[-1].fc2.weight.grad.abs().sum()) > 0.0
    assert float(l_net.policy_head[0].weight.grad[:, d_m:].abs().sum()) > 0.0


def test_widen_into_ttv_adapter_net_matches() -> None:
    """A 13-channel M widens into a 15-channel L (zero-init input adapter) with equal outputs."""
    m_net = _perturbed_m(seed=12)
    l_net = _widened_l(m_net, in_channels=NUM_RASTER_CHANNELS_WITH_TTV, use_cl=True)
    assert l_net.has_input_adapter
    m_net.eval()
    l_net.eval()
    r1, r4, r16, sc, mask = _random_obs(16, NUM_RASTER_CHANNELS_WITH_TTV, seed=6)
    with torch.no_grad():
        out_m = m_net(r1[:, :13], r4[:, :13], r16[:, :13], sc, action_mask=mask)
        out_l = l_net(r1, r4, r16, sc, action_mask=mask)
    torch.testing.assert_close(out_l.policy_logits, out_m.policy_logits, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(out_l.value, out_m.value, atol=1e-5, rtol=1e-6)


def test_widen_refuses_non_parent_pairs() -> None:
    """Only exact widening pairs are accepted."""
    s_net = build_ego_multiscale_net("S")
    m_net = build_ego_multiscale_net("M")
    l_net = build_ego_multiscale_net("L")
    with pytest.raises(ValueError, match="Cannot widen S -> L"):
        widen_state_dict(s_net.state_dict(), src_size="S", dst_net=l_net)
    with pytest.raises(ValueError, match="Cannot widen L -> M"):
        widen_state_dict(l_net.state_dict(), src_size="L", dst_net=m_net)
    # Identity "widening" copies everything.
    m2 = build_ego_multiscale_net("M")
    m2.load_state_dict(widen_state_dict(m_net.state_dict(), src_size="M", dst_net=m2))
    for key, val in m_net.state_dict().items():
        assert torch.equal(m2.state_dict()[key], val)


def test_config_allows_net_size_change_only_for_flagged_widen() -> None:
    """net_size may change on continuation only M -> L with net_warm_start_widen + recipe change."""
    ckpt_m = V3PPOConfig(net_size="M")
    want_l = V3PPOConfig(net_size="L", net_warm_start_widen=True)
    assert "net_size" not in immutable_config_diff(ckpt_m, want_l, allow_recipe_change=True)
    assert "net_size" in immutable_config_diff(ckpt_m, want_l, allow_recipe_change=False)
    no_flag = V3PPOConfig(net_size="L")
    assert "net_size" in immutable_config_diff(ckpt_m, no_flag, allow_recipe_change=True)
    from_s = V3PPOConfig(net_size="S")
    assert "net_size" in immutable_config_diff(from_s, want_l, allow_recipe_change=True)
    assert parse_recipe_overrides('{"net_warm_start_widen": true}') == {
        "net_warm_start_widen": True
    }
    assert want_l.to_dict()["net_warm_start_widen"] is True
    assert V3PPOConfig.from_dict(want_l.to_dict()) == want_l


def test_trainer_widen_warm_start_and_l_checkpoint_round_trip(tmp_path: Path) -> None:
    """Trainer grows an M LIGHT checkpoint into L, trains, and L LIGHT checkpoints round-trip."""
    tr_m = V3PPOTrainer(_tiny_cfg("M"), device="cpu")
    tr_m.train_step()
    ckpt_m = tmp_path / "m" / "light_u0000001.pt"
    tr_m.save_light_checkpoint(ckpt_m)

    with pytest.raises(ValueError, match="net_warm_start_widen=True"):
        V3PPOTrainer(_tiny_cfg("L"), device="cpu").load_checkpoint(ckpt_m, allow_recipe_change=True)
    cfg_l = _tiny_cfg("L", net_warm_start_widen=True)
    with pytest.raises(ValueError, match="net_size"):
        V3PPOTrainer(cfg_l, device="cpu").load_checkpoint(ckpt_m, allow_recipe_change=False)

    tr_l = V3PPOTrainer(cfg_l, device="cpu")
    info = tr_l.load_checkpoint(ckpt_m, allow_recipe_change=True)
    assert info["recipe_change"]["changed_fields"]["net_size"] == {"old": "M", "new": "L"}
    assert tr_l.updates_completed == 1
    assert len(tr_l.optimizer.state) == 0  # fresh optimizer

    m_model = tr_m.raw_model.eval()
    l_model = tr_l.raw_model.eval()
    r1, r4, r16, sc, mask = _random_obs(12, NUM_RASTER_CHANNELS, seed=8)
    with torch.no_grad():
        out_m = m_model(r1, r4, r16, sc, action_mask=mask)
        out_l = l_model(r1, r4, r16, sc, action_mask=mask)
    torch.testing.assert_close(out_l.policy_logits, out_m.policy_logits, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(out_l.value, out_m.value, atol=1e-5, rtol=1e-6)

    tr_l.train_step()
    assert tr_l.updates_completed == 2
    ckpt_l = tmp_path / "l" / "light_u0000002.pt"
    tr_l.save_light_checkpoint(ckpt_l)

    tr_l2 = V3PPOTrainer(cfg_l, device="cpu")
    tr_l2.load_checkpoint(ckpt_l)
    assert tr_l2.updates_completed == 2
    for key, val in tr_l.raw_model.state_dict().items():
        assert torch.equal(tr_l2.raw_model.state_dict()[key], val), key
    assert len(tr_l2.optimizer.state) > 0
    tr_l2.train_step()
    assert tr_l2.updates_completed == 3
    hist = tr_l2.cfg.recipe_change_history
    assert any("net_size" in rec["changed_fields"] for rec in hist)


def test_mixed_size_league_pool_loads_for_l_learner(tmp_path: Path) -> None:
    """An L learner trains against staged S and M members plus an L self-snapshot and resumes."""
    ckpts = []
    for size, seed in (("S", 31), ("M", 32)):
        tr = V3PPOTrainer(_tiny_cfg(size, seed=seed), device="cpu")
        path = tmp_path / f"hist_{size}" / "light_u0000000.pt"
        tr.save_light_checkpoint(path)
        ckpts.append(path)

    cfg = replace(
        _tiny_cfg("L"),
        num_envs=4,
        learner_slots=None,
        league_learner_slots=3,
        league_historical_slots=2,
        league_scripted_slots=1,
        league_scripted_opponents=("coiler",),
        league_self_snapshot_every_updates=1,
        league_max_pool_size=4,
        minibatch_size=12,
    )
    tr_l = V3PPOTrainer(cfg, device="cpu", historical_pool=ckpts)
    assert tr_l.league is not None
    assert [m.net_size for m in tr_l.league.pool] == ["S", "M"]
    tr_l.train_step()
    assert [m.net_size for m in tr_l.league.pool] == ["S", "M", "L"]
    light = tmp_path / "mixed_light_u0000001.pt"
    tr_l.save_light_checkpoint(light)

    tr_res = V3PPOTrainer(cfg, device="cpu", historical_pool=ckpts)
    tr_res.load_checkpoint(light)
    assert tr_res.league is not None
    assert [m.net_size for m in tr_res.league.pool] == ["S", "M", "L"]
    tr_res.train_step()
    assert tr_res.updates_completed == 2

    # Memory model sizes the historical forward chunk by the largest pool net.
    est_sm = estimate_training_memory(
        replace(cfg, league_self_snapshot_every_updates=0), historical_pool_net_sizes=["S", "M"]
    )
    est_l = estimate_training_memory(cfg, historical_pool_net_sizes=["S", "M"])
    assert est_l["league_fwd_temp_bytes"] > est_sm["league_fwd_temp_bytes"]
