"""Tests for ``--historical-pool-trunk-bf16`` (bf16 trunk staging of the historical pool)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from research.game_v3.config import GameV3Config
from research.game_v3.obs import allocate_obs_batch, build_obs
from research.game_v3.sim import GameV3Sim
from research.v3_ppo import arena_eval_policies
from research.v3_ppo.config import V3PPOConfig, obs_layout_from_ppo_config
from research.v3_ppo.league import load_historical_pool_members
from research.v3_ppo.net import EgoMultiScaleNet
from research.v3_ppo.prepare_eval import _resolve_historical_pool_spec
from research.v3_ppo.prepare_options import PreparePacketOptions
from research.v3_ppo.trainer import V3PPOTrainer

_GAME = GameV3Config(arena_radius=90.0, num_snakes=6)


def _cfg(**kw: object) -> V3PPOConfig:
    base: dict[str, object] = dict(
        game_config=_GAME,
        num_envs=1,
        net_size="M",
        rollout_len=4,
        ppo_epochs=1,
        minibatch_size=6,
        amp=True,
        deterministic=True,
        seed=515,
        eval_every_minutes=0.0,
        eval_every_updates=0,
        league_learner_slots=3,
        league_historical_slots=3,
    )
    base.update(kw)
    return V3PPOConfig(**base)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def m_ckpt(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tr = V3PPOTrainer(_cfg(league_learner_slots=None, league_historical_slots=0), device="cpu")
    path = tmp_path_factory.mktemp("pool") / "m" / "light_u0000000.pt"
    tr.save_light_checkpoint(path)
    return path


def _spec(tmp: Path, ckpt: Path, **kw: object) -> dict:
    opts = PreparePacketOptions(
        packet_dir=tmp / "pkt", historical_pool=(ckpt,), **kw  # type: ignore[arg-type]
    )
    spec = _resolve_historical_pool_spec(opts)
    assert spec is not None
    return spec


def test_pool_bundle_bf16_is_opt_in_and_about_half(tmp_path: Path, m_ckpt: Path) -> None:
    """Default spec has no trace of the option; the bf16 pool bundle of an M net is ~half."""
    s32 = _spec(tmp_path, m_ckpt)
    s16 = _spec(tmp_path, m_ckpt, historical_pool_trunk_bf16=True)
    assert "trunk_bf16" not in s32 and s16["trunk_bf16"] is True
    n32, n16 = len(s32["bundle_bytes"]), len(s16["bundle_bytes"])
    assert n16 < 0.6 * n32, (n16, n32)
    # Same checkpoint and sha; only the staged tensors differ.
    assert s16["records"] == s32["records"]


def test_pool_bf16_refused_without_amp_or_pool(tmp_path: Path, m_ckpt: Path) -> None:
    with pytest.raises(ValueError, match="needs amp on"):
        _spec(tmp_path, m_ckpt, historical_pool_trunk_bf16=True, amp=False)
    with pytest.raises(ValueError, match="requires --historical-pool"):
        _resolve_historical_pool_spec(
            PreparePacketOptions(packet_dir=tmp_path / "p", historical_pool_trunk_bf16=True)
        )


def test_bf16_pool_acts_like_fp32_pool_under_bf16_autocast(
    tmp_path: Path, m_ckpt: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trainer's pool loader: CPU (no autocast) refuses the bf16 pool; under bf16 autocast
    its members give the float32 members' logits and actions bit for bit."""
    cfg = _cfg()
    layout = obs_layout_from_ppo_config(cfg)
    paths = {}
    for name, kw in (("f32", {}), ("b16", {"historical_pool_trunk_bf16": True})):
        spec = _spec(tmp_path / name, m_ckpt, **kw)
        paths[name] = tmp_path / f"{name}.bundle.pt"
        paths[name].write_bytes(spec["bundle_bytes"])

    def load(name: str) -> EgoMultiScaleNet:
        (member,) = load_historical_pool_members(
            cfg=cfg, obs_layout=layout, device=torch.device("cpu"), bundle_path=paths[name]
        )
        member.model.eval()
        return member.model

    with pytest.raises(ValueError, match="trunk_bf16"):
        load("b16")

    net32 = load("f32")
    monkeypatch.setattr(arena_eval_policies, "_require_bf16_autocast_exact", lambda *a: None)
    net16 = load("b16")
    # The loader copies the bf16 trunk into float32 parameters: rounded values, same dtype.
    # Weights-only bundles carry no value head (not used for actions), so skip it.
    sd32, sd16 = net32.state_dict(), net16.state_dict()
    keys = [k for k in sd32 if not k.startswith("value_head.")]
    rounded = [k for k in keys if not torch.equal(sd32[k], sd16[k])]
    assert rounded and all(
        torch.equal(sd16[k], sd32[k].to(torch.bfloat16).float()) for k in rounded
    )

    sim = GameV3Sim(_GAME, num_envs=2, device="cpu", seeds=[3, 4])
    obs = allocate_obs_batch(sim, obs_config=layout.obs_config)
    build_obs(sim, out=obs)
    args = [t.flatten(0, 1) for t in (obs.raster_s1, obs.raster_s4, obs.raster_s16, obs.scalars)]
    am = obs.action_mask.flatten(0, 1)

    def logits(net: EgoMultiScaleNet) -> torch.Tensor:
        with torch.no_grad():
            return net(*args, action_mask=am).policy_logits

    assert not torch.equal(logits(net32), logits(net16))  # rounding is visible in float32
    monkeypatch.setattr(
        EgoMultiScaleNet,
        "_autocast_ctx",
        lambda self, dev: torch.autocast("cpu", dtype=torch.bfloat16),
    )
    l32, l16 = logits(net32), logits(net16)
    assert torch.equal(l32, l16)
    assert torch.equal(l32.argmax(dim=-1), l16.argmax(dim=-1))
