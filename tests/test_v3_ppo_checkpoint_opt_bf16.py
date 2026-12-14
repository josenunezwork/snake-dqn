"""Tests for ``checkpoint_optimizer_bf16`` (opt-in bf16 AdamW moments in LIGHT checkpoints)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from research.game_v3.config import GameV3Config
from research.v3_ppo.config import (
    ConfigTypeError,
    V3PPOConfig,
    estimate_light_checkpoint_bytes,
    extract_eval_policy_config_dict,
    extract_recipe_dict,
    get_net_preset,
    parse_recipe_overrides,
    recipe_overrides_from_default,
)
from research.v3_ppo.job import resolve_effective_train_config
from research.v3_ppo.ppo import build_arg_parser as ppo_arg_parser
from research.v3_ppo.prepare import prepare_v3_ppo_packet
from research.v3_ppo.trainer import V3PPOTrainer

_GAME = GameV3Config(arena_radius=90.0, num_snakes=6)


def _cfg(**kw: object) -> V3PPOConfig:
    base: dict[str, object] = dict(
        game_config=_GAME,
        num_envs=1,
        net_size="S",
        rollout_len=4,
        ppo_epochs=1,
        minibatch_size=6,
        amp=False,
        use_channels_last=False,
        deterministic=True,
        seed=717,
        eval_every_minutes=0.0,
        eval_every_updates=0,
    )
    base.update(kw)
    return V3PPOConfig(**base)  # type: ignore[arg-type]


def test_default_off_config_and_checkpoint_identical_to_before(tmp_path: Path) -> None:
    """Default False leaves serialized config/recipe dicts, size budget, and fp32 moments intact."""
    default_cfg = V3PPOConfig()
    assert default_cfg.checkpoint_optimizer_bf16 is False
    assert "checkpoint_optimizer_bf16" not in default_cfg.to_dict()
    assert "checkpoint_optimizer_bf16" not in extract_recipe_dict(default_cfg)
    assert "checkpoint_optimizer_bf16" not in extract_eval_policy_config_dict(default_cfg)
    assert recipe_overrides_from_default(default_cfg) == {}
    assert (
        estimate_light_checkpoint_bytes(V3PPOConfig(net_size="M"))
        == get_net_preset("M").est_light_checkpoint_bytes
    )

    on_cfg = V3PPOConfig(net_size="M", checkpoint_optimizer_bf16=True)
    assert on_cfg.to_dict()["checkpoint_optimizer_bf16"] is True
    assert extract_recipe_dict(on_cfg)["checkpoint_optimizer_bf16"] is True
    assert "checkpoint_optimizer_bf16" not in extract_eval_policy_config_dict(on_cfg)
    assert recipe_overrides_from_default(on_cfg) == {"checkpoint_optimizer_bf16": True}
    m_preset = get_net_preset("M")
    assert (
        estimate_light_checkpoint_bytes(on_cfg)
        == m_preset.est_light_checkpoint_bytes - m_preset.exact_param_count * 4
    )

    parsed = parse_recipe_overrides('{"checkpoint_optimizer_bf16": true}')
    assert parsed == {"checkpoint_optimizer_bf16": True}
    eff = resolve_effective_train_config(
        ppo_arg_parser().parse_args(
            [
                "--output-dir",
                str(tmp_path / "out"),
                "--recipe-json",
                '{"checkpoint_optimizer_bf16": true}',
            ]
        ),
        environ={},
    )
    assert eff.cfg.checkpoint_optimizer_bf16 is True
    assert eff.recipe_overrides == {"checkpoint_optimizer_bf16": True}
    for bad in (1, "true", None):
        with pytest.raises(ConfigTypeError):
            V3PPOConfig(checkpoint_optimizer_bf16=bad)  # type: ignore[arg-type]

    tr = V3PPOTrainer(_cfg(), device="cpu")
    tr.train_step()
    ckpt = tr.light_checkpoint_dict()
    assert "checkpoint_optimizer_bf16" not in ckpt["config"]
    live_sd = tr.optimizer.state_dict()
    assert set(ckpt["optimizer_state_dict"]["state"]) == set(live_sd["state"])
    for pid, st in ckpt["optimizer_state_dict"]["state"].items():
        live_st = live_sd["state"][pid]
        assert st["exp_avg"].dtype == torch.float32
        assert st["exp_avg_sq"].dtype == torch.float32
        assert torch.equal(st["exp_avg"], live_st["exp_avg"].cpu())
        assert torch.equal(st["exp_avg_sq"], live_st["exp_avg_sq"].cpu())
        assert st["step"] == live_st["step"]


def test_bf16_optimizer_round_trip_save_and_load_within_bf16_tolerance(tmp_path: Path) -> None:
    """Saved LIGHT stores bf16 moments + fp32 params + unchanged step; load upcasts to fp32."""
    cfg = _cfg(checkpoint_optimizer_bf16=True)
    tr = V3PPOTrainer(cfg, device="cpu")
    tr.train_step()

    orig_params = {k: v.detach().cpu().clone() for k, v in tr.raw_model.state_dict().items()}
    orig_opt_raw = tr.optimizer.state_dict()
    orig_opt = {
        "param_groups": orig_opt_raw["param_groups"],
        "state": {
            pid: {
                k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
                for k, v in st.items()
            }
            for pid, st in orig_opt_raw["state"].items()
        },
    }
    ckpt_path = tmp_path / "checkpoints" / "light_u0000001.pt"
    tr.save_light_checkpoint(ckpt_path)

    # Saving must never mutate or cast live optimizer moments in place.
    assert len(tr.optimizer.state) > 0
    for live_st in tr.optimizer.state.values():
        assert live_st["exp_avg"].dtype == torch.float32
        assert live_st["exp_avg_sq"].dtype == torch.float32
    post_save_opt = tr.optimizer.state_dict()
    assert set(post_save_opt["state"]) == set(orig_opt["state"])
    for pid, live_st in post_save_opt["state"].items():
        orig_st = orig_opt["state"][pid]
        for mk in ("exp_avg", "exp_avg_sq"):
            assert live_st[mk].dtype == torch.float32
            assert torch.equal(live_st[mk].cpu(), orig_st[mk])

    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert all(v.dtype == torch.float32 for v in raw_ckpt["model_state_dict"].values())
    saved_state = raw_ckpt["optimizer_state_dict"]["state"]
    assert len(saved_state) > 0
    for pid, st in saved_state.items():
        orig_st = orig_opt["state"][pid]
        assert st["exp_avg"].dtype == torch.bfloat16
        assert st["exp_avg_sq"].dtype == torch.bfloat16
        assert type(st["step"]) is type(orig_st["step"])
        if isinstance(st["step"], torch.Tensor):
            assert st["step"].dtype == orig_st["step"].dtype
            assert torch.equal(st["step"], orig_st["step"].cpu())
        else:
            assert st["step"] == orig_st["step"]

    loaded = V3PPOTrainer(cfg, device="cpu")
    loaded.load_checkpoint(ckpt_path)
    for k, v in loaded.raw_model.state_dict().items():
        assert v.dtype == torch.float32 and torch.equal(v.cpu(), orig_params[k])

    loaded_opt = loaded.optimizer.state_dict()
    for pid, st in loaded_opt["state"].items():
        orig_st = orig_opt["state"][pid]
        for mk in ("exp_avg", "exp_avg_sq"):
            got = st[mk].cpu()
            want = orig_st[mk].cpu()
            assert got.dtype == torch.float32
            assert torch.equal(got, want.to(torch.bfloat16).to(torch.float32))
            assert torch.allclose(got, want, rtol=1e-2, atol=1e-6)
        if isinstance(st["step"], torch.Tensor):
            assert float(st["step"].item()) == float(orig_st["step"].item())
        else:
            assert st["step"] == orig_st["step"]

    metrics = loaded.train_step()
    assert loaded.updates_completed == 2 and metrics["policy_loss"] == metrics["policy_loss"]


def test_resume_from_fp32_into_bf16_mode_and_back(tmp_path: Path) -> None:
    """Loading works for fp32 and bf16 checkpoints across recipe toggles (--allow-recipe-change)."""
    cfg_fp32 = _cfg(checkpoint_optimizer_bf16=False)
    cfg_bf16 = _cfg(checkpoint_optimizer_bf16=True)

    tr_fp32 = V3PPOTrainer(cfg_fp32, device="cpu")
    tr_fp32.train_step()
    p_fp32 = tmp_path / "fp32" / "checkpoints" / "light_u0000001.pt"
    tr_fp32.save_light_checkpoint(p_fp32)

    # Without --allow-recipe-change, toggling checkpoint_optimizer_bf16 is refused.
    tr_refuse = V3PPOTrainer(cfg_bf16, device="cpu")
    with pytest.raises(ValueError, match="checkpoint_optimizer_bf16"):
        tr_refuse.load_checkpoint(p_fp32, allow_recipe_change=False)

    # Resume fp32 -> bf16 with allow_recipe_change=True, step, and save bf16 LIGHT.
    tr_to_bf16 = V3PPOTrainer(cfg_bf16, device="cpu")
    info_1 = tr_to_bf16.load_checkpoint(p_fp32, allow_recipe_change=True)
    assert info_1["recipe_change"]["changed_fields"] == {
        "checkpoint_optimizer_bf16": {"old": False, "new": True}
    }
    assert all(
        st["exp_avg"].dtype == torch.float32 and st["exp_avg_sq"].dtype == torch.float32
        for st in tr_to_bf16.optimizer.state.values()
    )
    tr_to_bf16.train_step()
    p_bf16 = tmp_path / "bf16" / "checkpoints" / "light_u0000002.pt"
    tr_to_bf16.save_light_checkpoint(p_bf16)
    raw_bf16 = torch.load(p_bf16, map_location="cpu", weights_only=False)
    assert all(
        st["exp_avg"].dtype == torch.bfloat16 and st["exp_avg_sq"].dtype == torch.bfloat16
        for st in raw_bf16["optimizer_state_dict"]["state"].values()
    )

    # Resume bf16 -> fp32 with allow_recipe_change=True, verify fp32 upcast, step, and save fp32.
    tr_back_fp32 = V3PPOTrainer(cfg_fp32, device="cpu")
    info_2 = tr_back_fp32.load_checkpoint(p_bf16, allow_recipe_change=True)
    assert info_2["recipe_change"]["changed_fields"] == {
        "checkpoint_optimizer_bf16": {"old": True, "new": False}
    }
    assert len(tr_back_fp32.cfg.recipe_change_history) == 2
    assert all(
        st["exp_avg"].dtype == torch.float32 and st["exp_avg_sq"].dtype == torch.float32
        for st in tr_back_fp32.optimizer.state.values()
    )
    tr_back_fp32.train_step()
    p_fp32_again = tmp_path / "fp32_again" / "checkpoints" / "light_u0000003.pt"
    tr_back_fp32.save_light_checkpoint(p_fp32_again)
    raw_fp32_again = torch.load(p_fp32_again, map_location="cpu", weights_only=False)
    assert all(
        st["exp_avg"].dtype == torch.float32 and st["exp_avg_sq"].dtype == torch.float32
        for st in raw_fp32_again["optimizer_state_dict"]["state"].values()
    )


def test_m_net_checkpoint_size_shrinks_and_fits_canary_upload_cap(tmp_path: Path) -> None:
    """M LIGHT moments halve (~59 MB -> ~39.5 MB; ~60 MB -> ~30 MB vs self-snap/pool budget)
    and prepare's 3-file 150 s canary upload cap uses actual file size so M + pool is accepted."""
    cfg_m_fp32 = _cfg(
        net_size="M",
        amp=True,
        league_learner_slots=3,
        league_historical_slots=3,
        league_self_snapshot_every_updates=1,
        checkpoint_optimizer_bf16=False,
    )
    tr_m = V3PPOTrainer(cfg_m_fp32, device="cpu")
    tr_m.train_step()

    prior_fp32 = tmp_path / "prior_fp32"
    ckpt_fp32 = prior_fp32 / "checkpoints" / "light_u0000001.pt"
    tr_m.save_light_checkpoint(ckpt_fp32)

    tr_m.cfg = replace(tr_m.cfg, checkpoint_optimizer_bf16=True)
    prior_bf16 = tmp_path / "prior_bf16"
    ckpt_bf16 = prior_bf16 / "checkpoints" / "light_u0000001.pt"
    tr_m.save_light_checkpoint(ckpt_bf16)

    size_fp32 = ckpt_fp32.stat().st_size
    size_bf16 = ckpt_bf16.stat().st_size
    param_count = get_net_preset("M").exact_param_count
    # Optimizer moments halve (~39.4 MB -> ~19.7 MB), cutting ~19.7 MB off the LIGHT file.
    assert (size_fp32 - size_bf16) == pytest.approx(param_count * 4, rel=0.02)
    assert size_bf16 < 0.72 * size_fp32

    # 3-file 150 s canary upload cap (historical_pool.bundle.pt + light_u0000001.pt + ledger):
    # fp32-optimizer M LIGHT (~69 MB with 1 self-snapshot) + 1 M historical pool (~17 MB) exceeds
    # 150 s (~66.6 MB ceiling), whereas bf16-optimizer M LIGHT (~49 MB, or ~39.5 MB without snap)
    # uses its actual smaller file size and fits with --historical-pool-trunk-bf16!
    common = dict(
        commit="HEAD",
        mode="canary",
        gpu="L4",
        historical_pool=[ckpt_fp32],
        historical_pool_trunk_bf16=True,
        allow_unmerged_commit=True,
    )
    with pytest.raises(ValueError, match="exceeding the 150.0 s Colab CLI transfer cap"):
        prepare_v3_ppo_packet(tmp_path / "pkt_fp32", prior_output_dir=prior_fp32, **common)

    summary = prepare_v3_ppo_packet(tmp_path / "pkt_bf16", prior_output_dir=prior_bf16, **common)
    pool_up = summary["historical_pool_upload"]
    assert pool_up["staged_inputs_file_count"] == 3
    assert pool_up["estimated_upload_seconds"] <= 150.0
    ledger = json.loads((tmp_path / "pkt_bf16" / "verified-ledger.json").read_text())
    assert ledger["resume_checkpoint"]["size_bytes"] == size_bf16
