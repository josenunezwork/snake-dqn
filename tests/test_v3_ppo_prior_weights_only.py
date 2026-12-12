"""Tests for ``--prior-weights-only`` (warm start from prior weights with a fresh optimizer)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from research.game_v3.config import GameV3Config
from research.v3_ppo.config import V3PPOConfig, weights_only_prior_marker
from research.v3_ppo.job import recipe_log_suffix
from research.v3_ppo.prepare_options import PreparePacketOptions
from research.v3_ppo.prepare_packet import _stage_weights_only_prior
from research.v3_ppo.prepare_prior import WEIGHTS_ONLY_PRIOR_NAME, _resolve_prior_spec
from research.v3_ppo.resume import validate_staged_ledger_resume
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
        deterministic=True,
        seed=616,
        eval_every_minutes=0.0,
        eval_every_updates=0,
    )
    base.update(kw)
    return V3PPOConfig(**base)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[V3PPOTrainer, Path]:
    """An M trainer after one PPO update (so Adam has moments) and its LIGHT prior dir."""
    tr = V3PPOTrainer(_cfg(), device="cpu")
    tr.train_step()
    prior = tmp_path_factory.mktemp("wo") / "prior"
    tr.save_light_checkpoint(prior / "checkpoints" / "light_u0000001.pt")
    return tr, prior


def _opts(prior: Path, tmp: Path, **kw: object) -> PreparePacketOptions:
    base: dict[str, object] = dict(
        packet_dir=tmp / "pkt",
        mode="train",
        prior_output_dir=prior,
        prior_kind="checkpoint",
        allow_recipe_change=True,
        prior_weights_only=True,
    )
    base.update(kw)
    return PreparePacketOptions(**base)  # type: ignore[arg-type]


def test_default_prior_spec_is_unchanged(trained: tuple, tmp_path: Path) -> None:
    _, prior = trained
    spec = _resolve_prior_spec(_opts(prior, tmp_path, prior_weights_only=False))
    assert spec.weights_only_bytes is None and spec.weights_only_source is None
    assert Path(spec.chosen_checkpoint["path"]).name == "light_u0000001.pt"
    assert spec.chosen_checkpoint["updates_completed"] == 1


def test_weights_only_prior_is_small_and_staged(trained: tuple, tmp_path: Path) -> None:
    """The staged prior drops Adam moments: an M net stores ~1/3 of the LIGHT bytes."""
    _, prior = trained
    src = prior / "checkpoints" / "light_u0000001.pt"
    spec = _resolve_prior_spec(_opts(prior, tmp_path))
    assert spec.weights_only_bytes is not None
    n_wo, n_src = len(spec.weights_only_bytes), src.stat().st_size
    assert n_wo < 0.4 * n_src, (n_wo, n_src)
    assert spec.chosen_checkpoint["size_bytes"] == n_wo
    assert spec.chosen_checkpoint["updates_completed"] == 0
    mark = weights_only_prior_marker(spec.staged_base_cfg)
    src_sha = (prior / "checkpoints" / "light_u0000001.pt.sha256").read_text().split()[0]
    assert mark == {"kind": "weights_only", "sha256": src_sha, "updates_completed": 1}

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    ledger: dict = {"verified_units": []}
    staged: list = []
    _stage_weights_only_prior(spec, inputs, staged, ledger)
    entry = ledger["resume_checkpoint"]
    assert entry["relpath"] == WEIGHTS_ONLY_PRIOR_NAME and entry["checkpoint_kind"] == "light"
    assert entry["prior_weights_only"] == {
        "source_relpath": "light_u0000001.pt",
        "source_sha256": src_sha,
        "source_updates_completed": 1,
    }
    (inputs / "ledger.json").write_text(json.dumps({"resume_checkpoint": entry}))
    meta = validate_staged_ledger_resume(input_dir=inputs, ledger_path=inputs / "ledger.json")
    assert meta is not None and meta["updates_completed"] == 0


def test_warm_start_has_prior_weights_and_fresh_optimizer(trained: tuple, tmp_path: Path) -> None:
    src_tr, prior = trained
    spec = _resolve_prior_spec(_opts(prior, tmp_path))
    staged = tmp_path / WEIGHTS_ONLY_PRIOR_NAME
    staged.write_bytes(spec.weights_only_bytes)
    assert len(src_tr.optimizer.state) > 0

    tr = V3PPOTrainer(_cfg(lr=1.0e-4, entropy_coef=0.003), device="cpu")
    info = tr.load_checkpoint(staged, verify_markers=False, allow_recipe_change=True)
    want = src_tr.raw_model.state_dict()
    got = tr.raw_model.state_dict()
    assert want.keys() == got.keys() and all(torch.equal(want[k], got[k]) for k in want)
    assert len(tr.optimizer.state) == 0
    assert all(g["lr"] == 1.0e-4 for g in tr.optimizer.param_groups)
    assert tr.updates_completed == 0 and tr.agent_steps_collected == 0
    assert info["recipe_change"]["update"] == 0
    hist = tr.cfg.recipe_change_history
    assert hist[-2]["prior"]["updates_completed"] == 1 and hist[-2]["changed_fields"] == {}
    assert set(hist[-1]["changed_fields"]) == {"entropy_coef", "lr"}
    sha = hist[-2]["prior"]["sha256"]
    assert recipe_log_suffix(tr.cfg, 0).endswith(f" prior=weights_only sha={sha} from_update=1")
    assert "prior=" not in recipe_log_suffix(tr.cfg, 5)
    assert "prior=" not in recipe_log_suffix(src_tr.cfg, 0)

    tr.train_step()
    assert tr.updates_completed == 1 and len(tr.optimizer.state) > 0
    # Round trip: the marker survives a LIGHT save/load (later sessions resume normally).
    nxt = tmp_path / "next" / "checkpoints" / "light_u0000001.pt"
    tr.save_light_checkpoint(nxt)
    again = V3PPOTrainer(_cfg(lr=1.0e-4, entropy_coef=0.003), device="cpu")
    again.load_checkpoint(nxt)
    assert weights_only_prior_marker(again.cfg) == hist[-2]["prior"]
    assert again.updates_completed == 1 and len(again.optimizer.state) > 0

    # Resume chaining: the flag is refused on a prior that descends from a weights-only start.
    with pytest.raises(ValueError, match="resume chaining"):
        _resolve_prior_spec(_opts(tmp_path / "next", tmp_path))
    plain = _resolve_prior_spec(_opts(tmp_path / "next", tmp_path, prior_weights_only=False))
    assert plain.weights_only_bytes is None and plain.chosen_checkpoint["updates_completed"] == 1


def test_weights_only_refusals(trained: tuple, tmp_path: Path) -> None:
    src_tr, prior = trained
    with pytest.raises(ValueError, match="requires --allow-recipe-change"):
        _resolve_prior_spec(_opts(prior, tmp_path, allow_recipe_change=False))
    with pytest.raises(ValueError, match="requires --prior-output-dir"):
        _resolve_prior_spec(_opts(prior, tmp_path, prior_output_dir=None))
    with pytest.raises(ValueError, match="only supported in --mode canary/train"):
        _resolve_prior_spec(_opts(prior, tmp_path, mode="eval", prior_kind="auto"))
    # Canary stages the same derived prior without a recipe change.
    canary = _resolve_prior_spec(_opts(prior, tmp_path, mode="canary", allow_recipe_change=False))
    assert canary.weights_only_bytes is not None

    full_prior = tmp_path / "full"
    src_tr.save_full_checkpoint(full_prior / "checkpoints", tag="u0000001")
    plain = _resolve_prior_spec(_opts(full_prior, tmp_path, prior_weights_only=False))
    assert plain.chosen_checkpoint["kind"] == "full"
    with pytest.raises(ValueError, match="needs a LIGHT prior"):
        _resolve_prior_spec(_opts(full_prior, tmp_path))
