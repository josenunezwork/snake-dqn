"""Tests for the zero-sum reward term and the recipe world-size keys (dense worlds)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from research.game_v3.config import GameV3Config
from research.game_v3.sim import StepInfo
from research.v3_ppo.config import (
    ConfigTypeError,
    V3PPOConfig,
    assert_resume_config_compatible,
    build_recipe_change_record,
    extract_recipe_dict,
    parse_recipe_overrides,
)
from research.v3_ppo.eval import compute_step_reward
from research.v3_ppo.ppo import build_arg_parser as ppo_arg_parser
from research.v3_ppo.ppo import resolve_effective_train_config
from research.v3_ppo.trainer import V3PPOTrainer

_GAME = GameV3Config(arena_radius=90.0, num_snakes=6)


def _cfg(**kw: object) -> V3PPOConfig:
    base: dict[str, object] = dict(
        game_config=_GAME,
        num_envs=2,
        learner_slots=None,
        net_size="S",
        rollout_len=4,
        ppo_epochs=1,
        minibatch_size=8,
        amp=False,
        use_channels_last=True,
        deterministic=True,
        seed=4242,
        eval_every_minutes=0.0,
        eval_every_updates=0,
    )
    base.update(kw)
    return V3PPOConfig(**base)  # type: ignore[arg-type]


def _info(
    length: list[list[int]],
    prev_length: list[list[int]],
    died: list[list[bool]],
    kills: list[list[int]],
) -> StepInfo:
    ln = torch.tensor(length, dtype=torch.int32)
    d = torch.tensor(died)
    z = torch.zeros_like(d)
    return StepInfo(
        alive=~d,
        life_start=z,
        died=d,
        truncated=z,
        in_respawn_delay=z,
        length=ln,
        prev_length=torch.tensor(prev_length, dtype=torch.int32),
        mass_eaten=torch.zeros_like(ln),
        killer_id=torch.full_like(ln, -1),
        kill_credit=torch.tensor(kills, dtype=torch.int32),
        life_age=torch.zeros_like(ln),
    )


def _hand_info() -> tuple[StepInfo, torch.Tensor]:
    info = _info(
        length=[[12, 30, 10, 0, 15], [40, 10, 0, 0, 0]],
        prev_length=[[10, 25, 14, 0, 15], [38, 10, 0, 0, 0]],
        died=[[False, False, True, False, False], [False, False, False, False, False]],
        kills=[[0, 1, 0, 0, 0], [0, 0, 0, 0, 0]],
    )
    # World 0: seat 3 did not act (respawn delay). World 1: only seats 0 and 1 acted.
    acted = torch.tensor(
        [[True, True, True, False, True], [True, True, False, False, False]], dtype=torch.bool
    )
    return info, acted


# ----------------------------------------------------------------------------- default path


def test_default_path_identical_config_rewards_and_training() -> None:
    """New fields at defaults (or set to their default values) change nothing, bit for bit."""
    base = _cfg()
    assert base.reward_zero_sum_coef == 0.0
    assert "reward_zero_sum_coef" not in base.to_dict()
    assert base.to_dict() == _cfg(reward_zero_sum_coef=0.0).to_dict()
    assert "reward_zero_sum_coef" not in extract_recipe_dict(base)
    assert "game_arena_radius" not in extract_recipe_dict(V3PPOConfig())
    assert "game_num_snakes" not in extract_recipe_dict(V3PPOConfig())

    info, acted = _hand_info()
    r_def = compute_step_reward(info, acted, base)
    assert torch.equal(compute_step_reward(info, acted, _cfg(reward_zero_sum_coef=0.0)), r_def)

    args = ppo_arg_parser().parse_args(
        [
            "--output-dir",
            "/tmp/o",
            "--recipe-json",
            json.dumps(
                {"reward_zero_sum_coef": 0.0, "game_arena_radius": 90.0, "game_num_snakes": 6}
            ),
        ]
    )
    resolved = resolve_effective_train_config(args, environ={}, base_cfg=base).cfg
    assert resolved == base and resolved.to_dict() == base.to_dict()

    runs = []
    for cfg in (base, resolved):
        tr = V3PPOTrainer(cfg, device="cpu")
        steps = []
        for _ in range(2):
            tr.train_step()
            steps.append((tr.buffer.rewards.clone(), tr.buffer.actions.clone()))
        runs.append((steps, [p.detach().clone() for p in tr.raw_model.parameters()]))
    (steps_a, params_a), (steps_b, params_b) = runs
    assert any(bool(r.abs().sum() > 0) for r, _ in steps_a)
    for (rew_a, act_a), (rew_b, act_b) in zip(steps_a, steps_b):
        assert torch.equal(rew_a, rew_b)
        assert torch.equal(act_a, act_b)
    for p_a, p_b in zip(params_a, params_b):
        assert torch.equal(p_a, p_b)


# ----------------------------------------------------------------------------- zero-sum


def test_zero_sum_term_matches_definition_and_sums_to_zero() -> None:
    """``r_i - c * mean_{j != i, acted} r_j``; with c=1 each world's acting seats sum to 0."""
    info, acted = _hand_info()
    base_cfg = _cfg(reward_kill_coef=1.0, reward_death_penalty=0.0)
    r = compute_step_reward(info, acted, base_cfg).to(torch.float64)
    for coef in (0.5, 1.0):
        r_zs = compute_step_reward(info, acted, replace(base_cfg, reward_zero_sum_coef=coef))
        for e in range(2):
            idx = [i for i in range(5) if bool(acted[e, i])]
            for i in range(5):
                if i not in idx:
                    assert float(r_zs[e, i]) == 0.0
                    continue
                others = [float(r[e, j]) for j in idx if j != i]
                want = float(r[e, i]) - coef * (sum(others) / len(others))
                assert float(r_zs[e, i]) == pytest.approx(want, abs=1e-6)
        if coef == 1.0:
            sums = (r_zs * acted.to(torch.float32)).sum(dim=1)
            assert torch.allclose(sums, torch.zeros_like(sums), atol=1e-6)
    # The kill reward of seat 1 is paid in part by the other seats of its world.
    r1 = compute_step_reward(info, acted, replace(base_cfg, reward_zero_sum_coef=1.0))
    assert float(r1[0, 0]) < float(r[0, 0])

    # A seat with no other acting seat in its world keeps its reward.
    lone = torch.tensor([[True, False, False, False, False], [False, False, False, False, False]])
    r_lone = compute_step_reward(info, lone, replace(base_cfg, reward_zero_sum_coef=1.0))
    assert torch.equal(r_lone, compute_step_reward(info, lone, base_cfg))

    with pytest.raises(ValueError, match="reward_zero_sum_coef must be >= 0"):
        _cfg(reward_zero_sum_coef=-0.1)
    with pytest.raises(ValueError, match="reward_zero_sum_coef must be finite"):
        _cfg(reward_zero_sum_coef=float("inf"))


def test_zero_sum_league_training_with_frozen_historical_seats(tmp_path: Path) -> None:
    """Learner seats vs frozen historical seats, zero-sum on, death penalty 0, kills paid."""
    hist = V3PPOTrainer(_cfg(seed=11), device="cpu")
    hist.train_step()
    hist_p = tmp_path / "hist" / "light_u0000001.pt"
    hist.save_light_checkpoint(hist_p)

    cfg = _cfg(
        num_envs=2,
        league_learner_slots=3,
        league_historical_slots=3,
        minibatch_size=6,
        reward_zero_sum_coef=1.0,
        reward_death_penalty=0.0,
        reward_kill_coef=1.0,
    )
    tr = V3PPOTrainer(cfg, device="cpu", historical_pool=[hist_p])
    tr.train_step()
    tr.train_step()
    assert tr.updates_completed == 2
    assert torch.isfinite(tr.buffer.rewards).all()


# ----------------------------------------------------------------------------- world size


def test_game_recipe_keys_parse_route_validate_and_record() -> None:
    """Recipe keys reach ``game_config``; bad values and CLI conflicts are refused."""
    parsed = parse_recipe_overrides('{"game_arena_radius": 300, "game_num_snakes": 48}')
    assert parsed == {"game_arena_radius": 300, "game_num_snakes": 48}
    parser = ppo_arg_parser()
    eff = resolve_effective_train_config(
        parser.parse_args(["--output-dir", "/tmp/o", "--recipe-json", json.dumps(parsed)]),
        environ={},
    )
    gc = eff.cfg.game_config
    assert gc.arena_radius == 300.0 and isinstance(gc.arena_radius, float)
    assert gc.num_snakes == 48 and eff.cfg.num_snakes == 48
    assert eff.cfg.game_arena_radius == 300.0 and eff.cfg.game_num_snakes == 48
    # World size is reported through game_config, not the recipe dicts (keeps old bundle hashes).
    assert "game_arena_radius" not in eff.recipe_overrides
    assert "game_num_snakes" not in extract_recipe_dict(eff.cfg)
    # Everything else in game_config keeps its default.
    assert replace(gc, arena_radius=600.0, num_snakes=24) == GameV3Config()

    for bad in (
        {"game_arena_radius": True},
        {"game_arena_radius": "300"},
        {"game_num_snakes": 48.0},
        {"game_num_snakes": False},
    ):
        with pytest.raises(ConfigTypeError):
            parse_recipe_overrides(bad)
    for bad in (
        {"game_arena_radius": 0},
        {"game_arena_radius": 2500.0},
        {"game_arena_radius": float("nan")},
        {"game_num_snakes": 5},
        {"game_num_snakes": 65},
    ):
        with pytest.raises(ValueError):
            parse_recipe_overrides(bad)

    # Slot counts must fit the overridden snake count.
    with pytest.raises(ValueError, match="league_historical_slots"):
        resolve_effective_train_config(
            parser.parse_args(
                [
                    "--output-dir",
                    "/tmp/o",
                    "--recipe-json",
                    json.dumps(
                        {
                            "game_num_snakes": 12,
                            "league_learner_slots": 12,
                            "league_historical_slots": 12,
                        }
                    ),
                ]
            ),
            environ={},
        )

    # CLI flag wins over the recipe key; a conflicting pair is refused when asked to.
    cli_args = parser.parse_args(
        [
            "--output-dir",
            "/tmp/o",
            "--arena-radius",
            "400",
            "--recipe-json",
            '{"game_arena_radius": 300}',
        ]
    )
    assert resolve_effective_train_config(cli_args, environ={}).cfg.game_arena_radius == 400.0
    with pytest.raises(ValueError, match="Conflicting explicit override for 'game_arena_radius'"):
        resolve_effective_train_config(cli_args, environ={}, forbid_recipe_scalar_conflict=True)

    # The change is recorded in recipe_change_history and survives a JSON round trip.
    old = _cfg()
    new = _cfg(game_config=replace(_GAME, arena_radius=75.0, num_snakes=8))
    rec = build_recipe_change_record(update=3, reference=old, candidate=new)
    assert rec is not None
    assert rec["changed_fields"]["game_arena_radius"] == {"old": 90.0, "new": 75.0}
    assert rec["changed_fields"]["game_num_snakes"] == {"old": 6, "new": 8}
    with_hist = replace(new, recipe_change_history=(rec,))
    assert V3PPOConfig.from_dict(json.loads(json.dumps(with_hist.to_dict()))) == with_hist


def test_world_size_change_only_on_light_continuation_with_recipe_change() -> None:
    """``game_config`` world size may change only under allow_recipe_change + LIGHT."""
    old = _cfg()
    new = _cfg(game_config=replace(_GAME, arena_radius=75.0))
    assert_resume_config_compatible(
        old, new, allow_recipe_change=True, allow_world_size_change=True
    )
    with pytest.raises(ValueError, match="LIGHT checkpoint"):
        assert_resume_config_compatible(old, new, allow_recipe_change=True)
    with pytest.raises(ValueError, match="game_config"):
        assert_resume_config_compatible(old, new, allow_world_size_change=True)
    other = _cfg(game_config=replace(_GAME, arena_radius=75.0, respawn_delay=10))
    with pytest.raises(ValueError, match="game_config"):
        assert_resume_config_compatible(
            old, other, allow_recipe_change=True, allow_world_size_change=True
        )


def test_trainer_warm_start_into_other_world_size(tmp_path: Path) -> None:
    """A 6-snake/r90 LIGHT checkpoint warm-starts a 8-snake/r75 run; FULL is refused."""
    src = V3PPOTrainer(_cfg(), device="cpu")
    src.train_step()
    light_p = tmp_path / "src" / "light_u0000001.pt"
    src.save_light_checkpoint(light_p)
    full_idx = src.save_full_checkpoint(tmp_path / "src_full", tag="u0000001")

    dense_game = replace(_GAME, arena_radius=75.0, num_snakes=8)
    dense = _cfg(game_config=dense_game, reward_zero_sum_coef=1.0)
    tr = V3PPOTrainer(dense, device="cpu")
    with pytest.raises(ValueError, match="game_config"):
        tr.load_checkpoint(light_p)
    tr = V3PPOTrainer(dense, device="cpu")
    with pytest.raises(ValueError, match="LIGHT checkpoint"):
        tr.load_checkpoint(full_idx, allow_recipe_change=True)

    tr = V3PPOTrainer(dense, device="cpu")
    info = tr.load_checkpoint(light_p, allow_recipe_change=True)
    assert info["checkpoint_kind"] == "light"
    changed = info["recipe_change"]["changed_fields"]
    assert changed["game_num_snakes"] == {"old": 6, "new": 8}
    assert changed["reward_zero_sum_coef"] == {"old": 0.0, "new": 1.0}
    assert tr.sim.N == 8 and tr.cfg.game_arena_radius == 75.0
    for p_src, p_dst in zip(src.raw_model.parameters(), tr.raw_model.parameters()):
        assert torch.equal(p_src, p_dst)
    tr.train_step()
    assert tr.updates_completed == 2

    # A frozen historical seat from the r90/6-snake checkpoint plays in the dense world.
    league = _cfg(
        game_config=dense_game,
        league_learner_slots=4,
        league_historical_slots=4,
        minibatch_size=8,
    )
    tr_l = V3PPOTrainer(league, device="cpu", historical_pool=[light_p])
    assert tr_l.league is not None and len(tr_l.league.pool) == 1
    tr_l.train_step()
    assert tr_l.updates_completed == 1
