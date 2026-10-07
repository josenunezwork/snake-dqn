"""Opt-in FRP-v2 reward knobs: death_length_cap, death_floor, scale (defaults unchanged)."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from src.core import game_config
from src.core.game_config import AppConfig, RewardSettings, initialize_config
from src.core.reward_contract import OPT_IN_REWARD_DEFAULTS, current_reward_contract
from src.game.ai_snake import AISnake
from src.game.snake_reward import REWARD_TERM_KEYS
from src.training.apex_policy import ApexPolicy

JUNE = dict(
    version=1,
    death=-12.0,
    food_base=1.5,
    survival=0.04,
    death_length_scale=3.0,
    boost_segment=3.0,
    reward_max=5.0,
    reward_min=-12.0,
    kill_max=5.0,
)


@pytest.fixture
def restore_config():
    previous = game_config._current_config
    yield
    game_config._current_config = previous


def use_rewards(**fields):
    """Defaults plus ``fields`` and the deployment/A5 length normalizer (max_length 150)."""
    base = AppConfig.from_defaults()
    game = dataclasses.replace(base.game, max_length=150)
    initialize_config(dataclasses.replace(base, game=game, rewards=RewardSettings(**fields)))


def make_snake(length: int) -> AISnake:
    policy = ApexPolicy(61, 64, 6, training=False, device=torch.device("cpu"))
    snake = AISnake(
        id=0,
        color=(255, 0, 0),
        start_pos=(100, 100),
        segment_size=10,
        game_width=800,
        game_height=600,
        policy=policy,
    )
    snake.length = int(length)
    return snake


def death_reward(length: int) -> tuple[float, dict]:
    snake = make_snake(length)
    reward = snake.calculate_reward(False, True, None, None, [], [])
    return reward, dict(snake.last_reward_breakdown)


def test_defaults_keep_contract_and_floor(restore_config):
    initialize_config(AppConfig.from_defaults())
    contract = current_reward_contract()
    for key in OPT_IN_REWARD_DEFAULTS:
        assert key not in contract
    rewards = game_config.get_config().rewards
    assert (rewards.death_length_cap, rewards.death_floor, rewards.scale) == (2.0, True, 1.0)
    # The historical floored formula with June's economics: flat -12 at every length.
    use_rewards(**JUNE)
    for length in (50, 150, 300, 600):
        reward, breakdown = death_reward(length)
        assert reward == -12.0
        assert breakdown["death"] == -12.0 * (1.0 + 3.0 * min(length / 150, 2.0))


@pytest.mark.parametrize("cap", [2.0, 8.0])
def test_unfloored_capped_scaled_death(restore_config, cap):
    use_rewards(**JUNE, death_floor=False, death_length_cap=cap, scale=0.25)
    for length in (50, 150, 300, 600, 1200, 1500):
        reward, breakdown = death_reward(length)
        expected = (-12.0 * (1.0 + 3.0 * min(length / 150, cap))) * 0.25
        assert reward == expected
        assert breakdown["clamp_delta"] == 0.0
        assert sum(breakdown[k] for k in REWARD_TERM_KEYS) == reward
    assert death_reward(300)[0] == -21.0
    if cap == 8.0:
        assert death_reward(1200)[0] == -75.0


def test_contract_records_nondefault_knobs(restore_config):
    use_rewards(**JUNE, death_floor=False, death_length_cap=8.0, scale=0.25)
    contract = current_reward_contract()
    assert contract["death_floor"] is False
    assert contract["death_length_cap"] == 8.0
    assert contract["scale"] == 0.25


def test_scale_applies_to_every_nondeath_term_exactly(restore_config):
    use_rewards(**JUNE)
    unscaled_snake = make_snake(40)
    state = torch.zeros(61)
    base = unscaled_snake.calculate_reward(True, False, state, state, [], [])
    base_terms = dict(unscaled_snake.last_reward_breakdown)
    use_rewards(**JUNE, scale=0.25)
    snake = make_snake(40)
    scaled = snake.calculate_reward(True, False, state, state, [], [])
    assert scaled == base * 0.25
    for key in REWARD_TERM_KEYS:
        assert snake.last_reward_breakdown[key] == base_terms[key] * 0.25
    assert sum(snake.last_reward_breakdown[k] for k in REWARD_TERM_KEYS) == scaled


def test_schema_rejects_nonpositive_knobs(tmp_path):
    from src.core.config_loader import load_config

    for bad in ("scale: 0", "death_length_cap: -1", "scale: .nan"):
        path = tmp_path / f"bad{abs(hash(bad))}.yaml"
        path.write_text(f"rewards:\n  {bad}\n")
        with pytest.raises(Exception):
            load_config(str(path))
