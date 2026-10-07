"""Helpers for recording the reward configuration that produced replay targets."""

from __future__ import annotations

from dataclasses import fields

from src.core.game_config import RewardSettings, get_config

REWARD_CONTRACT_METADATA_KEY = "generation.reward_contract"

# Opt-in reward knobs and their defaults. A knob at its default is omitted from the
# contract, so every contract (and digest) recorded before the knobs existed is unchanged;
# a non-default knob is recorded, so checkpoints trained with it carry it.
OPT_IN_REWARD_DEFAULTS: dict[str, float | bool] = {
    "death_length_cap": 2.0,
    "death_floor": True,
    "scale": 1.0,
}


def _is_opt_in_default(name: str, value: object) -> bool:
    if name not in OPT_IN_REWARD_DEFAULTS:
        return False
    default = OPT_IN_REWARD_DEFAULTS[name]
    return type(value) is type(default) and value == default


def current_reward_contract() -> dict[str, float | int]:
    """Return the current reward settings that affect persisted replay rewards."""
    rewards = get_config().rewards
    return {
        field.name: getattr(rewards, field.name)
        for field in fields(RewardSettings)
        if not _is_opt_in_default(field.name, getattr(rewards, field.name))
    }
