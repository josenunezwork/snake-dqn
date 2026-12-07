"""Pin every Game V3.1 default and fixed-point constant.

These values used to be listed in two README tables. A change to any of them
alters trained-policy behaviour and breaks comparability with stored runs, so it
must be deliberate: update the snapshot below in the same commit and say why.
"""

from __future__ import annotations

import dataclasses

from research.game_v3 import config as game_config
from research.game_v3 import sim as game_sim
from research.game_v3.config import GameV3Config

EXPECTED_DEFAULTS = {
    "arena_radius": 600.0,
    "num_snakes": 24,
    "cell_size": 1.0,
    "start_length": 10,
    "max_length": 2048,
    "respawn_delay": 30,
    "respawn_candidates": 8,
    "respawn_fallback_candidates": 8,
    "respawn_clearance_cells": 4,
    "spawn_wall_margin": 20.0,
    "max_life_ticks": 0,
    "angle_steps": 4096,
    "speed": 1.0,
    "boost_speed": 2.0,
    "turn_rate": 0.12,
    "turn_exponent": 0.24,
    "min_boost_length": 15,
    "boost_shed_ticks": 4,
    "boost_shed_mass": 1,
    "boost_drop_fraction": 0.5,
    "base_body_radius": 1.0,
    "body_radius_scale": 0.5,
    "body_radius_length_scale": 50.0,
    "max_body_radius": 4.0,
    "food_pickup_mult": 1.5,
    "ambient_food_density": 0.002,
    "ambient_pellet_value": 1,
    "ambient_spawn_budget_per_tick": 32,
    "food_wall_margin": 2.0,
    "corpse_mass_fraction": 0.5,
    "corpse_max_pellets": 32,
    "obs_fine_size": 64,
    "obs_coarse_size": 32,
    "obs_scales": (1, 4, 16),
}

EXPECTED_CONFIG_CONSTANTS = {
    "FP_SHIFT": 10,
    "FP_ONE": 1024,
    "FP_HALF": 512,
    "TRIG_SHIFT": 14,
    "TRIG_ONE": 16384,
    "TRIG_HALF": 8192,
    "BOOST_ACCUM_SHIFT": 10,
    "BOOST_ACCUM_ONE": 1024,
    "MAX_OCC_SUBTICK": 33_554_431,
    "CORPSE_GRID_MAX": 32_767,
    "NUM_TURN_LEVELS": 5,
    "NUM_ACTIONS": 10,
    "FALLBACK_RING_SIZE": 64,
}


def test_config_defaults_match_the_pinned_snapshot() -> None:
    """Field names, their order and every default value are exactly the snapshot."""
    actual = dataclasses.asdict(GameV3Config())
    assert list(actual) == list(EXPECTED_DEFAULTS)
    assert actual == EXPECTED_DEFAULTS
    for name, value in EXPECTED_DEFAULTS.items():
        assert type(actual[name]) is type(value), name


def test_fixed_point_constants_match_the_pinned_snapshot() -> None:
    actual = {name: getattr(game_config, name) for name in EXPECTED_CONFIG_CONSTANTS}
    assert actual == EXPECTED_CONFIG_CONSTANTS
    assert game_sim.AUTO_REBASE_SUBTICK_THRESHOLD == 16_777_216
