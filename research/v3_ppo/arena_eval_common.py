"""Shared constants, result-schema ids, and the loaded-policy record for ``arena_eval``.

Holds the horizon defaults used by every evaluation mode and by ``prepare --mode eval``, the
:class:`LoadedEvalPolicy` record produced by the policy loaders, and small helpers (source commit,
policy compatibility) used by all modes. Re-exported by :mod:`research.v3_ppo.arena_eval`.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from research.game_v3.config import GameV3Config
from research.v3_ppo.config import (
    GAME_RECIPE_OVERRIDE_KEYS,
    NetSize,
    ObsLayout,
    V3PPOConfig,
    game_config_dict_without_world_size,
)
from research.v3_ppo.net import EgoMultiScaleNet

ROOT = Path(__file__).resolve().parents[2]


V3_ARENA_EVAL_SCHEMA = "v3-ppo-arena-eval/v1"


V3_ARENA_EVAL_PAIR_SCHEMA = "v3-ppo-arena-eval-pair/v1"


V3_WEIGHTS_ONLY_EVAL_BUNDLE_SCHEMA = "v3-ppo-eval-weights-bundle/v1"


V3_POLICY_ONLY_CHECKPOINT_SCHEMA = V3_WEIGHTS_ONLY_EVAL_BUNDLE_SCHEMA


V3_EVAL_POLICY_BUNDLE_SCHEMA = "v3-ppo-eval-policy-bundle/v1"


EVAL_MODES: tuple[str, ...] = (
    "head-to-head",
    "round-robin",
    "long-game",
    "anchor",
    "search-probe",
    "intruder",
)


EVAL_REQUIRED_EXPORTS: tuple[str, ...] = ("eval_result.json", "summary.md")


PAIR_REUSE_KEY_FIELDS: tuple[str, ...] = (
    "num_envs",
    "burnin_ticks",
    "window_ticks",
    "greedy",
    "seed",
    "policy_a_sha256",
    "policy_b_sha256",
)


# Horizon defaults:
# - Head-to-head / round-robin: 24 worlds * (2,000 burn-in + 2,500 window = 4,500 ticks) =
#   2.592M agent-steps/pair (24 is divisible by 2, 3, 4, 6 so cyclic seat rotation cancels
#   spawn-slot bias). Round-robin batches pairs side by side in a single simulator tick loop
#   (sized to fit GPU VRAM) and `prepare --mode eval` gates session wall time from a measured
#   eval-canary ms/tick with a 1.5x margin. World-to-world spread and 95% CI half-widths are
#   reported directly from each run's measured data.
# - Long-game: 32 worlds * (6,500 burn-in + 6,000 window = 12,500 ticks), setting burn-in at
#   6,500 ticks (>= 3,000) where strong policies (rwa-01 u1472) reach crowding equilibrium
#   (~350-385 time-averaged length).
DEFAULT_H2H_NUM_ENVS: int = 24


DEFAULT_H2H_BURNIN_TICKS: int = 2000


DEFAULT_H2H_WINDOW_TICKS: int = 2500


DEFAULT_H2H_MASS_BIN_TICKS: int = 250


DEFAULT_LONG_GAME_NUM_ENVS: int = 32


DEFAULT_LONG_GAME_BURNIN_TICKS: int = 6500


DEFAULT_LONG_GAME_WINDOW_TICKS: int = 6000


DEFAULT_LONG_GAME_WORLD_AGE_BINS: int = 6


DEFAULT_LIFE_AGE_EDGES: tuple[int, ...] = (100, 250, 500, 1000, 2000, 4000)


DEFAULT_VICTIM_LENGTH_EDGES: tuple[int, ...] = (15, 30, 60, 120, 250)


DEFAULT_EVAL_SEED: int = 20261112


DEFAULT_BOOTSTRAP_SAMPLES: int = 2000


DEFAULT_BT_PRIOR_WINS: float = 0.25


STUCK_MIN_LIFE_AGE_TICKS: int = 500


STUCK_SPAWN_LENGTH_TOLERANCE: int = 2


TURN_LEVEL_NAMES: tuple[str, ...] = (
    "hard_left",
    "soft_left",
    "straight",
    "soft_right",
    "hard_right",
)


DEATH_CAUSE_NAMES: tuple[str, ...] = (
    "head_into_body",
    "wall",
    "self",
    "head_on",
)


@dataclass(frozen=True)
class LoadedEvalPolicy:
    """Verified policy model and provenance metadata loaded from a checkpoint."""

    label: str
    checkpoint_path: Path
    source_checkpoint_path: str
    checkpoint_sha256: str
    source_checkpoint_sha256: str
    checkpoint_size_bytes: int
    loaded_size_bytes: int
    checkpoint_schema: str
    net_size: NetSize
    parameter_count: int
    updates_completed: int
    world_steps_collected: int
    agent_steps_collected: int
    learner_steps_collected: int
    actor_chunk_learners: int
    obs_layout: ObsLayout
    ckpt_config: V3PPOConfig
    training_config_dict: dict[str, Any]
    training_recipe: dict[str, Any]
    recipe_overrides: dict[str, Any]
    model: EgoMultiScaleNet
    policy_only_sha256: str | None = None

    def provenance_dict(self, *, policy_index: int) -> dict[str, Any]:
        """Serialize immutable policy provenance for result JSON exports."""
        eff_policy_only_sha = (
            self.policy_only_sha256
            if self.policy_only_sha256 is not None
            else (
                self.checkpoint_sha256
                if self.checkpoint_schema == V3_WEIGHTS_ONLY_EVAL_BUNDLE_SCHEMA
                else None
            )
        )
        return {
            "policy_index": int(policy_index),
            "label": self.label,
            "checkpoint_path": self.source_checkpoint_path,
            "loaded_path": str(self.checkpoint_path),
            "checkpoint_sha256": self.source_checkpoint_sha256,
            "policy_only_sha256": eff_policy_only_sha,
            "loaded_sha256": self.checkpoint_sha256,
            "checkpoint_size_bytes": int(self.checkpoint_size_bytes),
            "loaded_size_bytes": int(self.loaded_size_bytes),
            "checkpoint_schema": self.checkpoint_schema,
            "net_size": self.net_size,
            "parameter_count": int(self.parameter_count),
            "updates_completed": int(self.updates_completed),
            "world_steps_collected": int(self.world_steps_collected),
            "agent_steps_collected": int(self.agent_steps_collected),
            "learner_steps_collected": int(self.learner_steps_collected),
            "obs_layout": self.obs_layout.to_dict(),
            "training_config": dict(self.training_config_dict),
            "training_recipe": dict(self.training_recipe),
            "recipe_overrides_from_default": dict(self.recipe_overrides),
            "recipe_change_history": [dict(x) for x in self.ckpt_config.recipe_change_history],
        }


def resolve_code_commit() -> str:
    """Return pinned Colab source commit if present, otherwise current git HEAD."""
    env_commit = os.environ.get("V3_PPO_SOURCE_COMMIT", "").strip()
    if env_commit:
        return env_commit
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return "unknown"


def eval_world_game_config(
    game_dicts: Sequence[Mapping[str, Any]],
    *,
    arena_radius: float | None = None,
    num_snakes: int | None = None,
) -> GameV3Config:
    """Build the eval ``GameV3Config`` for an explicitly chosen world size.

    ``game_dicts`` must already agree on every field except the world size (``arena_radius``,
    ``num_snakes``). A world-size field on which they disagree must be chosen explicitly.

    Args:
        game_dicts: ``GameV3Config`` dicts of the policies (or checkpoints), first is the base.
        arena_radius: Eval arena radius, or ``None`` to keep the shared checkpoint value.
        num_snakes: Snakes per eval world, or ``None`` to keep the shared checkpoint value.

    Returns:
        The base config with the chosen world size and ``max_life_ticks = 0``.

    Raises:
        ValueError: A world-size field differs between policies and was not chosen, or a chosen
            value is out of range.
    """
    if not game_dicts:
        raise ValueError("At least one game_config is required")
    chosen = {"arena_radius": arena_radius, "num_snakes": num_snakes}
    for game_field in GAME_RECIPE_OVERRIDE_KEYS.values():
        seen = sorted({d[game_field] for d in game_dicts})
        if chosen[game_field] is None and len(seen) > 1:
            raise ValueError(
                f"Policies differ in game_config.{game_field} {seen}; choose the eval world "
                f"explicitly (arena_radius / num_snakes, CLI --arena-radius / --num-snakes)"
            )
    out = {**dict(game_dicts[0]), "max_life_ticks": 0}
    if arena_radius is not None:
        if isinstance(arena_radius, bool) or float(arena_radius) <= 0.0:
            raise ValueError(f"arena_radius must be > 0, got {arena_radius}")
        out["arena_radius"] = float(arena_radius)
    if num_snakes is not None:
        if isinstance(num_snakes, bool) or int(num_snakes) != num_snakes:
            raise ValueError(f"num_snakes must be an int, got {num_snakes!r}")
        out["num_snakes"] = int(num_snakes)
    return GameV3Config.from_dict(out)


def eval_world_record(
    arena_radius: float | None, num_snakes: int | None
) -> dict[str, float | int] | None:
    """Return the explicitly chosen eval world for reports and reuse keys (``None`` if unset)."""
    if arena_radius is None and num_snakes is None:
        return None
    rec: dict[str, float | int] = {}
    if arena_radius is not None:
        rec["arena_radius"] = float(arena_radius)
    if num_snakes is not None:
        rec["num_snakes"] = int(num_snakes)
    return rec


def validate_compatible_policies(
    policies: Sequence[LoadedEvalPolicy],
    *,
    arena_radius: float | None = None,
    num_snakes: int | None = None,
) -> GameV3Config:
    """Verify all loaded policies share identical GameV3Config and compatible obs geometry.

    With ``arena_radius`` and/or ``num_snakes`` given, the policies may differ in world size
    (``arena_radius``, ``num_snakes``) only: every other game field and the obs geometry must
    still match, and the returned config plays in the chosen world
    (:func:`eval_world_game_config`). With both ``None`` the check is strict, as before.
    """
    if not policies:
        raise ValueError("At least one policy is required")
    world_chosen = arena_radius is not None or num_snakes is not None
    ref_game = policies[0].ckpt_config.game_config
    ref_layout = policies[0].obs_layout
    ref_dict = ref_game.to_dict()
    ref_cmp = game_config_dict_without_world_size(ref_dict) if world_chosen else ref_dict
    ref_geom = (
        ref_layout.raster_sizes,
        ref_layout.scales,
        ref_layout.base_scalar_dim,
        ref_layout.num_actions,
    )
    for pol in policies[1:]:
        pol_geom = (
            pol.obs_layout.raster_sizes,
            pol.obs_layout.scales,
            pol.obs_layout.base_scalar_dim,
            pol.obs_layout.num_actions,
        )
        if pol_geom != ref_geom:
            raise ValueError(
                f"Policy {pol.label!r} obs_layout geometry {pol.obs_layout.to_dict()} != "
                f"{policies[0].label!r} obs_layout {ref_layout.to_dict()}"
            )
        cur_dict = pol.ckpt_config.game_config.to_dict()
        cur_cmp = game_config_dict_without_world_size(cur_dict) if world_chosen else cur_dict
        if cur_cmp != ref_cmp:
            raise ValueError(
                f"Policy {pol.label!r} game_config differs from {policies[0].label!r}: "
                f"{cur_dict} vs {ref_dict}"
            )
    if world_chosen:
        return eval_world_game_config(
            [p.ckpt_config.game_config.to_dict() for p in policies],
            arena_radius=arena_radius,
            num_snakes=num_snakes,
        )
    return GameV3Config.from_dict({**ref_dict, "max_life_ticks": 0})
