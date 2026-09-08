"""Bounded actual-checkpoint E1 trace for the first live/SIMD divergence.

This is deliberately diagnostic: it runs the same initial raster31v3 checkpoint
through both real wrappers, records anchor contexts and network tensors, and
fails with the first causal mismatch instead of normalizing it away.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.core.game_config import (
    AppConfig,
    GameSettings,
    PQNOverrides,
    RewardSettings,
    get_config,
    initialize_config,
)
from src.core.runtime_contract import EffectiveWorldConfig
from src.evaluation.anchors import ScriptedAnchor
from src.evaluation.protocol import promotion_v2_watch_rect
from src.model.raster_network import RasterDuelingNetwork
from src.scripts import tournament_eval as te
from src.simd_env import eval_engine as ee
from src.training.pqn_trainer import PQNConfig, PQNTrainer
from web.backend.raster_policy import RasterServingPolicy

CHECKPOINT = Path(
    "/Users/josenunez/Projects/ml/snake-dqn-artifacts/rl-repair-20260908/"
    "packages/s1/final-roundtrip-3/p1_actual_initial_v3.pth"
)


def _state_digest(state: object) -> str:
    """Digest a PRNG state without logging its full implementation tuple."""
    return hashlib.sha256(repr(state).encode("utf-8")).hexdigest()[:16]


def _live_snapshot(game: object) -> dict[str, Any]:
    """Capture logical pre/post state from the actual GameState."""
    snakes = []
    for snake in game.snakes:
        snakes.append(
            {
                "id": int(snake.id),
                "alive": bool(snake.is_alive),
                "head": tuple(int(v // 10) for v in snake.head),
                "heading": tuple(int(v) for v in snake.direction),
                "length": int(snake.length),
                "body": [tuple(int(v // 10) for v in cell) for cell in snake.segments],
            }
        )
    return {
        "frame": int(game.frame),
        "snakes": snakes,
        "food_count": len(game.food_manager.food),
        "food_digest": _state_digest(game.food_manager.food),
        "rng": _state_digest(random.getstate()),
    }


def _sim_snapshot(sim: object) -> dict[str, Any]:
    """Capture logical pre/post state from the actual BatchSim."""
    heads = sim.get_heads()[0]
    directions = sim.get_direction_vectors()[0]
    alive = sim.get_alive()[0]
    lengths = sim.get_lengths()[0]
    snakes = []
    for slot in range(int(sim.S)):
        snakes.append(
            {
                "id": slot,
                "alive": bool(alive[slot]),
                "head": tuple(int(v) for v in heads[slot]),
                "heading": tuple(int(v) for v in directions[slot]),
                "length": int(lengths[slot]),
            }
        )
    return {
        "frame": int(sim.frame[0]),
        "snakes": snakes,
        "food_count": len(sim.get_food(0)),
        "food_digest": _state_digest(sim.get_food(0)),
        "rng": _state_digest(sim._rngs[0]._rng.getstate()),
    }


def _anchor_record(context: object, action: int) -> dict[str, Any]:
    """Serialize the complete context consumed by ScriptedAnchor.action."""
    return {
        "world_seed": int(context.world_seed),
        "slot": int(context.slot),
        "frame": int(context.frame),
        "head": tuple(int(v) for v in context.head_cell),
        "heading": tuple(int(v) for v in context.heading),
        "food": tuple(tuple(int(v) for v in cell) for cell in context.food_cells),
        "allowed": tuple(bool(v) for v in context.allowed_mask),
        "action": int(action),
    }


def _first_array_diff(
    left: list[dict[str, Any]], right: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Return the first differing network tensor with exact coordinates."""
    if len(left) != len(right):
        return {"reason": "call_count", "left": len(left), "right": len(right)}
    for frame, (left_frame, right_frame) in enumerate(zip(left, right), start=1):
        for name in ("tactical", "strategic", "scalars"):
            a = left_frame[name]
            b = right_frame[name]
            if a.shape != b.shape:
                return {
                    "frame": frame,
                    "name": name,
                    "reason": "shape",
                    "left": a.shape,
                    "right": b.shape,
                }
            differing = np.argwhere(a != b)
            if differing.size:
                coordinate = tuple(int(v) for v in differing[0])
                return {
                    "frame": frame,
                    "name": name,
                    "reason": "values",
                    "count": int(differing.shape[0]),
                    "max_abs": float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))),
                    "coordinate": coordinate,
                    "left_value": float(a[coordinate]),
                    "right_value": float(b[coordinate]),
                }
    return None


def _anchor_delta(left: dict[str, Any], right: dict[str, Any], index: int) -> dict[str, Any]:
    """Keep the first anchor mismatch concise while retaining causal fields."""
    result: dict[str, Any] = {"index": index}
    for label, row in (("live", left), ("simd", right)):
        result[label] = {
            key: row[key]
            for key in ("world_seed", "slot", "frame", "head", "heading", "action", "allowed")
        }
        result[label]["food_count"] = len(row["food"])
        result[label]["food_digest"] = _state_digest(row["food"])
    for food_index, (left_cell, right_cell) in enumerate(zip(left["food"], right["food"])):
        if left_cell != right_cell:
            result["first_food_difference"] = {
                "index": food_index,
                "live": left_cell,
                "simd": right_cell,
            }
            break
    if len(left["food"]) != len(right["food"]):
        result["food_lengths"] = {"live": len(left["food"]), "simd": len(right["food"])}
    return result


def _configure_from_checkpoint(blob: dict[str, Any]) -> object:
    """Install the checkpoint's declared world into the live global config."""
    world = EffectiveWorldConfig(**blob["effective_world"])
    old = get_config()
    initialize_config(
        AppConfig(
            game=GameSettings(
                width=world.width,
                height=world.height,
                num_snakes=world.num_snakes,
                segment_size=world.segment_size,
                wall_thickness=world.wall_thickness,
                initial_food=world.initial_food,
                max_food=world.max_food,
                max_frames=1234,
                frame_rate=world.frame_rate,
                max_length=66,
                min_boost_length=world.min_boost_length,
                boost_length_cost_frames=world.boost_length_cost_frames,
                mechanics_version=world.mechanics_version,
                arena_type=world.arena_type,
            ),
            rewards=RewardSettings(starvation_max_frames=77),
            pqn=PQNOverrides(max_capacity=world.max_capacity),
        )
    )
    return old


def test_actual_checkpoint_first_live_simd_trace_divergence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report the first real checkpoint mismatch with state and input evidence."""
    if not CHECKPOINT.exists():
        pytest.fail(f"required actual v3 checkpoint is missing: {CHECKPOINT}")
    torch.set_num_threads(1)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    old = _configure_from_checkpoint(checkpoint)
    labels = {"engine": "live"}
    anchors: dict[str, list[dict[str, Any]]] = {"live": [], "simd": []}
    network_inputs: dict[str, list[dict[str, np.ndarray]]] = {"live": [], "simd": []}
    states: dict[str, list[dict[str, Any]]] = {"live": [], "simd": []}
    random_calls: dict[str, list[float]] = {"live": [], "simd": []}
    original_anchor = ScriptedAnchor.action
    original_forward = RasterDuelingNetwork.forward
    original_live_ensure = RasterServingPolicy._ensure_frame
    original_random = random.random
    from src.game.game_state import GameState
    from src.simd_env.batch_sim import BatchSim

    def traced_anchor(anchor: ScriptedAnchor, context: object) -> int:
        result = original_anchor(anchor, context)
        anchors[labels["engine"]].append(_anchor_record(context, result))
        return result

    def traced_random() -> float:
        result = original_random()
        random_calls[labels["engine"]].append(result)
        return result

    def traced_forward(network: object, *inputs: object, **kwargs: object) -> object:
        if len(inputs) == 1 and isinstance(inputs[0], dict):
            source = inputs[0]
        else:
            source = dict(zip(("tactical", "strategic", "scalars"), inputs))
        network_inputs[labels["engine"]].append(
            {name: value.detach().cpu().numpy().copy()[0] for name, value in source.items()}
        )
        return original_forward(network, *inputs, **kwargs)

    def traced_ensure(policy: RasterServingPolicy) -> None:
        original_live_ensure(policy)
        if labels["engine"] != "live" or policy._cache_frame is None:
            return
        if states["live"] and states["live"][-1]["pre"]["frame"] == int(policy._cache_frame):
            return
        states["live"].append({"pre": _live_snapshot(policy._game)})

    def capture_live_update(game: object, *args: object, **kwargs: object) -> object:
        result = original_game_update(game, *args, **kwargs)
        if states["live"]:
            states["live"][-1]["post"] = _live_snapshot(game)
        return result

    original_game_update = GameState.update

    def capture_sim_step_with_policy(sim: object, *args: object, **kwargs: object) -> object:
        states["simd"].append({"pre": _sim_snapshot(sim)})
        selector = args[0]

        def capture_prepared(prepared_sim: object) -> np.ndarray:
            states["simd"][-1]["prepared"] = _sim_snapshot(prepared_sim)
            return selector(prepared_sim)

        result = original_step_with_policy(sim, capture_prepared, *args[1:], **kwargs)
        states["simd"][-1]["post"] = _sim_snapshot(sim)
        return result

    original_step_with_policy = BatchSim.step_with_policy
    monkeypatch.setattr(ScriptedAnchor, "action", traced_anchor)
    monkeypatch.setattr(RasterDuelingNetwork, "forward", traced_forward)
    monkeypatch.setattr(RasterServingPolicy, "_ensure_frame", traced_ensure)
    monkeypatch.setattr(random, "random", traced_random)
    monkeypatch.setattr(GameState, "update", capture_live_update)
    monkeypatch.setattr(BatchSim, "step_with_policy", capture_sim_step_with_policy)
    try:
        profile = promotion_v2_watch_rect(EffectiveWorldConfig(**checkpoint["effective_world"]))
        profile = profile.__class__(
            **{**profile.__dict__, "scored_horizon": 3, "observation_progress_horizon": 1234}
        )
        hero = ("checkpoint", str(CHECKPOINT))
        opponents = [("scripted", "greedy_food")] * 5
        labels["engine"] = "live"
        live = te.rollout(hero, opponents, frames=3, seed=14033, profile=profile)
        labels["engine"] = "simd"
        simd = ee.run_simd_eval(hero, opponents, frames=3, seeds=[14033], profile=profile)[0]
    finally:
        initialize_config(old)

    anchor_diff = next(
        (
            _anchor_delta(left, right, i)
            for i, (left, right) in enumerate(zip(anchors["live"], anchors["simd"]))
            if left != right
        ),
        None,
    )
    if anchor_diff is None and len(anchors["live"]) != len(anchors["simd"]):
        anchor_diff = {
            "reason": "call_count",
            "live": len(anchors["live"]),
            "simd": len(anchors["simd"]),
        }
    input_diff = _first_array_diff(network_inputs["live"], network_inputs["simd"])
    diagnostic = {
        "checkpoint": str(CHECKPOINT),
        "seed": 14033,
        "profile": {"max_frames": 1234, "starvation_max": 77, "max_length": 66},
        "anchor_calls": {key: len(value) for key, value in anchors.items()},
        "random_calls": {
            key: {"count": len(value), "values": value} for key, value in random_calls.items()
        },
        "first_anchor_difference": anchor_diff,
        "first_network_input_difference": input_diff,
        "states": states,
        "metrics": {"live": live, "simd": simd},
    }
    print("E1_ACTUAL_TRACE=" + json.dumps(diagnostic, sort_keys=True, default=str))
    assert anchor_diff is None, diagnostic
    assert input_diff is None, diagnostic
