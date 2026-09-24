"""Versioned inference support for the nominated task-aligned CZ endpoint.

This preserves native tensors and declares the real mixed-roster source contract.
It is not a stock PQN checkpoint adapter or a serving/promotion authorization.
Callers authenticate immutable checkpoint bytes separately before this in-memory
validator; neither this module nor its metadata claims file-byte authentication.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from typing import Any

import torch

from src.model.raster_network import RasterDuelingNetwork

TASK_ALIGNED_SCHEMA = "task-aligned-cz-full-state/v1"
SERVING_SCHEMA = "task-aligned-cz-inference/v1"
SOURCE_LINEAGE = 2026096102
SOURCE_PARENT_SHA256 = "abcb6506a0c956f7637c2eb154b1abdb85040cec951c1eba7d78b015f7bc0cf8"
INPUT_CONTRACT = {
    "id": "enemy_access_native_raster31v3/v1",
    "arm": "enemy_visible",
    "obs_spec": "raster31v3",
    "q_scale": 0.1,
    "kept_tactical_channels": [0, 1, 2, 3, 4, 5],
    "kept_strategic_channels": [],
    "kept_scalar_indices": [0, 1, 12, 13, 14],
    "other_tactical_strategic_and_scalars": "zero",
    "raw_input_immutable": True,
    "mask": "external_native_legal_six_unchanged",
    "parameter_count_unchanged": True,
}
TASK_CONTRACT = {
    "version": "task-aligned-native-watch-hero-terminal-mixed-roster/v1",
    "physical_rosters": {"solo": 1, "s2": 2, "s6": 6},
    "scheduled_rollout_cycle": ["solo", "s2", "s2", "s6", "s6"],
    "num_envs_per_runtime": 16,
    "rollout_length": 16,
    "training_episode_horizon": 1024,
    "body_storage_capacity": 2448,
    "observation_progress_horizon": 256,
    "opponents": {
        "solo": [],
        "s2": ["greedy_food"],
        "s6": ["greedy_food", "greedy_food", "greedy_food", "random_safe", "random_safe"],
    },
    "sim_train_mode": False,
    "opponents_respawn": True,
    "hero_respawn": False,
    "reset": "per-env-at-next-selected-runtime-rollout-boundary",
    "death": "terminal-reward-only",
    "live_cap": "prepared-successor-bootstrap",
    "inactive_lanes": "native-active-env-mask",
    "kernel_tensor_slots": 1,
    "loss": {"name": "mse", "coefficient": 0.5, "reduction": "mean"},
    "ambient_food_overlay": 0.1,
    "sgd_epochs": 1,
    "reward_change": False,
    "fresh_environment_and_rng": True,
    "enemy_weight_reset": False,
    "random_safe_rule": "sha256-seed-world-frame-slot-mod-normal-allowed/v1",
    "training_random_safe_seed": "runtime_seed",
    "evaluation_random_safe_seed": 0,
}
# These are inherited configuration facts, not a fictional singleton deployment world.
REQUIRED_SOURCE_CONFIG = {
    "action_collapse_min_samples": 2048,
    "action_collapse_patience": 3,
    "action_collapse_raw_actions": True,
    "adam_eps": 0.00015,
    "ambient_food_reward_coefficient": 0.1,
    "arena_type": "rectangular",
    "boost_length_cost_frames": 3,
    "death_value": -3.0,
    "decision_phase_mode": "watch_pre_move_v1",
    "effective_device": "mps",
    "episode_completion_mode": "hero_death_or_frame_cap_s2_v1",
    "episode_reset_mode": "per_env_autoreset_v1",
    "episode_seed_mode": "derived_env_episode_v1",
    "eps_decay_steps": 30000,
    "eps_end": 0.1,
    "eps_start": 0.1,
    "fixed_policy_identity": "cz:GreedyFoodSimdPolicy:09850bebefa8db143d668b39330bab13e3d1dafee79c701a1c5463da3491818e",
    "flip_augment": False,
    "frame_rate": 1,
    "game_height": 830,
    "game_width": 1450,
    "gamma": 0.997,
    "grad_clip": 10.0,
    "hero_frac": 0.0,
    "initial_food": 300,
    "initial_opponent_checkpoint_sha256": None,
    "kill_scale": 0.3,
    "lambda_": 0.65,
    "living_mass_reward_coefficient": 0.0,
    "lr": 0.0005,
    "max_abs_q_alarm": 1000.0,
    "max_capacity": 400,
    "max_food": 300,
    "max_frames": 256,
    "max_length": 150,
    "mechanics_version": 2,
    "min_boost_length": 5,
    "minibatch_size": 256,
    "minibatches": 4,
    "num_envs": 16,
    "num_snakes": 2,
    "obs_spec": "raster31v3",
    "pad_sgd_batches": True,
    "pool_add_interval": 50,
    "pool_admission_mode": "disabled_v1",
    "pool_capacity": 0,
    "recipe": "corrected-v3",
    "requested_device": "mps",
    "reward_version": 2,
    "rollout_len": 16,
    "rollout_policy_mode": "fixed",
    "seed": 2026096102,
    "segment_size": 10,
    "sgd_epochs": 1,
    "sgd_seed": 2027096102,
    "source_revision": "1f32d2de1987d97441fa74c1898ed9039b535f24",
    "starvation_max": 500,
    "wall_thickness": 10,
}
PHYSICAL_COUNTER_KEYS = {
    "native_frames",
    "hero_transitions",
    "opponent_transitions",
    "model_forwards",
    "model_forward_rows",
    "checkpoint_loads",
    "checkpoint_files_hashed",
    "optimizer_updates",
    "sampled_transition_draws",
    "completed_rollouts",
    "preview_calls",
    "episode_starts",
}

_NATIVE_FIELDS = {
    "schema",
    "parent",
    "input_contract",
    "q_scale",
    "dqn_state_dict",
    "optimizer_state_dict",
    "update_counter",
    "agent_steps",
    "action_collapse_streak",
    "action_collapse_evidence_samples",
    "action_collapse_raw_action_mode",
    "parent_config",
    "task_contract",
    "runtime_seed",
    "planned_rollouts",
    "completed_rollouts",
    "per_profile",
    "runtime_episode_counts",
    "counters",
    "restorable_environment_state",
    "resume_semantics",
    "promotion_eligible",
}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Task-aligned checkpoint: {message}")


def _integer(value: Any, name: str) -> int:
    _require(type(value) is int and value >= 0, f"invalid {name}")
    return value


def _sha(value: Any, name: str) -> None:
    _require(
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value),
        f"invalid {name}",
    )


def is_task_aligned_checkpoint(blob: Any) -> bool:
    """Recognize the native namespace; unsupported versions fail instead of falling back."""
    return (
        isinstance(blob, Mapping)
        and isinstance(blob.get("schema"), str)
        and blob["schema"].startswith("task-aligned-cz-full-state/")
    )


def validate_task_aligned_checkpoint(blob: Mapping[str, Any]) -> dict[str, Any]:
    """Validate native metadata without loading files, networks, optimizers or worlds.

    Returned descriptors retain the source's actual task lifecycle. Tensor layout
    validation occurs in ``build_task_aligned_network``. Authenticating original
    checkpoint bytes and live serving compatibility are separate caller duties.
    """
    _require(isinstance(blob, Mapping) and set(blob) == _NATIVE_FIELDS, "native field inventory")
    _require(blob["schema"] == TASK_ALIGNED_SCHEMA, "unsupported native schema")
    _require(_canonical(blob["input_contract"]) == _canonical(INPUT_CONTRACT), "input contract")
    _require(type(blob["q_scale"]) is float and blob["q_scale"] == 0.1, "Q scale")
    _require(_canonical(blob["task_contract"]) == _canonical(TASK_CONTRACT), "source task contract")
    _require(
        blob["restorable_environment_state"] is False and blob["promotion_eligible"] is False,
        "native eligibility/resume flags",
    )
    _require(
        blob["resume_semantics"] == "full-learner-state-fresh-runtime-not-exact-resume",
        "source resume semantics",
    )
    parent = blob["parent"]
    _require(isinstance(parent, Mapping), "parent mapping")
    _require(
        type(parent.get("seed")) is int
        and parent["seed"] == SOURCE_LINEAGE
        and parent.get("sha256") == SOURCE_PARENT_SHA256
        and parent.get("mark") == 4608,
        "nominated6102 CZ parent identity",
    )
    for key in ("network_state_digest", "optimizer_state_digest", "report_sha256"):
        _sha(parent.get(key), "parent " + key)
    _require(isinstance(parent.get("path"), str) and bool(parent["path"]), "parent path")
    _require(
        _integer(blob["completed_rollouts"], "completed rollouts") == 31005
        and _integer(blob["planned_rollouts"], "planned rollouts") == 31005
        and _integer(blob["update_counter"], "global update") == 35613,
        "fixed final endpoint",
    )
    for name in (
        "agent_steps",
        "runtime_seed",
        "action_collapse_streak",
        "action_collapse_evidence_samples",
    ):
        _integer(blob[name], name)
    mode = blob["action_collapse_raw_action_mode"]
    _require(mode is None or (type(mode) is int and 0 <= mode < 6), "raw action mode")
    config = blob["parent_config"]
    _require(
        isinstance(config, Mapping) and set(config) == set(REQUIRED_SOURCE_CONFIG),
        "exact source configuration inventory",
    )
    for key, value in REQUIRED_SOURCE_CONFIG.items():
        _require(
            key in config and _canonical(config[key]) == _canonical(value),
            "source configuration " + key,
        )
    for field in ("per_profile", "runtime_episode_counts"):
        _require(
            isinstance(blob[field], Mapping) and set(blob[field]) == {"solo", "s2", "s6"}, field
        )
    for profile, count in (("solo", 6201), ("s2", 12402), ("s6", 12402)):
        row = blob["per_profile"][profile]
        _require(
            set(row) == {"rollouts", "hero_transitions"}
            and _integer(row["rollouts"], "profile rollouts") == count,
            "profile dose",
        )
        _integer(row["hero_transitions"], "profile transitions")
        episodes = blob["runtime_episode_counts"][profile]
        _require(isinstance(episodes, list) and len(episodes) == 16, "runtime episode inventory")
        for value in episodes:
            _integer(value, "runtime episode counter")
    _require(
        isinstance(blob["counters"], Mapping) and set(blob["counters"]) == PHYSICAL_COUNTER_KEYS,
        "physical counter inventory",
    )
    for key, value in blob["counters"].items():
        _integer(value, "counter " + key)
    _require(
        blob["counters"].get("completed_rollouts") == 31005
        and blob["counters"].get("optimizer_updates") == 31005,
        "physical endpoint counters",
    )
    total_rows = sum(row["hero_transitions"] for row in blob["per_profile"].values())
    _require(
        0 < total_rows <= 7937280
        and all(
            blob["counters"][key] == total_rows
            for key in ("hero_transitions", "native_frames", "sampled_transition_draws")
        ),
        "native transition counter crosslinks",
    )
    _require(
        blob["counters"]["checkpoint_loads"] == 1
        and blob["counters"]["checkpoint_files_hashed"] == 1
        and blob["counters"]["preview_calls"] == 31005,
        "native load/preview counter crosslinks",
    )
    descriptor = {
        "schema_version": SERVING_SCHEMA,
        "native_checkpoint_schema": TASK_ALIGNED_SCHEMA,
        "lineage": SOURCE_LINEAGE,
        "source_parent": copy.deepcopy(dict(parent)),
        "source_config": copy.deepcopy(dict(config)),
        "source_task_contract": copy.deepcopy(blob["task_contract"]),
        "input_contract": copy.deepcopy(blob["input_contract"]),
        "global_update": 35613,
        "completed_rollouts": 31005,
        "runtime_seed": blob["runtime_seed"],
        "normalization": {
            "max_frames": 256,
            "max_length": config["max_length"],
            "starvation_max": config["starvation_max"],
        },
        "file_byte_authentication": "required_from_caller",
        "live_compatibility_qualified": False,
        "promotion_eligible": False,
    }
    return {
        "obs_spec": "raster31v3",
        "checkpoint_schema": TASK_ALIGNED_SCHEMA,
        "update_counter": 35613,
        "task_aligned_serving": descriptor,
        "task_aligned_serving_digest": _digest(descriptor),
        "input_contract_digest": _digest(blob["input_contract"]),
        "source_task_contract_digest": _digest(blob["task_contract"]),
        "source_config_digest": _digest(config),
    }


class TaskAlignedRasterNetwork(RasterDuelingNetwork):
    """Unmodified raster parameter layout with the exact native CZ input/Q transform."""

    def __init__(self) -> None:
        super().__init__()
        self.obs_spec = "raster31v3"
        self.q_scale = 0.1
        self.input_transform = copy.deepcopy(INPUT_CONTRACT)

    def _restricted(self, obs: Any, strategic: Any = None, scalars: Any = None) -> tuple:
        tactical, strategic, scalars = self._unpack(obs, strategic, scalars)
        _require(
            tactical.ndim == 4
            and strategic.ndim == 4
            and scalars.ndim == 2
            and tuple(tactical.shape[1:]) == (9, 31, 31)
            and tuple(strategic.shape[1:]) == (3, 25, 25)
            and tuple(scalars.shape[1:]) == (26,)
            and tactical.shape[0] == strategic.shape[0] == scalars.shape[0],
            "raster geometry",
        )
        tac, strat, scal = (torch.zeros_like(x) for x in (tactical, strategic, scalars))
        tac[:, :6] = tactical[:, :6]
        scal[:, [0, 1, 12, 13, 14]] = scalars[:, [0, 1, 12, 13, 14]]
        return tac, strat, scal

    def forward(self, obs: Any, strategic: Any = None, scalars: Any = None) -> torch.Tensor:
        return super().forward(*self._restricted(obs, strategic, scalars)) * 0.1

    def forward_with_activations(
        self, obs: Any, strategic: Any = None, scalars: Any = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        q, activations = super().forward_with_activations(
            *self._restricted(obs, strategic, scalars)
        )
        q = q * 0.1
        for key in ("value", "advantages", "output"):
            activations[key] = activations[key] * 0.1
        return q, activations


def build_task_aligned_network(blob: Mapping[str, Any]) -> tuple[TaskAlignedRasterNetwork, dict]:
    """Validate in-memory full-state structure and copy unchanged weights into inference."""
    metadata = validate_task_aligned_checkpoint(blob)
    with torch.random.fork_rng(devices=[]):
        network = TaskAlignedRasterNetwork()
    state, optimizer = blob["dqn_state_dict"], blob["optimizer_state_dict"]
    named = list(network.named_parameters())
    _require(
        isinstance(state, Mapping)
        and list(state) == [name for name, _ in named]
        and len(named) == 30,
        "network parameter inventory",
    )
    _require(
        isinstance(optimizer, Mapping) and set(optimizer) == {"state", "param_groups"},
        "optimizer structure",
    )
    groups = optimizer["param_groups"]
    _require(
        isinstance(groups, list)
        and len(groups) == 1
        and groups[0].get("params") == list(range(30))
        and groups[0].get("lr") == 0.0005
        and groups[0].get("eps") == 0.00015
        and not groups[0].get("amsgrad"),
        "native Adam group",
    )
    _require(set(optimizer["state"]) == set(range(30)), "native Adam parameter inventory")
    for index, (name, parameter) in enumerate(named):
        tensor = state[name]
        _require(
            isinstance(tensor, torch.Tensor)
            and tensor.shape == parameter.shape
            and tensor.dtype == parameter.dtype
            and bool(torch.isfinite(tensor).all()),
            "network tensor " + name,
        )
        row = optimizer["state"][index]
        _require(set(row) == {"step", "exp_avg", "exp_avg_sq"}, "native Adam state")
        step = row["step"]
        _require(
            isinstance(step, torch.Tensor) and step.numel() == 1 and float(step) == 35613,
            "native Adam age",
        )
        for key in ("exp_avg", "exp_avg_sq"):
            moment = row[key]
            _require(
                isinstance(moment, torch.Tensor)
                and moment.shape == parameter.shape
                and moment.dtype == parameter.dtype
                and bool(torch.isfinite(moment).all()),
                "native Adam moment " + name,
            )
    network.load_state_dict(state, strict=True)
    return network.eval(), metadata
