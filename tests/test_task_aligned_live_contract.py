"""Prospective synthetic backend/strict contract qualification; no historical data.

These metadata fixtures instantiate no network, optimizer, world or policy. They
exercise only the new branch; existing stock raster qualification remains needed.
Do not execute outside the separately admitted bridge qualification.
"""

from __future__ import annotations

import copy
import hashlib
import json

import pytest
import torch

from src.core.runtime_contract import EffectiveWorldConfig, RuntimeModeContract, canonical_digest
from src.evaluation.protocol import promotion_v2_watch_rect
from src.evaluation.strict_promotion import (
    StrictPromotionArtifactError,
    _candidate_checkpoint_contracts,
    _serving_contract,
)
from src.model.obs_spec import RASTER31V3_CONTRACT
from src.model.task_aligned_network import (
    INPUT_CONTRACT,
    REQUIRED_SOURCE_CONFIG,
    SOURCE_PARENT_SHA256,
    TASK_CONTRACT,
)
from web.backend.session import (
    TASK_ALIGNED_LIVE_CONTRACT,
    V3_ACTION_MASK_CONTRACT,
    _deployment_target_manifest,
    _validate_v3_serving_checkpoint,
)


@pytest.fixture
def native() -> dict:
    """Minimal metadata-boundary envelope; tensor-layout tests live separately."""
    return {
        "schema": "task-aligned-cz-full-state/v1",
        "parent": {
            "seed": 2026096102,
            "mark": 4608,
            "agent_steps": 1175746,
            "sha256": SOURCE_PARENT_SHA256,
            "path": "synthetic.pth",
            "network_state_digest": "a" * 64,
            "optimizer_state_digest": "b" * 64,
            "report_sha256": "c" * 64,
        },
        "input_contract": copy.deepcopy(INPUT_CONTRACT),
        "q_scale": 0.1,
        "dqn_state_dict": {"advantage_stream.2.weight": torch.zeros(6, 1)},
        "optimizer_state_dict": {},
        "update_counter": 35613,
        "agent_steps": 9100984,
        "action_collapse_streak": 0,
        "action_collapse_evidence_samples": 0,
        "action_collapse_raw_action_mode": None,
        "parent_config": copy.deepcopy(REQUIRED_SOURCE_CONFIG),
        "task_contract": copy.deepcopy(TASK_CONTRACT),
        "runtime_seed": 9001,
        "planned_rollouts": 31005,
        "completed_rollouts": 31005,
        "per_profile": {
            "solo": {"rollouts": 6201, "hero_transitions": 1586569},
            "s2": {"rollouts": 12402, "hero_transitions": 3171139},
            "s6": {"rollouts": 12402, "hero_transitions": 3167530},
        },
        "runtime_episode_counts": {p: [1] * 16 for p in ("solo", "s2", "s6")},
        "counters": {
            "native_frames": 7925238,
            "hero_transitions": 7925238,
            "sampled_transition_draws": 7925238,
            "opponent_transitions": 19008789,
            "model_forwards": 558090,
            "model_forward_rows": 16370640,
            "checkpoint_loads": 1,
            "checkpoint_files_hashed": 1,
            "optimizer_updates": 31005,
            "completed_rollouts": 31005,
            "preview_calls": 31005,
            "episode_starts": 8332,
        },
        "restorable_environment_state": False,
        "resume_semantics": "full-learner-state-fresh-runtime-not-exact-resume",
        "promotion_eligible": False,
    }


def contract_pair(metadata: dict) -> tuple[dict, dict]:
    world = EffectiveWorldConfig(**metadata["effective_world"])
    profile = promotion_v2_watch_rect(world)
    lifecycle = metadata["_validated_lifecycle_fields"]
    candidate = {
        "model_head_digest": metadata["model_head_digest"],
        "run_provenance_digest": metadata["run_provenance_digest"],
        "effective_world_digest": world.digest,
        "source_runtime": {
            "descriptor": metadata["runtime_contract"],
            "digest": metadata["runtime_contract_digest"],
        },
        "episode_lifecycle": {
            "descriptor": lifecycle["episode_lifecycle_contract"],
            "digest": lifecycle["episode_lifecycle_contract_digest"],
            "compatibility": lifecycle["episode_lifecycle_compatibility"],
        },
        "policy_source": {
            "descriptor": lifecycle["policy_source_contract"],
            "digest": lifecycle["policy_source_contract_digest"],
        },
    }
    contract = {
        "observation": {
            "descriptor": RASTER31V3_CONTRACT.semantic_dict(),
            "digest": RASTER31V3_CONTRACT.digest,
        },
        "action": {
            "descriptor": V3_ACTION_MASK_CONTRACT,
            "digest": canonical_digest(V3_ACTION_MASK_CONTRACT),
        },
        "deployment_profile_digest": profile.digest,
        "source_closure_sha256": "d" * 64,
        "candidate_contracts": candidate,
        "plan": {
            "schema_version": "strict-serving-plan/v1",
            "frame_limit": 5000,
            "watch_completion": "external-horizon",
            "play_completion": "human-terminal-or-external-horizon",
            "episodes": [
                {"episode_id": str(i), "serving_seed": i, "mode": "watch" if i == 0 else "play"}
                for i in range(50)
            ],
        },
    }
    request = {
        "profile": {"descriptor": profile.descriptor(), "digest": profile.digest},
        "evaluator_source": {"closure_sha256": "d" * 64},
        "seed_namespaces": {"serving": list(range(50))},
    }
    return json.loads(json.dumps(contract)), json.loads(json.dumps(request))


def test_source_lifecycle_and_deployment_are_distinct(native: dict) -> None:
    metadata = _validate_v3_serving_checkpoint(native, "e" * 64, "synthetic.pth")
    runtime = metadata["runtime_contract"]
    assert runtime["mode"] == "task_aligned_watch_train"
    assert runtime["training"] is False and runtime["respawn"] is True
    assert runtime["hero_terminal"] is True and runtime["population_floor"] is False
    assert metadata["model_head"]["q_scale"] == 0.1
    assert "runtime_contract" not in native and "effective_world" not in native
    world = EffectiveWorldConfig(**metadata["effective_world"])
    assert world.num_snakes == 6 and world.normalization["max_frames"] == 5000
    assert world.max_capacity == 10400
    manifest = _deployment_target_manifest(
        world,
        RuntimeModeContract(**runtime),
        "e" * 64,
        "watch",
        lifecycle_fields=metadata["_validated_lifecycle_fields"],
    )
    assert manifest["source_world"]["schema"] == "task-aligned-mixed-source-worlds/v1"
    assert manifest["source_normalization"]["max_frames"] == 256
    assert manifest["deployed_normalization"]["max_frames"] == 5000
    assert manifest["source_world"]["source_config"]["frame_rate"] == 1
    assert manifest["deployed_world"]["frame_rate"] == 1
    assert "frame_rate" not in manifest["distribution_differences"]
    storage = manifest["distribution_differences"]["storage_adapter"]
    assert storage["source_configured_max_capacity"] == 400
    assert storage["source_allocated_body_capacity"] == 2448
    assert storage["declared_evaluation_profile_capacity"] == 10400
    difference = manifest["distribution_differences"]["task_aligned"]
    assert difference["source_rosters"] == {"solo": 1, "s2": 2, "s6": 6}
    assert difference["raw_observation_byte_parity_claim"] is False
    assert difference["qualification_claim"] is False


def test_strict_contract_accepts_honest_branch_but_rejects_stock_claim(native: dict) -> None:
    metadata = _validate_v3_serving_checkpoint(native, "e" * 64, "synthetic.pth")
    contract, request = contract_pair(metadata)
    assert _serving_contract(contract, request) == contract
    runtime = contract["candidate_contracts"]["source_runtime"]
    runtime["descriptor"]["mode"] = "pqn_train"
    runtime["descriptor"]["training"] = True
    runtime["digest"] = canonical_digest(runtime["descriptor"])
    with pytest.raises(StrictPromotionArtifactError):
        _serving_contract(contract, request)


@pytest.mark.parametrize("mutation", ["lifecycle", "inputs", "schema", "economics", "actions"])
def test_incompatible_native_contract_fails_closed(native: dict, mutation: str) -> None:
    if mutation == "lifecycle":
        native["task_contract"]["sim_train_mode"] = True
    elif mutation == "inputs":
        native["input_contract"]["kept_scalar_indices"].append(5)
    elif mutation == "schema":
        native["schema"] = "task-aligned-cz-full-state/v999"
    elif mutation == "economics":
        native["parent_config"]["kill_scale"] = 0.5
    else:
        native["dqn_state_dict"]["advantage_stream.2.weight"] = torch.zeros(5, 1)
    with pytest.raises(ValueError):
        _validate_v3_serving_checkpoint(native, "e" * 64, "synthetic.pth")


def test_task_branch_does_not_admit_arbitrary_missing_stock_metadata() -> None:
    with pytest.raises(ValueError):
        _validate_v3_serving_checkpoint({"obs_spec": "raster31v3"}, "e" * 64, "synthetic.pth")


def test_deployment_normalizer_drift_is_rejected(native: dict) -> None:
    metadata = _validate_v3_serving_checkpoint(native, "e" * 64, "synthetic.pth")
    fields = metadata["_validated_lifecycle_fields"]
    assert fields["episode_lifecycle_compatibility"]["schema_version"] == TASK_ALIGNED_LIVE_CONTRACT
    world = dict(metadata["effective_world"])
    world["normalization"] = {**world["normalization"], "max_frames": 256}
    with pytest.raises(ValueError):
        _deployment_target_manifest(
            EffectiveWorldConfig(**world),
            RuntimeModeContract(**metadata["runtime_contract"]),
            "e" * 64,
            "watch",
            lifecycle_fields=fields,
        )


@pytest.mark.parametrize("mutation", ["horizon", "mask", "roster"])
def test_custom_branch_preserves_fixed_strict_gates(native: dict, mutation: str) -> None:
    metadata = _validate_v3_serving_checkpoint(native, "e" * 64, "synthetic.pth")
    contract, request = contract_pair(metadata)
    if mutation == "horizon":
        contract["plan"]["frame_limit"] = 3000
    elif mutation == "mask":
        contract["action"]["descriptor"]["action_count"] = 3
        contract["action"]["digest"] = canonical_digest(contract["action"]["descriptor"])
    else:
        request["profile"]["descriptor"]["world"]["num_snakes"] = 2
    with pytest.raises(StrictPromotionArtifactError):
        _serving_contract(contract, request)


def test_strict_candidate_derives_contract_from_actual_synthetic_bytes(
    native: dict, tmp_path
) -> None:
    """One new disposable serialization/load; never an historical checkpoint."""
    path = tmp_path / "synthetic-native.pth"
    torch.save(native, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = _validate_v3_serving_checkpoint(native, digest, str(path))
    contract, request = contract_pair(metadata)
    request.update(candidate={"sha256": digest}, serving_contract=contract)
    _candidate_checkpoint_contracts(path, request)
    forged = copy.deepcopy(request)
    candidate = forged["serving_contract"]["candidate_contracts"]
    policy = candidate["policy_source"]
    claimed_source = policy["descriptor"]["descriptor"]
    claimed_source["source_parent"]["path"] = "coherently-forged-parent.pth"
    policy["descriptor"]["descriptor_digest"] = canonical_digest(claimed_source)
    policy["digest"] = canonical_digest(policy["descriptor"])
    candidate["run_provenance_digest"] = policy["digest"]
    candidate["episode_lifecycle"]["compatibility"]["source_descriptor"] = copy.deepcopy(
        claimed_source
    )
    _serving_contract(forged["serving_contract"], forged)
    with pytest.raises(StrictPromotionArtifactError, match="contracts differ"):
        _candidate_checkpoint_contracts(path, forged)
    # A fully coherent request claim still cannot replace the candidate's bytes.
    request["candidate"]["sha256"] = "0" * 64
    with pytest.raises(StrictPromotionArtifactError, match="bytes changed"):
        _candidate_checkpoint_contracts(path, request)
