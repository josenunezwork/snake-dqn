"""Synthetic contract tests for the strict-promotion declaration boundary."""

from __future__ import annotations

import hashlib
import json

import pytest

from src.scripts.eval_cli import (STRICT_PROMOTION_REQUEST_VERSION,
                                  STRICT_SERVING_READINESS_VERSION,
                                  StrictPromotionError,
                                  build_strict_final_receipt,
                                  preflight_strict_promotion_request,
                                  validate_e0_input_receipt,
                                  write_strict_final_receipt)
from src.scripts.eval_stats import strict_promotion_decision


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _request(tmp_path):
    candidate, incumbent, first, second = (
        _digest(x) for x in ("candidate", "incumbent", "one", "two")
    )
    sources = {"src/scripts/tournament_eval.py": _digest("source")}
    closure = hashlib.sha256(
        json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    descriptor = {
        "name": "promotion-v2-watch-rect",
        "evaluator_version": "promotion-v2-evaluator/v1",
        "world": {
            "width": 800,
            "height": 600,
            "segment_size": 20,
            "wall_thickness": 20,
            "arena_type": "rectangular",
            "mechanics_version": 2,
            "num_snakes": 6,
            "max_frames": 5000,
            "initial_food": 5,
            "max_food": 10,
            "min_boost_length": 5,
            "boost_length_cost_frames": 5,
            "frame_rate": 1,
            "max_length": 100,
            "starvation_max_frames": 500,
            "arena_radius": 400,
            "arena_center_x": 400,
            "arena_center_y": 300,
            "max_capacity": 400,
            "kill_scale": 0.0,
            "death_value": 0.0,
            "normalization": {"max_frames": 5000, "starvation_max": 500, "max_length": 100},
        },
        "world_digest": _digest("world"),
        "runtime": {
            "mode": "watch",
            "training": False,
            "respawn": True,
            "hero_terminal": True,
            "population_floor": False,
            "reset_strategy": "manual",
        },
        "runtime_digest": _digest("runtime"),
        "scored_horizon": 5000,
        "observation_progress_horizon": 5000,
        "metric_version": "logical-mass/v1",
        "anchor_version": "scripted-anchor/v1",
        "learn": False,
        "legacy_diagnostic": False,
    }
    descriptor["world_digest"] = hashlib.sha256(
        json.dumps(descriptor["world"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    descriptor["runtime_digest"] = hashlib.sha256(
        json.dumps(descriptor["runtime"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    profile = hashlib.sha256(
        json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    e0 = tmp_path / "e0.json"
    e0.write_text('{"artifact_version":"evaluation-input-snapshot-v1"}\n')
    final_seeds = list(range(1000, 1040))
    rosters = []
    for mix in ("frozen", "scripted", "mixed"):
        for index, seed in enumerate(final_seeds):
            rosters.append(
                {
                    "mix": mix,
                    "seed": seed,
                    "opponent_sha256s": [first, second][index % 2 : index % 2 + 1] * 2,
                }
            )
    # Alternating pairs preserve two slots and make each identity occur equally often.
    for roster in rosters:
        if roster["opponent_sha256s"][0] == first:
            roster["opponent_sha256s"] = [first, first]
        else:
            roster["opponent_sha256s"] = [second, second]
    return {
        "schema_version": STRICT_PROMOTION_REQUEST_VERSION,
        "candidate": {"sha256": candidate},
        "incumbent": {"sha256": incumbent},
        "opponents": [{"sha256": first}, {"sha256": second}],
        "evaluator_source": {"clean": True, "closure_sha256": closure, "sources": sources},
        "profile": {"descriptor": descriptor, "sha256": profile},
        "mixes": ["frozen", "scripted", "mixed"],
        "seed_namespaces": {
            "pilot": [1],
            "training": [2],
            "development": [3],
            "shakedown": [4],
            "final": final_seeds,
            "serving": [5],
        },
        "pilot": {
            "method_version": "paired-delta-pilot/v1",
            "required_final_worlds": 40,
            "mde": 1.0,
            "power": 0.8,
            "alpha": 0.05,
        },
        "calibration": {
            "source": {"reference_sha256": _digest("calibration")},
            "absolute_delta_ni": 0.1,
        },
        "behavioral_bands": [
            {"probe": "food", "lower": 0.1, "upper": 0.9, "calibration": {"artifact": "prior"}}
        ],
        "serving_readiness": {
            "schema_version": STRICT_SERVING_READINESS_VERSION,
            "status": "passed",
            "candidate_sha256": candidate,
            "profile_sha256": profile,
            "episodes": 50,
            "episode_receipts": [{"episode": i, "status": "passed"} for i in range(50)],
        },
        "e0_input_receipt": {"sha256": hashlib.sha256(e0.read_bytes()).hexdigest()},
        "materialized_rosters": rosters,
    }, e0


def _statistics(request, passes=True):
    if passes:
        return {
            "rule_version": "strict-promotion-stats/v1",
            "results": strict_promotion_decision(
                {mix: [1.0] * 40 for mix in request["mixes"]},
                scripted_mix="scripted",
                absolute_delta_ni=0.1,
            ),
        }
    mixes = request["mixes"]
    return {
        "rule_version": "strict-promotion-stats/v1",
        "results": {
            "decision_method": "strict-promotion-v1",
            "valid": True,
            "passes": passes,
            "superiority": {
                "valid": True,
                "passes": passes,
                "mix_order": mixes,
                "per_mix": {mix: {} for mix in mixes},
                "adjusted_p_values": {mix: 0.01 for mix in mixes},
                "successful_mixes": mixes[:2],
            },
            "scripted_noninferiority": {
                "valid": True,
                "passes": passes,
                "absolute_delta_ni": 0.1,
                "lower_bound": 0.0,
            },
            "descriptive_combined_ci95": {},
        },
    }


def test_synthetic_complete_request_has_a_valid_path_and_binds_e0_bytes(tmp_path):
    request, e0 = _request(tmp_path)
    assert preflight_strict_promotion_request(request) is request
    assert (
        validate_e0_input_receipt(e0, request)["artifact_version"] == "evaluation-input-snapshot-v1"
    )
    receipt = build_strict_final_receipt(
        request, {"raw_world_artifact_sha256": _digest("raw"), "statistics": _statistics(request)}
    )
    assert receipt["strict_authority"] is True


@pytest.mark.parametrize(
    "mutator",
    [
        lambda request: request["behavioral_bands"][0].update(calibration=None),
        lambda request: request["opponents"].__setitem__(1, request["opponents"][0]),
        lambda request: request["seed_namespaces"].__setitem__("final", list(range(39))),
    ],
)
def test_missing_readiness_inputs_never_get_a_vacuous_pass(tmp_path, mutator):
    request, _ = _request(tmp_path)
    mutator(request)
    with pytest.raises(StrictPromotionError):
        preflight_strict_promotion_request(request)


def test_legacy_or_single_spotcheck_readiness_is_rejected(tmp_path):
    request, _ = _request(tmp_path)
    request["serving_readiness"] = {"checkpoint": "old", "frames_requested": 10}
    with pytest.raises(StrictPromotionError, match="serving_readiness"):
        preflight_strict_promotion_request(request)


def test_final_receipt_derives_no_authority_from_a_caller_boolean(tmp_path):
    request, _ = _request(tmp_path)
    result = {
        "raw_world_artifact_sha256": _digest("raw"),
        "statistics": _statistics(request, passes=False),
    }
    assert build_strict_final_receipt(request, result)["strict_authority"] is False


def test_final_receipt_is_atomic_and_never_overwrites(tmp_path):
    request, _ = _request(tmp_path)
    result = {"raw_world_artifact_sha256": _digest("raw"), "statistics": _statistics(request)}
    path = tmp_path / "final.json"
    write_strict_final_receipt(path, request, result)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_strict_final_receipt(path, request, result)
    assert path.read_bytes() == original
