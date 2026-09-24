"""Prospective profile-boundary tests using fake bytes and synthetic metadata only.

No checkpoint files, models, optimizers or worlds are constructed by these tests.
The deserializer is replaced, so qualification records zero actual checkpoint
loads. Execution remains subject to separate bridge qualification admission.
"""

from __future__ import annotations

import builtins
import copy
import hashlib
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import pytest
import torch

from src.core import config_loader, game_config
from src.core.runtime_contract import EffectiveWorldConfig, canonical_digest
from src.evaluation.protocol import promotion_v2_watch_rect, solo_watch_diagnostic
from src.scripts.tournament_eval import evaluation_profile_for_name
from src.simd_env.eval_engine import validate_v3_checkpoint_for_profile
from tests.test_task_aligned_live_contract import native  # noqa: F401 - shared metadata fixture
from web.backend import session

FAKE_PATH = "/synthetic/task-aligned-profile.pth"
FAKE_BYTES = b"synthetic native metadata envelope; not a torch serialization"


def fake_load(monkeypatch, blob: dict) -> dict[str, int]:
    """Replace all input I/O and deserialization for the exact synthetic path."""
    calls = {"read": 0, "decode": 0}

    def read_bytes(path: Path) -> bytes:
        assert str(path) == FAKE_PATH
        calls["read"] += 1
        return FAKE_BYTES

    def load(source, *, map_location, weights_only):
        assert isinstance(source, BytesIO) and source.getvalue() == FAKE_BYTES
        assert map_location == "cpu" and weights_only is False
        calls["decode"] += 1
        return blob

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    monkeypatch.setattr(torch, "load", load)
    return calls


def declared_profile(blob: dict):
    metadata = session._validate_v3_serving_checkpoint(blob, "a" * 64, FAKE_PATH)
    return promotion_v2_watch_rect(EffectiveWorldConfig(**metadata["effective_world"]))


def test_native_profile_uses_same_immutable_bytes_and_preserves_blob(native, monkeypatch) -> None:
    profile = declared_profile(native)
    calls = fake_load(monkeypatch, native)
    validator = session._validate_v3_serving_checkpoint
    seen = []

    def record(blob, digest, path):
        assert blob is native and path == FAKE_PATH
        seen.append(digest)
        return validator(blob, digest, path)

    monkeypatch.setattr(session, "_validate_v3_serving_checkpoint", record)
    validate_v3_checkpoint_for_profile(FAKE_PATH, profile)
    assert calls == {"read": 1, "decode": 1}
    assert seen == [hashlib.sha256(FAKE_BYTES).hexdigest()]
    assert "effective_world" not in native and "runtime_contract" not in native
    assert profile.world.num_snakes == 6
    assert profile.world.normalization["max_frames"] == 5000
    assert native["parent_config"]["max_frames"] == 256


@pytest.mark.parametrize(
    "difference", ["roster", "world", "normalization", "horizon", "progress", "solo"]
)
def test_native_rejects_request_driven_profile_changes(native, monkeypatch, difference) -> None:
    profile = declared_profile(native)
    if difference == "roster":
        profile = promotion_v2_watch_rect(replace(profile.world, num_snakes=2))
    elif difference == "world":
        profile = promotion_v2_watch_rect(replace(profile.world, initial_food=299))
    elif difference == "normalization":
        normalization = dict(profile.world.normalization, max_frames=256)
        profile = promotion_v2_watch_rect(replace(profile.world, normalization=normalization))
    elif difference == "horizon":
        profile = replace(profile, scored_horizon=3000)
    elif difference == "progress":
        profile = replace(profile, observation_progress_horizon=256)
    else:
        profile = solo_watch_diagnostic(replace(profile.world, num_snakes=1))
    fake_load(monkeypatch, native)
    with pytest.raises(ValueError, match="exact declared promotion-v2 deployment"):
        validate_v3_checkpoint_for_profile(FAKE_PATH, profile)


def test_unknown_native_schema_does_not_fall_through(native, monkeypatch) -> None:
    profile = declared_profile(native)
    malformed = copy.deepcopy(native)
    malformed["schema"] = "task-aligned-cz-full-state/v999"
    fake_load(monkeypatch, malformed)
    with pytest.raises(ValueError, match="unsupported native schema"):
        validate_v3_checkpoint_for_profile(FAKE_PATH, profile)


def test_native_contract_tampering_is_not_repaired_from_request(native, monkeypatch) -> None:
    profile = declared_profile(native)
    malformed = copy.deepcopy(native)
    malformed["task_contract"]["hero_respawn"] = True
    fake_load(monkeypatch, malformed)
    with pytest.raises(ValueError, match="source task contract"):
        validate_v3_checkpoint_for_profile(FAKE_PATH, profile)


def test_stock_missing_descriptor_still_fails_stock_validation(native, monkeypatch) -> None:
    profile = declared_profile(native)
    fake_load(monkeypatch, {"obs_contract_digest": "incorrect"})
    with pytest.raises(ValueError, match="observation contract does not match evaluator"):
        validate_v3_checkpoint_for_profile(FAKE_PATH, profile)


def test_public_yaml_profile_matches_native_deployment_descriptor(native, monkeypatch) -> None:
    """One real YAML read; one fake checkpoint read/decode; no network/world/forward.

    This adds one native fixture (one six-element zero tensor) and two metadata
    validator calls. Descriptor digests intentionally distinguish ints/floats;
    plain Python mapping equality alone misses that deployment boundary.
    """
    path = Path(__file__).resolve().parents[1] / (
        "research/task_aligned_challenger_20260924/deployment.yaml"
    )
    config_reads = []
    real_open = builtins.open

    def tracked_open(source, *args, **kwargs):
        assert Path(source) == path
        config_reads.append(str(source))
        return real_open(source, *args, **kwargs)

    # Restore the exact prior configuration even when a regression assertion fails.
    monkeypatch.setattr(game_config, "_current_config", game_config._current_config)
    monkeypatch.setattr(config_loader, "open", tracked_open, raising=False)
    config_loader.load_and_initialize_config(str(path))
    profile = evaluation_profile_for_name("promotion-v2-watch-rect", 5000)
    calls = fake_load(monkeypatch, native)
    actual_validator = session._validate_v3_serving_checkpoint
    validations = []

    def tracked_validate(blob, digest, source):
        validations.append(source)
        return actual_validator(blob, digest, source)

    monkeypatch.setattr(session, "_validate_v3_serving_checkpoint", tracked_validate)
    metadata = session._validate_v3_serving_checkpoint(native, "a" * 64, FAKE_PATH)
    derived = promotion_v2_watch_rect(EffectiveWorldConfig(**metadata["effective_world"]))
    assert profile.descriptor() == derived.descriptor()
    assert profile.digest == derived.digest
    assert profile.world.digest == metadata["effective_world_digest"]
    assert canonical_digest(profile.descriptor()) == canonical_digest(derived.descriptor())
    assert profile.world.initial_food == 300 and profile.world.max_capacity == 10400
    assert profile.world.kill_scale == 0.3 and profile.world.death_value == -3.0
    assert all(type(value) is float for value in profile.world.normalization.values())
    assert all(
        type(value) is float for value in metadata["effective_world"]["normalization"].values()
    )
    validate_v3_checkpoint_for_profile(FAKE_PATH, profile)
    assert config_reads == [str(path)]
    assert calls == {"read": 1, "decode": 1}
    assert validations == [FAKE_PATH, FAKE_PATH]
    assert native["parent_config"]["max_frames"] == 256
    assert "effective_world" not in native
