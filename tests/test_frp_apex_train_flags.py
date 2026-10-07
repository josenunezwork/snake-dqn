"""apex_train opt-in run controls (FRP-v2): replay-ratio cap, marks, stop file, summaries.

Training is fatal in this file: the buffer process and actor spawning raise, so every
``train_apex`` call here must fail its validation before any process could start.
"""

from __future__ import annotations

import json

import pytest
import torch

from src.scripts import apex_train as at


@pytest.fixture(autouse=True)
def training_fatal(monkeypatch):
    from src.core import game_config
    from src.training import apex_actor, apex_buffer

    def boom(*_args, **_kwargs):
        raise AssertionError("a training process was started in a unit test")

    monkeypatch.setattr(apex_buffer, "BufferProcess", boom)
    monkeypatch.setattr(apex_actor, "spawn_actors", boom)
    previous = game_config._current_config
    yield
    game_config._current_config = previous


def test_replay_ratio_gate():
    assert at.replay_ratio_allows_update(0, 256, 10_000, None)
    assert at.replay_ratio_allows_update(624, 256, 10_000, 16.0)  # 625*256 = 160000
    assert not at.replay_ratio_allows_update(625, 256, 10_000, 16.0)
    assert not at.replay_ratio_allows_update(0, 256, None, 16.0)  # unknown -> fail closed
    assert not at.replay_ratio_allows_update(0, 256, 0, 16.0)


def test_parse_save_at_updates():
    assert at.parse_save_at_updates("60000,0, 15000,30000") == (0, 15000, 30000, 60000)
    assert at.parse_save_at_updates(None) == ()
    assert at.parse_save_at_updates([5, 1]) == (1, 5)
    for bad in ("1,1", "-1", "1.5", "x"):
        with pytest.raises(ValueError):
            at.parse_save_at_updates(bad)


def _contract_config():
    return {"input_size": 61, "hidden_size": 512, "output_size": 6, "n_step": 3, "gamma": 0.99}


def test_mark_checkpoint_is_write_once_and_loads_for_eval(tmp_path):
    from src.model.apex_network import ApexNetwork
    from src.scripts.tournament_eval import build_policy_from_checkpoint, checkpoint_obs_spec

    net = ApexNetwork(61, 512, 6)
    learner_state = {
        "dqn_state_dict": net.state_dict(),
        "target_dqn_state_dict": net.state_dict(),
        "optimizer_state_dict": {},
        "step_count": 15000,
        "update_version": 15000,
    }
    state = at.build_mark_checkpoint_state(
        learner_state,
        mark=15000,
        apex_checkpoint_config=_contract_config(),
        seed_manifest={"effective_seed": 1},
        resume_mode="weights-only",
        resume_parent=None,
        gate_world_spec={"horizon": 5000},
        checkpoint_metadata={"arm": "C"},
    )
    assert state["policy_type"] == "apex" and state["mark_learner_updates"] == 15000
    path = tmp_path / at.MARK_CHECKPOINT_PREFIX
    target = str(tmp_path / "apex_mark_u15000.pth")
    sha = at.write_once_checkpoint(target, state)
    assert (tmp_path / "apex_mark_u15000.pth.sha256").read_text().split()[0] == sha
    with pytest.raises(FileExistsError):
        at.write_once_checkpoint(target, state)
    assert checkpoint_obs_spec(target) == "vector61"
    policy = build_policy_from_checkpoint(target)
    probe = torch.randn(4, 61)
    with torch.no_grad():
        assert torch.equal(policy.dqn(probe), net(probe))
    assert not list(tmp_path.glob(".apex-mark-*"))
    del path


def test_stop_file_and_summary_writer(tmp_path):
    stop = tmp_path / "STOP"
    assert not at.stop_file_requested(str(stop)) and not at.stop_file_requested(None)
    stop.write_text("x")
    assert at.stop_file_requested(str(stop))
    out = tmp_path / "summary.json"
    at.write_run_summary(str(out), {"a": float("nan"), "b": [1.0, float("inf")]})
    assert json.loads(out.read_text()) == {"a": None, "b": [1.0, None]}
    with pytest.raises(FileExistsError):
        at.write_run_summary(str(out), {})


def test_summarize_gate_world_actor_stats():
    from src.training.gate_world import empty_gate_stats

    rows = []
    for actor_id, (frames, deaths) in enumerate(((1000, 1), (3000, 0))):
        stats = empty_gate_stats()
        stats["hero_frames"], stats["hero_deaths"] = frames, deaths
        stats["frames_by_mass_band"]["0"] = frames
        rows.append({"actor_id": actor_id, "epsilon": 0.1 / (actor_id + 1), "gate_world": stats})
    rows.append({"actor_id": 9})  # a non-gate actor row is ignored
    summary = at.summarize_gate_world_actor_stats(rows)
    assert summary["actors"] == 2
    assert summary["hazard"]["hazard_per_1k_frames"] == pytest.approx(0.25)
    assert [r["actor_id"] for r in summary["per_actor"]] == [0, 1]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"max_replay_ratio": 0.0}, "max_replay_ratio"),
        ({"learning_off": True}, "learning_off needs"),
        (
            {"learning_off": True, "max_environment_transitions": 10, "save_at_updates": [5]},
            "learning_off cannot",
        ),
        ({"save_at_updates": [0, 50], "max_learner_updates": 40, "total_steps": 40}, "exceed"),
    ],
)
def test_train_apex_rejects_bad_run_controls_before_starting(kwargs, match):
    with pytest.raises(ValueError, match=match):
        at.train_apex(**{"num_actors": 1, "total_steps": 100, **kwargs})


def test_train_apex_gate_world_requires_the_deployment_world(tmp_path):
    from research.frp_v2_20261004 import spec

    gate = {
        "schema": "apex-gate-world/v1",
        "horizon": 50,
        "pool": [list(row) for row in spec.pool_paths()],
        "seed_domain": "d",
        "seed_purpose": "p/actor{actor_id}",
        "profile_digest": spec.PROFILE_DIGEST,
    }
    # The arm config keeps apex.actor_board_scale at its training default (0.2): refused.
    with pytest.raises(ValueError, match="deployment world"):
        at.train_apex(
            num_actors=1,
            total_steps=10,
            config_path=str(spec.ARM_CONFIGS["C"]),
            gate_world_spec=gate,
            checkpoint_dir=str(tmp_path / "ckpt"),
            log_dir=str(tmp_path / "tb"),
        )


def test_run_summary_must_not_exist(tmp_path):
    existing = tmp_path / "s.json"
    existing.write_text("{}")
    with pytest.raises(FileExistsError):
        at.train_apex(num_actors=1, total_steps=10, run_summary_out=str(existing))
