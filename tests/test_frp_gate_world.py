"""Gate-world actor seams (FRP-v2): spec, seed stream, roster rotation, veto-routed
exploration and the actor's hero-only episode loop.

Every episode runner is fatal here except the one tiny opt-in integration test, which plays
real gate-world frames only with ``FRP_TINY_ROLLOUT=1`` (it holds no slot lock itself: run it
only from a context that does).
"""

from __future__ import annotations

import json
import os
import queue
import random
import threading
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from research.apex_safety_20260926 import dev_screen
from research.frp_v2_20261004.fidelity import RecordingClient, expected_rows
from src.training import gate_world as gw

POOL = tuple((f"/tmp/pool-{i}.pth", f"{i:064x}") for i in range(4))


@pytest.fixture(autouse=True)
def runners_fatal(monkeypatch, request):
    if request.node.get_closest_marker("integration"):
        return
    from src.scripts import tournament_eval
    from src.simd_env import eval_engine

    def boom(*_args, **_kwargs):
        raise AssertionError("an episode runner was called in a unit test")

    monkeypatch.setattr(tournament_eval, "rollout", boom)
    monkeypatch.setattr(eval_engine, "run_simd_eval", boom)
    monkeypatch.setattr(gw, "build_gate_episode", boom)


def spec_dict(**overrides: Any) -> Dict[str, Any]:
    base = gw.GateWorldSpec(
        horizon=6, pool=POOL, seed_domain="d", seed_purpose="p/actor{actor_id}"
    ).to_dict()
    base.update(overrides)
    return base


# ----------------------------------------------------------------- spec and streams
def test_uint32_seed_matches_dev_screen():
    for i in range(20):
        assert gw.uint32_seed("a-b-v1", "seed3/actor2", i) == dev_screen.uint32_seed(
            "a-b-v1", "seed3/actor2", i
        )


def test_frozen_roster_matches_strict_frozen_mix():
    seeds = dev_screen.screen_seeds(8, "frp-test-v1", "worlds")
    rows = [r for r in dev_screen._design_rows(seeds) if r["mix"] == "frozen"]
    pool = [sha for _, sha in dev_screen.POOL]
    for index, row in enumerate(rows):
        assert gw.frozen_roster(pool, index, 5) == [s["member_sha256"] for s in row["slots"]]


def test_spec_round_trip_and_validation():
    raw = spec_dict()
    spec = gw.GateWorldSpec.from_mapping(json.loads(json.dumps(raw)))
    assert spec.to_dict() == raw
    assert spec.purpose_for(3) == "p/actor3"
    with pytest.raises(ValueError):
        gw.GateWorldSpec.from_mapping({**raw, "surprise": 1})
    with pytest.raises(ValueError):
        gw.GateWorldSpec.from_mapping({**raw, "veto": "v7"})
    with pytest.raises(ValueError):
        gw.GateWorldSpec.from_mapping({**raw, "veto": None})  # explore_through_veto needs one
    with pytest.raises(ValueError):
        gw.GateWorldSpec.from_mapping({**raw, "excluded_seeds_path": "/x"})
    with pytest.raises(ValueError):
        gw.GateWorldSpec.from_mapping({**raw, "horizon": 0})
    with pytest.raises(ValueError):
        gw.GateWorldSpec.from_mapping({**raw, "schema": "other"})


def test_seed_stream_skips_excluded_and_counts():
    first = [gw.uint32_seed("d", "p", i) for i in range(5)]
    stream = gw.WorldSeedStream("d", "p", frozenset({first[0], first[2]}))
    assert [stream.next() for _ in range(3)] == [(first[1], 1), (first[3], 3), (first[4], 4)]
    assert stream.skipped == 2 and stream.issued == 3
    tight = gw.WorldSeedStream("d", "p", frozenset(first[:3]), max_skips=2)
    with pytest.raises(RuntimeError):
        tight.next()


def test_excluded_seeds_file_is_sha_pinned(tmp_path):
    path = tmp_path / "ex.json"
    path.write_text(json.dumps([3, 1, 2]))
    good = gw.GateWorldSpec.from_mapping(
        spec_dict(excluded_seeds_path=str(path), excluded_seeds_sha256=gw.sha256_file(path))
    )
    assert gw.load_excluded_seeds(good) == frozenset({1, 2, 3})
    bad = gw.GateWorldSpec.from_mapping(
        spec_dict(excluded_seeds_path=str(path), excluded_seeds_sha256="0" * 64)
    )
    with pytest.raises(ValueError):
        gw.load_excluded_seeds(bad)


def test_stats_merge_and_hazard():
    a, b = gw.empty_gate_stats(), gw.empty_gate_stats()
    a["hero_frames"], a["hero_deaths"], a["max_mass"] = 1000, 1, 450
    a["frames_by_mass_band"]["400"] = 300
    a["frames_by_mass_band"]["0"] = 700
    b["hero_frames"], b["hero_deaths"], b["max_mass"] = 1000, 0, 900
    b["frames_by_mass_band"]["500"] = 200
    b["frames_by_mass_band"]["700"] = 100
    b["frames_by_mass_band"]["0"] = 700
    b["deaths_by_mass_band"]["700"] = 0
    a["deaths_by_mass_band"]["400"] = 1
    merged = gw.merge_gate_stats([a, b])
    assert merged["hero_frames"] == 2000 and merged["max_mass"] == 900
    hazard = gw.hazard_summary(merged)
    assert hazard["hazard_per_1k_frames"] == pytest.approx(0.5)
    assert hazard["share_frames_mass_ge_400"] == pytest.approx(600 / 2000)
    assert hazard["frames_mass_ge_500"] == 300 and hazard["deaths_mass_ge_500"] == 0
    assert gw.mass_band(399) == "200" and gw.mass_band(400) == "400" and gw.mass_band(5) == "0"


# ----------------------------------------------------------------- veto-routed exploration
class StubVeto:
    def __init__(self, result: int) -> None:
        self.result = int(result)
        self.calls: List[tuple] = []

    def apply(self, snake, others, q_values, mask, base):
        self.calls.append((int(base), [bool(x) for x in mask.tolist()]))
        return self.result if bool(mask[self.result]) else int(base)


def make_snake():
    from src.core.game_config import GameConfig
    from src.game.ai_snake import AISnake
    from src.training.apex_policy import ApexPolicy

    policy = ApexPolicy(GameConfig.INPUT_SIZE, 32, 6, training=False, device=torch.device("cpu"))
    snake = AISnake(0, (255, 0, 0), (400, 300), 10, 800, 600, policy=policy)
    snake.actor_epsilon = 1.0  # always explore
    return snake


@pytest.mark.parametrize("routed", [False, True])
def test_exploration_routes_through_veto_only_when_opted_in(routed):
    random.seed(1)
    snake = make_snake()
    veto = StubVeto(result=1)
    snake.safety_veto = veto
    snake.veto_filter_exploration = routed
    snake.update([snake], [(100, 100)])
    if routed:
        assert len(veto.calls) == 1
        assert snake._pre_collision_action == 1
        counts = snake.explore_veto_counts
        assert counts["explore_decisions"] == counts["routed"] == 1
    else:
        assert veto.calls == []
        assert snake.explore_veto_counts["explore_decisions"] == 0


def test_default_snake_has_routing_off():
    snake = make_snake()
    assert snake.veto_filter_exploration is False and snake.safety_veto is None


# ----------------------------------------------------------------- actor episode loop
class FakeHero:
    def __init__(self, script: List[Dict[str, Any]]) -> None:
        self.script = script
        self.is_alive = True
        self.id = 0
        self.mass = 10
        self.last_transition_frame = None
        self.explore_veto_counts = {"explore_decisions": 2, "routed": 2}

    def _logical_length(self) -> int:
        return self.mass


class FakeEpisode:
    def __init__(self, script):
        self.hero = FakeHero(script)
        self.game_state = SimpleNamespace(frame=0, frame_death_causes={})
        self.veto = None


def fake_step(episode):
    gs, hero = episode.game_state, episode.hero
    gs.frame += 1
    row = hero.script[gs.frame - 1]
    hero.last_transition_frame = gs.frame
    hero.last_state = np.full(61, gs.frame, dtype=np.float32)
    hero.last_action = row.get("action", 1)
    hero.last_reward = row["reward"]
    hero.last_done = row.get("done", False)
    hero.last_next_state = None if hero.last_done else np.full(61, gs.frame + 1, np.float32)
    hero.last_next_action_mask = None
    hero.last_next_action_mask_semantics = None
    hero.last_reward_breakdown = {"survival": row["reward"]}
    hero.mass = row.get("mass", hero.mass)
    if hero.last_done:
        hero.is_alive = False
        gs.frame_death_causes = {0: "self"}


def make_gate_actor(monkeypatch, script, horizon=6):
    from src.training.apex_actor import ApexActor

    monkeypatch.setattr(gw, "step_gate_episode", fake_step)
    monkeypatch.setattr(gw, "release_gate_episode_world", lambda gs: None)
    client = RecordingClient()
    actor = ApexActor(
        actor_id=0,
        num_actors=5,
        shared_network=MagicMock(),
        buffer_client=client,
        weight_queue=queue.Queue(),
        stats_queue=queue.Queue(),
        stop_event=threading.Event(),
        gamma=0.99,
        n_step=3,
        base_epsilon=0.1,
        epsilon_alpha=1.0,
        gate_world=spec_dict(horizon=horizon),
    )
    actor._gate_runner = SimpleNamespace(
        new_episode=lambda **kwargs: FakeEpisode(script), seeds=SimpleNamespace(skipped=4)
    )
    return actor, client


def test_actor_gate_episode_death_is_terminal(monkeypatch):
    script = (
        [{"reward": 0.1 * (i + 1)} for i in range(4)]
        + [{"reward": -21.0, "done": True, "mass": 520}]
        + [{"reward": 9.9}] * 3
    )
    actor, client = make_gate_actor(monkeypatch, script, horizon=8)
    log: List[Dict[str, Any]] = []
    _, steps, pending = actor._run_gate_world_episode(on_transition=log.append)
    actor._send_experience_batch(pending)
    assert steps == 5 and len(log) == 5 and log[-1]["done"]
    sent = [{k: r[k] for k in ("reward", "done", "bootstrap_steps")} for r in client.rows]
    assert sent == expected_rows(log, 3, 0.99)
    assert [r["done"] for r in client.rows] == [False, False, True, True, True]
    stats = actor.gate_stats
    assert stats["hero_deaths"] == 1 and stats["deaths_by_cause"] == {"self": 1}
    assert stats["deaths_by_mass_band"]["500"] == 0  # banded by the pre-decision mass (10)
    assert stats["truncations"] == 0 and stats["seed_skips"] == 4
    assert stats["explore"]["explore_decisions"] == 2


def test_actor_gate_episode_truncation_is_nonterminal(monkeypatch):
    script = [{"reward": float(i)} for i in range(6)]
    actor, client = make_gate_actor(monkeypatch, script, horizon=6)
    log: List[Dict[str, Any]] = []
    _, steps, pending = actor._run_gate_world_episode(on_transition=log.append)
    actor._send_experience_batch(pending)
    assert steps == 6 and actor.gate_stats["truncations"] == 1
    assert [r["bootstrap_steps"] for r in client.rows] == [3, 3, 3, 3, 2, 1]
    assert not any(r["done"] for r in client.rows)
    assert all(r["next_state_nonzero"] for r in client.rows)
    sent = [{k: r[k] for k in ("reward", "done", "bootstrap_steps")} for r in client.rows]
    assert sent == expected_rows(log, 3, 0.99)


def test_gate_mode_syncs_only_the_hero_policy(monkeypatch):
    actor, _ = make_gate_actor(monkeypatch, [], horizon=6)
    actor.local_network = MagicMock()
    actor.local_network.state_dict.return_value = {"w": 1}
    hero_policy = SimpleNamespace(dqn=MagicMock())
    actor._gate_hero_policy = hero_policy
    actor.env = SimpleNamespace(
        snakes=[
            SimpleNamespace(
                last_state=None, last_action=None, policy=SimpleNamespace(dqn=MagicMock())
            )
        ]
    )
    actor._sync_snake_policy_weights()
    hero_policy.dqn.load_state_dict.assert_called_once_with({"w": 1})
    actor.env.snakes[0].policy.dqn.load_state_dict.assert_not_called()


def test_gate_stats_reach_the_coordinator(monkeypatch):
    actor, _ = make_gate_actor(monkeypatch, [], horizon=6)
    actor.gate_stats["hero_frames"] = 7
    actor._send_stats(episode=1, avg_reward=0.0, total_steps=7)
    stats = actor.stats_queue.get_nowait()
    assert stats["gate_world"]["hero_frames"] == 7


# ----------------------------------------------------------------- opt-in integration
@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("FRP_TINY_ROLLOUT") != "1", reason="set FRP_TINY_ROLLOUT=1")
@pytest.mark.parametrize("explore_filter", ["route", "safety"])
def test_tiny_real_gate_world_episode(tmp_path, explore_filter):
    """60 real frames: rows == recomputed n-step returns, rewards == the June formula,
    under either exploration filter (the safety filter counts its reasons)."""
    from research.frp_v2_20261004 import spec
    from research.frp_v2_20261004.fidelity import compare_rows, make_actor, reward_problems
    from research.frp_v2_20261004.rescale import rescale_checkpoint

    source = torch.load(
        spec.CHECKPOINT_DIR / spec.PARENT[0], map_location="cpu", weights_only=False
    )
    step0 = tmp_path / "step0.pth"
    torch.save(rescale_checkpoint(source), step0)
    gate = gw.GateWorldSpec(
        horizon=60,
        pool=spec.pool_paths(),
        seed_domain=spec.SMOKE_DOMAIN,
        seed_purpose="pytest/actor{actor_id}",
        profile_digest=spec.PROFILE_DIGEST,
        explore_filter=explore_filter,
    ).to_dict()
    actor, client = make_actor("M", gate, step0, base_epsilon=0.1)
    log: List[Dict[str, Any]] = []
    _, steps, pending = actor._run_gate_world_episode(on_transition=log.append)
    actor._send_experience_batch(pending)
    assert steps == len(log) == 60 or log[-1]["done"]
    assert compare_rows(expected_rows(log, 3, 0.99), client.rows) == []
    assert [reward_problems(row, 8.0) for row in log if reward_problems(row, 8.0)] == []
    explore = actor.gate_stats["explore"]
    assert explore["routed"] == explore["final_is_greedy"] + explore["final_not_greedy"]
    if explore_filter == "safety":
        assert sum(explore["filter_reasons"].values()) == explore["routed"]
        assert explore["kept_by_filter"] == explore["filter_reasons"].get("kept", 0)
    else:
        assert explore["kept_by_filter"] == 0 and explore["filter_reasons"] == {}
