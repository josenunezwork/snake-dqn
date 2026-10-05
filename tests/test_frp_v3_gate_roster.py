"""Mixed-roster gate-world seams (FRP-v3): the mix sampler, the strict roster table, the spec,
the runner's per-mix counters, the actor's per-mix statistics and the default-unchanged
guarantees.

Every episode runner is fatal here except the one tiny opt-in integration test, which plays real
gate-world frames only with ``FRP_TINY_ROLLOUT=1`` (it holds no slot lock itself: run it only from
a context that does).
"""

from __future__ import annotations

import json
import os
import queue
import threading
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock

import numpy as np
import pytest

from research.apex_safety_20260926 import dev_screen
from src.training import gate_roster as gr
from src.training import gate_world as gw

POOL = tuple(dev_screen.POOL)  # (name, sha256): only the shas matter to the table
PATH_POOL = tuple((f"/tmp/pool-{i}.pth", sha) for i, (_, sha) in enumerate(POOL))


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


def spec_dict(**overrides: Any) -> Dict[str, Any]:
    base = gw.GateWorldSpec(
        horizon=6,
        pool=PATH_POOL,
        seed_domain="apex-frp-v3-test-v1",
        seed_purpose="seed10/actor{actor_id}",
        roster_mode="mix_sampled",
    ).to_dict()
    base.update(overrides)
    return base


# ----------------------------------------------------------------- the mix sampler
def test_sample_mix_is_deterministic_and_equal_probability():
    draws = gr.mix_stream("apex-frp-v3-test-v1", "seed10/actor0", 30000)
    assert draws == gr.mix_stream("apex-frp-v3-test-v1", "seed10/actor0", 30000)
    assert set(draws) == set(gr.MIXES) == {"frozen", "scripted", "mixed"}
    sigma = (1 / 3 * 2 / 3 / len(draws)) ** 0.5
    for mix in gr.MIXES:
        assert abs(draws.count(mix) / len(draws) - 1 / 3) < 4 * sigma
    other_actor = gr.mix_stream("apex-frp-v3-test-v1", "seed10/actor1", 200)
    other_domain = gr.mix_stream("apex-frp-v3-test-v2", "seed10/actor0", 200)
    assert other_actor != draws[:200] and other_domain != draws[:200]


def test_sample_mix_uses_the_dev_screen_hash_recipe():
    for index in range(20):
        raw = dev_screen.uint32_seed("d-v1", "p/actor3|mix", index)
        assert gr.sample_mix("d-v1", "p/actor3", index) == gr.MIXES[(raw * 3) >> 32]


# ----------------------------------------------------------------- the strict roster table
def test_plan_equals_the_strict_design_rows_of_dev_screen():
    plan = gr.StrictRosterPlan(PATH_POOL, 5)
    assert plan.period == 4
    seeds = dev_screen.screen_seeds(12, "frp-v3-roster-test-v1", "worlds")
    rows = dev_screen._design_rows(seeds)
    for row in rows:
        index = seeds.index(row["world_seed"])
        assert plan.members(row["mix"], index) == [s["member_sha256"] for s in row["slots"]]


def test_plan_structure_frozen_rotation_scripted_and_mixed_slots():
    plan = gr.StrictRosterPlan(PATH_POOL, 5)
    shas = [sha for _, sha in PATH_POOL]
    for n in range(10):
        assert plan.members("frozen", n) == [shas[(n + s - 1) % 4] for s in range(1, 6)]
        assert plan.kinds("frozen", n) == ["checkpoint"] * 5
        assert plan.specs("scripted", n) == [("scripted", "greedy_food")] * 5
        mixed = plan.specs("mixed", n)
        assert [kind for kind, _ in mixed] == ["checkpoint", "scripted"] * 2 + ["checkpoint"]
        assert [ref for kind, ref in mixed if kind == "scripted"] == ["random_safe"] * 2
        # odd slots are checkpoint members phased by checkpoint-slot ordinal
        assert [mixed[i][1] for i in (0, 2, 4)] == [PATH_POOL[(n + k) % 4][0] for k in range(3)]
    assert [plan.scripted_slots(m) for m in gr.MIXES] == [0, 5, 2]


def test_plan_rotation_is_balanced_over_a_period():
    plan = gr.StrictRosterPlan(PATH_POOL, 5)
    for slot in range(5):
        members = [plan.members("frozen", n)[slot] for n in range(4)]
        assert sorted(members) == sorted(sha for _, sha in PATH_POOL)
    first_slots = [plan.members("mixed", n)[0] for n in range(4)]
    assert sorted(first_slots) == sorted(sha for _, sha in PATH_POOL)


def test_plan_rejects_bad_pools():
    with pytest.raises(ValueError):
        gr.StrictRosterPlan((), 5)
    duplicate = (PATH_POOL[0], PATH_POOL[0])
    with pytest.raises(Exception):
        gr.StrictRosterPlan(duplicate, 5)  # strict rosters need unique checkpoint content
    with pytest.raises(ValueError):
        gr.StrictRosterPlan(PATH_POOL, 5).members("other", 0)


def test_single_member_pool_has_period_one():
    plan = gr.StrictRosterPlan(PATH_POOL[:1], 5)
    assert plan.period == 1
    assert plan.members("frozen", 7) == plan.members("frozen", 0)


# ----------------------------------------------------------------- the spec
def test_default_spec_json_is_frp_v2s_and_carries_no_new_key():
    base = gw.GateWorldSpec(
        horizon=6, pool=PATH_POOL, seed_domain="d", seed_purpose="p/actor{actor_id}"
    )
    raw = base.to_dict()
    assert "roster_mode" not in raw and base.roster_mode == "frozen"
    assert gw.GateWorldSpec.from_mapping(json.loads(json.dumps(raw))) == base
    assert set(raw) == {
        "schema",
        "horizon",
        "pool",
        "seed_domain",
        "seed_purpose",
        "excluded_seeds_path",
        "excluded_seeds_sha256",
        "roster_width",
        "veto",
        "veto_lambda",
        "explore_through_veto",
        "profile_digest",
        "max_seed_skips",
        "explore_filter",
    }


def test_mix_sampled_spec_round_trips_and_validates():
    raw = spec_dict()
    assert raw["roster_mode"] == "mix_sampled"
    spec = gw.GateWorldSpec.from_mapping(json.loads(json.dumps(raw)))
    assert spec.to_dict() == raw and spec.roster_mode == "mix_sampled"
    with pytest.raises(ValueError):
        gw.GateWorldSpec.from_mapping({**raw, "roster_mode": "scripted"})
    with pytest.raises(ValueError):
        gw.GateWorldSpec.from_mapping({**raw, "pool": [PATH_POOL[0], PATH_POOL[0]]})
    # a frozen spec may keep a duplicate pool (FRP-v2 behavior is unchanged)
    gw.GateWorldSpec.from_mapping({**raw, "roster_mode": "frozen", "pool": [PATH_POOL[0]] * 2})


def test_default_gate_stats_have_no_mix_block_and_mixed_ones_do():
    assert "mix" not in gw.empty_gate_stats()
    stats = gw.empty_gate_stats(mix_sampled=True)
    base = {k: v for k, v in stats.items() if k != "mix"}
    assert base == gw.empty_gate_stats()
    assert stats["mix"] == gr.empty_mix_stats()


def test_agent_spec_of():
    assert gw.agent_spec_of("/x.pth") == ("checkpoint", "/x.pth")
    assert gw.agent_spec_of(("scripted", "greedy_food")) == ("scripted", "greedy_food")
    with pytest.raises(ValueError):
        gw.agent_spec_of(("neural", "x"))


# ----------------------------------------------------------------- the runner
@pytest.fixture
def recorded_runner(monkeypatch):
    calls: List[Dict[str, Any]] = []

    def fake_build(profile, hero_policy, world_seed, roster, cache, **kwargs):
        calls.append({"seed": world_seed, "roster": list(roster), **kwargs})
        return SimpleNamespace(
            mix=kwargs.get("mix"),
            mix_index=kwargs.get("mix_index"),
            opponent_kinds=[gw.agent_spec_of(r)[0] for r in roster],
        )

    monkeypatch.setattr(gw, "build_gate_episode", fake_build)
    monkeypatch.setattr(gw, "gate_world_profile", lambda spec: SimpleNamespace(name="stub"))

    def make(**overrides):
        spec = gw.GateWorldSpec.from_mapping(spec_dict(**overrides))
        return gw.GateWorldRunner(
            spec, 2, hero_policy=object(), excluded=frozenset(), verify_pool=False
        )

    return make, calls


def test_runner_samples_mixes_and_rotates_per_mix(recorded_runner):
    make, calls = recorded_runner
    runner = make()
    plan = gr.StrictRosterPlan(PATH_POOL, 5)
    expected_mixes = gr.mix_stream(runner.spec.seed_domain, runner.spec.purpose_for(2), 60)
    seen: Dict[str, int] = {m: 0 for m in gr.MIXES}
    for episode_index, mix in enumerate(expected_mixes):
        episode = runner.new_episode(epsilon=0.1)
        call = calls[-1]
        assert episode.mix == mix == call["mix"]
        assert call["mix_index"] == seen[mix] and call["episode_index"] == episode_index
        assert call["roster"] == plan.specs(mix, seen[mix])
        seen[mix] += 1
    assert runner.mix_episodes == seen and runner.episodes_built == 60
    assert sum(seen.values()) == 60 and all(v > 0 for v in seen.values())


def test_runner_forced_mix_and_world_seed(recorded_runner):
    make, calls = recorded_runner
    runner = make()
    runner.new_episode(epsilon=0.0, mix="scripted", world_seed=1234)
    runner.new_episode(epsilon=0.0, mix="scripted", world_seed=1235)
    runner.new_episode(epsilon=0.0, mix="mixed", world_seed=1236)
    assert [c["mix_index"] for c in calls] == [0, 1, 0]
    assert [c["seed"] for c in calls] == [1234, 1235, 1236]
    assert calls[0]["roster"] == [("scripted", "greedy_food")] * 5
    assert runner.mix_episodes == {"frozen": 0, "scripted": 2, "mixed": 1}
    with pytest.raises(ValueError):
        runner.new_episode(epsilon=0.0, mix="neural")


def test_frozen_runner_is_frp_v2s_and_refuses_a_forced_mix(recorded_runner):
    make, calls = recorded_runner
    runner = make(roster_mode="frozen")
    assert runner.mix_plan is None and runner.mix_episodes == {}
    for index in range(6):
        episode = runner.new_episode(epsilon=0.1)
        assert episode.mix is None and calls[-1]["mix"] is None
        assert calls[-1]["roster"] == gw.frozen_roster(runner.pool_paths, index, 5)
        assert all(isinstance(entry, str) for entry in calls[-1]["roster"])
    with pytest.raises(ValueError):
        runner.new_episode(epsilon=0.1, mix="frozen")


def test_a_failed_build_does_not_advance_the_counters(recorded_runner, monkeypatch):
    make, calls = recorded_runner
    runner = make()

    def boom(*_a, **_k):
        raise RuntimeError("world failed")

    monkeypatch.setattr(gw, "build_gate_episode", boom)
    with pytest.raises(RuntimeError):
        runner.new_episode(epsilon=0.0, mix="frozen")
    assert runner.episodes_built == 0 and runner.mix_episodes["frozen"] == 0


# ----------------------------------------------------------------- build_gate_episode wiring
def test_build_gate_episode_attaches_scripted_specs_through_attach_agent(monkeypatch):
    """The scripted opponents go through ``_attach_agent`` with the world seed and profile."""
    import src.game.game_state_factory as factory
    import src.scripts.eval_cli as eval_cli
    from src.scripts import tournament_eval

    attached: List[tuple] = []
    snakes = [SimpleNamespace(policy=None, ai=None) for _ in range(6)]
    game_state = SimpleNamespace(snakes=snakes, _shared_policy="x")
    monkeypatch.setattr(eval_cli, "set_seed", lambda seed: None)
    monkeypatch.setattr(factory, "create_training_game_state", lambda eval_mode=False: game_state)
    monkeypatch.setattr(factory, "configure_eval_game_state", lambda gs: None)
    profile = SimpleNamespace(world=SimpleNamespace(digest="d"))
    monkeypatch.setattr(
        tournament_eval, "_evaluation_world_from_config", lambda: SimpleNamespace(digest="d")
    )
    monkeypatch.setattr(
        tournament_eval,
        "_attach_agent",
        lambda gs, slot, agent, seed, cache, prof: attached.append((slot, agent, seed, prof)),
    )
    roster = [
        ("checkpoint", "/a.pth"),
        ("scripted", "random_safe"),
        "/b.pth",
        ("scripted", "greedy_food"),
        ("scripted", "greedy_food"),
    ]
    episode = gw.build_gate_episode(
        profile,
        object(),
        777,
        roster,
        {},
        epsilon=0.0,
        veto=None,
        explore_through_veto=False,
        mix="mixed",
        mix_index=3,
    )
    assert attached == [
        (1, ("checkpoint", "/a.pth"), 777, profile),
        (2, ("scripted", "random_safe"), 777, profile),
        (3, ("checkpoint", "/b.pth"), 777, profile),
        (4, ("scripted", "greedy_food"), 777, profile),
        (5, ("scripted", "greedy_food"), 777, profile),
    ]
    assert episode.mix == "mixed" and episode.mix_index == 3
    assert episode.opponent_kinds == [
        "checkpoint",
        "scripted",
        "checkpoint",
        "scripted",
        "scripted",
    ]
    assert episode.roster == [
        "/a.pth",
        "scripted:random_safe",
        "/b.pth",
        "scripted:greedy_food",
        "scripted:greedy_food",
    ]
    assert game_state._shared_policy is None


def test_build_gate_episode_frozen_path_keeps_checkpoint_roster(monkeypatch):
    import src.game.game_state_factory as factory
    import src.scripts.eval_cli as eval_cli
    from src.scripts import tournament_eval

    attached: List[tuple] = []
    game_state = SimpleNamespace(
        snakes=[SimpleNamespace(policy=None, ai=None) for _ in range(3)], _shared_policy="x"
    )
    monkeypatch.setattr(eval_cli, "set_seed", lambda seed: None)
    monkeypatch.setattr(factory, "create_training_game_state", lambda eval_mode=False: game_state)
    monkeypatch.setattr(factory, "configure_eval_game_state", lambda gs: None)
    monkeypatch.setattr(
        tournament_eval, "_evaluation_world_from_config", lambda: SimpleNamespace(digest="d")
    )
    monkeypatch.setattr(
        tournament_eval, "_attach_agent", lambda gs, slot, agent, *a: attached.append((slot, agent))
    )
    episode = gw.build_gate_episode(
        SimpleNamespace(world=SimpleNamespace(digest="d")),
        object(),
        5,
        ["/a.pth", "/b.pth"],
        {},
        epsilon=0.0,
        veto=None,
        explore_through_veto=False,
    )
    assert attached == [(1, ("checkpoint", "/a.pth")), (2, ("checkpoint", "/b.pth"))]
    assert episode.roster == ["/a.pth", "/b.pth"]
    assert episode.mix is None and episode.opponent_kinds is None


# ----------------------------------------------------------------- the actor's per-mix stats
class FakeHero:
    def __init__(self, script):
        self.script = script
        self.is_alive = True
        self.id = 0
        self.mass = 10
        self.last_transition_frame = None
        self.explore_veto_counts = {}

    def _logical_length(self) -> int:
        return self.mass


class FakeEpisode:
    def __init__(self, script, mix=None, kinds=None):
        self.hero = FakeHero(script)
        self.game_state = SimpleNamespace(frame=0, frame_death_causes={})
        self.veto = None
        self.mix = mix
        self.opponent_kinds = kinds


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
    if hero.last_done:
        hero.is_alive = False
        gs.frame_death_causes = {0: "self"}


def make_actor(monkeypatch, episodes, horizon=6, roster_mode="mix_sampled"):
    from src.training.apex_actor import ApexActor

    monkeypatch.setattr(gw, "step_gate_episode", fake_step)
    monkeypatch.setattr(gw, "release_gate_episode_world", lambda gs: None)
    seen_kwargs: List[Dict[str, Any]] = []
    queue_of = list(episodes)

    def new_episode(**kwargs):
        seen_kwargs.append(kwargs)
        return queue_of.pop(0)

    actor = ApexActor(
        actor_id=0,
        num_actors=5,
        shared_network=MagicMock(),
        buffer_client=SimpleNamespace(
            add_batch=lambda **b: None, get_stats=lambda: {}, flush=lambda: None
        ),
        weight_queue=queue.Queue(),
        stats_queue=queue.Queue(),
        stop_event=threading.Event(),
        gamma=0.99,
        n_step=3,
        base_epsilon=0.1,
        epsilon_alpha=1.0,
        gate_world=spec_dict(horizon=horizon, roster_mode=roster_mode),
    )
    actor._gate_runner = SimpleNamespace(new_episode=new_episode, seeds=SimpleNamespace(skipped=0))
    return actor, seen_kwargs


def test_actor_counts_mixed_episodes_per_mix(monkeypatch):
    death = [{"reward": 0.1}, {"reward": -75.0, "done": True}]
    run = [{"reward": 0.1}] * 6
    episodes = [
        FakeEpisode(death, "scripted", ["scripted"] * 5),
        FakeEpisode(run, "mixed", ["checkpoint", "scripted"] * 2 + ["checkpoint"]),
        FakeEpisode(run, "frozen", ["checkpoint"] * 5),
    ]
    actor, _ = make_actor(monkeypatch, episodes)
    assert actor.gate_stats["mix"] == gr.empty_mix_stats()
    for _ in episodes:
        actor._run_gate_world_episode()
    block = actor.gate_stats["mix"]
    assert block["episodes"] == {"frozen": 1, "scripted": 1, "mixed": 1}
    assert block["hero_frames"] == {"frozen": 6, "scripted": 2, "mixed": 6}
    assert block["hero_deaths"] == {"frozen": 0, "scripted": 1, "mixed": 0}
    assert block["truncations"] == {"frozen": 1, "scripted": 0, "mixed": 1}
    assert block["opponent_slots"] == 15 and block["scripted_opponent_slots"] == 5 + 2
    assert actor.gate_stats["hero_frames"] == 14 and actor.gate_stats["hero_deaths"] == 1
    summary = gr.mix_summary(actor.gate_stats)
    assert summary["scripted_slot_share"] == pytest.approx(7 / 15)
    assert summary["hazard_per_1k_frames"]["scripted"] == pytest.approx(500.0)
    assert summary["episode_share"]["mixed"] == pytest.approx(1 / 3)


def test_actor_forwards_a_forced_mix_only_when_given(monkeypatch):
    run = [{"reward": 0.1}] * 6
    actor, seen = make_actor(
        monkeypatch,
        [
            FakeEpisode(run, "scripted", ["scripted"] * 5),
            FakeEpisode(run, "frozen", ["checkpoint"] * 5),
        ],
    )
    actor._run_gate_world_episode()
    actor._run_gate_world_episode(gate_mix="frozen", world_seed=9)
    assert "mix" not in seen[0] and seen[1]["mix"] == "frozen" and seen[1]["world_seed"] == 9


def test_frozen_actor_has_no_mix_stats(monkeypatch):
    run = [{"reward": 0.1}] * 6
    actor, seen = make_actor(monkeypatch, [FakeEpisode(run)], roster_mode="frozen")
    actor._run_gate_world_episode()
    assert "mix" not in actor.gate_stats


def test_summaries_carry_by_mix_only_for_mixed_actors(monkeypatch):
    from src.scripts.apex_train import summarize_gate_world_actor_stats

    a = gw.empty_gate_stats(mix_sampled=True)
    b = gw.empty_gate_stats(mix_sampled=True)
    a["hero_frames"], b["hero_frames"] = 100, 300
    a["mix"]["episodes"]["frozen"], b["mix"]["episodes"]["scripted"] = 2, 1
    a["mix"]["hero_frames"]["frozen"], b["mix"]["hero_frames"]["scripted"] = 100, 300
    b["mix"]["hero_deaths"]["scripted"] = 3
    merged = gw.merge_gate_stats([a, b])
    assert merged["mix"]["hero_frames"] == {"frozen": 100, "scripted": 300, "mixed": 0}
    summary = summarize_gate_world_actor_stats(
        [
            {"actor_id": 0, "epsilon": 0.1, "gate_world": a},
            {"actor_id": 1, "epsilon": 0.05, "gate_world": b},
        ]
    )
    assert summary["by_mix"]["hazard_per_1k_frames"]["scripted"] == pytest.approx(10.0)
    assert summary["per_actor"][1]["by_mix"]["hero_deaths"]["scripted"] == 3
    plain = summarize_gate_world_actor_stats(
        [{"actor_id": 0, "epsilon": 0.1, "gate_world": gw.empty_gate_stats()}]
    )
    assert "by_mix" not in plain and "by_mix" not in plain["per_actor"][0]


# ----------------------------------------------------------------- opt-in integration
@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("FRP_TINY_ROLLOUT") != "1", reason="set FRP_TINY_ROLLOUT=1")
@pytest.mark.parametrize("mix", ["frozen", "scripted", "mixed"])
def test_tiny_real_mixed_roster_episode(tmp_path, mix):
    """60 real frames per mix: ScriptedSnake in exactly the strict slots (no learning hook),
    the actor sends exactly the hero's rows, and rewards follow the June formula."""
    from research.frp_v3_20261005.fidelity import (
        compare_rows,
        expected_rows,
        make_actor,
        reward_problems,
    )
    from research.frp_v3_20261005.step0 import load_step0

    from research.frp_v3_20261005 import spec as v3spec

    step0 = load_step0()["checkpoint"]["path"]
    gate = gw.GateWorldSpec(
        horizon=60,
        pool=v3spec.pool_paths(),
        seed_domain=v3spec.SMOKE_DOMAIN,
        seed_purpose="pytest/actor{actor_id}",
        profile_digest=v3spec.PROFILE_DIGEST,
        roster_mode="mix_sampled",
    ).to_dict()
    actor, client = make_actor(gate, step0, base_epsilon=0.1)
    log: List[Dict[str, Any]] = []
    captured = {}
    original = gw.step_gate_episode

    def watching(episode):
        captured.setdefault("snakes", list(episode.game_state.snakes))
        captured.setdefault("kinds", episode.opponent_kinds)
        return original(episode)

    gw.step_gate_episode = watching
    try:
        _, steps, pending = actor._run_gate_world_episode(on_transition=log.append, gate_mix=mix)
    finally:
        gw.step_gate_episode = original
    actor._send_experience_batch(pending)
    snakes = captured["snakes"]
    expected_scripted = {"frozen": [], "scripted": [1, 2, 3, 4, 5], "mixed": [2, 4]}[mix]
    assert [i for i, s in enumerate(snakes) if type(s).__name__ == "ScriptedSnake"] == (
        expected_scripted
    )
    assert type(snakes[0]).__name__ == "AISnake"
    assert all(not hasattr(snakes[i], "last_transition_frame") for i in expected_scripted)
    assert steps == len(log) == 60 or log[-1]["done"]
    assert compare_rows(expected_rows(log, 3, 0.99), client.rows) == []
    assert [r["action"] for r in client.rows[: len(log)]] == [t["action"] for t in log]
    assert [reward_problems(row, 8.0) for row in log if reward_problems(row, 8.0)] == []
    assert actor.gate_stats["mix"]["episodes"][mix] == 1
