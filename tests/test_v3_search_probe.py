"""Tests for the v3 rollout-search probe (``research/v3_ppo/search_probe.py``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from research.game_v3.config import GameV3Config
from research.game_v3.sim import _SAVED_STATE_FIELDS, GameV3Sim
from research.v3_ppo.arena_eval_policies import load_eval_policy
from research.v3_ppo.search_probe import (
    SearchConfig,
    compare_to_control,
    copy_worlds,
    evaluate_search_probe,
    merge_units,
    one_sided_lower_95,
)
from tests.test_v3_ppo_arena_eval import _make_tiny_light_checkpoint


def _state_tensor(sim: GameV3Sim, name: str) -> torch.Tensor:
    return sim.occ_subtick_4x if name == "occ_subtick_4x" else getattr(sim, name)


def _random_actions(gen: torch.Generator, e: int, n: int) -> torch.Tensor:
    return torch.randint(0, 10, (e, n), generator=gen)


def test_copy_worlds_branches_step_bit_identically() -> None:
    """A branched world steps exactly like its source world under the same actions."""
    cfg = GameV3Config(arena_radius=80.0, num_snakes=6)
    src = GameV3Sim(cfg, num_envs=3, seeds=[11, 12, 13])
    gen = torch.Generator().manual_seed(5)
    for _ in range(40):
        src.step(_random_actions(gen, 3, 6))
    idx = torch.tensor([2, 0, 2, 1])
    dst = GameV3Sim(cfg, num_envs=4, seeds=[0, 0, 0, 0])
    copy_worlds(src, dst, idx)
    for field in _SAVED_STATE_FIELDS:
        a = _state_tensor(src, field.name).index_select(0, idx)
        assert torch.equal(a, _state_tensor(dst, field.name)), field.name
    for _ in range(60):
        acts = _random_actions(gen, 3, 6)
        i_src = src.step(acts)
        i_dst = dst.step(acts.index_select(0, idx))
        assert torch.equal(i_src.died.index_select(0, idx), i_dst.died)
    for field in _SAVED_STATE_FIELDS:
        a = _state_tensor(src, field.name).index_select(0, idx)
        assert torch.equal(a, _state_tensor(dst, field.name)), field.name


def test_copy_worlds_rejects_wrong_shape() -> None:
    cfg = GameV3Config(arena_radius=80.0, num_snakes=6)
    src = GameV3Sim(cfg, num_envs=2)
    dst = GameV3Sim(cfg, num_envs=3)
    with pytest.raises(ValueError):
        copy_worlds(src, dst, torch.tensor([0, 1]))


def test_search_config_validation() -> None:
    with pytest.raises(ValueError):
        SearchConfig(period=0).validate()
    with pytest.raises(ValueError):
        SearchConfig(horizon=4, period=8).validate()
    with pytest.raises(ValueError):
        SearchConfig(candidates="nope").validate()
    assert SearchConfig().num_branches == 11
    assert SearchConfig(candidates="turns").num_branches == 6


def test_one_sided_bound_below_point() -> None:
    a = np.array([10.0, 12.0, 9.0, 11.0])
    b = np.array([10.0, 10.0, 10.0, 10.0])
    lo = one_sided_lower_95(a, b, n_bootstrap=500, seed=1)
    assert lo <= a.sum() / (a.sum() + b.sum())


@pytest.fixture(scope="module")
def tiny_policy(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    out: Path = tmp_path_factory.mktemp("sp")
    ckpt, _ = _make_tiny_light_checkpoint(out, name="sp", num_snakes=6, arena_radius=80.0)
    return load_eval_policy(ckpt, device="cpu", label="tiny")


def test_control_and_search_are_deterministic(tiny_policy) -> None:  # type: ignore[no-untyped-def]
    kw = {"num_envs": 2, "search_seats": 2, "burnin_ticks": 6, "window_ticks": 8, "seed": 3}
    s_cfg = SearchConfig(horizon=4, period=2, candidates="turns")
    c1 = evaluate_search_probe(tiny_policy, search=False, search_cfg=s_cfg, **kw)
    c2 = evaluate_search_probe(tiny_policy, search=False, search_cfg=s_cfg, **kw)
    assert c1["per_world"] == c2["per_world"]
    s1 = evaluate_search_probe(tiny_policy, search=True, search_cfg=s_cfg, **kw)
    s2 = evaluate_search_probe(tiny_policy, search=True, search_cfg=s_cfg, **kw)
    assert s1["per_world"] == s2["per_world"]
    assert s1["planner"]["decisions"] > 0
    assert s1["cost"]["rollout_world_ticks"] == 4 * 4 * (2 * 6)  # plans x horizon x branch worlds
    paired = compare_to_control(s1, c1, n_bootstrap=100, seed=1)
    assert paired["num_worlds"] == 2
    if s1["planner"]["overrides"] == 0:  # no override: search run equals the control exactly
        assert s1["per_world"] == c1["per_world"]


def test_chunked_planning_equals_unchunked(tiny_policy) -> None:  # type: ignore[no-untyped-def]
    kw = {"num_envs": 3, "search_seats": 2, "burnin_ticks": 4, "window_ticks": 6, "seed": 9}
    a = evaluate_search_probe(
        tiny_policy, search_cfg=SearchConfig(horizon=4, period=2, candidates="turns"), **kw
    )
    b = evaluate_search_probe(
        tiny_policy,
        search_cfg=SearchConfig(horizon=4, period=2, candidates="turns", plan_world_chunk=2),
        **kw,
    )
    assert a["per_world"] == b["per_world"]
    assert a["planner"] == b["planner"]


def test_world_slice_units_merge_and_tile(tiny_policy) -> None:  # type: ignore[no-untyped-def]
    kw = {"num_envs": 3, "search_seats": 2, "burnin_ticks": 4, "window_ticks": 4, "seed": 5}
    s_cfg = SearchConfig(horizon=2, period=2, candidates="turns")
    u0 = evaluate_search_probe(tiny_policy, search_cfg=s_cfg, world_slice=(0, 1), **kw)
    u1 = evaluate_search_probe(tiny_policy, search_cfg=s_cfg, world_slice=(1, 3), **kw)
    merged = merge_units([u1, u0])
    assert merged["headline"]["num_worlds"] == 3
    assert merged["config"]["world_slice"] == [0, 3]
    assert merged["raw"]["mass"] == u0["raw"]["mass"] + u1["raw"]["mass"]
    assert merged["planner"]["decisions"] == u0["planner"]["decisions"] + u1["planner"]["decisions"]
    with pytest.raises(ValueError):
        merge_units([u1])  # gap at world 0
    with pytest.raises(ValueError):
        evaluate_search_probe(tiny_policy, search_cfg=s_cfg, world_slice=(2, 4), **kw)


def test_search_start_tick_plans_during_burnin(tiny_policy) -> None:  # type: ignore[no-untyped-def]
    kw = {"num_envs": 1, "search_seats": 2, "burnin_ticks": 4, "window_ticks": 4, "seed": 5}
    s_cfg = SearchConfig(horizon=2, period=2, candidates="turns")
    late = evaluate_search_probe(tiny_policy, search_cfg=s_cfg, **kw)
    early = evaluate_search_probe(tiny_policy, search_cfg=s_cfg, search_start_tick=0, **kw)
    assert early["cost"]["rollout_world_ticks"] == 2 * late["cost"]["rollout_world_ticks"]


def test_sampled_rollout_options_validate() -> None:
    from research.v3_ppo.search_probe import estimate_search_world_ticks, parse_search_options

    d = parse_search_options(None)
    assert d["rollout_samples"] == 1 and d["death_veto"] is False and d["rollout_greedy"] is True
    with pytest.raises(ValueError):
        parse_search_options('{"rollout_samples":4}')  # greedy rollouts cannot take samples
    with pytest.raises(ValueError):
        parse_search_options('{"rollout_greedy":false,"rollout_samples":0}')
    s4 = parse_search_options('{"rollout_greedy":false,"rollout_samples":4,"death_veto":true}')
    kw = {"num_envs": 4, "burnin_ticks": 10, "window_ticks": 16}
    w1 = estimate_search_world_ticks(parse_search_options(None), **kw)
    w4 = estimate_search_world_ticks(s4, **kw)
    assert w4["rollout_world_ticks"] == 4 * w1["rollout_world_ticks"]
    assert w4["branch_sim_worlds"] == 4 * w1["branch_sim_worlds"]


def test_crn_sampler_shares_draws(tiny_policy) -> None:  # type: ignore[no-untyped-def]
    from research.game_v3.obs import allocate_obs_batch
    from research.v3_ppo.search_probe import _crn_sampled_actions

    cfg = GameV3Config(arena_radius=80.0, num_snakes=6)
    src = GameV3Sim(cfg, num_envs=1, seeds=[21])
    for _ in range(5):
        src.step(torch.zeros((1, 6), dtype=torch.long))
    sim = GameV3Sim(cfg, num_envs=4, seeds=[0] * 4)
    copy_worlds(src, sim, torch.zeros(4, dtype=torch.long))
    obs = allocate_obs_batch(sim, obs_config=tiny_policy.obs_layout.obs_config)
    gen = torch.Generator().manual_seed(3)
    u_row = torch.rand((1, 6), generator=gen)
    acts = _crn_sampled_actions(tiny_policy, sim, obs, u_row.expand(4, -1))
    assert all(torch.equal(acts[0], acts[i]) for i in range(1, 4))  # same world + same draws
    assert int(acts.min()) >= 0 and int(acts.max()) < 10
    # Inverse CDF follows the distribution: many independent draws hit every likely action.
    big = GameV3Sim(cfg, num_envs=64, seeds=[0] * 64)
    copy_worlds(src, big, torch.zeros(64, dtype=torch.long))
    obs_b = allocate_obs_batch(big, obs_config=tiny_policy.obs_layout.obs_config)
    many = _crn_sampled_actions(tiny_policy, big, obs_b, torch.rand((64, 6), generator=gen))
    assert len(torch.unique(many[:, 0])) > 1


def test_sampled_search_is_deterministic(tiny_policy) -> None:  # type: ignore[no-untyped-def]
    kw = {"num_envs": 2, "search_seats": 2, "burnin_ticks": 4, "window_ticks": 6, "seed": 7}
    s_cfg = SearchConfig(
        horizon=3, period=2, candidates="turns", rollout_greedy=False, rollout_samples=3
    )
    a = evaluate_search_probe(tiny_policy, search_cfg=s_cfg, **kw)
    b = evaluate_search_probe(tiny_policy, search_cfg=s_cfg, **kw)
    assert a["per_world"] == b["per_world"] and a["planner"] == b["planner"]
    assert a["cost"]["rollout_world_ticks"] == 3 * 3 * (2 * 6 * 3)  # plans x H x worlds*K*S
    veto = evaluate_search_probe(
        tiny_policy,
        search_cfg=SearchConfig(
            horizon=3,
            period=2,
            candidates="turns",
            rollout_greedy=False,
            rollout_samples=3,
            death_veto=True,
        ),
        **kw,
    )
    assert veto["planner"]["decisions"] > 0
