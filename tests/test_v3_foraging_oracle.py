"""Tests for the Y1 foraging oracle probe (``research/v3_ppo/foraging_oracle.py``)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from research.game_v3.config import GameV3Config
from research.game_v3.obs import allocate_obs_batch, build_obs
from research.v3_ppo.arena_eval_match import act_policy_chunked
from research.v3_ppo.arena_eval_policies import load_eval_policy
from research.v3_ppo.foraging_oracle import (
    CONTROLLED_SLOT,
    ForagingOracle,
    NetController,
    OracleConfig,
    cs_path_length,
    main,
    make_world,
    paired_ratio,
    play_unit,
)
from tests.test_v3_ppo_arena_eval import _make_tiny_light_checkpoint

TINY = GameV3Config(arena_radius=80.0, num_snakes=6)


def _straight(sim):  # type: ignore[no-untyped-def]
    return torch.full((sim.E, sim.N), 2, dtype=torch.int64)


def test_alone_world_keeps_only_the_controlled_seat() -> None:
    sim = make_world(TINY, [3, 4], "alone")
    assert sim.alive[:, CONTROLLED_SLOT].all()
    assert not sim.alive[:, 1:].any()
    for _ in range(60):  # longer than respawn_delay: removed seats never come back
        sim.step(_straight(sim))
        assert not sim.alive[:, 1:].any()
    assert int(sim.corpse_grid.to(torch.int64).sum()) == 0  # removal drops no corpse


def test_passive_world_keeps_every_seat() -> None:
    sim = make_world(TINY, [3], "passive")
    assert sim.alive.all()


def test_cs_path_length_geometry() -> None:
    rho = 8.0
    ahead = cs_path_length(0.0, 0.0, 0.0, 20.0, 0.0, rho)
    assert float(ahead) == pytest.approx(20.0)
    left = cs_path_length(0.0, 0.0, 0.0, 10.0, 10.0, rho)
    right = cs_path_length(0.0, 0.0, 0.0, 10.0, -10.0, rho)
    assert float(left) == pytest.approx(float(right))
    assert float(left) > math.hypot(10.0, 10.0)
    behind = cs_path_length(0.0, 0.0, 0.0, -20.0, 0.0, rho)
    assert float(behind) > 20.0 + rho  # must turn around
    beside = cs_path_length(0.0, 0.0, 0.0, 0.0, 2.0, rho)  # inside the left turning circle
    assert math.pi * rho < float(beside) < 2.0 * math.pi * rho + 2.0  # loop round to the right


def test_oracle_picks_the_only_pellet() -> None:
    sim = make_world(GameV3Config(), [7], "alone")
    hx, hy = (sim.head_pos[0, 0].to(torch.float64) / 1024.0).tolist()
    th = float(sim.theta[0, 0]) * 2.0 * math.pi / sim.cfg.angle_steps
    gx = int(math.floor(hx + 12.0 * math.cos(th))) + sim.half_grid
    gy = int(math.floor(hy + 12.0 * math.sin(th))) + sim.half_grid
    sim.ambient_grid.zero_()
    sim.corpse_grid.zero_()
    sim.ambient_grid[0, gy, gx] = 1
    oracle = ForagingOracle(sim)
    act = oracle.actions(sim)
    assert oracle.plans[0].target == (gx, gy)
    assert int(act[0]) < 5  # no boost for a single unit pellet


def test_oracle_is_deterministic_for_a_seed() -> None:
    def trace() -> tuple[list[int], list[object]]:
        sim = make_world(GameV3Config(), [11, 12], "alone")
        oracle = ForagingOracle(sim)
        acts, targets = [], []
        for _ in range(40):
            a = _straight(sim)
            a[:, 0] = oracle.actions(sim)
            acts += a[:, 0].tolist()
            targets += [p.target for p in oracle.plans]
            sim.step(a)
        return acts, targets

    a1, t1 = trace()
    a2, t2 = trace()
    assert a1 == a2 and t1 == t2
    assert all(t is not None for t in t1)


@pytest.mark.parametrize("setting", ["alone", "passive"])
def test_oracle_end_to_end_small(setting: str) -> None:
    cfg = OracleConfig(rollout_candidates=4, rollout_horizon=24)
    kw = {"ticks": 200, "curve_every": 50}
    u1 = play_unit(lambda sim: ForagingOracle(sim, cfg), TINY, [21, 22], setting, **kw)
    u2 = play_unit(lambda sim: ForagingOracle(sim, cfg), TINY, [21, 22], setting, **kw)
    assert u1["per_world"] == u2["per_world"]
    assert sum(u1["per_world"]["mass_eaten"]) > 0
    assert [row[0] for row in u1["curve"]] == [50, 100, 150, 200]
    assert u1["controller"]["plans"] > 0


@pytest.fixture(scope="module")
def tiny_policy(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    out: Path = tmp_path_factory.mktemp("fo")
    ckpt, _ = _make_tiny_light_checkpoint(out, name="fo", num_snakes=6, arena_radius=80.0)
    return ckpt


def test_net_controller_matches_all_seat_eval_obs(tiny_policy) -> None:  # type: ignore
    pol = load_eval_policy(tiny_policy, device="cpu", label="tiny")
    sim = make_world(pol.ckpt_config.game_config, [5, 6, 7], "passive")
    for _ in range(15):
        sim.step(_straight(sim))
    ctl = NetController(pol, sim, greedy=True)
    got = ctl.actions(sim)
    full = allocate_obs_batch(sim, obs_config=pol.obs_layout.obs_config)
    build_obs(sim, out=full)
    s = CONTROLLED_SLOT
    want = act_policy_chunked(
        pol,
        full.raster_s1[:, s],
        full.raster_s4[:, s],
        full.raster_s16[:, s],
        full.scalars[:, s],
        full.action_mask[:, s],
        greedy=True,
    )
    assert torch.equal(got, want)


@pytest.mark.parametrize("setting", ["alone", "passive"])
def test_net_end_to_end_small(tiny_policy, setting: str) -> None:  # type: ignore
    pol = load_eval_policy(tiny_policy, device="cpu", label="tiny")
    cfg = pol.ckpt_config.game_config
    u1 = play_unit(lambda sim: NetController(pol, sim, seed=3), cfg, [1, 2], setting, ticks=60)
    u2 = play_unit(lambda sim: NetController(pol, sim, seed=3), cfg, [1, 2], setting, ticks=60)
    assert u1["per_world"] == u2["per_world"]


def test_paired_ratio_and_verdicts() -> None:
    r = paired_ratio([98, 100, 102, 99, 101], [100] * 5, n_bootstrap=200, seed=1)
    assert r["ratio"] == pytest.approx(1.0)
    assert r["ratio_ci95"][0] <= 1.0 <= r["ratio_ci95"][1]
    assert r["verdict"] == "meets_bar"
    low = paired_ratio([50, 52, 48, 51], [100, 101, 99, 100], n_bootstrap=200, seed=1)
    assert low["verdict"] == "below_bar"
    high = paired_ratio([150, 152, 148], [100, 101, 99], n_bootstrap=200, seed=1)
    assert high["verdict"] == "net_beats_oracle"
    with pytest.raises(ValueError):
        paired_ratio([1, 2], [1], n_bootstrap=10)


def test_cli_runs_and_reuses_units(tiny_policy, tmp_path: Path) -> None:  # type: ignore
    args = [
        "--net",
        f"tiny={tiny_policy}",
        "--settings",
        "alone",
        "--num-worlds",
        "2",
        "--ticks",
        "20",
        "--curve-every",
        "10",
        "--bootstrap-samples",
        "50",
        "--units-dir",
        str(tmp_path / "units"),
    ]
    assert main([*args, "--out", str(tmp_path / "a.json")]) == 0
    doc = json.loads((tmp_path / "a.json").read_text())
    assert set(doc["units"]) == {"alone__oracle", "alone__tiny"}
    assert doc["comparisons"]["alone"]["tiny"]["final_length"]["num_worlds"] == 2
    assert (tmp_path / "a.md").exists()
    assert main([*args, "--out", str(tmp_path / "b.json")]) == 0  # reuses both units
    doc_b = json.loads((tmp_path / "b.json").read_text())
    assert doc_b["comparisons"] == doc["comparisons"]
    with pytest.raises(FileExistsError):
        main([*args, "--out", str(tmp_path / "a.json")])
    with pytest.raises(ValueError):
        main(
            [
                *args[:-2],
                "--ticks",
                "21",
                "--units-dir",
                str(tmp_path / "units"),
                "--out",
                str(tmp_path / "c.json"),
            ]
        )
