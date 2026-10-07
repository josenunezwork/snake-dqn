"""Sight inputs (FRP-v5-S): E0 definition match, live/SIMD bit parity, per-snake layout, exact
zero-column warm start, config contract.

* **Definition.** ``src.game.sight_features`` is a port of the E0 probe's feature code
  (``research/train_smarter_e0_20261007/e0.py`` over ``research/trap_horizon_20261001``'s
  ``diagnose``); every function is compared with the research original on random worlds and on
  simulated worlds with long, self-trapping snakes, and the SIMD world snapshot is compared with
  the one E0's sampler built.
* **Parity.** The live ``Snake`` adapter and the ``BatchSim`` adapter give bit-identical inputs in
  dynamics lockstep (``PyRefGame``), and the full live evaluator vs ``run_simd_eval`` give
  bit-identical 67-D states and identical decisions for a 67-D hero with non-zero sight weights.
* **Layout.** Only a snake whose policy is 67 wide gets the inputs; 61-D snakes are untouched in
  both engines (with or without ``network.use_sight``).
* **Warm start.** Zero columns keep Q bitwise equal, row-wise and batched.
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest
import torch

from src.game import sight_features as sf

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "research" / "trap_horizon_20261001") not in sys.path:
    sys.path.insert(0, str(REPO / "research" / "trap_horizon_20261001"))

from research.train_smarter_e0_20261007 import e0  # noqa: E402
from research.trap_horizon_20261001 import diagnose as base  # noqa: E402

FRP3 = Path("/Users/josenunez/Projects/ml/snake-dqn/saved_snakes/frp3_m3_s12_u60000_20261005.pth")


# ---------------------------------------------------------------------------
# Constants and definitions vs E0
# ---------------------------------------------------------------------------
def test_constants_match_e0():
    assert sf.SIGHT_FEATURE_NAMES == e0.S_NAMES
    assert sf.SIGHT_FEATURE_COUNT == 6 and sf.SIGHT_INPUT_SIZE == 67 and sf.SIGHT_START == 61
    assert sf.E0_GRID_CELLS == e0.GRID_CELLS == 145 * 83
    assert sf.TAIL_SLACK == base.TAIL_SLACK
    assert sf.CARDINAL == base.CARDINAL
    from src.core.game_config import StateIndices

    assert (StateIndices.SIGHT_START, StateIndices.SIGHT_END) == (61, 67)
    assert StateIndices.SIGHT_OWN_FREE == 66 and StateIndices.SIGHT_LOG_LENGTH == 61


def _random_walk(gen, occupied: set, width: int, height: int, n: int) -> List[Tuple[int, int]]:
    for _ in range(200):
        start = (int(gen.integers(0, width)), int(gen.integers(0, height)))
        if start in occupied:
            continue
        body = [start]
        seen = {start}
        while len(body) < n:
            x, y = body[-1]
            options = [
                c
                for c in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))
                if 0 <= c[0] < width and 0 <= c[1] < height and c not in seen and c not in occupied
            ]
            if not options:
                break
            nxt = options[int(gen.integers(0, len(options)))]
            body.append(nxt)
            seen.add(nxt)
        if len(body) >= 2:
            return body
    return [start]


def _random_world(gen, width: int, height: int):
    occupied: set = set()
    others = []
    for _ in range(int(gen.integers(0, 5))):
        other = _random_walk(gen, occupied, width, height, int(gen.integers(3, 60)))
        occupied.update(other)
        others.extend(other)
    n = int(gen.integers(1, max(2, width * height // 3)))
    body = _random_walk(gen, occupied, width, height, n)
    # Occasional duplicated cell (pending-growth fill-in) and pending growth (len < length).
    if len(body) > 4 and gen.random() < 0.2:
        body = body + [body[-1]]
    length = len(body) + int(gen.integers(0, 4)) if gen.random() < 0.4 else len(body)
    head = body[0]
    food = set()
    for cell in ((head[0] + 1, head[1]), (head[0] - 1, head[1]), (head[0], head[1] + 1)):
        if gen.random() < 0.3:
            food.add(cell)
    for _ in range(int(gen.integers(0, 30))):
        food.add((int(gen.integers(0, width)), int(gen.integers(0, height))))
    direction = int(gen.integers(0, 4))
    snap = {
        "body": np.asarray(body, np.int64),
        "length": int(length),
        "direction": direction,
        "boost_frames": int(gen.integers(0, 3)),
        "others": np.asarray(others, np.int64).reshape(-1, 2),
        "food": np.asarray(sorted(food), np.int64).reshape(-1, 2),
    }
    meta = {
        "grid_width": width,
        "grid_height": height,
        "min_boost_length": 5,
        "boost_cost_frames": 3,
        "trail_food": True,
    }
    w, st = base.world_and_state(snap, meta)
    world = sf.SightWorld(width, height, w.blocked, w.food)
    hero = sf.SightHero(st.body, st.length, st.direction)
    return w, st, world, hero


@pytest.mark.parametrize("size", [(7, 5), (12, 9), (30, 20), (60, 40)])
def test_every_function_matches_the_research_code_on_random_worlds(size):
    gen = np.random.default_rng(1000 + size[0])
    compared = {"died": 0, "fractional": 0, "tail0": 0, "tail1": 0, "own_cap": 0}
    for _ in range(250):
        w, st, world, hero = _random_world(gen, *size)
        mask = [True] * 6
        ref_counts = e0.action_counts(w, st, mask)
        assert sf.move_counts(world, hero) == list(ref_counts[:3])
        for action in range(3):
            ref_next, _how = base.step_hero(w, st, action)
            got = sf.step_normal(world, hero, action)
            if ref_next is None:
                assert got is None
                compared["died"] += 1
                continue
            assert (got.body, got.length, got.direction) == (
                ref_next.body,
                ref_next.length,
                ref_next.direction,
            )
            for limit in (1, 5, max(1, st.length)):
                assert sf.tail_aware_count(world, got, limit) == base.tail_aware_count(
                    w, ref_next, limit
                )
        assert sf.own_release(hero) == base.own_release(st)
        assert sf.tail_reachable(world, hero) == e0.tail_reachable(w, st)
        assert sf.own_free(world, hero) == e0.own_free(w, st)
        ref = [float(v) for v in e0.s_features(w, st, ref_counts)]
        got_features = sf.sight_features(world, hero)
        assert got_features == ref  # exact float64 equality
        compared["fractional"] += int(any(0 < v < 1 for v in got_features[1:4]))
        compared["tail1" if got_features[4] else "tail0"] += 1
        compared["own_cap"] += int(got_features[5] == 2.0)
    # Coverage of the interesting branches.
    assert compared["died"] > 0 and compared["fractional"] > 0, compared
    assert compared["tail0"] > 0 and compared["tail1"] > 0, compared


def test_log_length_uses_e0_constant_whatever_the_board():
    world = sf.SightWorld(5, 5, set(), set())
    hero = sf.SightHero(((2, 2), (2, 3)), 2, 0)
    assert sf.sight_features(world, hero)[0] == math.log(2) / math.log(145 * 83)
    one = sf.SightHero(((2, 2),), 1, 0)  # L = 1: ln 1 = 0
    assert sf.sight_features(world, one)[0] == 0.0


# ---------------------------------------------------------------------------
# Live <-> SIMD lockstep parity (dynamics harness of tests/test_simd_vector61.py)
# ---------------------------------------------------------------------------
@pytest.fixture
def restore_config():
    from src.core.device_manager import DeviceManager
    from src.core.game_config import get_config, initialize_config

    saved = get_config()
    DeviceManager.override_device(torch.device("cpu"))
    yield
    initialize_config(saved)
    DeviceManager.reset_for_testing()


def _e0_sim_world(sim, env: int, slot: int):
    """E0's sampler snapshot (``e0.Sampler.world_state``) of one BatchSim row."""
    others = [
        base._ordered_cells(sim, env, s)
        for s in range(int(sim.S))
        if s != slot and bool(sim.alive[env, s])
    ]
    snap = {
        "body": base._ordered_cells(sim, env, slot),
        "length": int(sim.length[env, slot]),
        "direction": int(sim.direction[env, slot]),
        "boost_frames": int(sim.boost_frames[env, slot]),
        "others": np.concatenate(others) if others else np.zeros((0, 2), np.int64),
        "food": np.asarray(list(sim.food_cells[env]), dtype=np.int64).reshape(-1, 2),
    }
    meta = {
        "grid_width": int(sim.grid_w),
        "grid_height": int(sim.grid_h),
        "min_boost_length": int(sim.cfg.min_boost_length),
        "boost_cost_frames": int(sim.cfg.boost_length_cost_frames),
        "trail_food": bool(sim.v2),
    }
    return base.world_and_state(snap, meta)


def test_live_and_simd_sight_inputs_are_bit_identical_in_lockstep(restore_config):
    """Food-chasing snakes grow long and self-trap; every alive snake, every frame."""
    from src.simd_env.batch_sim import BatchSim
    from src.simd_env.parity import PyRefGame
    from tests.test_simd_vector61 import _CFG_GROW, _greedy_grow_actions, _install

    cfg = _CFG_GROW
    _install(cfg)
    seed, frames = 12, 500
    random.seed(seed)
    ref = PyRefGame(cfg, allow_respawn=True)
    bat = BatchSim(replace(cfg, num_envs=1), seeds=[seed], train_mode=True, allow_respawn=True)
    rows = 0
    lengths: List[int] = []
    values: List[List[float]] = []
    for frame in range(frames + 1):
        if frame:
            a = _greedy_grow_actions(ref, frame)
            ref.step(a)
            bat.step(np.asarray(a, dtype=np.int64).reshape(1, cfg.num_snakes))
        for s, snake in enumerate(ref.snakes):
            if not snake.is_alive:
                continue
            assert bool(bat.alive[0, s])
            live = sf.sight_features_for_snake(snake, ref.snakes, ref.food)
            simd = sf.sight_features_for_sim_row(bat, 0, s)
            assert live == simd, (frame, s, live, simd)
            w, st = _e0_sim_world(bat, 0, s)
            assert simd == [
                float(v) for v in e0.s_features(w, st, e0.action_counts(w, st, [1] * 6))
            ]
            live32 = np.asarray(live, np.float64).astype(np.float32)
            simd32 = np.asarray(simd, np.float64).astype(np.float32)
            assert np.array_equal(live32.view(np.uint32), simd32.view(np.uint32))
            rows += 1
            lengths.append(int(snake.length))
            values.append(simd)
    vals = np.asarray(values)
    assert rows > 1000
    assert max(lengths) >= 60
    assert int(((vals[:, 1:4] > 0) & (vals[:, 1:4] < 1)).any(axis=1).sum()) >= 20, "no pockets"
    assert int((vals[:, 4] == 0).sum()) > 0 and int((vals[:, 4] == 1).sum()) > 0
    assert int((vals[:, 5] < 2.0).sum()) > 0


# ---------------------------------------------------------------------------
# Per-snake layout in get_state
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("use_sight", [False, True])
def test_get_state_layout_is_per_snake(restore_config, use_sight):
    from src.core.game_config import get_config, initialize_config
    from src.simd_env.parity import PyRefGame
    from tests.test_simd_vector61 import _CFG_GROW, _greedy_grow_actions, _install

    _install(_CFG_GROW)
    if use_sight:
        cfg = get_config()
        initialize_config(replace(cfg, network=replace(cfg.network, use_sight=True, input_size=67)))
    random.seed(5)
    ref = PyRefGame(_CFG_GROW, allow_respawn=True)
    for frame in range(1, 60):
        ref.step(_greedy_grow_actions(ref, frame))
    alive = [s for s in ref.snakes if s.is_alive]
    assert len(alive) >= 2
    hero, other = alive[0], alive[1]
    base_state = hero.get_state(ref.snakes, ref.food, update_enemy_memory=False).numpy()
    other_state = other.get_state(ref.snakes, ref.food, update_enemy_memory=False).numpy()
    assert base_state.shape == (61,)
    hero.sight_inputs = True
    wide = hero.get_state(ref.snakes, ref.food, update_enemy_memory=False).numpy()
    assert wide.shape == (67,)
    assert np.array_equal(wide[:61].view(np.uint32), base_state.view(np.uint32))
    expected = np.asarray(sf.sight_features_for_snake(hero, ref.snakes, ref.food)).astype(
        np.float32
    )
    assert np.array_equal(wide[61:].view(np.uint32), expected.view(np.uint32))
    # The other snake is untouched by the hero's layout.
    again = other.get_state(ref.snakes, ref.food, update_enemy_memory=False).numpy()
    assert np.array_equal(again.view(np.uint32), other_state.view(np.uint32))

    class _Policy:
        input_size = 67

    hero.sight_inputs = None
    hero.policy = _Policy()
    assert hero.get_state(ref.snakes, ref.food, update_enemy_memory=False).shape == (67,)
    _Policy.input_size = 61
    assert hero.get_state(ref.snakes, ref.food, update_enemy_memory=False).shape == (61,)


def test_sight_needs_the_free_space_base(restore_config):
    from src.simd_env.parity import PyRefGame
    from tests.test_simd_vector61 import _CFG_SMALL, _install

    _install(_CFG_SMALL, use_free_space=False, max_length=100)
    random.seed(1)
    ref = PyRefGame(_CFG_SMALL)
    snake = ref.snakes[0]
    snake.sight_inputs = True
    with pytest.raises(ValueError, match="61-D free-space"):
        snake.get_state(ref.snakes, ref.food)


# ---------------------------------------------------------------------------
# Config contract
# ---------------------------------------------------------------------------
def test_network_contract_for_sight():
    from src.core.game_config import NetworkSettings, expected_input_size, validate_network_contract

    ok = NetworkSettings(input_size=67, use_free_space=True, use_sight=True)
    validate_network_contract(ok)
    assert expected_input_size(ok) == 67
    with pytest.raises(ValueError, match="requires network.use_free_space"):
        validate_network_contract(NetworkSettings(input_size=67, use_sight=True))
    with pytest.raises(ValueError, match="must be 67"):
        validate_network_contract(
            NetworkSettings(input_size=61, use_free_space=True, use_sight=True)
        )
    with pytest.raises(ValueError, match="must be 61"):
        validate_network_contract(NetworkSettings(input_size=67, use_free_space=True))
    assert NetworkSettings().use_sight is False


def test_yaml_schema_accepts_use_sight(tmp_path, setup_config):
    from src.core.config_loader import load_and_initialize_config
    from src.core.game_config import GameConfig

    path = tmp_path / "sight.yaml"
    path.write_text("network:\n  input_size: 67\n  use_free_space: true\n  use_sight: true\n")
    load_and_initialize_config(str(path))
    assert GameConfig.USE_SIGHT is True and GameConfig.INPUT_SIZE == 67
    bad = tmp_path / "bad.yaml"
    bad.write_text("network:\n  input_size: 61\n  use_free_space: true\n  use_sight: true\n")
    with pytest.raises(Exception):
        load_and_initialize_config(str(bad))


def test_recipe_observation_label_for_67():
    import inspect

    from src.training import apex_recipe

    source = inspect.getsource(apex_recipe.ApexRecipe._build)
    assert '"vector61+sight6"' in source and "input_size == 67" in source


# ---------------------------------------------------------------------------
# Exact zero-column warm start
# ---------------------------------------------------------------------------
def _synthetic_checkpoint(seed: int = 7) -> dict:
    from src.model.apex_network import ApexNetwork

    torch.manual_seed(seed)
    net = ApexNetwork(61, 512, 6)
    target = ApexNetwork(61, 512, 6)
    return {
        "dqn_state_dict": net.state_dict(),
        "target_dqn_state_dict": target.state_dict(),
        "optimizer_state_dict": {"state": {}},
        "input_size": 61,
        "hidden_size": 512,
        "output_size": 6,
        "gamma": 0.99,
        "n_step": 3,
        "apex_config": {"input_size": 61, "gamma": 0.99, "reward_contract": {"x": 1}},
        "config": {"input_size": 61},
        "reward_contract": {"death": -12.0},
    }


def _q_equal(src_sd: dict, dst_sd: dict, states61: np.ndarray, sight: np.ndarray) -> None:
    from src.model.apex_network import ApexNetwork

    old = ApexNetwork(61, 512, 6)
    old.load_state_dict(src_sd)
    new = ApexNetwork(67, 512, 6)
    new.load_state_dict(dst_sd)
    old.eval()
    new.eval()
    x61 = torch.from_numpy(np.ascontiguousarray(states61, np.float32))
    x67 = torch.from_numpy(np.ascontiguousarray(np.concatenate([states61, sight], 1), np.float32))
    with torch.no_grad():
        for batch in (1, 7, 256):
            for start in range(0, min(len(x61), 512), batch):
                a = old(x61[start : start + batch])
                b = new(x67[start : start + batch])
                assert torch.equal(a, b)
                assert torch.equal(a.argmax(1), b.argmax(1))


def test_widen_checkpoint_for_sight_is_exact():
    import copy

    from src.scripts.widen_input import widen_checkpoint_for_sight

    ck = _synthetic_checkpoint()
    src = copy.deepcopy(ck)
    summary = widen_checkpoint_for_sight(ck)
    assert summary["padded_tensors"] == 2
    assert ck["input_size"] == 67
    assert ck["apex_config"]["input_size"] == 67 and ck["config"]["input_size"] == 67
    assert ck["state_layout"] == sf.SIGHT_STATE_LAYOUT
    assert "optimizer_state_dict" not in ck
    assert ck["reward_contract"] == src["reward_contract"]  # kept (unlike widen_input main)
    for key in ("dqn_state_dict", "target_dqn_state_dict"):
        for name, tensor in ck[key].items():
            if name == "feature_layer.0.weight":
                assert torch.equal(tensor[:, :61], src[key][name])
                assert torch.equal(tensor[:, 61:], torch.zeros(512, 6))
            else:
                assert torch.equal(tensor, src[key][name])
    gen = np.random.default_rng(3)
    states = gen.uniform(-1, 1, (512, 61)).astype(np.float32)
    sight = gen.uniform(0, 2, (512, 6)).astype(np.float32)
    _q_equal(src["dqn_state_dict"], ck["dqn_state_dict"], states, sight)
    with pytest.raises(ValueError):
        widen_checkpoint_for_sight(ck)  # already 67 wide


@pytest.mark.skipif(not FRP3.is_file(), reason="frp3-s12 checkpoint not present")
def test_widened_frp3_q_is_bitwise_equal():
    import copy

    from src.scripts.widen_input import widen_checkpoint_for_sight

    ck = torch.load(FRP3, map_location="cpu", weights_only=False)
    src = copy.deepcopy(ck["dqn_state_dict"])
    widen_checkpoint_for_sight(ck)
    gen = np.random.default_rng(11)
    states = gen.uniform(-1, 1, (512, 61)).astype(np.float32)
    sight = gen.uniform(0, 2, (512, 6)).astype(np.float32)
    _q_equal(src, ck["dqn_state_dict"], states, sight)


# ---------------------------------------------------------------------------
# Full live evaluator vs run_simd_eval with a 67-D hero (non-zero sight weights)
# ---------------------------------------------------------------------------
def _sight_checkpoint(tmp_path: Path, name: str, seed: int, width: int) -> Tuple[str, str]:
    from src.model.apex_network import ApexNetwork

    torch.manual_seed(seed)
    net = ApexNetwork(input_size=width, hidden_size=32, output_size=6)
    with torch.no_grad():
        for param in net.parameters():
            param.mul_(3.0)
        if width == 67:
            # Make the sight columns decisive so decisions depend on them.
            net.feature_layer[0].weight[:, 61:].mul_(20.0)
    path = tmp_path / f"{name}.pth"
    torch.save({"dqn_state_dict": net.state_dict(), "input_size": width, "hidden_size": 32}, path)
    return ("checkpoint", str(path))


@pytest.mark.parametrize("veto", [False, True])
def test_live_and_simd_67d_hero_states_and_decisions_are_identical(
    setup_config, tmp_path, monkeypatch, veto
):
    from src.core.config_loader import load_and_initialize_config
    from tests.test_simd_vector61_policy import (
        SIMD_ONLY_KEYS,
        TINY_YAML,
        _compare,
        _run_live,
        _run_simd,
    )

    cfg = tmp_path / "tiny_v61.yaml"
    cfg.write_text(TINY_YAML)
    load_and_initialize_config(str(cfg))
    try:
        hero = _sight_checkpoint(tmp_path, "hero67", 1, 67)
        rival_a = _sight_checkpoint(tmp_path, "rival_a", 2, 61)
        rival_b = _sight_checkpoint(tmp_path, "rival_b", 3, 61)
        seeds = (3, 4, 5)
        roster = [rival_a, ("scripted", "random_safe"), rival_b, hero]
        rosters = {s: list(roster) for s in seeds}
        live_records, live_actions, live_states, trimmed = _run_live(
            monkeypatch, hero, rosters, 250, seeds, "tiny-v67", veto
        )
        simd_records, simd_actions, _stats, simd_states = _run_simd(
            monkeypatch, hero, rosters, 250, seeds, "tiny-v67", veto
        )
    finally:
        random.seed()
    assert trimmed == 0
    report = _compare(live_actions, simd_actions)
    assert report["first_divergence"] is None, report
    assert report["matches"] == report["decisions"] > 500
    sight_rows = 0
    for key in sorted(set(live_states) | set(simd_states)):
        live, simd = live_states[key], simd_states[key]
        if live.shape == (67,):
            sight_rows += 1
            assert key[2] in (0, 4)  # the 67-D checkpoint's slots
            assert np.array_equal(live.view(np.uint32), simd.view(np.uint32)), key
        else:
            assert live.shape == (61,) and key[2] not in (0, 4)
            assert np.array_equal(live.view(np.uint32), simd[:61].view(np.uint32)), key
            assert not simd[61:].any()
    assert sight_rows > 200
    for live, simd in zip(live_records, simd_records):
        assert {k: v for k, v in simd.items() if k not in SIMD_ONLY_KEYS} == live


def test_61d_runs_are_unchanged_by_the_sight_plumbing(setup_config, tmp_path, monkeypatch):
    """A 61-D-only SIMD run binds no sight rows and keeps the 61-wide runtime."""
    from src.core.config_loader import load_and_initialize_config
    from src.simd_env.vector61_policy import Vector61Runtime
    from tests.test_simd_vector61_policy import TINY_YAML, _run_simd

    cfg = tmp_path / "tiny_v61.yaml"
    cfg.write_text(TINY_YAML)
    load_and_initialize_config(str(cfg))
    widths: List[int] = []
    original = Vector61Runtime.bind

    def spy(self, sim, controlled, sight=None):
        original(self, sim, controlled, sight=sight)
        widths.append(self.width)
        assert not self.sight.any()

    monkeypatch.setattr(Vector61Runtime, "bind", spy)
    try:
        hero = _sight_checkpoint(tmp_path, "hero61", 1, 61)
        roster = [_sight_checkpoint(tmp_path, "r", 2, 61), ("scripted", "random_safe")] * 2
        _run_simd(monkeypatch, hero, {3: roster}, 30, (3,), "tiny-v61", False)
    finally:
        random.seed()
    assert widths == [61]


def test_runtime_rejects_inconsistent_sight_masks():
    from src.simd_env.batch_sim import BatchSim
    from src.simd_env.parity import build_parity_config
    from src.simd_env.vector61_featurizer import Vector61Params
    from src.simd_env.vector61_policy import Vector61Runtime

    cfg = replace(build_parity_config(num_snakes=3), num_envs=1)
    sim = BatchSim(cfg, seeds=[1], train_mode=True)
    params = Vector61Params.from_game_config(cfg)
    runtime = Vector61Runtime(params=replace(params, use_free_space=True))
    controlled = np.array([[True, False, True]])
    with pytest.raises(ValueError, match="subset|controlled"):
        runtime.bind(sim, controlled, sight=np.array([[False, True, False]]))
    runtime.bind(sim, controlled, sight=np.array([[True, False, False]]))
    assert runtime.width == 67
    runtime.prepare(sim)
    states, _ = runtime.selection(np.array([[0, 0], [0, 2]]))
    assert states.shape == (2, 67)
    expected = np.asarray(sf.sight_features_for_sim_row(sim, 0, 0)).astype(np.float32)
    assert np.array_equal(states[0, 61:].view(np.uint32), expected.view(np.uint32))
    assert not states[1, 61:].any()


# ---------------------------------------------------------------------------
# Web serving: 61-D unchanged, 67-D served forward-only
# ---------------------------------------------------------------------------
def test_web_session_serves_a_67d_checkpoint_forward_only(tmp_path, monkeypatch):
    from src.core import game_config
    from src.scripts.widen_input import widen_checkpoint_for_sight
    from web.backend import session as session_mod

    prev = game_config._current_config
    saved = tmp_path / "saved_snakes"
    saved.mkdir()
    monkeypatch.setattr(session_mod, "REPO_ROOT", str(tmp_path))
    monkeypatch.setattr(session_mod, "SAVED_DIR", str(saved))
    try:
        ck = _synthetic_checkpoint(5)
        torch.save(dict(ck), saved / "plain61.pth")
        widen_checkpoint_for_sight(ck)
        torch.save(ck, saved / "sight67.pth")
        session = session_mod.GameSession()
        session.load_checkpoint("plain61.pth")
        assert session.last_error is None
        hero = session.game.snakes[0]
        assert hero.policy.input_size == 61
        assert hero.get_state(session.game.snakes, session.game.food).shape == (61,)
        session.load_checkpoint("sight67.pth")
        assert session.last_error is None, session.last_error
        hero = session.game.snakes[0]
        assert hero.policy.input_size == 67
        for _ in range(5):
            session.step()
        state = hero.get_state(session.game.snakes, session.game.food, update_enemy_memory=False)
        assert state.shape == (67,)
        from web.backend.serialize import _inspector_groups

        groups = _inspector_groups(67, "vector61")
        assert groups[-1]["start"] == 61 and groups[-1]["end"] == 67
        session.set_mode("train")
        assert session.mode == "watch"  # never trains a 67-D net on the 61-D web learner
    finally:
        game_config._current_config = prev
