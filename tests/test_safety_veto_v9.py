"""Tests for the opt-in v9 veto (v8 with opponent-aware enclosure forecasting).

Pure and constructed-state tests only: nothing here plays a game or a rollout (the
episode runners are made fatal for the whole module).
"""

from __future__ import annotations

import dataclasses
import hashlib
import random
from collections import deque
from pathlib import Path

import numpy as np
import pytest
import torch

from src.core import game_config
from src.core.game_config import GameConfig, get_config
from src.evaluation.safety_veto_v3 import grid_for, static_blocked, tail_aware_reachable
from src.evaluation.safety_veto_v6 import opponent_head_reach
from src.evaluation.safety_veto_v8 import SpaceAndHeadVeto
from src.evaluation.safety_veto_v9 import (
    HAZARD_MODES,
    NEVER,
    OpponentForecastVeto,
    block_map,
    forecast_reachable,
    install_opponent_forecast_veto,
    method_for,
    opponent_arrivals,
    rescue_choice,
    validate_forecast_frames,
    validate_hazard,
)
from tests.test_safety_veto_v5 import make_snake, random_states
from tests.test_safety_veto_v6 import HEAD_Q, head_on_world

REPO = Path(__file__).resolve().parents[1]
SS = 10
# Released v2 and v8 (served Watch hero), retired v3/v4, screened v5..v7: unchanged by v9.
FROZEN = {
    "safety_veto.py": "1b62d15c48987584533efbefdf3fd84e1e3f2e22cfe70dbb82b43ec57169c428",
    "safety_veto_v3.py": "ed3a6d860b09afd982bc6c87ea0a86566455dfcf9562133d1772e595b4bb5be1",
    "safety_veto_v4.py": "3f0881afb7ff8ff980c9b425ef40134f127cc90f1f40260aac39f2264ed44578",
    "safety_veto_v5.py": "d86d084e7778fc514c4932b27f3750f5f11543e3c7afa44571869407870ec86c",
    "safety_veto_v6.py": "a6117cb98383f9f28bf8ebcf22d2ef63d7a03995734a36fb96bb1bf8bb1757d5",
    "safety_veto_v7.py": "56ff7009ce2e0c4c93b6570336b35d48341757fc53b386d309b00126f67e2980",
    "safety_veto_v8.py": "faf3695fa9d60550f1f681c04b8c8aba0447fecaa34cd75f16f75efe91e4ac05",
}
LAMBDAS = (0.0, 4.0, 8.0, 16.0)
NORMAL_ONLY = [True, True, True, False, False, False]


@pytest.fixture(autouse=True)
def no_episodes(monkeypatch):
    """Every episode runner is fatal in this module."""
    from src.scripts import tournament_eval as te
    from src.simd_env import eval_engine as ee

    def boom(*_args, **_kwargs):
        raise AssertionError("an episode runner was called in a constructed-state test")

    monkeypatch.setattr(te, "rollout", boom)
    monkeypatch.setattr(ee, "run_simd_eval", boom)


@pytest.fixture
def mechanics(setup_config, monkeypatch):
    """Set ``GameConfig.MECHANICS_VERSION`` for one test (restored by monkeypatch)."""

    def set_version(version):
        config = get_config()
        game = dataclasses.replace(config.game, mechanics_version=int(version))
        monkeypatch.setattr(game_config, "_current_config", dataclasses.replace(config, game=game))
        assert GameConfig.MECHANICS_VERSION == int(version)

    return set_version


def _strip_timing(value):
    if isinstance(value, dict):
        return {k: _strip_timing(v) for k, v in value.items() if "seconds" not in k}
    return value


def gap_world(opponent_length=3, board=(40, 30), hero_length=10):
    """Hero at (16,15) heading right; a wall column x=17 with one gap at y=15; an opponent
    head two cells behind the gap, inside the big right region (heading left).

    Straight enters the gap; the opponent reaches the gap's inner neighbour at frame 1 and
    the gap at frame 2, so the hero's forecast area through the gap is the gap cell alone,
    while the static flood sees the whole right region.
    """
    w, h = board
    hero = make_snake(
        [(16 - i, 15) for i in range(hero_length)], (1, 0), width=w * SS, height=h * SS
    )
    wall_cells = [(17, y) for y in range(h) if y != 15]
    wall = make_snake(wall_cells, (0, -1), width=w * SS, height=h * SS, sid=2)
    opponent = make_snake(
        [(19 + i, 15) for i in range(opponent_length)], (-1, 0), width=w * SS, height=h * SS, sid=1
    )
    return hero, [hero, opponent, wall]


GAP_Q = [1.0, 5.0, 2.0, -1.0, -1.0, -1.0]


# ---------------------------------------------------------------- frozen sources


class TestFrozenSources:
    def test_released_retired_and_screened_veto_bytes_are_unchanged(self):
        for name, sha in FROZEN.items():
            source = REPO / "src/evaluation" / name
            assert hashlib.sha256(source.read_bytes()).hexdigest() == sha, name


# ---------------------------------------------------------------- arguments


class TestArguments:
    def test_validation(self):
        assert validate_forecast_frames(0) == 0 and validate_forecast_frames(np.int64(8)) == 8
        for bad in (-1, 65, True, 2.0, "4", None):
            with pytest.raises(ValueError):
                validate_forecast_frames(bad)
        assert validate_hazard("hard") == "hard" and validate_hazard("soft") == "soft"
        with pytest.raises(ValueError):
            validate_hazard("medium")
        with pytest.raises(ValueError):
            OpponentForecastVeto(-1.0, 4)

    def test_method_and_descriptor_carry_the_identity(self):
        assert method_for(8, 4, "hard") == (
            "free-space-veto/v9-opponent-forecast(lambda=8.0,k=4,hazard=hard)"
        )
        veto = OpponentForecastVeto(8.0, 16, "soft", reference_lambda=8.0)
        descriptor = veto.descriptor()
        v8 = SpaceAndHeadVeto(8.0).descriptor()
        assert descriptor["method"] == method_for(8.0, 16, "soft")
        assert descriptor["forecast_frames"] == 16 and descriptor["forecast_hazard"] == "soft"
        assert {k: v for k, v in descriptor.items() if k in v8 and k != "method"} == {
            k: v for k, v in v8.items() if k != "method"
        }
        assert "reference_lambda" not in descriptor  # a diagnostic, not the identity

    def test_record_is_accepted_by_the_strict_wrapper_validator(self, setup_config):
        from src.evaluation.strict_promotion import _validate_candidate_wrapper_probe

        veto = OpponentForecastVeto(8.0, 4, "hard")
        for me, roster, q, mask, base in random_states(11, 30):
            veto.apply(me, roster, q, mask, base)
        _validate_candidate_wrapper_probe(veto.record(), veto.descriptor())
        assert veto.record()["counters"]["decisions"] == 30

    def test_install_requires_an_ai_snake(self, setup_config):
        class Hooked:
            safety_veto = None

        snake = Hooked()
        veto = install_opponent_forecast_veto(snake, 8.0, 4, "hard", reference_lambda=8.0)
        assert snake.safety_veto is veto and veto.reference_lambda == 8.0
        with pytest.raises(TypeError):
            install_opponent_forecast_veto(object(), 8.0, 4)


# ---------------------------------------------------------------- identity with v8


class TestIdenticalToV8WhenDisabled:
    @pytest.mark.parametrize("lam", LAMBDAS)
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_k0_is_v8_decision_for_decision(self, setup_config, lam, seed):
        v8, v9 = SpaceAndHeadVeto(lam), OpponentForecastVeto(lam, 0)
        actions8, actions9 = [], []
        for me, roster, q, mask, base in random_states(seed, 150):
            actions8.append(v8.apply(me, roster, q, mask, base))
            actions9.append(v9.apply(me, roster, q, mask, base))
        assert actions9 == actions8
        assert v9.counters.to_dict() == v8.counters.to_dict()
        diag = v9.diagnostics_record()
        assert diag["forecast_builds"] == diag["rescue_decisions"] == 0
        assert diag["head_risky_vetoes"] == v8.diagnostics_record()["head_risky_vetoes"]
        assert diag["rerank_changes"] == v8.diagnostics_record()["v7"]["rerank_changes"]

    @pytest.mark.parametrize("version", [1, 2])
    @pytest.mark.parametrize("lam", LAMBDAS)
    def test_k0_is_v8_on_head_on_worlds(self, mechanics, version, lam):
        mechanics(version)
        for hero_length, opponent_length in ((12, 15), (40, 12), (30, 30)):
            hero, opponent = head_on_world(hero_length, opponent_length)
            roster = [hero, opponent]
            for base in range(6):
                q = list(HEAD_Q)
                expected = SpaceAndHeadVeto(lam).apply(hero, roster, q, [True] * 6, base)
                got = OpponentForecastVeto(lam, 0).apply(hero, roster, q, [True] * 6, base)
                assert got == expected, (hero_length, opponent_length, base)

    @pytest.mark.parametrize("k", [1, 4, 16])
    @pytest.mark.parametrize("hazard", HAZARD_MODES)
    def test_no_opponent_differs_from_v8_only_by_rescues(self, setup_config, k, hazard):
        v8, v9 = SpaceAndHeadVeto(8.0), OpponentForecastVeto(8.0, k, hazard)
        differ = 0
        for me, _roster, q, mask, base in random_states(5, 150):
            before = v9.v9.rescue_switches
            got, expected = v9.apply(me, [me], q, mask, base), v8.apply(me, [me], q, mask, base)
            if v9.v9.rescue_switches == before:
                assert got == expected
            else:
                assert got != expected
                differ += 1
        diag = v9.diagnostics_record()
        assert diag["forecast_builds"] > 0 and diag["spacious_tightened"] == 0
        assert diag["landing_tightened"] == 0 and differ == diag["rescue_switches"] > 0
        assert v9.counters.to_dict() == v8.counters.to_dict()  # rescues stay no_spacious

    def test_reference_counts_differences_from_v8(self, setup_config):
        v8 = SpaceAndHeadVeto(8.0)
        v9 = OpponentForecastVeto(8.0, 8, "hard", reference_lambda=8.0)
        differ = 0
        for me, roster, q, mask, base in random_states(6, 200):
            differ += int(
                v9.apply(me, roster, q, mask, base) != v8.apply(me, roster, q, mask, base)
            )
        diag = v9.diagnostics_record()
        assert diag["reference_decisions"] == 200
        assert diag["action_differs_from_reference"] == differ > 0
        assert _strip_timing(diag["reference"]) == _strip_timing(v8.diagnostics_record())


# ---------------------------------------------------------------- hazard map


def brute_arrivals(snake, others, grid, k):
    """Independent dict BFS of the module docstring's arrival definition."""
    out = []
    occupied = set()
    for body in [snake, *others]:
        if body is snake or (body.is_alive and body.segments):
            occupied |= {grid.to_cell(*p) for p in body.segments}

    def free(c):
        return grid.in_bounds(c) and c not in occupied

    for other in others:
        if other is snake or not other.is_alive or not other.segments:
            continue
        reach = opponent_head_reach(snake, [other], grid)
        speed = 2 if other.length >= GameConfig.MIN_BOOST_LENGTH else 1
        arrival = {c: 1 for c in reach if grid.in_bounds(c)}
        dist = {c: 0 for c in arrival if free(c)}
        queue = deque(dist)
        while queue:
            c = queue.popleft()
            for nb in ((c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)):
                if nb in dist or nb in arrival or not free(nb):
                    continue
                d = dist[c] + 1
                frame = 1 + (d + speed - 1) // speed
                if frame > k:
                    continue
                dist[nb] = d
                arrival[nb] = frame
                queue.append(nb)
        out.append((max(1, other._logical_length()), arrival))
    return out


class TestHazardMap:
    @pytest.mark.parametrize("k", [1, 2, 5, 9])
    def test_arrivals_match_an_independent_bfs(self, setup_config, k):
        checked = 0
        for me, roster, _q, _mask, _base in random_states(21, 60):
            grid = grid_for(me)
            fast = opponent_arrivals(me, roster, grid, k)
            slow = brute_arrivals(me, roster, grid, k)
            assert len(fast) == len(slow)
            for (lf, arr), (ls, cells) in zip(fast, slow):
                assert lf == ls
                got = {(int(x), int(y)): int(arr[x, y]) for x, y in zip(*np.nonzero(arr != NEVER))}
                assert got == cells
                assert max(got.values()) <= k
                checked += 1
        assert checked > 20

    def test_frame_one_is_v6_reach(self, setup_config):
        for me, roster, _q, _mask, _base in random_states(22, 40):
            grid = grid_for(me)
            for other, (_l, arr) in zip(
                [o for o in roster if o is not me and o.is_alive],
                opponent_arrivals(me, roster, grid, 3),
            ):
                reach = {c for c in opponent_head_reach(me, [other], grid) if grid.in_bounds(c)}
                assert {(int(x), int(y)) for x, y in zip(*np.nonzero(arr == 1))} == reach

    @pytest.mark.parametrize("version", [1, 2])
    def test_hero_wins_closes_one_frame_later(self, mechanics, version):
        mechanics(version)
        arrival = np.full((4, 4), NEVER, dtype=np.int16)
        arrival[1, 1], arrival[2, 2], arrival[3, 3] = 1, 3, 6
        # hero 40 vs opponent logical 10: wins while 40 >= 1.15 * (10 + a), a <= 24.
        block = block_map([(10, arrival)], 40, 6)
        bump = 1 if version == 2 else 0
        assert (block[1, 1], block[2, 2], block[3, 3]) == (1 + bump, 3 + bump, 6 + bump)
        assert block[0, 0] == NEVER
        # hero 12 vs 10: 12 >= 1.15 * 11 fails at frame 1: never wins.
        assert block_map([(10, arrival)], 12, 6)[1, 1] == 1
        # Two opponents: the minimum, each with its own rule.
        other = np.full((4, 4), NEVER, dtype=np.int16)
        other[2, 2] = 2
        assert block_map([(10, arrival), (100, other)], 40, 6)[2, 2] == 2

    def test_forecast_reachable_without_hazard_is_v3_count(self, setup_config):
        rng = random.Random(3)
        for me, roster, _q, _mask, _base in random_states(23, 80):
            grid = grid_for(me)
            blocked = static_blocked(me, roster, grid)
            release = {grid.to_cell(*p): rng.randint(0, 8) for p in me.segments}
            start = grid.to_cell(*me.segments[0])
            release.pop(start, None)
            for cap in (1, 7, 40, 500):
                expected = tail_aware_reachable(start, 0, blocked, release, grid.in_bounds, cap)
                for hazard in HAZARD_MODES:
                    got = forecast_reachable(
                        start, blocked, release, None, grid.in_bounds, cap, hazard
                    )
                    assert got == expected

    def test_forecast_counts_only_shrink(self, setup_config):
        for me, roster, _q, _mask, _base in random_states(24, 60):
            grid = grid_for(me)
            arrivals = opponent_arrivals(me, roster, grid, 6)
            if not arrivals:
                continue
            block = block_map(arrivals, me.length, 6).tolist()
            blocked = static_blocked(me, roster, grid) | {grid.to_cell(*p) for p in me.segments}
            hx, hy = grid.to_cell(*me.segments[0])
            for start in ((hx + 1, hy), (hx - 1, hy), (hx, hy + 1), (hx, hy - 1)):
                static = tail_aware_reachable(start, 0, blocked, {}, grid.in_bounds, 200)
                hard = forecast_reachable(start, blocked, {}, block, grid.in_bounds, 200, "hard")
                soft = forecast_reachable(start, blocked, {}, block, grid.in_bounds, 200, "soft")
                assert hard <= soft <= static


# ---------------------------------------------------------------- behaviour


class TestForecastBehaviour:
    @pytest.mark.parametrize("k", [2, 4, 8, 16])
    def test_gap_being_closed_by_an_opponent_is_avoided_hard(self, setup_config, k):
        hero, roster = gap_world()
        assert SpaceAndHeadVeto(8.0).apply(hero, roster, GAP_Q, NORMAL_ONLY, 1) == 1
        veto = OpponentForecastVeto(8.0, k, "hard", reference_lambda=8.0)
        action = veto.apply(hero, roster, GAP_Q, NORMAL_ONLY, 1)
        assert action == 2  # the higher-Q open turn
        diag = veto.diagnostics_record()
        assert diag["spacious_tightened"] >= 1 and diag["action_differs_from_reference"] == 1
        assert veto.record()["counters"]["vetoes_applied"] == 1

    def test_gap_v6_does_not_see_it(self, setup_config):
        """The opponent cannot reach the gap next frame: v6/v8's head layer is silent."""
        hero, roster = gap_world()
        veto = SpaceAndHeadVeto(8.0)
        veto.apply(hero, roster, GAP_Q, NORMAL_ONLY, 1)
        assert veto.diagnostics_record()["head_risky_decisions"] == 0

    def test_gap_soft_does_not_cut_connectivity(self, setup_config):
        hero, roster = gap_world()
        veto = OpponentForecastVeto(8.0, 4, "soft")
        assert veto.apply(hero, roster, GAP_Q, NORMAL_ONLY, 1) == 1

    def test_gap_winner_hero_is_not_blocked_by_a_tie(self, mechanics):
        """A hero that wins every head-on there only loses cells the opponent reaches
        strictly first; the gap's inner neighbour is reached at frame 1 by the opponent and
        at frame 2 by the hero, so straight is still closed."""
        mechanics(2)
        hero, roster = gap_world(opponent_length=3, hero_length=60)
        veto = OpponentForecastVeto(8.0, 4, "hard")
        assert veto.apply(hero, roster, GAP_Q, NORMAL_ONLY, 1) == 2

    def test_far_opponent_with_short_k_changes_nothing(self, setup_config):
        hero, roster = gap_world()
        # Move the opponent 12 cells away from the gap: at k = 4 it cannot get there.
        opponent = roster[1]
        opponent.segments = [((30 + i) * SS, 15 * SS) for i in range(3)]
        assert OpponentForecastVeto(8.0, 4, "hard").apply(hero, roster, GAP_Q, NORMAL_ONLY, 1) == 1

    def test_rescue_picks_the_largest_forecast_area(self, setup_config):
        q = [0.0, 3.0, 1.0, 2.5, 0.5, -1.0]
        areas = {0: 4.0, 1: 2.0, 2: 9.0, 3: 9.0, 4: 1.0, 5: 0.0}
        mask = [True, True, True, True, True, False]
        assert rescue_choice(q, mask, 1, areas.__getitem__) == 3  # tie 2/3 -> higher q
        assert rescue_choice(q, [True, True, False, False, False, False], 1, areas.__getitem__) == 0
        flat = {a: 5.0 for a in range(6)}
        assert rescue_choice(q, mask, 1, flat.__getitem__) == 1  # nobody strictly larger
        assert rescue_choice(q, [False] * 6, 4, areas.__getitem__) == 4

    @pytest.mark.parametrize("hazard", HAZARD_MODES)
    def test_rescue_never_switches_into_a_losing_head_on(self, setup_config, hazard):
        """A v6-risky action (head-on the hero loses next frame) has forecast area 0 in both
        modes, so the rescue can never prefer it to the base action."""
        from src.evaluation.safety_veto_v3 import grid_for
        from src.evaluation.safety_veto_v6 import head_risky_actions

        veto = OpponentForecastVeto(8.0, 8, hazard)
        switches = 0
        for me, roster, q, mask, base in random_states(61, 400):
            before = veto.v9.rescue_switches
            action = veto.apply(me, roster, q, mask, base)
            if veto.v9.rescue_switches > before:
                switches += 1
                grid = grid_for(me)
                risky, _ = head_risky_actions(me, opponent_head_reach(me, roster, grid), grid)
                assert not risky[action]
        assert switches > 0

    def test_soft_closed_start_counts_zero(self, setup_config):
        block = [[NEVER] * 3 for _ in range(3)]
        block[1][1] = 1
        in_bounds = lambda c: 0 <= c[0] < 3 and 0 <= c[1] < 3  # noqa: E731
        for hazard in HAZARD_MODES:
            assert forecast_reachable((1, 1), set(), {}, block, in_bounds, 9, hazard) == 0
        block[1][1], block[0][1] = NEVER, 1
        assert forecast_reachable((1, 1), set(), {}, block, in_bounds, 9, "soft") == 8.5
        assert forecast_reachable((1, 1), set(), {}, block, in_bounds, 9, "hard") == 8

    def test_reference_never_changes_decisions(self, setup_config):
        for k, hazard in ((4, "hard"), (8, "soft")):
            plain = OpponentForecastVeto(8.0, k, hazard)
            referenced = OpponentForecastVeto(8.0, k, hazard, reference_lambda=8.0)
            for me, roster, q, mask, base in random_states(62, 150):
                assert plain.apply(me, roster, q, mask, base) == referenced.apply(
                    me, roster, q, mask, base
                )
            assert plain.record() == referenced.record()

    def test_rescue_fires_only_with_forecast_and_stays_no_spacious(self, setup_config):
        """Random coiled heroes: the rescue only ever changes no_spacious decisions."""
        v8 = SpaceAndHeadVeto(8.0)
        v9 = OpponentForecastVeto(8.0, 4, "hard")
        for me, roster, q, mask, base in random_states(31, 300):
            before = v9.v9.rescue_switches
            outcome_before = v9.counters.fallback_no_spacious
            v9.apply(me, roster, q, mask, base)
            v8.apply(me, roster, q, mask, base)
            if v9.v9.rescue_switches > before:
                assert v9.counters.fallback_no_spacious == outcome_before + 1
        diag = v9.diagnostics_record()
        assert 0 < diag["rescue_switches"] <= diag["rescue_decisions"] <= diag["no_spacious"]
        assert diag["no_spacious"] >= v8.counters.fallback_no_spacious

    @pytest.mark.parametrize("hazard", HAZARD_MODES)
    def test_deterministic_and_identities(self, setup_config, hazard):
        runs = []
        for _ in range(2):
            veto = OpponentForecastVeto(8.0, 8, hazard, reference_lambda=8.0)
            actions = [
                veto.apply(me, roster, q, mask, base)
                for me, roster, q, mask, base in random_states(41, 120)
            ]
            runs.append((actions, veto.record(), _strip_timing(veto.diagnostics_record())))
        assert runs[0] == runs[1]
        _, record, diag = runs[0]
        counters = record["counters"]
        assert counters["decisions"] == diag["decisions"] == 120
        assert counters["kept_base"] == diag["kept"]
        assert counters["vetoes_applied"] == diag["vetoes_applied"]
        assert counters["fallback_no_spacious"] == diag["no_spacious"]
        assert diag["head_risky_decisions"] == (
            diag["head_risky_vetoes"] + diag["head_risky_kept_no_alternative"]
        )
        assert diag["no_spacious_forecast_only"] <= diag["no_spacious"]

    def test_never_returns_a_masked_action_outside_no_spacious(self, setup_config):
        for k, hazard in ((4, "hard"), (16, "hard"), (8, "soft")):
            veto = OpponentForecastVeto(8.0, k, hazard)
            for me, roster, q, mask, base in random_states(51, 200):
                before = veto.counters.fallback_no_spacious
                action = veto.apply(me, roster, q, mask, base)
                rescued = veto.counters.fallback_no_spacious > before
                assert bool(mask[action]) or (rescued and action == base)

    def test_reset_zeroes_everything(self, setup_config):
        veto = OpponentForecastVeto(8.0, 4, "hard", reference_lambda=8.0)
        for me, roster, q, mask, base in random_states(52, 10):
            veto.apply(me, roster, q, mask, base)
        veto.reset()
        fresh = OpponentForecastVeto(8.0, 4, "hard", reference_lambda=8.0)
        assert veto.record() == fresh.record()
        assert _strip_timing(veto.diagnostics_record()) == _strip_timing(fresh.diagnostics_record())

    def test_tensor_inputs_are_accepted(self, setup_config):
        hero, roster = gap_world()
        veto = OpponentForecastVeto(8.0, 4, "hard")
        action = veto.apply(
            hero, roster, torch.tensor(GAP_Q), torch.tensor(NORMAL_ONLY), torch.tensor(1)
        )
        assert action == 2
