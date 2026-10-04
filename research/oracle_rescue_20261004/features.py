"""Decision-time per-action features at a branch point (pure, read-only on the sim).

For each of the six actions: masked Q and its rank among masked-legal actions, v2's
one-step count of the action's direction (and ``need``), v7's tail-aware post-move area
(v7's cap), v9's SOFT forecast post-move area at ``k`` in :data:`V9_KS` (the area model of
``OpponentForecastVeto``, vendored verbatim from branch ``veto-v9``), v6's head-risk and
waived flags, and the door slack defined in the README (section 5).

All live helpers run on :class:`~src.simd_env.vector61_policy.SimRowSnake` views of the
decision-time BatchSim rows (the same adapter v7/v8 run on), so the hero/opponent
geometry is exactly what v8 saw at that decision.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

V9_KS = (4, 8, 16)
DOOR_K = 16
DOOR_DEPTH = 64
DOOR_NONE = -(DOOR_DEPTH + 1)
NUM_ACTIONS = 6


def q_ranks(q: Sequence[float], mask: Sequence[bool]) -> List[Optional[int]]:
    """Rank (1 = best) of each masked-legal action by Q (ties: lower index first)."""
    legal = [a for a in range(NUM_ACTIONS) if mask[a]]
    order = sorted(legal, key=lambda a: (-float(q[a]), a))
    ranks: List[Optional[int]] = [None] * NUM_ACTIONS
    for rank, action in enumerate(order, start=1):
        ranks[action] = rank
    return ranks


def static_components(walls: np.ndarray) -> np.ndarray:
    """``(W, H)`` int array: size of the 4-connected free component of each cell (0 on walls)."""
    width, height = walls.shape
    sizes = np.zeros((width, height), dtype=np.int64)
    seen = walls.copy()
    for x0 in range(width):
        for y0 in range(height):
            if seen[x0, y0]:
                continue
            seen[x0, y0] = True
            queue = deque([(x0, y0)])
            cells = []
            while queue:
                x, y = queue.popleft()
                cells.append((x, y))
                for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if 0 <= nx < width and 0 <= ny < height and not seen[nx, ny]:
                        seen[nx, ny] = True
                        queue.append((nx, ny))
            n = len(cells)
            xs, ys = zip(*cells)
            sizes[list(xs), list(ys)] = n
    return sizes


def door_slack(hero: Any, roster: Sequence[Any], grid: Any, need: int) -> List[int]:
    """Door slack per action (README section 5); ``DOOR_NONE`` when no exit is reached."""
    from research.oracle_rescue_20261004 import vendored_safety_veto_v9 as v9
    from src.evaluation.safety_veto_v3 import (
        TAIL_RELEASE_SLACK,
        own_body_release,
        static_blocked,
    )
    from src.evaluation.safety_veto_v5 import simulate_action

    width, height = grid.width, grid.height
    others = static_blocked(hero, roster, grid)
    walls = np.zeros((width, height), dtype=bool)
    for cell in list(others) + [grid.to_cell(x, y) for x, y in hero.segments]:
        if grid.in_bounds(cell):
            walls[cell] = True
    sizes = static_components(walls)
    exits = (~walls) & (sizes >= max(1, int(need)))
    arrivals = v9.opponent_arrivals(hero, roster, grid, DOOR_K)
    out: List[int] = []
    for action in range(NUM_ACTIONS):
        move = simulate_action(hero, action)
        head = grid.to_cell(*move.segments[0])
        block = v9.block_map(arrivals, move.length, DOOR_K) if arrivals else None
        own_after = {grid.to_cell(x, y) for x, y in move.segments[1:]}
        crossed = [grid.to_cell(x, y) for x, y in move.traversed]
        if (
            not all(grid.in_bounds(c) for c in crossed)
            or any(c in others for c in crossed)
            or head in own_after
            or (block is not None and any(int(block[c]) <= 1 for c in crossed))
        ):
            out.append(DOOR_NONE)
            continue
        release = own_body_release(move.segments, move.length, grid, TAIL_RELEASE_SLACK)
        release.pop(head, None)
        best = DOOR_NONE
        seen = {head}
        queue = deque([(head, 0)])
        while queue:
            cell, dist = queue.popleft()
            if exits[cell]:
                close = DOOR_K + 1 if block is None else min(int(block[cell]), DOOR_K + 1)
                best = max(best, close - (1 + dist))
            if dist >= DOOR_DEPTH:
                continue
            x, y = cell
            for nb in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if nb in seen or not grid.in_bounds(nb) or nb in others:
                    continue
                when = release.get(nb)
                if when is not None and dist + 1 < when:
                    continue
                seen.add(nb)
                queue.append((nb, dist + 1))
        out.append(int(best))
    return out


def decision_features(
    policy: Any,
    sim: Any,
    env: int,
    slot: int,
    q_row: np.ndarray,
    mask_row: np.ndarray,
    record: Dict[str, Any],
) -> Dict[str, Any]:
    """Per-action features of one hero decision (``RunContext.feature_fn`` signature)."""
    from research.oracle_rescue_20261004 import vendored_safety_veto_v9 as v9
    from src.evaluation.safety_veto_v3 import grid_for, static_blocked
    from src.evaluation.safety_veto_v6 import head_risky_actions, opponent_head_reach
    from src.evaluation.safety_veto_v7 import area_cap, landing_area
    from src.simd_env.vector61_policy import sim_row_roster, veto_threshold

    started = time.perf_counter()
    grid_shape = (int(policy.runtime.featurizer.gw), int(policy.runtime.featurizer.gh))
    counts = record["v2_counts"]
    cap, need = veto_threshold(np.asarray([int(sim.length[env, slot])]))
    cap, need = int(cap[0]), int(need[0])
    hero, roster = sim_row_roster(sim, env, slot, grid_shape, counts, cap)
    grid = grid_for(hero)
    q = [float(v) for v in np.asarray(q_row).tolist()]
    mask = [bool(v) for v in np.asarray(mask_row).tolist()]

    threats = opponent_head_reach(hero, roster, grid)
    risky, waived = head_risky_actions(hero, threats, grid)
    blocked = static_blocked(hero, roster, grid)
    v7_cap = area_cap(hero.length, grid, blocked)
    v7_area = [int(landing_area(hero, a, blocked, grid, v7_cap)) for a in range(NUM_ACTIONS)]
    soft: Dict[str, List[float]] = {}
    for k in V9_KS:
        ctx = v9.ForecastContext(hero, roster, k, v9.HAZARD_SOFT)
        model = v9._Model(hero, roster, ctx)
        soft[f"v9_soft_k{k}"] = [float(model.area(a)[0]) for a in range(NUM_ACTIONS)]
    slack = door_slack(hero, roster, grid, need)
    out: Dict[str, Any] = {
        "q": q,
        "q_rank": q_ranks(q, mask),
        "v2_count": [int(counts[a % 3]) for a in range(NUM_ACTIONS)],
        "v2_need": need,
        "v2_cap": cap,
        "v7_area": v7_area,
        "v7_cap": int(v7_cap),
        **soft,
        "v6_head_risky": [bool(x) for x in risky],
        "v6_head_waived": [bool(x) for x in waived],
        "v6_not_head_risky": [0 if x else 1 for x in risky],
        "door_slack": slack,
        "seconds": time.perf_counter() - started,
    }
    return out
