"""Sight inputs: E0's six length-aware state features (vector61 + 6 = 67-D, opt-in per snake).

The train-smarter E0 probe (``research/train_smarter_e0_20261007``, result GO-S) validated six
hero-only features that the 61-D ``vector61`` state cannot express (its length input saturates at
``max_length`` 150 and its free-space counts cap at 160 cells). FRP-v5-S feeds them to the policy
as state indices 61-66. This module is their single implementation for both engines: the live
``Snake`` (:func:`sight_features_for_snake`) and the batched ``BatchSim``
(:func:`sight_features_for_sim_row`) only build a :class:`SightWorld` / :class:`SightHero` cell
snapshot and call :func:`sight_features`, so the two engines agree bit for bit whenever their
snapshots agree.

Definitions (E0 README "Features" + amendment A1, exactly; L = ``max(1, logical length)``; other
live snakes are static walls):

* 61 ``log_length`` = ``ln(L) / ln(145 * 83)`` (E0's constant, whatever the board);
* 62-64 ``move_left/straight/right``: one exact own-move step with the relative normal-speed move
  (``diagnose.step_hero``); 0 if the move dies at once, else ``min(count / L, 1)`` where ``count``
  is the tail-aware breadth-first count from the new head with limit L (pre-move L), own segment
  ``j`` passable from distance ``L' - j + 1`` (``diagnose.tail_aware_count``, slack 1);
* 65 ``tail_reachable``: 1 iff the tail-aware search from the current head (slack 1), capped at
  ``145 * 83 + 1`` cells, reaches the current tail cell (1 for a one-cell body);
* 66 ``own_free`` = ``min(max(count - 1, 0) / L, 2)`` with ``count`` the cells 4-connected to the
  head through in-bounds cells that are neither another snake's nor the own body (head excluded
  from the walls), search capped at ``2L + 1``.

Every function here is a line-for-line port of the research code it names (tests compare them on
random and simulated worlds); only the normal-speed branch of ``step_hero`` is needed (E0's
features use the three normal-speed moves; boosting never enters them).

Which snakes get the inputs: a snake whose policy network has ``input_size`` ==
:data:`SIGHT_INPUT_SIZE` (67). Every other snake keeps its exact 61-D (or 58-D) state, so frozen
61-D opponents are unchanged and pay nothing (FRP-v5-S README D3).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Tuple

Cell = Tuple[int, int]

SIGHT_SPEC = "e0-sight-v1"
SIGHT_FEATURE_NAMES: Tuple[str, ...] = (
    "log_length",
    "move_left",
    "move_straight",
    "move_right",
    "tail_reachable",
    "own_free",
)
SIGHT_FEATURE_COUNT = len(SIGHT_FEATURE_NAMES)  # 6
SIGHT_BASE_SIZE = 61  # the vector61 layout the six inputs are appended to
SIGHT_START = SIGHT_BASE_SIZE
SIGHT_INPUT_SIZE = SIGHT_BASE_SIZE + SIGHT_FEATURE_COUNT  # 67
SIGHT_STATE_LAYOUT = f"vector61+sight6/{SIGHT_SPEC}"
# E0's constants (research/train_smarter_e0_20261007/e0.py and diagnose.TAIL_SLACK).
E0_GRID_CELLS = 145 * 83
TAIL_SLACK = 1
OWN_FREE_CAP = 2.0
# Up, right, down, left: BatchSim's CARDINAL / direction index order (= GameLogic's).
CARDINAL: Tuple[Cell, ...] = ((0, -1), (1, 0), (0, 1), (-1, 0))
_LOG_GRID = math.log(E0_GRID_CELLS)


@dataclass(frozen=True)
class SightWorld:
    """Everything outside the snake, frozen at one frame (cell units).

    ``blocked`` and ``food`` only need membership tests (any set-like container).
    """

    width: int
    height: int
    blocked: Any  # cells of every other live snake
    food: Any  # food cells

    def in_bounds(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height


@dataclass(frozen=True)
class SightHero:
    """The snake exactly as the engine holds it (body head first, cell units)."""

    body: Tuple[Cell, ...]
    length: int
    direction: int  # index into CARDINAL


# ---------------------------------------------------------------------------
# Pure geometry (ports of research/trap_horizon_20261001/diagnose.py and e0.py)
# ---------------------------------------------------------------------------
def step_normal(world: SightWorld, hero: SightHero, relative: int) -> Optional[SightHero]:
    """``diagnose.step_hero`` for a normal-speed move (``relative`` 0/1/2): next state or None.

    Heading turn, one head push, the ``len > length`` tail pop, the first pellet on the new head
    cell eaten (``length += 1``), then wall, self (``segments[3:]``) and other-snake checks in
    BatchSim's order.
    """
    rel = int(relative)
    direction = (hero.direction + (-1 if rel == 0 else (1 if rel == 2 else 0))) % 4
    dx, dy = CARDINAL[direction]
    length = int(hero.length)
    body = hero.body
    first = (body[0][0] + dx, body[0][1] + dy)
    segs = (first,) + body
    if len(segs) > length:
        segs = segs[:length]
    if first in world.food:
        length += 1
    if not world.in_bounds(first):
        return None
    if len(segs) > 3 and first in segs[3:]:
        return None
    if first in world.blocked:
        return None
    return SightHero(body=segs, length=length, direction=direction)


def own_release(hero: SightHero, slack: int = TAIL_SLACK) -> Dict[Cell, int]:
    """``diagnose.own_release``: own cell (head excluded) -> first distance it is free."""
    release: Dict[Cell, int] = {}
    for index, cell in enumerate(hero.body):
        if index == 0:
            continue
        when = int(hero.length) - index + int(slack)
        if when > release.get(cell, -1):
            release[cell] = when
    release.pop(hero.body[0], None)
    return release


class _Either:
    """Membership in either of two containers without building their union."""

    __slots__ = ("first", "second")

    def __init__(self, first: Any, second: Any) -> None:
        self.first = first
        self.second = second

    def __contains__(self, cell: object) -> bool:
        return cell in self.first or cell in self.second


def split_release(
    hero: SightHero, limit: int, slack: int = TAIL_SLACK
) -> Tuple[FrozenSet[Cell], Dict[Cell, int]]:
    """``diagnose.split_release``: (own cells blocked for a count of ``limit``, the rest)."""
    body = hero.body
    n = len(body)
    length = int(hero.length)
    cut = max(1, min(n, length + int(slack) - int(limit)))
    front = frozenset(body[1:cut])
    cells = body[cut:]
    values = range(length - cut + int(slack), length - n + int(slack), -1)
    release = dict(zip(reversed(cells), reversed(values)))
    release = {c: w for c, w in release.items() if c not in front and c != body[0]}
    return front, release


def tail_aware_count(
    world: SightWorld, hero: SightHero, limit: int, slack: int = TAIL_SLACK
) -> int:
    """``diagnose.tail_aware_count``: v3's tail-aware count from the head, at most ``limit``."""
    from src.evaluation.safety_veto_v3 import tail_aware_reachable

    front, release = split_release(hero, limit, slack)
    return tail_aware_reachable(
        hero.body[0],
        0,
        _Either(world.blocked, front),  # type: ignore[arg-type]
        release,
        world.in_bounds,
        int(limit),
    )


def tail_reachable(world: SightWorld, hero: SightHero, slack: int = TAIL_SLACK) -> int:
    """``e0.tail_reachable``: 1 iff the tail-aware search from the head reaches the tail."""
    body = hero.body
    if len(body) < 2:
        return 1
    cap = E0_GRID_CELLS + 1
    release = own_release(hero, slack)
    tail = body[-1]
    start = body[0]
    seen = {start}
    queue = deque([(start, 0)])
    count = 0
    blocked, in_bounds = world.blocked, world.in_bounds
    while queue and count < cap:
        (gx, gy), dist = queue.popleft()
        count += 1
        if (gx, gy) == tail:
            return 1
        for nb in ((gx + 1, gy), (gx - 1, gy), (gx, gy + 1), (gx, gy - 1)):
            if nb in seen or nb in blocked or not in_bounds(nb):
                continue
            when = release.get(nb)
            if when is not None and dist + 1 < when:
                continue
            seen.add(nb)
            queue.append((nb, dist + 1))
    return 0


def region_count(world: SightWorld, hero: SightHero, free_from_index: int, cap: int) -> int:
    """``diagnose._region_count``: cells connected to the head (head included, at most ``cap``)."""
    body = hero.body
    walls = frozenset(body[1 : max(1, min(len(body), int(free_from_index)))])
    start = body[0]
    seen = {start}
    queue = deque([start])
    count = 0
    blocked = world.blocked
    in_bounds = world.in_bounds
    while queue and count < cap:
        gx, gy = queue.popleft()
        count += 1
        for nb in ((gx + 1, gy), (gx - 1, gy), (gx, gy + 1), (gx, gy - 1)):
            if nb in seen or nb in blocked or nb in walls or not in_bounds(nb):
                continue
            seen.add(nb)
            queue.append(nb)
    return count


def own_free(world: SightWorld, hero: SightHero) -> float:
    """``e0.own_free``: own-component free cells / L, capped at 2 (whole own body is wall)."""
    length = max(1, int(hero.length))
    count = region_count(world, hero, len(hero.body) + 1, 2 * length + 1)
    return float(min(max(count - 1, 0) / length, OWN_FREE_CAP))


def move_counts(world: SightWorld, hero: SightHero) -> List[int]:
    """Tail-aware count (limit L) after each normal-speed move; -1 = the move dies at once."""
    length = max(1, int(hero.length))
    out: List[int] = []
    for relative in range(3):
        nxt = step_normal(world, hero, relative)
        out.append(-1 if nxt is None else int(tail_aware_count(world, nxt, length)))
    return out


def sight_features(world: SightWorld, hero: SightHero) -> List[float]:
    """The six inputs (``e0.s_features`` on E0's normal-speed counts), float64 values."""
    length = max(1, int(hero.length))
    counts = move_counts(world, hero)
    moves = [0.0 if c < 0 else min(c / length, 1.0) for c in counts]
    return [
        math.log(length) / _LOG_GRID,
        *moves,
        float(tail_reachable(world, hero)),
        own_free(world, hero),
    ]


# ---------------------------------------------------------------------------
# Engine adapters
# ---------------------------------------------------------------------------
def policy_wants_sight(policy: Any) -> bool:
    """Whether a snake driven by ``policy`` gets the 67-D layout (its network is 67 wide)."""
    size = getattr(policy, "input_size", None)
    return isinstance(size, int) and not isinstance(size, bool) and size == SIGHT_INPUT_SIZE


def _cells(points: Iterable[Tuple[Any, Any]], ss: int) -> List[Cell]:
    return [(int(x // ss), int(y // ss)) for x, y in points]


def sight_features_for_snake(
    snake: Any, other_snakes: Iterable[Any], food: Iterable[Tuple[Any, Any]]
) -> List[float]:
    """The six inputs of a live ``Snake`` (rectangular arenas only).

    Cells are ``(x // ss, y // ss)`` on the ``ceil(W / ss) x ceil(H / ss)`` grid of the live
    free-space features (``safety_veto_v3.grid_for``); other live snakes' cells are walls.
    """
    from src.core.game_config import GameConfig
    from src.game.snake_geometry import geometry_for

    if GameConfig.ARENA_TYPE == "circular":
        raise ValueError("sight inputs are defined for rectangular arenas only")
    ss = max(int(snake.segment_size), 1)
    width = max(int(math.ceil(snake.game_width / ss)), 1)
    height = max(int(math.ceil(snake.game_height / ss)), 1)
    blocked: set = set()
    for other in other_snakes:
        if other is snake or not other.is_alive:
            continue
        if ss == other.segment_size:
            blocked |= geometry_for(other, ss).body_cells
        else:
            blocked.update(_cells(other.segments, ss))
    direction = (int(snake.direction[0]), int(snake.direction[1]))
    if direction not in CARDINAL:
        raise ValueError(f"snake direction {direction} is not a unit cardinal direction")
    hero = SightHero(
        body=tuple(_cells(snake.segments, ss)),
        length=int(snake.length),
        direction=CARDINAL.index(direction),
    )
    world = SightWorld(width, height, blocked, frozenset(_cells(food, ss)))
    return sight_features(world, hero)


def sim_row_world(sim: Any, env: int, slot: int) -> Tuple[SightWorld, SightHero]:
    """The :class:`SightWorld` / :class:`SightHero` of one BatchSim row (cells, head first)."""
    import numpy as np

    env, slot = int(env), int(slot)
    cap = int(sim.cap)

    def ordered(s: int) -> np.ndarray:
        n = int(sim.seg_count[env, s])
        ring = (int(sim.head_ptr[env, s]) - np.arange(n, dtype=np.int64)) % cap
        return sim.bodies[env, s, ring]

    blocked: set = set()
    for other in range(int(sim.S)):
        if other == slot or not bool(sim.alive[env, other]):
            continue
        blocked.update(map(tuple, ordered(other).tolist()))
    body = tuple((int(x), int(y)) for x, y in ordered(slot).tolist())
    hero = SightHero(
        body=body, length=int(sim.length[env, slot]), direction=int(sim.direction[env, slot])
    )
    food = frozenset((int(x), int(y)) for x, y in sim.food_cells[env])
    return SightWorld(int(sim.grid_w), int(sim.grid_h), blocked, food), hero


def sight_features_for_sim_row(sim: Any, env: int, slot: int) -> List[float]:
    """The six inputs of one BatchSim row (rectangular arenas only)."""
    if str(getattr(sim.cfg, "arena_type", "rectangular")) == "circular":
        raise ValueError("sight inputs are defined for rectangular arenas only")
    world, hero = sim_row_world(sim, env, slot)
    return sight_features(world, hero)
