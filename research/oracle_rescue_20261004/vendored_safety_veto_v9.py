"""Opt-in serving-time free-space veto, v9: v8 with opponent-aware enclosure forecasting.

This module adds a NEW veto, ``free-space-veto/v9-opponent-forecast(lambda=<x>,k=<k>,
hazard=<hard|soft>)``. It changes none of the released, retired or screened vetoes
(:mod:`src.evaluation.safety_veto` v2 and ``safety_veto_v3`` to ``safety_veto_v8`` stay
byte-identical; a test asserts all seven). v9 is v8 (the released Watch-hero veto, v7's
space preference then v6's head avoidance) with ONE change of model: every reachable-area
count the decision reads is computed against an opponent-aware hazard map, and one new
action in the ``no_spacious`` regime.

Why (``docs/research/death_census_v8_2026-10-03.md``): under the released v8 every census
death happened while v8 was in its passive ``no_spacious`` regime; in 16 of 27 resolved
self-death traps the escape was closed by OPPONENT movement (a static search of the
previous frame still finds it), 13 enemy-body deaths are encirclements, and v8's one-step
count called the fatal move spacious at the point of no return in 27 of 29 cases. A static
flood cannot see a region that other snakes are about to close.

**Hazard map** (per decision, built once, lazily). For every other live snake ``o``
(``is_alive`` with segments; the hero is skipped by identity), ``arrival_o(c)`` is the
first frame its head can be at cell ``c``:

* frame 1: exactly v6's :func:`~src.evaluation.safety_veto_v6.opponent_head_reach` cells
  (current head, the first cell of its three relative moves and, when it can boost
  (``length >= MIN_BOOST_LENGTH``), the second cell straight ahead), in bounds;
* frames 2..k: breadth-first expansion from the frame-1 cells that are free, through free
  cells (in bounds and not on any live snake's current body, the hero's included), ``s``
  cells per frame with ``s = 2`` for a boost-capable opponent and 1 otherwise; a cell at
  expansion distance ``j`` arrives at frame ``1 + ceil(j / s)``.

This over-approximates the opponent (any turn sequence, a boost path may bend, boost burn
and its length floor are ignored) except that bodies are static walls for it (its own and
others' tails are not released): a pessimistic, deterministic k-frame reach.

**Race rule** (hero-wins / head-to-head exactly as v6/v8). The hero reaches a cell at BFS
distance ``d`` from its post-move head at frame ``T = 1 + d`` (normal speed). A cell is
CLOSED for the hero at frame ``T`` iff some opponent arrives no later, i.e. ``T >=
block(c)`` with ``block(c) = min_o block_o(c)`` and ``block_o(c) = arrival_o(c)`` when the
hero would lose (or tie) a head-on there, ``arrival_o(c) + 1`` when the hero would win it.
"Win" is v6's :func:`~src.evaluation.safety_veto_v6.hero_wins_head_on` with the hero's
post-move length of the action (no growth) against ``opponent_logical + arrival`` (one
pellet per frame at most; at frame 1 this is v6's ``+1`` bound exactly). A strictly
earlier opponent always closes the cell (its body follows its head). Cells no opponent
reaches within ``k`` frames are never closed (static beyond the horizon).

**Hazard modes.** ``hard``: a closed cell is impassable and not counted (forecast
closures cut connectivity, so a region being sealed by opponents scores small). ``soft``: a
closed cell stays passable and counts ``1/2`` (contested area is discounted, connectivity
is not cut). In BOTH modes a move whose own head cell (the flood's start) or, for a boost,
first traversed cell is closed at frame 1 counts 0: that is exactly v6's head risk against
an opponent the hero would not beat, which is never softened (so no rule of v9, the rescue
included, prefers a head-on the hero loses over a move that has any area).

**Where the model applies** (``k >= 1``). With ``need``/``cap`` v2's:

(b) eligibility: direction ``d`` is spacious iff v2's static count says so AND the
    forecast one-step count from its next-head cell (whole pre-move body and other live
    snakes walls, v2's cap) is ``>= need`` (a forecast count never exceeds the static one,
    so this only tightens); a boost's v5 landing check uses the forecast landing count
    (post-move body walls, v2's cap).
(a) space score: v7's ``g = min(area, cap) / cap`` uses the forecast version of v7's
    tail-aware post-move area (own body released by steps, slack 1; v7's static cap) in
    v7's re-rank and in v8's head-veto replacement.
(c) **no-spacious rescue** (new action): when no masked-legal action is forecast-spacious
    (the probe outcome stays ``no_spacious``), every masked-legal action is scored by the
    forecast area of (a) and the base action is replaced by the one with the largest area
    iff that area is strictly larger than the base's (ties: highest Q, then lowest index).

Everything else is v8 unchanged and imported: v5's
:func:`~src.evaluation.safety_veto_v5.boost_aware_choice`, v7's
:func:`~src.evaluation.safety_veto_v7.rerank_candidates` and
:func:`~src.evaluation.safety_veto_v7.space_preference_choice`, v6's reach, head-risk
rule and :func:`~src.evaluation.safety_veto_v8.head_replacement_choice`.

**Identity with v8.** ``k = 0`` disables the forecast layer (no hazard map, no rescue):
the decision is v8's at the same ``lambda``, decision for decision (tested against
:class:`~src.evaluation.safety_veto_v8.SpaceAndHeadVeto`). With ``k >= 1`` a decision
differs from v8's only through a flood that met a closed cell or through a rescue (with
no opponent at all every forecast count equals its static count, so only rescues differ;
tested).

Determinism: integer arithmetic only, fixed iteration orders, no randomness or timing in
any choice (wall-clock is recorded in ``*_seconds_*`` counters only).

**Reference diagnostic (opt-in, never decides).** ``reference_lambda`` runs a separate
v8 at that ``lambda`` on the same inputs (its own ``apply``, so its record and
diagnostics are a full v8 episode's, under ``"reference"``) and counts
``action_differs_from_reference``; the
v9 DEV sweep sets it to its arm A's ``lambda`` (v8(8), the released veto).

Records. ``record()`` is the descriptor plus exactly v2's seven counters, so
``strict_promotion._validate_candidate_wrapper_probe`` accepts it. A re-rank or head veto
is ``vetoed``; a rescue stays ``no_spacious``. The v9 counters come from
:meth:`OpponentForecastVeto.diagnostics_record`.

Default behavior is untouched: nothing installs this class unless a caller does so
explicitly with :func:`install_opponent_forecast_veto`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.core.game_config import GameConfig
from src.evaluation.safety_veto import (
    NUM_ACTIONS,
    NUM_DIRECTIONS,
    OUTCOME_KEPT,
    OUTCOME_NO_SPACIOUS,
    OUTCOME_VETOED,
    SafetyVetoCounters,
    free_space_threshold,
    spacious_directions,
)
from src.evaluation.safety_veto_v3 import (
    TAIL_RELEASE_SLACK,
    Cell,
    Grid,
    grid_for,
    own_body_release,
    static_blocked,
)
from src.evaluation.safety_veto_v5 import (
    boost_aware_choice,
    landing_count,
    simulate_action,
)
from src.evaluation.safety_veto_v6 import (
    REASON_HEAD_VETO,
    head_risky_actions,
    hero_wins_head_on,
    opponent_head_reach,
)
from src.evaluation.safety_veto_v7 import (
    area_cap,
    area_score,
    landing_area,
    rerank_candidates,
    space_preference_choice,
    validate_lambda,
)
from src.evaluation.safety_veto_v8 import SpaceAndHeadVeto, head_replacement_choice
from src.game.game_logic import GameLogic

if TYPE_CHECKING:  # pragma: no cover - typing only
    from src.game.snake import Snake

VETO_METHOD_V9_PREFIX = "free-space-veto/v9-opponent-forecast"
HAZARD_HARD = "hard"
HAZARD_SOFT = "soft"
HAZARD_MODES = (HAZARD_HARD, HAZARD_SOFT)
SOFT_WEIGHT = 0.5
FORECAST_FRAMES_MAX = 64
NEVER = 32767  # int16 "no opponent arrives within k frames"
FORECAST_RULE = (
    "opponent-head-arrival: frame 1 = v6 reach; frames 2..k = BFS from free frame-1 cells "
    "through cells not on any live body, 2 cells/frame if the opponent can boost else 1; "
    "cell closed for the hero at frame T = 1 + bfs_distance iff T >= arrival (hero loses or "
    "ties the head-on, v6 rule vs opponent_logical + arrival) or T > arrival (hero wins)"
)
HAZARD_RULE = {
    HAZARD_HARD: "closed cells impassable and uncounted; closed head or boost first cell = 0",
    HAZARD_SOFT: (
        f"closed cells passable, counted with weight {SOFT_WEIGHT}; closed head or boost "
        "first cell = 0"
    ),
}
ELIGIBILITY_RULE_V9 = (
    "spacious iff v2 static count >= need and forecast one-step count (pre-move body and "
    "other live snakes walls, v2 cap) >= need; boost landing = forecast landing count >= need"
)
SCORE_RULE_V9 = "v7 score with g = min(forecast tail-aware post-move area, cap)/cap (v7 cap)"
RESCUE_RULE = (
    "no_spacious: replace base by the masked-legal action with the largest forecast "
    "post-move area iff strictly larger than base's (ties: highest q, lowest index)"
)


def validate_forecast_frames(k: Any) -> int:
    """``k`` as an int in ``[0, FORECAST_FRAMES_MAX]`` (0 = forecast layer off)."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"forecast frames k must be an int, got {k!r}")
    if not 0 <= int(k) <= FORECAST_FRAMES_MAX:
        raise ValueError(f"forecast frames k must be in [0, {FORECAST_FRAMES_MAX}], got {k!r}")
    return int(k)


def validate_hazard(hazard: Any) -> str:
    """The hazard mode (``"hard"`` or ``"soft"``)."""
    if hazard not in HAZARD_MODES:
        raise ValueError(f"hazard must be one of {HAZARD_MODES}, got {hazard!r}")
    return str(hazard)


def method_for(lam: float, k: int, hazard: str) -> str:
    """The probe ``method`` string (``repr`` of the float ``lambda``, as v7/v8)."""
    lam = validate_lambda(lam)
    return (
        f"{VETO_METHOD_V9_PREFIX}(lambda={lam!r},k={validate_forecast_frames(k)},"
        f"hazard={validate_hazard(hazard)})"
    )


# ---------------------------------------------------------------- hazard map


@lru_cache(maxsize=32)
def in_bounds_mask(grid: Grid) -> np.ndarray:
    """``(width, height)`` bool array of ``grid.in_bounds`` (read-only)."""
    if grid.circular:
        mask = np.array(
            [[grid.in_bounds((x, y)) for y in range(grid.height)] for x in range(grid.width)],
            dtype=bool,
        ).reshape(grid.width, grid.height)
    else:
        mask = np.ones((grid.width, grid.height), dtype=bool)
    mask.setflags(write=False)
    return mask


def _dilate(frontier: np.ndarray) -> np.ndarray:
    """4-neighbourhood of ``frontier`` (cells adjacent to a True cell)."""
    out = np.zeros_like(frontier)
    out[1:, :] |= frontier[:-1, :]
    out[:-1, :] |= frontier[1:, :]
    out[:, 1:] |= frontier[:, :-1]
    out[:, :-1] |= frontier[:, 1:]
    return out


def _live_others(snake: "Snake", others: Sequence["Snake"]) -> List["Snake"]:
    return [
        o
        for o in others
        if o is not snake and getattr(o, "is_alive", False) and getattr(o, "segments", None)
    ]


def opponent_arrivals(
    snake: "Snake", others: Sequence["Snake"], grid: Grid, k: int
) -> List[Tuple[int, np.ndarray]]:
    """Per live opponent: ``(logical_length, arrival)`` with ``arrival`` an int16 array.

    ``arrival[x, y]`` is the first frame (1..k) the opponent's head can be at cell
    ``(x, y)``, :data:`NEVER` otherwise (module docstring, "Hazard map").
    """
    k = validate_forecast_frames(k)
    width, height = grid.width, grid.height
    inside = in_bounds_mask(grid)
    occupied = np.zeros((width, height), dtype=bool)
    for body in [snake, *_live_others(snake, others)]:
        for sx, sy in body.segments:
            x, y = grid.to_cell(sx, sy)
            if 0 <= x < width and 0 <= y < height:
                occupied[x, y] = True
    free = inside & ~occupied
    out: List[Tuple[int, np.ndarray]] = []
    if k == 0:
        return out
    min_boost = int(GameConfig.MIN_BOOST_LENGTH)
    for other in _live_others(snake, others):
        hx, hy = grid.to_cell(*other.segments[0])
        speed = 2 if int(other.length) >= min_boost else 1
        cells = [(hx, hy)]
        for relative in range(NUM_DIRECTIONS):
            dx, dy = GameLogic.relative_to_absolute_direction(tuple(other.direction), relative)
            cells.append((hx + dx, hy + dy))
            if speed == 2:
                cells.append((hx + 2 * dx, hy + 2 * dy))
        arrival = np.full((width, height), NEVER, dtype=np.int16)
        seen = np.zeros((width, height), dtype=bool)
        for x, y in cells:
            if 0 <= x < width and 0 <= y < height and inside[x, y]:
                arrival[x, y] = 1
                seen[x, y] = True
        frontier = seen & free
        for step in range(1, speed * (k - 1) + 1):
            new = _dilate(frontier) & free & ~seen
            if not new.any():
                break
            arrival[new] = 1 + (step + speed - 1) // speed
            seen |= new
            frontier = new
        out.append((max(1, int(other._logical_length())), arrival))
    return out


def block_map(arrivals: Sequence[Tuple[int, np.ndarray]], hero_length: int, k: int) -> np.ndarray:
    """``block[x, y]``: first hero frame at which the cell is closed (:data:`NEVER` = never).

    Per opponent, cells the hero would win a head-on at (v6's rule against
    ``logical + arrival``) close one frame later than the arrival.
    """
    block: Optional[np.ndarray] = None
    for logical, arrival in arrivals:
        wins_until = 0  # hero_wins is monotone: it holds for arrivals 1..wins_until
        for frame in range(1, int(k) + 1):
            if not hero_wins_head_on(int(hero_length), int(logical) + frame):
                break
            wins_until = frame
        closes = arrival + ((arrival <= wins_until) & (arrival != NEVER)).astype(np.int16)
        block = closes if block is None else np.minimum(block, closes)
    if block is None:
        raise ValueError("block_map needs at least one opponent")
    return block


class ForecastContext:
    """One decision's lazily built hazard state (grid, arrivals, block maps per length)."""

    def __init__(self, snake: "Snake", others: Sequence["Snake"], k: int, hazard: str) -> None:
        self.snake, self.others = snake, list(others)
        self.k, self.hazard = validate_forecast_frames(k), validate_hazard(hazard)
        self.grid = grid_for(snake)
        self._arrivals: Optional[List[Tuple[int, np.ndarray]]] = None
        self._blocks: Dict[int, Optional[List[List[int]]]] = {}
        self._static: Optional[set] = None
        self._cap: Optional[int] = None
        self.build_seconds = 0.0
        self.built = False
        self.hazard_cells_max = 0

    @property
    def static(self) -> set:
        """v3's ``static_blocked`` (other live snakes' cells)."""
        if self._static is None:
            self._static = static_blocked(self.snake, self.others, self.grid)
        return self._static

    @property
    def area_cap(self) -> int:
        """v7's re-rank cap."""
        if self._cap is None:
            self._cap = area_cap(self.snake.length, self.grid, self.static)
        return self._cap

    def block(self, hero_length: int) -> Optional[List[List[int]]]:
        """The block map for a hero of ``hero_length`` as nested lists (``None`` = empty)."""
        hero_length = int(hero_length)
        if hero_length not in self._blocks:
            started = time.perf_counter()
            if self._arrivals is None:
                self._arrivals = opponent_arrivals(self.snake, self.others, self.grid, self.k)
                self.built = True
            if not self._arrivals:
                self._blocks[hero_length] = None
            else:
                block = block_map(self._arrivals, hero_length, self.k)
                cells = int(np.count_nonzero(block != NEVER))
                self.hazard_cells_max = max(self.hazard_cells_max, cells)
                self._blocks[hero_length] = block.tolist() if cells else None
            self.build_seconds += time.perf_counter() - started
        return self._blocks[hero_length]


def forecast_reachable(
    start: Cell,
    blocked: set,
    release: Dict[Cell, int],
    block: Optional[List[List[int]]],
    in_bounds: Callable[[Cell], bool],
    cap: int,
    hazard: str,
    start_frame: int = 1,
) -> float:
    """Capped count from ``start`` (BFS distance 0 at hero frame ``start_frame``).

    v3's :func:`~src.evaluation.safety_veto_v3.tail_aware_reachable` (same visit order,
    cap loop and release rule) plus the hazard rule: a cell with ``block[x][y] <= frame``
    is impassable (``hard``) or counts :data:`SOFT_WEIGHT` (``soft``), except that a
    closed ``start`` counts 0 in both modes (a frame-1 head risk). With ``block=None`` the
    result is exactly ``tail_aware_reachable(start, 0, blocked, release, ...)``.
    """
    soft = hazard == HAZARD_SOFT

    def state(cell: Cell, distance: int) -> int:
        """0 = impassable, 1 = closed (soft only), 2 = open."""
        if cell in blocked or not in_bounds(cell):
            return 0
        when = release.get(cell)
        if when is not None and distance < when:
            return 0
        if block is not None and block[cell[0]][cell[1]] <= start_frame + distance:
            return 1 if soft else 0
        return 2

    first = state(start, 0)
    if first != 2:
        return 0
    seen = {start}
    queue = [(start, 0, first)]
    head = 0
    count = 0.0
    cap = int(cap)
    while head < len(queue) and count < cap:
        (gx, gy), distance, kind = queue[head]
        head += 1
        count += 1.0 if kind == 2 else SOFT_WEIGHT
        for nb in ((gx + 1, gy), (gx - 1, gy), (gx, gy + 1), (gx, gy - 1)):
            if nb not in seen:
                nb_kind = state(nb, distance + 1)
                if nb_kind:
                    seen.add(nb)
                    queue.append((nb, distance + 1, nb_kind))
    return min(count, float(cap)) if soft else int(count)


def forecast_score(area: float, cap: int) -> float:
    """v7's ``g`` for a (possibly fractional) area: ``min(area, cap) / cap``."""
    cap = max(int(cap), 1)
    return min(max(area, 0), cap) / cap


# ---------------------------------------------------------------- the space models


class _Model:
    """The three area reads of one decision: eligibility, boost landing, v7 area."""

    def __init__(self, snake: "Snake", others: Sequence["Snake"], ctx: Optional[ForecastContext]):
        self.snake, self.others, self.ctx = snake, list(others), ctx
        self.grid = ctx.grid if ctx is not None else grid_for(snake)
        self.area_evaluations = 0
        self.area_cap_hits = 0
        self.forecast_floods = 0
        self.spacious_tightened = 0
        self.landing_tightened = 0
        self._static_ctx: Dict[str, Any] = {}

    # (b) eligibility -------------------------------------------------------------
    def spacious(self, static: Sequence[bool], cap: int, need: int) -> List[bool]:
        out = [bool(s) for s in static]
        ctx = self.ctx
        if ctx is None:
            return out
        block = ctx.block(int(self.snake.length))
        if block is None:
            return out
        grid = self.grid
        walls = set(ctx.static)
        walls.update(grid.to_cell(x, y) for x, y in self.snake.segments)
        hx, hy = grid.to_cell(*self.snake.segments[0])
        for direction in range(NUM_DIRECTIONS):
            if not out[direction]:
                continue
            dx, dy = GameLogic.relative_to_absolute_direction(
                tuple(self.snake.direction), direction
            )
            self.forecast_floods += 1
            count = forecast_reachable(
                (hx + dx, hy + dy), walls, {}, block, grid.in_bounds, cap, ctx.hazard
            )
            if count < need:
                out[direction] = False
                self.spacious_tightened += 1
        return out

    def landing_ok(self, direction: int, cap: int, need: int) -> bool:
        ctx = self.ctx
        if ctx is None:
            count = landing_count(self.snake, self.others, direction, cap)
            return count is None or count >= need
        move = simulate_action(self.snake, NUM_DIRECTIONS + int(direction))
        if not move.boosted:
            return True
        grid = self.grid
        block = ctx.block(move.length)
        walls = set(ctx.static)
        walls.update(grid.to_cell(x, y) for x, y in move.segments[1:])
        if block is not None and self._first_cell_closed(move, block):
            count: float = 0
        else:
            self.forecast_floods += int(block is not None)
            count = forecast_reachable(
                grid.to_cell(*move.segments[0]), walls, {}, block, grid.in_bounds, cap, ctx.hazard
            )
        ok = count >= need
        if not ok and block is not None:
            static = landing_count(self.snake, self.others, direction, cap)
            self.landing_tightened += int(static is not None and static >= need)
        return ok

    # (a) the v7 space score ------------------------------------------------------
    def area(self, action: int) -> Tuple[float, int]:
        """``(area, cap)`` of ``action`` (v7's tail-aware post-move area, forecast or not)."""
        self.area_evaluations += 1
        ctx = self.ctx
        if ctx is None:
            if not self._static_ctx:
                blocked = static_blocked(self.snake, self.others, self.grid)
                self._static_ctx.update(
                    blocked=blocked, cap=area_cap(self.snake.length, self.grid, blocked)
                )
            cap = self._static_ctx["cap"]
            area: float = landing_area(
                self.snake, action, self._static_ctx["blocked"], self.grid, cap
            )
        else:
            cap = ctx.area_cap
            move = simulate_action(self.snake, int(action))
            block = ctx.block(move.length)
            if block is None:
                area = landing_area(self.snake, action, ctx.static, self.grid, cap)
            elif self._first_cell_closed(move, block):
                area = 0
            else:
                grid = self.grid
                head = grid.to_cell(*move.segments[0])
                release = own_body_release(move.segments, move.length, grid, TAIL_RELEASE_SLACK)
                release.pop(head, None)
                self.forecast_floods += 1
                area = forecast_reachable(
                    head, ctx.static, release, block, grid.in_bounds, cap, ctx.hazard
                )
        self.area_cap_hits += int(area >= cap)
        return area, cap

    def score(self, action: int) -> float:
        area, cap = self.area(action)
        if self.ctx is None:
            return area_score(int(area), cap)
        return forecast_score(area, cap)

    def _first_cell_closed(self, move: Any, block: List[List[int]]) -> bool:
        """A boost whose first traversed cell is closed at frame 1 (both modes)."""
        if self.ctx is None or len(move.traversed) < 2:
            return False
        x, y = self.grid.to_cell(*move.traversed[0])
        if not self.grid.in_bounds((x, y)):
            return False  # off the board: the landing flood already counts 0
        return block[x][y] <= 1


# ---------------------------------------------------------------- the veto


@dataclass
class ForecastCounters:
    """Per-episode v9 bookkeeping (reported beside the probe; never gates).

    Identities: ``decisions == kept + vetoes_applied + no_spacious`` (the probe's
    ``kept_base``/``vetoes_applied``/``fallback_no_spacious``); ``rescue_switches <=
    rescue_decisions <= no_spacious``; ``head_risky_decisions == head_risky_vetoes +
    head_risky_kept_no_alternative``; ``no_spacious_forecast_only <= no_spacious`` (it counts
    no_spacious decisions where some masked-legal action's direction was statically
    spacious, i.e. the forecast eligibility emptied the set; a boost that failed only the
    forecast landing check is not counted there);
    ``forecast_builds == 0`` when ``k == 0``. ``*_seconds_*`` are wall-clock.
    """

    decisions: int = 0
    kept: int = 0
    vetoes_applied: int = 0
    no_spacious: int = 0
    no_spacious_forecast_only: int = 0
    forecast_builds: int = 0
    forecast_floods: int = 0
    hazard_cells_max: int = 0
    spacious_tightened: int = 0
    landing_tightened: int = 0
    rescue_decisions: int = 0
    rescue_switches: int = 0
    rescue_speed_switched: int = 0
    rerank_decisions: int = 0
    rerank_changes: int = 0
    head_checks: int = 0
    head_risky_decisions: int = 0
    head_risky_vetoes: int = 0
    head_risky_kept_no_alternative: int = 0
    head_risk_waived_hero_wins: int = 0
    area_evaluations: int = 0
    area_cap_hits: int = 0
    reference_decisions: int = 0
    action_differs_from_reference: int = 0
    apply_seconds_total: float = 0.0
    apply_seconds_max: float = 0.0
    forecast_seconds_total: float = 0.0
    forecast_seconds_max: float = 0.0
    reference_seconds_total: float = 0.0
    reference_seconds_max: float = 0.0

    def count_outcome(self, outcome: str) -> None:
        """Count one decision's probe outcome."""
        name = {
            OUTCOME_KEPT: "kept",
            OUTCOME_VETOED: "vetoes_applied",
            OUTCOME_NO_SPACIOUS: "no_spacious",
        }.get(outcome)
        if name is None:
            raise ValueError(f"unknown veto outcome {outcome!r}")
        self.decisions += 1
        setattr(self, name, getattr(self, name) + 1)

    def add_time(self, kind: str, seconds: float) -> None:
        """Accumulate wall-clock ``seconds`` under ``apply``, ``forecast`` or ``reference``."""
        total, peak = f"{kind}_seconds_total", f"{kind}_seconds_max"
        setattr(self, total, getattr(self, total) + float(seconds))
        setattr(self, peak, max(getattr(self, peak), float(seconds)))

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe mapping plus the mean apply cost."""
        out: Dict[str, Any] = {
            key: float(value) if isinstance(value, float) else int(value)
            for key, value in self.__dict__.items()
        }
        out["mean_apply_seconds"] = (
            self.apply_seconds_total / self.decisions if self.decisions else None
        )
        return out


def rescue_choice(
    q_values: Sequence[float],
    mask: Sequence[bool],
    base: int,
    area_of: Callable[[int], float],
) -> int:
    """Rule (c): the masked-legal action with the largest area if it beats ``base``'s.

    ``base`` is always a candidate (also when the mask is empty). Ties among the larger
    areas go to the highest Q, then the lowest index. Pure given ``area_of``.
    """
    base = int(base)
    candidates = [a for a in range(NUM_ACTIONS) if mask[a] or a == base]
    areas = {a: float(area_of(a)) for a in candidates}
    best = max(candidates, key=lambda a: (areas[a], float(q_values[a]), -a))
    return best if areas[best] > areas[base] else base


class OpponentForecastVeto:
    """Stateful per-snake veto hook (same surface as ``FreeSpaceVeto``)."""

    def __init__(
        self,
        lam: float,
        forecast_frames: int,
        hazard: str = HAZARD_HARD,
        reference_lambda: Optional[float] = None,
    ) -> None:
        self.lam = validate_lambda(lam)
        self.k = validate_forecast_frames(forecast_frames)
        self.hazard = validate_hazard(hazard)
        self.method = method_for(self.lam, self.k, self.hazard)
        self.reference_lambda = (
            None if reference_lambda is None else validate_lambda(reference_lambda)
        )
        self.counters = SafetyVetoCounters()
        self.v9 = ForecastCounters()
        self._reference: Optional[SpaceAndHeadVeto] = None
        if self.reference_lambda is not None:
            self._reference = SpaceAndHeadVeto(self.reference_lambda)

    def reset(self) -> None:
        """Zero all counters (call at episode start)."""
        self.counters = SafetyVetoCounters()
        self.v9 = ForecastCounters()
        if self._reference is not None:
            self._reference.reset()

    def apply(
        self,
        snake: "Snake",
        other_snakes: Sequence["Snake"],
        q_values: Any,
        action_mask: Any,
        base_action: int,
    ) -> int:
        """Return the (possibly vetoed, re-ranked, head-avoiding or rescued) action."""
        started = time.perf_counter()
        action, outcome = self.decide(
            snake,
            list(other_snakes),
            _as_list(q_values),
            [bool(x) for x in _as_list(action_mask)],
            int(base_action),
        )
        self.counters.record(int(base_action), action, outcome)
        self.v9.count_outcome(outcome)
        self.v9.add_time("apply", time.perf_counter() - started)
        return action

    def decide(
        self,
        snake: "Snake",
        others: Sequence["Snake"],
        q: Sequence[float],
        mask: Sequence[bool],
        base: int,
    ) -> Tuple[int, str]:
        """``(action, probe outcome)``; updates the v9 diagnostics (not the probe)."""
        if len(q) != NUM_ACTIONS or len(mask) != NUM_ACTIONS:
            raise ValueError(f"expected {NUM_ACTIONS} Q-values and mask entries")
        others = list(others)
        ctx = ForecastContext(snake, others, self.k, self.hazard) if self.k else None
        model = _Model(snake, others, ctx)
        try:
            action, outcome = self._decide(snake, others, q, mask, int(base), model)
        finally:
            self._absorb(model, ctx)
        if self._reference is not None:
            ref_started = time.perf_counter()
            reference = self._reference.apply(snake, others, q, mask, int(base))
            self.v9.reference_decisions += 1
            self.v9.action_differs_from_reference += int(action != reference)
            self.v9.add_time("reference", time.perf_counter() - ref_started)
        return action, outcome

    def _decide(
        self,
        snake: "Snake",
        others: List["Snake"],
        q: Sequence[float],
        mask: Sequence[bool],
        base: int,
        model: _Model,
    ) -> Tuple[int, str]:
        features = snake._get_free_space_features(list(others))
        cap, need = free_space_threshold(snake.length, snake._logical_length())
        static = spacious_directions(features, cap, need)
        spacious = model.spacious(static, cap, need)
        memo: Dict[int, bool] = {}

        def landing_ok(direction: int) -> bool:
            if direction not in memo:
                memo[direction] = model.landing_ok(direction, cap, need)
            return memo[direction]

        # v5 on the (forecast) eligibility.
        v5_action, outcome, reason = boost_aware_choice(q, mask, spacious, base, landing_ok)
        if outcome == OUTCOME_NO_SPACIOUS:
            if model.ctx is None:
                return v5_action, outcome
            self.v9.no_spacious_forecast_only += int(
                any(mask[a] and static[a % NUM_DIRECTIONS] for a in range(NUM_ACTIONS))
            )
            self.v9.rescue_decisions += 1
            action = rescue_choice(q, mask, v5_action, lambda a: model.area(a)[0])
            if action != v5_action:
                self.v9.rescue_switches += 1
                self.v9.rescue_speed_switched += int(
                    (action >= NUM_DIRECTIONS) != (v5_action >= NUM_DIRECTIONS)
                )
            return action, outcome
        action = v5_action
        # v7's re-rank with the (forecast) score.
        if self.lam != 0.0:
            candidates = rerank_candidates(v5_action, reason, mask, spacious, landing_ok)
            if len(candidates) >= 2:
                self.v9.rerank_decisions += 1
                action, _ = space_preference_choice(q, candidates, v5_action, self.lam, model.score)
                if action != v5_action:
                    self.v9.rerank_changes += 1
                    outcome = OUTCOME_VETOED
        # v8's head layer (v6 reach and risk; replacement by the (forecast) v7 score).
        grid = model.grid
        threats = opponent_head_reach(snake, others, grid)
        self.v9.head_checks += 1
        risky, waived = head_risky_actions(snake, threats, grid)
        self.v9.head_risk_waived_hero_wins += int(waived[action])
        if not risky[action]:
            return action, outcome
        self.v9.head_risky_decisions += 1
        eligible = [
            bool(mask[a])
            and bool(spacious[a % NUM_DIRECTIONS])
            and not risky[a]
            and (a < NUM_DIRECTIONS or landing_ok(a % NUM_DIRECTIONS))
            for a in range(NUM_ACTIONS)
        ]
        replaced, head_reason, _anchor = head_replacement_choice(
            q, eligible, risky, action, self.lam, model.score
        )
        if head_reason != REASON_HEAD_VETO:
            self.v9.head_risky_kept_no_alternative += 1
            return action, outcome
        self.v9.head_risky_vetoes += 1
        return replaced, OUTCOME_VETOED

    def _absorb(self, model: _Model, ctx: Optional[ForecastContext]) -> None:
        self.v9.area_evaluations += model.area_evaluations
        self.v9.area_cap_hits += model.area_cap_hits
        self.v9.forecast_floods += model.forecast_floods
        self.v9.spacious_tightened += model.spacious_tightened
        self.v9.landing_tightened += model.landing_tightened
        if ctx is not None and ctx.built:
            self.v9.forecast_builds += 1
            self.v9.hazard_cells_max = max(self.v9.hazard_cells_max, ctx.hazard_cells_max)
            self.v9.add_time("forecast", ctx.build_seconds)

    def diagnostics_record(self) -> Dict[str, Any]:
        """v9 counters plus the configuration (stored beside the probe)."""
        out = self.v9.to_dict()
        out["forecast_frames"] = self.k
        out["hazard"] = self.hazard
        out["reference_lambda"] = self.reference_lambda
        if self._reference is not None:
            out["reference"] = self._reference.diagnostics_record()
        return out

    def descriptor(self) -> Dict[str, Any]:
        """Static identity (no counters): v8's at ``lambda`` plus the forecast layer."""
        return {
            **SpaceAndHeadVeto(self.lam).descriptor(),
            "method": self.method,
            "forecast_frames": self.k,
            "forecast_hazard": self.hazard,
            "forecast_rule": FORECAST_RULE,
            "forecast_hazard_rule": HAZARD_RULE[self.hazard],
            "forecast_eligibility_rule": ELIGIBILITY_RULE_V9,
            "forecast_score_rule": SCORE_RULE_V9,
            "forecast_rescue_rule": RESCUE_RULE,
        }

    def record(self) -> Dict[str, Any]:
        """Descriptor plus v2's seven counters, for rollout probes."""
        return {**self.descriptor(), "counters": self.counters.to_dict()}


def _as_list(values: Any) -> List[Any]:
    tolist = getattr(values, "tolist", None)
    if callable(tolist):
        values = tolist()
    return list(values)


def install_opponent_forecast_veto(
    snake: Any,
    lam: float,
    forecast_frames: int,
    hazard: str = HAZARD_HARD,
    reference_lambda: Optional[float] = None,
) -> OpponentForecastVeto:
    """Attach a fresh :class:`OpponentForecastVeto` to an AISnake."""
    if not hasattr(snake, "safety_veto"):
        raise TypeError("safety veto can only be installed on an AISnake")
    veto = OpponentForecastVeto(lam, forecast_frames, hazard, reference_lambda=reference_lambda)
    snake.safety_veto = veto
    return veto
