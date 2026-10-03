"""TIER-0 DIAGNOSTIC: kill-opportunity census of the Apex champion + released v8 veto.

Not a screen, not gate evidence, no candidate and no decision rule. Fan-out wrapper
``kill-census-v8-v1`` (``research/runpod_fanout/wrappers.py``) plays the live engine at
H5000 (``promotion-v2-watch-rect``, strict balanced rosters, 3 mixes) on the fresh domain
:data:`DOMAIN`. Arms:

* ``K``  champion + ``free-space-veto/v8-space-and-head(lambda=8.0)`` wrapped by
  :class:`KillCensusVeto`: the v8 decision is made first and returned unchanged; the
  census only reads the world afterwards (no RNG, no mutation). Its findings are in the
  entry's ``veto_diagnostics["kill_census"]``.
* ``V8`` the v8 screen's arm B installer, unmodified (parity control: on the same worlds
  ``K`` must give the same trajectory metrics, proving the census is read-only).

Per hero decision at frame ``t`` (world = every snake's post-``t-1`` state; the hero is
slot 0 and moves first), for every opponent whose head is within :data:`NEAR_CELLS`
(Manhattan, cells) of the hero head:

* **Safe set** = v8's eligibility: masked-legal, v2-spacious direction, not v6 head-risky,
  and (boost) v5 landing check. Exactly the set v8's head layer replaces from.
* **Hero line** for action ``a``: ``a`` on frame 1, then straight in ``a``'s speed mode,
  frames 2..4 (``simulate_move`` in cell units; growth ignored, boost burns exact).
* **Forced (worst case)**: a depth-4 search over all opponent action sequences (3 turns x
  normal/boost) against the hero line, walls, its own body and the other snakes' bodies
  (tails released one cell per frame, their heads frozen). ``survive(a)`` = the latest
  frame the opponent can still be alive (5 = survives 4 frames). A branch in which the
  hero dies (head into the opponent's new body, lost/mutual head-on, or its own line's
  static death) counts as an opponent escape. ``forced(a, m)`` iff ``survive(a) <= m``.
* **Replay (opponents act as they actually did)**: the opponent's recorded next 4 head
  moves (open loop) against the hero line; a hit on the line's body (or a head-on the hero
  wins) at frame ``k <= m`` while the hero line survives the *actual* world through ``k``
  is ``replay(a, m)``.
* An **opportunity** at ``m`` is a frame/opponent pair with some safe ``a`` that is
  ``forced(a, m)`` while some legal ``a'`` is not (choice-dependent: the cut-off causes
  it). ``inevitable`` = forced under every legal action (not an opportunity). Taken = v8's
  action is one of the killing safe actions. Corpse value = the opponent's segment count
  (mechanics v2 drops 100% of the body as corpse food).
* **Risk**: v2 free-space fraction of the killing action vs v8's action, and the hero
  line's replay survival over 4 frames.
* **Taken** = v8's own action kills under the same test (judged over legal actions).
* **Actual kills** come from ``gs.frame_kills`` read at the next hero decision, so kills in
  the hero's last observed frame (its fatal frame / the horizon) stay unattributed
  (``record.kills - actual_kills``).

Known simplifications (all conservative for a kill unless noted): the engine's head-swap
rule is not modelled; growth is ignored; other snakes' heads are frozen and their tails
release one cell per frame (optimistic for forced kills); the opponent's worst-case head-on
uses its length + 1 (it may eat). Replay is open loop (opponents do not react: optimistic).
"""

from __future__ import annotations

import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from research.apex_safety_20260926 import dev_screen
from research.apex_veto_v8_screen_20261002 import screen as v8screen

DOMAIN = "kill-opportunity-census-20261003-v1"
SCHEMA = "kill-opportunity-census/v1"
AUTHORITY = "tier-0 development diagnostic (not a screen, not gate evidence)"
LAMBDA = 8.0
DEPTH = 4
HORIZONS = (1, 2, 4)
NEAR_CELLS = 4 * DEPTH + 1  # hero and opponent each move <= 2 cells per frame
MAX_EVENTS = 1500
ESCAPED = DEPTH + 1
NUM_DIRECTIONS = 3
NUM_ACTIONS = 6
CARDINAL = ((0, -1), (1, 0), (0, 1), (-1, 0))

Cell = Tuple[int, int]


# --------------------------------------------------------------------------- pure geometry


class View:
    """A snake in cell units (head first). ``length`` is the logical length."""

    __slots__ = ("sid", "cells", "direction", "length", "boost_frames")

    def __init__(
        self,
        sid: int,
        cells: Sequence[Cell],
        direction: Tuple[int, int],
        length: int,
        boost_frames: int = 0,
    ) -> None:
        self.sid = int(sid)
        self.cells = tuple((int(x), int(y)) for x, y in cells)
        self.direction = (int(direction[0]), int(direction[1]))
        self.length = max(1, int(length))
        self.boost_frames = int(boost_frames)


class Rules:
    """Arena bounds and boost constants (cell units)."""

    def __init__(
        self,
        in_bounds: Callable[[Cell], bool],
        min_boost_length: int,
        boost_cost_frames: int,
        headon_ratio: float = 1.15,
    ) -> None:
        self.in_bounds = in_bounds
        self.min_boost_length = int(min_boost_length)
        self.boost_cost_frames = int(boost_cost_frames)
        self.headon_ratio = float(headon_ratio)


def absolute(direction: Tuple[int, int], relative: int) -> Tuple[int, int]:
    """``GameLogic.relative_to_absolute_direction`` (0 left, 1 straight, 2 right)."""
    if direction not in CARDINAL:
        return direction
    idx = CARDINAL.index(direction)
    if relative == 0:
        idx = (idx - 1) % 4
    elif relative == 2:
        idx = (idx + 1) % 4
    return CARDINAL[idx]


def step(view: View, action: int, rules: Rules) -> Tuple[Tuple[Cell, ...], View]:
    """One frame of ``Snake.move`` for relative ``action`` 0..5 (cells; v5's model)."""
    from src.evaluation.safety_veto_v5 import simulate_move

    direction = absolute(view.direction, int(action) % NUM_DIRECTIONS)
    boosting = int(action) >= NUM_DIRECTIONS and view.length >= rules.min_boost_length
    move = simulate_move(
        view.cells,
        direction,
        view.length,
        view.boost_frames,
        boosting,
        1,
        rules.min_boost_length,
        rules.boost_cost_frames,
    )
    nxt = View(view.sid, move.segments, direction, move.length, move.boost_frames)
    return tuple(move.traversed), nxt


def self_hit(trav: Sequence[Cell], segments: Sequence[Cell]) -> bool:
    """``GameLogic.check_self_collision`` on post-move segments."""
    if len(segments) <= 3:
        return False
    body = set(segments[3:])
    return any(c in body for c in trav)


def hero_line(hero: View, action: int, rules: Rules, depth: int = DEPTH) -> List[Tuple]:
    """``[(traversed, segments, length), ...]`` for frames 1..depth: ``action`` then straight."""
    out = []
    view = hero
    follow = NUM_DIRECTIONS + 1 if int(action) >= NUM_DIRECTIONS else 1
    for k in range(depth):
        trav, view = step(view, action if k == 0 else follow, rules)
        out.append((trav, view.cells, view.length))
    return out


def occupancy(others: Sequence[View], depth: int = DEPTH) -> List[Set[Cell]]:
    """Cells of ``others`` at frames 1..depth: segment ``j`` stays iff ``j + k < length``."""
    out = []
    for k in range(1, depth + 1):
        cells: Set[Cell] = set()
        for v in others:
            for j, c in enumerate(v.cells):
                if j + k < v.length:
                    cells.add(c)
        out.append(cells)
    return out


def static_death(line: Sequence[Tuple], occ: Sequence[Set[Cell]], rules: Rules) -> int:
    """First frame (1..depth) the hero line dies on walls/self/``occ``; ESCAPED if never."""
    for k, (trav, segs, _length) in enumerate(line, start=1):
        if any(not rules.in_bounds(c) for c in trav) or self_hit(trav, segs):
            return k
        if any(c in occ[k - 1] for c in trav):
            return k
    return ESCAPED


def hero_beats(hero_len: int, opp_len: int, ratio: float) -> bool:
    return max(1, hero_len) >= ratio * max(1, opp_len)


def opponent_survival(
    opp: View,
    line: Sequence[Tuple],
    hero_dies_at: int,
    occ: Sequence[Set[Cell]],
    rules: Rules,
    depth: int = DEPTH,
) -> int:
    """Latest frame the opponent can be alive vs the hero line (ESCAPED = survives depth).

    The opponent maximizes; a branch where the hero dies first (or in the same frame) is an
    escape. Early exit on the first escaping branch.
    """
    can_boost = opp.length >= rules.min_boost_length
    actions = (1, 0, 2, 4, 3, 5) if can_boost else (1, 0, 2)

    def search(view: View, k: int) -> int:
        if k >= hero_dies_at:
            return ESCAPED
        h_trav, h_segs, h_len = line[k - 1]
        h_body = set(h_segs[1:])
        h_heads = set(h_trav)
        best = 0
        for action in actions:
            trav, nxt = step(view, action, rules)
            o_body = set(nxt.cells[1:])
            hero_dead = any(c in o_body for c in h_trav)
            opp_dead = (
                any(not rules.in_bounds(c) for c in trav)
                or self_hit(trav, nxt.cells)
                or any(c in occ[k - 1] for c in trav)
                or any(c in h_body for c in trav)
            )
            if any(c in h_heads for c in trav):
                if hero_beats(h_len, nxt.length + 1, rules.headon_ratio):  # it may eat
                    opp_dead = True
                else:
                    hero_dead = True  # lost or mutual head-on
            if hero_dead:
                value = ESCAPED
            elif opp_dead:
                value = k
            elif k == depth:
                value = ESCAPED
            else:
                value = search(nxt, k + 1)
            if value > best:
                best = value
                if best == ESCAPED:
                    return best
        return best

    return search(opp, 1)


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def replay_outcome(
    line: Sequence[Tuple],
    opp_path: Sequence[Optional[Tuple[Tuple[Cell, ...], Tuple[Cell, ...]]]],
    world_cells: Sequence[Set[Cell]],
    rules: Rules,
    opp_len: int,
) -> Tuple[Optional[int], int]:
    """``(kill frame or None, hero line death frame or ESCAPED)`` against the actual record.

    ``opp_path[k-1]`` = the opponent's actual ``(traversed, segments)`` after frame ``k``
    (``None`` once it is gone; on its fatal frame the post-move cells of the dead snake);
    ``world_cells[k-1]`` = every OTHER live non-hero snake's actual cells after frame ``k``
    (the hero line dies on any of them, walls or itself). Against the opponent itself the
    game's rules apply: the hero dies entering its body ``segments[1:]``; a shared head cell
    is a head-on resolved by the size rule (the hero dies unless it wins, mutual included).
    The head-swap rule is not modelled (both choices are conservative for a kill).
    """
    hero_dead_at = ESCAPED
    kill_at: Optional[int] = None
    for k in range(1, min(len(line), len(world_cells)) + 1):
        h_trav, h_segs, h_len = line[k - 1]
        dead = (
            any(not rules.in_bounds(c) for c in h_trav)
            or self_hit(h_trav, h_segs)
            or any(c in world_cells[k - 1] for c in h_trav)
        )
        obs = opp_path[k - 1] if k - 1 < len(opp_path) else None
        hit = False
        if obs is not None:
            o_trav, o_segs = obs[0], obs[1]
            if any(c in set(o_segs[1:]) for c in h_trav):
                dead = True
            if any(c in set(h_trav) for c in o_trav):
                if hero_beats(h_len, opp_len, rules.headon_ratio):
                    hit = True
                else:
                    dead = True
            elif any(c in set(h_segs[1:]) for c in o_trav):
                hit = True
        if dead:
            hero_dead_at = k
            break
        if hit and kill_at is None:
            kill_at = k
        if obs is None or (len(obs) > 2 and obs[2]):
            break  # gone, or this was its fatal frame
    if kill_at is not None and hero_dead_at <= kill_at:
        kill_at = None
    return kill_at, hero_dead_at


def actual_traversed(prev_head: Cell, cells: Sequence[Cell]) -> Optional[Tuple[Cell, ...]]:
    """The actual traversed head cells from ``prev_head`` (``None`` = respawn/jump)."""
    if not cells:
        return None
    head = cells[0]
    d = manhattan(prev_head, head)
    if d == 1:
        return (head,)
    if d == 2 and len(cells) > 1 and manhattan(prev_head, cells[1]) == 1:
        return (cells[1], head)
    return None


# --------------------------------------------------------------------------- census state


class KillCensus:
    """Per-episode accumulator. ``observe`` is called once per hero decision."""

    def __init__(self, max_events: int = MAX_EVENTS) -> None:
        self.max_events = int(max_events)
        self.frame = 0
        self.decisions = 0
        self.frames_with_near = 0
        self.pairs = 0
        self.dfs_runs = 0
        self.analysis_seconds = 0.0
        self.counts: Dict[str, int] = {}
        self.corpse: Dict[str, int] = {}
        self.events: List[Dict[str, Any]] = []
        self.events_dropped = 0
        self.pending: List[Dict[str, Any]] = []
        self.history: List[Dict[int, Tuple[Tuple[Cell, ...], bool]]] = []
        self.rules: Optional[Rules] = None
        self._final: Optional[Dict[str, Any]] = None
        self.taken: List[Tuple[int, int, str]] = []
        self.kills: List[Dict[str, Any]] = []
        self.prev: Optional[Tuple[View, Dict[int, View]]] = None

    def bump(self, key: str, n: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + int(n)

    def add_corpse(self, key: str, n: int) -> None:
        self.corpse[key] = self.corpse.get(key, 0) + int(n)

    # -- per decision ---------------------------------------------------------

    def observe(
        self,
        hero: View,
        opponents: Sequence[View],
        rules: Rules,
        legal: Sequence[bool],
        safe: Sequence[bool],
        space: Sequence[float],
        chosen: int,
        base: int,
        dead: Sequence[View] = (),
    ) -> None:
        started = time.perf_counter()
        self.rules = rules
        self.frame += 1
        self.decisions += 1
        snapshot = {v.sid: v for v in opponents}
        self._advance_pending(snapshot, rules, {v.sid: v for v in dead})
        near = [
            v for v in opponents if v.cells and manhattan(v.cells[0], hero.cells[0]) <= NEAR_CELLS
        ]
        if near:
            self.frames_with_near += 1
            occ_all = {v.sid: occupancy([v]) for v in opponents}
            lines = {a: hero_line(hero, a, rules) for a in range(NUM_ACTIONS) if legal[a]}
            for opp in near:
                self.pairs += 1
                occ = [
                    set().union(*(occ_all[v.sid][k] for v in opponents if v.sid != opp.sid))
                    for k in range(DEPTH)
                ]
                survive: Dict[int, int] = {}
                hero_static: Dict[int, int] = {}
                for a, line in lines.items():
                    hero_static[a] = static_death(line, occ, rules)
                    self.dfs_runs += 1
                    survive[a] = opponent_survival(opp, line, hero_static[a], occ, rules)
                self._score_pair(
                    hero, opp, lines, survive, hero_static, legal, safe, space, chosen, base
                )
        self.prev = (hero, snapshot)
        self.analysis_seconds += time.perf_counter() - started

    def _score_pair(
        self, hero, opp, lines, survive, hero_static, legal, safe, space, chosen, base
    ) -> None:
        legal_actions = [a for a in range(NUM_ACTIONS) if legal[a]]
        safe_actions = [a for a in legal_actions if safe[a]]
        corpse = len(opp.cells)
        forced: Dict[int, List[int]] = {}
        ftaken: Dict[int, bool] = {}
        flags: Dict[str, Any] = {}
        any_flag = False
        for m in HORIZONS:
            kill = [a for a in safe_actions if survive[a] <= m and hero_static[a] > m]
            free = [a for a in legal_actions if survive[a] > m]
            inevitable = bool(legal_actions) and not free
            forced[m] = kill
            # Taken = v8's own action kills (judged over legal actions, safe or not).
            ftaken[m] = bool(
                legal[chosen] and survive.get(chosen, ESCAPED) <= m and hero_static[chosen] > m
            )
            if inevitable:
                self.bump(f"forced_inevitable_m{m}")
            if kill and free:
                any_flag = True
                self.bump(f"forced_opportunity_m{m}")
                self.add_corpse(f"forced_opportunity_m{m}", corpse)
                if ftaken[m]:
                    self.bump(f"forced_taken_m{m}")
                    self.add_corpse(f"forced_taken_m{m}", corpse)
                    self.taken.append((self.frame, opp.sid, f"forced_m{m}"))
                flags[f"f{m}"] = 1
        # Replay is resolved when the next DEPTH frames are known.
        cand = sorted(set(safe_actions) | {int(chosen)})
        self.pending.append(
            {
                "t": self.frame,
                "sid": opp.sid,
                "len": opp.length,
                "corpse": corpse,
                "lines": {a: lines[a] for a in cand if a in lines},
                "safe": safe_actions,
                "chosen": int(chosen),
                "last_head": opp.cells[0],
                "path": [],
                "world": [],
                "event": {
                    "t": self.frame,
                    "sid": opp.sid,
                    "corpse": corpse,
                    "olen": opp.length,
                    "hlen": hero.length,
                    "dist": manhattan(opp.cells[0], hero.cells[0]),
                    "chosen": int(chosen),
                    "base": int(base),
                    "safe": safe_actions,
                    "surv": [survive.get(a, -1) for a in range(NUM_ACTIONS)],
                    "kill1": forced[1],
                    "kill2": forced[2],
                    "kill4": forced[4],
                    "ftaken1": ftaken[1],
                    "ftaken2": ftaken[2],
                    "ftaken4": ftaken[4],
                    "space": [round(float(s), 4) for s in space],
                    "forced_flag": any_flag,
                },
            }
        )

    def _advance_pending(
        self, snapshot: Mapping[int, View], rules: Rules, dead: Mapping[int, View] = {}
    ) -> None:
        """Extend each pending replay by one frame (``dead`` = snakes not alive now, whose
        post-move cells are still in place: a tracked opponent's fatal move is observed)."""
        if not self.pending:
            return
        cells = {sid: set(v.cells) for sid, v in snapshot.items()}
        keep = []
        for item in self.pending:
            obs = None
            last = item["last_head"]
            sid = item["sid"]
            v, is_dead = (snapshot.get(sid), False) if last is not None else (None, False)
            if v is None and last is not None and sid in dead:
                v, is_dead = dead[sid], True
            if v is not None and v.cells:
                trav = actual_traversed(last, v.cells)
                if trav is not None:
                    obs = (trav, v.cells, is_dead)
            item["last_head"] = obs[1][0] if obs is not None and not is_dead else None
            item["path"].append(obs)
            world: Set[Cell] = set()
            for other, c in cells.items():
                if other != sid:
                    world |= c
            item["world"].append(world)
            if len(item["world"]) >= DEPTH:
                self._resolve(item, rules)
            else:
                keep.append(item)
        self.pending = keep

    def _resolve(self, item: Dict[str, Any], rules: Rules) -> None:
        ev = item["event"]
        path = item["path"]
        gone = next((k for k, o in enumerate(path, start=1) if o is None or o[2]), None)
        ev["gone"] = gone  # frame the opponent died / vanished in reality
        replay: Dict[int, Tuple[Optional[int], int]] = {}
        for a, line in item["lines"].items():
            replay[a] = replay_outcome(line, path, item["world"], rules, item["len"])
        ev["replay"] = {str(a): [r[0], r[1]] for a, r in sorted(replay.items())}
        any_flag = bool(ev.pop("forced_flag"))
        for m in HORIZONS:
            kill = [
                a
                for a in item["safe"]
                if replay.get(a, (None, 0))[0] is not None and replay[a][0] <= m
            ]
            ev[f"rkill{m}"] = kill
            own = replay.get(item["chosen"], (None, 0))[0]
            taken = own is not None and own <= m  # v8's own line kills (safe or not)
            ev[f"rtaken{m}"] = taken
            if kill and not taken:
                any_flag = True
                self.bump(f"replay_opportunity_m{m}")
                self.add_corpse(f"replay_opportunity_m{m}", item["corpse"])
                survived = [a for a in kill if replay[a][1] == ESCAPED]
                self.bump(f"replay_opportunity_hero_line_survives4_m{m}", int(bool(survived)))
            if taken:
                any_flag = True
                self.bump(f"replay_taken_m{m}")
                self.taken.append((ev["t"], ev["sid"], f"replay_m{m}"))
        if gone is not None and gone <= DEPTH:
            self.bump("near_pairs_opponent_gone_within4")
        if any_flag:
            if len(self.events) < self.max_events:
                self.events.append(ev)
            else:
                self.events_dropped += 1

    def observe_kills(self, victims: Sequence[int]) -> None:
        """Hero kill credits of the previous frame (``gs.frame_kills[hero]``), read-only.

        Called before :meth:`observe` of the current frame, so ``self.prev`` is the world
        the fatal frame started from.
        """
        if not victims or self.prev is None:
            return
        hero, opps = self.prev
        for sid in victims:
            v = opps.get(int(sid))
            dist = manhattan(v.cells[0], hero.cells[0]) if v is not None else -1
            body = min((manhattan(v.cells[0], c) for c in hero.cells), default=-1) if v else -1
            self.kills.append(
                {
                    "t": self.frame,  # the fatal frame (the last observed decision)
                    "sid": int(sid),
                    "head_dist": dist,
                    "body_dist": body,
                    "corpse": len(v.cells) if v is not None else 0,
                    "near": bool(v is not None and 0 <= dist <= NEAR_CELLS),
                }
            )

    def _classify_kills(self) -> None:
        for kill in self.kills:
            flags = sorted(
                {
                    tag
                    for t, sid, tag in self.taken
                    if sid == kill["sid"] and kill["t"] - DEPTH < t <= kill["t"]
                }
            )
            kill["taken_flags"] = flags
            self.bump("actual_kills")
            self.add_corpse("actual_kills", kill["corpse"])
            self.bump("actual_kills_near", int(kill["near"]))
            self.bump("actual_kills_flagged", int(bool(flags)))

    def finalize(self) -> Dict[str, Any]:
        if self._final is not None:
            return self._final
        for item in self.pending:  # censored at the hero's death / horizon: partial replay
            self.bump("replay_censored")
            self._resolve(item, self.rules)
        self.pending = []
        self._classify_kills()
        self._final = {
            "schema": SCHEMA,
            "depth": DEPTH,
            "horizons": list(HORIZONS),
            "near_cells": NEAR_CELLS,
            "decisions": self.decisions,
            "frames_with_near_opponent": self.frames_with_near,
            "near_pairs": self.pairs,
            "dfs_runs": self.dfs_runs,
            "counts": dict(sorted(self.counts.items())),
            "corpse": dict(sorted(self.corpse.items())),
            "events": self.events,
            "events_dropped": self.events_dropped,
            "kills": self.kills,
            "analysis_seconds": self.analysis_seconds,
        }
        return self._final


# --------------------------------------------------------------------------- live adapter


def _grid_rules(snake: Any) -> Tuple[Any, Rules]:
    from src.core.game_config import GameConfig
    from src.core.mechanics_constants import HEADON_SIZE_RATIO
    from src.evaluation.safety_veto_v3 import grid_for

    grid = grid_for(snake)
    ratio = HEADON_SIZE_RATIO if int(GameConfig.MECHANICS_VERSION) == 2 else float("inf")
    rules = Rules(
        grid.in_bounds,
        int(GameConfig.MIN_BOOST_LENGTH),
        int(GameConfig.BOOST_LENGTH_COST_FRAMES),
        ratio,
    )
    return grid, rules


def view_of(snake: Any, grid: Any) -> View:
    direction = tuple(int(round(d)) for d in snake.direction)
    cells = [grid.to_cell(x, y) for x, y in snake.segments]
    return View(snake.id, cells, direction, snake._logical_length(), int(snake.boost_frames))


def safe_actions(snake: Any, others: Sequence[Any], legal: Sequence[bool]) -> Tuple[List, List]:
    """v8's eligible set (head layer's ``eligible`` with the head check for every action)."""
    from src.evaluation.safety_veto import free_space_threshold, spacious_directions
    from src.evaluation.safety_veto_v3 import grid_for
    from src.evaluation.safety_veto_v6 import head_risky_actions, opponent_head_reach
    from src.evaluation.safety_veto_v8 import _landing_ok

    grid = grid_for(snake)
    risky, _waived = head_risky_actions(snake, opponent_head_reach(snake, others, grid), grid)
    features = snake._get_free_space_features(list(others))
    cap, need = free_space_threshold(snake.length, snake._logical_length())
    spacious = spacious_directions(features, cap, need)
    safe = [
        bool(legal[a])
        and bool(spacious[a % NUM_DIRECTIONS])
        and not risky[a]
        and (a < NUM_DIRECTIONS or bool(_landing_ok(snake, others, a % NUM_DIRECTIONS, cap, need)))
        for a in range(NUM_ACTIONS)
    ]
    return safe, [float(f) for f in features]


class KillCensusVeto:
    """v8 (lambda 8) whose decisions are untouched; the census reads the world afterwards."""

    def __init__(self, lam: float = LAMBDA, game_state: Any = None) -> None:
        from src.evaluation.safety_veto_v8 import SpaceAndHeadVeto

        self.inner = SpaceAndHeadVeto(lam)
        self.census = KillCensus()
        self.game_state = game_state

    def reset(self) -> None:
        self.inner.reset()
        self.census = KillCensus()

    def apply(self, snake, other_snakes, q_values, action_mask, base_action) -> int:
        action = self.inner.apply(snake, other_snakes, q_values, action_mask, base_action)
        others = [o for o in other_snakes if o is not snake and getattr(o, "is_alive", False)]
        others = [o for o in others if o.segments]
        legal = [bool(x) for x in _as_list(action_mask)]
        grid, rules = _grid_rules(snake)
        hero = view_of(snake, grid)
        opps = [view_of(o, grid) for o in others]
        dead = [
            view_of(o, grid)
            for o in other_snakes
            if o is not snake and not getattr(o, "is_alive", False) and o.segments
        ]
        if self.game_state is not None:
            kills = getattr(self.game_state, "frame_kills", None) or {}
            self.census.observe_kills(list(kills.get(snake.id, [])))
        hh = hero.cells[0]
        if any(manhattan(v.cells[0], hh) <= NEAR_CELLS for v in opps):
            safe, space = safe_actions(snake, others, legal)
        else:
            safe, space = [False] * NUM_ACTIONS, [0.0, 0.0, 0.0]
        self.census.observe(
            hero, opps, rules, legal, safe, space, int(action), int(base_action), dead
        )
        return action

    def descriptor(self) -> Dict[str, Any]:
        return self.inner.descriptor()

    def record(self) -> Dict[str, Any]:
        return self.inner.record()

    def diagnostics_record(self) -> Dict[str, Any]:
        out = self.inner.diagnostics_record()
        out["kill_census"] = self.census.finalize()
        return out


def find_game_state(hero: Any, max_depth: int = 12) -> Any:
    """The live ``GameState`` whose ``snakes`` list holds ``hero`` (a calling frame's local).

    Snakes observe each other through per-frame shallow copies, and kill credits live only on
    the game state, so installers running inside ``tournament_eval.rollout`` look it up here.
    """
    frame = sys._getframe(1)
    for _ in range(max_depth):
        if frame is None:
            break
        for value in list(frame.f_locals.values()):
            snakes = getattr(value, "snakes", None)
            if isinstance(snakes, list) and any(s is hero for s in snakes):
                return value
        frame = frame.f_back
    raise RuntimeError("could not find the live game state that holds the hero")


def _as_list(values: Any) -> List[Any]:
    tolist = getattr(values, "tolist", None)
    return list(tolist() if callable(tolist) else values)


def install_kill_census(hero: Any) -> KillCensusVeto:
    if not hasattr(hero, "safety_veto"):
        raise TypeError("the census veto installs only on an AISnake")
    veto = KillCensusVeto(LAMBDA, game_state=find_game_state(hero))
    hero.safety_veto = veto
    return veto


ARM_VETOES = {"K": install_kill_census, "V8": v8screen.INSTALLERS["B"]}

SPEC = dev_screen.ScreenSpec(
    name="kill-census-v8-v1",
    schema=SCHEMA,
    authority=AUTHORITY,
    domain=DOMAIN,
    namespace="worlds",
    arm_vetoes=dict(ARM_VETOES),
    owner="Apex safety lane",
    hypothesis="v8 passes up safe choice-dependent cut-offs whose corpses are worth mass",
    decision_informs="build or skip a v8 'hunting' variant",
    primary_metric="choice-dependent safe cut-off opportunities per episode and corpse value",
    estimator="per-episode counts, pooled by mix (descriptive only)",
)
