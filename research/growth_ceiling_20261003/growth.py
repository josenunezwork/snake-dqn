#!/usr/bin/env python3
"""TIER-0 DIAGNOSTIC: how far is the v8 hero's food intake below an achievable rate?

Not a screen, not gate evidence, no candidate and no decision rule. The v8 death census
(``docs/research/death_census_v8_2026-10-03.md``) found that the released Watch hero
(champion + ``free-space-veto/v8-space-and-head(lambda=8.0)``) survives 61.7% of H5000
episodes, that food is never scarce (nearest pellet ~3.6 cells away) and that survivors
grow ~0.15 mass per frame; +10% intake is worth ~+27 pooled mass. This harness measures
the intake ceiling in the same kind of worlds, so growth can be compared with survival as
the next lever.

Arms (all in the hero slot, all behind the SAME released v8(lambda=8) veto on the SIMD
engine, ``run_simd_eval(vector61=True, hero_safety_veto="v8", vector61_forward="rowwise")``;
every arm changes only the Q row and mask the veto receives, never the veto itself):

* ``H`` hero: the released configuration, untouched (bit-identical to a plain run).
* ``T`` food-first among v8-safe moves (the user's "greedy-food tie-break"; also a cheap
  serving-time candidate): in the speed mode the network chose, the Q row is replaced by
  ``-d(a) + 0.5 * Qn(a)`` (``d`` = path distance to the nearest pellet, ``Qn`` = the
  network's min-max normalized Q in ``[-1, 0]``), so food decides and Q only breaks
  equal-distance ties; the other speed mode keeps its order strictly below. v8's hard
  layers (v2 spacious rule, v5 landing, v6 head layer) are Q-independent filters, and
  v7's re-rank normalizes Q, so v8 then vetoes and space-re-ranks exactly as it does for
  the hero ("among the moves v8 deems safe and spacious, prefer food").
* ``G`` scripted greedy-food: normal speed only (boosts removed from the mask), the Q row
  is ``-d(a)`` with straight > left > right ties; the network's Q is ignored. Equally
  safe in the sense that the identical v8 veto filters it.
* ``N`` hero without boosting: the network's Q with boost actions removed (isolates the
  boost burn, ~74 mass per census episode, from food seeking).

``d(a)``: breadth-first path length (cells) from the head through direction ``a``'s
landing cell to the nearest pellet, every live snake's body a static wall (own tail cell
released), walls out of bounds, a 4096-node budget. A boost uses its direction's ``d``
(path, not frames). For ranking, an unknown direction (blocked, unreachable, over budget)
counts as one more than the farthest known one, so v8's min-max Q normalization keeps the
known directions' differences. Known biases (small): other snakes' tails are walls even
though they move, and the own tail is released even on a growth frame.

**Oracle (upper bound on early/any-phase intake, ignoring competition).** Every
:data:`ORACLE_EVERY` hero decisions the hero's world is frozen and a greedy
nearest-pellet chain collects :data:`ORACLE_PELLETS` pellets at one cell per frame:
``static`` with other snakes' bodies as walls (own body ignored), ``free`` with no walls
(Manhattan). Rate = pellets / path cells. Nearest-neighbour chaining is not an optimal
tour and the world does not move, so this bounds intake only approximately; it ignores
boosting (2 cells per frame at a mass cost, see the summary's break-even line).

Per episode (frame observer + the hero's decisions; all read-only): mass at H1000 / H2500
/ H5000 (dead = 0), deaths and cause, intake per acting frame by length bucket and by
frame phase, net growth by bucket, boost bouts and "wasted" bouts (no pellet during the
bout or the :data:`WASTE_AFTER` frames after it) with their burn, pellets within
:data:`NEAR_RADIUS` of the hero eaten by opponents (attributed exactly from the sim's
traversed cells and ``_last_food_ate``) or evicted, the hero's own path target eaten by
an opponent, frames with no pellet within 5 / 10 cells (the vector61 features always see
the global nearest pellet, so "no food in view" is reported as "no food near"), whether
the executed move was food-optimal, and the oracle samples.

Design: a job file (the RunPod fan-out ``runpod-fanout-job/v1`` shape, wrapper
:data:`WRAPPER`, engine ``simd``) lists one episode per (arm, mix, world). Each episode is
one ``run_simd_eval`` call with one world, so a local slot and a pod produce the same
record. The job runs locally as is (``run``). The fan-out runner (branch ``runpod-runner``)
does not run it yet: :data:`WRAPPER` must be registered in its ``wrappers.WRAPPERS`` and
its pod agent must dispatch this wrapper to ``growth.py episode`` (same CLI and record key
as ``runpod_fanout.episode``) or to :func:`play_episode`.

Attribution limits (rare, accepted): a pellet an opponent ate on the hero's boost
midpoint while the hero ate another pellet that frame counts as the hero's, and an
eaten cell refilled by a same-frame corpse drop does not count as vanished.

Worlds: :data:`WORLDS_PER_MIX` per mix on the fresh namespace :data:`DOMAIN` (``worlds``),
strict balanced rosters, shared by all mixes and arms (paired), checked fail-closed
against every earlier bank (the v8 census's check plus its own domain and every
``*DOMAIN*`` literal under ``research/``).

Usage::

  # 1. job file (from a clean commit that contains this file)
  ./venv/bin/python research/growth_ceiling_20261003/growth.py make-job \\
      --out research/growth_ceiling_20261003/job_v1.json
  # 2. local: one shard per CPU slot (pool 3), tmux + caffeinate, AC + lid open
  caffeinate -dimsu env SNAKE_DQN_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \\
      ./venv/bin/python research/growth_ceiling_20261003/growth.py run \\
      --job research/growth_ceiling_20261003/job_v1.json --shard 1   # and 2, 3
  # 3. summary
  ./venv/bin/python research/growth_ceiling_20261003/growth.py summarize \\
      --job research/growth_ceiling_20261003/job_v1.json
  # smoke: make-job --smoke --horizon 300 --worlds-per-mix 2 --out /tmp/x/job.json, then
  #        run --smoke --job /tmp/x/job.json --root /tmp/x/root --shard 1 --max-episodes 4
  # RunPod pods run one episode per process (same CLI as runpod_fanout.episode):
  python research/growth_ceiling_20261003/growth.py episode --spec SPEC.json \\
      --out-root DIR --ckpt-dir DIR --provider runpod:cpu3c --job-id ID --commit SHA
"""

from __future__ import annotations

import os

os.environ.setdefault("SNAKE_DQN_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
REQUIRED_ENV = {"SNAKE_DQN_DEVICE": "cpu", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import deque  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple  # noqa

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCHEMA = "growth-ceiling-simd/v1"
AUTHORITY = "tier-0 development diagnostic (not a screen, not gate evidence)"
WRAPPER = "growth-ceiling-v1"
JOB_SCHEMA = "runpod-fanout-job/v1"  # research/runpod_fanout/jobspec.py (runpod-runner branch)
JOB_ID = "growth-ceiling-v1"
JOB_PURPOSE = (
    "Tier-0 growth-ceiling diagnostic: v8 hero vs food-seeking controllers in paired worlds"
)
DOMAIN = "apex-growth-ceiling-v1"
SMOKE_DOMAIN = "apex-growth-ceiling-smoke-v1"
NAMESPACE = "worlds"
WORLDS_PER_MIX = 20
HORIZON = 5000
MIXES = ("frozen", "scripted", "mixed")
VARIANT = "v8"
LAMBDA = 8.0
VECTOR61_FORWARD = "rowwise"
ARMS: Dict[str, str] = {
    "H": "hero: released champion + v8(lambda=8), unchanged",
    "T": "food-first among v8-safe moves: Q := -d + 0.5*Qn in the network's speed mode",
    "G": "scripted greedy-food: Q := -d, straight>left>right, normal speed only, + v8",
    "N": "hero without boosting: network Q, boost actions removed, + v8",
}
ROSTER_WIDTH = 5
BFS_BUDGET = 4096  # nodes per path search; beyond it the distance is "far"
FAR = 100_000  # distance used for blocked / unreachable / over-budget directions
T_Q_WEIGHT = 0.5  # weight of the normalized Q (in [-1, 0]) under the food distance in arm T
G_TIE = (0.25, 0.0, 0.5)  # arm G tie penalty by relative action: straight > left > right
ORACLE_EVERY = 25  # hero frames between oracle samples (sim.frame % ORACLE_EVERY == 0)
ORACLE_PELLETS = 20
ORACLE_BUDGET = 20_000
NEAR_RADIUS = 5  # Manhattan radius for "pellets near the hero" (lost-to-opponent tally)
NEAR_FOOD_RADII = (5, 10)
WASTE_AFTER = 10  # a boost bout is "wasted" without a pellet during it or this many frames after
LENGTH_EDGES = (0, 50, 100, 200, 400, 800)  # buckets [a, b); the last is [800, inf)
PHASES = ((0, 1000), (1000, 2500), (2500, 5000))
CHECKPOINT_FRAMES = (500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000)
MASS_EVERY = 50
EXCLUSION_PREFIX = 1000
BOOTSTRAP_RESAMPLES = 5000
BOOTSTRAP_SEED = 20261003
ARTIFACTS = Path("/Users/josenunez/Projects/ml/snake-dqn-artifacts")
DEFAULT_ROOT = ARTIFACTS / "growth-ceiling-20261003" / "run-v1"
DEFAULT_JOB = Path(__file__).resolve().parent / "job_v1.json"
SLOT_ROOT = ARTIFACTS / "pqn-followup-20260909"
SLOT_POOL = 3
INVALID_Q = -1.0e9
NUM_DIRECTIONS = 3
CARDINAL = ((0, -1), (1, 0), (0, 1), (-1, 0))  # == src.simd_env.batch_sim.CARDINAL

Cell = Tuple[int, int]


# ---------------------------------------------------------------------------
# Path distances and the oracle (pure)
# ---------------------------------------------------------------------------
def _bfs_nearest(
    blocked: bytearray, gw: int, gh: int, food: set, start: int, budget: int
) -> Tuple[Optional[int], Optional[int], str]:
    """``(steps, food index, status)`` from flat ``start`` (not itself counted) to the
    nearest pellet over unblocked in-bounds cells; status ``found`` / ``unreachable`` /
    ``budget``. Neighbours in :data:`CARDINAL` order (deterministic)."""
    visited = bytearray(blocked)
    visited[start] = 1
    frontier = deque([(start, 0)])
    nodes = 0
    while frontier:
        cur, dist = frontier.popleft()
        nodes += 1
        if nodes > budget:
            return None, None, "budget"
        x, y = divmod(cur, gh)
        for dx, dy in CARDINAL:
            nx, ny = x + dx, y + dy
            if 0 <= nx < gw and 0 <= ny < gh:
                nxt = nx * gh + ny
                if not visited[nxt]:
                    if nxt in food:
                        return dist + 1, nxt, "found"
                    visited[nxt] = 1
                    frontier.append((nxt, dist + 1))
    return None, None, "unreachable"


def landing_cell(head: Cell, heading: int, rel: int) -> Cell:
    """The cell a relative action (0 left, 1 straight, 2 right) moves the head to."""
    dx, dy = CARDINAL[(int(heading) + (rel - 1)) % 4]
    return int(head[0]) + dx, int(head[1]) + dy


def food_path_distances(
    blocked: bytearray,
    gw: int,
    gh: int,
    food: set,
    head: Cell,
    heading: int,
    budget: int = BFS_BUDGET,
) -> Dict[str, List[Any]]:
    """Per relative direction: path cells to the nearest pellet through its landing cell.

    ``dist[r]`` is 1 when the landing cell holds a pellet, else ``1 + steps`` of
    :func:`_bfs_nearest` from it; ``None`` when the landing cell is out of bounds or
    blocked, or no pellet is found (``status`` says which). ``target[r]`` is the pellet
    cell reached first. ``food`` and ``blocked`` use flat ``x * gh + y`` indices.
    """
    out: Dict[str, List[Any]] = {"dist": [], "target": [], "status": []}
    for rel in range(NUM_DIRECTIONS):
        lx, ly = landing_cell(head, heading, rel)
        if not (0 <= lx < gw and 0 <= ly < gh) or blocked[lx * gh + ly]:
            out["dist"].append(None)
            out["target"].append(None)
            out["status"].append("blocked")
            continue
        flat = lx * gh + ly
        if flat in food:
            out["dist"].append(1)
            out["target"].append((lx, ly))
            out["status"].append("found")
            continue
        steps, hit, status = _bfs_nearest(blocked, gw, gh, food, flat, budget)
        out["dist"].append(None if steps is None else steps + 1)
        out["target"].append(None if hit is None else divmod(hit, gh))
        out["status"].append(status)
    return out


def greedy_chain(
    blocked: bytearray,
    gw: int,
    gh: int,
    food: set,
    start: Cell,
    pellets: int = ORACLE_PELLETS,
    budget: int = ORACLE_BUDGET,
) -> Dict[str, Any]:
    """Greedy nearest-pellet chain from ``start`` in a frozen world (one cell per frame).

    ``food`` is not modified. Returns ``eaten``, ``cells`` and ``rate = eaten / cells``
    (``None`` when nothing was reached).
    """
    remaining = set(food)
    pos = int(start[0]) * gh + int(start[1])
    eaten = cells = 0
    for _ in range(int(pellets)):
        steps, hit, _status = _bfs_nearest(blocked, gw, gh, remaining, pos, budget)
        if steps is None:
            break
        eaten += 1
        cells += steps
        remaining.discard(hit)
        pos = hit
    return {"eaten": eaten, "cells": cells, "rate": (eaten / cells) if cells else None}


# ---------------------------------------------------------------------------
# Arm transforms of the masked Q row (pure)
# ---------------------------------------------------------------------------
def normalized_q(q: Sequence[float], legal: Sequence[bool]) -> np.ndarray:
    """``(q - max) / max(max - min, 1e-6)`` over the legal entries (``nan`` elsewhere)."""
    q = np.asarray(q, np.float64)
    legal = np.asarray(legal, bool)
    out = np.full(q.shape, np.nan)
    if legal.any():
        hi, lo = q[legal].max(), q[legal].min()
        out[legal] = (q[legal] - hi) / max(hi - lo, 1e-6)
    return out


def _distances6(dists: Sequence[Optional[int]]) -> np.ndarray:
    """Recorded distances per action (unknown -> :data:`FAR`)."""
    d = [FAR if v is None else min(int(v), FAR) for v in dists]
    return np.asarray(d + d, np.float64)


def _transform_distances6(dists: Sequence[Optional[int]]) -> np.ndarray:
    """Distances the arms rank by: an unknown direction (blocked, unreachable, over the
    budget) is one more than the farthest known one, so it ranks last without a huge
    value that would flatten v7/v8's min-max normalized Q of the known directions."""
    finite = [int(v) for v in dists if v is not None]
    unknown = (max(finite) + 1) if finite else 0
    d = [unknown if v is None else int(v) for v in dists]
    return np.asarray(d + d, np.float64)


def transform_row(
    arm: str, q: Sequence[float], mask: Sequence[bool], dists: Sequence[Optional[int]], base: int
) -> Tuple[np.ndarray, np.ndarray]:
    """The masked Q row and mask an arm hands to the v8 veto (see the module docstring).

    ``q`` is the network's masked row (``INVALID_Q`` where ``mask`` is False), ``base`` its
    first argmax, ``dists`` the three directions' :func:`food_path_distances`. Illegal
    entries stay ``INVALID_Q``; arm ``H`` returns its inputs unchanged.
    """
    q = np.asarray(q, np.float32).copy()
    mask = np.asarray(mask, bool).copy()
    if arm == "H":
        return q, mask
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if arm in ("G", "N") and mask[:NUM_DIRECTIONS].any():
        mask[NUM_DIRECTIONS:] = False
        q[NUM_DIRECTIONS:] = INVALID_Q
    if arm == "N":
        return q, mask
    d = _transform_distances6(dists)
    out = np.full(6, INVALID_Q, np.float64)
    if arm == "G":
        for a in np.flatnonzero(mask):
            out[a] = -d[a] - G_TIE[a % NUM_DIRECTIONS]
        return out.astype(np.float32), mask
    # arm T: food first in the network's speed mode, then Q; other mode strictly below.
    qn = normalized_q(q, mask)
    score = -d + T_Q_WEIGHT * np.nan_to_num(qn, nan=0.0)
    mode = np.arange(6) >= NUM_DIRECTIONS
    in_mode = mask & (mode == (int(base) >= NUM_DIRECTIONS))
    other = mask & ~in_mode
    out[in_mode] = score[in_mode]
    if other.any():
        floor = score[in_mode].min() if in_mode.any() else 0.0
        out[other] = floor - 1.0 - (score[other].max() - score[other])
    return out.astype(np.float32), mask


# ---------------------------------------------------------------------------
# Hero food view on a BatchSim row
# ---------------------------------------------------------------------------
def _cells(sim: Any, env: int, slot: int) -> np.ndarray:
    k = np.arange(int(sim.seg_count[env, slot]), dtype=np.int64)
    return sim.bodies[env, slot, (int(sim.head_ptr[env, slot]) - k) % sim.cap]


def blocked_grids(sim: Any, env: int, slot: int, grid: Tuple[int, int]) -> Tuple[bytes, bytes]:
    """``(others, all)`` flat ``x * gh + y`` byte grids: other live snakes' cells, and
    those plus the row's own body without its tail cell."""
    gw, gh = grid
    blocked = np.zeros((gw, gh), dtype=bool)
    for other in range(int(sim.S)):
        if other == slot or not sim.alive[env, other]:
            continue
        c = _cells(sim, env, other)
        ok = (c[:, 0] >= 0) & (c[:, 0] < gw) & (c[:, 1] >= 0) & (c[:, 1] < gh)
        blocked[c[ok, 0], c[ok, 1]] = True
    others = blocked.tobytes()
    own = _cells(sim, env, slot)[:-1]
    ok = (own[:, 0] >= 0) & (own[:, 0] < gw) & (own[:, 1] >= 0) & (own[:, 1] < gh)
    blocked[own[ok, 0], own[ok, 1]] = True
    return others, blocked.tobytes()


def food_flat(sim: Any, env: int, grid: Tuple[int, int]) -> set:
    gw, gh = grid
    return {x * gh + y for x, y in sim.food_cells[env] if 0 <= x < gw and 0 <= y < gh}


def food_view(sim: Any, env: int, slot: int, grid: Tuple[int, int], oracle: bool) -> Dict:
    """Path distances per direction (and, when ``oracle``, the two oracle chains)."""
    gw, gh = grid
    others, everything = blocked_grids(sim, env, slot, grid)
    food = food_flat(sim, env, grid)
    head = tuple(int(v) for v in _cells(sim, env, slot)[0])
    view = food_path_distances(
        bytearray(everything), gw, gh, food, head, int(sim.direction[env, slot])
    )
    view["head"] = head
    if oracle:
        view["oracle_static"] = greedy_chain(bytearray(others), gw, gh, food, head)
        view["oracle_free"] = greedy_chain(bytearray(gw * gh), gw, gh, food, head)
    return view


# ---------------------------------------------------------------------------
# Capture (read-only)
# ---------------------------------------------------------------------------
_FRAME_FIELDS = {
    "alive_pre": bool,
    "alive_post": bool,
    "acted": bool,
    "mass_pre": np.int32,
    "mass_post": np.int32,
    "boosted": bool,
    "ate": bool,
    "nearest": np.int32,  # Manhattan to the nearest pellet (-1: none / not acting)
    "near_hero": np.int16,  # pellets within NEAR_RADIUS that vanished: eaten by the hero
    "near_opponent": np.int16,  # ... eaten by an opponent
    "near_other": np.int16,  # ... vanished otherwise (corpse-class: the corpse-cap eviction)
    "near_unexplained": np.int16,  # ... vanished otherwise and not corpse-class (expect 0)
    "target_opponent": bool,  # the executed move's path target was eaten by an opponent
    "target_other": bool,
    "min_d": np.int32,  # best legal direction's path distance (FAR when none)
    "final_d": np.int32,
    "food_optimal": bool,
    "partial_unknown": bool,  # some legal direction had no known path while another had one
    "changed": bool,  # v8 changed the base it was given
    "transformed": bool,  # the arm's base differs from the network's argmax
    "final_boost": bool,
}


class GrowthRecorder:
    """Per-frame hero arrays from the frame observer plus the hero's decisions."""

    def __init__(self, envs: int, horizon: int, monitor: Any = None) -> None:
        self.envs, self.horizon = int(envs), int(horizon)
        self.monitor = monitor
        self.sim: Any = None
        self.pending: Dict[int, Dict[str, Any]] = {}
        self.decisions = [0] * self.envs
        self.oracle: List[List[Dict[str, Any]]] = [[] for _ in range(self.envs)]
        self.frames_observed = 0
        self.arrays = {
            k: np.zeros((self.envs, self.horizon), dtype=t) for k, t in _FRAME_FIELDS.items()
        }
        self.arrays["nearest"][:] = -1
        self.arrays["min_d"][:] = FAR
        self.arrays["final_d"][:] = FAR

    # -- decisions ------------------------------------------------------------
    def record_decision(self, sim: Any, env: int, decision: Dict[str, Any]) -> None:
        if self.sim is None:
            self.sim = sim
        elif sim is not self.sim:
            raise RuntimeError("one recorder per run_simd_eval call")
        if env in self.pending:
            raise RuntimeError(f"two hero decisions for env {env} in one frame")
        self.pending[int(env)] = decision
        self.decisions[int(env)] += 1
        if "oracle" in decision:
            self.oracle[int(env)].append(decision["oracle"])

    # -- frames ---------------------------------------------------------------
    def observe_frame(self, payload: Mapping[str, Any]) -> None:
        t = int(payload["frame"])
        if t != self.frames_observed:
            raise RuntimeError(f"observer frame {t} out of order")
        pre, post = payload["pre"], payload["post"]
        a = self.arrays
        for env in range(self.envs):
            alive_pre = bool(pre["alive"][env])
            valid = bool(post["transition_valid"][env])
            acted = alive_pre and valid
            decision = self.pending.pop(env, None)
            if acted != (decision is not None):
                raise RuntimeError(f"env {env} frame {t}: acted={acted} but decision={decision}")
            a["alive_pre"][env, t] = alive_pre
            a["alive_post"][env, t] = bool(post["alive"][env])
            a["acted"][env, t] = acted
            a["mass_pre"][env, t] = int(pre["logical_mass"][env])
            a["mass_post"][env, t] = int(post["logical_mass"][env])
            if not acted:
                continue
            a["boosted"][env, t] = bool(post["boosted"][env])
            a["ate"][env, t] = bool(post["food_ate"][env])
            for key in ("min_d", "final_d"):
                a[key][env, t] = decision[key]
            for key in ("food_optimal", "partial_unknown", "changed", "transformed", "final_boost"):
                a[key][env, t] = decision[key]
            cells = pre["food_cells"][env]
            if not cells:
                continue
            head = np.asarray(pre["heads"][env], np.int64)
            food = np.asarray(cells, np.int64)
            manhattan = np.abs(food - head).sum(axis=1)
            a["nearest"][env, t] = int(manhattan.min())
            self._attribute(
                env, t, food[manhattan <= NEAR_RADIUS], decision["target"], decision["corpse"]
            )
        self.frames_observed += 1
        if self.monitor is not None:
            self.monitor.wait_if_unsafe()

    def _attribute(
        self, env: int, t: int, near: np.ndarray, target: Optional[Cell], corpse: frozenset
    ) -> None:
        """Who removed each vanished pellet near the hero (and the hero's path target).

        ``corpse`` holds the corpse-class pellets near the hero at decision time; a
        vanished pellet nobody ate is counted ``other`` when it was corpse-class (only
        the corpse cap evicts food) and ``unexplained`` otherwise."""
        sim = self.sim
        post_food = sim.food_set[env]
        hero_cells = step_cells(sim, env, 0)
        eaters = [
            step_cells(sim, env, s)
            for s in range(1, int(sim.S))
            if bool(sim._last_food_ate[env, s])
        ]

        def owner(cell: Cell) -> str:
            if cell in hero_cells and bool(sim._last_food_ate[env, 0]):
                return "hero"
            if any(cell in cells for cells in eaters):
                return "opponent"
            return "other"

        a = self.arrays
        for row in near:
            cell = (int(row[0]), int(row[1]))
            if cell not in post_food:
                who = owner(cell)
                if who == "other" and cell not in corpse:
                    who = "unexplained"
                a[f"near_{who}"][env, t] += 1
        if target is not None and tuple(target) not in post_food:
            who = owner(tuple(target))
            if who != "hero":
                a[f"target_{who}"][env, t] = True


def step_cells(sim: Any, env: int, slot: int) -> set:
    """Cells the snake's head entered on the last step: the head, plus the boost's first
    cell (head - heading) when it moved two. (``BatchSim`` rebuilds its own traversed
    arrays from the heads at the end of every step, so they cannot be read afterwards.)"""
    hx, hy = (int(v) for v in sim.heads()[env, slot])
    cells = {(hx, hy)}
    if bool(sim._boosted_this_step[env, slot]):
        dx, dy = CARDINAL[int(sim.direction[env, slot])]
        cells.add((hx - dx, hy - dy))
    return cells


def near_corpse(sim: Any, env: int, head: Cell, radius: int = NEAR_RADIUS + 2) -> frozenset:
    """Corpse-class pellets within ``radius`` (Manhattan) of ``head``."""
    hx, hy = head
    return frozenset(c for c in sim.corpse_cells[env] if abs(c[0] - hx) + abs(c[1] - hy) <= radius)


def growth_policy_class(arm: str, recorder: GrowthRecorder) -> type:
    """A :class:`Vector61SimdPolicy` subclass whose hero rows run ``arm``'s transform.

    Only rows of ``veto_slots`` (the hero) are touched; the original ``_apply_veto`` (the
    released v8 hook) always makes the final decision. Arm ``H`` passes the original
    tensor, mask and actions through unchanged.
    """
    import torch

    from src.simd_env.vector61_policy import Vector61SimdPolicy

    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")

    class GrowthPolicy(Vector61SimdPolicy):
        growth_arm = arm
        growth_recorder = recorder

        def _apply_veto(self, sim, slots, masked_q, mask, actions):  # type: ignore[override]
            if not self.veto_slots:
                return super()._apply_veto(sim, slots, masked_q, mask, actions)
            if self.veto_variant != VARIANT:
                raise RuntimeError(f"growth arms expect the {VARIANT} hero veto")
            slots_arr = np.asarray(slots, dtype=np.int64).reshape(-1, 2)
            pick = np.flatnonzero(np.isin(slots_arr[:, 1], list(self.veto_slots)))
            if not len(pick):
                return super()._apply_veto(sim, slots, masked_q, mask, actions)
            grid = (int(self.runtime.featurizer.gw), int(self.runtime.featurizer.gh))
            q_np = masked_q.detach().cpu().numpy()
            mask_np = np.asarray(mask, dtype=bool)
            actions_np = np.asarray(actions, dtype=np.int64)
            new_q, new_mask, new_actions = q_np.copy(), mask_np.copy(), actions_np.copy()
            views = {}
            for i in pick:
                env, slot = int(slots_arr[i, 0]), int(slots_arr[i, 1])
                oracle = int(sim.frame[env]) % ORACLE_EVERY == 0
                view = food_view(sim, env, slot, grid, oracle)
                row_q, row_m = transform_row(
                    arm, q_np[i], mask_np[i], view["dist"], int(actions_np[i])
                )
                new_q[i], new_mask[i] = row_q, row_m
                new_actions[i] = int(np.argmax(row_q))
                views[int(i)] = view
            if arm == "H":
                if not np.array_equal(new_actions, actions_np):
                    raise RuntimeError("arm H must not change the base action")
                out = super()._apply_veto(sim, slots, masked_q, mask, actions)
            else:
                out = super()._apply_veto(
                    sim, slots, torch.from_numpy(new_q), new_mask, new_actions
                )
            for i, view in views.items():
                env = int(slots_arr[i, 0])
                final = int(out[i])
                legal_dirs = [r for r in range(NUM_DIRECTIONS) if new_mask[i][r]]
                legal_dirs += [r for r in range(NUM_DIRECTIONS) if new_mask[i][r + NUM_DIRECTIONS]]
                d = _distances6(view["dist"])
                min_d = int(min((d[r] for r in legal_dirs), default=FAR))
                decision = {
                    "net_action": int(actions_np[i]),
                    "base": int(new_actions[i]),
                    "final": final,
                    "min_d": min_d,
                    "final_d": int(d[final]),
                    "food_optimal": bool(min_d < FAR and d[final] <= min_d),
                    "partial_unknown": bool(min_d < FAR and any(d[r] >= FAR for r in legal_dirs)),
                    "changed": final != int(new_actions[i]),
                    "transformed": int(new_actions[i]) != int(actions_np[i]),
                    "final_boost": final >= NUM_DIRECTIONS,
                    "target": view["target"][final % NUM_DIRECTIONS],
                    "corpse": near_corpse(sim, env, view["head"]),
                }
                if "oracle_static" in view:
                    decision["oracle"] = {
                        "frame": int(sim.frame[env]),
                        "length": int(sim.length[env, int(slots_arr[i, 1])]),
                        "static": view["oracle_static"],
                        "free": view["oracle_free"],
                    }
                recorder.record_decision(sim, env, decision)
            return out

    GrowthPolicy.__name__ = GrowthPolicy.__qualname__ = f"GrowthPolicy_{arm}"
    return GrowthPolicy


_ACTIVE: List[Any] = []


@contextmanager
def growth_capture(arm: str, recorder: GrowthRecorder) -> Iterator[type]:
    """Route ``run_simd_eval``'s vector61 policies through :func:`growth_policy_class`."""
    from src.simd_env import eval_engine

    if _ACTIVE:
        raise RuntimeError("growth capture is not re-entrant")
    original = eval_engine.Vector61SimdPolicy
    cls = growth_policy_class(arm, recorder)
    _ACTIVE.append(cls)
    eval_engine.Vector61SimdPolicy = cls
    try:
        yield cls
    finally:
        eval_engine.Vector61SimdPolicy = original
        _ACTIVE.clear()


# ---------------------------------------------------------------------------
# Per-episode metrics (pure)
# ---------------------------------------------------------------------------
def length_bucket(length: int) -> str:
    edges = LENGTH_EDGES
    for lo, hi in zip(edges, edges[1:]):
        if lo <= length < hi:
            return f"{lo}-{hi}"
    return f"{edges[-1]}+"


BUCKETS = tuple(length_bucket(e) for e in LENGTH_EDGES)


def boost_bouts(boosted: np.ndarray, ate: np.ndarray, burn: np.ndarray) -> List[Dict]:
    """Maximal runs of boosted acting frames, with food during/after and their burn."""
    bouts = []
    n = len(boosted)
    t = 0
    while t < n:
        if not boosted[t]:
            t += 1
            continue
        start = t
        while t < n and boosted[t]:
            t += 1
        end = t  # exclusive
        during = int(ate[start:end].sum())
        after = int(ate[end : min(n, end + WASTE_AFTER)].sum())
        bout_burn = int(burn[start:end].sum())
        bouts.append(
            {
                "start": start,
                "frames": end - start,
                "food_during": during,
                "food_after": after,
                "burn": bout_burn,
                "wasted": during + after == 0,
            }
        )
    return bouts


def episode_metrics(
    arrays: Mapping[str, np.ndarray], oracle: Sequence[Mapping[str, Any]], horizon: int
) -> Dict[str, Any]:
    """Growth, intake, boost, competition and food-seeking metrics of one hero episode."""
    a = {k: np.asarray(v) for k, v in arrays.items()}
    acted = a["acted"].astype(bool)
    alive_post = a["alive_post"].astype(bool)
    mass_pre = a["mass_pre"].astype(np.int64)
    mass_post = a["mass_post"].astype(np.int64)
    ate = a["ate"].astype(np.int64) * acted
    died_at = np.flatnonzero(a["alive_pre"].astype(bool) & ~alive_post)
    died = bool(died_at.size)
    n_acted = int(acted.sum())
    # Mass change of acting frames the hero survived: a pellet +1, a boost burn -1 (both
    # can happen on one frame, so the burn is ate - delta, never -min(delta, 0)).
    survived = acted & alive_post
    delta = np.where(survived, mass_post - mass_pre, 0)
    raw_burn = np.where(survived, ate - delta, 0)
    burn = np.clip(raw_burn, 0, None)
    eaten = int(ate.sum())
    out: Dict[str, Any] = {
        "horizon": int(horizon),
        "acting_frames": n_acted,
        "died": died,
        "death_frame_index": int(died_at[0]) if died else None,
        "mass_integral": float((mass_post * alive_post).sum()) / float(horizon),
        "final_alive_mass": int(mass_post[alive_post][-1]) if alive_post.any() else 0,
        "mass_at": {
            str(f): (int(mass_post[f - 1]) if alive_post[f - 1] else 0)
            for f in CHECKPOINT_FRAMES
            if f <= horizon
        },
        "mass_every": [
            int(mass_post[t]) if alive_post[t] else 0
            for t in range(MASS_EVERY - 1, horizon, MASS_EVERY)
        ],
        "food_eaten": eaten,
        "food_per_1000_acting": 1000.0 * eaten / n_acted if n_acted else None,
        "mass_burned": int(burn.sum()),
        "burn_anomalies": int(((raw_burn < 0) | (raw_burn > 1)).sum()),  # expect 0
        "boost_frames": int((a["boosted"].astype(bool) & acted).sum()),
        "kills": None,  # filled from the record
    }
    buckets = np.asarray([length_bucket(int(m)) for m in mass_pre])
    out["by_length"] = {
        b: {
            "frames": int((acted & (buckets == b)).sum()),
            "food": int(ate[acted & (buckets == b)].sum()),
            "net_growth": int(delta[acted & (buckets == b)].sum()),
        }
        for b in BUCKETS
    }
    frames = np.arange(len(acted))
    out["by_phase"] = {
        f"{lo}-{hi}": {
            "frames": int((acted & (frames >= lo) & (frames < hi)).sum()),
            "food": int(ate[(frames >= lo) & (frames < hi)].sum()),
            "net_growth": int(delta[(frames >= lo) & (frames < hi)].sum()),
        }
        for lo, hi in PHASES
        if lo < horizon
    }
    bouts = boost_bouts(a["boosted"].astype(bool) & acted, ate, burn)
    wasted = [b for b in bouts if b["wasted"]]
    out["boost"] = {
        "bouts": len(bouts),
        "wasted_bouts": len(wasted),
        "bout_frames": int(sum(b["frames"] for b in bouts)),
        "wasted_frames": int(sum(b["frames"] for b in wasted)),
        "burn": int(sum(b["burn"] for b in bouts)),
        "wasted_burn": int(sum(b["burn"] for b in wasted)),
        "food_during_bouts": int(sum(b["food_during"] for b in bouts)),
    }
    nearest = a["nearest"].astype(np.int64)
    out["food_near"] = {
        f"none_within_{r}": int((acted & ((nearest < 0) | (nearest > r))).sum())
        for r in NEAR_FOOD_RADII
    }
    seen = acted & (nearest >= 0)
    out["food_near"]["nearest_sum"] = int(nearest[seen].sum())
    out["food_near"]["nearest_frames"] = int(seen.sum())
    out["food_near"]["nearest_mean"] = float(nearest[seen].mean()) if seen.any() else None
    out["food_near"]["unreachable_or_far"] = int((acted & (a["min_d"] >= FAR)).sum())
    out["competition"] = {
        "near_hero": int(a["near_hero"].sum()),
        "near_opponent": int(a["near_opponent"].sum()),
        "near_other": int(a["near_other"].sum()),
        "near_unexplained": int(a["near_unexplained"].sum()),
        "target_opponent": int(a["target_opponent"].sum()),
        "target_other": int(a["target_other"].sum()),
    }
    final_d = a["final_d"].astype(np.int64)
    known = acted & (final_d < FAR)
    out["decisions"] = {
        "food_reachable": int((acted & (a["min_d"] < FAR)).sum()),
        "food_optimal": int((a["food_optimal"].astype(bool) & acted).sum()),
        "partial_unknown": int((a["partial_unknown"].astype(bool) & acted).sum()),
        "final_d_sum": int(final_d[known].sum()),
        "final_d_frames": int(known.sum()),
        "veto_changed": int((a["changed"].astype(bool) & acted).sum()),
        "transformed": int((a["transformed"].astype(bool) & acted).sum()),
        "boost": int((a["final_boost"].astype(bool) & acted).sum()),
        "final_d_mean": (
            float(final_d[acted & (final_d < FAR)].mean())
            if (acted & (final_d < FAR)).any()
            else None
        ),
    }
    samples = []
    for row in oracle:
        samples.append(
            {
                "frame": int(row["frame"]),
                "bucket": length_bucket(int(row["length"])),
                "static_rate": row["static"]["rate"],
                "free_rate": row["free"]["rate"],
                "static_eaten": int(row["static"]["eaten"]),
                "static_cells": int(row["static"]["cells"]),
                "free_eaten": int(row["free"]["eaten"]),
                "free_cells": int(row["free"]["cells"]),
            }
        )
    out["oracle"] = samples
    return out


# ---------------------------------------------------------------------------
# One episode (local slot or pod)
# ---------------------------------------------------------------------------
def load_profile(horizon: int) -> Any:
    """The pinned promotion-v2-watch-rect profile (``scored_horizon`` shortened if asked)."""
    from research.apex_safety_20260926 import dev_screen as ds
    from src.core.config_loader import load_and_initialize_config
    from src.scripts.tournament_eval import evaluation_profile_for_name

    if ds.sha256_file(ds.DEFAULT_CONFIG) != ds.CONFIG_SHA256:
        raise SystemExit("deployment config sha256 differs from the pinned config")
    load_and_initialize_config(str(ds.DEFAULT_CONFIG))
    profile = evaluation_profile_for_name(ds.PROFILE_NAME, ds.HORIZON)
    if profile.digest != ds.PROFILE_DIGEST:
        raise SystemExit("profile digest differs from the pinned promotion-v2 profile")
    if int(horizon) != ds.HORIZON:
        profile = dataclasses.replace(profile, scored_horizon=int(horizon))
    return profile


def episode_key(ep: Mapping[str, Any]) -> str:
    """``<wrapper>__h<H>__<engine>/<arm>-<mix>-<seed>.json`` (the fan-out runner's key)."""
    return (
        f"{ep['wrapper']}__h{int(ep['horizon'])}__{ep['engine']}/"
        f"{ep['arm']}-{ep['mix']}-{int(ep['world_seed'])}.json"
    )


def spec_sha256(ep: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(ep, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def play_episode(
    ep: Mapping[str, Any],
    lookup: Mapping[str, Any],
    profile: Any,
    monitor: Any = None,
    horizon: Optional[int] = None,
) -> Dict[str, Any]:
    """Play one job episode with its arm and return the entry (validated against the record)."""
    from research.apex_safety_20260926 import dev_screen as ds
    from src.evaluation import safety_veto_v8
    from src.evaluation.strict_promotion import _expected_world_identity
    from src.simd_env.eval_engine import run_simd_eval
    from src.simd_env.vector61_policy import vector61_provenance

    if ep["wrapper"] != WRAPPER or ep["engine"] != "simd" or ep["arm"] not in ARMS:
        raise ValueError(f"not a {WRAPPER} simd episode: {ep}")
    horizon = int(ep["horizon"] if horizon is None else horizon)
    if horizon != int(profile.scored_horizon):
        raise ValueError("horizon differs from the profile's scored horizon")
    seed = int(ep["world_seed"])
    row = {
        "world_seed": seed,
        "mix": ep["mix"],
        "slots": [{"member_sha256": s} for s in ep["roster_member_sha256s"]],
    }
    roster = [lookup[s] for s in ep["roster_member_sha256s"]]
    hero = lookup[ds.CHAMPION[1]]
    method = safety_veto_v8.method_for(LAMBDA)
    provenance = vector61_provenance(VECTOR61_FORWARD, VARIANT, LAMBDA)
    recorder = GrowthRecorder(1, horizon, monitor)
    started = time.monotonic()
    with growth_capture(ep["arm"], recorder):
        records = run_simd_eval(
            hero,
            roster,
            horizon,
            [seed],
            profile=profile,
            opponent_specs_by_world={seed: roster},
            world_identities={seed: _expected_world_identity(row)},
            mix_id=ep["mix"],
            frame_observer=recorder.observe_frame,
            vector61=True,
            hero_safety_veto=VARIANT,
            vector61_forward=VECTOR61_FORWARD,
            hero_safety_veto_lambda=LAMBDA,
        )
    wall = time.monotonic() - started
    record = json.loads(json.dumps(records[0], allow_nan=False))
    if recorder.frames_observed != horizon:
        raise RuntimeError(f"observer saw {recorder.frames_observed} of {horizon} frames")
    if int(record["seed"]) != seed:
        raise RuntimeError("record seed differs from the episode")
    probe = record["probes"]["safety_veto"]
    if probe["method"] != method or record.get("vector61_policy") != dict(provenance):
        raise RuntimeError(f"hero is not v8({LAMBDA}): {probe['method']}")
    arrays = {k: v[0].copy() for k, v in recorder.arrays.items()}
    metrics = episode_metrics(arrays, recorder.oracle[0], horizon)
    acting = int(arrays["acted"].sum())
    if not (recorder.decisions[0] == acting == int(probe["counters"]["decisions"])):
        raise RuntimeError(
            f"decisions {recorder.decisions[0]} / acting {acting} / probe "
            f"{probe['counters']['decisions']} differ"
        )
    if abs(metrics["mass_integral"] - float(record["mass_integral"])) > 1e-9:
        raise RuntimeError("trajectory mass integral differs from the record")
    if metrics["died"] != (float(record["deaths"]) >= 1):
        raise RuntimeError("trajectory death flag differs from the record")
    metrics["kills"] = record.get("kills")
    return {
        "schema_version": SCHEMA,
        "authority": AUTHORITY,
        "wrapper": WRAPPER,
        "arm": ep["arm"],
        "arm_definition": ARMS[ep["arm"]],
        "mix": ep["mix"],
        "world_index": int(ep["world_index"]),
        "world_seed": seed,
        "roster_member_sha256s": list(ep["roster_member_sha256s"]),
        "hero_sha256": ds.CHAMPION[1],
        "horizon": horizon,
        "engine": "simd",
        "veto": {"variant": VARIANT, "lambda": LAMBDA, "method": method},
        "spec_sha256": spec_sha256(ep),
        "death_cause": record["probes"].get("death_cause"),
        "metrics": metrics,
        "record": record,
        "wall_seconds": wall,
    }


def deterministic_view(entry: Mapping[str, Any]) -> Any:
    """``entry`` minus every key containing ``seconds`` and the platform/fanout stamps."""

    def strip(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {k: strip(v) for k, v in value.items() if "seconds" not in str(k)}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    return strip({k: v for k, v in entry.items() if k not in ("platform", "fanout")})


def entry_bytes(entry: Mapping[str, Any]) -> bytes:
    return (json.dumps(entry, sort_keys=True, indent=1, allow_nan=False) + "\n").encode()


def write_entry(out_root: Path, key: str, entry: Mapping[str, Any]) -> str:
    """Create-only write (atomic link); an existing file must match deterministically."""
    dest = Path(out_root) / key
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    tmp.write_bytes(entry_bytes(entry))
    try:
        os.link(tmp, dest)
        return "written"
    except FileExistsError:
        old = json.loads(dest.read_text(encoding="utf-8"))
        same = json.dumps(deterministic_view(old), sort_keys=True) == json.dumps(
            deterministic_view(json.loads(entry_bytes(entry))), sort_keys=True
        )
        return "duplicate-verified" if same else "DIVERGENT"
    finally:
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Seeds, disjointness and the job file
# ---------------------------------------------------------------------------
def world_seeds(domain: str, count: int) -> List[int]:
    from research.apex_safety_20260926 import dev_screen as ds

    return ds.screen_seeds(count, domain, NAMESPACE)


_DOMAIN_LITERAL = re.compile(r"^\s*[A-Z0-9_]*DOMAIN[A-Z0-9_]*\s*=\s*\"([^\"]+)\"", re.M)


def repo_domain_literals() -> List[str]:
    """Every ``*DOMAIN* = "..."`` string literal under ``research/`` (this module excluded)."""
    found = set()
    for path in sorted((REPO / "research").rglob("*.py")):
        if path.resolve() == Path(__file__).resolve():
            continue
        found.update(_DOMAIN_LITERAL.findall(path.read_text(encoding="utf-8", errors="replace")))
    return sorted(found)


def disjointness(seeds: Sequence[int], domain: str) -> Dict[str, Any]:
    """Fail-closed: the v8 census's report (v8 serving lane's seed report plus its extra
    domains and observed serving seeds), the census's own domains, every repo domain
    literal (purposes ``worlds`` and the web purposes, first 1000 seeds) and the other
    growth-ceiling domain."""
    from research.apex_safety_20260926 import dev_screen as ds
    from research.death_census_v8_20261003 import census

    report = census.disjointness(seeds, domain)
    mine = set(int(s) for s in seeds)
    domains = set(repo_domain_literals()) | {census.DOMAIN, census.SMOKE_DOMAIN}
    domains |= {DOMAIN, SMOKE_DOMAIN}
    domains.discard(domain)
    purposes = ("worlds",) + tuple(census.WEB_PURPOSES)
    overlaps: Dict[str, List[int]] = {}
    for name in sorted(domains):
        for purpose in sorted(set(purposes)):
            bank = {ds.uint32_seed(name, purpose, i) for i in range(EXCLUSION_PREFIX)}
            hits = sorted(mine & bank)
            if hits:
                overlaps[f"{name}/{purpose}[0:{EXCLUSION_PREFIX}]"] = hits
    return {
        "domain": domain,
        "count": len(mine),
        "census_report": report,
        "repo_domains_checked": sorted(domains),
        "repo_overlaps": overlaps,
        "disjoint": bool(report["disjoint"]) and not overlaps and len(mine) == len(seeds),
    }


def build_job(
    commit: str,
    worlds_per_mix: int = WORLDS_PER_MIX,
    arms: Sequence[str] = tuple(ARMS),
    mixes: Sequence[str] = MIXES,
    horizon: int = HORIZON,
    domain: str = DOMAIN,
    job_id: str = JOB_ID,
    max_wall_minutes: float = 240,
) -> Dict[str, Any]:
    """The fan-out job: one episode per (world, mix, arm), worlds shared by mixes/arms."""
    from research.apex_safety_20260926 import dev_screen as ds
    from src.evaluation.strict_promotion import scripted_agent

    if any(a not in ARMS for a in arms) or any(m not in MIXES for m in mixes):
        raise ValueError("unknown arm or mix")
    seeds = world_seeds(domain, int(worlds_per_mix))
    index = {s: i for i, s in enumerate(seeds)}
    scripted = {scripted_agent(n)["sha256"] for n in ("greedy_food", "random_safe")}
    used = {ds.CHAMPION[1]}
    episodes = []
    for row in ds._design_rows(seeds):
        if row["mix"] not in mixes:
            continue
        roster = [slot["member_sha256"] for slot in row["slots"]]
        if len(roster) != ROSTER_WIDTH:
            raise ValueError("roster width differs from 5")
        used.update(s for s in roster if s not in scripted)
        for arm in arms:
            episodes.append(
                {
                    "wrapper": WRAPPER,
                    "arm": arm,
                    "mix": row["mix"],
                    "world_seed": int(row["world_seed"]),
                    "world_index": index[int(row["world_seed"])],
                    "horizon": int(horizon),
                    "engine": "simd",
                    "roster_member_sha256s": roster,
                }
            )
    return {
        "schema": JOB_SCHEMA,
        "job_id": job_id,
        "tier": "tier1",
        "purpose": JOB_PURPOSE,
        "repo_commit": commit,
        "max_wall_minutes": max_wall_minutes,
        "checkpoints": sorted(used),
        "episodes": episodes,
    }


JOB_KEYS = {
    "schema",
    "job_id",
    "tier",
    "purpose",
    "repo_commit",
    "max_wall_minutes",
    "checkpoints",
    "episodes",
}
EPISODE_KEYS = {
    "wrapper",
    "arm",
    "mix",
    "world_seed",
    "world_index",
    "horizon",
    "engine",
    "roster_member_sha256s",
}
FORBIDDEN_FRAGMENTS = ("strict", "serving", "qualif", "gate", "promot", "tier2", "tier-2")


def validate_job(job: Any) -> List[str]:
    """Problems with a job (shape of ``runpod-fanout-job/v1`` plus this wrapper's rules)."""
    if not isinstance(job, Mapping) or set(job) != JOB_KEYS:
        return [f"job keys must be exactly {sorted(JOB_KEYS)}"]
    errors = []
    if job["schema"] != JOB_SCHEMA or job["tier"] != "tier1":
        errors.append("schema/tier")
    job_id = str(job["job_id"])
    if not re.match(r"^[a-z0-9][a-z0-9-]{2,23}$", job_id) or "--" in job_id or job_id[-1] == "-":
        errors.append("job_id")
    mw = job["max_wall_minutes"]
    if isinstance(mw, bool) or not isinstance(mw, (int, float)) or not 5 <= mw <= 24 * 60:
        errors.append("max_wall_minutes must be in [5, 1440]")
    if not re.match(r"^[0-9a-f]{40}$", str(job["repo_commit"])):
        errors.append("repo_commit must be a full commit id")
    for label in ("job_id", "purpose", "tier"):
        low = str(job[label]).lower()
        hit = [f for f in FORBIDDEN_FRAGMENTS if f in low]
        if hit:
            errors.append(f"{label} contains forbidden fragment(s) {hit}")
    keys = set()
    for i, ep in enumerate(job["episodes"]):
        if not isinstance(ep, Mapping) or set(ep) != EPISODE_KEYS:
            errors.append(f"episodes[{i}] keys")
            continue
        if ep["wrapper"] != WRAPPER or ep["engine"] != "simd" or ep["arm"] not in ARMS:
            errors.append(f"episodes[{i}] wrapper/engine/arm")
        if ep["mix"] not in MIXES or len(ep["roster_member_sha256s"]) != ROSTER_WIDTH:
            errors.append(f"episodes[{i}] mix/roster")
        elif not all(re.match(r"^[0-9a-f]{64}$", str(x)) for x in ep["roster_member_sha256s"]):
            errors.append(f"episodes[{i}] roster entries must be sha256s")
        if any(f in str(ep["wrapper"]).lower() for f in FORBIDDEN_FRAGMENTS):
            errors.append(f"episodes[{i}] wrapper contains a forbidden fragment")
        key = episode_key(ep)
        if key in keys:
            errors.append(f"duplicate episode {key}")
        keys.add(key)
    if not job["episodes"]:
        errors.append("no episodes")
    return errors


def job_design(job: Mapping[str, Any]) -> Dict[str, Any]:
    """Arms, mixes and seeds of a job; every (arm, mix) must cover the same worlds."""
    eps = job["episodes"]
    arms = sorted({e["arm"] for e in eps})
    mixes = sorted({e["mix"] for e in eps})
    cells = {
        (a, m): sorted(int(e["world_seed"]) for e in eps if (e["arm"], e["mix"]) == (a, m))
        for a in arms
        for m in mixes
    }
    seeds = sorted({int(e["world_seed"]) for e in eps})
    paired = all(v == seeds for v in cells.values())
    return {
        "arms": arms,
        "mixes": mixes,
        "seeds": seeds,
        "paired": paired,
        "horizons": sorted({int(e["horizon"]) for e in eps}),
    }


# ---------------------------------------------------------------------------
# Summary (pure, from episode entries only)
# ---------------------------------------------------------------------------
def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def _ratio(num: float, den: float) -> Optional[float]:
    return float(num) / float(den) if den else None


def paired_delta(diffs: Sequence[float], seed: int = BOOTSTRAP_SEED) -> Optional[Dict]:
    """Mean paired difference with a deterministic percentile-bootstrap 95% interval."""
    d = np.asarray(list(diffs), np.float64)
    if d.size == 0:
        return None
    rng = np.random.default_rng(seed)
    if d.size > 1:
        boots = d[rng.integers(0, d.size, size=(BOOTSTRAP_RESAMPLES, d.size))].mean(axis=1)
        lo, hi = (float(v) for v in np.quantile(boots, [0.025, 0.975]))
    else:
        lo = hi = float(d[0])
    return {
        "n": int(d.size),
        "mean": float(d.mean()),
        "ci95": [lo, hi],
        "sd": float(d.std(ddof=1)) if d.size > 1 else None,
    }


def summarize_cell(entries: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Pooled statistics of one (arm, mix) cell (or of an arm over all mixes)."""
    ms = [e["metrics"] for e in entries]
    n = len(ms)
    acting = sum(m["acting_frames"] for m in ms)
    causes: Dict[str, int] = {}
    for e in entries:
        label = e["death_cause"] if e["metrics"]["died"] else "survived"
        causes[str(label)] = causes.get(str(label), 0) + 1
    out: Dict[str, Any] = {
        "episodes": n,
        "outcomes": dict(sorted(causes.items())),
        "death_fraction": _ratio(sum(m["died"] for m in ms), n),
        "mass_integral": _mean([m["mass_integral"] for m in ms]),
        "mass_at": (
            {f: _mean([m["mass_at"].get(f) for m in ms]) for f in ms[0]["mass_at"]} if ms else {}
        ),
        "final_mass_survivors": _mean([m["final_alive_mass"] for m in ms if not m["died"]]),
        "food_per_1000_acting": (
            1000.0 * _ratio(sum(m["food_eaten"] for m in ms), acting) if acting else None
        ),
        "net_growth_per_1000_acting": (
            1000.0 * sum(sum(b["net_growth"] for b in m["by_length"].values()) for m in ms) / acting
            if acting
            else None
        ),
        "mass_burned_per_episode": _mean([m["mass_burned"] for m in ms]),
        "boost_fraction": _ratio(sum(m["boost_frames"] for m in ms), acting),
        "kills_per_episode": _mean([m["kills"] for m in ms]),
    }
    by_len = {}
    for b in BUCKETS:
        frames = sum(m["by_length"][b]["frames"] for m in ms)
        food = sum(m["by_length"][b]["food"] for m in ms)
        growth = sum(m["by_length"][b]["net_growth"] for m in ms)
        static = [
            s["static_rate"]
            for m in ms
            for s in m["oracle"]
            if s["bucket"] == b and s["static_rate"] is not None
        ]
        free = [
            s["free_rate"]
            for m in ms
            for s in m["oracle"]
            if s["bucket"] == b and s["free_rate"] is not None
        ]
        samples = [s for m in ms for s in m["oracle"] if s["bucket"] == b]
        static_rate = _ratio(
            sum(s["static_eaten"] for s in samples), sum(s["static_cells"] for s in samples)
        )
        free_rate = _ratio(
            sum(s["free_eaten"] for s in samples), sum(s["free_cells"] for s in samples)
        )
        intake = _ratio(food, frames)
        by_len[b] = {
            "frames": frames,
            "intake_per_frame": intake,
            "net_growth_per_frame": _ratio(growth, frames),
            # Primary: pooled pellets / pooled path cells; the mean of per-sample rates
            # (Jensen: >= the pooled ratio) is kept as a secondary number.
            "oracle_static_rate": static_rate,
            "oracle_free_rate": free_rate,
            "oracle_static_rate_mean_of_samples": _mean(static),
            "oracle_free_rate_mean_of_samples": _mean(free),
            "oracle_samples": len(samples),
            "intake_over_oracle_static": (
                intake / static_rate if intake is not None and static_rate else None
            ),
        }
    out["by_length"] = by_len
    out["by_phase"] = {}
    for ph in (ms[0]["by_phase"] if ms else {}):
        frames = sum(m["by_phase"][ph]["frames"] for m in ms)
        out["by_phase"][ph] = {
            "frames": frames,
            "intake_per_frame": _ratio(sum(m["by_phase"][ph]["food"] for m in ms), frames),
            "net_growth_per_frame": _ratio(
                sum(m["by_phase"][ph]["net_growth"] for m in ms), frames
            ),
        }
    bouts = sum(m["boost"]["bouts"] for m in ms)
    out["boost"] = {
        "bouts_per_episode": _ratio(bouts, n),
        "wasted_bout_fraction": _ratio(sum(m["boost"]["wasted_bouts"] for m in ms), bouts),
        "burn_per_episode": _ratio(sum(m["boost"]["burn"] for m in ms), n),
        "wasted_burn_per_episode": _ratio(sum(m["boost"]["wasted_burn"] for m in ms), n),
        "food_per_boost_frame": _ratio(
            sum(m["boost"]["food_during_bouts"] for m in ms),
            sum(m["boost"]["bout_frames"] for m in ms),
        ),
    }
    per_k = lambda key, sub: (  # noqa: E731
        1000.0 * sum(m[sub][key] for m in ms) / acting if acting else None
    )
    out["food_near"] = {
        **{
            k: _ratio(sum(m["food_near"][k] for m in ms), acting)
            for k in ("none_within_5", "none_within_10", "unreachable_or_far")
        },
        "nearest_mean": _ratio(
            sum(m["food_near"]["nearest_sum"] for m in ms),
            sum(m["food_near"]["nearest_frames"] for m in ms),
        ),
    }
    out["competition_per_1000_acting"] = {
        k: per_k(k, "competition")
        for k in (
            "near_hero",
            "near_opponent",
            "near_other",
            "near_unexplained",
            "target_opponent",
            "target_other",
        )
    }
    out["decisions"] = {
        "food_optimal_fraction": _ratio(
            sum(m["decisions"]["food_optimal"] for m in ms),
            sum(m["decisions"]["food_reachable"] for m in ms),
        ),
        "food_reachable_fraction": _ratio(
            sum(m["decisions"]["food_reachable"] for m in ms), acting
        ),
        "partial_unknown_fraction": _ratio(
            sum(m["decisions"]["partial_unknown"] for m in ms), acting
        ),
        "burn_anomalies": sum(m["burn_anomalies"] for m in ms),
        "veto_changed_fraction": _ratio(sum(m["decisions"]["veto_changed"] for m in ms), acting),
        "transformed_fraction": _ratio(sum(m["decisions"]["transformed"] for m in ms), acting),
        "final_d_mean": _ratio(
            sum(m["decisions"]["final_d_sum"] for m in ms),
            sum(m["decisions"]["final_d_frames"] for m in ms),
        ),
    }
    return out


PAIRED_METRICS: Dict[str, Callable[[Mapping[str, Any]], Optional[float]]] = {
    "mass_integral": lambda m: m["mass_integral"],
    "mass_at_1000": lambda m: m["mass_at"].get("1000"),
    "mass_at_2500": lambda m: m["mass_at"].get("2500"),
    "mass_at_5000": lambda m: m["mass_at"].get("5000"),
    "died": lambda m: float(m["died"]),
    "food_per_1000_acting": lambda m: m["food_per_1000_acting"],
}


def summarize(entries: Sequence[Mapping[str, Any]], boost_cost_frames: Optional[int] = None):
    """Per arm x mix and pooled tables, paired deltas vs ``H`` and the headline ratios."""
    arms = sorted({e["arm"] for e in entries}, key=lambda a: list(ARMS).index(a))
    mixes = sorted({e["mix"] for e in entries})
    out: Dict[str, Any] = {"episodes": len(entries), "arms": arms, "mixes": mixes}
    out["by_arm"] = {
        arm: {
            **{
                mix: summarize_cell([e for e in entries if (e["arm"], e["mix"]) == (arm, mix)])
                for mix in mixes
            },
            "pooled": summarize_cell([e for e in entries if e["arm"] == arm]),
        }
        for arm in arms
    }
    by_key = {(e["arm"], e["mix"], int(e["world_seed"])): e["metrics"] for e in entries}
    paired: Dict[str, Any] = {}
    if "H" in arms:
        for arm in [a for a in arms if a != "H"]:
            paired[arm] = {}
            for metric, fn in PAIRED_METRICS.items():
                cell = {}
                for scope in list(mixes) + ["pooled"]:
                    by_seed: Dict[int, List[float]] = {}
                    for (a, mix, seed), m in sorted(by_key.items()):
                        if a != arm or (scope != "pooled" and mix != scope):
                            continue
                        h = by_key.get(("H", mix, seed))
                        if h is None:
                            continue
                        x, y = fn(m), fn(h)
                        if x is not None and y is not None:
                            by_seed.setdefault(seed, []).append(x - y)
                    # One unit per world seed: the pooled scope averages a seed's mixes
                    # first (the mixes share world seeds, so their pairs are correlated).
                    cell[scope] = paired_delta([float(np.mean(v)) for v in by_seed.values()])
                paired[arm][metric] = cell
    out["paired_vs_H"] = paired
    head = {}
    hero = out["by_arm"].get("H", {}).get("pooled")
    for arm in arms:
        pooled = out["by_arm"][arm]["pooled"]
        head[arm] = {
            "food_per_1000_acting": pooled["food_per_1000_acting"],
            "intake_vs_H": (
                pooled["food_per_1000_acting"] / hero["food_per_1000_acting"]
                if hero and hero["food_per_1000_acting"] and pooled["food_per_1000_acting"]
                else None
            ),
            "mass_integral": pooled["mass_integral"],
            "death_fraction": pooled["death_fraction"],
            "mass_at_5000": pooled["mass_at"].get("5000"),
        }
    out["headline"] = head
    if boost_cost_frames:
        out["boost_break_even"] = {
            "rule": "boosting nets more mass per frame than normal speed iff the pellet rate per "
            "cell exceeds 1/boost_length_cost_frames (2r - 1/c > r)",
            "boost_length_cost_frames": int(boost_cost_frames),
            "pellets_per_cell_needed": 1.0 / float(boost_cost_frames),
        }
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def dirty_paths(allowed: Sequence[Path] = ()) -> List[str]:
    """Modified, staged or untracked paths (``allowed`` repo files excepted)."""
    out = _git("status", "--porcelain", "--untracked-files=all")
    keep = set()
    for path in allowed:
        try:
            keep.add(str(Path(path).resolve().relative_to(REPO)))
        except ValueError:
            pass
    return [line[3:] for line in out.splitlines() if line.strip() and line[3:] not in keep]


def head_matches_job_commit(commit: str, job_path: Path) -> Optional[str]:
    """``None`` when HEAD equals ``commit`` except for the job file and its intent."""
    try:
        changed = _git("diff", "--name-only", commit, "HEAD").splitlines()
    except subprocess.CalledProcessError:
        return f"commit {commit} not found"
    allowed = set()
    for p in (job_path, intent_path(job_path)):
        try:
            allowed.add(str(Path(p).resolve().relative_to(REPO)))
        except ValueError:
            pass
    extra = [c for c in changed if c not in allowed]
    return f"HEAD differs from the job commit in {extra}" if extra else None


def intent_path(job_path: Path) -> Path:
    return Path(job_path).with_suffix(".intent.json")


def write_new_json(path: Path, value: Any) -> None:
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=1, allow_nan=False)
        stream.write("\n")


def make_job_main(a: argparse.Namespace) -> int:
    domain = SMOKE_DOMAIN if a.smoke else DOMAIN
    commit = _git("rev-parse", a.commit)
    if not a.smoke and dirty_paths():
        print("refusing: working tree is dirty", file=sys.stderr)
        return 2
    job = build_job(
        commit,
        a.worlds_per_mix,
        a.arms.split(","),
        a.mixes.split(","),
        a.horizon,
        domain,
        a.job_id,
        a.max_wall_minutes,
    )
    errors = validate_job(job)
    if errors:
        print(f"refusing: {errors}", file=sys.stderr)
        return 2
    design = job_design(job)
    report = disjointness(design["seeds"], domain)
    if not report["disjoint"]:
        print(f"refusing: seeds overlap earlier banks: {report['repo_overlaps']}", file=sys.stderr)
        return 2
    out = Path(a.out)
    write_new_json(out, job)
    write_new_json(
        intent_path(out),
        {
            "schema_version": SCHEMA,
            "authority": AUTHORITY,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "job_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            "repo_commit": commit,
            "worlds": {
                "domain": domain,
                "namespace": NAMESPACE,
                "recipe": "uint32 big-endian prefix of sha256('<domain>|<namespace>|<i>')",
                "worlds_per_mix": a.worlds_per_mix,
                "seeds": design["seeds"],
                "rosters": "dev_screen._design_rows (strict balanced), shared by mixes/arms",
                "disjointness": report,
            },
            "arms": {k: ARMS[k] for k in design["arms"]},
            "veto": {"variant": VARIANT, "lambda": LAMBDA, "forward": VECTOR61_FORWARD},
            "parameters": {
                "bfs_budget": BFS_BUDGET,
                "far": FAR,
                "t_q_weight": T_Q_WEIGHT,
                "g_tie": list(G_TIE),
                "oracle_every": ORACLE_EVERY,
                "oracle_pellets": ORACLE_PELLETS,
                "near_radius": NEAR_RADIUS,
                "waste_after": WASTE_AFTER,
                "length_edges": list(LENGTH_EDGES),
            },
        },
    )
    print(
        json.dumps(
            {
                "episodes": len(job["episodes"]),
                **{k: design[k] for k in ("arms", "mixes")},
                "worlds": len(design["seeds"]),
                "out": str(out),
            },
            indent=1,
        )
    )
    return 0


def load_job(path: Path) -> Dict[str, Any]:
    job = json.loads(Path(path).read_text(encoding="utf-8"))
    errors = validate_job(job)
    if errors:
        raise SystemExit(f"refusing: invalid job: {errors}")
    return job


def run_refusal(a: argparse.Namespace, job: Mapping[str, Any]) -> Optional[str]:
    """Pre-flight refusals of a local shard (no side effects)."""
    from research.death_census_v8_20261003 import census

    if not 1 <= int(a.shard) <= int(a.shards):
        return f"--shard must be in 1..{a.shards}"
    design = job_design(job)
    if not design["paired"]:
        return "job is not paired (every arm x mix must cover the same worlds)"
    if not a.smoke:
        if a.max_episodes is not None:
            return "--max-episodes is smoke-only"
        if design["horizons"] != [HORIZON]:
            return "real runs need H5000 episodes"
        if dirty_paths((Path(a.job), intent_path(Path(a.job)))):
            return "working tree is dirty (real shards run from a clean commit)"
        mismatch = head_matches_job_commit(job["repo_commit"], Path(a.job))
        if mismatch:
            return mismatch
        intent = intent_path(Path(a.job))
        if not intent.is_file():
            return f"job intent missing: {intent}"
        meta = json.loads(intent.read_text())
        if meta["job_sha256"] != hashlib.sha256(Path(a.job).read_bytes()).hexdigest():
            return "job file differs from its intent's sha256"
        if meta["worlds"]["domain"] != DOMAIN or not meta["worlds"]["disjointness"]["disjoint"]:
            return "job intent is not the disjoint growth-ceiling domain"
    wrong = {k: os.environ.get(k) for k, v in REQUIRED_ENV.items() if os.environ.get(k) != v}
    if wrong:
        return f"environment must have {REQUIRED_ENV}, got {wrong}"
    if not census.on_ac_power():
        return "`pmset -g batt` does not show 'AC Power'"
    if not census.lid_open():
        return "lid is closed (or AppleClamshellState unreadable)"
    return None


def shard_episodes(job: Mapping[str, Any], shard: int, shards: int) -> List[Dict[str, Any]]:
    """Episode ``i`` (job order) with ``i % shards == shard - 1``."""
    return [dict(e) for i, e in enumerate(job["episodes"]) if i % int(shards) == int(shard) - 1]


def run_main(a: argparse.Namespace) -> int:
    from research.apex_safety_20260926 import dev_screen as ds
    from research.death_census_v8_20261003 import census

    job = load_job(Path(a.job))
    refusal = run_refusal(a, job)
    if refusal:
        print(f"refusing: {refusal}", file=sys.stderr)
        return 2
    root = Path(a.root).resolve()
    shard_dir = root / f"shard-{int(a.shard)}"
    if shard_dir.exists() and not a.resume:
        print(f"refusing: {shard_dir} exists (pass --resume to continue it)", file=sys.stderr)
        return 2
    try:
        slots = ds.acquire_cpu_slots(SLOT_ROOT, 1, float(a.slot_timeout), pool=SLOT_POOL)
    except (FileNotFoundError, TimeoutError) as exc:
        print(f"refusing: {exc}", file=sys.stderr)
        return 2
    try:
        return _run_shard(a, job, root, shard_dir, Path(slots[0].name).name, census, ds)
    finally:
        ds.release_cpu_slots(slots)


def _run_shard(a, job, root: Path, shard_dir: Path, slot: str, census: Any, ds: Any) -> int:
    from research.compute.thermal_guard import ThermalGuard, admit_next_episode

    ds._configure_torch()
    shard_dir.mkdir(parents=True, exist_ok=True)
    log = census.EventLog(shard_dir / "events.jsonl")
    monitor = census.SafetyMonitor(max_pause=float(a.max_pause_seconds), log=log).start()
    guard = ThermalGuard(ac_reader=census.on_ac_power)
    ckpt_dir = shard_dir / f"checkpoints-{os.getpid()}"
    ckpt_dir.mkdir()
    snapshots = ds.snapshot_checkpoints(ds.DEFAULT_CHECKPOINT_DIR, ckpt_dir)
    lookup = ds.agent_lookup(snapshots)
    profiles: Dict[int, Any] = {}
    episodes = shard_episodes(job, a.shard, a.shards)
    if a.max_episodes is not None:
        episodes = episodes[: int(a.max_episodes)]
    out_root = root / "episodes"
    log(
        {
            "event": "start",
            "slot": slot,
            "episodes": len(episodes),
            "smoke": bool(a.smoke),
            "horizons": job_design(job)["horizons"],
            "git": _git("rev-parse", "HEAD"),
            "job": str(a.job),
            "thermal_guard": guard.config(),
            **monitor.state,
        }
    )
    done = skipped = 0
    try:
        for ep in episodes:
            key = episode_key(ep)
            if (out_root / key).is_file():
                skipped += 1
                continue
            monitor.wait_if_unsafe()
            ok, reason, _counts = admit_next_episode(
                guard,
                backoff_seconds=float(a.thermal_backoff_seconds),
                max_backoffs=int(a.thermal_max_backoffs),
                seconds_left=lambda: math.inf,
                budget_seconds=0.0,
                log=log,
                sleep=time.sleep,
            )
            if not ok:
                log({"event": "stop", "reason": reason})
                print(f"stopped: {reason}", file=sys.stderr)
                return 3
            horizon = int(ep["horizon"])
            if horizon not in profiles:
                profiles[horizon] = load_profile(horizon)
            entry = play_episode(ep, lookup, profiles[horizon], monitor)
            entry["fanout"] = {
                "provider": f"local:{slot}",
                "episode_key": key,
                "repo_commit": job["repo_commit"],
                "job_id": job["job_id"],
            }
            status = write_entry(out_root, key, entry)
            guard.record_episode(f"{ep['arm']}/{ep['mix']}", entry["wall_seconds"])
            log(
                {
                    "event": "episode",
                    "key": key,
                    "status": status,
                    "wall_seconds": entry["wall_seconds"],
                    "died": entry["metrics"]["died"],
                }
            )
            print(
                json.dumps(
                    {
                        "key": key,
                        "status": status,
                        "cause": entry["death_cause"],
                        "mass": round(entry["metrics"]["mass_integral"], 1),
                        "wall": round(entry["wall_seconds"], 1),
                    }
                ),
                flush=True,
            )
            if status == "DIVERGENT":
                return 3
            done += 1
    finally:
        monitor.stop()
        log(
            {
                "event": "done",
                "played": done,
                "skipped": skipped,
                "safety_pauses": monitor.pauses,
                "safety_paused_seconds": monitor.paused_seconds,
            }
        )
    return 0


def episode_main(a: argparse.Namespace) -> int:
    """One episode, the RunPod fan-out CLI shape (``runpod_fanout.episode``)."""
    from research.apex_safety_20260926 import dev_screen as ds

    wrong = {k: os.environ.get(k) for k, v in REQUIRED_ENV.items() if os.environ.get(k) != v}
    if wrong:
        print(f"refusing: environment must have {REQUIRED_ENV}, got {wrong}", file=sys.stderr)
        return 2
    ds._configure_torch()
    ep = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    if set(ep) != EPISODE_KEYS:
        raise SystemExit("spec is not a job episode")
    needed = {ds.CHAMPION[1]} | set(ep["roster_member_sha256s"])
    snapshots = {}
    from src.evaluation.strict_promotion import scripted_agent

    scripted = {scripted_agent(n)["sha256"] for n in ("greedy_food", "random_safe")}
    for sha in sorted(needed - scripted):
        path = Path(a.ckpt_dir) / f"{sha}.pth"
        if ds.sha256_file(path) != sha:
            raise SystemExit(f"checkpoint {path} does not match its sha256")
        snapshots[sha] = str(path)
    entry = play_episode(ep, ds.agent_lookup(snapshots), load_profile(int(ep["horizon"])))
    key = episode_key(ep)
    entry["fanout"] = {
        "provider": a.provider,
        "episode_key": key,
        "repo_commit": a.commit,
        "job_id": a.job_id,
        "spec_sha256": spec_sha256(ep),
    }
    status = write_entry(Path(a.out_root), key, entry)
    print(json.dumps({"key": key, "status": status}), flush=True)
    return 3 if status == "DIVERGENT" else 0


def summarize_main(a: argparse.Namespace) -> int:
    job = load_job(Path(a.job))
    root = Path(a.root)
    entries, missing = [], []
    for ep in job["episodes"]:
        path = root / "episodes" / episode_key(ep)
        if not path.is_file():
            missing.append(episode_key(ep))
            continue
        entry = json.loads(path.read_text(encoding="utf-8"))
        if entry["spec_sha256"] != spec_sha256(ep):
            print(f"refusing: {path} was played from a different spec", file=sys.stderr)
            return 2
        entries.append(entry)
    if missing and not a.allow_missing:
        print(f"refusing: {len(missing)} episodes missing (e.g. {missing[:3]})", file=sys.stderr)
        return 2
    from src.core.game_config import GameConfig

    load_profile(HORIZON)
    summary = summarize(entries, int(GameConfig.BOOST_LENGTH_COST_FRAMES))
    summary.update(
        {
            "schema_version": SCHEMA,
            "authority": AUTHORITY,
            "job_repo_commit": job["repo_commit"],
            "missing": missing,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    out = root / ("summary.partial.json" if missing else "summary.json")
    if out.exists():
        out = out.with_name(f"{out.stem}.{int(time.time())}.json")
    write_new_json(out, summary)
    print(json.dumps(summary["headline"], indent=1))
    print(f"wrote {out}")
    return 0


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    mk = sub.add_parser("make-job")
    mk.add_argument("--out", type=Path, default=DEFAULT_JOB)
    mk.add_argument("--commit", default="HEAD")
    mk.add_argument("--worlds-per-mix", type=int, default=WORLDS_PER_MIX)
    mk.add_argument("--arms", default=",".join(ARMS))
    mk.add_argument("--mixes", default=",".join(MIXES))
    mk.add_argument("--horizon", type=int, default=HORIZON)
    mk.add_argument("--job-id", default=JOB_ID)
    mk.add_argument("--max-wall-minutes", type=float, default=240)
    mk.add_argument("--smoke", action="store_true", help="smoke domain; dirty tree allowed")
    run = sub.add_parser("run", help="one local shard (one CPU slot)")
    run.add_argument("--job", type=Path, default=DEFAULT_JOB)
    run.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    run.add_argument("--shard", type=int, required=True)
    run.add_argument("--shards", type=int, default=3)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--max-episodes", type=int, default=None, help="smoke only")
    run.add_argument("--slot-timeout", type=float, default=600.0)
    run.add_argument("--max-pause-seconds", type=float, default=3600.0)
    run.add_argument("--thermal-backoff-seconds", type=float, default=60.0)
    run.add_argument("--thermal-max-backoffs", type=int, default=5)
    one = sub.add_parser("episode", help="one episode (RunPod fan-out CLI shape)")
    one.add_argument("--spec", required=True, type=Path)
    one.add_argument("--out-root", required=True, type=Path)
    one.add_argument("--ckpt-dir", required=True, type=Path)
    one.add_argument("--provider", required=True)
    one.add_argument("--job-id", required=True)
    one.add_argument("--commit", required=True)
    sm = sub.add_parser("summarize")
    sm.add_argument("--job", type=Path, default=DEFAULT_JOB)
    sm.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    sm.add_argument("--allow-missing", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    a = parse_args(argv)
    return {
        "make-job": make_job_main,
        "run": run_main,
        "episode": episode_main,
        "summarize": summarize_main,
    }[a.command](a)


if __name__ == "__main__":
    raise SystemExit(main())
