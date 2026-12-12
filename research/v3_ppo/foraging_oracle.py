"""Foraging oracle probe for Game V3.1 (exploration lane, question Y1).

Question: is mass gathering already near-optimal for our best nets, so that further gains must come
from combat? One seat per world (slot 0) is controlled either by a full-information planner (the
*oracle*) or by a checkpoint policy (the *net*), on the same world seeds (paired), for ``ticks``
ticks, in two settings:

* ``alone``: the other ``N - 1`` seats are removed before the first tick and never respawn (the
  same removal the simulator uses for per-life retirement: no corpse, no body), so only the wall
  and the ambient food field remain.
* ``passive``: the other seats play :func:`research.game_v3.scripted.random_safe_actions`
  (the simulator's built-in safe wanderer: it avoids bodies and the wall, picks among safe turns
  at random and boosts rarely). They neither seek food nor hunt, so they eat little and kill
  rarely, but their bodies are obstacles and their rare deaths drop corpses, as in a real game
  with harmless neighbours. ``food_seeking`` would compete for food and measure contention, not
  foraging skill.

Oracle policy (``ForagingOracle``), one decision per controlled seat per tick:

1. **Candidates:** every food cell (ambient + corpse mass) in a square window of half-size
   ``window`` cells around the head (doubled up to 3 times if fewer than ``min_candidates``),
   minus cells too close to the wall to be eaten on a tangential pass and cells blacklisted after a
   timed-out chase.
2. **Travel time:** exact turn-then-straight (Dubins ``CS``) path length from the current pose with
   the length-dependent turning radius ``v / (2 sin(omega / 2))`` of the hard turn, the shorter of
   the two sides; a target inside both turning circles costs ``|d| + pi * rho``. Time is
   ``(path - pickup_radius) / v`` (food is eaten within the pickup radius), at least one tick.
3. **Two-hop pre-score:** the ``top_k`` candidates by ``value / time`` get a second hop to every
   other candidate (heading at the first target = bearing from the head); the score is the best
   ``(v_i + v_j) / (t_i + t_ij)``.
4. **Rollout choice:** every ``replan_every`` ticks, or when the target is gone, the
   ``rollout_candidates`` best pre-scored targets (plus the current one) are each played out for
   ``rollout_horizon`` ticks on a float copy of the snake (exact turn levels, speed, pickup radius,
   wall rule; static food, fixed length): chase that target, then greedily the best
   ``value / CS time``, crediting every pellet the head passes within the pickup radius. The
   target with the most food eaten wins (ties keep the current one). A target chased for more than
   ``2 * eta + 40`` ticks is blacklisted for ``blacklist_ticks``. With 12 candidates over 80 ticks
   the predicted intake matched the realized one on a 1,200-tick check (4.89 vs 4.87 per 80 ticks).
5. **Steering:** turn toward the target with the turn level closest to the bearing error (pure
   pursuit = the ``C`` of ``CS``), or go straight while the target is inside the turning circle.
6. **Safety:** among the 5 turn levels keep those with the maximum
   :func:`research.game_v3.scripted._evaluate_arc_safety_int` score (bodies and wall up to 22 ticks
   ahead), then those that keep at least one full turning circle inside the safe disc
   ``R - body_radius - wall_margin`` after the move (so the snake can always circle away from the
   wall); the closest such level to the desired one wins.
7. **Boost:** only when the boost rate ``(V - c * T / 2) / (T / 2)`` beats the normal rate
   ``V / T`` by ``boost_margin`` (``c`` = shed mass per boosted tick), the snake is longer than
   ``min_boost_length + boost_min_extra``, the target is within one turn quantum of straight ahead,
   the chosen level is fully arc-safe, and the turning circle at boost speed also stays inside.
   With unit ambient pellets this is almost never true; it matters for corpse food.

Net control mirrors ``arena_eval_long_game``: ``LearnerIndex`` over the controlled seats,
``build_obs(learner_index=..., out=...)`` with the policy's ``obs_config``, then
``act_policy_chunked`` (sampled at T=1 by default, ``--net-greedy`` for argmax).

Metric: length of the controlled seat at the last tick (0 if dead then), plus gross mass eaten,
deaths, peak and time-averaged length and a length curve. The headline is the paired
world-bootstrap ratio ``sum(net) / sum(oracle)`` with a 95% interval; the decision bar is
``net >= 95%`` of oracle ("foraging solved").

Known limit (smoke 2026-12-12): on 8 worlds x 1,500 ticks ``alone`` the oracle ate 88.6 pellets per
world and r3dqs 100.4, so this oracle is not an upper bound. Variants that did not raise it above
~88 (same 8 worlds): two-hop greedy without rollouts (76), rollout horizon 40/120/160 (87.5/80/76),
4/24 rollout candidates (85/88), replan every 2 ticks (90, 4 worlds), two-hop rollout base policy,
forced first-and-second-hop plans, depth-4/6 beam-searched target sequences evaluated by rollout
(88), held-turn macro actions (82), next-pose CS-cost steering (86), grazing steering (87-89). A
``net / oracle`` ratio above 1 therefore says the net beats this planner, not that foraging is
solved.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from research.arena_ppo.runtime import configure_determinism
from research.game_v3.config import FP_ONE, NUM_TURN_LEVELS, GameV3Config
from research.game_v3.obs import LearnerIndex, allocate_obs_batch, build_obs
from research.game_v3.scripted import (
    _SAFETY_HORIZONS_INT,
    _evaluate_arc_safety_int,
    random_safe_actions,
)
from research.game_v3.sim import GameV3Sim
from research.v3_ppo.arena_eval_common import (
    DEFAULT_EVAL_SEED,
    LoadedEvalPolicy,
    resolve_code_commit,
    validate_compatible_policies,
)
from research.v3_ppo.arena_eval_match import _make_action_generator, act_policy_chunked
from research.v3_ppo.eval import derive_world_seeds, preserve_rng_state
from research.v3_ppo.trainer import seed_everything

FORAGING_ORACLE_SCHEMA: str = "v3-foraging-oracle/v1"
SETTINGS: tuple[str, ...] = ("alone", "passive")
CONTROLLED_SLOT: int = 0
DECISION_BAR: float = 0.95
_WORLD_SEED_STREAM: int = 711
_NET_GEN_SALT: int = 0x0F0A_6E11
_NEVER_RESPAWN: int = 1 << 30
_STRAIGHT: int = 2
_FULL_ARC_SAFETY: int = len(_SAFETY_HORIZONS_INT)  # every arc-safety horizon clear


# --------------------------------------------------------------------------------------------
# World setup
# --------------------------------------------------------------------------------------------


def remove_snakes(sim: GameV3Sim, mask: torch.Tensor) -> None:
    """Remove the ``(E, N)`` ``mask`` seats from every world for good (no corpse, no respawn).

    Uses the simulator's own per-life retirement (body expired, mass to the truncation sink), then
    parks the respawn timers far beyond any run length. Call before a tick, never mid-step.
    """
    if mask.shape != (sim.E, sim.N) or mask.dtype != torch.bool:
        raise ValueError(f"mask must be bool ({sim.E}, {sim.N}), got {tuple(mask.shape)}")
    _, base_subtick = sim._guard_subticks()
    sim.truncated_pending.copy_(mask & sim.alive)
    sim._phase_retire_truncated(base_subtick + sim.max_pts + 1)
    sim.respawn_timer = torch.where(mask, _NEVER_RESPAWN, sim.respawn_timer)


def controlled_mask(sim: GameV3Sim, slot: int = CONTROLLED_SLOT) -> torch.Tensor:
    """``(E, N)`` bool mask that is true only at ``slot`` in every world."""
    m = torch.zeros((sim.E, sim.N), dtype=torch.bool, device=sim.device)
    m[:, int(slot)] = True
    return m


def make_world(
    game_cfg: GameV3Config, seeds: Sequence[int], setting: str, *, device: str = "cpu"
) -> GameV3Sim:
    """Build the worlds for ``setting`` (``alone`` removes every seat but the controlled one)."""
    if setting not in SETTINGS:
        raise ValueError(f"setting must be one of {SETTINGS}, got {setting!r}")
    sim = GameV3Sim(game_cfg, num_envs=len(seeds), device=device, seeds=list(seeds))
    if setting == "alone":
        remove_snakes(sim, ~controlled_mask(sim))
    return sim


# --------------------------------------------------------------------------------------------
# Oracle
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class OracleConfig:
    """Oracle planner knobs (see the module docstring for the policy)."""

    window: int = 80
    min_candidates: int = 8
    top_k: int = 32
    rollout_candidates: int = 12
    rollout_horizon: int = 80
    replan_every: int = 8
    wall_margin: float = 1.0
    blacklist_ticks: int = 300
    boost: bool = True
    boost_margin: float = 1.1
    boost_min_extra: int = 5

    def validate(self) -> None:
        """Raise ``ValueError`` on an unusable configuration."""
        if self.window < 4 or self.min_candidates < 1 or self.top_k < 1:
            raise ValueError("window >= 4, min_candidates >= 1 and top_k >= 1 are required")
        if self.rollout_candidates < 0 or self.rollout_horizon < 1 or self.replan_every < 1:
            raise ValueError("rollout_candidates >= 0, rollout_horizon >= 1, replan_every >= 1")
        if self.boost_margin < 1.0 or self.wall_margin < 0.0 or self.blacklist_ticks < 0:
            raise ValueError("boost_margin >= 1, wall_margin >= 0, blacklist_ticks >= 0")


def _wrap(a: Any) -> Any:
    return (np.asarray(a) + math.pi) % (2.0 * math.pi) - math.pi


def cs_path_length(
    px: Any,
    py: Any,
    heading: Any,
    tx: Any,
    ty: Any,
    rho: float,
) -> np.ndarray:
    """Shortest turn-then-straight path length from poses to targets (broadcasting).

    For each side (left = counter-clockwise, increasing heading) the turning circle centre is
    ``p + s * rho * (-sin h, cos h)``; a target outside it is reached by an arc to the tangent
    point and a straight segment. A target inside both circles costs ``|t - p| + pi * rho``.
    """
    sh, ch = np.sin(heading), np.cos(heading)
    best = np.full(np.broadcast(px, tx).shape, np.inf)
    for s in (1.0, -1.0):
        cx = px - s * rho * sh
        cy = py + s * rho * ch
        wx, wy = tx - cx, ty - cy
        d = np.hypot(wx, wy)
        ok = d >= rho
        d_ok = np.where(ok, d, rho)
        tang = np.sqrt(np.maximum(d_ok * d_ok - rho * rho, 0.0))
        phi0 = np.arctan2(py - cy, px - cx)
        phi_t = np.arctan2(wy, wx) - s * np.arccos(np.clip(rho / np.maximum(d_ok, 1e-9), -1, 1))
        arc = (s * (phi_t - phi0)) % (2.0 * math.pi)
        best = np.minimum(best, np.where(ok, rho * arc + tang, np.inf))
    direct = np.hypot(tx - px, ty - py) + math.pi * rho
    return np.where(np.isfinite(best), best, direct)


@dataclass
class _Kin:
    """Kinematics of one snake length (world units, radians)."""

    length: int
    v: float
    v_boost: float
    rho: float
    pick: float
    r_safe: float
    deltas: np.ndarray  # (5,) angle steps, hard left (+) .. hard right (-)


@dataclass
class _WorldPlan:
    target: tuple[int, int] | None = None  # (gx, gy) grid cell
    set_tick: int = 0
    last_plan: int = -(10**9)
    eta: float = 0.0
    blacklist: dict[tuple[int, int], int] = field(default_factory=dict)


class ForagingOracle:
    """Full-information rollout forager for one seat per world (numpy, per world)."""

    def __init__(self, sim: GameV3Sim, cfg: OracleConfig | None = None, *, slot: int = 0) -> None:
        self.cfg = cfg if cfg is not None else OracleConfig()
        self.cfg.validate()
        self.slot = int(slot)
        gc = sim.cfg
        self.angle_steps = int(gc.angle_steps)
        self.rad = 2.0 * math.pi / self.angle_steps
        self.half_grid = int(sim.half_grid)
        self.G = int(sim.G)
        self.arena_r = float(gc.arena_radius_fp) / FP_ONE
        self.min_boost_length = int(gc.min_boost_length)
        self.boost_cost = float(gc.boost_shed_mass) / float(gc.boost_shed_ticks)
        self.turn_deltas = sim._turn_deltas_table.cpu().numpy().astype(np.int64)  # (L+1, 5)
        self.speed = sim._speed_fp_table.cpu().numpy().astype(np.float64) / FP_ONE
        self.boost_speed = sim._boost_speed_fp_table.cpu().numpy().astype(np.float64) / FP_ONE
        self.body_r = sim._radius_fp_table.cpu().numpy().astype(np.float64) / FP_ONE
        pick_sq = sim._pickup_r_sq_fp_table.cpu().numpy().astype(np.float64)
        self.pickup_r = np.sqrt(pick_sq) / FP_ONE
        self.max_len = int(gc.max_length)
        self.plans = [_WorldPlan() for _ in range(sim.E)]
        self.tick = 0
        self.counters = {
            "decisions": 0,
            "plans": 0,
            "rollout_ticks": 0,
            "boost_ticks": 0,
            "target_switches": 0,
            "blacklisted": 0,
        }

    # -- kinematics -----------------------------------------------------------------------
    def kinematics(self, length: int) -> _Kin:
        """Speed, turning radius, pickup radius and safe radius at ``length``."""
        L = max(1, min(int(length), self.max_len))
        deltas = self.turn_deltas[L]
        omega = float(deltas[0]) * self.rad
        v = float(self.speed[L])
        return _Kin(
            length=L,
            v=v,
            v_boost=float(self.boost_speed[L]),
            rho=v / (2.0 * math.sin(omega / 2.0)),
            pick=float(self.pickup_r[L]),
            r_safe=self.arena_r - float(self.body_r[L]) - self.cfg.wall_margin,
            deltas=deltas,
        )

    @staticmethod
    def _slack(x: Any, y: Any, heading: Any, rho: float, r_safe: float) -> Any:
        """``r_safe - min_side(|c_side| + rho)``: >= 0 iff some turning circle fits inside."""
        sh, ch = np.sin(heading), np.cos(heading)
        left = np.hypot(x - rho * sh, y + rho * ch)
        right = np.hypot(x + rho * sh, y - rho * ch)
        return r_safe - (np.minimum(left, right) + rho)

    def steer(
        self,
        kin: _Kin,
        x: np.ndarray,
        y: np.ndarray,
        theta: np.ndarray,
        tx: np.ndarray,
        ty: np.ndarray,
        has_target: np.ndarray,
        allowed: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Turn levels ``(C,)`` and wanted turn (angle steps) for ``C`` poses chasing targets.

        Pure pursuit: the level closest to the bearing error, or straight while the target sits
        inside the turning circle on its side; restricted to ``allowed`` levels (``(C, 5)``) that
        keep a turning circle inside the safe disc after the move (else the allowed level with the
        most slack).
        """
        heading = theta * self.rad
        alpha = _wrap(np.arctan2(ty - y, tx - x) - heading)
        side = np.where(alpha >= 0.0, 1.0, -1.0)
        cx = x - side * kin.rho * np.sin(heading)
        cy = y + side * kin.rho * np.cos(heading)
        inside = np.hypot(tx - cx, ty - cy) < kin.rho - kin.pick
        want = np.where(has_target & ~inside, alpha / self.rad, 0.0)
        d = kin.deltas.astype(np.float64)[None, :]
        err = np.abs(d - want[:, None])
        h_new = heading[:, None] + d * self.rad
        slack = self._slack(
            x[:, None] + kin.v * np.cos(h_new),
            y[:, None] + kin.v * np.sin(h_new),
            h_new,
            kin.rho,
            kin.r_safe,
        )
        allow = np.ones_like(err, dtype=bool) if allowed is None else allowed
        ok = allow & (slack >= 0.0)
        by_err = np.argmin(np.where(ok, err, np.inf), axis=1)
        by_slack = np.argmax(np.where(allow, slack, -np.inf), axis=1)
        return np.where(ok.any(axis=1), by_err, by_slack), want

    # -- target selection -----------------------------------------------------------------
    def _candidates(
        self, amb: np.ndarray, cor: np.ndarray, e: int, gx: int, gy: int, r_reach: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        w = self.cfg.window
        plan = self.plans[e]
        while True:
            x0, x1 = max(0, gx - w), min(self.G, gx + w + 1)
            y0, y1 = max(0, gy - w), min(self.G, gy + w + 1)
            val = amb[e, y0:y1, x0:x1].astype(np.int64) + cor[e, y0:y1, x0:x1].astype(np.int64)
            ys, xs = np.nonzero(val > 0)
            cgx, cgy = xs + x0, ys + y0
            v = val[ys, xs].astype(np.float64)
            wx = (cgx - self.half_grid).astype(np.float64) + 0.5
            wy = (cgy - self.half_grid).astype(np.float64) + 0.5
            keep = np.hypot(wx, wy) <= r_reach
            if plan.blacklist:
                keep &= np.array(
                    [c not in plan.blacklist for c in zip(cgx.tolist(), cgy.tolist())],
                    dtype=bool,
                )
            if int(keep.sum()) >= self.cfg.min_candidates or w >= self.G:
                return cgx[keep], cgy[keep], wx[keep], wy[keep], v[keep]
            w *= 2

    def two_hop_scores(
        self,
        kin: _Kin,
        hx: float,
        hy: float,
        theta: int,
        wx: np.ndarray,
        wy: np.ndarray,
        v: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(score, value2, time2)`` per candidate (two-hop rate; -inf if not expanded)."""
        n = int(v.shape[0])
        heading = theta * self.rad
        t1 = np.maximum((cs_path_length(hx, hy, heading, wx, wy, kin.rho) - kin.pick) / kin.v, 1.0)
        score = np.full(n, -np.inf)
        val2 = v.copy()
        time2 = t1.copy()
        k = min(self.cfg.top_k, n)
        top = np.argsort(-(v / t1), kind="stable")[:k]
        if n == 1:
            score[top] = v[top] / t1[top]
            return score, val2, time2
        h1 = np.arctan2(wy[top] - hy, wx[top] - hx)
        t12 = np.maximum(
            (
                cs_path_length(
                    wx[top, None], wy[top, None], h1[:, None], wx[None, :], wy[None, :], kin.rho
                )
                - kin.pick
            )
            / kin.v,
            0.0,
        )
        t12[np.arange(k), top] = np.inf
        rate = (v[top, None] + v[None, :]) / (t1[top, None] + t12)
        j = np.argmax(rate, axis=1)
        score[top] = rate[np.arange(k), j]
        val2[top] = v[top] + v[j]
        time2[top] = t1[top] + t12[np.arange(k), j]
        return score, val2, time2

    def rollout(
        self,
        kin: _Kin,
        hx: float,
        hy: float,
        theta: int,
        wx: np.ndarray,
        wy: np.ndarray,
        v: np.ndarray,
        first: np.ndarray,
    ) -> np.ndarray:
        """Food value eaten in ``rollout_horizon`` ticks by chasing ``first[c]``, then greedy.

        Plays the oracle's own steering on a float copy of the snake's kinematics (fixed length,
        static food, no boost); a pellet counts when the head passes within the pickup radius,
        so food swept on the way is credited. After the first target the rollout picks the next
        target by ``value / CS time``.
        """
        c_cnt = int(first.shape[0])
        x = np.full(c_cnt, hx)
        y = np.full(c_cnt, hy)
        th = np.full(c_cnt, int(theta), dtype=np.int64)
        tgt = first.astype(np.int64).copy()
        eaten = np.zeros((c_cnt, v.shape[0]), dtype=bool)
        gained = np.zeros(c_cnt)
        rows_all = np.arange(c_cnt)
        pick2 = kin.pick * kin.pick
        mask = self.angle_steps - 1
        for _ in range(int(self.cfg.rollout_horizon)):
            need = (tgt < 0) | eaten[rows_all, np.maximum(tgt, 0)]
            if need.any():
                rows = np.nonzero(need)[0]
                path = cs_path_length(
                    x[rows, None],
                    y[rows, None],
                    th[rows, None] * self.rad,
                    wx[None, :],
                    wy[None, :],
                    kin.rho,
                )
                t = np.maximum((path - kin.pick) / kin.v, 1.0)
                r = np.where(eaten[rows], -np.inf, v[None, :] / t)
                best = np.argmax(r, axis=1)
                tgt[rows] = np.where(np.isfinite(r[np.arange(rows.size), best]), best, -1)
            has = tgt >= 0
            ti = np.maximum(tgt, 0)
            level, _ = self.steer(kin, x, y, th, wx[ti], wy[ti], has)
            th = (th + kin.deltas[level]) & mask
            x = x + kin.v * np.cos(th * self.rad)
            y = y + kin.v * np.sin(th * self.rad)
            d2 = (wx[None, :] - x[:, None]) ** 2 + (wy[None, :] - y[:, None]) ** 2
            new = (d2 <= pick2) & ~eaten
            if new.any():
                gained += (new * v[None, :]).sum(axis=1)
                eaten |= new
        self.counters["rollout_ticks"] += int(self.cfg.rollout_horizon) * c_cnt
        return gained

    # -- per-world decision ---------------------------------------------------------------
    def _choose(
        self,
        e: int,
        kin: _Kin,
        hx: float,
        hy: float,
        theta: int,
        amb: np.ndarray,
        cor: np.ndarray,
    ) -> tuple[float, float, bool, float, float]:
        """Pick this tick's target; return ``(tx, ty, has_target, value2, time2)``."""
        cfg = self.cfg
        plan = self.plans[e]
        for c in [c for c, until in plan.blacklist.items() if until <= self.tick]:
            del plan.blacklist[c]
        gx = int(math.floor(hx)) + self.half_grid
        gy = int(math.floor(hy)) + self.half_grid
        cgx, cgy, wx, wy, v = self._candidates(amb, cor, e, gx, gy, kin.r_safe + 0.8 * kin.pick)
        n = int(v.shape[0])

        cur_idx = -1
        if plan.target is not None and n:
            hit = np.nonzero((cgx == plan.target[0]) & (cgy == plan.target[1]))[0]
            cur_idx = int(hit[0]) if hit.size else -1
        if cur_idx >= 0 and self.tick - plan.set_tick > 2.0 * plan.eta + 40.0:
            assert plan.target is not None
            plan.blacklist[plan.target] = self.tick + cfg.blacklist_ticks
            self.counters["blacklisted"] += 1
            keep = np.arange(n) != cur_idx
            cgx, cgy, wx, wy, v = cgx[keep], cgy[keep], wx[keep], wy[keep], v[keep]
            n -= 1
            cur_idx = -1
        if n == 0:
            plan.target = None
            return 0.0, 0.0, math.hypot(hx, hy) > 0.25 * self.arena_r, 0.0, 0.0

        score, v2, t2 = self.two_hop_scores(kin, hx, hy, theta, wx, wy, v)
        if cur_idx >= 0 and self.tick - plan.last_plan < cfg.replan_every:
            choice = cur_idx
        elif cfg.rollout_candidates > 0 and n > 1:
            k = min(cfg.rollout_candidates, n)
            cands = np.argsort(-score, kind="stable")[:k]
            if cur_idx >= 0 and cur_idx not in cands:
                cands = np.concatenate([[cur_idx], cands[:-1]])
            gain = self.rollout(kin, hx, hy, theta, wx, wy, v, cands)
            gain = gain + np.where(cands == cur_idx, 1e-6, 0.0)  # ties keep the current target
            choice = int(cands[int(np.argmax(gain))])
            plan.last_plan = self.tick
            self.counters["plans"] += 1
        else:
            choice = int(np.argmax(score))
            plan.last_plan = self.tick
        new_t = (int(cgx[choice]), int(cgy[choice]))
        if new_t != plan.target:
            if plan.target is not None:
                self.counters["target_switches"] += 1
            plan.target = new_t
            plan.set_tick = self.tick
            plan.eta = float(t2[choice])
        return float(wx[choice]), float(wy[choice]), True, float(v2[choice]), float(t2[choice])

    def _decide(
        self,
        e: int,
        hx: float,
        hy: float,
        theta: int,
        length: int,
        amb: np.ndarray,
        cor: np.ndarray,
        safety: np.ndarray,
    ) -> int:
        cfg = self.cfg
        kin = self.kinematics(length)
        tx, ty, has, val2, time2 = self._choose(e, kin, hx, hy, theta, amb, cor)
        allowed = (safety >= int(safety.max()))[None, :]
        lv, want = self.steer(
            kin,
            np.array([hx]),
            np.array([hy]),
            np.array([int(theta)], dtype=np.int64),
            np.array([tx]),
            np.array([ty]),
            np.array([has]),
            allowed,
        )
        level = int(lv[0])
        act = level
        if (
            cfg.boost
            and self.plans[e].target is not None
            and time2 > 0.0
            and kin.length > self.min_boost_length + cfg.boost_min_extra
            and abs(float(want[0])) <= float(kin.deltas[0])
            and int(safety[level]) >= _FULL_ARC_SAFETY
        ):
            rate_n = val2 / time2
            t_b = time2 / 2.0
            rate_b = (val2 - self.boost_cost * t_b) / t_b
            if rate_b > cfg.boost_margin * rate_n:
                rho_b = kin.v_boost / (2.0 * math.sin(float(kin.deltas[0]) * self.rad / 2.0))
                h_new = (int(theta) + int(kin.deltas[level])) * self.rad
                s_b = self._slack(
                    hx + kin.v_boost * math.cos(h_new),
                    hy + kin.v_boost * math.sin(h_new),
                    h_new,
                    rho_b,
                    kin.r_safe,
                )
                if float(s_b) >= 0.0:
                    act = level + NUM_TURN_LEVELS
                    self.counters["boost_ticks"] += 1
        self.counters["decisions"] += 1
        return act

    @torch.no_grad()
    def actions(self, sim: GameV3Sim) -> torch.Tensor:
        """Return ``(E,)`` actions for the controlled seat of every world (2 where dead)."""
        s = self.slot
        safety = _evaluate_arc_safety_int(sim)[:, s, :].cpu().numpy()
        alive = sim.alive[:, s].cpu().numpy()
        head = sim.head_pos[:, s, :].cpu().numpy().astype(np.float64) / FP_ONE
        theta = sim.theta[:, s].cpu().numpy()
        length = sim.length[:, s].cpu().numpy()
        amb = sim.ambient_grid.cpu().numpy()
        cor = sim.corpse_grid.cpu().numpy()
        out = np.full((sim.E,), _STRAIGHT, dtype=np.int64)
        for e in range(sim.E):
            if not bool(alive[e]):
                self.plans[e].target = None
                continue
            out[e] = self._decide(
                e,
                float(head[e, 0]),
                float(head[e, 1]),
                int(theta[e]),
                int(length[e]),
                amb,
                cor,
                safety[e],
            )
        self.tick += 1
        return torch.from_numpy(out).to(sim.device)

    def stats(self) -> dict[str, int]:
        """Planner counters (decisions, plans, rollout ticks, boosted ticks, switches, give-ups)."""
        return dict(self.counters)


# --------------------------------------------------------------------------------------------
# Net controller
# --------------------------------------------------------------------------------------------


class NetController:
    """Drive the controlled seat with a policy exactly as ``arena_eval_long_game`` does."""

    def __init__(
        self,
        policy: LoadedEvalPolicy,
        sim: GameV3Sim,
        *,
        greedy: bool = False,
        seed: int = DEFAULT_EVAL_SEED,
        slot: int = CONTROLLED_SLOT,
    ) -> None:
        self.policy = policy
        self.greedy = bool(greedy)
        self.idx = LearnerIndex(sim, controlled_mask(sim, slot))
        self.obs = allocate_obs_batch(sim, self.idx, obs_config=policy.obs_layout.obs_config)
        dev = next(policy.model.parameters()).device
        self.gen = _make_action_generator(dev, int(seed) ^ _NET_GEN_SALT)
        policy.model.eval()

    @torch.no_grad()
    def actions(self, sim: GameV3Sim) -> torch.Tensor:
        """Return ``(E,)`` actions for the controlled seat of every world."""
        build_obs(sim, learner_index=self.idx, out=self.obs)
        return act_policy_chunked(
            self.policy,
            self.obs.raster_s1,
            self.obs.raster_s4,
            self.obs.raster_s16,
            self.obs.scalars,
            self.obs.action_mask,
            greedy=self.greedy,
            generator=self.gen,
        )

    def stats(self) -> dict[str, int]:
        """No planner counters for the net."""
        return {}


# --------------------------------------------------------------------------------------------
# Play and statistics
# --------------------------------------------------------------------------------------------


@torch.no_grad()
def play_unit(
    make_controller: Callable[[GameV3Sim], Any],
    game_cfg: GameV3Config,
    seeds: Sequence[int],
    setting: str,
    *,
    ticks: int,
    curve_every: int = 250,
    seed: int = DEFAULT_EVAL_SEED,
    device: str = "cpu",
    progress_every_sec: float = 120.0,
    label: str = "",
) -> dict[str, Any]:
    """Play ``ticks`` ticks of ``setting``, one controlled seat per world; return per-world rows."""
    if ticks < 1 or curve_every < 1:
        raise ValueError("ticks and curve_every must be >= 1")
    s = CONTROLLED_SLOT
    t0 = time.perf_counter()
    with preserve_rng_state():
        if torch.device(device).type == "cpu":
            configure_determinism(True)
        seed_everything(int(seed))
        sim = make_world(game_cfg, seeds, setting, device=device)
        ctl = make_controller(sim)
        e_cnt = sim.E
        eaten = torch.zeros(e_cnt, dtype=torch.int64)
        deaths = torch.zeros(e_cnt, dtype=torch.int64)
        boosted = torch.zeros(e_cnt, dtype=torch.int64)
        len_sum = torch.zeros(e_cnt, dtype=torch.int64)
        peak = sim.length[:, s].to(torch.int64).clone()
        curve: list[list[int]] = []
        ctl_sec = 0.0
        last = time.perf_counter()
        for t in range(int(ticks)):
            if setting == "passive":
                acts = random_safe_actions(sim)
            else:
                acts = torch.full((e_cnt, sim.N), _STRAIGHT, dtype=torch.int64, device=sim.device)
            c0 = time.perf_counter()
            acts[:, s] = ctl.actions(sim)
            ctl_sec += time.perf_counter() - c0
            info = sim.step(acts)
            eaten += info.mass_eaten[:, s].to(torch.int64).cpu()
            deaths += info.died[:, s].to(torch.int64).cpu()
            boosted += sim.boosting[:, s].to(torch.int64).cpu()
            cur = info.length[:, s].to(torch.int64).cpu()
            len_sum += cur
            peak = torch.maximum(peak, cur)
            if (t + 1) % int(curve_every) == 0 or t + 1 == int(ticks):
                curve.append([t + 1, *cur.tolist()])
            now = time.perf_counter()
            if now - last >= progress_every_sec:
                print(
                    json.dumps(
                        {
                            "foraging_progress": label,
                            "setting": setting,
                            "tick": t + 1,
                            "elapsed_sec": round(now - t0, 1),
                        }
                    ),
                    flush=True,
                )
                last = now
        final = sim.length[:, s].to(torch.int64).cpu()
    wall = time.perf_counter() - t0
    return {
        "setting": setting,
        "ticks": int(ticks),
        "num_worlds": e_cnt,
        "per_world": {
            "final_length": final.tolist(),
            "mass_eaten": eaten.tolist(),
            "deaths": deaths.tolist(),
            "boost_ticks": boosted.tolist(),
            "peak_length": peak.tolist(),
            "time_avg_length": [round(x / int(ticks), 3) for x in len_sum.tolist()],
        },
        "curve": curve,
        "controller": ctl.stats(),
        "cost": {
            "wall_seconds": round(wall, 3),
            "controller_seconds": round(ctl_sec, 3),
            "world_ticks_per_sec": round(e_cnt * int(ticks) / max(wall, 1e-9), 2),
            "ticks_per_sec": round(int(ticks) / max(wall, 1e-9), 3),
        },
    }


def paired_ratio(
    net: Sequence[float], oracle: Sequence[float], *, n_bootstrap: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """Paired world bootstrap of ``sum(net) / sum(oracle)`` (95% two-sided and one-sided lo)."""
    a = np.asarray(net, dtype=np.float64)
    b = np.asarray(oracle, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("net and oracle need equal non-empty 1-D shapes")
    point = float(a.sum() / b.sum()) if b.sum() > 0 else float("nan")
    rng = np.random.Generator(np.random.PCG64(int(seed) & 0xFFFF_FFFF_FFFF_FFFF))
    idx = rng.integers(0, a.size, size=(int(n_bootstrap), a.size))
    den = b[idx].sum(axis=1)
    bs = np.where(den > 0, a[idx].sum(axis=1) / np.maximum(den, 1e-12), np.nan)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    lo1 = float(np.nanpercentile(bs, 5.0))
    per = np.where(b > 0, a / np.maximum(b, 1e-12), np.nan)
    if not math.isfinite(point):
        verdict = "undefined"
    elif lo1 > 1.0:
        verdict = "net_beats_oracle"  # the oracle is no upper bound here: no foraging verdict
    elif lo1 >= DECISION_BAR:
        verdict = "meets_bar"  # one-sided 95% lower bound clears the bar
    elif hi < DECISION_BAR:
        verdict = "below_bar"  # whole interval below the bar
    else:
        verdict = "inconclusive"
    return {
        "ratio": round(point, 4),
        "ratio_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "ratio_one_sided_lo95": round(lo1, 4),
        "per_world_ratio": [round(float(x), 4) for x in per],
        "worlds_net_ge_oracle": int(np.sum(a >= b)),
        "num_worlds": int(a.size),
        "bar": DECISION_BAR,
        "verdict": verdict,
    }


def compare(
    oracle_unit: Mapping[str, Any], net_unit: Mapping[str, Any], *, n_bootstrap: int, seed: int
) -> dict[str, Any]:
    """Net vs oracle on final length (headline) and gross mass eaten (secondary)."""
    if oracle_unit["per_world"].keys() != net_unit["per_world"].keys():
        raise ValueError("units have different metrics")
    for k in ("setting", "ticks", "num_worlds", "world_seeds"):
        if oracle_unit.get(k) != net_unit.get(k):
            raise ValueError(f"oracle and net units differ in {k}")
    o, n = oracle_unit["per_world"], net_unit["per_world"]
    return {
        "final_length": paired_ratio(
            n["final_length"], o["final_length"], n_bootstrap=n_bootstrap, seed=seed
        ),
        "mass_eaten": paired_ratio(
            n["mass_eaten"], o["mass_eaten"], n_bootstrap=n_bootstrap, seed=seed ^ 0x55
        ),
        "mean_final_length": {
            "oracle": round(float(np.mean(o["final_length"])), 2),
            "net": round(float(np.mean(n["final_length"])), 2),
        },
        "deaths": {"oracle": int(np.sum(o["deaths"])), "net": int(np.sum(n["deaths"]))},
    }


def format_markdown(result: Mapping[str, Any]) -> str:
    """Short Markdown summary of a full result."""
    lines = [
        "# Game V3.1 foraging oracle (Y1)",
        "",
        f"- **Commit:** `{result['code_commit']}` | **Seed:** `{result['seed']}` | "
        f"**Worlds:** `{result['num_worlds']}` | **Ticks:** `{result['ticks']}` | "
        f"**Net actions:** `{'greedy' if result['net_greedy'] else 'sampled T=1'}`",
        "",
        "| setting | net | oracle mean L | net mean L | L ratio | 95% CI | lo95 | eaten ratio "
        "| verdict | deaths o/n |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for setting, by_net in result["comparisons"].items():
        for label, c in by_net.items():
            fl, me = c["final_length"], c["mass_eaten"]
            lines.append(
                f"| {setting} | {label} | {c['mean_final_length']['oracle']} | "
                f"{c['mean_final_length']['net']} | {fl['ratio']:.3f} | "
                f"[{fl['ratio_ci95'][0]:.3f}, {fl['ratio_ci95'][1]:.3f}] | "
                f"{fl['ratio_one_sided_lo95']:.3f} | {me['ratio']:.3f} | {fl['verdict']} | "
                f"{c['deaths']['oracle']}/{c['deaths']['net']} |"
            )
    lines += ["", "| unit | world-ticks/s | wall s |", "|---|---|---|"]
    for key, u in result["units"].items():
        lines.append(
            f"| {key} | {u['cost']['world_ticks_per_sec']} | {u['cost']['wall_seconds']} |"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


def _write_create_only(path: Path, doc: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists (create-only)")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    tmp.rename(path)


def _parse_nets(specs: Sequence[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"--net must be label=path, got {spec!r}")
        label, path = spec.split("=", 1)
        if not label or any(label == x for x, _ in out):
            raise ValueError(f"--net labels must be unique and non-empty, got {label!r}")
        out.append((label, path))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: play every (setting, controller) unit (resumable: finished units are reused)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--net", action="append", default=[], help="label=checkpoint (repeatable)")
    ap.add_argument("--settings", default="alone,passive")
    ap.add_argument("--num-worlds", type=int, default=16)
    ap.add_argument("--ticks", type=int, default=9000)
    ap.add_argument("--curve-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=DEFAULT_EVAL_SEED)
    ap.add_argument("--net-greedy", action="store_true", help="argmax actions (default T=1)")
    ap.add_argument("--no-oracle-boost", action="store_true")
    ap.add_argument("--oracle-window", type=int, default=OracleConfig.window)
    ap.add_argument("--oracle-top-k", type=int, default=OracleConfig.top_k)
    ap.add_argument("--bootstrap-samples", type=int, default=2000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--units-dir", required=True, help="per-unit JSONs (reused on rerun)")
    ap.add_argument("--out", required=True, help="final JSON (create-only); .md written beside")
    a = ap.parse_args(argv)
    out_path = Path(a.out)
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists (create-only)")
    settings = [x for x in a.settings.split(",") if x]
    for st in settings:
        if st not in SETTINGS:
            ap.error(f"unknown setting {st!r}")
    nets = _parse_nets(a.net)
    if not nets:
        ap.error("at least one --net label=path is required")

    from research.v3_ppo.arena_eval_policies import load_eval_policy

    policies = {lbl: load_eval_policy(p, device=a.device, label=lbl) for lbl, p in nets}
    game_cfg = validate_compatible_policies(list(policies.values()))
    seeds = derive_world_seeds(int(a.seed), int(a.num_worlds), stream_id=_WORLD_SEED_STREAM)
    o_cfg = OracleConfig(window=a.oracle_window, top_k=a.oracle_top_k, boost=not a.no_oracle_boost)
    o_cfg.validate()
    units_dir = Path(a.units_dir)
    design = {
        "seed": int(a.seed),
        "num_worlds": int(a.num_worlds),
        "ticks": int(a.ticks),
        "curve_every": int(a.curve_every),
        "world_seeds": seeds,
        "game_config": game_cfg.to_dict(),
        "net_greedy": bool(a.net_greedy),
        "oracle_config": asdict(o_cfg),
    }

    units: dict[str, dict[str, Any]] = {}
    for st in settings:
        jobs: list[tuple[str, Callable[[GameV3Sim], Any], dict[str, Any]]] = [
            ("oracle", lambda sim: ForagingOracle(sim, o_cfg), {})
        ]
        for lbl, _ in nets:
            pol = policies[lbl]
            jobs.append(
                (
                    lbl,
                    lambda sim, pol=pol: NetController(
                        pol, sim, greedy=a.net_greedy, seed=int(a.seed)
                    ),
                    {"checkpoint_sha256": pol.source_checkpoint_sha256},
                )
            )
        for label, factory, extra in jobs:
            key = f"{st}__{label}"
            path = units_dir / f"{key}.json"
            if path.exists():
                unit = json.loads(path.read_text())
                for k, v in design.items():
                    if k != "oracle_config" and unit["design"].get(k) != v:
                        raise ValueError(f"{path} was made with a different {k}; use a new dir")
                print(json.dumps({"reuse_unit": key}), flush=True)
            else:
                unit = play_unit(
                    factory,
                    game_cfg,
                    seeds,
                    st,
                    ticks=a.ticks,
                    curve_every=a.curve_every,
                    seed=int(a.seed),
                    device=a.device,
                    label=label,
                )
                unit.update({"label": label, "world_seeds": seeds, "design": design, **extra})
                _write_create_only(path, unit)
                print(json.dumps({"unit_done": key, **unit["cost"]}), flush=True)
            units[key] = unit

    comparisons: dict[str, dict[str, Any]] = {}
    for st in settings:
        o_unit = units[f"{st}__oracle"]
        comparisons[st] = {
            lbl: compare(
                o_unit, units[f"{st}__{lbl}"], n_bootstrap=a.bootstrap_samples, seed=int(a.seed)
            )
            for lbl, _ in nets
        }
    result = {
        "schema": FORAGING_ORACLE_SCHEMA,
        "code_commit": resolve_code_commit(),
        **design,
        "nets": {lbl: p for lbl, p in nets},
        "comparisons": comparisons,
        "units": units,
    }
    _write_create_only(out_path, result)
    md = format_markdown(result)
    out_path.with_suffix(".md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
