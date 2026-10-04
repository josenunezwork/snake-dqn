"""Simulation engine of the oracle-rescue probe: override hook, replay and joint fork.

One world (E = 1) of the released Watch configuration (champion + v8(8), SIMD,
``vector61_forward="rowwise"``) is played two ways:

* :func:`replay` calls ``run_simd_eval`` from frame 0. It is the reference path.
* :func:`fork` deep-copies a snapshot of the joint world (``BatchSim`` with its per-env RNGs,
  the shared ``Vector61Runtime``, the hero policy with its live v8 hook, every opponent
  policy; torch networks shared through the memo) and re-runs exactly the per-frame body of
  ``run_simd_eval``'s profiled loop (:func:`drive`).

Both paths go through two class/module-level wrappers installed by :func:`hooks_installed`:

* ``Vector61SimdPolicy._apply_veto`` (the census capture point): the original runs first;
  for a sim carrying a :class:`RunContext` the hero's decision is logged (v8 reason from the
  live hook's counter deltas, base/final/applied action) and, at a requested decision frame
  only, the hero's action is replaced by the forced one (masked-legal or the run aborts).
* ``eval_engine._dispatch_actions``: attaches a pending :class:`RunContext` to the sim that
  ``run_simd_eval`` builds, and captures the joint world for snapshots.

Indexing: the hero's decision at decision frame ``f`` (``BatchSim.frame``) happens in loop
iteration ``t = f - 1``; :meth:`RunContext.after_frame` records iteration ``t``'s post-step
facts. A snapshot "for decision frame ``b``" is taken at the end of iteration ``b - 2``.
"""

from __future__ import annotations

import copy
import hashlib
import random
import time
import types
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

VARIANT = "v8"
LAMBDA = 8.0
VECTOR61_FORWARD = "rowwise"

CONTINUE = False
STOP = True


class StopRun(Exception):
    """Raised by the frame observer to end a ``run_simd_eval`` replay early."""


class FidelityError(RuntimeError):
    """A forced action or an engine invariant failed (the run must not continue)."""


@dataclass(frozen=True)
class WorldSpec:
    """Everything ``run_simd_eval`` needs to rebuild one census world alone (E = 1)."""

    mix: str
    seed: int
    hero: Tuple[str, str]
    roster: Tuple[Tuple[str, str], ...]
    profile: Any
    horizon: int
    identity: Optional[Mapping[str, Any]] = None


# ---------------------------------------------------------------------------
# Digests
# ---------------------------------------------------------------------------
_FRAME_FIELDS = ("frame", "alive", "length", "direction", "boost_frames", "seg_count")


def frame_digest(sim: Any) -> str:
    """Per-frame world digest: frame, alive, lengths, heads, directions, boost, food (env 0)."""
    h = hashlib.blake2b(digest_size=16)
    for name in _FRAME_FIELDS:
        h.update(np.ascontiguousarray(getattr(sim, name)).tobytes())
    h.update(np.ascontiguousarray(sim.heads()).tobytes())
    food = np.asarray(sim.food_cells[0], dtype=np.int64).reshape(-1, 2)
    h.update(food.tobytes())
    return h.hexdigest()


def _canon(value: Any, depth: int = 0) -> Any:
    """A deterministic, hashable description of ``value`` (wall-clock fields dropped)."""
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            return ("ndarray-object", value.shape, repr(value.tolist()))
        data = np.ascontiguousarray(value)
        return ("ndarray", data.dtype.str, data.shape, hashlib.sha1(data.tobytes()).hexdigest())
    if isinstance(value, random.Random):
        return ("random", repr(value.getstate()))
    if isinstance(value, np.random.Generator):
        return ("generator", repr(value.bit_generator.state))
    if isinstance(value, (set, frozenset)):
        return ("set", tuple(sorted(repr(_canon(v, depth + 1)) for v in value)))
    if isinstance(value, Mapping):
        return (
            "map",
            tuple(
                (repr(k), _canon(v, depth + 1))
                for k, v in sorted(value.items(), key=lambda kv: repr(kv[0]))
                if "seconds" not in str(k)
            ),
        )
    if isinstance(value, (list, tuple)):
        return ("seq", tuple(_canon(v, depth + 1) for v in value))
    if isinstance(value, (bool, int, float, str, type(None), np.generic)):
        return ("scalar", repr(value))
    if depth < 6 and hasattr(value, "__dict__") and not isinstance(value, types.ModuleType):
        return (type(value).__name__, _canon(vars(value), depth + 1))
    return ("repr", type(value).__name__)


def state_digest(world: Tuple[Any, Any, Sequence[Any], Sequence[Sequence[Any]]]) -> str:
    """Full joint-state digest: every BatchSim attribute (RNGs, food), runtime carry and
    memory, and the hero's v8 hook record + diagnostics (wall-clock fields excluded)."""
    sim, runtime, hero_ps, _opp_ps = world
    sim_state = {k: v for k, v in vars(sim).items() if k not in ("_oracle_ctx", "cfg")}
    run_state = {
        k: v
        for k, v in vars(runtime).items()
        if k not in ("featurizer", "free_space_featurizer", "trace", "_params")
    }
    hooks = []
    for policy in hero_ps:
        for env, hook in sorted(getattr(policy, "live_vetoes", {}).items()):
            hooks.append((env, hook.record(), hook.diagnostics_record()))
    blob = repr((_canon(sim_state), _canon(run_state), _canon(hooks)))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Run context
# ---------------------------------------------------------------------------
class RunContext:
    """Per-run state attached to one BatchSim as ``sim._oracle_ctx``.

    Args:
        t_start: First loop iteration this run records (0 for a replay, ``b - 1`` for a fork
            starting at decision frame ``b``).
        stop_t: Last loop iteration to play (inclusive) unless the hero dies first.
        overrides: ``{decision_frame: forced_action}`` for the hero.
        snapshot_frames: Decision frames ``b`` to snapshot for (taken at the end of ``b - 2``).
        feature_frames: Decision frames whose full decision record (and features) to keep.
        feature_fn: ``fn(policy, sim, env, slot, q_row, mask_row) -> dict`` for those frames.
        digest: Record a per-frame world digest.
        monitor: Optional ``SafetyMonitor`` (paused inside the frame loop while unsafe).
        cpu_cap: Process-CPU seconds after which the run stops (``stop_reason="cpu_cap"``).
    """

    def __init__(
        self,
        *,
        t_start: int,
        stop_t: int,
        overrides: Optional[Mapping[int, int]] = None,
        snapshot_frames: Sequence[int] = (),
        feature_frames: Sequence[int] = (),
        feature_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        digest: bool = False,
        monitor: Any = None,
        cpu_cap: Optional[float] = None,
    ) -> None:
        self.t_start, self.stop_t = int(t_start), int(stop_t)
        self.overrides = {int(k): int(v) for k, v in (overrides or {}).items()}
        self.snapshot_frames = set(int(f) for f in snapshot_frames)
        self.feature_frames = set(int(f) for f in feature_frames)
        self.feature_fn = feature_fn
        self.digest = bool(digest)
        self.monitor = monitor
        self.cpu_cap = None if cpu_cap is None else float(cpu_cap)
        self.sim: Any = None
        self.world: Optional[Tuple[Any, Any, Any, Any]] = None
        self.next_t = int(t_start)
        self.alive: List[bool] = []
        self.mass: List[int] = []
        self.head: List[Tuple[int, int]] = []
        self.digests: List[str] = []
        self.decisions: Dict[str, List[int]] = {
            k: [] for k in ("frame", "reason", "base", "final", "applied")
        }
        self.points: Dict[int, Dict[str, Any]] = {}
        self.snapshots: Dict[int, Any] = {}
        self.forced_applied: Dict[int, int] = {}
        self.death_t: Optional[int] = None
        self.death_cause: Optional[int] = None
        self.stop_reason: Optional[str] = None
        self.final_state_digest: Optional[str] = None
        self.cpu0 = time.process_time()
        self.wall0 = time.perf_counter()

    # -- decisions ------------------------------------------------------------
    def on_decision(self, frame: int, reason: int, base: int, final: int, applied: int) -> None:
        d = self.decisions
        d["frame"].append(int(frame))
        d["reason"].append(int(reason))
        d["base"].append(int(base))
        d["final"].append(int(final))
        d["applied"].append(int(applied))

    # -- frames ---------------------------------------------------------------
    def after_frame(self, sim: Any, t: int) -> bool:
        """Record iteration ``t``; snapshot; safety pause; return ``STOP`` or ``CONTINUE``."""
        if int(t) != self.next_t:
            raise FidelityError(f"frame order broken: got {t}, expected {self.next_t}")
        self.next_t += 1
        alive = bool(sim.alive[0, 0])
        self.alive.append(alive)
        self.mass.append(int(sim.length[0, 0]))
        head = sim.bodies[0, 0, int(sim.head_ptr[0, 0])]
        self.head.append((int(head[0]), int(head[1])))
        if self.digest:
            self.digests.append(frame_digest(sim))
        if not alive and self.death_t is None:
            self.death_t = int(t)
            self.death_cause = int(sim.get_death_cause()[0, 0])
        if alive and (int(t) + 2) in self.snapshot_frames:
            if self.world is None:
                raise FidelityError("no captured world to snapshot")
            self.snapshots[int(t) + 2] = snapshot_world(self.world)
        if self.monitor is not None:
            self.monitor.wait_if_unsafe()
        if not alive:
            self.stop_reason = "death"
            return STOP
        if int(t) >= self.stop_t:
            self.stop_reason = "window"
            return STOP
        if self.cpu_cap is not None and time.process_time() - self.cpu0 > self.cpu_cap:
            self.stop_reason = "cpu_cap"
            return STOP
        return CONTINUE

    @property
    def t_stop(self) -> int:
        return self.next_t - 1

    def cpu_seconds(self) -> float:
        return time.process_time() - self.cpu0

    def trajectory(self) -> Dict[str, np.ndarray]:
        return {
            "alive": np.asarray(self.alive, dtype=bool),
            "mass": np.asarray(self.mass, dtype=np.int64),
            "head": np.asarray(self.head, dtype=np.int64).reshape(-1, 2),
        }


# ---------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------
_PENDING: List[RunContext] = []
_INSTALLED: List[bool] = []


def _decision_hook(original: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
    from research.death_census_v8_20261003 import census

    def apply(self, sim, slots, masked_q, mask, actions):  # type: ignore[no-untyped-def]
        ctx = getattr(sim, "_oracle_ctx", None)
        if ctx is None or not self.veto_slots:
            return original(self, sim, slots, masked_q, mask, actions)
        if self.veto_variant != VARIANT:
            raise FidelityError(f"expected the {VARIANT} hero veto, got {self.veto_variant}")
        slots_arr = np.asarray(slots, dtype=np.int64).reshape(-1, 2)
        pick = np.flatnonzero(np.isin(slots_arr[:, 1], list(self.veto_slots)))
        envs = [int(slots_arr[i, 0]) for i in pick]
        befores = {e: census.hook_snapshot(self.live_vetoes.get(e)) for e in envs}
        out = original(self, sim, slots, masked_q, mask, actions)
        if not len(pick):
            return out
        afters = {e: census.hook_snapshot(self.live_vetoes.get(e)) for e in envs}
        q_rows = masked_q.cpu().numpy()[pick]
        mask_rows = np.asarray(mask)[pick]
        last = self.last_veto
        for i, row_index in enumerate(pick):
            env, slot = int(slots_arr[row_index, 0]), int(slots_arr[row_index, 1])
            if env != 0 or slot != 0:
                raise FidelityError("the probe runs one world with the hero in slot 0")
            frame = int(sim.frame[env])
            info = census.reason_from_deltas(befores[env], afters[env])
            base, final = int(last["base"][i]), int(last["final"][i])
            applied = final
            forced = ctx.overrides.get(frame)
            if forced is not None:
                if not bool(mask_rows[i][forced]):
                    raise FidelityError(f"forced action {forced} is not masked-legal at {frame}")
                applied = int(forced)
                out[row_index] = applied
                ctx.forced_applied[frame] = applied
            ctx.on_decision(frame, int(info["reason"]), base, final, applied)
            if frame in ctx.feature_frames:
                record = {
                    "frame": frame,
                    "reason": int(info["reason"]),
                    "reason_name": census.REASONS[int(info["reason"])],
                    "head_risky": bool(info["head_risky"]),
                    "base": base,
                    "final": final,
                    "q": [float(v) for v in q_rows[i].tolist()],
                    "mask": [bool(v) for v in mask_rows[i].tolist()],
                    "v2_counts": [int(v) for v in np.asarray(last["counts"][i]).tolist()],
                    "need": int(last["need"][i]),
                    "length": int(sim.length[env, slot]),
                    "boost_frames": int(sim.boost_frames[env, slot]),
                }
                if ctx.feature_fn is not None:
                    record["features"] = ctx.feature_fn(
                        self, sim, env, slot, q_rows[i], mask_rows[i], record
                    )
                ctx.points[frame] = record
        return out

    return apply


def _dispatch_hook(original: Callable[..., None]) -> Callable[..., None]:
    def dispatch(sim, masks, actions, hero_policies, opp_policies):  # type: ignore[no-untyped-def]
        if _PENDING and getattr(sim, "_oracle_ctx", None) is None:
            ctx = _PENDING.pop()
            sim._oracle_ctx = ctx
            ctx.sim = sim
            ctx.world = (sim, hero_policies[0].runtime, hero_policies, opp_policies)
        return original(sim, masks, actions, hero_policies, opp_policies)

    return dispatch


@contextmanager
def hooks_installed() -> Iterator[None]:
    """Install both wrappers for the duration of the block (not re-entrant)."""
    from src.simd_env import eval_engine
    from src.simd_env.vector61_policy import Vector61SimdPolicy

    if _INSTALLED:
        raise RuntimeError("oracle hooks are already installed")
    original_apply = Vector61SimdPolicy.__dict__["_apply_veto"]
    original_dispatch = eval_engine._dispatch_actions
    Vector61SimdPolicy._apply_veto = _decision_hook(original_apply)
    eval_engine._dispatch_actions = _dispatch_hook(original_dispatch)
    _INSTALLED.append(True)
    try:
        yield
    finally:
        Vector61SimdPolicy._apply_veto = original_apply
        eval_engine._dispatch_actions = original_dispatch
        _INSTALLED.clear()
        _PENDING.clear()


# ---------------------------------------------------------------------------
# Snapshots and forks
# ---------------------------------------------------------------------------
def _shared_memo(world: Tuple[Any, Any, Any, Any]) -> Dict[int, Any]:
    """Objects the forks share instead of copying: torch networks, modules, the context."""
    import torch

    sim, _runtime, hero_ps, opp_ps = world
    memo: Dict[int, Any] = {id(torch): torch}
    policies = list(hero_ps) + [p for row in opp_ps for p in row]
    for policy in policies:
        for value in vars(policy).values():
            if isinstance(value, (types.ModuleType, torch.nn.Module)):
                memo[id(value)] = value
    ctx = getattr(sim, "_oracle_ctx", None)
    if ctx is not None:
        memo[id(ctx)] = None
    return memo


@dataclass
class Snapshot:
    """A pristine deep copy of the joint world plus the memo that shares its networks."""

    world: Tuple[Any, Any, Any, Any]
    memo: Dict[int, Any]


def snapshot_world(world: Tuple[Any, Any, Any, Any]) -> Snapshot:
    memo = _shared_memo(world)
    shared = dict(memo)
    copied = copy.deepcopy(world, shared)
    keep = {k: v for k, v in memo.items() if v is not None}
    return Snapshot(world=copied, memo=keep)


def clone(snapshot: Snapshot) -> Tuple[Any, Any, Any, Any]:
    """A fresh, independent copy of a snapshot's world (the snapshot stays pristine)."""
    return copy.deepcopy(snapshot.world, dict(snapshot.memo))


def drive(world: Tuple[Any, Any, Any, Any], t_start: int, ctx: RunContext) -> RunContext:
    """Play iterations ``t_start, t_start + 1, ...`` with ``run_simd_eval``'s profiled body."""
    from src.simd_env import eval_engine

    sim, runtime, hero_ps, opp_ps = world
    E, S = int(sim.E), int(sim.S)
    t = int(t_start)
    while True:
        actions = np.ones((E, S), dtype=np.int64)

        def choose(prepared: Any, actions: np.ndarray = actions) -> np.ndarray:
            masks = prepared.get_resolved_action_mask()
            runtime.prepare(prepared)
            eval_engine._dispatch_actions(prepared, masks, actions, hero_ps, opp_ps)
            return actions

        sim.step_with_policy(choose)
        runtime.observe_step(sim)
        if np.any(sim.get_lengths() >= sim.cap):
            raise FidelityError(f"world exceeded its body storage capacity {sim.cap} at {t}")
        if ctx.after_frame(sim, t) is STOP:
            return ctx
        t += 1


def fork(snapshot: Snapshot, decision_frame: int, ctx: RunContext) -> RunContext:
    """Play a deep copy of ``snapshot`` from decision frame ``decision_frame``."""
    if ctx.t_start != int(decision_frame) - 1:
        raise ValueError("a fork for decision frame b starts at iteration b - 1")
    world = clone(snapshot)
    sim = world[0]
    sim._oracle_ctx = ctx
    ctx.sim, ctx.world = sim, world
    drive(world, ctx.t_start, ctx)
    ctx.final_state_digest = state_digest(world)
    return ctx


def replay(world: WorldSpec, ctx: RunContext) -> RunContext:
    """``run_simd_eval`` from frame 0 (E = 1) with ``ctx`` attached; stops via the observer."""
    from src.simd_env.eval_engine import run_simd_eval

    if not _INSTALLED:
        raise RuntimeError("replay needs hooks_installed()")
    if ctx.t_start != 0:
        raise ValueError("a replay records from iteration 0")

    def observer(payload: Mapping[str, Any]) -> None:
        if ctx.sim is None:
            raise FidelityError("the replay context was never attached")
        if ctx.after_frame(ctx.sim, int(payload["frame"])) is STOP:
            raise StopRun()

    _PENDING.clear()
    _PENDING.append(ctx)
    seed = int(world.seed)
    try:
        run_simd_eval(
            world.hero,
            list(world.roster),
            int(world.horizon),
            [seed],
            profile=world.profile,
            opponent_specs_by_world={seed: list(world.roster)},
            world_identities=None if world.identity is None else {seed: dict(world.identity)},
            mix_id=world.mix,
            frame_observer=observer,
            vector61=True,
            hero_safety_veto=VARIANT,
            vector61_forward=VECTOR61_FORWARD,
            hero_safety_veto_lambda=LAMBDA,
        )
    except StopRun:
        pass
    finally:
        _PENDING.clear()
    if ctx.stop_reason is None:
        ctx.stop_reason = "horizon"
    if ctx.world is not None:
        ctx.final_state_digest = state_digest(ctx.world)
    return ctx
