"""Read-only capture seams for LH-1 episodes (no episode is played here).

* :class:`LH1Recorder` -- the ``run_simd_eval`` ``frame_observer`` for one env. It keeps:

  - the hero trajectory every ``stride`` frames in the ``runpod-fanout-trajectory/v2``
    shape (field for field the semantics of ``TrajectoryRecorder`` in
    ``research/runpod_fanout/episode.py`` on the ``rp-bank-long`` branch, which produced
    the v8 long-horizon bank);
  - the exact hazard table (:mod:`research.longh_screen.hazard`) for C3: one frame of
    exposure per frame the hero starts alive, in the band of its mass at risk and the
    window of the frame, and the death in the same cell;
  - an observer-level prefix snapshot after frame ``prefix_frames`` (cumulative counters,
    mass sum, death), extended by an ``on_prefix`` callback (the hero's veto counters and a
    clock reading at that frame).

* :func:`prefix_tee` -- patches a module's ``EvaluationMetricsAccumulator`` (the SIMD
  engine's or the live ``tournament_eval``'s) so every accumulator also feeds an inner
  accumulator with ``scored_horizon = prefix_frames`` for its first ``prefix_frames`` frames.
  The inner ``result()`` is exactly the metric block an H``prefix_frames`` run of the same
  world computes, so an H10000 episode yields its H5000 record (the nested-horizon design).

* :func:`vector61_policy_registry` -- records every ``Vector61SimdPolicy`` that
  ``run_simd_eval`` builds (subclassing whatever class is installed, so it composes with the
  growth-ceiling capture) so the prefix callback can read the hero's live veto hook.

Nothing here changes a decision: the observer receives detached copies, the tee only adds an
inner accumulator, and the registry subclass only appends ``self`` to a list.
"""

from __future__ import annotations

import copy
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional

from research.longh_screen import hazard

TRAJECTORY_SCHEMA = "runpod-fanout-trajectory/v2"
SERIES_KEYS = ("mass", "segments", "food", "boost", "kills", "mass_lost", "mass_sum")
CUMULATIVE_KEYS = ("food", "boost", "kills", "mass_lost", "mass_sum", "unexplained_gain")


class LH1Recorder:
    """``frame_observer`` for a one-env ``run_simd_eval`` (trajectory, hazard, prefix)."""

    def __init__(
        self,
        stride: int,
        horizon: int,
        prefix_frames: int,
        *,
        on_prefix: Optional[Callable[[], Mapping[str, Any]]] = None,
        monitor: Any = None,
        monitor_every: int = 50,
    ) -> None:
        if stride < 1 or horizon < 1 or monitor_every < 1:
            raise ValueError("stride, horizon and monitor_every must be >= 1")
        if not 1 <= prefix_frames <= horizon:
            raise ValueError("prefix_frames must be in 1..horizon")
        self.stride, self.horizon, self.prefix_frames = (
            int(stride),
            int(horizon),
            int(prefix_frames),
        )
        self.on_prefix = on_prefix
        self.monitor = monitor
        self.monitor_every = int(monitor_every)
        self.frames_observed = 0
        self.table = hazard.empty_table()
        self.frames: List[int] = []
        self.series: Dict[str, List[int]] = {k: [] for k in SERIES_KEYS}
        self.cum: Dict[str, int] = {k: 0 for k in CUMULATIVE_KEYS}
        self.last_mass: Optional[int] = None
        self.initial_mass: Optional[int] = None
        self.max_frames_since_food = 0
        self.death_frame: Optional[int] = None
        self.death_mass: Optional[int] = None
        self.pre_post_mass_mismatch = 0
        self.prefix: Optional[Dict[str, Any]] = None

    def __call__(self, payload: Mapping[str, Any]) -> None:
        frame = int(payload["frame"]) + 1
        if frame != self.frames_observed + 1 or frame > self.horizon:
            raise RuntimeError(f"observer frame {frame} out of order (seen {self.frames_observed})")
        pre, post = payload["pre"], payload["post"]
        if len(post["alive"]) != 1 or len(pre["alive"]) != 1:
            raise ValueError("LH1Recorder expects exactly one env")
        self.frames_observed = frame
        self._observe(frame, pre, post)
        if frame == self.prefix_frames:
            self.prefix = self._prefix_snapshot()
        if self.monitor is not None and frame % self.monitor_every == 0:
            self.monitor.wait_if_unsafe()

    def _observe(self, frame: int, pre: Mapping[str, Any], post: Mapping[str, Any]) -> None:
        if self.death_frame is not None or not bool(pre["alive"][0]):
            return
        mass_pre = int(pre["logical_mass"][0])
        if self.last_mass is None:
            self.last_mass = self.initial_mass = mass_pre
        elif mass_pre != self.last_mass:
            self.pre_post_mass_mismatch += 1  # expected 0; the analysis refuses otherwise
        band = hazard.band_of(mass_pre)
        window = hazard.window_of(frame, self.prefix_frames)
        self.table["exposure"][band][window] += 1
        valid = bool(post["transition_valid"][0])
        food = int(post["food_ate"][0]) if valid else 0
        if valid:
            self.cum["food"] += food
            self.cum["boost"] += int(bool(post["boosted"][0]))
            self.cum["kills"] += int(post["kills"][0])
        if not bool(post["alive"][0]):
            self.death_frame = frame
            self.death_mass = int(self.last_mass)
            self.table["deaths"][band][window] += 1
            return
        mass = int(post["logical_mass"][0])
        burn = food - (mass - self.last_mass)
        if burn >= 0:
            self.cum["mass_lost"] += burn
        else:
            self.cum["unexplained_gain"] += 1
        self.cum["mass_sum"] += mass
        self.last_mass = mass
        self.max_frames_since_food = max(
            self.max_frames_since_food, int(post["frames_since_food"][0])
        )
        if frame % self.stride == 0:
            self.frames.append(frame)
            self.series["mass"].append(mass)
            self.series["segments"].append(int(post["segment_count"][0]))
            for key in ("food", "boost", "kills", "mass_lost", "mass_sum"):
                self.series[key].append(int(self.cum[key]))

    def _prefix_snapshot(self) -> Dict[str, Any]:
        alive = self.death_frame is None
        out: Dict[str, Any] = {
            "frame": self.prefix_frames,
            "alive": alive,
            "mass": int(self.last_mass or 0) if alive else 0,
            **{key: int(value) for key, value in self.cum.items()},
            "death_frame": self.death_frame,
            "death_mass": self.death_mass,
            "hazard": copy.deepcopy(self.table),
        }
        if self.on_prefix is not None:
            out["hooks"] = dict(self.on_prefix())
        return out

    def result(self) -> Dict[str, Any]:
        trajectory = {
            "schema": TRAJECTORY_SCHEMA,
            "stride": self.stride,
            "horizon": self.horizon,
            "frames": list(self.frames),
            **{k: list(v) for k, v in self.series.items()},
            "initial_mass": self.initial_mass,
            "final": dict(self.cum),
            "final_mass": self.last_mass if self.death_frame is None else 0,
            "max_frames_since_food": self.max_frames_since_food,
            "death_frame": self.death_frame,
            "death_mass": self.death_mass,
        }
        return {
            "trajectory": trajectory,
            "hazard": copy.deepcopy(self.table),
            "hazard_split": self.prefix_frames,
            "prefix_observer": copy.deepcopy(self.prefix),
            "frames_observed": self.frames_observed,
            "pre_post_mass_mismatch": self.pre_post_mass_mismatch,
        }


@contextmanager
def prefix_tee(
    module: Any,
    prefix_frames: int,
    clock: Callable[[], float] = time.perf_counter,
    on_frame: Optional[Callable[[int], None]] = None,
) -> Iterator[List[Any]]:
    """Patch ``module.EvaluationMetricsAccumulator`` with a prefix-teeing subclass.

    Yields the list of accumulators built while patched. Each has ``prefix`` (an inner
    accumulator with ``scored_horizon = prefix_frames``, or ``None`` when the outer horizon
    is not longer) and ``prefix_clock`` (``clock()`` right after the inner one's last
    frame). ``on_frame(n)``, if given, is called after the outer accumulator's ``n``-th
    frame (the live engine's safety-monitor seam; it must not touch the game). Restores the
    original class on exit.
    """
    if prefix_frames < 1:
        raise ValueError("prefix_frames must be >= 1")
    base = module.EvaluationMetricsAccumulator
    built: List[Any] = []

    class PrefixTeeAccumulator(base):  # type: ignore[misc, valid-type]
        def __init__(self, scored_horizon: int) -> None:
            super().__init__(scored_horizon)
            self.prefix = base(prefix_frames) if prefix_frames < scored_horizon else None
            self.prefix_frames_seen = 0
            self.prefix_clock: Optional[float] = None
            self.frames_seen = 0
            built.append(self)

        def observe(self, pre_alive, post, events, *, acted=None) -> None:  # type: ignore
            super().observe(pre_alive, post, events, acted=acted)
            if self.prefix is not None and self.prefix_frames_seen < prefix_frames:
                self.prefix.observe(pre_alive, post, events, acted=acted)
                self.prefix_frames_seen += 1
                if self.prefix_frames_seen == prefix_frames:
                    self.prefix_clock = clock()
            self.frames_seen += 1
            if on_frame is not None:
                on_frame(self.frames_seen)

    module.EvaluationMetricsAccumulator = PrefixTeeAccumulator
    try:
        yield built
    finally:
        module.EvaluationMetricsAccumulator = base


@contextmanager
def vector61_policy_registry() -> Iterator[List[Any]]:
    """Record every ``Vector61SimdPolicy`` ``run_simd_eval`` builds while active."""
    from src.simd_env import eval_engine

    base = eval_engine.Vector61SimdPolicy
    built: List[Any] = []

    class RegisteredPolicy(base):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            built.append(self)

    RegisteredPolicy.__name__ = RegisteredPolicy.__qualname__ = f"Registered{base.__name__}"
    eval_engine.Vector61SimdPolicy = RegisteredPolicy
    try:
        yield built
    finally:
        eval_engine.Vector61SimdPolicy = base


def hero_veto_snapshot(policies: List[Any], variant: Optional[str]) -> Dict[str, Any]:
    """The hero's veto probe record and diagnostics now (env 0; ``{}`` without a veto)."""
    if variant is None:
        return {}
    heroes = [p for p in policies if getattr(p, "veto_slots", None)]
    if len(heroes) != 1:
        raise RuntimeError(f"expected one vetoed hero policy, found {len(heroes)}")
    hero = heroes[0]
    out: Dict[str, Any] = {"safety_veto": copy.deepcopy(hero.veto_record(0))}
    if variant in ("v5", "v7", "v8"):
        out["veto_diagnostics"] = copy.deepcopy(hero.veto_diagnostics(0))
    return out
