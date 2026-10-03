"""Tier-1 (non-authoritative) opponent-robustness probe: does v8's edge hold vs smarter foes?

Fan-out wrappers (``research/runpod_fanout/wrappers.py``), paired on the same worlds of
:data:`DOMAIN` (live engine, H5000, ``promotion-v2-watch-rect``, strict balanced rosters):

* ``opp-robust-base-v1``  (module :mod:`.opp_robust_base`): opponents as rostered.
* ``opp-robust-oppv8-v1`` (module :mod:`.opp_robust_oppv8`): every checkpoint opponent
  (an ``AISnake``; scripted anchors are untouched) also runs
  ``free-space-veto/v8-space-and-head(lambda=8.0)`` on its own greedy Q-values. The vetoes
  are installed with the hero's (before frame 1, on the live roster objects found in the
  calling ``rollout`` frame) and persist across opponent respawns.

Hero arms (identical in both configurations except for the opponent hook):

* ``CH`` the unwrapped champion (no veto; in ``oppv8`` a pass-through hook that returns the
  greedy action unchanged, so the hero plays exactly as with no veto).
* ``V7`` champion + v7 (lambda 4): the v8 screen's arm A installer.
* ``V8`` champion + v8 (lambda 8, reference 4): the v8 screen's arm B installer.

A denser-arena configuration is NOT run: the arena (``num_snakes: 6``, 1450x830) is pinned
by the deployment config sha256 and the promotion-v2 profile digest that the fan-out
executor verifies, and the roster width is fixed at 5; changing either would alter a
pinned profile.
"""

from __future__ import annotations

import sys
from typing import Any, Callable, Dict, List

from research.apex_safety_20260926 import dev_screen
from research.apex_veto_v8_screen_20261002 import screen as v8screen

DOMAIN = "opponent-robustness-20261003-v1"
SCHEMA = "opponent-robustness/v1"
AUTHORITY = "screen (Tier-1, non-authoritative probe; no decision rule)"
OPPONENT_LAMBDA = 8.0
PASSTHROUGH_METHOD = "none/pass-through-hook"
ARMS = ("CH", "V7", "V8")

HERO_INSTALLERS: Dict[str, Any] = {
    "CH": None,
    "V7": v8screen.INSTALLERS["A"],
    "V8": v8screen.INSTALLERS["B"],
}


class PassThroughVeto:
    """Returns the greedy action unchanged (lets ``CH`` carry the opponent hook)."""

    def __init__(self) -> None:
        self.decisions = 0

    def reset(self) -> None:
        self.decisions = 0

    def apply(self, snake, other_snakes, q_values, action_mask, base_action) -> int:
        self.decisions += 1
        return int(base_action)

    def descriptor(self) -> Dict[str, Any]:
        return {"method": PASSTHROUGH_METHOD}

    def record(self) -> Dict[str, Any]:
        return {**self.descriptor(), "counters": {"decisions": self.decisions}}

    def diagnostics_record(self) -> Dict[str, Any]:
        return {"decisions": self.decisions}


def find_roster(hero: Any, max_depth: int = 12) -> List[Any]:
    """The live ``GameState.snakes`` list holding ``hero`` (from the calling rollout frame).

    Snakes see each other through per-frame shallow copies (``_snapshot_snake_for_observation``),
    so the opponent vetoes must go on the real roster objects: the installer runs inside
    ``tournament_eval.rollout``, whose local ``gs`` owns them.
    """
    frame = sys._getframe(1)
    for _ in range(max_depth):
        if frame is None:
            break
        for value in list(frame.f_locals.values()):
            snakes = getattr(value, "snakes", None)
            if isinstance(snakes, list) and any(s is hero for s in snakes):
                return snakes
        frame = frame.f_back
    raise RuntimeError("could not find the live roster that holds the hero")


class OpponentV8Hook:
    """Wraps the hero's veto; installs v8 on every AISnake opponent of the live roster."""

    def __init__(self, inner: Any, lam: float = OPPONENT_LAMBDA) -> None:
        self.inner = inner
        self.lam = float(lam)
        self.opponent_vetoes: List[Any] = []
        self.skipped: List[str] = []

    def install_on(self, hero: Any, roster: List[Any]) -> None:
        from src.evaluation.safety_veto_v8 import install_space_and_head_veto
        from src.game.ai_snake import AISnake

        for other in roster:
            if other is hero:
                continue
            if not isinstance(other, AISnake):
                self.skipped.append(type(other).__name__)
                continue
            if other.safety_veto is not None:
                raise RuntimeError("opponent already carries a safety veto")
            self.opponent_vetoes.append(install_space_and_head_veto(other, self.lam))

    def reset(self) -> None:
        self.inner.reset()

    def apply(self, snake, other_snakes, q_values, action_mask, base_action) -> int:
        return self.inner.apply(snake, other_snakes, q_values, action_mask, base_action)

    def descriptor(self) -> Dict[str, Any]:
        return self.inner.descriptor()

    def record(self) -> Dict[str, Any]:
        return self.inner.record()

    def diagnostics_record(self) -> Dict[str, Any]:
        inner = getattr(self.inner, "diagnostics_record", None)
        out = dict(inner()) if callable(inner) else {}
        totals: Dict[str, int] = {}
        for veto in self.opponent_vetoes:
            for key, value in veto.record()["counters"].items():
                totals[key] = totals.get(key, 0) + int(value)
        out["opponent_v8"] = {
            "lambda": self.lam,
            "installed": len(self.opponent_vetoes),
            "skipped_types": sorted(self.skipped),
            "counters_total": dict(sorted(totals.items())),
        }
        return out


def with_opponent_v8(install: Callable[[Any], Any] | None) -> Callable[[Any], Any]:
    """Hero installer for the ``oppv8`` configuration (``None`` -> pass-through hero)."""

    def installer(hero: Any) -> Any:
        roster = find_roster(hero)
        inner = install(hero) if install is not None else PassThroughVeto()
        hook = OpponentV8Hook(inner)
        hook.install_on(hero, roster)
        hero.safety_veto = hook
        return hook

    return installer


def make_spec(config: str) -> dev_screen.ScreenSpec:
    if config == "base":
        vetoes = dict(HERO_INSTALLERS)
    elif config == "oppv8":
        vetoes = {arm: with_opponent_v8(fn) for arm, fn in HERO_INSTALLERS.items()}
    else:
        raise ValueError(config)
    return dev_screen.ScreenSpec(
        name=f"opp-robust-{config}-v1",
        schema=SCHEMA,
        authority=AUTHORITY,
        domain=DOMAIN,
        namespace="worlds",
        arm_vetoes=vetoes,
        owner="Apex safety lane",
        hypothesis="v8's mass edge over v7 and the bare champion survives v8-wrapped opponents",
        decision_informs="whether v8's advantage is robust to stronger opposition",
        primary_metric="paired mass_integral V8-V7 and V8-CH per world, per configuration",
        estimator="per-mix paired means with 90% t intervals; difference across configs",
    )
