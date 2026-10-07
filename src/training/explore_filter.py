"""Opt-in safety-only filter for epsilon-random exploration under the v8 veto (FRP-v2).

The FRP-v2 memo routes epsilon-random actions through the served veto. Two filters are
available; the study's loop owner ratifies one before any fidelity check or training run
(``research/frp_v2_20261004/ratify.py``):

* ``route`` (the memo's literal wording; no filter installed): every random proposal is
  v8's base action, so v8 decides exactly as for a greedy action. v7's re-rank then
  replaces the proposal by the best ``Qn + lambda * g`` action of its speed mode, which in
  open space (``g = 1`` for every candidate) is the highest-Q one, so much of the
  exploration is reverted to the greedy direction.
* ``safety`` (this module): keep the random proposal unless v8's *safety* layers would
  veto it, i.e. unless

  1. v5 does not keep it (``boost_aware_choice`` with the proposal as base returns another
     action: the direction is not v2-spacious, or a boost's two-cell landing fails), or
  2. v8's head layer (v6 layer (a)) would replace it: it is head-risky and some other
     action is masked-legal, v5-eligible and not head-risky.

  A vetoed proposal goes to v8 unchanged (``SpaceAndHeadVeto.apply`` with the proposal as
  base), so the executed action is then exactly v8's. Only v7's soft space preference
  (the re-rank among v5-eligible actions) is not applied to a proposal v5 keeps.

The rule reuses v2/v5/v6's functions unchanged (``free_space_threshold``,
``spacious_directions``, ``landing_count``, ``boost_aware_choice``, ``grid_for``,
``opponent_head_reach``, ``head_risky_actions``); no veto module is modified and no veto
counter is touched by the check itself. Nothing here runs unless a caller installs the
filter on a snake (``AISnake.exploration_safety_filter``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Tuple

if TYPE_CHECKING:  # pragma: no cover - typing only
    from src.game.snake import Snake

FILTER_ROUTE = "route"
FILTER_SAFETY = "safety"
EXPLORATION_FILTERS = (FILTER_ROUTE, FILTER_SAFETY)
REASON_KEPT = "kept"
REASON_V5 = "v5_veto"
REASON_HEAD = "head_veto"


def _as_list(values: Any) -> List[Any]:
    tolist = getattr(values, "tolist", None)
    if callable(tolist):
        values = tolist()
    return list(values)


def safety_filter_decision(
    snake: "Snake",
    other_snakes: Sequence["Snake"],
    q_values: Any,
    action_mask: Any,
    proposal: int,
    *,
    head_avoidance: bool = True,
) -> Tuple[bool, str]:
    """``(keep, reason)`` for one random proposal (pure apart from flood fills).

    ``keep`` is True iff v5 keeps ``proposal`` as base action and v8's head layer would
    not replace it. ``reason`` is ``kept``, ``v5_veto`` or ``head_veto``.
    """
    from src.evaluation.safety_veto import (
        NUM_ACTIONS,
        NUM_DIRECTIONS,
        OUTCOME_KEPT,
        free_space_threshold,
        spacious_directions,
    )
    from src.evaluation.safety_veto_v3 import grid_for
    from src.evaluation.safety_veto_v5 import boost_aware_choice, landing_count
    from src.evaluation.safety_veto_v6 import head_risky_actions, opponent_head_reach

    q = [float(v) for v in _as_list(q_values)]
    mask = [bool(v) for v in _as_list(action_mask)]
    base = int(proposal)
    if len(q) != NUM_ACTIONS or len(mask) != NUM_ACTIONS:
        raise ValueError(f"expected {NUM_ACTIONS} Q-values and mask entries")
    others = list(other_snakes)
    features = snake._get_free_space_features(others)
    cap, need = free_space_threshold(snake.length, snake._logical_length())
    spacious = spacious_directions(features, cap, need)
    memo: Dict[int, bool] = {}

    def landing_ok(direction: int) -> bool:
        if direction not in memo:
            count = landing_count(snake, others, direction, cap)
            memo[direction] = count is None or count >= need
        return memo[direction]

    action, outcome, _reason = boost_aware_choice(q, mask, spacious, base, landing_ok)
    if outcome != OUTCOME_KEPT or int(action) != base:
        return False, REASON_V5
    if not head_avoidance:
        return True, REASON_KEPT
    grid = grid_for(snake)
    threats = opponent_head_reach(snake, others, grid)
    risky, _waived = head_risky_actions(snake, threats, grid)
    if not risky[base]:
        return True, REASON_KEPT
    for other in range(NUM_ACTIONS):
        if other == base or not mask[other] or risky[other]:
            continue
        if not spacious[other % NUM_DIRECTIONS]:
            continue
        if other >= NUM_DIRECTIONS and not landing_ok(other % NUM_DIRECTIONS):
            continue
        return False, REASON_HEAD  # v8's head layer would replace the proposal
    return True, REASON_KEPT  # head-risky, but v8 would keep it (no alternative)


class SafetyExplorationFilter:
    """Callable installed as ``AISnake.exploration_safety_filter`` (counts its reasons)."""

    name = FILTER_SAFETY

    def __init__(self, head_avoidance: bool = True) -> None:
        self.head_avoidance = bool(head_avoidance)
        self.reasons: Dict[str, int] = {REASON_KEPT: 0, REASON_V5: 0, REASON_HEAD: 0}

    def __call__(
        self,
        snake: "Snake",
        other_snakes: Sequence["Snake"],
        q_values: Any,
        action_mask: Any,
        proposal: int,
    ) -> bool:
        keep, reason = safety_filter_decision(
            snake,
            other_snakes,
            q_values,
            action_mask,
            proposal,
            head_avoidance=self.head_avoidance,
        )
        self.reasons[reason] = self.reasons.get(reason, 0) + 1
        return keep


def install_exploration_filter(snake: Any, name: str, head_avoidance: bool = True) -> Any:
    """Install ``name`` (``route``: none; ``safety``: :class:`SafetyExplorationFilter`)."""
    if name not in EXPLORATION_FILTERS:
        raise ValueError(f"exploration filter must be one of {EXPLORATION_FILTERS}")
    installed = SafetyExplorationFilter(head_avoidance) if name == FILTER_SAFETY else None
    snake.exploration_safety_filter = installed
    return installed
