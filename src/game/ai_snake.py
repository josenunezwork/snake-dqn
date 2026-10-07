"""AI-controlled snake implementation.

This module provides the AISnake class which uses the Apex distributed
reinforcement learning policy to control snake movement in the game.
"""

import random
from inspect import signature
from pathlib import Path
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple

import numpy as np
import torch

from src.core.game_config import GameConfig
from src.core.runtime_contract import ActionMaskSet
from src.game.game_logic import GameLogic, exact_radius_sq
from src.game.snake import Snake
from src.game.snake_geometry import geometry_for, near_obstacle_min_d2
from src.model.checkpoint_manager import CheckpointManager
from src.training.action_mask import INVALID_Q_VALUE, action_mask_from_safe_actions
from src.training.td_targets import (
    MASK_MODE_LEGACY_ADVISORY,
    MASK_MODE_RASTER_RESOLVED_V3,
    MASK_MODE_TERMINAL_NO_SUCCESSOR,
)

if TYPE_CHECKING:
    from src.training.apex_policy import ApexPolicy


def build_obstacle_index(
    snake: "Snake", other_snakes: Optional[List["Snake"]]
) -> Optional[Tuple[int, int, list]]:
    """Per-other-snake cell-bucketed collision points for exact radius queries.

    The points are exactly what ``_segments_collide_after_move`` scans per other live
    snake: its head, then ``segments[1:]`` minus the vacating tail when the snake is full
    (:class:`~src.game.snake_geometry.SnakeGeometry`, cached per snake content). On
    integer coordinates a point with ``dx*dx + dy*dy < ss*ss`` has ``|dx|, |dy| < ss`` and
    so lies in the 3x3 cell neighbourhood of the query point, which makes the bucketed
    query exactly the full scan. Returns ``None`` (callers scan) when the squared test is
    not exact for ``ss``.
    """
    ss = snake.segment_size
    r2 = exact_radius_sq(ss)
    if r2 is None:
        return None
    geometries = [
        geometry_for(other, ss)
        for other in (other_snakes or [])
        if not (other == snake or not other.is_alive)
    ]
    if not all(geometry.has_obstacles for geometry in geometries):
        # A live snake with no segments: keep the original scan (and its IndexError).
        return None
    return ss, r2, geometries


def simulate_relative_action_fatality(
    snake: "Snake",
    other_snakes: Optional[List["Snake"]] = None,
) -> Tuple[List[bool], List[bool]]:
    """Simulate each candidate relative action ONCE and report per-action fatality.

    This is the single shared candidate-move simulation used for mask building
    (see :meth:`AISnake._get_safe_actions`). It is a module-level function (not a
    method) so classes that borrow ``_get_safe_actions`` from ``AISnake`` (e.g.
    ``ScriptedSnake``) resolve it without inheriting extra attributes.

    Per relative direction the normal 1-step move is simulated and scanned once.
    The boosted 2-step variant reuses the normal result for the shared first
    traversed head: the arena bounds and every other snake are static within a
    frame, so the first head's bounds/enemy scans are identical to the normal
    pass and are skipped. Only the snake's own post-boost body layout (which
    differs from the normal layout) is re-checked for the first head, then the
    second head gets the full scan. This eliminates the repeated segment scans
    the old per-action loops performed within a frame while producing exactly
    the same fatality verdicts.

    Args:
        snake: The snake to simulate. Any Snake exposing the AISnake simulation
            helpers works (AISnake, or ScriptedSnake which borrows them).
        other_snakes: Other snakes treated as obstacles (may include ``snake``).

    Returns:
        Tuple of ``(normal_fatal, boost_fatal)``, each a 3-element list indexed
        by relative action (0=left, 1=straight, 2=right). ``boost_fatal[i]`` is
        True when boosting is unavailable (length < MIN_BOOST_LENGTH), the
        normal move is fatal, or the 2-step boosted move collides.
    """
    normal_fatal = [True, True, True]
    boost_fatal = [True, True, True]
    can_boost = snake.length >= GameConfig.MIN_BOOST_LENGTH
    # One cell-bucketed index of the other snakes' obstacle points, shared by the up to
    # six candidate-move scans below (exact; see _segments_collide_after_move).
    obstacle_index = build_obstacle_index(snake, other_snakes)

    for relative_action in range(3):  # 0=left, 1=straight, 2=right
        abs_dir = GameLogic.relative_to_absolute_direction(snake.direction, relative_action)
        normal_segments, normal_heads = snake._simulate_move_after_action(abs_dir, steps=1)
        if snake._segments_collide_after_move(
            normal_segments,
            other_snakes,
            traversed_heads=normal_heads,
            obstacle_index=obstacle_index,
        ):
            continue
        normal_fatal[relative_action] = False

        if not can_boost:
            continue
        boost_segments, boost_heads = snake._simulate_move_after_action(
            abs_dir,
            steps=2,
            is_boost=True,
        )
        # The first boosted head equals the normal head just proven safe against
        # the bounds and all other snakes (static within the frame); re-check it
        # only against the snake's own post-boost body layout.
        first_head = boost_heads[0]
        first_head_hits_own_body = False
        if len(boost_segments) > 3:
            r2 = exact_radius_sq(snake.segment_size)
            if r2 is not None:
                fx, fy = first_head
                for index in range(3, len(boost_segments)):
                    sx, sy = boost_segments[index]
                    dx = fx - sx
                    dy = fy - sy
                    if dx * dx + dy * dy < r2:
                        first_head_hits_own_body = True
                        break
            else:
                for segment in boost_segments[3:]:
                    if GameLogic.distance(first_head, segment) < snake.segment_size:
                        first_head_hits_own_body = True
                        break
        if first_head_hits_own_body:
            continue
        if snake._segments_collide_after_move(
            boost_segments,
            other_snakes,
            traversed_heads=boost_heads[1:],
            obstacle_index=obstacle_index,
        ):
            continue
        boost_fatal[relative_action] = False

    return normal_fatal, boost_fatal


class AISnake(Snake):
    """Snake controlled by the Apex distributed reinforcement learning policy.

    This class extends the base Snake with AI decision-making capabilities.
    It uses the Apex policy to select actions based on the current game state
    and trains the policy using the observed transitions.

    The class supports dependency injection for the policy and uses callbacks
    for frame access to avoid circular dependencies with GameState.

    Attributes:
        policy: The Apex RL policy used for action selection and learning
        policy_type: String identifier for the policy type (always 'apex')
    """

    def __init__(
        self,
        id: int,
        color: Tuple[int, int, int],
        start_pos: Tuple[int, int],
        segment_size: int,
        game_width: int,
        game_height: int,
        policy: "ApexPolicy",
        policy_type: str = "apex",
        get_frame: Optional[Callable[[], int]] = None,
        set_frame: Optional[Callable[[int], None]] = None,
        actor_id: int = 0,
        num_actors: int = 1,
        food_capacity: Optional[int] = None,
    ):
        """Initialize an AI-controlled snake with Apex policy.

        Args:
            id: Unique identifier for the snake
            color: RGB color tuple
            start_pos: (x, y) starting position
            segment_size: Size of each snake segment
            game_width: Width of the game area
            game_height: Height of the game area
            policy: Apex RL policy instance for action selection
            policy_type: String identifier for the policy type (default 'apex')
            get_frame: Callback to get current game frame (for checkpoints)
            set_frame: Callback to set game frame (for checkpoint loading)
            actor_id: Actor index for Apex epsilon differentiation (0-indexed)
            num_actors: Total number of actors sharing this policy
            food_capacity: Effective max food count for this environment
        """
        super().__init__(
            id,
            color,
            start_pos,
            segment_size,
            game_width,
            game_height,
            food_capacity=food_capacity,
        )

        # Policy setup
        self.policy = policy
        self.policy_type = policy_type
        self.ai = self.policy  # Backward compatibility alias

        # Apex actor parameters for per-snake epsilon differentiation
        self.actor_id = actor_id
        self.num_actors = num_actors
        self.actor_epsilon_exponent = None
        # Local multi-snake training tracks the shared policy's decaying epsilon
        # while preserving Ape-X-style diversity across snakes. Distributed actors
        # and replay generation can still set actor_epsilon as a fixed override.
        if num_actors > 1:
            alpha = GameConfig.APEX_EPSILON_ALPHA
            self.actor_epsilon_exponent = 1 + actor_id / max(num_actors - 1, 1) * alpha
            self.actor_epsilon = None
        else:
            self.actor_epsilon = None  # Use policy's own epsilon

        # Frame callbacks (replaces game_state reference)
        self._get_frame = get_frame or (lambda: 0)
        self._set_frame = set_frame or (lambda f: None)

        # Device is inherited from Snake base class (uses DeviceManager)
        self.last_state = None
        self.last_action = None
        self.last_reward = 0.0
        self.last_next_state = None
        self.last_next_action_mask = None
        self.last_next_action_mask_semantics = None
        self.current_action_mask = None
        self.current_action_mask_semantics = None
        self.current_legal_action_mask = None
        self.current_advisory_action_mask = None
        self.last_done = False
        self.last_transition_frame = None
        self._total_reward = 0
        self.color_name = self.color_to_name(color)
        self.current_loss = 0
        self.current_epsilon = self._get_effective_epsilon()
        self.boost_exploration_rate = 0.0
        self.danger_exploration_rate = 0.0

        # Checkpoint manager
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=GameConfig.CHECKPOINT_DIR,
            verbose=False,
        )

        # Action history for inspector panel
        self.action_history = []
        self.max_action_history = 50

        # Q-values cache for inspector visualization
        self.last_q_values = None
        self.record_q_values = True

        # Carry-forward selection cache. The next_state/next-mask captured in
        # compute_reward_and_train() at frame t is byte-identical (by design) to
        # the state the snake would rebuild for action selection at frame t+1,
        # so it is carried forward and reused instead of recomputing get_state()
        # and _get_safe_actions() twice per frame. Disable via the public flag
        # (used by benchmarks and as a safety hatch).
        self.carry_forward_selection = True
        self._carried_selection: Optional[dict] = None

        # Opt-in serving-time safety veto (src/evaluation/safety_veto.py). None
        # (the default) leaves greedy selection exactly as before.
        self.safety_veto = None
        # Opt-in (default off): route epsilon-random exploration actions through
        # the installed safety veto as its base action, so exploration cannot
        # bypass the veto (FRP-v2 training actors). Off, exploration is unchanged.
        self.veto_filter_exploration = False
        # Opt-in (default None) companion of veto_filter_exploration: a callable
        # ``(snake, other_snakes, masked_q, action_mask, proposal) -> bool``. When
        # it returns True the random proposal is kept as is; otherwise the veto
        # decides with the proposal as its base action (FRP-v2 "safety" filter).
        # None routes every proposal through the veto (FRP-v2 "route" filter).
        self.exploration_safety_filter = None
        # Counters for routed exploration (only updated while the flag is on).
        self.explore_veto_counts = {
            "explore_decisions": 0,
            "routed": 0,
            "changed_by_veto": 0,
            "proposal_was_greedy": 0,
            "final_is_greedy": 0,
            "final_not_greedy": 0,
            "kept_by_filter": 0,
        }

    # =========================================================================
    # Action Selection
    # =========================================================================

    def _in_bounds_position(self, x: int, y: int) -> bool:
        """Return whether a position is inside the configured arena."""
        if GameConfig.ARENA_TYPE == "circular":
            cx, cy, radius = GameLogic.get_circular_arena(self.game_width, self.game_height)
            dist_sq = (x - cx) ** 2 + (y - cy) ** 2
            return dist_sq <= radius**2
        return 0 <= x < self.game_width and 0 <= y < self.game_height

    def _simulate_segments_after_move(
        self,
        direction: Tuple[int, int],
        steps: int,
        is_boost: bool = False,
    ) -> List[Tuple[int, int]]:
        """Simulate the body layout after a normal or boosted move."""
        segments, _ = self._simulate_move_after_action(direction, steps, is_boost=is_boost)
        return segments

    def _simulate_move_after_action(
        self,
        direction: Tuple[int, int],
        steps: int,
        is_boost: bool = False,
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        """Simulate post-action body layout and every traversed head position."""
        segments = list(self.segments)
        length = self.length
        traversed_heads = []

        for _ in range(steps):
            head_x, head_y = segments[0]
            new_head = (
                head_x + direction[0] * self.segment_size,
                head_y + direction[1] * self.segment_size,
            )
            traversed_heads.append(new_head)
            segments.insert(0, new_head)
            if len(segments) > length:
                segments.pop()

        if is_boost and self.boost_frames + 1 >= GameConfig.BOOST_LENGTH_COST_FRAMES:
            length = max(1, length - 1)
            if len(segments) > length:
                segments.pop()

        return segments, traversed_heads

    def _segments_collide_after_move(
        self,
        segments: List[Tuple[int, int]],
        other_snakes: Optional[List["Snake"]] = None,
        traversed_heads: Optional[List[Tuple[int, int]]] = None,
        obstacle_index: Optional[Tuple[int, int, dict]] = None,
    ) -> bool:
        """Return whether a simulated post-move body would collide.

        Fast path (byte-identical): with an integer segment size whose float radius test
        is exactly the squared-integer test (:func:`~src.game.game_logic.exact_radius_sq`),
        ``distance(head, p) < segment_size`` on integer lattice coordinates is
        ``dx*dx + dy*dy < segment_size**2``; the scan is inlined (no per-segment call).
        Otherwise the original float expression runs unchanged.
        """
        collision_heads = traversed_heads or [segments[0]]
        for head in collision_heads:
            if not self._in_bounds_position(*head):
                return True

        r2 = exact_radius_sq(self.segment_size)
        if r2 is None:
            # Called through the class: ScriptedSnake and parity's reference snake borrow
            # this method without inheriting the helper.
            return AISnake._segments_collide_after_move_float(
                self, segments, other_snakes, collision_heads
            )

        heads = [(int_head[0], int_head[1]) for int_head in collision_heads]
        n = len(segments)
        if n > 3:
            for hx, hy in heads:
                for index in range(3, n):
                    sx, sy = segments[index]
                    dx = hx - sx
                    dy = hy - sy
                    if dx * dx + dy * dy < r2:
                        return True

        if obstacle_index is not None and obstacle_index[0] == self.segment_size:
            geometries = obstacle_index[2]
            ss = self.segment_size
            for hx, hy in heads:
                best = near_obstacle_min_d2(geometries, hx, hy, ss, 1)
                if best is not None and best < r2:
                    return True
            return False

        for snake in other_snakes or []:
            if snake == self or not snake.is_alive:
                continue
            body = snake.segments
            # Body = segments[1:], minus the vacating tail when the snake is full.
            stop = len(body)
            if stop >= snake.length and stop > 1:
                stop -= 1
            ox, oy = snake.head
            for hx, hy in heads:
                dx = hx - ox
                dy = hy - oy
                if dx * dx + dy * dy < r2:
                    return True
                for index in range(1, stop):
                    sx, sy = body[index]
                    dx = hx - sx
                    dy = hy - sy
                    if dx * dx + dy * dy < r2:
                        return True

        return False

    def _segments_collide_after_move_float(
        self,
        segments: List[Tuple[int, int]],
        other_snakes: Optional[List["Snake"]],
        collision_heads: List[Tuple[int, int]],
    ) -> bool:
        """The original float-distance scan (used when the integer fast path is not exact)."""
        if len(segments) > 3:
            for head in collision_heads:
                for segment in segments[3:]:
                    if GameLogic.distance(head, segment) < self.segment_size:
                        return True

        for snake in other_snakes or []:
            if snake == self or not snake.is_alive:
                continue
            body_segments = list(snake.segments[1:])
            if len(snake.segments) >= snake.length and body_segments:
                body_segments = body_segments[:-1]
            for head in collision_heads:
                if GameLogic.distance(head, snake.head) < self.segment_size:
                    return True
                for segment in body_segments:
                    if GameLogic.distance(head, segment) < self.segment_size:
                        return True

        return False

    def _get_safe_actions(
        self,
        other_snakes: Optional[List["Snake"]] = None,
        allow_fallback: bool = True,
    ) -> List[int]:
        """Get list of actions that do not immediately collide after movement.

        Actions 0-2: normal speed (left/straight/right)
        Actions 3-5: boosted speed (left+boost/straight+boost/right+boost)
        Boost actions are unsafe if length < MIN_BOOST_LENGTH.
        Boost actions simulate the two-step boosted destination so action
        masking matches the actual movement distance.

        Returns:
            List of safe action indices (subset of [0, 1, 2, 3, 4, 5])
        """
        normal_fatal, boost_fatal = simulate_relative_action_fatality(self, other_snakes)
        safe = []
        for relative_action in range(3):  # 0=left, 1=straight, 2=right
            if not normal_fatal[relative_action]:
                safe.append(relative_action)  # Normal version
                if not boost_fatal[relative_action]:
                    safe.append(relative_action + 3)  # Boost version
        if safe or not allow_fallback:
            return safe
        # Fallback: if somehow all actions are unsafe, return all normal actions
        # for live action selection. Replay mask capture uses allow_fallback=False
        # so it does not store these doomed actions as simulator-safe targets.
        return list(range(3))

    # =========================================================================
    # Main Update Loop
    # =========================================================================

    def _get_effective_epsilon(self) -> float:
        """Get per-actor epsilon for action selection.

        When sharing a policy across multiple actors, each actor uses a
        different epsilon (Apex formula) for diverse exploration. For
        single-actor mode, uses the policy's own decaying epsilon.

        Returns:
            Epsilon value for this actor
        """
        if self.actor_epsilon is not None:
            return self.actor_epsilon
        policy_epsilon = float(getattr(self.policy, "epsilon", GameConfig.EPSILON_START))
        policy_epsilon = max(0.0, min(1.0, policy_epsilon))
        if self.actor_epsilon_exponent is not None:
            return policy_epsilon**self.actor_epsilon_exponent
        return policy_epsilon

    def update(self, other_snakes: List["Snake"], food: List[Tuple[int, int]], **kwargs):
        """Select action and move. No collision checks or rewards here.

        Actions 0-2: normal speed (left/straight/right)
        Actions 3-5: boosted speed (left+boost/straight+boost/right+boost)

        Collision detection and reward computation are handled centrally by
        GameState after ALL snakes have moved. See compute_reward_and_train().

        Args:
            other_snakes: List of other snakes in the game
            food: List of food positions
        """
        if not self.is_alive:
            return

        # Reuse the carried next_state/next-mask captured by the previous
        # frame's compute_reward_and_train() as this frame's selection state.
        # The frame guard rejects stale caches (episode resets, skipped frames,
        # or snakes driven without a frame callback), falling back to a fresh
        # rebuild. The carried safe list is the exact (no-fallback) mask, so the
        # live-selection fallback to all normal actions is applied here.
        current_state = None
        safe_actions = None
        carried = self._carried_selection
        self._carried_selection = None
        if (
            self.carry_forward_selection
            and carried is not None
            and carried["frame"] == self._get_frame()
        ):
            current_state = carried["state"]
            exact_safe = carried["safe_actions"]
            safe_actions = list(exact_safe) if exact_safe else list(range(3))
        if current_state is None:
            current_state = self.get_state(other_snakes, food)
            safe_actions = self._get_safe_actions(other_snakes)
        effective_epsilon = self._get_effective_epsilon()
        num_actions = GameConfig.OUTPUT_SIZE  # 6
        record_q_values = kwargs.get("record_q_values", self.record_q_values)
        # Deterministic inference must not advance the Python RNG shared with
        # live food spawning. Positive-epsilon exploration keeps its draw order.
        explore = effective_epsilon > 0.0 and random.random() < effective_epsilon
        # Opt-in: an exploration action is routed through the safety veto, which
        # needs this decision's Q row (computed below even when not recorded).
        route_explore = bool(
            explore and self.safety_veto is not None and self.veto_filter_exploration
        )
        if not record_q_values:
            self.last_q_values = None

        # Get Q-values from policy network (6 outputs: 3 dirs × 2 speed modes)
        q_values = None
        raster_context = None
        should_compute_q = (
            getattr(self.policy, "obs_spec", None) == "raster31v3"
            or not (explore and not record_q_values)
            or route_explore
        )
        if should_compute_q:
            with torch.no_grad():
                action_context_for = getattr(self.policy, "action_context_for", None)
                if getattr(self.policy, "obs_spec", None) == "raster31v3" and callable(
                    action_context_for
                ):
                    # V3 serving is identity-addressed. This never touches the
                    # legacy positional dqn shim, so inspector calls, mixed
                    # rosters and any skipped selection cannot shift a row.
                    raster_context = action_context_for(self.id)
                    q_values = raster_context.q_values
                    safe_actions = [
                        action for action, enabled in enumerate(raster_context.resolved) if enabled
                    ]
                    self.current_action_mask = raster_context.resolved.copy()
                    self.current_action_mask_semantics = "raster_resolved_v3"
                    self.current_legal_action_mask = raster_context.legal.copy()
                    self.current_advisory_action_mask = raster_context.advisory.copy()
                    if record_q_values:
                        self.last_q_values = q_values.cpu().numpy().tolist()
                elif hasattr(self.policy, "dqn"):
                    q_values = self.policy.dqn(current_state.unsqueeze(0)).squeeze()
                    if record_q_values:
                        self.last_q_values = q_values.cpu().numpy().tolist()
                elif hasattr(self.policy, "trainer") and hasattr(self.policy.trainer, "dqn"):
                    q_values = self.policy.trainer.dqn(current_state.unsqueeze(0)).squeeze()
                    if record_q_values:
                        self.last_q_values = q_values.cpu().numpy().tolist()

        # Hard action masking: target selection already excludes invalid actions,
        # so live greedy selection should not execute them due to Q overestimation.
        if explore:
            legal_actions = list(range(3))
            if self.length >= GameConfig.MIN_BOOST_LENGTH:
                legal_actions.extend(range(3, num_actions))
            unsafe_actions = [action for action in legal_actions if action not in safe_actions]
            danger_exploration_rate = max(
                0.0,
                min(1.0, float(getattr(self, "danger_exploration_rate", 0.0))),
            )
            boost_actions = [action for action in safe_actions if action >= 3]
            boost_exploration_rate = max(
                0.0,
                min(1.0, float(getattr(self, "boost_exploration_rate", 0.0))),
            )
            if unsafe_actions and random.random() < danger_exploration_rate:
                action = random.choice(unsafe_actions)
            elif boost_actions and random.random() < boost_exploration_rate:
                action = random.choice(boost_actions)
            else:
                action = random.choice(safe_actions)
            if route_explore:
                action = self._route_exploration_through_veto(
                    action, q_values, safe_actions, other_snakes, raster_context is None
                )
        elif q_values is not None:
            action_mask = action_mask_from_safe_actions(
                safe_actions,
                device=q_values.device,
                # V3 has already resolved legal/advisory per row, including
                # boost options. Never replace an advisory-empty resolved row
                # with the legacy normal-only fallback.
                allow_fallback=raster_context is None,
            )
            masked_q = torch.where(
                action_mask,
                q_values,
                torch.full_like(q_values, INVALID_Q_VALUE),
            )
            action = masked_q.argmax().item()
            if self.safety_veto is not None:
                action = self.safety_veto.apply(self, other_snakes, masked_q, action_mask, action)
        else:
            saved_epsilon = getattr(self.policy, "epsilon", None)
            if saved_epsilon is not None:
                self.policy.epsilon = 0.0
            fallback_action_mask = action_mask_from_safe_actions(
                safe_actions,
                device=current_state.device,
                allow_fallback=raster_context is None,
            )
            select_action_kwargs = {}
            if "action_mask" in signature(self.policy.select_action).parameters:
                select_action_kwargs["action_mask"] = fallback_action_mask
            action = self.policy.select_action(current_state, **select_action_kwargs)
            if saved_epsilon is not None:
                self.policy.epsilon = saved_epsilon

        # Clamp action to valid range [0, num_actions-1]
        action = max(0, min(action, num_actions - 1))

        # Decode action: 0-2 normal, 3-5 boosted
        is_boost = action >= 3
        direction_action = action % 3  # Map to relative direction 0/1/2

        # Convert relative action to absolute direction and apply
        new_direction = GameLogic.relative_to_absolute_direction(self.direction, direction_action)
        self.direction = new_direction

        # Set boost state
        if is_boost and self.length >= GameConfig.MIN_BOOST_LENGTH:
            self.is_boosting = True
        else:
            self.is_boosting = False

        self.move()

        # Store pre-collision state for reward computation in compute_reward_and_train()
        self._pre_collision_state = current_state
        self._pre_collision_action = action
        self._pre_collision_epsilon = effective_epsilon

    def _route_exploration_through_veto(
        self,
        proposal: int,
        q_values: Optional[torch.Tensor],
        safe_actions: List[int],
        other_snakes: List["Snake"],
        allow_fallback: bool,
    ) -> int:
        """Return the safety veto's decision with the random ``proposal`` as base action.

        Opt-in (``veto_filter_exploration``). The veto sees the same masked Q row and
        hard mask a greedy decision would; a proposal outside that mask (only possible
        with danger exploration) is returned unchanged, since the veto never takes a
        masked base action. With an ``exploration_safety_filter`` installed, a proposal
        the filter accepts is kept without calling the veto (``kept_by_filter``).

        Counters (``explore_veto_counts``): ``routed`` proposals reached the filter or
        the veto; ``changed_by_veto`` of them ended on another action; ``final_is_greedy``
        / ``final_not_greedy`` compare the executed action with this decision's masked
        greedy argmax (``final_not_greedy / frames`` is the effective exploration rate).
        """
        counts = self.explore_veto_counts
        counts["explore_decisions"] += 1
        if q_values is None:
            return proposal
        action_mask = action_mask_from_safe_actions(
            safe_actions, device=q_values.device, allow_fallback=allow_fallback
        )
        if not bool(action_mask[int(proposal)]):
            return proposal
        masked_q = torch.where(
            action_mask,
            q_values,
            torch.full_like(q_values, INVALID_Q_VALUE),
        )
        greedy = int(masked_q.argmax().item())
        keep = self.exploration_safety_filter
        if keep is not None and keep(self, other_snakes, masked_q, action_mask, int(proposal)):
            action = int(proposal)
            counts["kept_by_filter"] += 1
        else:
            action = int(
                self.safety_veto.apply(self, other_snakes, masked_q, action_mask, proposal)
            )
        counts["routed"] += 1
        counts["changed_by_veto"] += int(action != int(proposal))
        counts["proposal_was_greedy"] += int(int(proposal) == greedy)
        counts["final_is_greedy"] += int(action == greedy)
        counts["final_not_greedy"] += int(action != greedy)
        return action

    def compute_reward_and_train(
        self,
        other_snakes: List["Snake"],
        food: List[Tuple[int, int]],
        ate_food: bool = False,
        collided: bool = False,
        frame_kills: Optional[dict] = None,
    ):
        """Compute reward and train policy using centralized collision results.

        Called by GameState AFTER handle_collisions() so collision info is
        authoritative from the single source of truth.

        Args:
            other_snakes: List of all snakes in the game
            food: List of food positions
            ate_food: Whether this snake ate food this frame
            collided: Whether this snake collided this frame (from handle_collisions)
            frame_kills: Dict mapping killer_snake_id → [victim_snake_ids]
        """
        current_state = getattr(self, "_pre_collision_state", None)
        action = getattr(self, "_pre_collision_action", None)
        effective_epsilon = getattr(self, "_pre_collision_epsilon", self._get_effective_epsilon())
        if current_state is None or action is None:
            return

        # Calculate reward using centralized collision result
        next_action_mask = None
        self.next_action_mask_semantics = "legacy_advisory"
        if collided:
            next_state = None
            self.next_action_mask_semantics = "terminal_no_successor"
        else:
            # Single per-frame state/mask build: this next_state is also carried
            # forward as the action-selection state at frame t+1 (see update()).
            # With carry-forward the enemy-trend baseline must advance HERE —
            # exactly once per frame, at the only get_state() call — which is
            # what selection at t+1 would otherwise have done; the stored
            # next_state and the next selection state are the same tensor, so
            # the replay trend-consistency contract still holds. With the flag
            # off, keep the legacy recompute semantics (baseline advances at
            # the next selection instead).
            next_state = self.get_state(
                other_snakes,
                food,
                update_enemy_memory=self.carry_forward_selection,
            )

            exact_safe_actions = self._get_safe_actions(other_snakes, allow_fallback=False)
            next_action_mask = action_mask_from_safe_actions(
                exact_safe_actions,
                device=self.device,
            )
            if getattr(self.policy, "obs_spec", None) == "raster31v3":
                # This is the successor state after every snake has moved.
                # The serving action cache still describes the pre-move state,
                # so resolve the freshly computed advice against current domain
                # legality instead of reusing that cache's mask.
                legal = np.zeros(6, dtype=bool)
                legal[:3] = True
                legal[3:] = self.length >= GameConfig.MIN_BOOST_LENGTH
                resolved = ActionMaskSet(
                    legal=legal,
                    advisory=next_action_mask.detach().cpu().numpy().astype(bool),
                ).resolved()
                next_action_mask = torch.as_tensor(resolved, device=self.device)
                self.next_action_mask_semantics = "raster_resolved_v3"
            if self.carry_forward_selection:
                self._carried_selection = {
                    "frame": self._get_frame() + 1,
                    "state": next_state,
                    "safe_actions": exact_safe_actions,
                }
        reward = self.calculate_reward(
            ate_food,
            collided,
            current_state,
            next_state,
            other_snakes,
            food,
            frame_kills=frame_kills,
        )

        # GameState trains the shared policy centrally. The snake's job is to
        # add one trajectory transition without causing per-snake gradient
        # updates or mixing n-step returns across actors.
        self._add_experience(
            current_state,
            action,
            reward,
            next_state,
            collided,
            next_action_mask=next_action_mask,
            next_action_mask_mode={
                "legacy_advisory": MASK_MODE_LEGACY_ADVISORY,
                "raster_resolved_v3": MASK_MODE_RASTER_RESOLVED_V3,
                "terminal_no_successor": MASK_MODE_TERMINAL_NO_SUCCESSOR,
            }[self.next_action_mask_semantics],
        )

        # Update tracking state
        self.last_state = current_state
        self.last_action = action
        self.last_reward = reward
        self.last_next_state = next_state
        self.last_next_action_mask = next_action_mask
        self.last_next_action_mask_semantics = self.next_action_mask_semantics
        self.last_done = collided
        self.last_transition_frame = self._get_frame()
        self._total_reward += reward
        self.current_epsilon = effective_epsilon

        # Track action history
        self.action_history.append((action, reward))
        if len(self.action_history) > self.max_action_history:
            self.action_history.pop(0)

        # Clean up temporary state
        self._pre_collision_state = None
        self._pre_collision_action = None
        self._pre_collision_epsilon = None

    def _add_experience(
        self,
        state: torch.Tensor,
        action: int,
        reward: float,
        next_state: Optional[torch.Tensor],
        done: bool,
        next_action_mask: Optional[torch.Tensor] = None,
        next_action_mask_mode: int = MASK_MODE_LEGACY_ADVISORY,
    ):
        """Add experience to the shared replay buffer without training.

        Args:
            state: Current state tensor
            action: Action taken
            reward: Reward received
            next_state: Next state tensor (None if terminal)
            done: Whether the episode ended
            next_action_mask: Optional valid-action mask for next_state
        """
        if state is None:
            return
        if (
            self.policy is None
            or not getattr(self.policy, "training", True)
            or getattr(self.policy, "memory", None) is None
        ):
            return

        from src.utils import ensure_tensor_on_device

        state_tensor = ensure_tensor_on_device(state, self.policy.device)
        if next_state is None:
            next_state_tensor = torch.zeros_like(state_tensor)
            done = True
        else:
            next_state_tensor = ensure_tensor_on_device(next_state, self.policy.device)

        self.policy.memory.add(
            state_tensor,
            action,
            reward,
            next_state_tensor,
            done,
            priority=None,
            stream_id=self.id,
            next_action_mask=next_action_mask,
            next_action_mask_mode=next_action_mask_mode,
        )
        self.policy.total_reward += reward

    def flush_pending_experience(self):
        """Flush live-episode replay tails before resetting the snake."""
        if (
            self.policy is None
            or not getattr(self.policy, "training", True)
            or getattr(self.policy, "memory", None) is None
        ):
            return

        if hasattr(self.policy.memory, "flush_n_step_buffer"):
            self.policy.memory.flush_n_step_buffer(self.id)

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def total_reward(self) -> float:
        """Get total accumulated reward."""
        return self._total_reward

    # =========================================================================
    # Lifecycle Methods
    # =========================================================================

    def die(self):
        """Handle snake death."""
        super().die()

    def invalidate_selection_cache(self) -> None:
        """Drop the carried selection state/mask captured last frame.

        Called by GameState when the world changes outside the per-frame
        contract — e.g. another snake respawns between this snake's
        compute_reward_and_train() (frame t) and its next action selection
        (frame t+1). The carried state and safe-action mask were computed in a
        world without the respawned snake, so update() must fall back to a
        fresh get_state()/_get_safe_actions() rebuild for that frame.
        """
        self._carried_selection = None

    def respawn(self, new_pos: Tuple[int, int]):
        """Handle snake respawn with AI-specific cleanup."""
        super().respawn(new_pos)
        self._total_reward = 0
        self.action_history = []
        self.last_q_values = None
        self.last_state = None
        self.last_action = None
        self.last_reward = 0.0
        self.last_next_state = None
        self.last_next_action_mask = None
        self.last_next_action_mask_semantics = None
        self.current_action_mask = None
        self.current_action_mask_semantics = None
        self.current_legal_action_mask = None
        self.current_advisory_action_mask = None
        self.last_done = False
        self.last_transition_frame = None
        self._carried_selection = None

    def soft_reset(self, new_pos: Tuple[int, int]):
        """Reset snake position for new episode WITHOUT destroying policy or buffer.

        Unlike cleanup() which wipes the policy and replay buffer, this method
        preserves all learned state so training can accumulate across episodes.

        Args:
            new_pos: New starting position
        """
        self.flush_pending_experience()

        # Reset snake physical state (mirrors Snake.respawn)
        self.segments = [new_pos]
        self.direction = (1, 0)
        self.is_alive = True
        self.length = 1
        self._reward_prev_length = 1
        self.respawn_timer = 0
        self.frames_since_food = 0
        self._prev_nearest_enemy_dist = float("inf")
        self._prev_nearest_enemy_id = None
        self.is_boosting = False
        self.boost_frames = 0
        self.last_move_positions = []

        # Reset episode tracking (NOT the policy or buffer)
        self._total_reward = 0
        self.action_history = []
        self.last_q_values = None
        self.last_state = None
        self.last_action = None
        self.last_reward = 0.0
        self.last_next_state = None
        self.last_next_action_mask = None
        self.last_next_action_mask_semantics = None
        self.current_action_mask = None
        self.current_action_mask_semantics = None
        self.current_legal_action_mask = None
        self.current_advisory_action_mask = None
        self.last_done = False
        self.last_transition_frame = None
        self._carried_selection = None

        # Reset this snake's pending n-step stream between episodes to prevent
        # stale transitions while preserving other snakes' active streams.
        if hasattr(self, "policy") and self.policy is not None:
            if hasattr(self.policy, "memory") and hasattr(
                self.policy.memory, "reset_n_step_buffer"
            ):
                self.policy.memory.reset_n_step_buffer(self.id)

    def cleanup(self):
        """Release resources and clear memory.

        In parameter-sharing mode, only actor_id=0 cleans up the shared
        policy (buffer, networks). Other actors just release their reference.
        """
        if hasattr(self, "policy") and self.policy is not None:
            # Only the primary actor (actor_id=0) cleans up the shared policy
            if self.actor_id == 0:
                # Inference policies have no replay buffer (memory is None).
                if getattr(self.policy, "memory", None) is not None:
                    self.policy.memory.clear()
                if hasattr(self.policy, "cleanup"):
                    self.policy.cleanup()
            self.policy = None  # Release reference for garbage collection

        if hasattr(self, "checkpoint_manager"):
            self.checkpoint_manager = None  # Release reference

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.segments.clear()
        self.last_state = None
        self.last_action = None
        self.last_transition_frame = None
        self.action_history = []
        self.last_q_values = None
        self._carried_selection = None

    # =========================================================================
    # Checkpoint Management
    # =========================================================================

    def save_state(self, filepath: str):
        """Save snake state using CheckpointManager."""
        path = Path(filepath)
        filename = path.name

        policy_state = self.policy.get_state_dict()
        metadata = {
            **policy_state,
            "episode_reward": self._total_reward,
            "memories": self.policy.get_all_memories(),
            "frame": self._get_frame(),
        }

        manager = self.checkpoint_manager
        if path.parent != Path("."):
            manager = CheckpointManager(str(path.parent), verbose=self.checkpoint_manager.verbose)
        manager.save_checkpoint_dict(metadata, filename)

    def load_state(self, filepath: str, resume_mode: str = "weights-only") -> bool:
        """Load policy weights or verified optimizer continuation into a fresh world."""
        path = Path(filepath)
        filename = path.name
        manager = self.checkpoint_manager
        if path.parent != Path("."):
            manager = CheckpointManager(str(path.parent), verbose=self.checkpoint_manager.verbose)

        try:
            from src.training.resume_lineage import load_checkpoint_snapshot

            checkpoint, parent = load_checkpoint_snapshot(
                manager.checkpoint_dir / filename, map_location=self.device
            )

            if not checkpoint:
                return False

            # Verify policy type matches
            checkpoint_policy = checkpoint.get("policy_type", "apex")
            if checkpoint_policy != self.policy_type:
                print(
                    "Policy type mismatch: "
                    f"checkpoint is {checkpoint_policy}, snake is {self.policy_type}"
                )
                return False

            self.policy.load_state_dict(checkpoint, resume_mode=resume_mode)
            self.policy._resume_parent = {**parent, "resume_mode": resume_mode}
            self._total_reward = 0.0
            # Both modes start fresh episodes/replay; source memories and frame
            # are archival data, never an implicit training-data import.

            return True

        except Exception as e:
            if self.checkpoint_manager.verbose:
                print(f"Failed to load checkpoint: {e}")
            return False

    # =========================================================================
    # Visualization Helpers
    # =========================================================================

    def get_q_values(self) -> Optional[List[float]]:
        """Get current Q-values for all actions."""
        if self.last_q_values is not None:
            return self.last_q_values

        if self.last_state is None:
            return None

        try:
            with torch.no_grad():
                if hasattr(self.policy, "dqn"):
                    q_values = self.policy.dqn(self.last_state.unsqueeze(0)).squeeze()
                elif hasattr(self.policy, "trainer") and hasattr(self.policy.trainer, "dqn"):
                    q_values = self.policy.trainer.dqn(self.last_state.unsqueeze(0)).squeeze()
                else:
                    return None
                return q_values.cpu().numpy().tolist()
        except Exception:
            return None

    def get_action_history(self) -> List[Tuple[int, float]]:
        """Get recent action history for visualization."""
        return list(self.action_history)
