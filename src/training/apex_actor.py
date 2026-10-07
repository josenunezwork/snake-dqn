"""
Ape-X DQN Distributed Actor Component.

Implements the actor component for Ape-X (Distributed Prioritized Experience Replay)
architecture. Each actor runs in a separate process, generates experiences using its
own epsilon value, calculates TD errors for prioritization, and sends experiences
to a shared replay buffer via ActorBufferClient.

Reference: Horgan et al., "Distributed Prioritized Experience Replay" (2018)

Key Features:
- Runs in separate process using torch.multiprocessing
- Diverse exploration via actor-specific epsilon values
- Configurable insert priorities (actor_priority_mode): "max"-priority inserts
  (default; no actor-side forwards) or legacy local TD-error estimates ("td")
- Periodic weight synchronization from learner
- Sends experiences to BufferProcess via ActorBufferClient (IPC)

Epsilon Formula (from Ape-X paper):
    epsilon_i = epsilon^(1 + i/(N-1) * alpha)
    where alpha=7, i=actor_index, N=num_actors
"""

import queue
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Set, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
from torch.multiprocessing import Queue

from src.core.game_config import GameConfig, StateIndices
from src.core.seeding import derive_seed, initialize_run_seed
from src.game.game_state import GameState
from src.game.sight_features import SIGHT_FEATURE_COUNT
from src.model.apex_network import ApexNetwork
from src.model.inference_agent import InferenceAgent
from src.training.action_mask import has_valid_actions, mask_invalid_q_values
from src.training.apex_buffer import ActorBufferClient, BufferProcess
from src.training.apex_runtime import SharedActorProgress, SharedEnvironmentFrameBudget
from src.training.base_buffer import compute_priority
from src.training.td_targets import (
    MASK_MODE_DATASET_VECTOR_ADVISORY_V1,
    MASK_MODE_LEGACY_ADVISORY,
    MASK_MODE_RASTER_RESOLVED_V3,
    MASK_MODE_TERMINAL_NO_SUCCESSOR,
    resolve_bootstrap_action_masks,
    validate_mask_mode,
)
from src.utils.tensor_utils import ensure_tensor_on_device, tensor_to_numpy

ACTION_DANGER_COLLISION_THRESHOLD = 1.0
DEFAULT_ACTOR_BOOST_EXPLORATION_RATE = 0.25
DEFAULT_ACTOR_DANGER_EXPLORATION_RATE = 0.0

# Actor-side priority modes for new transitions:
# - "max": insert with the buffer's current max priority (no actor-side
#   forwards). Actors hold identical local/target weights, so their TD
#   estimate barely differs from max-priority insertion that the learner
#   corrects on first sample anyway; skipping it removes 3 batch-1 forwards
#   per transition from the actor hot path. Default.
# - "td": legacy behavior — compute a local TD-error estimate per transition
#   (3 batch-1 forwards) and insert with the derived priority.
ACTOR_PRIORITY_MODES = ("max", "td")
MASK_SEMANTICS_TO_MODE = {
    "legacy_advisory": MASK_MODE_LEGACY_ADVISORY,
    "raster_resolved_v3": MASK_MODE_RASTER_RESOLVED_V3,
    "terminal_no_successor": MASK_MODE_TERMINAL_NO_SUCCESSOR,
    "dataset_vector_advisory_v1": MASK_MODE_DATASET_VECTOR_ADVISORY_V1,
}


def mask_semantics_to_mode(semantics: Optional[str]) -> int:
    """Translate the serving producer's explicit semantic tag to replay mode."""
    if semantics is None:
        return MASK_MODE_LEGACY_ADVISORY
    try:
        return MASK_SEMANTICS_TO_MODE[semantics]
    except KeyError as exc:
        raise ValueError(f"unknown next_action_mask semantics: {semantics!r}") from exc


def _resolve_actor_priority_mode(value: Optional[str]) -> str:
    """Return a validated actor priority mode ("max" or "td").

    Args:
        value: Explicit mode, or None to use the config-driven default
            (GameConfig.APEX_ACTOR_PRIORITY_MODE, i.e. the
            ``apex.actor_priority_mode`` YAML knob; defaults to "max").

    Returns:
        The resolved mode string.

    Raises:
        ValueError: If the mode is not one of ACTOR_PRIORITY_MODES.
    """
    if value is None:
        value = GameConfig.APEX_ACTOR_PRIORITY_MODE
    mode = str(value).lower()
    if mode not in ACTOR_PRIORITY_MODES:
        raise ValueError(
            f"actor_priority_mode must be one of {ACTOR_PRIORITY_MODES}, got {value!r}"
        )
    return mode


def _resolve_opponent_pool_dir(value: Optional[str]) -> Optional[str]:
    """Return the opponent pool directory, or None for pure mirror self-play.

    Args:
        value: Explicit directory, or None to use the config-driven default
            (GameConfig.APEX_OPPONENT_POOL_DIR, i.e. the
            ``apex.opponent_pool_dir`` YAML knob; defaults to None).

    Returns:
        A non-empty directory string, or None when the pool is disabled.
    """
    if value is None:
        value = GameConfig.APEX_OPPONENT_POOL_DIR
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _resolve_pool_latest_fraction(value: Optional[float]) -> float:
    """Return a validated latest-policy slot probability in [0, 1].

    Args:
        value: Explicit fraction, or None to use the config-driven default
            (GameConfig.APEX_POOL_LATEST_FRACTION, i.e. the
            ``apex.pool_latest_fraction`` YAML knob; defaults to 0.8).

    Returns:
        The resolved fraction.

    Raises:
        ValueError: If the fraction is not finite or outside [0, 1].
    """
    if value is None:
        value = GameConfig.APEX_POOL_LATEST_FRACTION
    fraction = float(value)
    if not np.isfinite(fraction) or fraction < 0.0 or fraction > 1.0:
        raise ValueError(f"pool_latest_fraction must be finite and in [0, 1], got {value!r}")
    return fraction


class FrozenOpponentPolicy:
    """Forward-only opponent policy driving a non-hero snake slot.

    Wraps an :class:`InferenceAgent` loaded from a pool checkpoint so it can
    drive an ``AISnake`` through the standard ``update()`` path (which reads
    ``policy.dqn`` for greedy Q-values). Exposes only the policy surface the
    snake touches, and is tagged ``is_frozen_opponent`` so the actor's weight
    syncs and replay collection skip it: frozen-driven snakes never receive
    latest weights and never contribute transitions to the replay buffer.
    """

    is_frozen_opponent = True

    def __init__(self, agent: InferenceAgent, checkpoint_path: str) -> None:
        """Wrap a loaded inference agent.

        Args:
            agent: Forward-only agent holding the frozen network.
            checkpoint_path: Source checkpoint path (for logging/provenance).
        """
        self.agent = agent
        self.checkpoint_path = checkpoint_path
        self.dqn = agent.network
        self.device = agent.device
        self.epsilon = 0.0
        self.training = False
        self.memory = None
        self.total_reward = 0.0

    def select_action(self, state, action_mask=None) -> int:
        """Return the frozen network's greedy (optionally masked) action."""
        return self.agent.act(state, action_mask=action_mask)


def _clamp_actor_exploration_rate(value: float, name: str) -> float:
    """Return a finite actor exploration probability in [0, 1]."""
    rate = float(value)
    if not np.isfinite(rate) or rate < 0.0 or rate > 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return rate


def _resolve_positive_actor_environment_value(value: float, name: str) -> float:
    """Return a finite positive actor environment shaping value."""
    resolved = float(value)
    if not np.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return resolved


def _resolve_positive_actor_environment_count(value: int, name: str) -> int:
    """Return a positive actor environment count without silent clamping."""
    try:
        resolved = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be positive") from exc
    if resolved <= 0:
        raise ValueError(f"{name} must be positive")
    return resolved


@dataclass
class Experience:
    """Single experience tuple for Ape-X replay (numpy-based)."""

    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    bootstrap_steps: int
    # Pre-computed TD error for prioritization ("td" mode); None in "max"
    # priority mode, which requests a max-priority insert from the buffer.
    td_error: Optional[float]
    next_action_mask: Optional[np.ndarray] = None
    next_action_mask_mode: int = MASK_MODE_LEGACY_ADVISORY


def compute_actor_epsilon(
    actor_index: int, num_actors: int, base_epsilon: float = 0.4, alpha: float = 7.0
) -> float:
    """
    Compute epsilon for a specific actor using the Ape-X formula.

    From the Ape-X paper:
        epsilon_i = epsilon^(1 + i/(N-1) * alpha)

    This creates a range of epsilons where:
        - Actor 0 has the highest epsilon (most exploration)
        - Actor N-1 has the lowest epsilon (most exploitation)

    Args:
        actor_index: Index of this actor (0 to num_actors-1)
        num_actors: Total number of actors
        base_epsilon: Base epsilon value (default 0.4 from paper)
        alpha: Epsilon exponent factor (default 7 from paper)

    Returns:
        Epsilon value for this actor
    """
    if num_actors == 1:
        return base_epsilon

    exponent = 1.0 + (actor_index / (num_actors - 1)) * alpha
    return base_epsilon**exponent


def _to_numpy(t) -> np.ndarray:
    """Convert a tensor or array-like to numpy float32.

    Wraps tensor_to_numpy with an explicit float32 cast, which is required
    for the buffer process IPC protocol.
    """
    return tensor_to_numpy(t).astype(np.float32)


def _to_bool_numpy(t) -> np.ndarray:
    """Convert a tensor or array-like mask to numpy bool for IPC."""
    return tensor_to_numpy(t).astype(np.bool_)


def _current_action_invalid_from_state(state: np.ndarray, action: int) -> Tuple[bool, bool, bool]:
    """Return whether compact state features prove the stored action invalid.

    This mirrors replay-audit semantics: normal actions are invalid when their
    per-action danger feature is collision-high, and boost actions are invalid
    when boost is unavailable or their base direction is already dangerous.
    """
    state_array = np.asarray(state, dtype=np.float32).reshape(-1)
    if state_array.shape[0] <= StateIndices.BOOST_AVAILABLE:
        return False, False, False
    if action < 0 or action >= GameConfig.OUTPUT_SIZE:
        return True, False, False

    relative_action = action % 3
    danger_start = StateIndices.PER_ACTION_DANGER_START
    danger_value = float(state_array[danger_start + relative_action])
    normal_invalid = (
        not np.isfinite(danger_value) or danger_value >= ACTION_DANGER_COLLISION_THRESHOLD
    )
    if action < 3:
        return normal_invalid, normal_invalid, False

    boost_available = float(state_array[StateIndices.BOOST_AVAILABLE]) >= 0.5
    boost_invalid = (not boost_available) or normal_invalid
    return boost_invalid, False, boost_invalid


class ApexActor(mp.Process):
    """
    Ape-X Actor Process.

    Each actor independently:
    1. Runs its own game environment
    2. Lets the snake's internal policy handle action selection (with overridden epsilon)
    3. Computes TD errors locally for prioritization
    4. Sends experiences to the shared buffer via ActorBufferClient
    5. Periodically syncs network weights from the learner

    Attributes:
        actor_id: Unique identifier for this actor
        epsilon: Actor-specific exploration rate
        buffer_client: Client for sending experiences to the shared buffer
        weight_queue: Queue to receive updated weights from learner
    """

    def __init__(
        self,
        actor_id: int,
        num_actors: int,
        shared_network: ApexNetwork,
        buffer_client: ActorBufferClient,
        weight_queue: Queue,
        stats_queue: Queue,
        stop_event: mp.Event,
        # Hyperparameters
        gamma: float = 0.99,
        n_step: int = 3,
        base_epsilon: float = 0.4,
        epsilon_alpha: float = 7.0,
        alpha: float = 0.6,
        priority_eps: float = 1e-6,
        batch_send_size: int = 100,
        weight_sync_interval: int = 400,
        env_num_snakes: Optional[int] = None,
        env_board_scale: Optional[float] = None,
        env_food_multiplier: Optional[float] = None,
        boost_exploration_rate: float = DEFAULT_ACTOR_BOOST_EXPLORATION_RATE,
        danger_exploration_rate: float = DEFAULT_ACTOR_DANGER_EXPLORATION_RATE,
        max_episodes: Optional[int] = None,
        log_interval: int = 100,
        actor_priority_mode: Optional[str] = None,
        opponent_pool_dir: Optional[str] = None,
        pool_latest_fraction: Optional[float] = None,
        config_path: Optional[str] = None,
        progress_report_interval_frames: int = 8,
        shared_progress: Optional[SharedActorProgress] = None,
        environment_frame_budget: Optional[SharedEnvironmentFrameBudget] = None,
        base_seed: Optional[int] = None,
        gate_world: Optional[Mapping[str, Any]] = None,
    ):
        """
        Initialize Ape-X Actor.

        Args:
            actor_id: Unique ID for this actor (0 to num_actors-1)
            num_actors: Total number of actors
            shared_network: Shared network for initial weight sync
            buffer_client: ActorBufferClient for sending experiences to buffer
            weight_queue: Queue to receive weight updates
            stats_queue: Queue to send statistics to coordinator
            stop_event: Event to signal actor shutdown
            gamma: Discount factor
            n_step: N-step returns length
            base_epsilon: Base epsilon for actor epsilon calculation
            epsilon_alpha: Alpha parameter for epsilon calculation
            alpha: Priority exponent for TD error → priority conversion
            priority_eps: Small constant to prevent zero priorities
            batch_send_size: Number of experiences to batch before sending
            weight_sync_interval: Sync weights every N steps
            env_num_snakes: Number of snakes in each actor environment. Defaults
                to GameConfig.APEX_ACTOR_ENV_NUM_SNAKES for terminal-rich replay.
            env_board_scale: Actor arena width/height multiplier. Defaults to
                GameConfig.APEX_ACTOR_BOARD_SCALE.
            env_food_multiplier: Actor food-count multiplier. Defaults to
                GameConfig.APEX_ACTOR_FOOD_MULTIPLIER.
            boost_exploration_rate: Probability that random exploration samples a
                simulator-safe boost action when one is available.
            danger_exploration_rate: Probability that random exploration samples a
                known-unsafe legal action when one is available, preserving terminal
                collision examples in distributed replay.
            max_episodes: Maximum episodes to run (None = unlimited)
            log_interval: Log stats every N episodes
            actor_priority_mode: "max" (insert with the buffer's max priority,
                skipping actor-side TD forwards) or "td" (legacy local TD-error
                priorities). None uses GameConfig.APEX_ACTOR_PRIORITY_MODE
                (the ``apex.actor_priority_mode`` YAML knob; default "max").
            opponent_pool_dir: Directory of frozen opponent checkpoints for
                pool self-play (blueprint §3.3). None uses
                GameConfig.APEX_OPPONENT_POOL_DIR (default None = pure mirror
                self-play, the legacy behavior).
            pool_latest_fraction: Per-episode probability that each non-hero
                snake slot runs the shared latest policy instead of a frozen
                pool checkpoint. None uses GameConfig.APEX_POOL_LATEST_FRACTION
                (default 0.8). The hero slot always runs the latest policy.
            progress_report_interval_frames: Maximum actor frames between
                heartbeat/counter reports, which bounds frame-budget in-flight work.
            shared_progress: Lossless latest actor telemetry used by the coordinator.
            environment_frame_budget: Shared pre-step reservation budget.
            gate_world: Opt-in (default None = the training arena above) gate-world
                spec mapping (:class:`src.training.gate_world.GateWorldSpec`): play the
                promotion-v2 deployment world (full board, frozen pool opponents that
                respawn, terminal hero, optional v8 veto with veto-routed exploration)
                and push only the hero's transitions. ``env_*`` and opponent-pool
                arguments are ignored in this mode.
        """
        super(ApexActor, self).__init__()

        self.actor_id = actor_id
        self.num_actors = num_actors
        self.shared_network = shared_network
        self.buffer_client = buffer_client
        self.weight_queue = weight_queue
        self.stats_queue = stats_queue
        self.stop_event = stop_event

        # Hyperparameters
        self.gamma = gamma
        self.n_step = n_step
        self.alpha = alpha
        self.priority_eps = priority_eps
        self.batch_send_size = batch_send_size
        self.weight_sync_interval = max(1, int(weight_sync_interval))
        self.env_num_snakes = _resolve_positive_actor_environment_count(
            env_num_snakes if env_num_snakes is not None else GameConfig.APEX_ACTOR_ENV_NUM_SNAKES,
            "env_num_snakes",
        )
        self.env_board_scale = _resolve_positive_actor_environment_value(
            env_board_scale if env_board_scale is not None else GameConfig.APEX_ACTOR_BOARD_SCALE,
            "env_board_scale",
        )
        self.env_food_multiplier = _resolve_positive_actor_environment_value(
            (
                env_food_multiplier
                if env_food_multiplier is not None
                else GameConfig.APEX_ACTOR_FOOD_MULTIPLIER
            ),
            "env_food_multiplier",
        )
        self.boost_exploration_rate = _clamp_actor_exploration_rate(
            boost_exploration_rate,
            "boost_exploration_rate",
        )
        self.danger_exploration_rate = _clamp_actor_exploration_rate(
            danger_exploration_rate,
            "danger_exploration_rate",
        )
        self.max_episodes = max_episodes
        self.log_interval = log_interval
        # YAML config path, re-initialized inside run() so this spawned process
        # sees the same GameConfig (INPUT_SIZE, USE_FREE_SPACE, MECHANICS_VERSION,
        # REWARD_VERSION, ...) as the main process. Under the "spawn" start method
        # the module-level config singleton does NOT cross the process boundary.
        self.config_path = config_path
        self.actor_priority_mode = _resolve_actor_priority_mode(actor_priority_mode)
        self.opponent_pool_dir = _resolve_opponent_pool_dir(opponent_pool_dir)
        self.pool_latest_fraction = _resolve_pool_latest_fraction(pool_latest_fraction)
        # Opponent-pool bookkeeping. Checkpoint paths are scanned in run()
        # (child process); frozen policies are cached per checkpoint path.
        self._pool_checkpoint_paths: List[str] = []
        self._frozen_policies: Dict[str, FrozenOpponentPolicy] = {}
        self._latest_policy: Optional[object] = None
        self._episode_frozen_snake_ids: Set[int] = set()
        self._episode_frozen_opponent_count = 0
        self.pool_assigned_latest_slot_count = 0
        self.pool_assigned_frozen_slot_count = 0
        # Realized opponent-exposure mix: collected transitions keyed by the
        # number of frozen opponents present in their episode.
        self.collected_count_by_frozen_opponents: Dict[int, int] = {}
        self.sent_experience_count = 0
        self.sent_terminal_count = 0
        self.sent_exact_mask_count = 0
        self.sent_mask_present_count = 0
        self.sent_boost_action_count = 0
        self.sent_positive_reward_count = 0
        self.sent_zero_reward_count = 0
        self.sent_negative_reward_count = 0
        self.sent_multistep_count = 0
        self.sent_invalid_current_action_count = 0
        self.sent_invalid_current_normal_action_count = 0
        self.sent_invalid_current_boost_action_count = 0
        self.sent_nonterminal_count = 0
        self.sent_nonterminal_exact_mask_count = 0
        self.sent_nonterminal_trapped_next_count = 0
        self.dropped_missing_next_state_count = 0
        self.sent_action_counts = [0 for _ in range(GameConfig.OUTPUT_SIZE)]
        # The coordinator uses these process-local values to distinguish a live
        # actor that is making progress from one that has silently stalled.
        self.policy_version = 0
        self.last_applied_learner_version = 0
        self._last_heartbeat_monotonic = 0.0
        self.heartbeat_interval_seconds = 1.0
        self.progress_report_interval_frames = max(1, int(progress_report_interval_frames))
        self.shared_progress = shared_progress
        self.environment_frame_budget = environment_frame_budget
        self.base_seed = base_seed
        self.agent_transition_count = 0
        # Opt-in gate-world mode (validated here, in the parent, so a bad spec fails
        # before any process starts).
        self.gate_world_spec = None
        if gate_world is not None:
            from src.training.gate_world import GateWorldSpec, empty_gate_stats

            self.gate_world_spec = GateWorldSpec.from_mapping(gate_world)
            self.gate_stats: Dict[str, Any] = empty_gate_stats(
                mix_sampled=self.gate_world_spec.roster_mode == "mix_sampled"
            )
        self._gate_runner = None
        self._gate_hero_policy = None

        # Compute actor-specific epsilon using Ape-X formula
        self.epsilon = compute_actor_epsilon(actor_id, num_actors, base_epsilon, epsilon_alpha)

        # Will be initialized in run() (after process fork)
        self.local_network: Optional[ApexNetwork] = None
        self.target_network: Optional[ApexNetwork] = None
        self.device: Optional[torch.device] = None
        self.env: Optional[GameState] = None

    def _get_replay_snakes(self) -> List[object]:
        """Return AI-like snakes that expose actor replay transition fields."""
        if not self.env:
            return []
        return [
            snake
            for snake in self.env.snakes
            if hasattr(snake, "last_state") and hasattr(snake, "last_action")
        ]

    def _initialize_runtime(self) -> None:
        """Config, RNG streams, local networks and the environment (start of ``run``).

        Split out of :meth:`run` unchanged so an in-process caller (the FRP-v2
        gate-world fidelity checks) can prepare an actor without its main loop.
        """
        # Re-initialize the config in this spawned process. Under the "spawn"
        # start method the child does NOT inherit the main process's mutated
        # config singleton, so without this GameConfig falls back to defaults
        # (58-D, free-space off, mechanics v1) and diverges from the run's config.
        if self.config_path:
            from src.core.config_loader import load_and_initialize_config

            load_and_initialize_config(self.config_path)

        # A coordinator passes its resolved run seed.  Direct actor use still
        # resolves entropy exactly once, never from wall-clock time.
        if self.base_seed is None:
            self.base_seed = initialize_run_seed().effective_seed
        seed = derive_seed(self.base_seed, f"apex/actor/{self.actor_id}")
        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed % 2**32)

        # Initialize device (CPU for actors to save GPU for learner)
        self.device = torch.device("cpu")

        # Create local network (a copy of the shared network). Size it from the
        # shared network's own dimensions, NOT GameConfig: under the "spawn" start
        # method this actor process re-imports modules fresh, so GameConfig falls
        # back to defaults (58-D) and would mismatch a 61-D free-space shared
        # network on the first weight sync. The local net is a copy of the shared
        # net by definition, so mirror its shape.
        net_input = getattr(self.shared_network, "input_size", GameConfig.INPUT_SIZE)
        net_hidden = getattr(self.shared_network, "hidden_size", GameConfig.HIDDEN_SIZE)
        net_output = getattr(self.shared_network, "output_size", GameConfig.OUTPUT_SIZE)
        self.local_network = ApexNetwork(net_input, net_hidden, net_output).to(self.device)

        # Create target network for TD error calculation
        self.target_network = ApexNetwork(net_input, net_hidden, net_output).to(self.device)

        # Sync initial weights from shared network
        self._sync_weights_from_shared()

        if self.gate_world_spec is not None:
            # Opt-in gate world: episodes are built per reset (gate_world.py).
            self._init_gate_world(net_input, net_hidden, net_output)
        else:
            # Create the actor replay environment. The default is deliberately
            # collision-dense so distributed replay carries terminal examples.
            self.env = GameState(
                headless=True,
                num_snakes=self.env_num_snakes,
                board_scale=self.env_board_scale,
                food_multiplier=self.env_food_multiplier,
            )

            # Override the snake's epsilon with this actor's epsilon
            self._override_snake_epsilon()

            # Sync local network weights into the snake's policy
            self._sync_snake_policy_weights()

            # Scan the opponent pool once at startup (child process). An empty or
            # missing pool falls back to pure mirror self-play.
            self._pool_checkpoint_paths = self._scan_opponent_pool()

        if self.gate_world_spec is not None:
            gate = self.gate_world_spec
            print(
                f"[Actor {self.actor_id}] Started (gate world) | epsilon={self.epsilon:.4f} | "
                f"horizon={gate.horizon} | veto={gate.veto}(lambda={gate.veto_lambda}) | "
                f"explore_through_veto={gate.explore_through_veto}"
                f"({gate.explore_filter}) | "
                f"world stream={gate.seed_domain}/{gate.purpose_for(self.actor_id)}"
            )
            return
        print(
            f"[Actor {self.actor_id}] Started | epsilon={self.epsilon:.4f} | "
            f"env_snakes={self.env_num_snakes} | "
            f"board_scale={self.env_board_scale:.2f} | "
            f"food_multiplier={self.env_food_multiplier:.2f} | "
            f"boost_explore={self.boost_exploration_rate:.2f} | "
            f"danger_explore={self.danger_exploration_rate:.2f} | "
            f"opponent_pool={len(self._pool_checkpoint_paths)} ckpts | "
            f"pool_latest_fraction={self.pool_latest_fraction:.2f}"
        )

    def run(self) -> None:
        """Main actor loop - runs in separate process."""
        self._initialize_runtime()

        # Training loop
        episode = 0
        total_steps = 0
        experience_buffer: List[Experience] = []
        rewards_history = deque(maxlen=100)

        try:
            while not self.stop_event.is_set():
                # Check episode limit
                if self.max_episodes is not None and episode >= self.max_episodes:
                    break

                # Check for weight updates
                self._check_weight_queue()

                # Run one episode
                episode_reward, episode_steps, experiences = self._run_episode(
                    stream_to_buffer=True,
                    total_steps_before_episode=total_steps,
                )

                # Add experiences to buffer
                experience_buffer.extend(experiences)
                total_steps += episode_steps
                rewards_history.append(episode_reward)
                episode += 1

                # Send batched experiences when buffer is full
                while len(experience_buffer) >= self.batch_send_size:
                    batch_size = self.batch_send_size
                    batch = experience_buffer[:batch_size]
                    experience_buffer = experience_buffer[batch_size:]
                    self._send_experience_batch(batch)

                # Periodic weight sync.
                #
                # NOTE: This post-episode check is effectively dead/redundant.
                # ``total_steps`` advances by a variable ``episode_steps`` amount
                # each iteration, so ``total_steps % weight_sync_interval == 0``
                # almost never aligns to a multiple of the interval. Weight syncs
                # already happen reliably elsewhere: at the top of the loop
                # (``_check_weight_queue`` before each episode) and inside
                # ``_run_episode`` every ``weight_sync_interval`` env steps. It is
                # kept as a harmless best-effort backstop; removing it would not
                # change sync behavior.
                if total_steps % self.weight_sync_interval == 0:
                    self._check_weight_queue()

                # Logging
                if episode % self.log_interval == 0:
                    avg_reward = np.mean(rewards_history) if rewards_history else 0
                    self._send_stats(episode, avg_reward, total_steps)
                    print(
                        f"[Actor {self.actor_id}] Episode {episode} | "
                        f"Avg Reward: {avg_reward:.2f} | Steps: {total_steps}"
                    )
                elif (
                    time.monotonic() - self._last_heartbeat_monotonic
                    >= self.heartbeat_interval_seconds
                ):
                    self._send_stats(episode, float(np.mean(rewards_history)), total_steps)

            # Send remaining experiences
            if experience_buffer:
                self._send_experience_batch(experience_buffer)

        except KeyboardInterrupt:
            pass
        finally:
            # Flush any buffered experiences in the client.
            #
            # NOTE: For actors this is currently a no-op. The actor send path
            # (``_send_experience_batch`` -> ``ActorBufferClient.add_batch``)
            # enqueues each batch to the IPC queue immediately and never uses the
            # client's ``_local_buffer``, so there is nothing buffered to flush
            # here. The call is kept defensively in case a future code path
            # routes actor experiences through the buffered ``add()`` API. Do not
            # assume actor experiences are buffered client-side.
            self.buffer_client.flush()
            self._send_shutdown_stats(episode, rewards_history, total_steps)
            print(
                f"[Actor {self.actor_id}] Finished | " f"Episodes: {episode} | Steps: {total_steps}"
            )

    def _override_snake_epsilon(self) -> None:
        """Configure environment snakes for actor-only experience collection."""
        configured_policies = set()
        for snake in self._get_replay_snakes():
            if hasattr(snake, "actor_epsilon"):
                snake.actor_epsilon = self.epsilon
                snake.current_epsilon = self.epsilon
            if hasattr(snake, "boost_exploration_rate"):
                snake.boost_exploration_rate = self.boost_exploration_rate
            if hasattr(snake, "danger_exploration_rate"):
                snake.danger_exploration_rate = self.danger_exploration_rate

            # Ape-X actors should only collect and send experiences. The learner
            # owns optimization, so disable local replay writes/training in the
            # snake policy while keeping the network usable for action selection.
            policy = getattr(snake, "policy", None)
            policy_id = id(policy)
            if policy is not None and policy_id not in configured_policies:
                configured_policies.add(policy_id)
                policy.training = False
                if getattr(policy, "memory", None) is not None:
                    policy.memory.clear()

    def _sync_snake_policy_weights(self) -> None:
        """Sync local network weights into each actor policy network.

        Frozen opponent policies are skipped: their whole point is to keep the
        pool checkpoint's weights, so latest-weight syncs must not touch them.
        In gate-world mode only the hero policy is synced (the frozen opponents
        there are plain inference policies without the frozen marker).
        """
        if self.gate_world_spec is not None:
            if self._gate_hero_policy is not None:
                self._gate_hero_policy.dqn.load_state_dict(self.local_network.state_dict())
            return
        synced_policies = set()
        for snake in self._get_replay_snakes():
            policy = getattr(snake, "policy", None)
            policy_id = id(policy)
            if policy is None or policy_id in synced_policies or not hasattr(policy, "dqn"):
                continue
            if getattr(policy, "is_frozen_opponent", False):
                continue
            synced_policies.add(policy_id)
            policy.dqn.load_state_dict(self.local_network.state_dict())
            if hasattr(policy, "target_dqn"):
                policy.target_dqn.load_state_dict(self.target_network.state_dict())

    def _scan_opponent_pool(self) -> List[str]:
        """Return the sorted opponent-pool checkpoint paths (may be empty).

        Returns:
            Sorted list of ``.pth`` paths under ``opponent_pool_dir``; empty
            when the pool is disabled, missing, or contains no checkpoints
            (all of which fall back to pure mirror self-play).
        """
        if not self.opponent_pool_dir:
            return []
        pool_dir = Path(self.opponent_pool_dir)
        if not pool_dir.is_dir():
            print(
                f"[Actor {self.actor_id}] Opponent pool dir not found: {pool_dir} | "
                f"falling back to pure mirror self-play"
            )
            return []
        return sorted(str(path) for path in pool_dir.glob("*.pth"))

    def _get_frozen_policy(self, checkpoint_path: str) -> FrozenOpponentPolicy:
        """Return the cached frozen policy for a pool checkpoint, loading once.

        Args:
            checkpoint_path: Path to a pool ``.pth`` checkpoint.

        Returns:
            The cached :class:`FrozenOpponentPolicy` for that checkpoint.

        Raises:
            ValueError: If the checkpoint's input size does not match the
                configured state size (mixed 58-D/61-D pools are not runnable).
        """
        policy = self._frozen_policies.get(checkpoint_path)
        if policy is None:
            agent = InferenceAgent.from_checkpoint(checkpoint_path, device=torch.device("cpu"))
            # Sight runs (network.use_sight) keep 61-D opponents unchanged: the state
            # layout is per snake (src/game/sight_features.py), so their base width fits.
            allowed = {GameConfig.INPUT_SIZE}
            if GameConfig.USE_SIGHT:
                allowed.add(GameConfig.INPUT_SIZE - SIGHT_FEATURE_COUNT)
            if agent.input_size not in allowed:
                raise ValueError(
                    f"Opponent pool checkpoint {checkpoint_path} has input size "
                    f"{agent.input_size}, but this run uses {GameConfig.INPUT_SIZE}. "
                    f"Widen the pool checkpoints (see src/scripts/widen_input.py)."
                )
            policy = FrozenOpponentPolicy(agent, checkpoint_path)
            self._frozen_policies[checkpoint_path] = policy
        return policy

    @staticmethod
    def _snake_is_frozen(snake: object) -> bool:
        """Return whether a snake slot is driven by a frozen opponent policy."""
        return bool(getattr(getattr(snake, "policy", None), "is_frozen_opponent", False))

    @staticmethod
    def _set_snake_policy(snake: object, policy: object) -> None:
        """Install a policy on a snake slot and drop stale selection state."""
        snake.policy = policy
        if hasattr(snake, "ai"):
            snake.ai = policy  # Backward-compatibility alias kept in lockstep
        invalidate = getattr(snake, "invalidate_selection_cache", None)
        if callable(invalidate):
            invalidate()

    def _assign_episode_policies(self) -> None:
        """Assign latest/frozen policies to env snake slots for one episode.

        No-op (pure mirror self-play) when the opponent pool is empty. With a
        pool, the hero slot (first replay snake) always runs the shared latest
        policy; every other slot independently runs latest with
        p=pool_latest_fraction, otherwise a frozen policy loaded from a
        uniformly sampled pool checkpoint. Frozen slots play greedily
        (epsilon 0) and are excluded from replay collection.
        """
        self._episode_frozen_snake_ids = set()
        self._episode_frozen_opponent_count = 0
        if not self._pool_checkpoint_paths:
            return
        replay_snakes = self._get_replay_snakes()
        if not replay_snakes:
            return

        hero = replay_snakes[0]
        if self._latest_policy is None:
            # All snakes start on the shared latest policy, so the hero's
            # policy at first assignment IS the latest policy.
            self._latest_policy = getattr(hero, "policy", None)
        if self._latest_policy is None:
            return

        for snake in replay_snakes:
            is_hero = snake is hero
            if is_hero or np.random.random() < self.pool_latest_fraction:
                self._set_snake_policy(snake, self._latest_policy)
                if hasattr(snake, "actor_epsilon"):
                    snake.actor_epsilon = self.epsilon
                    snake.current_epsilon = self.epsilon
                if not is_hero:
                    self.pool_assigned_latest_slot_count += 1
            else:
                checkpoint_path = self._pool_checkpoint_paths[
                    int(np.random.randint(len(self._pool_checkpoint_paths)))
                ]
                self._set_snake_policy(snake, self._get_frozen_policy(checkpoint_path))
                if hasattr(snake, "actor_epsilon"):
                    snake.actor_epsilon = 0.0
                    snake.current_epsilon = 0.0
                self._episode_frozen_snake_ids.add(int(getattr(snake, "id", -1)))
                self.pool_assigned_frozen_slot_count += 1

        self._episode_frozen_opponent_count = len(self._episode_frozen_snake_ids)

    def _run_episode(
        self,
        stream_to_buffer: bool = False,
        total_steps_before_episode: int = 0,
    ) -> Tuple[float, int, List[Experience]]:
        """
        Run a single episode and collect experiences.

        The snake's internal policy handles action selection via env.update().
        We collect (state, action, reward, next_state, done) transitions from
        the snake's stored pre/post-collision data.

        Args:
            stream_to_buffer: Whether to send full actor batches during the
                episode instead of waiting for the whole episode to finish.
            total_steps_before_episode: Actor transition count before this
                episode, used only for bounded-progress telemetry.

        Returns:
            Tuple of (episode_reward, episode_steps, unsent experiences)
        """
        if self.gate_world_spec is not None:
            return self._run_gate_world_episode(
                stream_to_buffer=stream_to_buffer,
                total_steps_before_episode=total_steps_before_episode,
            )
        self.env.reset()

        # Ensure epsilon override persists across resets
        self._override_snake_epsilon()

        # Opponent-pool self-play: (re)assign latest/frozen policies per slot.
        # Runs after the epsilon override so frozen slots keep epsilon 0.
        self._assign_episode_policies()
        episode_frozen_opponents = self._episode_frozen_opponent_count

        episode_reward = 0.0
        episode_steps = 0
        experiences: List[Experience] = []

        # Separate n-step buffers prevent one snake's episode tail from
        # contaminating another snake's returns.
        n_step_buffers: Dict[int, deque] = {}

        def collect_experience(experience: Optional[Experience]) -> None:
            if experience is None:
                return
            experiences.append(experience)
            self.collected_count_by_frozen_opponents[episode_frozen_opponents] = (
                self.collected_count_by_frozen_opponents.get(episode_frozen_opponents, 0) + 1
            )
            if stream_to_buffer and len(experiences) >= self.batch_send_size:
                self._send_experience_batch(experiences)
                experiences.clear()

        max_frames = GameConfig.MAX_FRAMES

        while episode_steps < max_frames and not self.stop_event.is_set():
            if episode_steps > 0 and episode_steps % self.weight_sync_interval == 0:
                self._check_weight_queue()

            replay_snakes = self._get_replay_snakes()
            if not replay_snakes or not any(snake.is_alive for snake in replay_snakes):
                break

            # Let the game loop handle everything: action selection, movement,
            # food, collision detection, and reward. The snake's internal policy
            # uses our overridden epsilon for exploration.
            if (
                self.environment_frame_budget is not None
                and not self.environment_frame_budget.reserve_one()
            ):
                self.stop_event.set()
                break
            self.env.update(train_mode=True, learn=False)

            frame = getattr(self.env, "frame", None)
            for snake in self._get_replay_snakes():
                # Frozen-opponent slots exist to shape the hero's data, not to
                # generate it: their transitions never reach the replay buffer.
                if self._snake_is_frozen(snake):
                    continue

                # Collect only transitions produced by this update. Dead snakes
                # retain their last transition until respawn, so frame freshness
                # avoids duplicate terminal replay rows.
                if getattr(snake, "last_transition_frame", None) != frame:
                    continue

                self.agent_transition_count += 1

                pre_state = getattr(snake, "last_state", None)
                action = getattr(snake, "last_action", None)
                if pre_state is None or action is None:
                    continue

                reward = float(getattr(snake, "last_reward", 0.0))
                done = bool(getattr(snake, "last_done", not snake.is_alive))
                next_state = getattr(snake, "last_next_state", None)
                stream_id = getattr(snake, "id", None)
                if stream_id is None:
                    stream_id = len(n_step_buffers)
                stream_id = int(stream_id)
                n_step_buffer = n_step_buffers.setdefault(stream_id, deque(maxlen=self.n_step))

                n_step_buffer.append(
                    {
                        "state": pre_state,
                        "action": action,
                        "reward": reward,
                        "next_state": next_state,
                        "next_action_mask": getattr(snake, "last_next_action_mask", None),
                        "next_action_mask_mode": mask_semantics_to_mode(
                            getattr(snake, "last_next_action_mask_semantics", None)
                        ),
                        "done": done,
                    }
                )

                # Compute n-step experience when the stream is ready or ends.
                if len(n_step_buffer) == self.n_step or done:
                    experience = self._compute_n_step_experience(n_step_buffer)
                    collect_experience(experience)
                    n_step_buffer.popleft()

                # Flush terminal tails immediately so a respawn starts with a
                # clean stream while preserving short-episode transitions.
                if done:
                    while n_step_buffer:
                        experience = self._compute_n_step_experience(n_step_buffer)
                        collect_experience(experience)
                        n_step_buffer.popleft()

                episode_reward += reward
            episode_steps += 1
            if episode_steps % self.progress_report_interval_frames == 0:
                self._send_stats(
                    episode=0,
                    avg_reward=episode_reward,
                    total_steps=total_steps_before_episode + episode_steps,
                )

            # Mechanics-v2 population floor (blueprint §1.7): end the episode
            # once too few snakes remain, instead of farming lone-survivor
            # frames. The strict `is True` guard keeps environments without
            # the property (or mocks) on the legacy all-dead break above.
            if getattr(self.env, "population_floor_reached", False) is True:
                break

        # Process remaining live tails in each n-step buffer.
        for n_step_buffer in n_step_buffers.values():
            while len(n_step_buffer) > 0:
                experience = self._compute_n_step_experience(n_step_buffer)
                collect_experience(experience)
                n_step_buffer.popleft()

        return episode_reward, episode_steps, experiences

    # ------------------------------------------------------------------
    # Opt-in gate world (FRP-v2): deployment world, hero-only transitions
    # ------------------------------------------------------------------

    def _init_gate_world(self, net_input: int, net_hidden: int, net_output: int) -> None:
        """Build the hero policy (latest weights) and this actor's episode runner."""
        from src.training.apex_policy import ApexPolicy
        from src.training.gate_world import GateWorldRunner

        hero_policy = ApexPolicy(
            net_input, net_hidden, net_output, training=False, device=self.device
        )
        hero_policy.epsilon = 0.0
        hero_policy.dqn.load_state_dict(self.local_network.state_dict())
        hero_policy.dqn.eval()
        self._gate_hero_policy = hero_policy
        self._gate_runner = GateWorldRunner(self.gate_world_spec, self.actor_id, hero_policy)
        self.env = None

    def _gate_world_episode_counts(self, episode: Any) -> None:
        """Fold one finished episode's veto/explore counters into ``gate_stats``."""
        hero = episode.hero
        explore = getattr(hero, "explore_veto_counts", None) or {}
        for key, value in explore.items():
            self.gate_stats["explore"][key] = self.gate_stats["explore"].get(key, 0) + int(value)
        reasons = getattr(getattr(episode, "explore_filter", None), "reasons", None) or {}
        totals = self.gate_stats["explore"].setdefault("filter_reasons", {})
        for key, value in reasons.items():
            totals[key] = totals.get(key, 0) + int(value)
        veto = episode.veto
        if veto is not None:
            counters = veto.counters.to_dict()
            for key in ("decisions", "kept_base", "vetoes_applied", "fallback_no_spacious"):
                self.gate_stats["veto"][key] += int(counters.get(key, 0))
        self.gate_stats["seed_skips"] = int(self._gate_runner.seeds.skipped)

    def _gate_world_mix_counts(
        self, episode: Any, hero_frames: int, hero_died: bool, ended: str
    ) -> None:
        """Fold one finished mixed-roster episode into ``gate_stats["mix"]`` (no-op otherwise)."""
        mix = getattr(episode, "mix", None)
        if mix is None:
            return
        from src.training.gate_roster import empty_mix_stats

        block = self.gate_stats.setdefault("mix", empty_mix_stats())
        block["episodes"][mix] += 1
        block["hero_frames"][mix] += int(hero_frames)
        block["hero_deaths"][mix] += int(bool(hero_died))
        block["truncations"][mix] += int(ended == "truncated")
        kinds = list(getattr(episode, "opponent_kinds", None) or [])
        block["opponent_slots"] += len(kinds)
        block["scripted_opponent_slots"] += sum(kind == "scripted" for kind in kinds)

    def _run_gate_world_episode(
        self,
        stream_to_buffer: bool = False,
        total_steps_before_episode: int = 0,
        world_seed: Optional[int] = None,
        on_transition: Optional[Callable[[Dict[str, Any]], None]] = None,
        gate_mix: Optional[str] = None,
    ) -> Tuple[float, int, List[Experience]]:
        """Play one gate-world episode; only the hero's transitions become replay rows.

        The hero's death is terminal and ends the episode (no n-step row spans it);
        reaching the spec horizon truncates the episode and its tail rows bootstrap
        (non-terminal). ``world_seed`` (fidelity checks only) overrides the seed stream;
        ``on_transition`` (fidelity checks only) sees every collected hero transition;
        ``gate_mix`` (fidelity checks only, ``roster_mode="mix_sampled"``) forces the mix.
        Scripted opponents (mixed-roster mode) push nothing: only ``hero`` is read.
        """
        from src.training.gate_world import mass_band, release_gate_episode_world, step_gate_episode

        spec = self.gate_world_spec
        episode_kwargs: Dict[str, Any] = {
            "epsilon": self.epsilon,
            "boost_exploration_rate": self.boost_exploration_rate,
            "danger_exploration_rate": self.danger_exploration_rate,
            "world_seed": world_seed,
        }
        if gate_mix is not None:
            episode_kwargs["mix"] = gate_mix
        episode = self._gate_runner.new_episode(**episode_kwargs)
        self.env = episode.game_state
        hero = episode.hero
        gs = episode.game_state
        stats = self.gate_stats
        stats["episodes"] += 1
        experiences: List[Experience] = []
        n_step_buffer: deque = deque(maxlen=self.n_step)
        episode_reward = 0.0
        episode_steps = 0
        episode_hero_frames = 0
        hero_died = False
        ended = "interrupted"

        def collect_experience(experience: Optional[Experience]) -> None:
            if experience is None:
                return
            experiences.append(experience)
            if stream_to_buffer and len(experiences) >= self.batch_send_size:
                self._send_experience_batch(experiences)
                experiences.clear()

        try:
            while episode_steps < spec.horizon and not self.stop_event.is_set():
                if episode_steps > 0 and episode_steps % self.weight_sync_interval == 0:
                    self._check_weight_queue()
                if not hero.is_alive:
                    ended = "dead"
                    break
                if (
                    self.environment_frame_budget is not None
                    and not self.environment_frame_budget.reserve_one()
                ):
                    self.stop_event.set()
                    break
                pre_mass = int(hero._logical_length())
                step_gate_episode(episode)
                episode_steps += 1
                if getattr(hero, "last_transition_frame", None) != gs.frame:
                    continue
                pre_state = getattr(hero, "last_state", None)
                action = getattr(hero, "last_action", None)
                if pre_state is None or action is None:
                    continue
                self.agent_transition_count += 1
                reward = float(getattr(hero, "last_reward", 0.0))
                done = bool(getattr(hero, "last_done", not hero.is_alive))
                transition = {
                    "state": pre_state,
                    "action": action,
                    "reward": reward,
                    "next_state": getattr(hero, "last_next_state", None),
                    "next_action_mask": getattr(hero, "last_next_action_mask", None),
                    "next_action_mask_mode": mask_semantics_to_mode(
                        getattr(hero, "last_next_action_mask_semantics", None)
                    ),
                    "done": done,
                }
                band = mass_band(pre_mass)
                stats["hero_frames"] += 1
                episode_hero_frames += 1
                stats["frames_by_mass_band"][band] += 1
                stats["max_mass"] = max(stats["max_mass"], pre_mass)
                if on_transition is not None:
                    on_transition(
                        {
                            "frame": int(gs.frame),
                            "pre_mass": pre_mass,
                            "post_mass": int(hero._logical_length()),
                            "reward": reward,
                            "breakdown": dict(getattr(hero, "last_reward_breakdown", None) or {}),
                            "done": done,
                            "action": int(action),
                            "death_cause": gs.frame_death_causes.get(hero.id) if done else None,
                        }
                    )
                n_step_buffer.append(transition)
                if len(n_step_buffer) == self.n_step or done:
                    collect_experience(self._compute_n_step_experience(n_step_buffer))
                    n_step_buffer.popleft()
                episode_reward += reward
                if done:
                    # Terminal: flush every window ending at the death, then stop.
                    while n_step_buffer:
                        collect_experience(self._compute_n_step_experience(n_step_buffer))
                        n_step_buffer.popleft()
                    cause = gs.frame_death_causes.get(hero.id) or "unknown"
                    stats["hero_deaths"] += 1
                    hero_died = True
                    stats["deaths_by_cause"][cause] = stats["deaths_by_cause"].get(cause, 0) + 1
                    stats["deaths_by_mass_band"][band] += 1
                    ended = "dead"
                    break
                if episode_steps % self.progress_report_interval_frames == 0:
                    self._send_stats(
                        episode=0,
                        avg_reward=episode_reward,
                        total_steps=total_steps_before_episode + episode_steps,
                    )
            else:
                if episode_steps >= spec.horizon:
                    ended = "truncated"
            if ended == "truncated":
                stats["truncations"] += 1
            elif ended == "interrupted":
                stats["interrupted"] += 1
            # Truncation (or interruption) leaves a live tail: non-terminal rows that
            # bootstrap from the last next_state with 1..n-1 steps.
            while n_step_buffer:
                collect_experience(self._compute_n_step_experience(n_step_buffer))
                n_step_buffer.popleft()
            self._gate_world_episode_counts(episode)
            self._gate_world_mix_counts(episode, episode_hero_frames, hero_died, ended)
        finally:
            release_gate_episode_world(gs)
            self.env = None
        return episode_reward, episode_steps, experiences

    def _compute_n_step_experience(
        self,
        buffer: deque,
    ) -> Optional[Experience]:
        """
        Compute the n-step return (and, in "td" priority mode, a TD error).

        In "max" priority mode the actor performs NO network forwards here:
        the experience carries td_error=None, which requests a max-priority
        insert from the buffer (the learner recomputes real priorities on
        first sample).

        Args:
            buffer: N-step transition buffer. Terminal status is taken from
                the transitions themselves; a max-frame tail without done=True
                remains a nonterminal truncated replay row.

        Returns:
            Experience (td_error is None in "max" mode), or None if buffer
            is empty
        """
        if len(buffer) == 0:
            return None

        # Get first transition (the one we're creating an experience for)
        first = buffer[0]
        state = first["state"]
        action = first["action"]

        # Compute n-step reward return. The bootstrap Q-value is used for the
        # actor-side priority estimate only; the learner adds its own bootstrap
        # term from next_state using bootstrap_steps.
        n_step_return = 0.0
        gamma_power = 1.0
        final_next_state = None
        final_next_action_mask = None
        final_next_action_mask_mode = MASK_MODE_TERMINAL_NO_SUCCESSOR
        final_done = False
        bootstrap_steps = 0

        for transition in buffer:
            n_step_return += gamma_power * transition["reward"]
            bootstrap_steps += 1
            gamma_power *= self.gamma

            if transition["done"]:
                final_done = True
                break

            final_next_state = transition["next_state"]
            final_next_action_mask = transition.get("next_action_mask")
            final_next_action_mask_mode = validate_mask_mode(
                transition.get("next_action_mask_mode", MASK_MODE_LEGACY_ADVISORY)
            )

        if not final_done and final_next_state is None:
            self.dropped_missing_next_state_count += 1
            return None

        td_error: Optional[float] = None
        if self.actor_priority_mode == "td":
            td_error = self._compute_td_error_estimate(
                state=state,
                action=action,
                n_step_return=n_step_return,
                gamma_power=gamma_power,
                final_done=final_done,
                final_next_state=final_next_state,
                final_next_action_mask=final_next_action_mask,
                final_next_action_mask_mode=final_next_action_mask_mode,
            )

        # Convert to numpy for buffer storage
        state_np = _to_numpy(first["state"])

        if final_next_state is None or final_done:
            next_state_np = np.zeros_like(state_np)
            next_action_mask_np = None
        else:
            next_state_np = _to_numpy(final_next_state)
            if next_state_np.ndim > 1:
                next_state_np = next_state_np.squeeze(0)
            next_action_mask_np = (
                None if final_next_action_mask is None else _to_bool_numpy(final_next_action_mask)
            )

        return Experience(
            state=state_np,
            action=action,
            reward=n_step_return,  # Store n-step return as reward
            next_state=next_state_np,
            done=final_done,
            bootstrap_steps=bootstrap_steps,
            td_error=td_error,
            next_action_mask=next_action_mask_np,
            next_action_mask_mode=final_next_action_mask_mode,
        )

    def _compute_td_error_estimate(
        self,
        state: torch.Tensor,
        action: int,
        n_step_return: float,
        gamma_power: float,
        final_done: bool,
        final_next_state: Optional[torch.Tensor],
        final_next_action_mask: Optional[torch.Tensor],
        final_next_action_mask_mode: int = MASK_MODE_LEGACY_ADVISORY,
    ) -> float:
        """Compute the legacy actor-side TD-error priority estimate ("td" mode).

        Costs up to 3 batch-1 forwards per transition (online next-Q, target
        next-Q, current Q); "max" priority mode skips this entirely.

        Args:
            state: Transition's first state.
            action: Action taken at ``state``.
            n_step_return: Discounted n-step reward sum.
            gamma_power: Discount factor for the bootstrap term.
            final_done: Whether the n-step window hit a terminal.
            final_next_state: Bootstrap state (None when terminal).
            final_next_action_mask: Recorded six-action mask for the bootstrap state.
            final_next_action_mask_mode: Semantics recorded with that mask.

        Returns:
            Absolute TD error estimate.
        """
        target_for_priority = n_step_return

        # If not done, bootstrap from final next state
        if not final_done and final_next_state is not None:
            with torch.no_grad():
                ns = ensure_tensor_on_device(final_next_state, self.device)
                if ns.dim() == 1:
                    ns = ns.unsqueeze(0)
                action_mask = final_next_action_mask
                if action_mask is not None:
                    action_mask = ensure_tensor_on_device(action_mask, self.device)
                    if action_mask.dim() == 1:
                        action_mask = action_mask.unsqueeze(0)
                    action_mask = resolve_bootstrap_action_masks(
                        ns,
                        action_mask,
                        torch.tensor(
                            [validate_mask_mode(final_next_action_mask_mode)],
                            dtype=torch.long,
                            device=self.device,
                        ),
                    )

                # Double DQN: select a valid action with local, evaluate with target.
                #
                # NOTE: On an actor, ``target_network`` always holds the same
                # weights as ``local_network`` (both are loaded from the same
                # learner ``state_dict`` in ``_check_weight_queue`` /
                # ``_sync_weights_from_shared``). Actors deliberately do not keep
                # a lagged target network, so this bootstrap is an intentional
                # approximation: it produces an initial priority for the
                # transition, which the learner later recomputes with its real
                # lagged target during training. This is not a bug.
                next_q_online = self.local_network(ns)
                masked_next_q_online = mask_invalid_q_values(
                    next_q_online,
                    ns,
                    action_masks=action_mask,
                )
                valid_next_actions = has_valid_actions(
                    next_q_online,
                    ns,
                    action_masks=action_mask,
                )
                next_action = masked_next_q_online.argmax(dim=1)
                next_q = self.target_network(ns).gather(1, next_action.unsqueeze(1)).squeeze()
                if bool(valid_next_actions.any()):
                    target_for_priority += gamma_power * next_q.item()

        # Compute TD error for prioritization
        with torch.no_grad():
            s = ensure_tensor_on_device(state, self.device)
            if s.dim() == 1:
                s = s.unsqueeze(0)

            current_q = (
                self.local_network(s)
                .gather(1, torch.tensor([[action]], device=self.device))
                .squeeze()
                .item()
            )

        return abs(target_for_priority - current_q)

    def _send_experience_batch(self, experiences: List[Experience]) -> None:
        """Send a batch of experiences to the shared buffer via ActorBufferClient."""
        if not experiences:
            return

        states = [e.state for e in experiences]
        actions = [int(e.action) for e in experiences]
        rewards = [float(e.reward) for e in experiences]
        next_states = [e.next_state for e in experiences]
        dones_list = [bool(e.done) for e in experiences]
        bootstrap_steps = [int(e.bootstrap_steps) for e in experiences]
        # td_error=None ("max" priority mode) requests a max-priority insert:
        # both ActorBufferClient.add_batch and the buffer process pass None
        # through to SharedPrioritizedBuffer, which substitutes its current
        # max priority per row.
        priorities = [
            (
                None
                if e.td_error is None
                else compute_priority(e.td_error, self.alpha, self.priority_eps)
            )
            for e in experiences
        ]
        next_action_masks = [e.next_action_mask for e in experiences]
        next_action_mask_modes = [validate_mask_mode(e.next_action_mask_mode) for e in experiences]
        self._record_sent_experience_stats(experiences)

        self.buffer_client.add_batch(
            states=states,
            actions=actions,
            rewards=rewards,
            next_states=next_states,
            dones=dones_list,
            priorities=priorities,
            bootstrap_steps=bootstrap_steps,
            next_action_masks=next_action_masks,
            next_action_mask_modes=next_action_mask_modes,
        )

    def _record_sent_experience_stats(self, experiences: List[Experience]) -> None:
        """Track lightweight replay coverage counters for actor health stats."""
        for experience in experiences:
            action = int(experience.action)
            self.sent_experience_count += 1
            if 0 <= action < len(self.sent_action_counts):
                self.sent_action_counts[action] += 1
                if action >= 3:
                    self.sent_boost_action_count += 1
            invalid_action, invalid_normal, invalid_boost = _current_action_invalid_from_state(
                experience.state,
                action,
            )
            if invalid_action:
                self.sent_invalid_current_action_count += 1
            if invalid_normal:
                self.sent_invalid_current_normal_action_count += 1
            if invalid_boost:
                self.sent_invalid_current_boost_action_count += 1
            if experience.done:
                self.sent_terminal_count += 1
            else:
                self.sent_nonterminal_count += 1
            if experience.next_action_mask is not None:
                self.sent_mask_present_count += 1
                if experience.next_action_mask_mode == MASK_MODE_RASTER_RESOLVED_V3:
                    self.sent_exact_mask_count += 1
                if not experience.done:
                    if experience.next_action_mask_mode == MASK_MODE_RASTER_RESOLVED_V3:
                        self.sent_nonterminal_exact_mask_count += 1
                    if not bool(np.asarray(experience.next_action_mask, dtype=np.bool_).any()):
                        self.sent_nonterminal_trapped_next_count += 1
            if experience.reward > 0.0:
                self.sent_positive_reward_count += 1
            elif experience.reward < 0.0:
                self.sent_negative_reward_count += 1
            else:
                self.sent_zero_reward_count += 1
            if int(experience.bootstrap_steps) > 1:
                self.sent_multistep_count += 1

    def _check_weight_queue(self) -> bool:
        """Drain and apply all pending weight updates from learner.

        Multiprocessing Queue.empty() is unreliable across processes, so drain
        with get_nowait() until the queue explicitly reports that it is empty.
        """
        applied_update = False
        try:
            while True:
                payload = self.weight_queue.get_nowait()
                if isinstance(payload, tuple) and len(payload) == 2:
                    learner_version, state_dict = payload
                    if isinstance(learner_version, bool) or not isinstance(learner_version, int):
                        raise ValueError("learner weight version must be an integer")
                else:
                    # Compatibility payloads are explicitly version zero, rather
                    # than treating each received queue message as an update.
                    learner_version, state_dict = 0, payload
                self.local_network.load_state_dict(state_dict)
                self.target_network.load_state_dict(state_dict)
                self.last_applied_learner_version = learner_version
                applied_update = True
        except queue.Empty:
            pass
        except (EOFError, OSError):
            return applied_update

        if applied_update:
            # Also sync the freshest weights into the snake's policy.
            self._sync_snake_policy_weights()
            self.policy_version = self.last_applied_learner_version
        return applied_update

    def _sync_weights_from_shared(self) -> None:
        """Sync weights from the shared network (initial sync)."""
        state_dict = {k: v.cpu() for k, v in self.shared_network.state_dict().items()}
        self.local_network.load_state_dict(state_dict)
        self.target_network.load_state_dict(state_dict)

    def _send_stats(self, episode: int, avg_reward: float, total_steps: int) -> None:
        """Send actor statistics to coordinator."""
        heartbeat_monotonic = time.monotonic()
        self._last_heartbeat_monotonic = heartbeat_monotonic
        sent_count = max(1, self.sent_experience_count)
        nonterminal_count = max(1, self.sent_nonterminal_count)
        replay_candidate_count = max(
            1,
            self.sent_experience_count + self.dropped_missing_next_state_count,
        )
        active_action_count = sum(1 for count in self.sent_action_counts if count > 0)
        buffer_client_stats = {}
        get_buffer_stats = getattr(self.buffer_client, "get_stats", None)
        if callable(get_buffer_stats):
            try:
                maybe_stats = get_buffer_stats()
                if isinstance(maybe_stats, dict):
                    buffer_client_stats = maybe_stats
            except Exception:
                buffer_client_stats = {}
        dropped_experience_count = int(buffer_client_stats.get("dropped_experience_count", 0))
        # Realized opponent-exposure mix: fraction of collected transitions by
        # episode opponent composition (key = number of frozen opponent slots,
        # "0" = pure latest self-play). Telemetered against the nominal
        # pool_latest_fraction (blueprint §3.3 / §5 dashboards).
        collected_by_mix_total = sum(self.collected_count_by_frozen_opponents.values())
        pool_exposure_mix = {
            str(frozen_count): count / collected_by_mix_total
            for frozen_count, count in sorted(self.collected_count_by_frozen_opponents.items())
        }
        pool_assigned_slot_count = (
            self.pool_assigned_latest_slot_count + self.pool_assigned_frozen_slot_count
        )
        stats = {
            "actor_id": self.actor_id,
            "episode": episode,
            "avg_reward": avg_reward,
            "total_steps": total_steps,
            "environment_transitions": total_steps,
            "replay_rows_emitted": self.sent_experience_count,
            "policy_version": self.policy_version,
            "last_applied_learner_version": self.last_applied_learner_version,
            "heartbeat_monotonic": heartbeat_monotonic,
            "agent_transitions": self.agent_transition_count,
            "epsilon": self.epsilon,
            "gamma": self.gamma,  # runtime horizon contract (FRP-v5-H): the n-step accumulator's
            "n_step": self.n_step,
            # The actor network's input width (FRP-v5-S: 67 for a sight run, 61 otherwise).
            "input_size": int(getattr(self.local_network, "input_size", 0) or 0),
            "sent_experience_count": self.sent_experience_count,
            "sent_action_counts": list(self.sent_action_counts),
            "sent_active_action_count": active_action_count,
            "sent_boost_action_fraction": self.sent_boost_action_count / sent_count,
            "sent_exact_mask_fraction": self.sent_exact_mask_count / sent_count,
            "sent_mask_present_fraction": self.sent_mask_present_count / sent_count,
            "sent_terminal_count": self.sent_terminal_count,
            "sent_terminal_fraction": self.sent_terminal_count / sent_count,
            "sent_nonterminal_count": self.sent_nonterminal_count,
            "sent_nonterminal_exact_mask_fraction": (
                self.sent_nonterminal_exact_mask_count / nonterminal_count
            ),
            "sent_nonterminal_trapped_next_fraction": (
                self.sent_nonterminal_trapped_next_count / nonterminal_count
            ),
            "dropped_missing_next_state_count": self.dropped_missing_next_state_count,
            "dropped_missing_next_state_fraction": (
                self.dropped_missing_next_state_count / replay_candidate_count
            ),
            "sent_positive_reward_fraction": self.sent_positive_reward_count / sent_count,
            "sent_zero_reward_fraction": self.sent_zero_reward_count / sent_count,
            "sent_negative_reward_fraction": self.sent_negative_reward_count / sent_count,
            "sent_multistep_fraction": self.sent_multistep_count / sent_count,
            "sent_invalid_current_action_count": self.sent_invalid_current_action_count,
            "sent_invalid_current_action_fraction": (
                self.sent_invalid_current_action_count / sent_count
            ),
            "sent_invalid_current_normal_action_count": (
                self.sent_invalid_current_normal_action_count
            ),
            "sent_invalid_current_boost_action_count": self.sent_invalid_current_boost_action_count,
            "buffer_queued_message_count": int(buffer_client_stats.get("queued_message_count", 0)),
            "buffer_dropped_message_count": int(
                buffer_client_stats.get("dropped_message_count", 0)
            ),
            "buffer_dropped_experience_count": dropped_experience_count,
            "buffer_dropped_experience_fraction": dropped_experience_count / sent_count,
            "buffer_last_drop_error": buffer_client_stats.get("last_drop_error"),
            "opponent_pool_size": len(self._pool_checkpoint_paths),
            "pool_latest_fraction": self.pool_latest_fraction,
            "pool_assigned_latest_slot_count": self.pool_assigned_latest_slot_count,
            "pool_assigned_frozen_slot_count": self.pool_assigned_frozen_slot_count,
            "pool_assigned_frozen_slot_fraction": (
                self.pool_assigned_frozen_slot_count / max(1, pool_assigned_slot_count)
            ),
            "pool_exposure_mix": pool_exposure_mix,
        }
        if self.gate_world_spec is not None:
            import copy

            stats["gate_world"] = copy.deepcopy(self.gate_stats)
        if self.shared_progress is not None:
            self.shared_progress.report(
                environment_frames=total_steps,
                agent_transitions=self.agent_transition_count,
                replay_rows_emitted=self.sent_experience_count,
                policy_version=self.policy_version,
                heartbeat_monotonic=heartbeat_monotonic,
            )
        put_nowait = getattr(self.stats_queue, "put_nowait", None)
        put = getattr(self.stats_queue, "put", None)
        try:
            if callable(put_nowait):
                put_nowait(stats)
            elif callable(put):
                put(stats, block=False)
        except TypeError:
            if callable(put):
                try:
                    put(stats)
                except Exception:
                    pass
        except Exception:
            pass

    def _send_shutdown_stats(
        self,
        episode: int,
        rewards_history: deque,
        total_steps: int,
    ) -> None:
        """Send a final actor snapshot for short or interrupted distributed runs."""
        avg_reward = float(sum(rewards_history) / len(rewards_history)) if rewards_history else 0.0
        self._send_stats(episode, avg_reward, total_steps)


def spawn_actors(
    num_actors: int,
    shared_network: ApexNetwork,
    buffer_process: BufferProcess,
    weight_queues: List[Queue],
    stats_queue: Queue,
    stop_event: mp.Event,
    shared_progress: Optional[List[SharedActorProgress]] = None,
    environment_frame_budget: Optional[SharedEnvironmentFrameBudget] = None,
    **kwargs,
) -> List[ApexActor]:
    """
    Spawn multiple Ape-X actors.

    Args:
        num_actors: Number of actors to spawn
        shared_network: Shared network for initial weight sync
        buffer_process: BufferProcess instance (one ActorBufferClient per actor)
        weight_queues: List of weight queues (one per actor)
        stats_queue: Queue for statistics
        stop_event: Event to signal shutdown
        **kwargs: Additional arguments passed to ApexActor

    Returns:
        List of spawned ApexActor processes
    """
    actors = []
    for i in range(num_actors):
        buffer_client = buffer_process.get_actor_client(actor_id=i)
        actor = ApexActor(
            actor_id=i,
            num_actors=num_actors,
            shared_network=shared_network,
            buffer_client=buffer_client,
            weight_queue=weight_queues[i],
            stats_queue=stats_queue,
            stop_event=stop_event,
            shared_progress=None if shared_progress is None else shared_progress[i],
            environment_frame_budget=environment_frame_budget,
            **kwargs,
        )
        actors.append(actor)

    return actors


def start_actors(
    actors: List[ApexActor],
    stagger_delay: float = 0.5,
    on_started: Optional[Callable[[ApexActor], None]] = None,
    on_wait: Optional[Callable[[], None]] = None,
) -> None:
    """
    Start all actor processes with optional staggered startup.

    Args:
        actors: List of ApexActor processes
        stagger_delay: Delay between starting each actor (seconds)
        on_started: Called after every actor starts, before the next stagger.
        on_wait: Called during stagger waits so the coordinator can fail closed.
    """
    for actor in actors:
        actor.start()
        if on_started is not None:
            on_started(actor)
        if stagger_delay > 0:
            deadline = time.monotonic() + stagger_delay
            while True:
                if on_wait is not None:
                    on_wait()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(0.1, remaining))


def stop_actors(actors: List[ApexActor], timeout: float = 5.0) -> None:
    """
    Stop all actor processes gracefully.

    Args:
        actors: List of ApexActor processes
        timeout: Maximum time to wait for each actor to terminate
    """
    survivors = []
    for actor in actors:
        if actor.is_alive():
            actor.join(timeout=timeout)
        if actor.is_alive():
            actor.terminate()
            actor.join(timeout=timeout)
        if actor.is_alive():
            kill = getattr(actor, "kill", None)
            if callable(kill):
                kill()
                actor.join(timeout=timeout)
        if actor.is_alive():
            survivors.append(actor)
    if survivors:
        raise RuntimeError(f"failed to stop {len(survivors)} Apex actor process(es)")
