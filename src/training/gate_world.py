"""Opt-in gate-world episodes for distributed Apex actors (FRP-v2 Stage 0).

The default Apex actor plays a collision-dense training arena (board scale 0.2,
food x0.5, mirror self-play, everyone pushes transitions, no respawn). A gate-world
actor instead plays the world the promotion gate evaluates in, built exactly as
:func:`src.scripts.tournament_eval.rollout` builds a ``promotion-v2-watch-rect``
episode:

* ``set_seed(world_seed)`` then ``create_training_game_state()`` (full board, food
  multiplier 1.0, the configured roster size);
* opponents are the frozen checkpoint pool (``dev_screen.POOL`` order), attached
  with ``tournament_eval._attach_agent`` and never vetoed; the roster rotates over
  the pool exactly like the strict ``frozen`` mix (``materialize_rosters``: slot
  ``s`` of episode ``i`` gets ``pool[(i + s - 1) % len(pool)]``);
* every policy is put in the evaluation state (``configure_eval_game_state``), then
  the hero (slot 0) gets the actor's latest policy, its exploration epsilon and,
  opt-in, the v8 safety veto (``install_space_and_head_veto``) with veto-routed
  exploration (``AISnake.veto_filter_exploration``) under one of two filters
  (``explore_filter``: ``route`` = every random proposal is v8's base action;
  ``safety`` = keep it unless v5 or v8's head layer would veto it,
  :mod:`src.training.explore_filter`);
* per frame ``update(train_mode=False, learn=False, allow_respawn=True)`` followed
  by the Watch transition's ambient-food trim and the capacity check; opponents
  respawn, the hero has ``auto_respawn = False`` and its death ends the episode;
* the episode is truncated (non-terminal) at ``horizon`` frames.

Only the hero's transitions are collected (by the actor). World seeds come from a
SHA-256 stream (``uint32`` big-endian prefix of ``"<domain>|<purpose>|<index>"``,
the ``dev_screen`` recipe) that skips every seed in an explicit exclusion set, so a
training world can never be an evaluation world of the exclusion file.

Opt-in ``roster_mode="mix_sampled"`` (FRP-v3, :mod:`src.training.gate_roster`): instead of
the frozen rotation, each episode samples one of the three evaluation mixes (frozen /
scripted / mixed, equal probability) and builds its opponent roster with the strict balanced
construction, so ``ScriptedSnake`` opponents appear in training (they push no transitions).
The default ``roster_mode="frozen"`` is FRP-v2's behavior, byte for byte (its spec JSON does
not even carry the new key).

Nothing here runs unless a caller builds a :class:`GateWorldSpec`; the default
actor path is untouched.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

GATE_WORLD_SCHEMA = "apex-gate-world/v1"
PROFILE_NAME = "promotion-v2-watch-rect"
BASE_PROFILE_HORIZON = 5000
SUPPORTED_VETOES = (None, "v8")
EXPLORE_FILTERS = ("route", "safety")  # src.training.explore_filter.EXPLORATION_FILTERS
ROSTER_MODES = ("frozen", "mix_sampled")  # src.training.gate_roster (mix_sampled = FRP-v3)

# Stats counters every gate-world actor reports (summed across actors by the coordinator).
MASS_BANDS: Tuple[int, ...] = (200, 400, 500, 700, 1000)


def uint32_seed(domain: str, purpose: str, index: int) -> int:
    """``dev_screen.uint32_seed``: big-endian uint32 prefix of sha256(domain|purpose|i)."""
    digest = hashlib.sha256(f"{domain}|{purpose}|{int(index)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def sha256_file(path: str | Path) -> str:
    """Streamed SHA-256 of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def frozen_roster(pool: Sequence[str], episode_index: int, width: int) -> List[str]:
    """The strict ``frozen`` mix rotation: slot ``s`` gets ``pool[(i + s - 1) % len(pool)]``."""
    if not pool:
        raise ValueError("the frozen opponent pool must not be empty")
    if int(width) < 1:
        raise ValueError("roster width must be positive")
    return [pool[(int(episode_index) + slot - 1) % len(pool)] for slot in range(1, int(width) + 1)]


@dataclass(frozen=True)
class GateWorldSpec:
    """Everything a gate-world actor needs (JSON round-trippable; strict keys).

    ``pool`` is ``((path, sha256), ...)`` in roster-rotation order; every file is
    hashed before use. ``seed_purpose`` may contain ``{actor_id}``. ``excluded_seeds_path``
    (a JSON int list, pinned by ``excluded_seeds_sha256``) lists seeds the world stream
    must skip. ``profile_digest`` pins the H5000 profile the configured world must
    resolve to (so the actor's world is the gate's world). ``explore_filter`` picks how
    a veto-routed random proposal is filtered (``route`` or ``safety``; see
    :mod:`src.training.explore_filter`). ``roster_mode`` is ``frozen`` (the strict frozen-mix
    rotation over ``pool``, FRP-v2) or ``mix_sampled`` (per episode one of the three strict
    mixes, equal probability; :mod:`src.training.gate_roster`; ``pool`` entries must have
    distinct sha256).
    """

    horizon: int
    pool: Tuple[Tuple[str, str], ...]
    seed_domain: str
    seed_purpose: str
    excluded_seeds_path: Optional[str] = None
    excluded_seeds_sha256: Optional[str] = None
    roster_width: int = 5
    veto: Optional[str] = "v8"
    veto_lambda: float = 8.0
    explore_through_veto: bool = True
    profile_digest: Optional[str] = None
    max_seed_skips: int = 10000
    explore_filter: str = "route"
    roster_mode: str = "frozen"

    def __post_init__(self) -> None:
        if isinstance(self.horizon, bool) or not isinstance(self.horizon, int):
            raise ValueError("gate world horizon must be an integer")
        if self.horizon <= 0:
            raise ValueError("gate world horizon must be positive")
        if not self.pool:
            raise ValueError("gate world needs a non-empty frozen opponent pool")
        for row in self.pool:
            if len(row) != 2 or not all(isinstance(v, str) and v for v in row):
                raise ValueError("pool entries must be (path, sha256) string pairs")
        if not self.seed_domain or not self.seed_purpose:
            raise ValueError("gate world needs a seed domain and purpose")
        if self.veto not in SUPPORTED_VETOES:
            raise ValueError(f"gate world veto must be one of {SUPPORTED_VETOES}")
        lam = float(self.veto_lambda)
        if not math.isfinite(lam) or lam < 0.0:
            raise ValueError("veto_lambda must be finite and >= 0")
        if self.explore_through_veto and self.veto is None:
            raise ValueError("explore_through_veto needs a veto")
        if self.explore_filter not in EXPLORE_FILTERS:
            raise ValueError(f"explore_filter must be one of {EXPLORE_FILTERS}")
        if self.roster_mode not in ROSTER_MODES:
            raise ValueError(f"roster_mode must be one of {ROSTER_MODES}")
        if self.roster_mode == "mix_sampled" and len({sha for _, sha in self.pool}) != len(
            self.pool
        ):
            raise ValueError("mix_sampled rosters need a pool of distinct checkpoints")
        if (self.excluded_seeds_path is None) != (self.excluded_seeds_sha256 is None):
            raise ValueError("excluded_seeds_path and excluded_seeds_sha256 go together")
        if int(self.roster_width) < 1 or int(self.max_seed_skips) < 0:
            raise ValueError("roster_width must be >= 1 and max_seed_skips >= 0")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "GateWorldSpec":
        """Build from a JSON mapping; unknown or missing required keys raise."""
        data = dict(raw)
        schema = data.pop("schema", GATE_WORLD_SCHEMA)
        if schema != GATE_WORLD_SCHEMA:
            raise ValueError(f"gate world schema must be {GATE_WORLD_SCHEMA!r}")
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise ValueError(f"unknown gate world keys: {unknown}")
        data["pool"] = tuple(tuple(row) for row in data.get("pool", ()))
        return cls(**data)

    def to_dict(self) -> Dict[str, Any]:
        out = dataclasses.asdict(self)
        out["pool"] = [list(row) for row in self.pool]
        out["schema"] = GATE_WORLD_SCHEMA
        if self.roster_mode == "frozen":
            out.pop("roster_mode")  # the default spec JSON is FRP-v2's, unchanged
        return out

    def purpose_for(self, actor_id: int) -> str:
        return self.seed_purpose.format(actor_id=int(actor_id))


def load_excluded_seeds(spec: GateWorldSpec) -> FrozenSet[int]:
    """The spec's exclusion set (sha256-verified), or the empty set."""
    if spec.excluded_seeds_path is None:
        return frozenset()
    path = Path(spec.excluded_seeds_path)
    actual = sha256_file(path)
    if actual != spec.excluded_seeds_sha256:
        raise ValueError(f"excluded seeds file {path} sha256 {actual} is not the pinned one")
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, list) or not all(
        isinstance(v, int) and not isinstance(v, bool) for v in values
    ):
        raise ValueError("excluded seeds file must be a JSON list of integers")
    return frozenset(int(v) for v in values)


class WorldSeedStream:
    """Deterministic world seeds ``uint32_seed(domain, purpose, i)``, skipping excluded ones."""

    def __init__(
        self, domain: str, purpose: str, excluded: FrozenSet[int] = frozenset(), max_skips=10000
    ) -> None:
        self.domain = str(domain)
        self.purpose = str(purpose)
        self.excluded = frozenset(excluded)
        self.max_skips = int(max_skips)
        self.next_index = 0
        self.skipped = 0
        self.issued = 0

    def next(self) -> Tuple[int, int]:
        """``(seed, index)`` of the next non-excluded seed; raises past ``max_skips``."""
        while True:
            index = self.next_index
            self.next_index += 1
            seed = uint32_seed(self.domain, self.purpose, index)
            if seed in self.excluded:
                self.skipped += 1
                if self.skipped > self.max_skips:
                    raise RuntimeError("gate world seed stream exceeded its skip budget")
                continue
            self.issued += 1
            return seed, index


def gate_world_profile(spec: GateWorldSpec) -> Any:
    """The configured promotion-v2 profile (digest-checked) with ``scored_horizon = horizon``.

    The world (and so the world digest) is the H5000 profile's; only the scored horizon
    changes (a new profile digest when ``horizon != 5000``), as the long-horizon runs do.
    """
    from src.scripts.tournament_eval import evaluation_profile_for_name

    base = evaluation_profile_for_name(PROFILE_NAME, BASE_PROFILE_HORIZON)
    if spec.profile_digest is not None and base.digest != spec.profile_digest:
        raise ValueError(
            f"configured world resolves to profile {base.digest}, not the pinned "
            f"{spec.profile_digest} (the actor world would not be the gate world)"
        )
    if spec.horizon == BASE_PROFILE_HORIZON:
        return base
    return dataclasses.replace(base, scored_horizon=int(spec.horizon))


def agent_spec_of(entry: Any) -> Tuple[str, str]:
    """A roster entry as a ``tournament_eval`` agent spec (a bare string is a checkpoint path)."""
    if isinstance(entry, str):
        return ("checkpoint", entry)
    kind, ref = entry
    if kind not in ("checkpoint", "scripted"):
        raise ValueError(f"unknown roster agent kind {kind!r}")
    return (str(kind), str(ref))


@dataclass
class GateEpisode:
    """One built gate-world episode (the live objects the actor steps)."""

    game_state: Any
    hero: Any
    veto: Any
    world_seed: int
    seed_index: int
    episode_index: int
    roster: List[str]
    profile: Any
    explore_filter: Any = None
    mix: Optional[str] = None  # roster_mode="mix_sampled": the episode's mix, else None
    mix_index: Optional[int] = None  # the actor's per-mix episode counter of this episode
    opponent_kinds: Optional[List[str]] = None  # "checkpoint" | "scripted" per opponent slot


def build_gate_episode(
    profile: Any,
    hero_policy: Any,
    world_seed: int,
    roster_paths: Sequence[str],
    policy_cache: Dict[str, Any],
    *,
    epsilon: float,
    veto: Optional[str] = "v8",
    veto_lambda: float = 8.0,
    explore_through_veto: bool = True,
    boost_exploration_rate: float = 0.0,
    danger_exploration_rate: float = 0.0,
    seed_index: int = 0,
    episode_index: int = 0,
    explore_filter: str = "route",
    mix: Optional[str] = None,
    mix_index: Optional[int] = None,
) -> GateEpisode:
    """Build one episode exactly as ``tournament_eval.rollout`` sets up its world.

    ``policy_cache`` maps checkpoint path -> frozen inference policy and is reused across
    episodes (inference policies are stateless). ``hero_policy`` is attached to slot 0.
    ``roster_paths`` holds one entry per opponent slot: a checkpoint path (``str``) or a
    ``tournament_eval`` agent spec ``("checkpoint", path)`` / ``("scripted", name)``;
    ``mix`` / ``mix_index`` (mixed-roster mode) are recorded on the episode.
    """
    from src.game.game_state_factory import configure_eval_game_state, create_training_game_state
    from src.scripts.eval_cli import set_seed
    from src.scripts.tournament_eval import _attach_agent, _evaluation_world_from_config

    set_seed(int(world_seed))
    gs = create_training_game_state(eval_mode=False)
    try:
        if len(gs.snakes) != len(roster_paths) + 1:
            raise ValueError(
                f"arena has {len(gs.snakes)} snakes but the roster has {len(roster_paths)}"
            )
        if _evaluation_world_from_config().digest != profile.world.digest:
            raise ValueError("gate world profile does not match the configured live world")
        hero = gs.snakes[0]
        hero.policy = hero_policy
        hero.ai = hero_policy
        agent_specs = [agent_spec_of(entry) for entry in roster_paths]
        for slot, agent in enumerate(agent_specs, start=1):
            _attach_agent(gs, slot, agent, int(world_seed), policy_cache, profile)
        gs._shared_policy = None
        configure_eval_game_state(gs)
        installed = None
        if veto == "v8":
            from src.evaluation.safety_veto_v8 import install_space_and_head_veto

            installed = install_space_and_head_veto(hero, float(veto_lambda))
        elif veto is not None:
            raise ValueError(f"unsupported gate world veto {veto!r}")
        hero.auto_respawn = False
        hero.actor_epsilon = float(epsilon)
        hero.current_epsilon = float(epsilon)
        hero.boost_exploration_rate = float(boost_exploration_rate)
        hero.danger_exploration_rate = float(danger_exploration_rate)
        hero.veto_filter_exploration = bool(explore_through_veto and installed is not None)
        filter_object = None
        if hero.veto_filter_exploration:
            from src.training.explore_filter import install_exploration_filter

            filter_object = install_exploration_filter(hero, explore_filter)
    except BaseException:
        release_gate_episode_world(gs)
        raise
    return GateEpisode(
        game_state=gs,
        hero=hero,
        veto=installed,
        world_seed=int(world_seed),
        seed_index=int(seed_index),
        episode_index=int(episode_index),
        roster=[
            agent[1] if agent[0] == "checkpoint" else f"scripted:{agent[1]}"
            for agent in agent_specs
        ],
        profile=profile,
        explore_filter=filter_object,
        mix=mix,
        mix_index=None if mix_index is None else int(mix_index),
        opponent_kinds=[agent[0] for agent in agent_specs] if mix is not None else None,
    )


def step_gate_episode(episode: GateEpisode) -> None:
    """One Watch transition (``rollout``'s per-frame body without its metrics)."""
    gs = episode.game_state
    profile = episode.profile
    gs.update(
        train_mode=bool(profile.runtime.training),
        learn=False,
        allow_respawn=bool(profile.runtime.respawn),
    )
    gs.food_manager.trim_ambient(profile.world.max_food)
    if any(snake._logical_length() >= profile.world.max_capacity for snake in gs.snakes):
        raise RuntimeError("gate world exceeded its declared max_capacity")


def release_gate_episode_world(gs: Any) -> None:
    """Drop the world without cleaning up shared/cached policies (unlike ``full_cleanup``).

    ``GameState.full_cleanup`` calls ``AISnake.cleanup``, which tears down the policy of
    an ``actor_id == 0`` snake; the hero policy and the cached frozen opponents outlive
    the episode, so only the snake references are released here.
    """
    if gs is None:
        return
    for snake in list(getattr(gs, "snakes", [])):
        if hasattr(snake, "safety_veto"):
            snake.safety_veto = None
        if hasattr(snake, "exploration_safety_filter"):
            snake.exploration_safety_filter = None
        if hasattr(snake, "policy"):
            snake.policy = None
        if hasattr(snake, "ai"):
            snake.ai = None
    gs.snakes.clear()
    gs._shared_policy = None


class GateWorldRunner:
    """Per-actor episode factory: seed stream, roster rotation, policy cache, profile."""

    def __init__(
        self,
        spec: GateWorldSpec,
        actor_id: int,
        hero_policy: Any,
        *,
        excluded: Optional[FrozenSet[int]] = None,
        verify_pool: bool = True,
    ) -> None:
        self.spec = spec
        self.actor_id = int(actor_id)
        self.hero_policy = hero_policy
        if verify_pool:
            for path, expected in spec.pool:
                actual = sha256_file(path)
                if actual != expected:
                    raise ValueError(f"pool checkpoint {path} sha256 {actual} != {expected}")
        self.pool_paths = [path for path, _ in spec.pool]
        self.profile = gate_world_profile(spec)
        self.seeds = WorldSeedStream(
            spec.seed_domain,
            spec.purpose_for(self.actor_id),
            load_excluded_seeds(spec) if excluded is None else excluded,
            spec.max_seed_skips,
        )
        self.policy_cache: Dict[str, Any] = {}
        self.episodes_built = 0
        # roster_mode="mix_sampled" (FRP-v3): the strict roster table and per-mix counters.
        self.mix_plan = None
        self.mix_episodes: Dict[str, int] = {}
        if spec.roster_mode == "mix_sampled":
            from src.training.gate_roster import MIXES, StrictRosterPlan

            self.mix_plan = StrictRosterPlan(spec.pool, spec.roster_width)
            self.mix_episodes = {mix: 0 for mix in MIXES}

    def new_episode(
        self,
        *,
        epsilon: float,
        boost_exploration_rate: float = 0.0,
        danger_exploration_rate: float = 0.0,
        world_seed: Optional[int] = None,
        mix: Optional[str] = None,
    ) -> GateEpisode:
        """Build the next episode.

        ``world_seed`` overrides the world stream and ``mix`` (mixed-roster mode only) the
        sampled mix; both are for fidelity checks (the per-mix counter advances either way).
        """
        if mix is not None and self.mix_plan is None:
            raise ValueError("a forced mix needs roster_mode='mix_sampled'")
        if world_seed is None:
            seed, index = self.seeds.next()
        else:
            seed, index = int(world_seed), -1
        episode_index = self.episodes_built
        chosen_mix: Optional[str] = None
        mix_index: Optional[int] = None
        if self.mix_plan is None:
            roster: Sequence[Any] = frozen_roster(
                self.pool_paths, episode_index, self.spec.roster_width
            )
        else:
            from src.training.gate_roster import MIXES, sample_mix

            chosen_mix = (
                sample_mix(
                    self.spec.seed_domain, self.spec.purpose_for(self.actor_id), episode_index
                )
                if mix is None
                else str(mix)
            )
            if chosen_mix not in MIXES:
                raise ValueError(f"mix must be one of {MIXES}")
            mix_index = self.mix_episodes[chosen_mix]
            roster = self.mix_plan.specs(chosen_mix, mix_index)
        episode = build_gate_episode(
            self.profile,
            self.hero_policy,
            seed,
            roster,
            self.policy_cache,
            epsilon=epsilon,
            veto=self.spec.veto,
            veto_lambda=self.spec.veto_lambda,
            explore_through_veto=self.spec.explore_through_veto,
            boost_exploration_rate=boost_exploration_rate,
            danger_exploration_rate=danger_exploration_rate,
            seed_index=index,
            episode_index=episode_index,
            explore_filter=self.spec.explore_filter,
            mix=chosen_mix,
            mix_index=mix_index,
        )
        self.episodes_built += 1
        if chosen_mix is not None:
            self.mix_episodes[chosen_mix] += 1
        return episode


def empty_gate_stats(mix_sampled: bool = False) -> Dict[str, Any]:
    """Zeroed cumulative gate-world counters (one actor).

    ``mix_sampled`` (FRP-v3) adds the per-mix block (``src.training.gate_roster``); the
    default block is FRP-v2's, key for key.
    """
    stats = _empty_base_gate_stats()
    if mix_sampled:
        from src.training.gate_roster import empty_mix_stats

        stats["mix"] = empty_mix_stats()
    return stats


def _empty_base_gate_stats() -> Dict[str, Any]:
    return {
        "episodes": 0,
        "hero_frames": 0,
        "hero_deaths": 0,
        "truncations": 0,
        "interrupted": 0,
        "deaths_by_cause": {},
        "frames_by_mass_band": {str(b): 0 for b in (0, *MASS_BANDS)},
        "deaths_by_mass_band": {str(b): 0 for b in (0, *MASS_BANDS)},
        "max_mass": 0,
        "seed_skips": 0,
        "explore": {
            "explore_decisions": 0,
            "routed": 0,
            "changed_by_veto": 0,
            "proposal_was_greedy": 0,
            "final_is_greedy": 0,
            "final_not_greedy": 0,
            "kept_by_filter": 0,
            "filter_reasons": {},
        },
        "veto": {"decisions": 0, "kept_base": 0, "vetoes_applied": 0, "fallback_no_spacious": 0},
    }


def mass_band(mass: float) -> str:
    """The lower edge (as a string key) of ``mass``'s band in ``(0, *MASS_BANDS)``."""
    edge = 0
    for bound in MASS_BANDS:
        if mass >= bound:
            edge = bound
    return str(edge)


def merge_gate_stats(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Sum per-actor gate stats (nested dicts summed key-wise; ``max_mass`` maxed)."""
    total = empty_gate_stats()

    def add(into: Dict[str, Any], row: Mapping[str, Any]) -> None:
        for key, value in row.items():
            if isinstance(value, Mapping):
                add(into.setdefault(key, {}), value)
            elif key == "max_mass":
                into[key] = max(into.get(key, 0), value)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                into[key] = into.get(key, 0) + value

    for row in rows:
        add(total, row)
    return total


def hazard_summary(stats: Mapping[str, Any]) -> Dict[str, Any]:
    """Hero deaths per 1k hero frames (overall and at mass >= 500) and the L >= 400 share."""
    frames = int(stats.get("hero_frames", 0))
    deaths = int(stats.get("hero_deaths", 0))
    by_frames = stats.get("frames_by_mass_band", {})
    by_deaths = stats.get("deaths_by_mass_band", {})

    def at_least(table: Mapping[str, Any], edge: int) -> int:
        return int(sum(v for k, v in table.items() if int(k) >= edge))

    big_frames, big_deaths = at_least(by_frames, 500), at_least(by_deaths, 500)
    return {
        "hero_frames": frames,
        "hero_deaths": deaths,
        "hazard_per_1k_frames": (1000.0 * deaths / frames) if frames else None,
        "frames_mass_ge_400": at_least(by_frames, 400),
        "share_frames_mass_ge_400": (at_least(by_frames, 400) / frames) if frames else None,
        "frames_mass_ge_500": big_frames,
        "deaths_mass_ge_500": big_deaths,
        "hazard_per_1k_frames_mass_ge_500": (
            (1000.0 * big_deaths / big_frames) if big_frames else None
        ),
    }


def exploration_summary(epsilon: Optional[float], stats: Mapping[str, Any]) -> Dict[str, Any]:
    """Effective exploration of one actor (or a merged row) from its gate stats.

    ``nominal_epsilon`` is the actor's Ape-X epsilon; ``explore_rate`` = random proposals per
    hero frame; ``proposed_nongreedy_rate`` = proposals that differed from the masked greedy
    argmax per hero frame (what an unfiltered actor would explore); ``effective_nongreedy_rate``
    = explore decisions whose executed action differed from the greedy argmax per hero frame
    (``final_not_greedy / hero_frames``); ``retained_fraction`` = effective / proposed.
    """
    explore = stats.get("explore") or {}
    frames = int(stats.get("hero_frames", 0))
    decisions = int(explore.get("explore_decisions", 0))
    routed = int(explore.get("routed", 0))
    proposed_nongreedy = routed - int(explore.get("proposal_was_greedy", 0))
    final_not_greedy = int(explore.get("final_not_greedy", 0))

    def per_frame(value: int) -> Optional[float]:
        return (value / frames) if frames else None

    return {
        "nominal_epsilon": None if epsilon is None else float(epsilon),
        "hero_frames": frames,
        "explore_decisions": decisions,
        "routed": routed,
        "changed_by_veto": int(explore.get("changed_by_veto", 0)),
        "kept_by_filter": int(explore.get("kept_by_filter", 0)),
        "final_is_greedy": int(explore.get("final_is_greedy", 0)),
        "final_not_greedy": final_not_greedy,
        "filter_reasons": dict(explore.get("filter_reasons") or {}),
        "explore_rate": per_frame(decisions),
        "proposed_nongreedy_rate": per_frame(proposed_nongreedy),
        "effective_nongreedy_rate": per_frame(final_not_greedy),
        "retained_fraction": (
            (final_not_greedy / proposed_nongreedy) if proposed_nongreedy else None
        ),
        "changed_by_veto_fraction": (
            int(explore.get("changed_by_veto", 0)) / routed if routed else None
        ),
    }
