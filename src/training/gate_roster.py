"""Strict balanced opponent rosters for mixed-roster gate-world actors (FRP-v3).

FRP-v2's gate-world actor plays the ``frozen`` mix only (the checkpoint pool in the strict
rotation). FRP-v3 opts into ``GateWorldSpec(roster_mode="mix_sampled")``: per episode the
actor samples one of the three evaluation mixes with equal probability and builds that
episode's opponent roster with the strict balanced construction
(:func:`src.evaluation.strict_promotion.materialize_rosters`, the checkpoint pool plus the
canonical scripted anchors ``greedy_food`` and ``random_safe``, the mixed slot rules of
``research/apex_safety_20260926/dev_screen.py``: odd slots any checkpoint member, even slots
``random_safe``):

* ``frozen``: slot ``s`` of the actor's ``n``-th frozen episode is ``pool[(n + s - 1) % P]``;
* ``scripted``: every slot is ``greedy_food``;
* ``mixed``: slots 1, 3, 5, ... are checkpoint members phased by checkpoint-slot ordinal
  ``(n + ordinal) % P``, even slots are ``random_safe``.

``n`` is the actor's per-mix episode counter (so the rotation inside each mix is exactly
balanced), the table is materialized once from ``materialize_rosters`` rows and verified
periodic (period ``P`` = pool size). The mix draw is the uint32 SHA-256 prefix of
``"<domain>|<purpose>|mix|<episode index>"`` (the ``dev_screen.uint32_seed`` recipe), mapped
to ``floor(3 u / 2^32)``: deterministic per actor, independent of the world-seed stream and
of any RNG the game reseeds, iid across episodes.

Scripted opponents are attached by the same ``tournament_eval._attach_agent`` path as the
evaluation harness (in place, ``ScriptedSnake``, no learning hook); the actor only ever
collects the hero's transitions.

Nothing here runs unless a gate-world spec opts in with ``roster_mode="mix_sampled"``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

from src.training.gate_world import uint32_seed

MIXES: Tuple[str, ...] = ("frozen", "scripted", "mixed")  # == strict_promotion.STRICT_MIXES
SCRIPTED_ANCHORS: Tuple[str, ...] = ("greedy_food", "random_safe")
AgentSpec = Tuple[str, str]  # ("checkpoint", path) | ("scripted", name), as tournament_eval


def sample_mix(domain: str, purpose: str, episode_index: int) -> str:
    """The mix of one episode: equal-probability, deterministic in its three arguments."""
    draw = uint32_seed(domain, f"{purpose}|mix", int(episode_index))
    return MIXES[(draw * len(MIXES)) >> 32]


def mix_stream(domain: str, purpose: str, count: int) -> List[str]:
    """The first ``count`` mixes of a stream (fidelity checks and tests)."""
    return [sample_mix(domain, purpose, i) for i in range(int(count))]


class StrictRosterPlan:
    """The strict balanced roster table of the three mixes for one checkpoint pool.

    ``pool`` is ``((path, sha256), ...)`` in the strict rotation order. ``members(mix, n)``
    returns the roster's member sha256 per slot for the ``n``-th episode of ``mix``;
    ``specs`` the ``tournament_eval`` agent specs; ``kinds`` ``"checkpoint"`` / ``"scripted"``.
    """

    def __init__(self, pool: Sequence[Tuple[str, str]], roster_width: int) -> None:
        from src.evaluation.strict_promotion import materialize_rosters, scripted_agent

        if not pool:
            raise ValueError("the checkpoint pool must not be empty")
        self.pool = tuple((str(path), str(sha)) for path, sha in pool)
        self.width = int(roster_width)
        self.period = len(self.pool)
        checkpoints = [{"kind": "checkpoint", "sha256": sha} for _, sha in self.pool]
        anchors = [scripted_agent(name) for name in SCRIPTED_ANCHORS]
        random_safe = scripted_agent("random_safe")["sha256"]
        rules = [
            {
                "slot": slot,
                "eligible_member_sha256s": (
                    [row["sha256"] for row in checkpoints] if slot % 2 else [random_safe]
                ),
            }
            for slot in range(1, self.width + 1)
        ]
        window = 2 * self.period
        rows = materialize_rosters(
            final_world_seeds=list(range(window)),
            roster_width=self.width,
            checkpoint_pool=checkpoints,
            scripted_anchors=anchors,
            mixed_slot_rules=rules,
        )
        table: Dict[str, List[List[str]]] = {mix: [] for mix in MIXES}
        for row in rows:
            table[row["mix"]].append([slot["member_sha256"] for slot in row["slots"]])
        for mix in MIXES:
            if len(table[mix]) != window:
                raise ValueError(f"strict rosters for mix {mix!r} have {len(table[mix])} rows")
            for j in range(self.period):
                if table[mix][j] != table[mix][j + self.period]:
                    raise ValueError(f"strict roster table of mix {mix!r} is not periodic")
        self.table = {mix: table[mix][: self.period] for mix in MIXES}
        self.lookup: Dict[str, AgentSpec] = {sha: ("checkpoint", path) for path, sha in self.pool}
        for name in SCRIPTED_ANCHORS:
            self.lookup[scripted_agent(name)["sha256"]] = ("scripted", name)

    def members(self, mix: str, index: int) -> List[str]:
        if mix not in MIXES:
            raise ValueError(f"mix must be one of {MIXES}")
        return list(self.table[mix][int(index) % self.period])

    def specs(self, mix: str, index: int) -> List[AgentSpec]:
        return [self.lookup[sha] for sha in self.members(mix, index)]

    def kinds(self, mix: str, index: int) -> List[str]:
        return [kind for kind, _ in self.specs(mix, index)]

    def scripted_slots(self, mix: str) -> int:
        """Scripted opponent slots of one episode of ``mix`` (0 frozen, W scripted, W//2 mixed)."""
        return sum(kind == "scripted" for kind in self.kinds(mix, 0))


def empty_mix_stats() -> Dict[str, Any]:
    """Zeroed per-mix counters of one actor (``gate_stats["mix"]``; summed key-wise)."""
    return {
        "episodes": {mix: 0 for mix in MIXES},
        "hero_frames": {mix: 0 for mix in MIXES},
        "hero_deaths": {mix: 0 for mix in MIXES},
        "truncations": {mix: 0 for mix in MIXES},
        "opponent_slots": 0,
        "scripted_opponent_slots": 0,
    }


def mix_summary(stats: Dict[str, Any]) -> Dict[str, Any]:
    """Per-mix episode share, hero-frame share and hazard (deaths per 1k hero frames)."""
    block = stats.get("mix") or {}
    episodes = block.get("episodes") or {}
    frames = block.get("hero_frames") or {}
    deaths = block.get("hero_deaths") or {}
    total_episodes = sum(int(v) for v in episodes.values())
    total_frames = sum(int(v) for v in frames.values())
    slots = int(block.get("opponent_slots", 0))
    out: Dict[str, Any] = {
        "episodes": {m: int(episodes.get(m, 0)) for m in MIXES},
        "episode_share": {
            m: (int(episodes.get(m, 0)) / total_episodes if total_episodes else None) for m in MIXES
        },
        "hero_frames": {m: int(frames.get(m, 0)) for m in MIXES},
        "hero_frame_share": {
            m: (int(frames.get(m, 0)) / total_frames if total_frames else None) for m in MIXES
        },
        "hero_deaths": {m: int(deaths.get(m, 0)) for m in MIXES},
        "truncations": {m: int((block.get("truncations") or {}).get(m, 0)) for m in MIXES},
        "hazard_per_1k_frames": {
            m: (1000.0 * int(deaths.get(m, 0)) / int(frames[m]) if frames.get(m) else None)
            for m in MIXES
        },
        "opponent_slots": slots,
        "scripted_opponent_slots": int(block.get("scripted_opponent_slots", 0)),
        "scripted_slot_share": (
            int(block.get("scripted_opponent_slots", 0)) / slots if slots else None
        ),
    }
    return out
