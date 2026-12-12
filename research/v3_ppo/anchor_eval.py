"""Absolute linear-cost anchor evaluation against a fixed reference pool for Game V3.1.

Evaluates each candidate checkpoint independently as ``M`` learner seats of ``N`` (default ``8``
of ``24``) in worlds whose remaining ``N - M`` seats are driven by a fixed, seeded reference pool
combining frozen reference policies (any mix of ``S`` and ``M`` networks) and batched scripted
opponents. Because candidates never play each other and every candidate faces identical world
seeds, spawn-slot assignments, and reference-policy RNG streams, cost scales linearly ``O(C)`` in
the number of candidates and a candidate's score is completely independent of which other
candidates are evaluated in the same packet.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch

from research.arena_ppo.runtime import (
    configure_determinism,
    phase_stamp,
    synchronize_device,
)
from research.game_v3.config import NUM_TURN_LEVELS, GameV3Config
from research.game_v3.obs import (
    LearnerIndex,
    ObservationBatch,
    allocate_obs_batch,
    build_obs,
)
from research.game_v3.rng import rng_u63_np
from research.game_v3.sim import GameV3Sim
from research.v3_ppo.arena_eval import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_EVAL_SEED,
    LoadedEvalPolicy,
    _make_action_generator,
    act_policy_chunked,
    classify_step_deaths,
    resolve_code_commit,
    validate_compatible_policies,
)
from research.v3_ppo.buffer import assert_obs_batch_matches_layout
from research.v3_ppo.config import (
    V3_PPO_NAMESPACE,
    OpponentPolicy,
    parse_opponent_policies,
)
from research.v3_ppo.eval import (
    derive_world_seeds,
    preserve_rng_state,
)
from research.v3_ppo.exports import (
    artifact_or_sidecar_exists,
    write_create_only_json,
)
from research.v3_ppo.scripted_opponents import scripted_multi_opponent_actions
from research.v3_ppo.trainer import StopRequestedError, seed_everything

V3_ANCHOR_EVAL_SCHEMA: str = "v3-ppo-anchor-eval/v1"
V3_ANCHOR_EVAL_CANDIDATE_SCHEMA: str = "v3-ppo-anchor-eval-candidate/v1"

DEFAULT_ANCHOR_NUM_ENVS: int = 24
DEFAULT_ANCHOR_BURNIN_TICKS: int = 1500
DEFAULT_ANCHOR_WINDOW_TICKS: int = 6000
DEFAULT_ANCHOR_LEARNER_SLOTS: int = 8
DEFAULT_ANCHOR_SCRIPTED_OPPONENTS: tuple[OpponentPolicy, ...] = ("cut_off", "head_evader")
DEFAULT_ANCHOR_TEMPERATURE: float = 1.0
DEFAULT_ANCHOR_REFERENCE_TEMPERATURE: float = 1.0
DEFAULT_ANCHOR_HEADLINE_METRIC: str = "window"
DEFAULT_ANCHOR_TELEMETRY: bool = False
VALID_ANCHOR_HEADLINE_METRICS: tuple[str, ...] = ("window", "final")

VALID_ANCHOR_POOLS: tuple[str, ...] = ("v1", "v2", "v2_nog1")
ANCHOR_HELDOUT_EVAL_SEED: int = 20270101
"""Held-out anchor evaluation seed: use only for final confirmation, never for tuning."""

VALID_ANCHOR_SEED_BANKS: tuple[str, ...] = ("dev", "heldout")
ANCHOR_SEED_BANKS: dict[str, int] = {
    "dev": DEFAULT_EVAL_SEED,
    "heldout": ANCHOR_HELDOUT_EVAL_SEED,  # use only for final confirmation, never for tuning
}


@dataclass(frozen=True)
class AnchorPoolReferenceSpec:
    """Committed SHA-256 specification for a frozen reference policy in a named anchor pool."""

    role_key: str
    net_size: str
    checkpoint_sha256: str
    seats: int


ANCHOR_POOL_V1_REFERENCE_SPECS: tuple[AnchorPoolReferenceSpec, ...] = (
    AnchorPoolReferenceSpec(
        role_key="rwakc2-a-001:u12232",
        net_size="S",
        checkpoint_sha256="585b718f470a18c0ce7ee5de1d40807f4e79ab2ca9eae1c47efa8c221656157a",
        seats=4,
    ),
    AnchorPoolReferenceSpec(
        role_key="rwak4-a-002:u7090",
        net_size="S",
        checkpoint_sha256="770a7cba750c86edb9c748d92277442edf012bf1f7b0153f80ba18b4cd917c96",
        seats=4,
    ),
)
ANCHOR_POOL_V1_OPPONENT_SEAT_COUNTS: tuple[int, ...] = (4, 4, 4, 4)

ANCHOR_POOL_V2_REFERENCE_SPECS: tuple[AnchorPoolReferenceSpec, ...] = (
    AnchorPoolReferenceSpec(
        role_key="g1a-002:u9075",
        net_size="S",
        checkpoint_sha256="6deca8bafb8cc586289c13f4c6b2c7e3ab8b4ec0033a52485cc850c590d07450",
        seats=4,
    ),
    AnchorPoolReferenceSpec(
        role_key="rwakc2-a-001:u12232",
        net_size="S",
        checkpoint_sha256="585b718f470a18c0ce7ee5de1d40807f4e79ab2ca9eae1c47efa8c221656157a",
        seats=3,
    ),
    AnchorPoolReferenceSpec(
        role_key="mnrc1t01-043:u5360",
        net_size="M",
        checkpoint_sha256="b597ea512830628cc153adb5461d9cb5081c9acb66bc02c0fc393135ffaf575b",
        seats=3,
    ),
)
ANCHOR_POOL_V2_SCRIPTED_OPPONENTS: tuple[OpponentPolicy, ...] = (
    "cut_off",
    "corpse_vulture",
    "wall_pincher",
    "ambusher",
)
ANCHOR_POOL_V2_SCRIPTED_SEATS: tuple[int, ...] = (1, 2, 2, 1)
ANCHOR_POOL_V2_OPPONENT_SEAT_COUNTS: tuple[int, ...] = (4, 3, 3, 1, 2, 2, 1)

ANCHOR_POOL_V2_NOG1_REFERENCE_SPECS: tuple[AnchorPoolReferenceSpec, ...] = (
    AnchorPoolReferenceSpec(
        role_key="rwakc2-a-001:u12232",
        net_size="S",
        checkpoint_sha256="585b718f470a18c0ce7ee5de1d40807f4e79ab2ca9eae1c47efa8c221656157a",
        seats=3,
    ),
    AnchorPoolReferenceSpec(
        role_key="mnrc1t01-043:u5360",
        net_size="M",
        checkpoint_sha256="b597ea512830628cc153adb5461d9cb5081c9acb66bc02c0fc393135ffaf575b",
        seats=5,
    ),
)
ANCHOR_POOL_V2_NOG1_SCRIPTED_OPPONENTS: tuple[OpponentPolicy, ...] = (
    "cut_off",
    "corpse_vulture",
    "wall_pincher",
    "ambusher",
    "coiler",
    "head_evader",
)
ANCHOR_POOL_V2_NOG1_SCRIPTED_SEATS: tuple[int, ...] = (1, 2, 2, 1, 1, 1)
ANCHOR_POOL_V2_NOG1_OPPONENT_SEAT_COUNTS: tuple[int, ...] = (3, 5, 1, 2, 2, 1, 1, 1)

_T = TypeVar("_T")

ANCHOR_CANDIDATE_REUSE_KEY_FIELDS: tuple[str, ...] = (
    "arena_radius",
    "num_envs",
    "num_snakes",
    "learner_slots",
    "burnin_ticks",
    "window_ticks",
    "greedy",
    "seed",
    "candidate_sha256",
    "reference_sha256s",
    "scripted_opponents",
)

_ANCHOR_WORLD_SEED_STREAM: int = 3100
_ANCHOR_SEAT_SEED_STREAM_BASE: int = 3200
_ANCHOR_CAND_GEN_SALT: int = 0x517C_C1B7_2722_0A95
_ANCHOR_BOOTSTRAP_SALT: int = 0xA5A5_5A5A_F0F0_0F0F
_ANCHOR_PAIRED_BOOTSTRAP_SALT: int = 0xC3D2_E1F0_96A5_5A69


def parse_anchor_scripted_opponents(
    value: str | Sequence[str] | None,
) -> tuple[OpponentPolicy, ...]:
    """Parse scripted opponent list for anchor evaluation (``'none'`` disables scripted seats)."""
    if value is None:
        return DEFAULT_ANCHOR_SCRIPTED_OPPONENTS
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned or cleaned.lower() == "none":
            return ()
        return parse_opponent_policies(
            cleaned,
            field_name="anchor_scripted_opponents",
            allow_empty=True,
        )
    items = [str(x).strip() for x in value if str(x).strip()]
    if not items or (len(items) == 1 and items[0].lower() == "none"):
        return ()
    return parse_opponent_policies(
        items,
        field_name="anchor_scripted_opponents",
        allow_empty=True,
    )


def validate_anchor_temperature(
    value: float | int | str,
    *,
    field_name: str = "temperature",
) -> float:
    """Validate and canonicalize a non-negative finite action temperature."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a non-negative float, got {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a non-negative float, got {value!r}") from exc
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0.0, got {value!r}")
    return 0.0 if parsed == 0.0 else round(parsed, 8)


def format_anchor_temperature(temperature: float) -> str:
    """Format a validated action temperature concisely for labels and CLI/env serialization."""
    t_val = validate_anchor_temperature(temperature)
    if t_val == 0.0:
        return "0"
    if t_val == float(int(t_val)):
        return f"{int(t_val)}.0"
    return f"{t_val:g}"


def _temperature_unit_slug(temperature: float) -> str:
    t_val = validate_anchor_temperature(temperature)
    if t_val == 0.0:
        return "0"
    return f"{t_val:g}".replace("-", "m").replace(".", "p")


def parse_anchor_temperatures(
    temperature: float | int | str | None = None,
    temperatures: str | Sequence[float | int | str] | None = None,
) -> tuple[float, ...]:
    """Parse ``--anchor-temperature`` or CSV ``--anchor-temperatures`` (default ``(1.0,)``)."""
    if temperature is not None and temperatures is not None:
        raise ValueError("Specify either anchor_temperature or anchor_temperatures, not both")
    if temperature is not None:
        return (validate_anchor_temperature(temperature, field_name="anchor_temperature"),)
    if temperatures is None:
        return (DEFAULT_ANCHOR_TEMPERATURE,)
    if isinstance(temperatures, str):
        raw_items: list[float | int | str] = [
            tok.strip() for tok in temperatures.split(",") if tok.strip()
        ]
    else:
        raw_items = []
        for item in temperatures:
            if isinstance(item, str):
                raw_items.extend(tok.strip() for tok in item.split(",") if tok.strip())
            else:
                raw_items.append(item)
    if not raw_items:
        raise ValueError("anchor_temperatures must contain at least one temperature")
    deduped: list[float] = []
    seen: set[float] = set()
    for raw in raw_items:
        val = validate_anchor_temperature(raw, field_name="anchor_temperatures")
        if val not in seen:
            seen.add(val)
            deduped.append(val)
    return tuple(deduped)


def normalize_anchor_headline_metric(metric: str | None) -> str:
    """Validate anchor headline metric choice (``'window'`` or ``'final'``)."""
    if metric is None:
        return DEFAULT_ANCHOR_HEADLINE_METRIC
    cleaned = str(metric).strip().lower()
    if cleaned in ("window", "window_arena_mass_share"):
        return "window"
    if cleaned in ("final", "end", "final_arena_mass_share"):
        return "final"
    raise ValueError(
        f"anchor headline_metric must be one of {VALID_ANCHOR_HEADLINE_METRICS}, got {metric!r}"
    )


def normalize_anchor_pool(pool: str | None) -> str | None:
    """Validate optional named anchor reference pool (``'v1'``, ``'v2'``, or ``'v2_nog1'``)."""
    if pool is None:
        return None
    cleaned = str(pool).strip().lower()
    if not cleaned:
        return None
    if cleaned not in VALID_ANCHOR_POOLS:
        raise ValueError(f"anchor_pool must be one of {VALID_ANCHOR_POOLS}, got {pool!r}")
    return cleaned


def get_anchor_pool_spec(pool: str) -> dict[str, Any]:
    """Return frozen reference specs, scripted bots, and fixed 16-seat split for ``pool``."""
    norm = normalize_anchor_pool(pool)
    if norm == "v1":
        return {
            "name": "v1",
            "reference_specs": ANCHOR_POOL_V1_REFERENCE_SPECS,
            "scripted_opponents": DEFAULT_ANCHOR_SCRIPTED_OPPONENTS,
            "opponent_seat_counts": ANCHOR_POOL_V1_OPPONENT_SEAT_COUNTS,
        }
    if norm == "v2":
        return {
            "name": "v2",
            "reference_specs": ANCHOR_POOL_V2_REFERENCE_SPECS,
            "scripted_opponents": ANCHOR_POOL_V2_SCRIPTED_OPPONENTS,
            "opponent_seat_counts": ANCHOR_POOL_V2_OPPONENT_SEAT_COUNTS,
        }
    if norm == "v2_nog1":
        return {
            "name": "v2_nog1",
            "reference_specs": ANCHOR_POOL_V2_NOG1_REFERENCE_SPECS,
            "scripted_opponents": ANCHOR_POOL_V2_NOG1_SCRIPTED_OPPONENTS,
            "opponent_seat_counts": ANCHOR_POOL_V2_NOG1_OPPONENT_SEAT_COUNTS,
        }
    raise ValueError(f"anchor_pool must be one of {VALID_ANCHOR_POOLS}, got {pool!r}")


def resolve_anchor_pool_items(
    pool: str,
    items: Sequence[_T],
    *,
    get_sha256: Callable[[_T], str],
    source_label: str = "--references",
) -> list[_T]:
    """Select and canonically order reference items matching ``pool``'s committed SHA-256s."""
    spec = get_anchor_pool_spec(pool)
    ref_specs: tuple[AnchorPoolReferenceSpec, ...] = spec["reference_specs"]
    by_sha: dict[str, _T] = {}
    for item in items:
        sha = str(get_sha256(item)).strip().lower()
        if sha not in by_sha:
            by_sha[sha] = item

    missing: list[str] = []
    ordered: list[_T] = []
    for r_spec in ref_specs:
        req_sha = r_spec.checkpoint_sha256.lower()
        found = by_sha.get(req_sha)
        if found is None:
            missing.append(f"{r_spec.role_key} ({r_spec.net_size}, sha256={req_sha[:16]}...)")
        else:
            ordered.append(found)

    if missing:
        raise ValueError(
            f"--anchor-pool {spec['name']} requires reference checkpoints matching committed "
            f"SHA-256s via {source_label}; missing: {', '.join(missing)}"
        )
    return ordered


def normalize_anchor_seed_bank(seed_bank: str | None) -> str | None:
    """Validate optional named anchor seed bank (``'dev'`` or ``'heldout'``).

    ``'heldout'`` maps to :data:`ANCHOR_HELDOUT_EVAL_SEED` (``20270101``): use only for final
    confirmation, never for tuning.
    """
    if seed_bank is None:
        return None
    cleaned = str(seed_bank).strip().lower()
    if not cleaned:
        return None
    if cleaned not in VALID_ANCHOR_SEED_BANKS:
        raise ValueError(
            f"anchor_seed_bank must be one of {VALID_ANCHOR_SEED_BANKS}, got {seed_bank!r}"
        )
    return cleaned


def resolve_anchor_seed(
    *,
    seed: int | None = None,
    anchor_seed: int | None = None,
    seed_bank: str | None = None,
) -> tuple[int, str | None]:
    """Resolve effective anchor evaluation seed and validate seed/seed-bank consistency."""
    if seed is not None and anchor_seed is not None and int(seed) != int(anchor_seed):
        raise ValueError(f"Conflicting eval_seed={seed} and anchor_seed={anchor_seed}")
    explicit_seed = (
        int(anchor_seed) if anchor_seed is not None else (int(seed) if seed is not None else None)
    )
    norm_bank = normalize_anchor_seed_bank(seed_bank)
    if norm_bank is not None:
        bank_seed = int(ANCHOR_SEED_BANKS[norm_bank])
        if explicit_seed is not None and explicit_seed != bank_seed:
            raise ValueError(
                f"Conflicting seed={explicit_seed} and anchor_seed_bank={norm_bank!r} "
                f"(expected {bank_seed})"
            )
        return bank_seed, norm_bank
    return (DEFAULT_EVAL_SEED if explicit_seed is None else explicit_seed), None


def normalize_anchor_opponent_seat_counts(
    opponent_seat_counts: Sequence[int] | None,
    *,
    num_opponents: int,
    opp_seats: int,
) -> tuple[int, ...] | None:
    """Validate optional fixed integer seat split across ``num_opponents`` opponent roles."""
    if opponent_seat_counts is None:
        return None
    if isinstance(opponent_seat_counts, (str, bytes)) or not isinstance(
        opponent_seat_counts, Sequence
    ):
        raise ValueError(
            "opponent_seat_counts must be a sequence of positive ints, "
            f"got {opponent_seat_counts!r}"
        )
    counts: list[int] = []
    for raw_c in opponent_seat_counts:
        if isinstance(raw_c, bool) or not isinstance(raw_c, (int, np.integer)):
            raise ValueError(f"opponent_seat_counts entries must be ints >= 1, got {raw_c!r}")
        c_val = int(raw_c)
        if c_val < 1:
            raise ValueError(f"opponent_seat_counts entries must be >= 1, got {c_val}")
        counts.append(c_val)
    if len(counts) != int(num_opponents):
        raise ValueError(
            f"opponent_seat_counts length ({len(counts)}) must match total opponents "
            f"({num_opponents})"
        )
    if sum(counts) != int(opp_seats):
        raise ValueError(
            f"sum(opponent_seat_counts)={sum(counts)} must equal non-candidate seats "
            f"num_snakes - learner_slots = {opp_seats}"
        )
    return tuple(counts)


def candidate_unit_id(
    source_checkpoint_sha256: str,
    *,
    temperature: float = DEFAULT_ANCHOR_TEMPERATURE,
    reference_temperature: float = DEFAULT_ANCHOR_REFERENCE_TEMPERATURE,
) -> str:
    """Return deterministic, order-independent unit stem ``cand_<sha16>[_t...]`` for an entry."""
    sha = str(source_checkpoint_sha256).strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError(
            f"Expected 64-hex source_checkpoint_sha256, got {source_checkpoint_sha256!r}"
        )
    t_val = validate_anchor_temperature(temperature, field_name="temperature")
    rt_val = validate_anchor_temperature(
        reference_temperature,
        field_name="reference_temperature",
    )
    parts = [f"cand_{sha[:16]}"]
    if t_val != 1.0:
        parts.append(f"t{_temperature_unit_slug(t_val)}")
    if rt_val != 1.0:
        parts.append(f"rt{_temperature_unit_slug(rt_val)}")
    return "_".join(parts)


def build_anchor_candidate_reuse_key(
    *,
    arena_radius: float = 600.0,
    num_envs: int,
    num_snakes: int,
    learner_slots: int,
    burnin_ticks: int,
    window_ticks: int,
    greedy: bool,
    seed: int,
    candidate_sha256: str,
    reference_sha256s: Sequence[str],
    scripted_opponents: Sequence[str],
    temperature: float = DEFAULT_ANCHOR_TEMPERATURE,
    reference_temperature: float = DEFAULT_ANCHOR_REFERENCE_TEMPERATURE,
    opponent_seat_counts: Sequence[int] | None = None,
    anchor_pool: str | None = None,
) -> dict[str, Any]:
    """Build immutable reuse key binding a completed ``candidates/cand_*.json`` unit."""
    t_val = validate_anchor_temperature(temperature, field_name="temperature")
    rt_val = validate_anchor_temperature(
        reference_temperature,
        field_name="reference_temperature",
    )
    norm_pool = normalize_anchor_pool(anchor_pool)
    out: dict[str, Any] = {
        "arena_radius": round(float(arena_radius), 4),
        "num_envs": int(num_envs),
        "num_snakes": int(num_snakes),
        "learner_slots": int(learner_slots),
        "burnin_ticks": int(burnin_ticks),
        "window_ticks": int(window_ticks),
        "greedy": bool(greedy),
        "seed": int(seed),
        "candidate_sha256": str(candidate_sha256),
        "reference_sha256s": [str(s) for s in reference_sha256s],
        "scripted_opponents": [str(s) for s in scripted_opponents],
    }
    if not greedy and (t_val != 1.0 or rt_val != 1.0):
        out["temperature"] = t_val
        out["reference_temperature"] = rt_val
    if opponent_seat_counts is not None:
        out["opponent_seat_counts"] = [int(c) for c in opponent_seat_counts]
    if norm_pool is not None:
        out["anchor_pool"] = norm_pool
    return out


def _effective_reuse_key_temperatures(rk: Mapping[str, Any]) -> tuple[float, float]:
    """Return effective ``(candidate_temperature, reference_temperature)`` for a reuse key."""
    is_greedy = bool(rk.get("greedy", False))
    default_t = 0.0 if is_greedy else 1.0
    raw_t = rk.get("temperature", default_t)
    raw_rt = rk.get("reference_temperature", default_t)
    return (
        validate_anchor_temperature(raw_t, field_name="reuse_key.temperature"),
        validate_anchor_temperature(raw_rt, field_name="reuse_key.reference_temperature"),
    )


def extract_anchor_candidate_reuse_key(unit_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Extract and validate ``reuse_key`` from a completed candidate unit JSON."""
    if not isinstance(unit_payload, Mapping):
        raise ValueError(
            f"Anchor candidate unit payload must be a dict, got {type(unit_payload)!r}"
        )
    rk = unit_payload.get("reuse_key")
    if not isinstance(rk, Mapping):
        raise ValueError("Anchor candidate unit payload missing 'reuse_key' mapping")
    missing = [k for k in ANCHOR_CANDIDATE_REUSE_KEY_FIELDS if k not in rk]
    if missing:
        raise ValueError(f"Anchor candidate unit reuse_key missing required fields: {missing}")
    if not isinstance(rk["greedy"], bool):
        raise ValueError(f"Anchor candidate reuse_key.greedy must be bool, got {rk['greedy']!r}")
    if not isinstance(rk["reference_sha256s"], Sequence) or isinstance(
        rk["reference_sha256s"], (str, bytes)
    ):
        raise ValueError("Anchor candidate reuse_key.reference_sha256s must be a list")
    if not isinstance(rk["scripted_opponents"], Sequence) or isinstance(
        rk["scripted_opponents"], (str, bytes)
    ):
        raise ValueError("Anchor candidate reuse_key.scripted_opponents must be a list")
    raw_seat_counts = rk.get("opponent_seat_counts")
    if raw_seat_counts is not None and (
        not isinstance(raw_seat_counts, Sequence) or isinstance(raw_seat_counts, (str, bytes))
    ):
        raise ValueError("Anchor candidate reuse_key.opponent_seat_counts must be a list")
    eff_t, eff_rt = _effective_reuse_key_temperatures(rk)
    return build_anchor_candidate_reuse_key(
        arena_radius=float(rk["arena_radius"]),
        num_envs=int(rk["num_envs"]),
        num_snakes=int(rk["num_snakes"]),
        learner_slots=int(rk["learner_slots"]),
        burnin_ticks=int(rk["burnin_ticks"]),
        window_ticks=int(rk["window_ticks"]),
        greedy=bool(rk["greedy"]),
        seed=int(rk["seed"]),
        candidate_sha256=str(rk["candidate_sha256"]),
        reference_sha256s=[str(x) for x in rk["reference_sha256s"]],
        scripted_opponents=[str(x) for x in rk["scripted_opponents"]],
        temperature=(1.0 if bool(rk["greedy"]) else eff_t),
        reference_temperature=(1.0 if bool(rk["greedy"]) else eff_rt),
        opponent_seat_counts=(
            [int(x) for x in raw_seat_counts] if raw_seat_counts is not None else None
        ),
        anchor_pool=(str(rk["anchor_pool"]) if rk.get("anchor_pool") is not None else None),
    )


def validate_anchor_candidate_unit_reuse(
    unit_id: str,
    unit_payload: Mapping[str, Any],
    expected_key: Mapping[str, Any],
    *,
    require_telemetry: bool = False,
) -> None:
    """Raise ``ValueError`` if ``unit_payload`` disagrees with ``expected_key`` on any field."""
    if unit_payload.get("namespace") not in (None, V3_PPO_NAMESPACE):
        raise ValueError(
            f"Foreign anchor candidate unit namespace {unit_payload.get('namespace')!r} "
            f"!= {V3_PPO_NAMESPACE!r}"
        )
    actual = extract_anchor_candidate_reuse_key(unit_payload)
    mismatches = {
        k: (actual.get(k), expected_key.get(k))
        for k in ANCHOR_CANDIDATE_REUSE_KEY_FIELDS
        if actual.get(k) != expected_key.get(k)
    }
    act_t, act_rt = _effective_reuse_key_temperatures(actual)
    exp_t, exp_rt = _effective_reuse_key_temperatures(expected_key)
    if act_t != exp_t:
        mismatches["temperature"] = (act_t, exp_t)
    if act_rt != exp_rt:
        mismatches["reference_temperature"] = (act_rt, exp_rt)
    for opt_key in ("opponent_seat_counts", "anchor_pool"):
        if actual.get(opt_key) != expected_key.get(opt_key):
            mismatches[opt_key] = (actual.get(opt_key), expected_key.get(opt_key))
    if mismatches:
        detail = ", ".join(
            f"{k}={got!r} != expected {exp!r}" for k, (got, exp) in mismatches.items()
        )
        raise ValueError(f"Staged/existing candidate unit {unit_id} reuse-key mismatch: {detail}")
    if require_telemetry:
        cand_res = unit_payload.get("candidate_result")
        if not isinstance(cand_res, Mapping) or not isinstance(cand_res.get("telemetry"), Mapping):
            raise ValueError(
                f"Staged/existing candidate unit {unit_id} lacks 'telemetry' required by "
                "--anchor-telemetry"
            )


def build_anchor_seat_assignment(
    num_envs: int,
    num_snakes: int,
    learner_slots: int,
    num_opponents: int,
    *,
    seed: int,
    opponent_seat_counts: Sequence[int] | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build fixed SplitMix64-seeded ``(E, N)`` role assignment identical for every candidate.

    Role ``0`` denotes the candidate's ``learner_slots`` seats in each world; roles
    ``1 .. num_opponents`` denote the reference policies followed by the scripted opponents.
    When ``opponent_seat_counts`` is provided, each opponent role receives its exact specified
    seat count in every world; otherwise remainder seats rotate evenly across worlds, and all
    ``N`` seats in each world ``e`` are permuted across spawn slots using
    ``rng_u63_np(seed, 3200 + e, 77, slots)``.
    """
    e_cnt = int(num_envs)
    n_cnt = int(num_snakes)
    m_cand = int(learner_slots)
    k_opp = int(num_opponents)
    if e_cnt < 1:
        raise ValueError(f"num_envs must be >= 1, got {e_cnt}")
    if n_cnt < 2:
        raise ValueError(f"num_snakes must be >= 2, got {n_cnt}")
    if not (1 <= m_cand <= n_cnt):
        raise ValueError(f"learner_slots must be in 1..{n_cnt}, got {m_cand}")
    opp_seats = n_cnt - m_cand
    if opp_seats > 0 and k_opp < 1:
        raise ValueError(
            f"Anchor evaluation with learner_slots={m_cand} < num_snakes={n_cnt} requires at "
            "least 1 reference policy or scripted opponent."
        )
    if opp_seats == 0 and k_opp > 0:
        raise ValueError(
            f"learner_slots={m_cand} occupies all num_snakes={n_cnt} seats; opponent pool cannot "
            f"be assigned ({k_opp} opponents supplied)."
        )
    fixed_counts = normalize_anchor_opponent_seat_counts(
        opponent_seat_counts,
        num_opponents=k_opp,
        opp_seats=opp_seats,
    )

    role_grid = np.zeros((e_cnt, n_cnt), dtype=np.int64)
    slots = np.arange(n_cnt, dtype=np.int64)
    for e_idx in range(e_cnt):
        if opp_seats == 0:
            row = np.zeros((n_cnt,), dtype=np.int64)
        elif fixed_counts is not None:
            roles_list: list[int] = [0] * m_cand
            for opp_idx, seat_c in enumerate(fixed_counts):
                roles_list.extend([opp_idx + 1] * seat_c)
            row = np.asarray(roles_list, dtype=np.int64)
        else:
            base_cnt = opp_seats // k_opp
            rem_cnt = opp_seats % k_opp
            roles_list = [0] * m_cand
            for opp_idx in range(k_opp):
                extra = 1 if ((opp_idx - e_idx) % k_opp) < rem_cnt else 0
                roles_list.extend([opp_idx + 1] * (base_cnt + extra))
            row = np.asarray(roles_list, dtype=np.int64)
        keys = rng_u63_np(int(seed), _ANCHOR_SEAT_SEED_STREAM_BASE + e_idx, 77, slots)
        order = np.argsort(keys, kind="mergesort")
        role_grid[e_idx] = row[order]

    return torch.as_tensor(role_grid, dtype=torch.int64, device=device)


def _bootstrap_world_ratio_ci(
    num_w: np.ndarray,
    den_w: np.ndarray,
    *,
    bs_idx: np.ndarray | None,
    scale: float = 1.0,
    zero_den_default: float = 0.0,
    smooth_num: float = 0.0,
    smooth_den: float = 0.0,
    decimals: int = 6,
) -> tuple[float, list[float]]:
    """Compute pooled ratio ``scale * (sum(num_w) + smooth_num) / (sum(den_w) + smooth_den)``
    and its 95% world-bootstrap CI.
    """
    tot_num = float(num_w.sum()) + float(smooth_num)
    tot_den = float(den_w.sum()) + float(smooth_den)
    if tot_den > 0.0:
        pt = float(scale) * (tot_num / tot_den)
    else:
        pt = float(zero_den_default)

    pt_r = round(pt, decimals)
    if bs_idx is None or int(num_w.shape[0]) <= 1:
        return pt_r, [pt_r, pt_r]

    bs_n = num_w[bs_idx].sum(axis=1).astype(np.float64) + float(smooth_num)
    bs_d = den_w[bs_idx].sum(axis=1).astype(np.float64) + float(smooth_den)
    bs_val = np.where(
        bs_d > 0.0,
        float(scale) * (bs_n / np.maximum(bs_d, 1e-12)),
        float(zero_den_default),
    )
    lo, hi = np.percentile(bs_val, [2.5, 97.5])
    return pt_r, [round(float(lo), decimals), round(float(hi), decimals)]


def _build_opponent_descriptors(
    references: Sequence[LoadedEvalPolicy],
    scripted_opponents: Sequence[OpponentPolicy],
) -> list[dict[str, Any]]:
    """Build ordered metadata dicts for roles ``1 .. len(references) + len(scripted_opponents)``."""
    out: list[dict[str, Any]] = []
    for r_idx, ref_pol in enumerate(references):
        out.append(
            {
                "role_id": r_idx + 1,
                "opponent_key": f"ref:{ref_pol.label}",
                "kind": "reference_policy",
                "label": ref_pol.label,
                "net_size": ref_pol.net_size,
                "checkpoint_sha256": ref_pol.source_checkpoint_sha256,
                "checkpoint_path": ref_pol.source_checkpoint_path,
                "updates_completed": int(ref_pol.updates_completed),
                "agent_steps_collected": int(ref_pol.agent_steps_collected),
            }
        )
    base_role = len(references) + 1
    for s_idx, opp_name in enumerate(scripted_opponents):
        out.append(
            {
                "role_id": base_role + s_idx,
                "opponent_key": f"scripted:{opp_name}",
                "kind": "scripted",
                "label": str(opp_name),
                "policy": str(opp_name),
                "net_size": None,
                "checkpoint_sha256": None,
                "checkpoint_path": None,
            }
        )
    return out


@torch.no_grad()
def evaluate_single_anchor_candidate(
    candidate: LoadedEvalPolicy,
    references: Sequence[LoadedEvalPolicy],
    *,
    scripted_opponents: Sequence[OpponentPolicy] | str | None = None,
    opponent_seat_counts: Sequence[int] | None = None,
    num_envs: int = DEFAULT_ANCHOR_NUM_ENVS,
    learner_slots: int = DEFAULT_ANCHOR_LEARNER_SLOTS,
    burnin_ticks: int = DEFAULT_ANCHOR_BURNIN_TICKS,
    window_ticks: int = DEFAULT_ANCHOR_WINDOW_TICKS,
    greedy: bool = False,
    temperature: float = DEFAULT_ANCHOR_TEMPERATURE,
    reference_temperature: float = DEFAULT_ANCHOR_REFERENCE_TEMPERATURE,
    telemetry: bool = DEFAULT_ANCHOR_TELEMETRY,
    seed: int = DEFAULT_EVAL_SEED,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    deterministic: bool = True,
    arena_radius: float | None = None,
    should_stop: Callable[[], bool] | None = None,
    num_snakes: int | None = None,
) -> dict[str, Any]:
    """Evaluate one candidate policy against the fixed reference + scripted pool.

    ``arena_radius`` / ``num_snakes`` (default ``None``) set the eval world explicitly; the
    candidate and references may then differ in world size only.

    Resets all RNG state and world/generator seeds strictly from ``seed`` inside
    :func:`preserve_rng_state` so the result for ``candidate`` is bit-identical on CPU regardless
    of whether ``candidate`` is evaluated alone or alongside any other candidates.
    """
    e_cnt = int(num_envs)
    m_cand = int(learner_slots)
    burnin = int(burnin_ticks)
    window = int(window_ticks)
    if e_cnt < 1:
        raise ValueError(f"num_envs must be >= 1, got {e_cnt}")
    if burnin < 0:
        raise ValueError(f"burnin_ticks must be >= 0, got {burnin}")
    if window < 1:
        raise ValueError(f"window_ticks must be >= 1, got {window}")

    t_val = validate_anchor_temperature(temperature, field_name="temperature")
    rt_val = validate_anchor_temperature(
        reference_temperature,
        field_name="reference_temperature",
    )
    if greedy and (t_val != 1.0 or rt_val != 1.0):
        raise ValueError(
            "Cannot combine greedy=True with explicit temperature/reference_temperature; "
            "pass temperature=0.0 (and reference_temperature=0.0 if desired) instead."
        )
    if greedy:
        cand_greedy = True
        cand_act_temp = 1.0
        ref_greedy = True
        ref_act_temp = 1.0
        reported_temp = 0.0
        reported_ref_temp = 0.0
    else:
        cand_greedy = t_val == 0.0
        cand_act_temp = 1.0 if cand_greedy else t_val
        ref_greedy = rt_val == 0.0
        ref_act_temp = 1.0 if ref_greedy else rt_val
        reported_temp = t_val
        reported_ref_temp = rt_val

    scripted_tuple = parse_anchor_scripted_opponents(scripted_opponents)
    all_neural: list[LoadedEvalPolicy] = [candidate, *references]
    if arena_radius is not None and float(arena_radius) <= 0.0:
        raise ValueError(f"arena_radius must be > 0, got {arena_radius}")
    game_cfg: GameV3Config = validate_compatible_policies(
        all_neural, arena_radius=arena_radius, num_snakes=num_snakes
    )
    n_cnt = int(game_cfg.num_snakes)
    num_refs = len(references)
    num_scripted = len(scripted_tuple)
    num_opponents = num_refs + num_scripted
    num_roles = 1 + num_opponents

    dev = next(candidate.model.parameters()).device
    for pol in all_neural:
        pol.model.eval()

    total_ticks = burnin + window
    t_wall0 = time.perf_counter()

    with preserve_rng_state():
        if dev.type == "cpu" and deterministic:
            configure_determinism(True)
        seed_everything(int(seed))

        world_seeds = derive_world_seeds(int(seed), e_cnt, stream_id=_ANCHOR_WORLD_SEED_STREAM)
        sim = GameV3Sim(game_cfg, num_envs=e_cnt, device=dev, seeds=world_seeds)

        seat_role = build_anchor_seat_assignment(
            e_cnt,
            n_cnt,
            m_cand,
            num_opponents,
            seed=int(seed),
            opponent_seat_counts=opponent_seat_counts,
            device=dev,
        )
        seats_per_world_np = (
            torch.stack([(seat_role == r_idx).sum(dim=1) for r_idx in range(num_roles)], dim=1)
            .cpu()
            .numpy()
        )

        # Group neural seats by ObsLayout (single fused batch when candidate & refs match).
        seat_role_flat = seat_role.reshape(-1)
        flat_idx_by_neural: list[torch.Tensor] = [
            torch.nonzero(seat_role_flat == r_idx, as_tuple=False).squeeze(1)
            for r_idx in range(num_refs + 1)
        ]
        unique_layouts = list(dict.fromkeys(pol.obs_layout for pol in all_neural))
        neural_obs_groups: list[
            tuple[LearnerIndex, ObservationBatch, list[tuple[int, torch.Tensor]]]
        ] = []
        for grp_layout in unique_layouts:
            grp_roles = [r_i for r_i, pol in enumerate(all_neural) if pol.obs_layout == grp_layout]
            grp_mask = torch.zeros((e_cnt, n_cnt), dtype=torch.bool, device=dev)
            for r_i in grp_roles:
                grp_mask = grp_mask | (seat_role == r_i)
            grp_idx = LearnerIndex(sim, grp_mask)
            grp_obs = allocate_obs_batch(sim, grp_idx, obs_config=grp_layout.obs_config)
            assert_obs_batch_matches_layout(
                grp_obs,
                grp_layout,
                batch_rows=int(grp_idx.count),
                context="anchor_eval.neural_obs",
            )
            grp_flat_roles = seat_role_flat[grp_mask.reshape(-1)]
            grp_sub = [
                (r_i, torch.nonzero(grp_flat_roles == r_i, as_tuple=False).squeeze(1))
                for r_i in grp_roles
            ]
            neural_obs_groups.append((grp_idx, grp_obs, grp_sub))

        scripted_role_masks: dict[OpponentPolicy, torch.Tensor] = {}
        for s_idx, opp_kind in enumerate(scripted_tuple):
            role_id = num_refs + 1 + s_idx
            role_mask = seat_role == role_id
            if opp_kind in scripted_role_masks:
                scripted_role_masks[opp_kind] = scripted_role_masks[opp_kind] | role_mask
            else:
                scripted_role_masks[opp_kind] = role_mask

        gens: list[torch.Generator | None] = [
            _make_action_generator(dev, int(seed) ^ _ANCHOR_CAND_GEN_SALT),
            *[
                _make_action_generator(dev, int(seed) ^ (0x9E37_79B9 * (r_idx + 101)))
                for r_idx in range(num_refs)
            ],
        ]

        # Zero-host-sync per-world accumulators over the post-burn-in window.
        eff_telemetry = bool(telemetry)
        acted_steps_wr = torch.zeros((e_cnt, num_roles), dtype=torch.int64, device=dev)
        survived_ticks_wr = torch.zeros((e_cnt, num_roles), dtype=torch.int64, device=dev)
        survived_len_sum_wr = torch.zeros((e_cnt, num_roles), dtype=torch.int64, device=dev)
        deaths_wr = torch.zeros((e_cnt, num_roles), dtype=torch.int64, device=dev)
        kills_wr = torch.zeros((e_cnt, num_roles), dtype=torch.int64, device=dev)

        kill_cols = num_roles + 1  # killer_role 0..R-1, plus R = wall
        kill_mat_1d = torch.zeros((e_cnt * num_roles * kill_cols,), dtype=torch.int64, device=dev)
        world_ids_en = torch.arange(e_cnt, dtype=torch.int64, device=dev)[:, None].expand(
            e_cnt, n_cnt
        )
        zeros_en_i64 = torch.zeros((e_cnt, n_cnt), dtype=torch.int64, device=dev)
        boost_steps_wr: torch.Tensor | None = None
        death_len_sum_wr: torch.Tensor | None = None
        cand_death_cause_by_killer_1d: torch.Tensor | None = None
        cand_seat_mask: torch.Tensor | None = None
        if eff_telemetry:
            boost_steps_wr = torch.zeros((e_cnt, num_roles), dtype=torch.int64, device=dev)
            death_len_sum_wr = torch.zeros((e_cnt, num_roles), dtype=torch.int64, device=dev)
            cand_death_cause_by_killer_1d = torch.zeros(
                (e_cnt * kill_cols * 4,), dtype=torch.int64, device=dev
            )
            cand_seat_mask = seat_role == 0

        world_actions_flat = torch.full((e_cnt * n_cnt,), 2, dtype=torch.long, device=dev)
        last_progress_mono = time.perf_counter()

        for tick in range(total_ticks):
            if should_stop is not None and (tick % 16 == 0) and should_stop():
                raise StopRequestedError(
                    f"Stop requested during anchor evaluation of {candidate.label!r} at tick {tick}"
                )
            now_mono = time.perf_counter()
            if (now_mono - last_progress_mono) >= 90.0:
                phase_stamp(
                    "anchor_eval",
                    "PROGRESS",
                    candidate=candidate.label,
                    tick=tick,
                    total_ticks=total_ticks,
                    elapsed_sec=round(now_mono - t_wall0, 2),
                )
                last_progress_mono = now_mono

            acted_es = sim.alive & (~sim.truncated_pending)
            world_actions_flat.fill_(2)

            for grp_idx, grp_obs, grp_sub in neural_obs_groups:
                if int(grp_idx.count) == 0:
                    continue
                build_obs(sim, learner_index=grp_idx, out=grp_obs)
                for r_idx, sub_idx in grp_sub:
                    if int(sub_idx.numel()) == 0:
                        continue
                    pol_greedy = cand_greedy if r_idx == 0 else ref_greedy
                    pol_temp = cand_act_temp if r_idx == 0 else ref_act_temp
                    acts_r = act_policy_chunked(
                        all_neural[r_idx],
                        grp_obs.raster_s1.index_select(0, sub_idx),
                        grp_obs.raster_s4.index_select(0, sub_idx),
                        grp_obs.raster_s16.index_select(0, sub_idx),
                        grp_obs.scalars.index_select(0, sub_idx),
                        grp_obs.action_mask.index_select(0, sub_idx),
                        greedy=pol_greedy,
                        temperature=pol_temp,
                        generator=gens[r_idx],
                    )
                    world_actions_flat.index_copy_(0, flat_idx_by_neural[r_idx], acts_r)

            world_actions = scripted_multi_opponent_actions(
                sim,
                scripted_role_masks,
                world_actions_flat.view(e_cnt, n_cnt),
            )

            in_window = tick >= burnin
            if eff_telemetry and in_window:
                pre_hx = sim.head_pos[:, :, 0].clone()
                pre_hy = sim.head_pos[:, :, 1].clone()
                pre_theta = sim.theta.clone()
                pre_len = sim.length.clone()
                pre_accum = sim.dist_accum_fp.clone()
                pre_boost_ticks = sim.boost_ticks.clone()

            info = sim.step(world_actions, truncate=False)

            if in_window:
                died_es = acted_es & info.died
                survived_es = acted_es & (~info.died)
                acted_steps_wr.scatter_add_(1, seat_role, acted_es.to(torch.int64))
                survived_ticks_wr.scatter_add_(1, seat_role, survived_es.to(torch.int64))
                survived_len_sum_wr.scatter_add_(
                    1,
                    seat_role,
                    torch.where(survived_es, info.length.to(torch.int64), zeros_en_i64),
                )
                deaths_wr.scatter_add_(1, seat_role, died_es.to(torch.int64))

                ks = info.killer_id
                killer_role = seat_role.gather(1, ks.clamp(0, n_cnt - 1).to(torch.int64))
                non_friendly_kill = died_es & (ks >= 0) & (killer_role != seat_role)
                kills_wr.scatter_add_(1, killer_role, non_friendly_kill.to(torch.int64))
                killer_col = torch.where(
                    ks >= 0,
                    killer_role,
                    torch.full_like(seat_role, num_roles),
                )
                flat_km_key = (
                    world_ids_en * (num_roles * kill_cols) + seat_role * kill_cols + killer_col
                ).reshape(-1)
                kill_mat_1d.index_put_(
                    (flat_km_key,),
                    died_es.reshape(-1).to(torch.int64),
                    accumulate=True,
                )

                if eff_telemetry:
                    assert boost_steps_wr is not None
                    assert death_len_sum_wr is not None
                    assert cand_death_cause_by_killer_1d is not None
                    assert cand_seat_mask is not None
                    boosting_es = (
                        acted_es
                        & (world_actions >= NUM_TURN_LEVELS)
                        & (pre_len > int(game_cfg.min_boost_length))
                    )
                    boost_steps_wr.scatter_add_(1, seat_role, boosting_es.to(torch.int64))
                    death_len_sum_wr.scatter_add_(
                        1,
                        seat_role,
                        torch.where(died_es, info.prev_length.to(torch.int64), zeros_en_i64),
                    )
                    causes = classify_step_deaths(
                        sim,
                        acted_es=acted_es,
                        world_actions=world_actions,
                        pre_hx=pre_hx,
                        pre_hy=pre_hy,
                        pre_theta=pre_theta,
                        pre_len=pre_len,
                        pre_accum=pre_accum,
                        pre_boost_ticks=pre_boost_ticks,
                        died=info.died,
                        killer_id=info.killer_id,
                    )
                    cand_died_es = died_es & cand_seat_mask
                    ck_key = (
                        (world_ids_en * kill_cols + killer_col) * 4 + causes.clamp(0, 3)
                    ).reshape(-1)
                    cand_death_cause_by_killer_1d.index_put_(
                        (ck_key,),
                        cand_died_es.reshape(-1).to(torch.int64),
                        accumulate=True,
                    )

        end_alive = sim.alive & (~sim.truncated_pending)
        alive_at_end_wr = torch.zeros((e_cnt, num_roles), dtype=torch.int64, device=dev)
        final_mass_wr = torch.zeros((e_cnt, num_roles), dtype=torch.int64, device=dev)
        alive_at_end_wr.scatter_add_(1, seat_role, end_alive.to(torch.int64))
        final_mass_wr.scatter_add_(
            1,
            seat_role,
            torch.where(end_alive, sim.length.to(torch.int64), zeros_en_i64),
        )

        synchronize_device(dev)
        wall_seconds = time.perf_counter() - t_wall0

    acted_np = acted_steps_wr.cpu().numpy()
    surv_ticks_np = survived_ticks_wr.cpu().numpy()
    surv_len_np = survived_len_sum_wr.cpu().numpy()
    deaths_np = deaths_wr.cpu().numpy()
    kills_np = kills_wr.cpu().numpy()
    alive_at_end_np = alive_at_end_wr.cpu().numpy()
    final_mass_np = final_mass_wr.cpu().numpy()
    kill_mat_np = kill_mat_1d.view(e_cnt, num_roles, kill_cols).cpu().numpy()
    boost_steps_np = boost_steps_wr.cpu().numpy() if boost_steps_wr is not None else None
    death_len_sum_np = death_len_sum_wr.cpu().numpy() if death_len_sum_wr is not None else None
    cand_ck_np = (
        cand_death_cause_by_killer_1d.view(e_cnt, kill_cols, 4).cpu().numpy()
        if cand_death_cause_by_killer_1d is not None
        else None
    )

    return _summarize_single_anchor_candidate(
        candidate=candidate,
        references=references,
        scripted_opponents=scripted_tuple,
        game_cfg=game_cfg,
        num_envs=e_cnt,
        learner_slots=m_cand,
        burnin_ticks=burnin,
        window_ticks=window,
        greedy=bool(greedy),
        temperature=reported_temp,
        reference_temperature=reported_ref_temp,
        seed=int(seed),
        bootstrap_samples=int(bootstrap_samples),
        wall_seconds=wall_seconds,
        seats_per_world_np=seats_per_world_np,
        acted_np=acted_np,
        surv_ticks_np=surv_ticks_np,
        surv_len_np=surv_len_np,
        deaths_np=deaths_np,
        kills_np=kills_np,
        alive_at_end_np=alive_at_end_np,
        final_mass_np=final_mass_np,
        kill_mat_np=kill_mat_np,
        telemetry_enabled=eff_telemetry,
        boost_steps_np=boost_steps_np,
        death_len_sum_np=death_len_sum_np,
        cand_death_cause_by_killer_np=cand_ck_np,
    )


def _summarize_single_anchor_candidate(
    *,
    candidate: LoadedEvalPolicy,
    references: Sequence[LoadedEvalPolicy],
    scripted_opponents: Sequence[OpponentPolicy],
    game_cfg: GameV3Config,
    num_envs: int,
    learner_slots: int,
    burnin_ticks: int,
    window_ticks: int,
    greedy: bool,
    temperature: float = DEFAULT_ANCHOR_TEMPERATURE,
    reference_temperature: float = DEFAULT_ANCHOR_REFERENCE_TEMPERATURE,
    seed: int,
    bootstrap_samples: int,
    wall_seconds: float,
    seats_per_world_np: np.ndarray,
    acted_np: np.ndarray,
    surv_ticks_np: np.ndarray,
    surv_len_np: np.ndarray,
    deaths_np: np.ndarray,
    kills_np: np.ndarray,
    alive_at_end_np: np.ndarray,
    final_mass_np: np.ndarray,
    kill_mat_np: np.ndarray,
    telemetry_enabled: bool | None = None,
    boost_steps_np: np.ndarray | None = None,
    death_len_sum_np: np.ndarray | None = None,
    cand_death_cause_by_killer_np: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute world-bootstrap CIs and per-opponent kill/death attribution."""
    e_cnt = int(num_envs)
    n_bs = max(0, int(bootstrap_samples))
    if e_cnt > 1 and n_bs > 0:
        rng = np.random.Generator(
            np.random.PCG64((int(seed) ^ _ANCHOR_BOOTSTRAP_SALT) & 0xFFFF_FFFF_FFFF_FFFF)
        )
        bs_idx: np.ndarray | None = rng.integers(0, e_cnt, size=(n_bs, e_cnt))
    else:
        bs_idx = None

    opp_descs = _build_opponent_descriptors(references, scripted_opponents)
    num_roles = 1 + len(opp_descs)

    c_acted_w = acted_np[:, 0]
    c_surv_ticks_w = surv_ticks_np[:, 0]
    c_surv_len_w = surv_len_np[:, 0]
    c_deaths_w = deaths_np[:, 0]
    c_opp_kills_w = kill_mat_np[:, 1:num_roles, 0].sum(axis=1)
    c_opp_deaths_w = kill_mat_np[:, 0, 1:num_roles].sum(axis=1)
    c_alive_end_w = alive_at_end_np[:, 0]
    c_final_mass_w = final_mass_np[:, 0]
    c_seats_w = seats_per_world_np[:, 0]

    final_arena_mass_w = final_mass_np.sum(axis=1)
    window_arena_mass_w = surv_len_np.sum(axis=1)

    tot_acted = int(c_acted_w.sum())
    tot_surv_ticks = int(c_surv_ticks_w.sum())
    tot_deaths = int(c_deaths_w.sum())
    tot_opp_deaths = int(c_opp_deaths_w.sum())
    tot_opp_kills = int(c_opp_kills_w.sum())
    tot_alive_end = int(c_alive_end_w.sum())
    tot_cand_seats = int(c_seats_w.sum())

    time_avg_len, time_avg_len_ci = _bootstrap_world_ratio_ci(
        c_surv_len_w,
        c_surv_ticks_w,
        bs_idx=bs_idx,
        zero_den_default=float(game_cfg.start_length),
        decimals=4,
    )
    alive_end_len, alive_end_len_ci = _bootstrap_world_ratio_ci(
        c_final_mass_w,
        c_alive_end_w,
        bs_idx=bs_idx,
        zero_den_default=0.0,
        decimals=4,
    )
    alive_end_rate, alive_end_rate_ci = _bootstrap_world_ratio_ci(
        c_alive_end_w,
        c_seats_w,
        bs_idx=bs_idx,
        decimals=6,
    )

    deaths_per_1k, deaths_per_1k_ci = _bootstrap_world_ratio_ci(
        c_deaths_w,
        c_acted_w,
        bs_idx=bs_idx,
        scale=1000.0,
        decimals=4,
    )
    opp_deaths_per_1k, opp_deaths_per_1k_ci = _bootstrap_world_ratio_ci(
        c_opp_deaths_w,
        c_acted_w,
        bs_idx=bs_idx,
        scale=1000.0,
        decimals=4,
    )

    kills_per_1k, kills_per_1k_ci = _bootstrap_world_ratio_ci(
        c_opp_kills_w,
        c_acted_w,
        bs_idx=bs_idx,
        scale=1000.0,
        decimals=4,
    )

    kd_ratio, kd_ratio_ci = _bootstrap_world_ratio_ci(
        c_opp_kills_w,
        c_opp_deaths_w,
        bs_idx=bs_idx,
        smooth_num=0.5,
        smooth_den=0.5,
        decimals=4,
    )

    final_mass_share, final_mass_share_ci = _bootstrap_world_ratio_ci(
        c_final_mass_w,
        final_arena_mass_w,
        bs_idx=bs_idx,
        zero_den_default=float(learner_slots) / float(game_cfg.num_snakes),
        decimals=6,
    )
    window_mass_share, window_mass_share_ci = _bootstrap_world_ratio_ci(
        c_surv_len_w,
        window_arena_mass_w,
        bs_idx=bs_idx,
        zero_den_default=float(learner_slots) / float(game_cfg.num_snakes),
        decimals=6,
    )

    by_opponent_list: list[dict[str, Any]] = []
    by_opponent_map: dict[str, dict[str, Any]] = {}

    for desc in opp_descs:
        r_id = int(desc["role_id"])
        kills_vs_w = kill_mat_np[:, r_id, 0]
        deaths_from_w = kill_mat_np[:, 0, r_id]
        combat_tot_w = kills_vs_w + deaths_from_w

        k_vs = int(kills_vs_w.sum())
        d_from = int(deaths_from_w.sum())

        k_vs_1k, k_vs_1k_ci = _bootstrap_world_ratio_ci(
            kills_vs_w,
            c_acted_w,
            bs_idx=bs_idx,
            scale=1000.0,
            decimals=4,
        )
        d_from_1k, d_from_1k_ci = _bootstrap_world_ratio_ci(
            deaths_from_w,
            c_acted_w,
            bs_idx=bs_idx,
            scale=1000.0,
            decimals=4,
        )
        kd_vs, kd_vs_ci = _bootstrap_world_ratio_ci(
            kills_vs_w,
            deaths_from_w,
            bs_idx=bs_idx,
            smooth_num=0.5,
            smooth_den=0.5,
            decimals=4,
        )
        kill_share_vs, kill_share_vs_ci = _bootstrap_world_ratio_ci(
            kills_vs_w,
            combat_tot_w,
            bs_idx=bs_idx,
            zero_den_default=0.5,
            decimals=6,
        )

        opp_len, opp_len_ci = _bootstrap_world_ratio_ci(
            surv_len_np[:, r_id],
            surv_ticks_np[:, r_id],
            bs_idx=bs_idx,
            zero_den_default=float(game_cfg.start_length),
            decimals=4,
        )
        opp_alive_end_len, _ = _bootstrap_world_ratio_ci(
            final_mass_np[:, r_id],
            alive_at_end_np[:, r_id],
            bs_idx=bs_idx,
            zero_den_default=0.0,
            decimals=4,
        )
        opp_end_share, opp_end_share_ci = _bootstrap_world_ratio_ci(
            final_mass_np[:, r_id],
            final_arena_mass_w,
            bs_idx=bs_idx,
            zero_den_default=0.0,
            decimals=6,
        )
        opp_d_1k, _ = _bootstrap_world_ratio_ci(
            deaths_np[:, r_id],
            acted_np[:, r_id],
            bs_idx=bs_idx,
            scale=1000.0,
            decimals=4,
        )
        opp_k_1k, _ = _bootstrap_world_ratio_ci(
            kills_np[:, r_id],
            acted_np[:, r_id],
            bs_idx=bs_idx,
            scale=1000.0,
            decimals=4,
        )

        opp_entry: dict[str, Any] = {
            **desc,
            "seats_per_world": round(float(seats_per_world_np[:, r_id].mean()), 4),
            "candidate_kills_against": k_vs,
            "candidate_kills_per_1k_agent_steps": k_vs_1k,
            "candidate_kills_per_1k_ci95": k_vs_1k_ci,
            "candidate_deaths_from": d_from,
            "candidate_deaths_per_1k_agent_steps": d_from_1k,
            "candidate_deaths_per_1k_ci95": d_from_1k_ci,
            "kill_death_ratio": kd_vs,
            "kill_death_ratio_ci95": kd_vs_ci,
            "kill_death_ratio_kills": k_vs,
            "kill_death_ratio_deaths": d_from,
            "combat_kill_share": kill_share_vs,
            "combat_kill_share_ci95": kill_share_vs_ci,
            "opponent_time_averaged_length": opp_len,
            "opponent_time_averaged_length_ci95": opp_len_ci,
            "opponent_alive_at_end_length": opp_alive_end_len,
            "opponent_final_arena_mass_share": opp_end_share,
            "opponent_final_arena_mass_share_ci95": opp_end_share_ci,
            "opponent_deaths_per_1k_agent_steps": opp_d_1k,
            "opponent_kills_per_1k_agent_steps": opp_k_1k,
        }
        by_opponent_list.append(opp_entry)
        by_opponent_map[str(desc["opponent_key"])] = opp_entry

    friendly_deaths_w = kill_mat_np[:, 0, 0]
    wall_deaths_w = kill_mat_np[:, 0, num_roles]
    friendly_d = int(friendly_deaths_w.sum())
    wall_d = int(wall_deaths_w.sum())

    friendly_d_1k, friendly_d_1k_ci = _bootstrap_world_ratio_ci(
        friendly_deaths_w,
        c_acted_w,
        bs_idx=bs_idx,
        scale=1000.0,
        decimals=4,
    )
    wall_d_1k, wall_d_1k_ci = _bootstrap_world_ratio_ci(
        wall_deaths_w,
        c_acted_w,
        bs_idx=bs_idx,
        scale=1000.0,
        decimals=4,
    )

    metrics = {
        "acted_agent_steps": tot_acted,
        "survived_agent_steps": tot_surv_ticks,
        "time_averaged_length": time_avg_len,
        "time_averaged_length_ci95": time_avg_len_ci,
        "alive_at_end_length": alive_end_len,
        "alive_at_end_length_ci95": alive_end_len_ci,
        "alive_at_end": tot_alive_end,
        "candidate_seats_total": tot_cand_seats,
        "alive_at_end_rate": alive_end_rate,
        "alive_at_end_rate_ci95": alive_end_rate_ci,
        "deaths": tot_deaths,
        "deaths_per_1k_agent_steps": deaths_per_1k,
        "deaths_per_1k_ci95": deaths_per_1k_ci,
        "deaths_by_opponent": tot_opp_deaths,
        "deaths_by_opponent_per_1k_agent_steps": opp_deaths_per_1k,
        "deaths_by_opponent_per_1k_ci95": opp_deaths_per_1k_ci,
        "kills": tot_opp_kills,
        "kills_per_1k_agent_steps": kills_per_1k,
        "kills_per_1k_ci95": kills_per_1k_ci,
        "kill_death_ratio": kd_ratio,
        "kill_death_ratio_ci95": kd_ratio_ci,
        "kill_death_ratio_kills": tot_opp_kills,
        "kill_death_ratio_deaths": tot_opp_deaths,
        "final_arena_mass_share": final_mass_share,
        "final_arena_mass_share_ci95": final_mass_share_ci,
        "window_arena_mass_share": window_mass_share,
        "window_arena_mass_share_ci95": window_mass_share_ci,
        "friendly_fire_deaths_and_kills": friendly_d,
        "friendly_fire_deaths_per_1k_agent_steps": friendly_d_1k,
        "friendly_fire_deaths_per_1k_ci95": friendly_d_1k_ci,
        "wall_deaths": wall_d,
        "wall_deaths_per_1k_agent_steps": wall_d_1k,
        "wall_deaths_per_1k_ci95": wall_d_1k_ci,
    }

    eff_cand_temp = (
        0.0 if greedy else validate_anchor_temperature(temperature, field_name="temperature")
    )
    eff_ref_temp = (
        0.0
        if greedy
        else validate_anchor_temperature(
            reference_temperature,
            field_name="reference_temperature",
        )
    )
    uid = candidate_unit_id(
        candidate.source_checkpoint_sha256,
        temperature=(1.0 if greedy else eff_cand_temp),
        reference_temperature=(1.0 if greedy else eff_ref_temp),
    )

    eff_telemetry = (
        bool(telemetry_enabled)
        if telemetry_enabled is not None
        else any(
            arr is not None
            for arr in (boost_steps_np, death_len_sum_np, cand_death_cause_by_killer_np)
        )
    )
    telemetry: dict[str, Any] | None = None
    per_world: dict[str, Any] = {
        "acted_agent_steps": [int(x) for x in c_acted_w.tolist()],
        "survived_agent_steps": [int(x) for x in c_surv_ticks_w.tolist()],
        "survived_length_sum": [int(x) for x in c_surv_len_w.tolist()],
        "window_arena_mass": [int(x) for x in window_arena_mass_w.tolist()],
        "deaths": [int(x) for x in c_deaths_w.tolist()],
        "deaths_by_opponent": [int(x) for x in c_opp_deaths_w.tolist()],
        "kills": [int(x) for x in c_opp_kills_w.tolist()],
        "alive_at_end": [int(x) for x in c_alive_end_w.tolist()],
        "final_candidate_mass": [int(x) for x in c_final_mass_w.tolist()],
        "final_arena_mass": [int(x) for x in final_arena_mass_w.tolist()],
    }

    if eff_telemetry:
        c_boost_w = (
            boost_steps_np[:, 0].astype(np.int64)
            if boost_steps_np is not None
            else np.zeros_like(c_acted_w, dtype=np.int64)
        )
        c_death_len_w = (
            death_len_sum_np[:, 0].astype(np.int64)
            if death_len_sum_np is not None
            else np.zeros_like(c_deaths_w, dtype=np.int64)
        )
        kill_cols = num_roles + 1
        if cand_death_cause_by_killer_np is not None:
            ck_np = cand_death_cause_by_killer_np.astype(np.int64)
        else:
            ck_np = np.zeros((e_cnt, kill_cols, 4), dtype=np.int64)
            ck_np[:, :num_roles, 0] = kill_mat_np[:, 0, :num_roles]
            ck_np[:, num_roles, 1] = kill_mat_np[:, 0, num_roles]

        cause_body_w = ck_np[:, :, 0].sum(axis=1)
        cause_wall_w = ck_np[:, :, 1].sum(axis=1)
        cause_own_w = ck_np[:, :, 2].sum(axis=1)
        cause_head_on_w = ck_np[:, :, 3].sum(axis=1)

        cause_opp_body = int(ck_np[:, 1:num_roles, 0].sum())
        cause_clone_body = int(ck_np[:, 0, 0].sum())
        cause_opp_head_on = int(ck_np[:, 1:num_roles, 3].sum())
        cause_clone_head_on = int(ck_np[:, 0, 3].sum())

        cause_body = int(cause_body_w.sum())
        cause_wall = int(cause_wall_w.sum())
        cause_own = int(cause_own_w.sum())
        cause_head_on = int(cause_head_on_w.sum())

        cause_body_1k, cause_body_1k_ci = _bootstrap_world_ratio_ci(
            cause_body_w, c_acted_w, bs_idx=bs_idx, scale=1000.0, decimals=4
        )
        cause_wall_1k, cause_wall_1k_ci = _bootstrap_world_ratio_ci(
            cause_wall_w, c_acted_w, bs_idx=bs_idx, scale=1000.0, decimals=4
        )
        cause_own_1k, cause_own_1k_ci = _bootstrap_world_ratio_ci(
            cause_own_w, c_acted_w, bs_idx=bs_idx, scale=1000.0, decimals=4
        )
        cause_head_on_1k, cause_head_on_1k_ci = _bootstrap_world_ratio_ci(
            cause_head_on_w, c_acted_w, bs_idx=bs_idx, scale=1000.0, decimals=4
        )

        num_refs = len(references)
        if num_refs > 0:
            ref_deaths_w = kill_mat_np[:, 0, 1 : 1 + num_refs].sum(axis=1)
        else:
            ref_deaths_w = np.zeros((e_cnt,), dtype=np.int64)
        if len(scripted_opponents) > 0:
            scripted_deaths_w = kill_mat_np[:, 0, 1 + num_refs : num_roles].sum(axis=1)
        else:
            scripted_deaths_w = np.zeros((e_cnt,), dtype=np.int64)

        ref_deaths_tot = int(ref_deaths_w.sum())
        scripted_deaths_tot = int(scripted_deaths_w.sum())
        ref_d_1k, ref_d_1k_ci = _bootstrap_world_ratio_ci(
            ref_deaths_w, c_acted_w, bs_idx=bs_idx, scale=1000.0, decimals=4
        )
        scripted_d_1k, scripted_d_1k_ci = _bootstrap_world_ratio_ci(
            scripted_deaths_w, c_acted_w, bs_idx=bs_idx, scale=1000.0, decimals=4
        )

        by_ref_policy_deaths: dict[str, int] = {}
        by_scripted_deaths: dict[str, int] = {}
        for desc in opp_descs:
            r_id = int(desc["role_id"])
            d_cnt = int(kill_mat_np[:, 0, r_id].sum())
            if desc["kind"] == "reference_policy":
                by_ref_policy_deaths[str(desc["label"])] = (
                    by_ref_policy_deaths.get(str(desc["label"]), 0) + d_cnt
                )
            else:
                by_scripted_deaths[str(desc["label"])] = (
                    by_scripted_deaths.get(str(desc["label"]), 0) + d_cnt
                )

        tot_boost_steps = int(c_boost_w.sum())
        boost_share, boost_share_ci = _bootstrap_world_ratio_ci(
            c_boost_w, c_acted_w, bs_idx=bs_idx, zero_den_default=0.0, decimals=6
        )
        tot_death_len = int(c_death_len_w.sum())
        mean_death_len, mean_death_len_ci = _bootstrap_world_ratio_ci(
            c_death_len_w, c_deaths_w, bs_idx=bs_idx, zero_den_default=0.0, decimals=4
        )

        def _death_share(cnt: int) -> float:
            return round(float(cnt) / float(tot_deaths), 6) if tot_deaths > 0 else 0.0

        telemetry = {
            "own_body_lethal_in_sim": False,
            "deaths_total": tot_deaths,
            "deaths_by_cause": {
                "wall": {
                    "deaths": cause_wall,
                    "share_of_deaths": _death_share(cause_wall),
                    "deaths_per_1k_agent_steps": cause_wall_1k,
                    "deaths_per_1k_ci95": cause_wall_1k_ci,
                },
                "enemy_body": {
                    "deaths": cause_body,
                    "from_opponents": cause_opp_body,
                    "from_clones": cause_clone_body,
                    "share_of_deaths": _death_share(cause_body),
                    "deaths_per_1k_agent_steps": cause_body_1k,
                    "deaths_per_1k_ci95": cause_body_1k_ci,
                },
                "own_body": {
                    "deaths": cause_own,
                    "share_of_deaths": _death_share(cause_own),
                    "deaths_per_1k_agent_steps": cause_own_1k,
                    "deaths_per_1k_ci95": cause_own_1k_ci,
                },
                "head_on": {
                    "deaths": cause_head_on,
                    "from_opponents": cause_opp_head_on,
                    "from_clones": cause_clone_head_on,
                    "share_of_deaths": _death_share(cause_head_on),
                    "deaths_per_1k_agent_steps": cause_head_on_1k,
                    "deaths_per_1k_ci95": cause_head_on_1k_ci,
                },
            },
            "deaths_by_killer_type": {
                "reference_policy": {
                    "deaths": ref_deaths_tot,
                    "share_of_deaths": _death_share(ref_deaths_tot),
                    "deaths_per_1k_agent_steps": ref_d_1k,
                    "deaths_per_1k_ci95": ref_d_1k_ci,
                    "by_policy": by_ref_policy_deaths,
                },
                "scripted": {
                    "deaths": scripted_deaths_tot,
                    "share_of_deaths": _death_share(scripted_deaths_tot),
                    "deaths_per_1k_agent_steps": scripted_d_1k,
                    "deaths_per_1k_ci95": scripted_d_1k_ci,
                    "by_scripted": by_scripted_deaths,
                },
                "clone_candidate": {
                    "deaths": friendly_d,
                    "share_of_deaths": _death_share(friendly_d),
                    "deaths_per_1k_agent_steps": friendly_d_1k,
                    "deaths_per_1k_ci95": friendly_d_1k_ci,
                },
                "wall": {
                    "deaths": wall_d,
                    "share_of_deaths": _death_share(wall_d),
                    "deaths_per_1k_agent_steps": wall_d_1k,
                    "deaths_per_1k_ci95": wall_d_1k_ci,
                },
            },
            "kills_split": {
                "kills_of_opponents": tot_opp_kills,
                "kills_of_opponents_per_1k_agent_steps": kills_per_1k,
                "kills_of_opponents_per_1k_ci95": kills_per_1k_ci,
                "kills_of_clones": friendly_d,
                "kills_of_clones_per_1k_agent_steps": friendly_d_1k,
                "kills_of_clones_per_1k_ci95": friendly_d_1k_ci,
            },
            "boosting": {
                "boost_agent_steps": tot_boost_steps,
                "acted_agent_steps": tot_acted,
                "boost_tick_share": boost_share,
                "boost_tick_share_ci95": boost_share_ci,
            },
            "length_at_death": {
                "deaths": tot_deaths,
                "total_length_at_death": tot_death_len,
                "mean_length_at_death": mean_death_len,
                "mean_length_at_death_ci95": mean_death_len_ci,
            },
        }
        per_world["boost_agent_steps"] = [int(x) for x in c_boost_w.tolist()]
        per_world["death_length_sum"] = [int(x) for x in c_death_len_w.tolist()]
        per_world["deaths_by_cause"] = {
            "wall": [int(x) for x in cause_wall_w.tolist()],
            "enemy_body": [int(x) for x in cause_body_w.tolist()],
            "own_body": [int(x) for x in cause_own_w.tolist()],
            "head_on": [int(x) for x in cause_head_on_w.tolist()],
        }

    total_ticks = int(burnin_ticks) + int(window_ticks)
    cand_doc: dict[str, Any] = {
        "unit_id": uid,
        "checkpoint_sha256": candidate.source_checkpoint_sha256,
        "label": candidate.label,
        "temperature": eff_cand_temp,
        "reference_temperature": eff_ref_temp,
        "net_size": candidate.net_size,
        "updates_completed": int(candidate.updates_completed),
        "agent_steps_collected": int(candidate.agent_steps_collected),
        "policy": candidate.provenance_dict(policy_index=0),
        "wall_seconds": round(float(wall_seconds), 4),
        "ms_per_tick": round(1000.0 * float(wall_seconds) / float(max(1, total_ticks)), 4),
        "metrics": metrics,
        "by_opponent": by_opponent_list,
        "by_opponent_map": by_opponent_map,
        "non_opponent_deaths": {
            "candidate_friendly_fire": {
                "deaths": friendly_d,
                "kills": friendly_d,
                "deaths_per_1k_agent_steps": friendly_d_1k,
                "deaths_per_1k_ci95": friendly_d_1k_ci,
            },
            "wall": {
                "deaths": wall_d,
                "kills": 0,
                "deaths_per_1k_agent_steps": wall_d_1k,
                "deaths_per_1k_ci95": wall_d_1k_ci,
            },
        },
        "per_world": per_world,
    }
    if telemetry is not None:
        cand_doc["telemetry"] = telemetry
    return cand_doc


def _compute_pairwise_anchor_comparisons(
    ordered_candidates: Sequence[Mapping[str, Any]],
    *,
    headline_metric: str,
    seed: int,
    bootstrap_samples: int,
    learner_slots: int,
    num_snakes: int,
) -> list[dict[str, Any]]:
    """Compute paired world-bootstrap 95% CIs on headline metric differences for all pairs."""
    if len(ordered_candidates) < 2:
        return []
    eff_headline = normalize_anchor_headline_metric(headline_metric)
    metric_key = "window_arena_mass_share" if eff_headline == "window" else "final_arena_mass_share"
    zero_def = float(learner_slots) / float(max(1, num_snakes))

    world_num_den: list[tuple[np.ndarray | None, np.ndarray | None, float]] = []
    inferred_e_cnt = 0
    for row in ordered_candidates:
        pw = row.get("per_world")
        pw_map = pw if isinstance(pw, Mapping) else {}
        for probe_k in ("survived_length_sum", "final_candidate_mass", "acted_agent_steps"):
            probe_arr = pw_map.get(probe_k)
            if isinstance(probe_arr, Sequence) and not isinstance(probe_arr, (str, bytes)):
                if len(probe_arr) > 0:
                    inferred_e_cnt = max(inferred_e_cnt, len(probe_arr))
        if eff_headline == "window":
            raw_num = pw_map.get("survived_length_sum")
            raw_den = pw_map.get("window_arena_mass")
            if raw_num is not None and raw_den is not None:
                num_w = np.asarray(raw_num, dtype=np.float64)
                den_w = np.asarray(raw_den, dtype=np.float64)
                if num_w.ndim == 1 and num_w.shape == den_w.shape and int(num_w.shape[0]) > 0:
                    tot_n, tot_d = float(num_w.sum()), float(den_w.sum())
                    share_pt = (tot_n / tot_d) if tot_d > 0.0 else zero_def
                    world_num_den.append((num_w, den_w, share_pt))
                    continue
            world_num_den.append((None, None, float(row["metrics"]["window_arena_mass_share"])))
        else:
            raw_num = pw_map.get("final_candidate_mass")
            raw_den = pw_map.get("final_arena_mass")
            if raw_num is not None and raw_den is not None:
                num_w = np.asarray(raw_num, dtype=np.float64)
                den_w = np.asarray(raw_den, dtype=np.float64)
                if num_w.ndim == 1 and num_w.shape == den_w.shape and int(num_w.shape[0]) > 0:
                    tot_n, tot_d = float(num_w.sum()), float(den_w.sum())
                    share_pt = (tot_n / tot_d) if tot_d > 0.0 else zero_def
                    world_num_den.append((num_w, den_w, share_pt))
                    continue
            world_num_den.append((None, None, float(row["metrics"]["final_arena_mass_share"])))

    e_cnt = inferred_e_cnt
    n_bs = max(0, int(bootstrap_samples))
    if e_cnt > 1 and n_bs > 0:
        rng = np.random.Generator(
            np.random.PCG64((int(seed) ^ _ANCHOR_PAIRED_BOOTSTRAP_SALT) & 0xFFFF_FFFF_FFFF_FFFF)
        )
        bs_idx: np.ndarray | None = rng.integers(0, e_cnt, size=(n_bs, e_cnt))
    else:
        bs_idx = None

    req_mass_field = "window_arena_mass" if eff_headline == "window" else "final_arena_mass"
    pairs: list[dict[str, Any]] = []
    for i in range(len(ordered_candidates)):
        cand_a = ordered_candidates[i]
        num_a, den_a, share_a = world_num_den[i]
        has_pw_a = (
            num_a is not None and den_a is not None and e_cnt > 0 and int(num_a.shape[0]) == e_cnt
        )
        w_share_a = (
            np.where(den_a > 0.0, num_a / np.maximum(den_a, 1e-12), zero_def)
            if (has_pw_a and num_a is not None and den_a is not None)
            else None
        )

        for j in range(i + 1, len(ordered_candidates)):
            cand_b = ordered_candidates[j]
            num_b, den_b, share_b = world_num_den[j]
            has_pw_b = (
                num_b is not None
                and den_b is not None
                and e_cnt > 0
                and int(num_b.shape[0]) == e_cnt
            )
            diff_pt = round(share_a - share_b, 6)

            if not (has_pw_a and has_pw_b):
                missing_lbls = [
                    str(c["label"]) for c, ok in ((cand_a, has_pw_a), (cand_b, has_pw_b)) if not ok
                ]
                pairs.append(
                    {
                        "metric": metric_key,
                        "candidate_a": str(cand_a["label"]),
                        "candidate_b": str(cand_b["label"]),
                        "candidate_a_sha256": str(cand_a["checkpoint_sha256"]),
                        "candidate_b_sha256": str(cand_b["checkpoint_sha256"]),
                        "candidate_a_temperature": float(cand_a.get("temperature", 1.0)),
                        "candidate_b_temperature": float(cand_b.get("temperature", 1.0)),
                        "score_a": round(share_a, 6),
                        "score_b": round(share_b, 6),
                        "diff_a_minus_b": diff_pt,
                        "diff_ci95": None,
                        "mean_world_diff_a_minus_b": None,
                        "mean_world_diff_ci95": None,
                        "num_worlds": e_cnt,
                        "worlds_a_ahead": None,
                        "worlds_b_ahead": None,
                        "worlds_tied": None,
                        "ci_unavailable_reason": f"missing per_world.{req_mass_field}",
                        "missing_per_world_arena_mass": missing_lbls,
                    }
                )
                continue

            assert num_a is not None and den_a is not None and w_share_a is not None
            assert num_b is not None and den_b is not None
            w_share_b = np.where(den_b > 0.0, num_b / np.maximum(den_b, 1e-12), zero_def)
            w_diff = w_share_a - w_share_b
            mean_w_diff = round(float(w_diff.mean()), 6) if e_cnt > 0 else 0.0
            worlds_a_gt_b = int((w_diff > 1e-15).sum())
            worlds_b_gt_a = int((w_diff < -1e-15).sum())
            worlds_tied = int(e_cnt - worlds_a_gt_b - worlds_b_gt_a)

            if bs_idx is None or e_cnt <= 1:
                diff_ci = [diff_pt, diff_pt]
                mean_w_ci = [mean_w_diff, mean_w_diff]
            else:
                bs_na = num_a[bs_idx].sum(axis=1)
                bs_da = den_a[bs_idx].sum(axis=1)
                bs_nb = num_b[bs_idx].sum(axis=1)
                bs_db = den_b[bs_idx].sum(axis=1)
                bs_sa = np.where(bs_da > 0.0, bs_na / np.maximum(bs_da, 1e-12), zero_def)
                bs_sb = np.where(bs_db > 0.0, bs_nb / np.maximum(bs_db, 1e-12), zero_def)
                lo, hi = np.percentile(bs_sa - bs_sb, [2.5, 97.5])
                diff_ci = [round(float(lo), 6), round(float(hi), 6)]

                bs_w_diff = w_diff[bs_idx].mean(axis=1)
                w_lo, w_hi = np.percentile(bs_w_diff, [2.5, 97.5])
                mean_w_ci = [round(float(w_lo), 6), round(float(w_hi), 6)]

            pairs.append(
                {
                    "metric": metric_key,
                    "candidate_a": str(cand_a["label"]),
                    "candidate_b": str(cand_b["label"]),
                    "candidate_a_sha256": str(cand_a["checkpoint_sha256"]),
                    "candidate_b_sha256": str(cand_b["checkpoint_sha256"]),
                    "candidate_a_temperature": float(cand_a.get("temperature", 1.0)),
                    "candidate_b_temperature": float(cand_b.get("temperature", 1.0)),
                    "score_a": round(share_a, 6),
                    "score_b": round(share_b, 6),
                    "diff_a_minus_b": diff_pt,
                    "diff_ci95": diff_ci,
                    "mean_world_diff_a_minus_b": mean_w_diff,
                    "mean_world_diff_ci95": mean_w_ci,
                    "num_worlds": e_cnt,
                    "worlds_a_ahead": worlds_a_gt_b,
                    "worlds_b_ahead": worlds_b_gt_a,
                    "worlds_tied": worlds_tied,
                }
            )
    return pairs


def evaluate_anchor(
    candidates: Sequence[LoadedEvalPolicy],
    references: Sequence[LoadedEvalPolicy],
    *,
    scripted_opponents: Sequence[OpponentPolicy] | str | None = None,
    opponent_seat_counts: Sequence[int] | None = None,
    anchor_pool: str | None = None,
    seed_bank: str | None = None,
    num_envs: int = DEFAULT_ANCHOR_NUM_ENVS,
    learner_slots: int = DEFAULT_ANCHOR_LEARNER_SLOTS,
    burnin_ticks: int = DEFAULT_ANCHOR_BURNIN_TICKS,
    window_ticks: int = DEFAULT_ANCHOR_WINDOW_TICKS,
    greedy: bool = False,
    temperature: float | None = None,
    temperatures: str | Sequence[float | int | str] | None = None,
    reference_temperature: float | None = None,
    headline_metric: str = DEFAULT_ANCHOR_HEADLINE_METRIC,
    telemetry: bool = DEFAULT_ANCHOR_TELEMETRY,
    seed: int | None = None,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    deterministic: bool = True,
    arena_radius: float | None = None,
    num_snakes: int | None = None,
    output_dir: Path | str | None = None,
    verified_candidate_paths: Mapping[str, Path] | None = None,
    max_wall_seconds: float | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Evaluate all ``candidates`` linearly against the fixed reference + scripted pool.

    Results are keyed by each candidate's ORIGINAL ``source_checkpoint_sha256`` in
    ``results_by_sha256`` (and listed in input order in ``candidates``). When ``output_dir`` is
    provided, each completed candidate entry is atomically exported as
    ``candidates/cand_<sha16>[_t...].json`` with ``.sha256`` and ``.complete`` sidecars for
    verified ledger resume skip.
    """
    if not candidates:
        raise ValueError("Anchor evaluation requires at least 1 candidate policy")

    if greedy and (
        temperature is not None or temperatures is not None or reference_temperature is not None
    ):
        raise ValueError(
            "Cannot combine greedy=True with anchor temperature options; "
            "pass temperature=0.0 (and reference_temperature=0.0 if desired) instead."
        )
    eff_temps = parse_anchor_temperatures(temperature=temperature, temperatures=temperatures)
    eff_ref_temp = (
        DEFAULT_ANCHOR_REFERENCE_TEMPERATURE
        if reference_temperature is None
        else validate_anchor_temperature(
            reference_temperature,
            field_name="anchor_reference_temperature",
        )
    )
    eff_headline = normalize_anchor_headline_metric(headline_metric)
    multi_temp = len(eff_temps) > 1
    eff_seed, norm_seed_bank = resolve_anchor_seed(seed=seed, seed_bank=seed_bank)
    norm_pool = normalize_anchor_pool(anchor_pool)
    if norm_pool is not None:
        pool_spec = get_anchor_pool_spec(norm_pool)
        pool_scripted: tuple[OpponentPolicy, ...] = pool_spec["scripted_opponents"]
        pool_seat_counts: tuple[int, ...] = pool_spec["opponent_seat_counts"]
        if scripted_opponents is not None:
            parsed_req_scr = parse_anchor_scripted_opponents(scripted_opponents)
            if parsed_req_scr != pool_scripted:
                raise ValueError(
                    f"Conflicting scripted_opponents={parsed_req_scr!r} for "
                    f"anchor_pool={norm_pool!r} (expected {pool_scripted!r})"
                )
        scripted_tuple = pool_scripted
        if (
            opponent_seat_counts is not None
            and tuple(int(c) for c in opponent_seat_counts) != pool_seat_counts
        ):
            raise ValueError(
                f"Conflicting opponent_seat_counts={list(opponent_seat_counts)!r} for "
                f"anchor_pool={norm_pool!r} (expected {list(pool_seat_counts)!r})"
            )
        eff_seat_counts: tuple[int, ...] | None = pool_seat_counts
        if not references:
            raise ValueError(
                f"--anchor-pool {norm_pool} requires explicit reference checkpoints via "
                "--references"
            )
        eff_references: Sequence[LoadedEvalPolicy] = resolve_anchor_pool_items(
            norm_pool,
            [*references, *candidates],
            get_sha256=lambda pol: pol.source_checkpoint_sha256,
            source_label="--references",
        )
    else:
        scripted_tuple = parse_anchor_scripted_opponents(scripted_opponents)
        eff_references = references
        eff_seat_counts = (
            tuple(int(c) for c in opponent_seat_counts)
            if opponent_seat_counts is not None
            else None
        )

    dedup_candidates: list[LoadedEvalPolicy] = []
    seen_cand_shas: set[str] = set()
    for cand in candidates:
        c_sha = str(cand.source_checkpoint_sha256)
        if c_sha not in seen_cand_shas:
            seen_cand_shas.add(c_sha)
            dedup_candidates.append(cand)

    if arena_radius is not None and float(arena_radius) <= 0.0:
        raise ValueError(f"arena_radius must be > 0, got {arena_radius}")
    game_cfg = validate_compatible_policies(
        [*dedup_candidates, *eff_references], arena_radius=arena_radius, num_snakes=num_snakes
    )
    n_cnt = int(game_cfg.num_snakes)
    e_cnt = int(num_envs)
    m_cand = int(learner_slots)
    burnin = int(burnin_ticks)
    window = int(window_ticks)
    if eff_seat_counts is not None:
        eff_seat_counts = normalize_anchor_opponent_seat_counts(
            eff_seat_counts,
            num_opponents=len(eff_references) + len(scripted_tuple),
            opp_seats=n_cnt - m_cand,
        )

    # Validate seat assignment up front before running any candidate.
    seat_preview = build_anchor_seat_assignment(
        e_cnt,
        n_cnt,
        m_cand,
        len(eff_references) + len(scripted_tuple),
        seed=int(eff_seed),
        opponent_seat_counts=eff_seat_counts,
        device="cpu",
    )
    num_roles = 1 + len(eff_references) + len(scripted_tuple)
    mean_seats_by_role = [
        round(float((seat_preview == r_idx).sum(dim=1).to(torch.float64).mean().item()), 4)
        for r_idx in range(num_roles)
    ]

    ref_shas = [str(r.source_checkpoint_sha256) for r in eff_references]
    scripted_names = [str(s) for s in scripted_tuple]
    verified_map = dict(verified_candidate_paths or {})

    eval_entries: list[tuple[LoadedEvalPolicy, float, str, str]] = []
    for cand in dedup_candidates:
        for cand_t in eff_temps:
            entry_lbl = (
                f"{cand.label}@T={format_anchor_temperature(cand_t)}" if multi_temp else cand.label
            )
            uid = candidate_unit_id(
                cand.source_checkpoint_sha256,
                temperature=(1.0 if greedy else cand_t),
                reference_temperature=(1.0 if greedy else eff_ref_temp),
            )
            eval_entries.append((cand, cand_t, entry_lbl, uid))

    # Pre-validate any staged/verified candidate units before running compute.
    expected_reuse_by_uid: dict[str, dict[str, Any]] = {}
    for cand, cand_t, _, uid in eval_entries:
        expected_reuse_by_uid[uid] = build_anchor_candidate_reuse_key(
            arena_radius=float(game_cfg.arena_radius),
            num_envs=e_cnt,
            num_snakes=n_cnt,
            learner_slots=m_cand,
            burnin_ticks=burnin,
            window_ticks=window,
            greedy=bool(greedy),
            seed=int(eff_seed),
            candidate_sha256=cand.source_checkpoint_sha256,
            reference_sha256s=ref_shas,
            scripted_opponents=scripted_names,
            temperature=(1.0 if greedy else cand_t),
            reference_temperature=(1.0 if greedy else eff_ref_temp),
            opponent_seat_counts=eff_seat_counts,
            anchor_pool=norm_pool,
        )
        if uid in verified_map:
            v_file = Path(verified_map[uid])
            v_payload = json.loads(v_file.read_text(encoding="utf-8"))
            validate_anchor_candidate_unit_reuse(
                uid,
                v_payload,
                expected_reuse_by_uid[uid],
                require_telemetry=bool(telemetry),
            )

    cand_out_dir: Path | None = None
    if output_dir is not None:
        cand_out_dir = Path(output_dir) / "candidates"
        cand_out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    cand_results: list[dict[str, Any]] = []
    results_by_sha256: dict[str, dict[str, Any]] = {}
    results_by_sha256_and_temp: dict[str, dict[str, dict[str, Any]]] = {}
    reused_count = 0
    computed_count = 0
    aborted = False

    for c_idx, (cand, cand_t, entry_lbl, uid) in enumerate(eval_entries):
        exp_rk = expected_reuse_by_uid[uid]
        t_key = format_anchor_temperature(0.0 if greedy else cand_t)

        if uid in verified_map:
            v_payload = json.loads(Path(verified_map[uid]).read_text(encoding="utf-8"))
            validate_anchor_candidate_unit_reuse(
                uid,
                v_payload,
                exp_rk,
                require_telemetry=bool(telemetry),
            )
            cand_entry = dict(v_payload["candidate_result"])
            # Update display label if explicit labels or multi-temp tags apply while keeping sha256.
            cand_entry["label"] = entry_lbl
            cand_results.append(cand_entry)
            if cand.source_checkpoint_sha256 not in results_by_sha256:
                results_by_sha256[cand.source_checkpoint_sha256] = cand_entry
            results_by_sha256_and_temp.setdefault(cand.source_checkpoint_sha256, {})[
                t_key
            ] = cand_entry
            reused_count += 1
            continue

        elapsed = time.perf_counter() - t_start
        if (should_stop is not None and should_stop()) or (
            max_wall_seconds is not None and elapsed >= float(max_wall_seconds)
        ):
            aborted = True
            break

        def _cand_stop() -> bool:
            if should_stop is not None and should_stop():
                return True
            if max_wall_seconds is not None:
                return (time.perf_counter() - t_start) >= float(max_wall_seconds)
            return False

        cand_for_run = replace(cand, label=entry_lbl) if entry_lbl != cand.label else cand
        try:
            cand_entry = evaluate_single_anchor_candidate(
                cand_for_run,
                eff_references,
                scripted_opponents=scripted_tuple,
                opponent_seat_counts=eff_seat_counts,
                num_envs=e_cnt,
                learner_slots=m_cand,
                burnin_ticks=burnin,
                window_ticks=window,
                greedy=greedy,
                temperature=(1.0 if greedy else cand_t),
                reference_temperature=(1.0 if greedy else eff_ref_temp),
                telemetry=bool(telemetry),
                seed=eff_seed,
                bootstrap_samples=bootstrap_samples,
                deterministic=deterministic,
                arena_radius=float(game_cfg.arena_radius),
                num_snakes=(None if num_snakes is None else n_cnt),
                should_stop=_cand_stop,
            )
        except StopRequestedError:
            aborted = True
            break

        cand_entry["candidate_index"] = c_idx
        if cand_out_dir is not None:
            unit_file = cand_out_dir / f"{uid}.json"
            if not artifact_or_sidecar_exists(unit_file):
                write_create_only_json(
                    unit_file,
                    {
                        "schema": V3_ANCHOR_EVAL_CANDIDATE_SCHEMA,
                        "namespace": V3_PPO_NAMESPACE,
                        "unit_id": uid,
                        "seed": int(eff_seed),
                        "reuse_key": exp_rk,
                        "candidate_sha256": cand.source_checkpoint_sha256,
                        "candidate_result": cand_entry,
                    },
                )

        cand_results.append(cand_entry)
        if cand.source_checkpoint_sha256 not in results_by_sha256:
            results_by_sha256[cand.source_checkpoint_sha256] = cand_entry
        results_by_sha256_and_temp.setdefault(cand.source_checkpoint_sha256, {})[t_key] = cand_entry
        computed_count += 1

    total_wall = time.perf_counter() - t_start
    primary_key = (
        "window_arena_mass_share" if eff_headline == "window" else "final_arena_mass_share"
    )
    secondary_key = (
        "final_arena_mass_share" if eff_headline == "window" else "window_arena_mass_share"
    )
    standings = sorted(
        cand_results,
        key=lambda c: (
            float(c["metrics"][primary_key]),
            float(c["metrics"][secondary_key]),
            float(c["metrics"]["time_averaged_length"]),
            float(c["metrics"]["kill_death_ratio"]),
        ),
        reverse=True,
    )
    ranked_standings = [
        {
            "rank": rank_idx + 1,
            "label": row["label"],
            "checkpoint_sha256": row["checkpoint_sha256"],
            "temperature": row.get("temperature", 0.0 if greedy else 1.0),
            "reference_temperature": row.get("reference_temperature", 0.0 if greedy else 1.0),
            "net_size": row["net_size"],
            "updates_completed": row["updates_completed"],
            "agent_steps_collected": row["agent_steps_collected"],
            "window_arena_mass_share": row["metrics"]["window_arena_mass_share"],
            "window_arena_mass_share_ci95": row["metrics"]["window_arena_mass_share_ci95"],
            "final_arena_mass_share": row["metrics"]["final_arena_mass_share"],
            "final_arena_mass_share_ci95": row["metrics"]["final_arena_mass_share_ci95"],
            "time_averaged_length": row["metrics"]["time_averaged_length"],
            "time_averaged_length_ci95": row["metrics"]["time_averaged_length_ci95"],
            "alive_at_end": row["metrics"]["alive_at_end"],
            "candidate_seats_total": row["metrics"]["candidate_seats_total"],
            "alive_at_end_rate": row["metrics"]["alive_at_end_rate"],
            "alive_at_end_rate_ci95": row["metrics"]["alive_at_end_rate_ci95"],
            "alive_at_end_length": row["metrics"]["alive_at_end_length"],
            "alive_at_end_length_ci95": row["metrics"]["alive_at_end_length_ci95"],
            "deaths": row["metrics"]["deaths"],
            "deaths_per_1k_agent_steps": row["metrics"]["deaths_per_1k_agent_steps"],
            "deaths_per_1k_ci95": row["metrics"]["deaths_per_1k_ci95"],
            "deaths_by_opponent": row["metrics"]["deaths_by_opponent"],
            "deaths_by_opponent_per_1k_agent_steps": row["metrics"][
                "deaths_by_opponent_per_1k_agent_steps"
            ],
            "deaths_by_opponent_per_1k_ci95": row["metrics"]["deaths_by_opponent_per_1k_ci95"],
            "kills": row["metrics"]["kills"],
            "kills_per_1k_agent_steps": row["metrics"]["kills_per_1k_agent_steps"],
            "kills_per_1k_ci95": row["metrics"]["kills_per_1k_ci95"],
            "kill_death_ratio": row["metrics"]["kill_death_ratio"],
            "kill_death_ratio_ci95": row["metrics"]["kill_death_ratio_ci95"],
            "kill_death_ratio_kills": row["metrics"]["kill_death_ratio_kills"],
            "kill_death_ratio_deaths": row["metrics"]["kill_death_ratio_deaths"],
        }
        for rank_idx, row in enumerate(standings)
    ]

    pairwise_comparisons = _compute_pairwise_anchor_comparisons(
        standings,
        headline_metric=eff_headline,
        seed=int(eff_seed),
        bootstrap_samples=int(bootstrap_samples),
        learner_slots=m_cand,
        num_snakes=n_cnt,
    )

    opp_descs = _build_opponent_descriptors(eff_references, scripted_tuple)
    for idx_o, o_desc in enumerate(opp_descs):
        o_desc["seats_per_world"] = mean_seats_by_role[idx_o + 1]

    dev = next(dedup_candidates[0].model.parameters()).device
    reported_temps = [0.0] if greedy else [float(t) for t in eff_temps]
    reported_ref_t = 0.0 if greedy else float(eff_ref_temp)
    eval_cfg_doc: dict[str, Any] = {
        "num_candidate_policies": len(dedup_candidates),
        "num_candidates_requested": len(eval_entries),
        "num_candidates_completed": len(cand_results),
        "num_candidates_reused": reused_count,
        "num_candidates_computed": computed_count,
        "temperatures": reported_temps,
        "reference_temperature": reported_ref_t,
        "headline_metric": primary_key,
        "telemetry": bool(telemetry),
        "num_references": len(eff_references),
        "scripted_opponents": scripted_names,
        "num_envs": e_cnt,
        "num_snakes": n_cnt,
        "learner_slots": m_cand,
        "candidate_seats_per_world": mean_seats_by_role[0],
        "burnin_ticks": burnin,
        "window_ticks": window,
        "total_ticks_per_candidate": burnin + window,
        "arena_radius": float(game_cfg.arena_radius),
        "start_length": int(game_cfg.start_length),
        "obs_layout": dedup_candidates[0].obs_layout.to_dict(),
    }
    ref_pool_doc: dict[str, Any] = {
        "references": [
            ref_pol.provenance_dict(policy_index=idx) for idx, ref_pol in enumerate(eff_references)
        ],
        "scripted_opponents": scripted_names,
        "opponents": opp_descs,
    }
    if norm_pool is not None:
        eval_cfg_doc["anchor_pool"] = norm_pool
        ref_pool_doc["anchor_pool"] = norm_pool
    if eff_seat_counts is not None:
        eval_cfg_doc["opponent_seat_counts"] = list(eff_seat_counts)
        ref_pool_doc["opponent_seat_counts"] = list(eff_seat_counts)
    if norm_seed_bank is not None:
        eval_cfg_doc["seed_bank"] = norm_seed_bank

    out_payload: dict[str, Any] = {
        "schema": V3_ANCHOR_EVAL_SCHEMA,
        "namespace": V3_PPO_NAMESPACE,
        "mode": "anchor",
        "code_commit": resolve_code_commit(),
        "device": str(dev),
        "greedy": bool(greedy),
        "headline_metric": primary_key,
        "telemetry": bool(telemetry),
        "temperatures": reported_temps,
        "reference_temperature": reported_ref_t,
        "seed": int(eff_seed),
        "bootstrap_samples": int(bootstrap_samples),
        "aborted": bool(aborted),
        "wall_seconds": round(float(total_wall), 4),
        "eval_config": eval_cfg_doc,
        "reference_pool": ref_pool_doc,
        "policies": [
            cand.provenance_dict(policy_index=idx) for idx, cand in enumerate(dedup_candidates)
        ],
        "candidates": cand_results,
        "results_by_sha256": results_by_sha256,
        "results_by_sha256_and_temperature": results_by_sha256_and_temp,
        "standings": ranked_standings,
        "pairwise_comparisons": pairwise_comparisons,
    }
    if norm_pool is not None:
        out_payload["anchor_pool"] = norm_pool
    if norm_seed_bank is not None:
        out_payload["seed_bank"] = norm_seed_bank
    return out_payload


def _format_action_mode_summary(result: Mapping[str, Any]) -> str:
    """Describe candidate and reference action sampling/temperature mode concisely."""
    if result.get("greedy"):
        return "greedy"
    temps = result.get("temperatures")
    ref_t = float(result.get("reference_temperature", 1.0))
    if isinstance(temps, Sequence) and not isinstance(temps, (str, bytes)) and len(temps) > 0:
        t_vals = [float(t) for t in temps]
        if len(t_vals) == 1 and t_vals[0] == 1.0 and ref_t == 1.0:
            return "stochastic"
        if len(t_vals) == 1:
            base = f"T={format_anchor_temperature(t_vals[0])}"
        else:
            base = "T=[" + ",".join(format_anchor_temperature(t) for t in t_vals) + "]"
        if ref_t != 1.0:
            return f"{base} (ref_T={format_anchor_temperature(ref_t)})"
        return base
    return "stochastic"


def format_anchor_markdown(result: Mapping[str, Any]) -> str:
    """Format an ``anchor`` evaluation result payload as GitHub-flavored Markdown."""
    cfg = result.get("eval_config", {})
    ref_pool = result.get("reference_pool", {})
    opponents = ref_pool.get("opponents", [])
    opp_summary = (
        ", ".join(f"{o['label']} ({o['seats_per_world']:g} seats)" for o in opponents) or "none"
    )

    raw_headline = str(result.get("headline_metric", cfg.get("headline_metric", "window")))
    eff_headline = normalize_anchor_headline_metric(raw_headline)
    primary_key = (
        "window_arena_mass_share" if eff_headline == "window" else "final_arena_mass_share"
    )
    secondary_key = (
        "final_arena_mass_share" if eff_headline == "window" else "window_arena_mass_share"
    )
    primary_ci_key = f"{primary_key}_ci95"
    secondary_ci_key = f"{secondary_key}_ci95"
    primary_col_hdr = (
        "Window Mass Share [95% CI]" if eff_headline == "window" else "End Mass Share [95% CI]"
    )
    secondary_col_hdr = (
        "End Mass Share [95% CI]" if eff_headline == "window" else "Window Mass Share [95% CI]"
    )

    ordered_cands = sorted(
        result.get("candidates", []),
        key=lambda c: (
            float(c["metrics"].get(primary_key, 0.0)),
            float(c["metrics"].get(secondary_key, 0.0)),
            float(c["metrics"].get("time_averaged_length", 0.0)),
            float(c["metrics"].get("kill_death_ratio", 0.0)),
        ),
        reverse=True,
    )

    act_mode = _format_action_mode_summary(result)
    pool_tag = result.get("anchor_pool") or cfg.get("anchor_pool")
    bank_tag = result.get("seed_bank") or cfg.get("seed_bank")
    extra_hdr = ""
    if pool_tag is not None:
        extra_hdr += f" | **Pool:** `{pool_tag}`"
    if bank_tag is not None:
        extra_hdr += f" | **Seed Bank:** `{bank_tag}`"
    lines: list[str] = [
        "# Game V3.1 Anchor Evaluation Report",
        "",
        f"- **Mode:** `anchor` | **Commit:** `{result.get('code_commit', 'unknown')}` | "
        f"**Device:** `{result.get('device')}` | **Action Selection:** "
        f"`{act_mode}` | **Seed:** `{result.get('seed')}`{extra_hdr}",
        f"- **Horizon per Candidate:** `{cfg.get('num_envs')}` worlds × "
        f"(`{cfg.get('burnin_ticks')}` burn-in + `{cfg.get('window_ticks')}` window = "
        f"`{cfg.get('total_ticks_per_candidate')}` ticks), "
        f"`{cfg.get('learner_slots')}/{cfg.get('num_snakes')}` candidate seats/world",
        f"- **Fixed Reference Pool:** {opp_summary}",
        f"- **Candidates Completed:** `{cfg.get('num_candidates_completed')}/"
        f"{cfg.get('num_candidates_requested')}` "
        f"(reused `{cfg.get('num_candidates_reused', 0)}`, "
        f"wall `{float(result.get('wall_seconds', 0.0)):.2f} s`)",
    ]
    raw_warnings = result.get("warnings")
    if isinstance(raw_warnings, Sequence) and not isinstance(raw_warnings, (str, bytes)):
        for warn_item in raw_warnings:
            lines.extend(["", f"> **Warning:** {warn_item}"])
    lines.extend(
        [
            "",
            "## Candidate Scores vs Fixed Reference Pool (95% World-Bootstrap CIs)",
            "",
            (
                f"| Candidate | Orig SHA256 | Net | {primary_col_hdr} | {secondary_col_hdr} | "
                "Time-Avg Len [95% CI] | Alive at End | Length of Seats Alive at End [95% CI] | "
                "Total Deaths/1k [95% CI] | Deaths by Opp/1k [95% CI] | Kills/1k [95% CI] | "
                "K/D [95% CI] (K/D) |"
            ),
            (
                "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | "
                "---: | ---: | ---: | ---: |"
            ),
        ]
    )

    for c in ordered_cands:
        m = c["metrics"]
        sha12 = str(c["checkpoint_sha256"])[:12]
        p_val = float(m.get(primary_key, 0.0))
        p_ci = m.get(primary_ci_key, [p_val, p_val])
        s_val = float(m.get(secondary_key, 0.0))
        s_ci = m.get(secondary_ci_key, [s_val, s_val])
        tl_ci = m["time_averaged_length_ci95"]
        al_ci = m["alive_at_end_length_ci95"]
        d_ci = m["deaths_per_1k_ci95"]
        do_ci = m["deaths_by_opponent_per_1k_ci95"]
        k_ci = m["kills_per_1k_ci95"]
        kd_ci = m["kill_death_ratio_ci95"]
        d_rate = m["deaths_per_1k_agent_steps"]
        do_rate = m["deaths_by_opponent_per_1k_agent_steps"]
        k_rate = m["kills_per_1k_agent_steps"]
        kd_k = m["kill_death_ratio_kills"]
        kd_d = m["kill_death_ratio_deaths"]
        lines.append(
            f"| `{c['label']}` | `{sha12}` | {c['net_size']} | "
            f"{100.0 * p_val:.2f}% [{100.0 * p_ci[0]:.2f}%, {100.0 * p_ci[1]:.2f}%] | "
            f"{100.0 * s_val:.2f}% [{100.0 * s_ci[0]:.2f}%, {100.0 * s_ci[1]:.2f}%] | "
            f"{m['time_averaged_length']:.2f} [{tl_ci[0]:.2f}, {tl_ci[1]:.2f}] | "
            f"{m['alive_at_end']}/{m['candidate_seats_total']} "
            f"({100.0 * m['alive_at_end_rate']:.1f}%) | "
            f"{m['alive_at_end_length']:.2f} [{al_ci[0]:.2f}, {al_ci[1]:.2f}] | "
            f"{d_rate:.3f} [{d_ci[0]:.3f}, {d_ci[1]:.3f}] ({m['deaths']}) | "
            f"{do_rate:.3f} [{do_ci[0]:.3f}, {do_ci[1]:.3f}] ({m['deaths_by_opponent']}) | "
            f"{k_rate:.3f} [{k_ci[0]:.3f}, {k_ci[1]:.3f}] ({m['kills']}) | "
            f"{m['kill_death_ratio']:.2f} [{kd_ci[0]:.2f}, {kd_ci[1]:.2f}] ({kd_k}/{kd_d}) |"
        )

    pairs = result.get("pairwise_comparisons")
    if pairs is None and len(ordered_cands) >= 2:
        pairs = _compute_pairwise_anchor_comparisons(
            ordered_cands,
            headline_metric=eff_headline,
            seed=int(result.get("seed", DEFAULT_EVAL_SEED)),
            bootstrap_samples=int(result.get("bootstrap_samples", DEFAULT_BOOTSTRAP_SAMPLES)),
            learner_slots=int(cfg.get("learner_slots", DEFAULT_ANCHOR_LEARNER_SLOTS)),
            num_snakes=int(cfg.get("num_snakes", 24)),
        )
    if pairs:
        headline_short = "Window Mass Share" if eff_headline == "window" else "End Mass Share"
        lines.extend(
            [
                "",
                f"## Pairwise Candidate Comparisons — {headline_short} "
                "(95% Paired World-Bootstrap CIs)",
                "",
                (
                    "| Candidate A | Candidate B | A Share | B Share | "
                    "Headline Δ (A - B) [95% Paired CI] | Mean World Δ [95% Paired CI] | "
                    "Worlds (A>B / B>A / Tie) |"
                ),
                "| :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        missing_mass_labels: list[str] = []
        seen_missing_lbls: set[str] = set()
        req_mass_field = "window_arena_mass" if eff_headline == "window" else "final_arena_mass"
        for pr in pairs:
            d_pt = 100.0 * float(pr["diff_a_minus_b"])
            d_ci = pr.get("diff_ci95")
            if d_ci is None:
                for m_lbl in pr.get("missing_per_world_arena_mass", ()):
                    if str(m_lbl) not in seen_missing_lbls:
                        seen_missing_lbls.add(str(m_lbl))
                        missing_mass_labels.append(str(m_lbl))
                lines.append(
                    f"| `{pr['candidate_a']}` | `{pr['candidate_b']}` | "
                    f"{100.0 * float(pr['score_a']):.2f}% | "
                    f"{100.0 * float(pr['score_b']):.2f}% | "
                    f"{d_pt:+.2f}% [null — missing {req_mass_field}] | "
                    "— | — |"
                )
            else:
                wd_pt = 100.0 * float(pr["mean_world_diff_a_minus_b"])
                wd_ci = pr["mean_world_diff_ci95"]
                lines.append(
                    f"| `{pr['candidate_a']}` | `{pr['candidate_b']}` | "
                    f"{100.0 * float(pr['score_a']):.2f}% | "
                    f"{100.0 * float(pr['score_b']):.2f}% | "
                    f"{d_pt:+.2f}% [{100.0 * float(d_ci[0]):+.2f}%, "
                    f"{100.0 * float(d_ci[1]):+.2f}%] | "
                    f"{wd_pt:+.2f}% [{100.0 * float(wd_ci[0]):+.2f}%, "
                    f"{100.0 * float(wd_ci[1]):+.2f}%] | "
                    f"{pr['worlds_a_ahead']}/{pr['worlds_b_ahead']}/{pr['worlds_tied']} |"
                )
        if any(pr.get("diff_ci95") is None for pr in pairs):
            lbl_clause = (
                f" ({', '.join(f'`{lbl}`' for lbl in missing_mass_labels)})"
                if missing_mass_labels
                else ""
            )
            lines.extend(
                [
                    "",
                    f"> **Note:** Paired 95% world-bootstrap interval is `null` for pair(s) "
                    f"involving reused prior result(s) lacking `per_world.{req_mass_field}`"
                    f"{lbl_clause}.",
                ]
            )

    if any("telemetry" in c for c in ordered_cands):
        lines.extend(
            [
                "",
                "## Candidate Death-Cause & Behaviour Telemetry",
                "",
                (
                    "| Candidate | Deaths (Wall / EnemyBody / OwnBody / HeadOn) | "
                    "Deaths by Killer Type (Ref / Scripted / Clone / Wall) | "
                    "Opp Kills (/1k) | Clone Kills FF (/1k) | "
                    "Boost Tick Share [95% CI] | Mean Death Len [95% CI] |"
                ),
                "| :--- | ---: | :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for c in ordered_cands:
            tel = c.get("telemetry")
            if not isinstance(tel, Mapping):
                continue
            dbc = tel["deaths_by_cause"]
            dbk = tel["deaths_by_killer_type"]
            ks_info = tel["kills_split"]
            bst = tel["boosting"]
            lad = tel["length_at_death"]

            d_tot = int(tel["deaths_total"])
            d_wall = int(dbc["wall"]["deaths"])
            d_body = int(dbc["enemy_body"]["deaths"])
            d_own = int(dbc["own_body"]["deaths"])
            d_ho = int(dbc["head_on"]["deaths"])

            ref_d = int(dbk["reference_policy"]["deaths"])
            scr_map = dbk["scripted"].get("by_scripted", {})
            if scr_map:
                scr_str = ", ".join(f"{k}:{v}" for k, v in scr_map.items())
            else:
                scr_str = f"scripted:{int(dbk['scripted']['deaths'])}"
            cln_d = int(dbk["clone_candidate"]["deaths"])
            wl_d = int(dbk["wall"]["deaths"])

            ok_tot = int(ks_info["kills_of_opponents"])
            ok_1k = float(ks_info["kills_of_opponents_per_1k_agent_steps"])
            ck_tot = int(ks_info["kills_of_clones"])
            ck_1k = float(ks_info["kills_of_clones_per_1k_agent_steps"])

            b_sh = 100.0 * float(bst["boost_tick_share"])
            b_ci = bst["boost_tick_share_ci95"]
            dl_m = float(lad["mean_length_at_death"])
            dl_ci = lad["mean_length_at_death_ci95"]

            lines.append(
                f"| `{c['label']}` | "
                f"{d_tot} ({d_wall} / {d_body} / {d_own} / {d_ho}) | "
                f"ref:{ref_d}, {scr_str}, clone:{cln_d}, wall:{wl_d} | "
                f"{ok_tot} ({ok_1k:.3f}) | "
                f"{ck_tot} ({ck_1k:.3f}) | "
                f"{b_sh:.2f}% [{100.0 * float(b_ci[0]):.2f}%, {100.0 * float(b_ci[1]):.2f}%] | "
                f"{dl_m:.2f} [{float(dl_ci[0]):.2f}, {float(dl_ci[1]):.2f}] |"
            )

    lines.extend(
        [
            "",
            "## Per-Opponent Kill / Death Split (95% World-Bootstrap CIs)",
            "",
            (
                "| Candidate | Opponent / Source | Kind | Kills Against (/1k [95% CI]) | "
                "Deaths From (/1k [95% CI]) | K/D vs Opp [95% CI] | Opp End Mass % |"
            ),
            "| :--- | :--- | :---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for c in ordered_cands:
        for opp in c.get("by_opponent", []):
            k_ci = opp["candidate_kills_per_1k_ci95"]
            d_ci = opp["candidate_deaths_per_1k_ci95"]
            kd_ci = opp["kill_death_ratio_ci95"]
            ok_cnt = opp["candidate_kills_against"]
            ok_1k = opp["candidate_kills_per_1k_agent_steps"]
            od_cnt = opp["candidate_deaths_from"]
            od_1k = opp["candidate_deaths_per_1k_agent_steps"]
            lines.append(
                f"| `{c['label']}` | `{opp['label']}` | {opp['kind']} | "
                f"{ok_cnt} ({ok_1k:.3f} [{k_ci[0]:.3f}, {k_ci[1]:.3f}]) | "
                f"{od_cnt} ({od_1k:.3f} [{d_ci[0]:.3f}, {d_ci[1]:.3f}]) | "
                f"{opp['kill_death_ratio']:.2f} [{kd_ci[0]:.2f}, {kd_ci[1]:.2f}] "
                f"({ok_cnt}/{od_cnt}) | "
                f"{100.0 * opp['opponent_final_arena_mass_share']:.2f}% |"
            )
        non_opp = c.get("non_opponent_deaths", {})
        ff = non_opp.get("candidate_friendly_fire", {})
        wl = non_opp.get("wall", {})
        if ff:
            ff_ci = ff["deaths_per_1k_ci95"]
            ff_1k = ff["deaths_per_1k_agent_steps"]
            lines.append(
                f"| `{c['label']}` | `candidate_friendly_fire` | friendly | "
                f"{ff['kills']} ({ff_1k:.3f} [{ff_ci[0]:.3f}, {ff_ci[1]:.3f}]) | "
                f"{ff['deaths']} ({ff_1k:.3f} [{ff_ci[0]:.3f}, {ff_ci[1]:.3f}]) | "
                f"1.00 [1.00, 1.00] ({ff['kills']}/{ff['deaths']}) | — |"
            )
        if wl:
            wl_ci = wl["deaths_per_1k_ci95"]
            wl_1k = wl["deaths_per_1k_agent_steps"]
            lines.append(
                f"| `{c['label']}` | `wall` | boundary | "
                f"0 (0.000 [0.000, 0.000]) | "
                f"{wl['deaths']} ({wl_1k:.3f} [{wl_ci[0]:.3f}, {wl_ci[1]:.3f}]) | "
                f"— | — |"
            )

    return "\n".join(lines) + "\n"
