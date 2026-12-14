"""Intruder evaluation v2 for Game V3.1: seat-paired, three legs, resumable world blocks.

Opt-in with ``"version": 2`` in the intruder mode options; without it the intruder mode is v1
(``intruder_eval``) unchanged. v2 changes the design, not the field:

- **Seat-paired.** Every candidate plays the same worlds: the same world seeds, the same seat
  assignment (its seats replace the same seats) and the same action-sampling streams for the
  field. Per-world differences therefore pair across candidates, and each non-baseline
  candidate gets a paired difference in share per seat against a named baseline, with a
  world-paired bootstrap CI (the headline estimator) and a paired t CI over per-world shares.
- **Three legs**, ``worlds`` (default 128) worlds each:
  ``standard`` (the v1 game: 3k warm-up + 6k measured ticks), ``long`` (the same game to 30k
  ticks: 3k warm-up + 27k measured), ``dense`` (arena radius 300 instead of 600 with the same
  24 snakes and seats: four times the snake density and a quarter of the food per snake, as ambient
  food scales with arena area).
  The dense leg shrinks the arena rather than adding snakes because the field, the seat counts
  and the candidate's 4-of-24 seat share stay exactly those of the standard leg, so a dense
  result differs from a standard one only in crowding; 48 snakes would need a second seat
  table, change the candidate's seat share and double the per-tick cost.
- **Units.** A unit is one block of ``world_block`` worlds of one leg for one candidate. A
  unit's worlds, seats and sampling streams depend only on (seed, leg, block), never on which
  other units ran, so a job resumed from verified units equals an uninterrupted one. Units are
  written create-only to ``candidates/cand_iv2_<leg>_<sha16>_w<a>-<b>.json`` (the anchor
  ``eval_candidates`` resume path stages them back) and run leg by leg, block by block, all
  candidates of a block before the next block, so a partial job still leaves paired blocks.

The standard leg's first block uses v1's world-seed stream and v1's generator seeds, so with
``world_block`` equal to v1's ``num_envs`` it reproduces a v1 run of that candidate exactly.

Per leg and candidate: mass share, share per seat (share / seat parity), kills and deaths per
1k agent steps, smoothed K/D, top-1 share of window ticks, share of worlds reaching top-1,
alive at end; all with 95% world-bootstrap CIs.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from research.game_v3.config import GameV3Config
from research.v3_ppo.anchor_eval import _bootstrap_world_ratio_ci, _build_opponent_descriptors
from research.v3_ppo.arena_eval_common import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    LoadedEvalPolicy,
    eval_world_record,
    resolve_code_commit,
    validate_compatible_policies,
)
from research.v3_ppo.config import V3_PPO_NAMESPACE
from research.v3_ppo.intruder_eval import (
    _INTRUDER_WORLD_SEED_STREAM,
    play_intruder_worlds,
    summarize_intruder,
    validate_intruder_field,
)
from research.v3_ppo.trainer import StopRequestedError

V3_INTRUDER_V2_SCHEMA: str = "v3-ppo-intruder-eval/v2"
V3_INTRUDER_V2_UNIT_SCHEMA: str = "v3-ppo-intruder-v2-unit/v1"
INTRUDER_V2_LEGS: tuple[str, ...] = ("standard", "long", "dense")
_LEG_SEED_STREAMS: dict[str, int] = {
    "standard": _INTRUDER_WORLD_SEED_STREAM,
    "long": _INTRUDER_WORLD_SEED_STREAM + 1,
    "dense": _INTRUDER_WORLD_SEED_STREAM + 2,
}
_RAW_KEYS: tuple[str, ...] = (
    "seats",
    "steps",
    "mass",
    "deaths",
    "kills",
    "top1_ticks",
    "first_top1",
    "alive_end",
)

INTRUDER_V2_DEFAULTS: dict[str, Any] = {
    "legs": list(INTRUDER_V2_LEGS),
    "worlds": 128,
    "world_block": 64,
    "burnin_ticks": 3000,
    "window_ticks": 6000,
    "long_total_ticks": 30000,
    "dense_arena_radius": 300.0,
    "top1_hold_ticks": 50,
    "baseline": None,
    "unit_limit": None,
}
INTRUDER_V2_OPTION_KEYS: frozenset[str] = frozenset(
    {"version", "seat_counts", *INTRUDER_V2_DEFAULTS}
)
# Options that only steer a run (which candidate is the baseline, how many new units a session
# plays); they never enter a unit's reuse key.
_RUN_CONTROL_KEYS: frozenset[str] = frozenset({"baseline", "unit_limit"})


def parse_intruder_v2_options(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Validate v2 options (``version`` must be 2) and fill defaults."""
    unknown = set(doc) - INTRUDER_V2_OPTION_KEYS
    if unknown:
        raise ValueError(f"unknown intruder v2 options: {sorted(unknown)}")
    if int(doc.get("version", 0)) != 2:
        raise ValueError("intruder v2 options need version 2")
    counts = doc.get("seat_counts")
    if not isinstance(counts, Sequence) or isinstance(counts, (str, bytes)) or not counts:
        raise ValueError("intruder options need seat_counts: one int per reference, then scripted")
    o = {**INTRUDER_V2_DEFAULTS, **{k: v for k, v in doc.items() if k != "version"}}
    legs_raw = o["legs"]
    if isinstance(legs_raw, str) or not isinstance(legs_raw, Sequence) or not legs_raw:
        raise ValueError(f"legs must be a non-empty list of {INTRUDER_V2_LEGS}")
    if set(legs_raw) - set(INTRUDER_V2_LEGS) or len(set(legs_raw)) != len(legs_raw):
        raise ValueError(f"legs must be distinct names from {INTRUDER_V2_LEGS}, got {legs_raw}")
    legs = [lg for lg in INTRUDER_V2_LEGS if lg in set(legs_raw)]  # canonical order
    worlds, block = int(o["worlds"]), int(o["world_block"])
    if worlds < 1 or block < 1 or worlds % block != 0:
        raise ValueError(f"worlds ({worlds}) must be a positive multiple of world_block ({block})")
    burnin, window = int(o["burnin_ticks"]), int(o["window_ticks"])
    if burnin < 0 or window < 1:
        raise ValueError(f"need burnin_ticks >= 0 and window_ticks >= 1, got {burnin}, {window}")
    long_total = int(o["long_total_ticks"])
    if long_total <= burnin:
        raise ValueError(f"long_total_ticks ({long_total}) must exceed burnin_ticks ({burnin})")
    radius = float(o["dense_arena_radius"])
    if not (0.0 < radius <= 2000.0) or not math.isfinite(radius):
        raise ValueError(f"dense_arena_radius must be in (0, 2000], got {radius}")
    hold = int(o["top1_hold_ticks"])
    if hold < 1:
        raise ValueError(f"top1_hold_ticks must be >= 1, got {hold}")
    limit = o["unit_limit"]
    if limit is not None and int(limit) < 0:
        raise ValueError(f"unit_limit must be >= 0, got {limit}")
    return {
        "version": 2,
        "seat_counts": [int(c) for c in counts],
        "top1_hold_ticks": hold,
        "legs": legs,
        "worlds": worlds,
        "world_block": block,
        "burnin_ticks": burnin,
        "window_ticks": window,
        "long_total_ticks": long_total,
        "dense_arena_radius": radius,
        "baseline": None if o["baseline"] is None else str(o["baseline"]),
        "unit_limit": None if limit is None else int(limit),
    }


def leg_spec(opts: Mapping[str, Any], leg: str) -> dict[str, Any]:
    """Ticks, arena override and world-seed stream of ``leg``."""
    burnin = int(opts["burnin_ticks"])
    window = int(opts["long_total_ticks"]) - burnin if leg == "long" else int(opts["window_ticks"])
    return {
        "leg": leg,
        "burnin_ticks": burnin,
        "window_ticks": window,
        "arena_radius": float(opts["dense_arena_radius"]) if leg == "dense" else None,
        "world_seed_stream": _LEG_SEED_STREAMS[leg],
    }


def leg_ticks(opts: Mapping[str, Any], leg: str) -> int:
    """Simulated ticks of one unit of ``leg`` (warm-up + window)."""
    s = leg_spec(opts, leg)
    return int(s["burnin_ticks"]) + int(s["window_ticks"])


def leg_game_config(base: GameV3Config, spec: Mapping[str, Any]) -> GameV3Config:
    """The policies' game with the leg's arena radius (unchanged when the leg keeps it)."""
    if spec["arena_radius"] is None:
        return base
    return GameV3Config.from_dict({**base.to_dict(), "arena_radius": float(spec["arena_radius"])})


def world_blocks(opts: Mapping[str, Any]) -> list[tuple[int, int]]:
    """Fixed ``[a, b)`` world blocks of every leg."""
    w, b = int(opts["worlds"]), int(opts["world_block"])
    return [(a, a + b) for a in range(0, w, b)]


def unit_gen_salt(leg: str, block_start: int) -> int:
    """Action-generator salt of a unit: 0 for the standard leg's first block (v1's streams),
    else a SplitMix64 mix of (leg, block start), so streams never depend on the candidate."""
    idx = INTRUDER_V2_LEGS.index(leg)
    if idx == 0 and int(block_start) == 0:
        return 0
    x = ((idx + 1) << 32 | int(block_start)) & 0xFFFF_FFFF_FFFF_FFFF
    x = (x + 0x9E37_79B9_7F4A_7C15) & 0xFFFF_FFFF_FFFF_FFFF
    x = ((x ^ (x >> 30)) * 0xBF58_476D_1CE4_E5B9) & 0xFFFF_FFFF_FFFF_FFFF
    x = ((x ^ (x >> 27)) * 0x94D0_49BB_1331_11EB) & 0xFFFF_FFFF_FFFF_FFFF
    return (x ^ (x >> 31)) & 0x7FFF_FFFF_FFFF_FFFF


def unit_id(leg: str, candidate_sha256: str, block: tuple[int, int]) -> str:
    """File stem of a unit (``cand_`` prefix: staged back by the eval_candidates resume path)."""
    return f"cand_iv2_{leg}_{str(candidate_sha256)[:16]}_w{int(block[0]):04d}-{int(block[1]):04d}"


def unit_reuse_key(
    *,
    opts: Mapping[str, Any],
    leg: str,
    block: tuple[int, int],
    base_game_cfg: GameV3Config,
    learner_slots: int,
    seed: int,
    candidate_sha256: str,
    reference_sha256s: Sequence[str],
    scripted: Sequence[str],
) -> dict[str, Any]:
    """Everything that fixes a unit's numbers; a staged unit is reused only on an exact match."""
    spec = leg_spec(opts, leg)
    return {
        "schema": V3_INTRUDER_V2_UNIT_SCHEMA,
        "leg": spec,
        "game_config": leg_game_config(base_game_cfg, spec).to_dict(),
        "worlds": int(opts["worlds"]),
        "world_range": [int(block[0]), int(block[1])],
        "gen_salt": unit_gen_salt(leg, int(block[0])),
        "learner_slots": int(learner_slots),
        "seat_counts": [int(c) for c in opts["seat_counts"]],
        "top1_hold_ticks": int(opts["top1_hold_ticks"]),
        "seed": int(seed),
        "temperature": 1.0,
        "candidate_sha256": str(candidate_sha256),
        "reference_sha256s": [str(s) for s in reference_sha256s],
        "scripted_opponents": [str(s) for s in scripted],
    }


def plan_units(
    candidate_sha256s: Sequence[str], opts: Mapping[str, Any]
) -> list[tuple[str, tuple[int, int], int]]:
    """Canonical unit order ``(leg, block, candidate index)``: leg, then block, then candidate
    (first occurrence of each distinct checkpoint)."""
    first: dict[str, int] = {}
    for i, sha in enumerate(candidate_sha256s):
        first.setdefault(str(sha), i)
    idx = sorted(first.values())
    return [(lg, blk, c) for lg in opts["legs"] for blk in world_blocks(opts) for c in idx]


def play_unit(
    candidate: LoadedEvalPolicy,
    references: Sequence[LoadedEvalPolicy],
    scripted: Sequence[str],
    opts: Mapping[str, Any],
    *,
    leg: str,
    block: tuple[int, int],
    learner_slots: int,
    seed: int,
    reuse_key: Mapping[str, Any],
    deterministic: bool = True,
    should_stop: Callable[[], bool] | None = None,
    arena_radius: float | None = None,
) -> dict[str, Any]:
    """Play one unit and return its create-only payload (raw per-world counters, all roles)."""
    spec = leg_spec(opts, leg)
    base = validate_compatible_policies([candidate, *references], arena_radius=arena_radius)
    raw = play_intruder_worlds(
        candidate,
        references,
        scripted,
        opts["seat_counts"],
        num_envs=int(opts["worlds"]),
        learner_slots=int(learner_slots),
        burnin_ticks=int(spec["burnin_ticks"]),
        window_ticks=int(spec["window_ticks"]),
        top1_hold_ticks=int(opts["top1_hold_ticks"]),
        seed=int(seed),
        deterministic=deterministic,
        should_stop=should_stop,
        world_range=(int(block[0]), int(block[1])),
        game_cfg_override=leg_game_config(base, spec),
        world_seed_stream=int(spec["world_seed_stream"]),
        gen_salt=unit_gen_salt(leg, int(block[0])),
        arena_radius=arena_radius,
    )
    ticks = int(spec["burnin_ticks"]) + int(spec["window_ticks"])
    return {
        "schema": V3_INTRUDER_V2_UNIT_SCHEMA,
        "namespace": V3_PPO_NAMESPACE,
        "unit_id": unit_id(leg, candidate.source_checkpoint_sha256, block),
        "leg": leg,
        "world_range": [int(block[0]), int(block[1])],
        "candidate_label": candidate.label,
        "candidate_sha256": candidate.source_checkpoint_sha256,
        "candidate_net_size": str(candidate.net_size),
        "reuse_key": dict(reuse_key),
        "raw": {k: np.asarray(raw[k]).tolist() for k in _RAW_KEYS},
        "wall_seconds": round(float(raw["wall"]), 3),
        "world_ticks": (int(block[1]) - int(block[0])) * ticks,
        "device": str(raw["device"]),
    }


def validate_unit_reuse(uid: str, payload: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    """Refuse a staged unit whose id, schema or reuse key differs from the plan."""
    if payload.get("schema") != V3_INTRUDER_V2_UNIT_SCHEMA or payload.get("unit_id") != uid:
        raise ValueError(f"staged intruder v2 unit {uid!r} has a foreign schema or unit_id")
    if payload.get("reuse_key") != json.loads(json.dumps(dict(expected))):
        raise ValueError(f"staged intruder v2 unit {uid!r} reuse key differs from this plan")


# ----------------------------------------------------------------------------------- summary


def _t_quantile_975(dof: int) -> float:
    """Two-sided 95% Student-t quantile (Cornish-Fisher expansion; < 0.2% off for dof >= 3)."""
    z = 1.959963984540054
    if dof <= 0:
        return float("nan")
    v = float(dof)
    return (
        z
        + (z**3 + z) / (4 * v)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * v**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * v**3)
    )


def _stack_raw(units: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    units = sorted(units, key=lambda u: int(u["world_range"][0]))
    return {
        k: np.concatenate([np.asarray(u["raw"][k], dtype=np.int64) for u in units], axis=0)
        for k in _RAW_KEYS
    }


def _leg_rows(
    raw: Mapping[str, np.ndarray],
    *,
    desc: list[dict[str, Any]],
    label: str,
    sha: str,
    opts: Mapping[str, Any],
    leg: str,
    seed: int,
    bootstrap_samples: int,
) -> list[dict[str, Any]]:
    """Per-role rows for one candidate's leg (v1 metrics plus share per seat and kills/1k)."""
    spec = leg_spec(opts, leg)
    res = summarize_intruder(
        desc=desc,
        candidate=SimpleNamespace(label=label, source_checkpoint_sha256=sha),  # type: ignore
        seats=raw["seats"],
        steps=raw["steps"],
        mass=raw["mass"],
        deaths=raw["deaths"],
        kills=raw["kills"],
        top1_ticks=raw["top1_ticks"],
        first_top1=raw["first_top1"],
        alive_end=raw["alive_end"],
        cfg={
            "burnin_ticks": spec["burnin_ticks"],
            "window_ticks": spec["window_ticks"],
            "bootstrap_samples": int(bootstrap_samples),
        },
        seed=int(seed),
        wall=0.0,
    )
    e_cnt = int(raw["steps"].shape[0])
    rng = np.random.Generator(np.random.PCG64((int(seed) ^ 0x1A7E) & 0xFFFF_FFFF_FFFF_FFFF))
    n_bs = int(bootstrap_samples)
    bs_idx = rng.integers(0, e_cnt, size=(n_bs, e_cnt)) if n_bs > 0 and e_cnt > 1 else None
    rows = []
    for r, row in enumerate(res["roles"]):
        parity = float(row["seat_parity_share"])
        kpk, kpk_ci = _bootstrap_world_ratio_ci(
            raw["kills"][:, r].astype(np.float64),
            raw["steps"][:, r].astype(np.float64),
            bs_idx=bs_idx,
            scale=1000.0,
        )
        out = dict(row)
        out["share_per_seat"] = round(row["mass_share"] / parity, 6) if parity > 0 else None
        out["share_per_seat_ci95"] = (
            [round(v / parity, 6) for v in row["mass_share_ci95"]] if parity > 0 else None
        )
        out["kills_per_1k_agent_steps"] = kpk
        out["kills_per_1k_agent_steps_ci95"] = kpk_ci
        rows.append(out)
    return rows


def paired_share_per_seat(
    cand: Mapping[str, np.ndarray],
    base: Mapping[str, np.ndarray],
    *,
    seed: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    """Candidate minus baseline share per seat (role 0) on the same worlds.

    ``delta`` is the difference of the pooled (ratio-of-sums) shares per seat, the headline
    estimator, with a world-paired bootstrap CI (one resample of worlds applied to both).
    ``mean_world_delta`` is the mean of per-world share-per-seat differences with a paired t CI.
    """
    if cand["mass"].shape != base["mass"].shape or not np.array_equal(cand["seats"], base["seats"]):
        raise ValueError("paired intruder comparison needs the same worlds and seats")
    e_cnt = int(cand["mass"].shape[0])
    parity = float(cand["seats"][:, 0].sum()) / float(cand["seats"].sum())
    m_c, t_c = cand["mass"][:, 0].astype(np.float64), cand["mass"].sum(axis=1).astype(np.float64)
    m_b, t_b = base["mass"][:, 0].astype(np.float64), base["mass"].sum(axis=1).astype(np.float64)
    pooled = (m_c.sum() / max(t_c.sum(), 1e-12) - m_b.sum() / max(t_b.sum(), 1e-12)) / parity
    rng = np.random.Generator(np.random.PCG64((int(seed) ^ 0x9A12) & 0xFFFF_FFFF_FFFF_FFFF))
    n_bs = int(bootstrap_samples)
    if n_bs > 0 and e_cnt > 1:
        idx = rng.integers(0, e_cnt, size=(n_bs, e_cnt))
        bs = (
            m_c[idx].sum(axis=1) / np.maximum(t_c[idx].sum(axis=1), 1e-12)
            - m_b[idx].sum(axis=1) / np.maximum(t_b[idx].sum(axis=1), 1e-12)
        ) / parity
        lo, hi = np.percentile(bs, [2.5, 97.5])
        boot_ci = [round(float(lo), 6), round(float(hi), 6)]
        p_le0 = float(np.mean(bs <= 0.0))
    else:
        boot_ci, p_le0 = [round(float(pooled), 6)] * 2, None
    w_c = np.where(t_c > 0, m_c / np.maximum(t_c, 1e-12), 0.0) / parity
    w_b = np.where(t_b > 0, m_b / np.maximum(t_b, 1e-12), 0.0) / parity
    d = w_c - w_b
    mean_d = float(d.mean()) if e_cnt else 0.0
    if e_cnt > 1:
        half = _t_quantile_975(e_cnt - 1) * float(d.std(ddof=1)) / math.sqrt(e_cnt)
        t_ci = [round(mean_d - half, 6), round(mean_d + half, 6)]
    else:
        t_ci = [round(mean_d, 6)] * 2
    return {
        "paired_worlds": e_cnt,
        "delta_share_per_seat": round(float(pooled), 6),
        "delta_share_per_seat_paired_bootstrap_ci95": boot_ci,
        "bootstrap_fraction_delta_le_0": None if p_le0 is None else round(p_le0, 6),
        "mean_world_delta_share_per_seat": round(mean_d, 6),
        "mean_world_delta_paired_t_ci95": t_ci,
    }


_CANDIDATE_KEYS: tuple[str, ...] = (
    "mass_share",
    "mass_share_ci95",
    "share_per_seat",
    "share_per_seat_ci95",
    "kills_per_1k_agent_steps",
    "kills_per_1k_agent_steps_ci95",
    "deaths_per_1k_agent_steps",
    "deaths_per_1k_agent_steps_ci95",
    "kill_death_ratio_smoothed",
    "kill_death_ratio_ci95",
    "top1_share_of_window_ticks",
    "top1_share_ci95",
    "worlds_reaching_top1",
    "worlds_reaching_top1_ci95",
    "restricted_mean_ticks_to_top1",
    "alive_at_end_fraction",
    "kills",
    "deaths",
    "acted_steps",
)


def summarize_intruder_v2(
    units: Mapping[str, Mapping[str, Any]],
    *,
    candidates: Sequence[tuple[str, str]],
    references: Sequence[LoadedEvalPolicy],
    scripted: Sequence[str],
    opts: Mapping[str, Any],
    seed: int,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    arena_radius: float | None = None,
    candidate_training_radii: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Per-leg candidate rows and paired deltas from completed units (``unit_id -> payload``).

    ``candidates`` are ``(label, sha256)`` in job order. A candidate's leg is reported once all
    its blocks are present; the baseline is ``opts['baseline']`` (a label) or the first
    candidate.
    """
    desc_field = _build_opponent_descriptors(references, list(scripted))  # type: ignore[arg-type]
    blocks = world_blocks(opts)
    labels = [lb for lb, _ in candidates]
    baseline = opts.get("baseline") or (labels[0] if labels else None)
    if baseline is not None and baseline not in labels:
        raise ValueError(f"baseline {baseline!r} is not a candidate label {labels}")
    legs: dict[str, Any] = {}
    for leg in opts["legs"]:
        spec = leg_spec(opts, leg)
        out_spec = (
            {**spec, "arena_radius": float(arena_radius)}
            if arena_radius is not None and spec["arena_radius"] is None
            else spec
        )
        rows, raws, field_rows = [], {}, None
        for label, sha in candidates:
            have = [units.get(unit_id(leg, sha, blk)) for blk in blocks]
            done = [u for u in have if u is not None]
            entry: dict[str, Any] = {
                "label": label,
                "candidate_sha256": sha,
                "blocks_done": len(done),
                "blocks_total": len(blocks),
            }
            if candidate_training_radii is not None and label in candidate_training_radii:
                entry["training_arena_radius"] = float(candidate_training_radii[label])
            if len(done) == len(blocks):
                raw = _stack_raw(done)
                raws[label] = raw
                desc = [
                    {"role_id": 0, "opponent_key": f"candidate:{label}", "kind": "candidate"},
                    *desc_field,
                ]
                r_rows = _leg_rows(
                    raw,
                    desc=desc,
                    label=label,
                    sha=sha,
                    opts=opts,
                    leg=leg,
                    seed=seed,
                    bootstrap_samples=bootstrap_samples,
                )
                entry.update({k: r_rows[0][k] for k in _CANDIDATE_KEYS})
                entry["worlds"] = int(raw["mass"].shape[0])
                if field_rows is None:
                    field_rows = {"as_seen_by": label, "roles": r_rows[1:]}
            rows.append(entry)
        paired = []
        if baseline in raws:
            for label, _ in candidates:
                if label == baseline or label not in raws:
                    continue
                paired.append(
                    {
                        "candidate": label,
                        "baseline": baseline,
                        **paired_share_per_seat(
                            raws[label],
                            raws[baseline],
                            seed=seed,
                            bootstrap_samples=bootstrap_samples,
                        ),
                    }
                )
        legs[leg] = {
            "spec": out_spec,
            "complete": all(lb in raws for lb in labels),
            "candidates": rows,
            "paired_vs_baseline": paired,
            "field": field_rows,
        }
    return {"baseline": baseline, "legs": legs}


# ---------------------------------------------------------------------------------- runner


def run_intruder_v2_mode(
    candidates: Sequence[LoadedEvalPolicy],
    references: Sequence[LoadedEvalPolicy],
    scripted: Sequence[str],
    opts: Mapping[str, Any],
    *,
    learner_slots: int,
    seed: int,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    output_dir: Path | None = None,
    verified_units: Mapping[str, Path] | None = None,
    should_stop: Callable[[], bool] | None = None,
    deterministic: bool = True,
    arena_radius: float | None = None,
) -> dict[str, Any]:
    """Play (or reuse) every planned unit in canonical order and summarize; an ``arena_eval``
    ``intruder`` mode result. Stops cleanly between units on ``should_stop`` or after
    ``opts['unit_limit']`` new units; a unit interrupted mid-play is discarded."""
    from research.v3_ppo.exports import (
        artifact_or_sidecar_exists,
        write_create_only_artifact,
        write_create_only_json,
    )

    validate_intruder_field(scripted, int(opts["top1_hold_ticks"]))
    if not candidates:
        raise ValueError("intruder v2 needs at least one candidate")
    base_cfg = validate_compatible_policies([*candidates, *references], arena_radius=arena_radius)
    ref_shas = [r.source_checkpoint_sha256 for r in references]
    shas = [c.source_checkpoint_sha256 for c in candidates]
    plan = plan_units(shas, opts)
    keys = {
        unit_id(leg, shas[c], blk): unit_reuse_key(
            opts=opts,
            leg=leg,
            block=blk,
            base_game_cfg=base_cfg,
            learner_slots=learner_slots,
            seed=seed,
            candidate_sha256=shas[c],
            reference_sha256s=ref_shas,
            scripted=scripted,
        )
        for leg, blk, c in plan
    }
    verified = dict(verified_units or {})
    foreign = sorted(set(verified) - set(keys))
    if foreign:
        raise ValueError(f"staged units do not belong to this intruder v2 plan: {foreign}")
    labels = [c.label for c in candidates]
    if len(set(labels)) != len(labels):
        raise ValueError(f"intruder v2 candidate labels must be unique, got {labels}")
    done: dict[str, dict[str, Any]] = {}
    unit_bytes: dict[str, bytes] = {}
    for uid, path in verified.items():
        raw_bytes = Path(path).read_bytes()
        payload = json.loads(raw_bytes.decode("utf-8"))
        validate_unit_reuse(uid, payload, keys[uid])
        done[uid] = payload
        unit_bytes[uid] = raw_bytes
    out_dir = None
    if output_dir is not None:
        out_dir = Path(output_dir) / "candidates"
        out_dir.mkdir(parents=True, exist_ok=True)
        # Every session's output holds the whole plan done so far: reused units are copied
        # byte for byte (create-only, with sidecars), so the next session resumes from this
        # output alone.
        for uid in sorted(unit_bytes):
            dst = out_dir / f"{uid}.json"
            if not artifact_or_sidecar_exists(dst):
                write_create_only_artifact(dst, unit_bytes[uid])

    limit = opts.get("unit_limit")
    t0 = time.perf_counter()
    computed, stopped_by = 0, None
    for leg, blk, c in plan:
        uid = unit_id(leg, shas[c], blk)
        if uid in done:
            continue
        if limit is not None and computed >= int(limit):
            stopped_by = "unit_limit"
            break
        if should_stop is not None and should_stop():
            stopped_by = "stop_requested"
            break
        try:
            payload = play_unit(
                candidates[c],
                references,
                scripted,
                opts,
                leg=leg,
                block=blk,
                learner_slots=learner_slots,
                seed=seed,
                reuse_key=keys[uid],
                deterministic=deterministic,
                should_stop=should_stop,
                arena_radius=arena_radius,
            )
        except StopRequestedError:
            stopped_by = "stop_requested"
            break
        if out_dir is not None:
            write_create_only_json(out_dir / f"{uid}.json", payload)
        done[uid] = payload
        computed += 1

    cand_training_radii = (
        {c.label: float(c.ckpt_config.game_arena_radius) for c in candidates}
        if arena_radius is not None
        else None
    )
    summary = summarize_intruder_v2(
        done,
        candidates=[(c.label, c.source_checkpoint_sha256) for c in candidates],
        references=references,
        scripted=scripted,
        opts=opts,
        seed=seed,
        bootstrap_samples=bootstrap_samples,
        arena_radius=arena_radius,
        candidate_training_radii=cand_training_radii,
    )
    unit_walls = {
        leg: [float(u["wall_seconds"]) for u in done.values() if u["leg"] == leg]
        for leg in opts["legs"]
    }
    unit_wts = {
        leg: sum(int(u["world_ticks"]) for u in done.values() if u["leg"] == leg)
        for leg in opts["legs"]
    }
    return {
        "schema": V3_INTRUDER_V2_SCHEMA,
        "mode": "intruder",
        "intruder_version": 2,
        "code_commit": resolve_code_commit(),
        "seed": int(seed),
        "intruder_options": dict(opts),
        **(
            {"eval_world": eval_world_record(arena_radius, None)}
            if arena_radius is not None
            else {}
        ),
        "learner_slots": int(learner_slots),
        "num_snakes": int(base_cfg.num_snakes),
        "candidates": [
            {
                "label": c.label,
                "sha256": c.source_checkpoint_sha256,
                "net_size": str(c.net_size),
                **(
                    {"training_arena_radius": float(c.ckpt_config.game_arena_radius)}
                    if arena_radius is not None
                    else {}
                ),
            }
            for c in candidates
        ],
        "references": [r.label for r in references],
        **(
            {
                "reference_training_arena_radii": {
                    r.label: float(r.ckpt_config.game_arena_radius) for r in references
                }
            }
            if arena_radius is not None
            else {}
        ),
        "scripted_opponents": [str(s) for s in scripted],
        "units": {
            "planned": len(plan),
            "reused": len(verified),
            "computed": computed,
            "pending": len(plan) - len(done),
        },
        "complete": len(done) == len(plan),
        "aborted": stopped_by == "stop_requested",
        "stopped_by": stopped_by,
        **summary,
        "throughput": {
            "wall_seconds": round(time.perf_counter() - t0, 3),
            "world_ticks_per_sec_by_leg": {
                leg: round(unit_wts[leg] / max(1e-9, sum(unit_walls[leg])), 3)
                for leg in opts["legs"]
                if unit_walls[leg]
            },
        },
    }


def format_intruder_v2_markdown(result: Mapping[str, Any]) -> str:
    """Markdown: per leg, one row per candidate, then paired deltas against the baseline."""
    o = result.get("intruder_options", {})
    u = result.get("units", {})
    lines = [
        "# Game V3.1 intruder evaluation v2 (`intruder`, seat-paired)",
        "",
        f"- **Commit:** `{result.get('code_commit')}` | **Seed:** `{result.get('seed')}` | "
        f"**Baseline:** `{result.get('baseline')}`",
        f"- **Worlds per leg:** `{o.get('worlds')}` in blocks of `{o.get('world_block')}`; "
        f"`{result.get('learner_slots')}` candidate seats of `{result.get('num_snakes')}`",
        f"- **Units:** {u.get('planned')} planned, {u.get('reused')} reused, "
        f"{u.get('computed')} computed, {u.get('pending')} pending"
        + ("" if result.get("complete") else f" (**incomplete**: {result.get('stopped_by')})"),
    ]
    ew = result.get("eval_world")
    ov_r = ew.get("arena_radius") if isinstance(ew, Mapping) else None
    if ov_r is None:
        ov_r = o.get("arena_radius")
    if ov_r is not None:
        cand_radii = ", ".join(
            f"`{c['label']}` (`r={c['training_arena_radius']:g}`)"
            for c in result.get("candidates", [])
            if isinstance(c, Mapping) and c.get("training_arena_radius") is not None
        )
        ref_map = result.get("reference_training_arena_radii")
        ref_radii = (
            ", ".join(f"`{k}` (`r={float(v):g}`)" for k, v in ref_map.items())
            if isinstance(ref_map, Mapping) and ref_map
            else ""
        )
        radii_notes = [
            *(f"candidate training radii: {cand_radii}" for _ in (0,) if cand_radii),
            *(f"reference training radii: {ref_radii}" for _ in (0,) if ref_radii),
        ]
        lines.append(
            f"- **Arena radius override:** `{float(ov_r):g}`"
            + (f" ({'; '.join(radii_notes)})" if radii_notes else "")
        )
    head = (
        "| candidate | share [95%] | share/seat [95%] | kills/1k | deaths/1k | K/D [95%] | "
        "top-1 share | reach top-1 | blocks |"
    )
    for leg, body in result.get("legs", {}).items():
        sp = body["spec"]
        arena = "" if sp["arena_radius"] is None else f", arena radius {sp['arena_radius']:g}"
        lines += [
            "",
            f"## {leg}: {sp['burnin_ticks']} + {sp['window_ticks']} ticks{arena}",
            "",
            head,
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in body["candidates"]:
            blk = f"{r['blocks_done']}/{r['blocks_total']}"
            if "mass_share" not in r:
                lines.append(f"| {r['label']} | | | | | | | | {blk} |")
                continue
            ms, sps, kd = r["mass_share_ci95"], r["share_per_seat_ci95"], r["kill_death_ratio_ci95"]
            lines.append(
                f"| {r['label']} | {100 * r['mass_share']:.2f}% [{100 * ms[0]:.2f}, "
                f"{100 * ms[1]:.2f}] | {r['share_per_seat']:.3f} [{sps[0]:.3f}, {sps[1]:.3f}] | "
                f"{r['kills_per_1k_agent_steps']} | {r['deaths_per_1k_agent_steps']} | "
                f"{r['kill_death_ratio_smoothed']:.2f} [{kd[0]:.2f}, {kd[1]:.2f}] | "
                f"{r['top1_share_of_window_ticks']} | {r['worlds_reaching_top1']} | {blk} |"
            )
        if body["paired_vs_baseline"]:
            lines += [
                "",
                "| vs baseline | delta share/seat [paired bootstrap 95%] | "
                "mean world delta [paired t 95%] | P(delta <= 0) |",
                "|---|---|---|---|",
            ]
            for p in body["paired_vs_baseline"]:
                b, t = (
                    p["delta_share_per_seat_paired_bootstrap_ci95"],
                    p["mean_world_delta_paired_t_ci95"],
                )
                lines.append(
                    f"| {p['candidate']} - {p['baseline']} | {p['delta_share_per_seat']:+.4f} "
                    f"[{b[0]:+.4f}, {b[1]:+.4f}] | {p['mean_world_delta_share_per_seat']:+.4f} "
                    f"[{t[0]:+.4f}, {t[1]:+.4f}] | {p['bootstrap_fraction_delta_le_0']} |"
                )
    lines.append("")
    return "\n".join(lines)
