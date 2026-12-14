"""Intruder evaluation for Game V3.1: a candidate's 4 seats in a varied 20-seat field.

Proposed headline metric (Fable plan 2026-12-10 item 2). The stage-1 gate (12v12 against one
reference) now mostly measures foraging between cautious grazers; here the candidate is a minority
intruder among older checkpoints, an exploiter and scripted attackers, and is scored on fighting as
well as foraging:

- kill/death ratio (kills of other roles' seats per own death),
- survival (deaths per 1k agent steps, ticks per death, seats alive at the end),
- time to top-1 by mass: from a fresh world, the first tick from which the role has held the
  world's strictly heaviest snake for ``top1_hold_ticks`` ticks; reported as the share of worlds
  that reach it and the restricted mean time (censored at the game length),
- top-1 share over the window (share of ticks the heaviest snake is the role's) and mass share.

Every role (candidate, each reference, each scripted bot) gets the same rows, so the field's own
ranking is visible. CIs are 95% world bootstraps with one shared resample per candidate (as in
``anchor_eval``). Seats and world seeds come from the anchor seat assignment and are identical for
every candidate, so candidates scored on the same seed are paired.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from research.arena_ppo.runtime import configure_determinism, synchronize_device
from research.game_v3.config import GameV3Config
from research.game_v3.obs import LearnerIndex, allocate_obs_batch, build_obs
from research.game_v3.sim import GameV3Sim
from research.v3_ppo.anchor_eval import (
    _bootstrap_world_ratio_ci,
    _build_opponent_descriptors,
    build_anchor_seat_assignment,
)
from research.v3_ppo.arena_eval_common import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_EVAL_SEED,
    LoadedEvalPolicy,
    eval_world_record,
    resolve_code_commit,
    validate_compatible_policies,
)
from research.v3_ppo.arena_eval_match import _make_action_generator, act_policy_chunked
from research.v3_ppo.config import VALID_OPPONENT_POLICIES
from research.v3_ppo.eval import derive_world_seeds, preserve_rng_state
from research.v3_ppo.scripted_opponents import scripted_multi_opponent_actions
from research.v3_ppo.trainer import StopRequestedError, seed_everything

V3_INTRUDER_EVAL_SCHEMA: str = "v3-ppo-intruder-eval/v1"
_INTRUDER_WORLD_SEED_STREAM: int = 4100
_INTRUDER_CAND_GEN_SALT: int = 0x1A7E_D0E5


def top1_role(length: torch.Tensor, alive: torch.Tensor, role: torch.Tensor) -> torch.Tensor:
    """Role ``(E,)`` of each world's strictly heaviest live snake, or -1 on a tie or no snake."""
    eff = torch.where(alive, length.to(torch.int64), torch.full_like(role, -1))
    best, best_slot = eff.max(dim=1)
    n_best = (eff == best[:, None]).sum(dim=1)
    r = role.gather(1, best_slot[:, None]).squeeze(1)
    return torch.where((n_best == 1) & (best > 0), r, torch.full_like(r, -1))


@torch.no_grad()
def play_intruder_worlds(
    candidate: LoadedEvalPolicy,
    references: Sequence[LoadedEvalPolicy],
    scripted: Sequence[str],
    opponent_seat_counts: Sequence[int],
    *,
    num_envs: int,
    learner_slots: int,
    burnin_ticks: int,
    window_ticks: int,
    top1_hold_ticks: int,
    seed: int,
    deterministic: bool = True,
    should_stop: Callable[[], bool] | None = None,
    world_range: tuple[int, int] | None = None,
    game_cfg_override: GameV3Config | None = None,
    world_seed_stream: int = _INTRUDER_WORLD_SEED_STREAM,
    gen_salt: int = 0,
    arena_radius: float | None = None,
) -> dict[str, Any]:
    """Play the intruder field and return raw per-world ``(E, R)`` counters (numpy).

    World seeds and the seat assignment are built for all ``num_envs`` worlds and then cut to
    ``world_range=(a, b)`` (default: all), so a world's seed and seats do not depend on how the
    worlds are split into blocks. ``game_cfg_override`` replaces the policies' game config (for
    a dense or other leg); ``gen_salt`` is XOR-ed into every action-generator seed (0 keeps the
    v1 streams).
    """
    neural = [candidate, *references]
    game_cfg = validate_compatible_policies(neural, arena_radius=arena_radius)
    if game_cfg_override is not None:
        game_cfg = game_cfg_override
    dev = next(candidate.model.parameters()).device
    for p in neural:
        p.model.eval()
    e_total, burnin, window = int(num_envs), int(burnin_ticks), int(window_ticks)
    w0, w1 = (0, e_total) if world_range is None else (int(world_range[0]), int(world_range[1]))
    if not (0 <= w0 < w1 <= e_total):
        raise ValueError(f"world_range must satisfy 0 <= a < b <= {e_total}, got {world_range}")
    e_cnt = w1 - w0
    n_refs = len(references)
    n_roles = 1 + n_refs + len(scripted)
    total = burnin + window
    salt = int(gen_salt)
    t0 = time.perf_counter()

    with preserve_rng_state():
        if dev.type == "cpu" and deterministic:
            configure_determinism(True)
        seed_everything(int(seed))
        seeds = derive_world_seeds(int(seed), e_total, stream_id=int(world_seed_stream))[w0:w1]
        sim = GameV3Sim(game_cfg, num_envs=e_cnt, device=dev, seeds=seeds)
        n_cnt = sim.N
        role = build_anchor_seat_assignment(
            e_total,
            n_cnt,
            int(learner_slots),
            n_roles - 1,
            seed=int(seed),
            opponent_seat_counts=list(opponent_seat_counts),
            device=dev,
        )
        if (w0, w1) != (0, e_total):
            role = role[w0:w1].contiguous()
        role_flat = role.reshape(-1)
        groups = []  # (LearnerIndex | None, obs, [(role_id, rows in group, flat seat ids)])
        layouts = list(dict.fromkeys(p.obs_layout for p in neural))
        for layout in layouts:
            ids = [r for r, p in enumerate(neural) if p.obs_layout == layout]
            if len(layouts) > 1:
                # Mixed layouts (e.g. an L or leader-context candidate among standard
                # references): build each layout for all seats and pick rows by flat seat id,
                # as round-robin and the head-to-head fix (f74b917a) do. Selected rows equal
                # the per-subset build; the subset path is kept for a single layout.
                obs = allocate_obs_batch(sim, obs_config=layout.obs_config)
                subs = [
                    (r, flat, flat)
                    for r in ids
                    for flat in [torch.nonzero(role_flat == r, as_tuple=False).squeeze(1)]
                ]
                groups.append((None, obs, subs))
                continue
            mask = torch.zeros((e_cnt, n_cnt), dtype=torch.bool, device=dev)
            for r in ids:
                mask |= role == r
            li = LearnerIndex(sim, mask)
            obs = allocate_obs_batch(sim, li, obs_config=layout.obs_config)
            g_roles = role_flat[mask.reshape(-1)]
            subs = [
                (
                    r,
                    torch.nonzero(g_roles == r, as_tuple=False).squeeze(1),
                    torch.nonzero(role_flat == r, as_tuple=False).squeeze(1),
                )
                for r in ids
            ]
            groups.append((li, obs, subs))
        scripted_masks = {name: role == (1 + n_refs + i) for i, name in enumerate(scripted)}
        gens = [
            _make_action_generator(dev, (int(seed) ^ _INTRUDER_CAND_GEN_SALT) ^ salt),
            *[
                _make_action_generator(dev, (int(seed) ^ (0x9E37_79B9 * (r + 101))) ^ salt)
                for r in range(n_refs)
            ],
        ]

        z = lambda: torch.zeros((e_cnt, n_roles), dtype=torch.int64, device=dev)  # noqa: E731
        steps, mass, deaths, kills, top1_ticks = z(), z(), z(), z(), z()
        streak = z()
        first_top1 = torch.full((e_cnt, n_roles), -1, dtype=torch.int64, device=dev)
        role_ids = torch.arange(n_roles, device=dev)[None, :]
        acts_flat = torch.full((e_cnt * n_cnt,), 2, dtype=torch.long, device=dev)

        for tick in range(total):
            if should_stop is not None and tick % 16 == 0 and should_stop():
                raise StopRequestedError(f"Stop requested during intruder eval at tick {tick}")
            acts_flat.fill_(2)
            for li, obs, subs in groups:
                if li is None:
                    build_obs(sim, out=obs)
                    o_r1, o_r4, o_r16, o_sc, o_am = (
                        t.flatten(0, 1)
                        for t in (
                            obs.raster_s1,
                            obs.raster_s4,
                            obs.raster_s16,
                            obs.scalars,
                            obs.action_mask,
                        )
                    )
                else:
                    build_obs(sim, learner_index=li, out=obs)
                    o_r1, o_r4, o_r16, o_sc, o_am = (
                        obs.raster_s1,
                        obs.raster_s4,
                        obs.raster_s16,
                        obs.scalars,
                        obs.action_mask,
                    )
                for r, rows, flat_ids in subs:
                    if int(rows.numel()) == 0:
                        continue
                    a = act_policy_chunked(
                        neural[r],
                        o_r1.index_select(0, rows),
                        o_r4.index_select(0, rows),
                        o_r16.index_select(0, rows),
                        o_sc.index_select(0, rows),
                        o_am.index_select(0, rows),
                        generator=gens[r],
                    )
                    acts_flat.index_copy_(0, flat_ids, a)
            acts = scripted_multi_opponent_actions(
                sim, scripted_masks, acts_flat.view(e_cnt, n_cnt)
            )
            acted = sim.alive & ~sim.truncated_pending
            pre_len = sim.length.to(torch.int64)
            info = sim.step(acts)

            top = top1_role(sim.length, sim.alive, role)  # (E,)
            is_top = top[:, None] == role_ids
            streak = torch.where(is_top, streak + 1, torch.zeros_like(streak))
            newly = (streak == int(top1_hold_ticks)) & (first_top1 < 0)
            first_top1 = torch.where(newly, tick + 1 - int(top1_hold_ticks), first_top1)

            if tick >= burnin:
                steps.scatter_add_(1, role, acted.to(torch.int64))
                mass.scatter_add_(1, role, torch.where(acted, pre_len, 0))
                died = acted & info.died
                deaths.scatter_add_(1, role, died.to(torch.int64))
                ks = info.killer_id
                k_role = role.gather(1, ks.clamp(0, n_cnt - 1).to(torch.int64))
                hostile = died & (ks >= 0) & (k_role != role)
                kills.scatter_add_(1, k_role, hostile.to(torch.int64))
                top1_ticks += is_top.to(torch.int64)

        end_alive = sim.alive & ~sim.truncated_pending
        alive_end = z()
        alive_end.scatter_add_(1, role, end_alive.to(torch.int64))
        synchronize_device(dev)
        wall = time.perf_counter() - t0

    seats = torch.stack([(role == r).sum(dim=1) for r in range(n_roles)], dim=1).cpu().numpy()
    return {
        "game_cfg": game_cfg,
        "device": dev,
        "num_snakes": int(n_cnt),
        "seats": seats,
        "steps": steps.cpu().numpy(),
        "mass": mass.cpu().numpy(),
        "deaths": deaths.cpu().numpy(),
        "kills": kills.cpu().numpy(),
        "top1_ticks": top1_ticks.cpu().numpy(),
        "first_top1": first_top1.cpu().numpy(),
        "alive_end": alive_end.cpu().numpy(),
        "wall": wall,
    }


@torch.no_grad()
def evaluate_intruder(
    candidate: LoadedEvalPolicy,
    references: Sequence[LoadedEvalPolicy],
    scripted: Sequence[str],
    opponent_seat_counts: Sequence[int],
    *,
    num_envs: int = 64,
    learner_slots: int = 4,
    burnin_ticks: int = 3000,
    window_ticks: int = 6000,
    top1_hold_ticks: int = 50,
    seed: int = DEFAULT_EVAL_SEED,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    deterministic: bool = True,
    should_stop: Callable[[], bool] | None = None,
    game_cfg_override: GameV3Config | None = None,
    arena_radius: float | None = None,
) -> dict[str, Any]:
    """Play one candidate (role 0) against the field and return the intruder metrics.

    ``game_cfg_override`` (default ``None``: the policies' own game) plays another arena, e.g.
    the intruder-v2 dense leg's smaller radius; the canary uses it to time that leg.
    """
    validate_intruder_field(scripted, top1_hold_ticks)
    raw = play_intruder_worlds(
        candidate,
        references,
        scripted,
        opponent_seat_counts,
        num_envs=int(num_envs),
        learner_slots=int(learner_slots),
        burnin_ticks=int(burnin_ticks),
        window_ticks=int(window_ticks),
        top1_hold_ticks=int(top1_hold_ticks),
        seed=int(seed),
        deterministic=deterministic,
        should_stop=should_stop,
        game_cfg_override=game_cfg_override,
        arena_radius=arena_radius,
    )
    desc = [
        {"role_id": 0, "opponent_key": f"candidate:{candidate.label}", "kind": "candidate"},
        *_build_opponent_descriptors(references, list(scripted)),  # type: ignore[arg-type]
    ]
    cfg: dict[str, Any] = {
        "num_envs": int(num_envs),
        "num_snakes": raw["num_snakes"],
        "arena_radius": float(raw["game_cfg"].arena_radius),
        "learner_slots": int(learner_slots),
        "opponent_seat_counts": [int(c) for c in opponent_seat_counts],
        "burnin_ticks": int(burnin_ticks),
        "window_ticks": int(window_ticks),
        "top1_hold_ticks": int(top1_hold_ticks),
        "temperature": 1.0,
        "bootstrap_samples": int(bootstrap_samples),
        "device": str(raw["device"]),
        "world_seed_stream": _INTRUDER_WORLD_SEED_STREAM,
    }
    if arena_radius is not None and game_cfg_override is None:
        cfg["eval_world"] = eval_world_record(arena_radius, None)
        cfg["candidate_training_arena_radius"] = float(candidate.ckpt_config.game_arena_radius)
        cfg["reference_training_arena_radii"] = {
            r.label: float(r.ckpt_config.game_arena_radius) for r in references
        }
    return summarize_intruder(
        desc=desc,
        candidate=candidate,
        seats=raw["seats"],
        steps=raw["steps"],
        mass=raw["mass"],
        deaths=raw["deaths"],
        kills=raw["kills"],
        top1_ticks=raw["top1_ticks"],
        first_top1=raw["first_top1"],
        alive_end=raw["alive_end"],
        cfg=cfg,
        seed=int(seed),
        wall=raw["wall"],
    )


def validate_intruder_field(scripted: Sequence[str], top1_hold_ticks: int) -> None:
    """Refuse unknown or repeated scripted opponents and a hold below one tick."""
    for name in scripted:
        if name not in VALID_OPPONENT_POLICIES:
            raise ValueError(f"unknown scripted opponent {name!r}")
    if len(set(scripted)) != len(scripted):
        raise ValueError("scripted opponents must be distinct (use seat counts for more seats)")
    if top1_hold_ticks < 1:
        raise ValueError("top1_hold_ticks must be >= 1")


def summarize_intruder(
    *,
    desc: list[dict[str, Any]],
    candidate: LoadedEvalPolicy,
    seats: np.ndarray,
    steps: np.ndarray,
    mass: np.ndarray,
    deaths: np.ndarray,
    kills: np.ndarray,
    top1_ticks: np.ndarray,
    first_top1: np.ndarray,
    alive_end: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
    wall: float,
) -> dict[str, Any]:
    """Per-role metric rows with 95% world-bootstrap CIs from per-world ``(E, R)`` arrays."""
    e_cnt, n_roles = steps.shape
    bs_n = int(cfg["bootstrap_samples"])
    rng = np.random.Generator(np.random.PCG64((int(seed) ^ 0x1A7E) & 0xFFFF_FFFF_FFFF_FFFF))
    bs_idx = rng.integers(0, e_cnt, size=(bs_n, e_cnt)) if bs_n > 0 and e_cnt > 1 else None
    total_ticks = int(cfg["burnin_ticks"]) + int(cfg["window_ticks"])
    window = int(cfg["window_ticks"])
    tot_mass_w = mass.sum(axis=1).astype(np.float64)
    ones = np.ones((e_cnt,), dtype=np.float64)
    rows = []
    for r in range(n_roles):
        f = lambda a: a[:, r].astype(np.float64)  # noqa: E731
        reached = (first_top1[:, r] >= 0).astype(np.float64)
        t_top1 = np.where(first_top1[:, r] >= 0, first_top1[:, r], total_ticks).astype(np.float64)
        share, share_ci = _bootstrap_world_ratio_ci(f(mass), tot_mass_w, bs_idx=bs_idx)
        parity = float(seats[:, r].sum()) / float(seats.sum())
        kd, kd_ci = _bootstrap_world_ratio_ci(
            f(kills), f(deaths), bs_idx=bs_idx, smooth_num=0.5, smooth_den=0.5
        )
        dpk, dpk_ci = _bootstrap_world_ratio_ci(f(deaths), f(steps), bs_idx=bs_idx, scale=1000.0)
        t1s, t1s_ci = _bootstrap_world_ratio_ci(f(top1_ticks), ones * window, bs_idx=bs_idx)
        reach, reach_ci = _bootstrap_world_ratio_ci(reached, ones, bs_idx=bs_idx)
        rmt, rmt_ci = _bootstrap_world_ratio_ci(t_top1, ones, bs_idx=bs_idx, decimals=1)
        n_d, n_s = int(deaths[:, r].sum()), int(steps[:, r].sum())
        rows.append(
            {
                **desc[r],
                "seats_total": int(seats[:, r].sum()),
                "acted_steps": n_s,
                "time_averaged_length": round(float(mass[:, r].sum()) / max(1, n_s), 4),
                "mass_share": share,
                "mass_share_ci95": share_ci,
                "seat_parity_share": round(parity, 6),
                "mass_share_per_seat_index": round(share / parity, 4) if parity > 0 else None,
                "kills": int(kills[:, r].sum()),
                "deaths": n_d,
                "kill_death_ratio_smoothed": kd,
                "kill_death_ratio_ci95": kd_ci,
                "deaths_per_1k_agent_steps": dpk,
                "deaths_per_1k_agent_steps_ci95": dpk_ci,
                "ticks_per_death": round(n_s / n_d, 1) if n_d > 0 else None,
                "alive_at_end_fraction": round(
                    float(alive_end[:, r].sum()) / max(1, int(seats[:, r].sum())), 6
                ),
                "top1_share_of_window_ticks": t1s,
                "top1_share_ci95": t1s_ci,
                "worlds_reaching_top1": reach,
                "worlds_reaching_top1_ci95": reach_ci,
                "restricted_mean_ticks_to_top1": rmt,
                "restricted_mean_ticks_to_top1_ci95": rmt_ci,
            }
        )
    return {
        "schema": V3_INTRUDER_EVAL_SCHEMA,
        "mode": "intruder",
        "code_commit": resolve_code_commit(),
        "seed": int(seed),
        "candidate": candidate.label,
        "candidate_checkpoint_sha256": candidate.source_checkpoint_sha256,
        "config": cfg,
        "headline": {k: rows[0][k] for k in _HEADLINE_KEYS},
        "roles": rows,
        "per_world": {
            "mass": mass.tolist(),
            "kills": kills.tolist(),
            "deaths": deaths.tolist(),
            "first_top1_tick": first_top1.tolist(),
        },
        "wall_seconds": round(wall, 3),
        "world_ticks_per_sec": round(e_cnt * total_ticks / max(1e-9, wall), 3),
    }


_HEADLINE_KEYS: tuple[str, ...] = (
    "mass_share",
    "mass_share_ci95",
    "mass_share_per_seat_index",
    "kill_death_ratio_smoothed",
    "kill_death_ratio_ci95",
    "deaths_per_1k_agent_steps",
    "deaths_per_1k_agent_steps_ci95",
    "alive_at_end_fraction",
    "top1_share_of_window_ticks",
    "top1_share_ci95",
    "worlds_reaching_top1",
    "restricted_mean_ticks_to_top1",
    "restricted_mean_ticks_to_top1_ci95",
)


INTRUDER_OPTION_KEYS: frozenset[str] = frozenset({"seat_counts", "top1_hold_ticks"})
DEFAULT_INTRUDER_NUM_ENVS: int = 64
DEFAULT_INTRUDER_BURNIN_TICKS: int = 3000
DEFAULT_INTRUDER_WINDOW_TICKS: int = 6000
DEFAULT_INTRUDER_LEARNER_SLOTS: int = 4


def parse_intruder_options(raw: str | Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate ``intruder`` mode options: ``seat_counts`` (list, required) and
    ``top1_hold_ticks`` (default 50)."""
    doc: dict[str, Any] = dict(json.loads(raw) if isinstance(raw, str) else (raw or {}))
    if "version" in doc and int(doc["version"]) != 1:
        # Opt-in v2 (seat-paired, three legs, resumable units); see ``intruder_v2``.
        from research.v3_ppo.intruder_v2 import parse_intruder_v2_options

        return parse_intruder_v2_options(doc)
    doc.pop("version", None)
    unknown = set(doc) - INTRUDER_OPTION_KEYS
    if unknown:
        raise ValueError(f"unknown intruder options: {sorted(unknown)}")
    counts = doc.get("seat_counts")
    if not isinstance(counts, Sequence) or isinstance(counts, (str, bytes)) or not counts:
        raise ValueError("intruder options need seat_counts: one int per reference, then scripted")
    hold = int(doc.get("top1_hold_ticks", 50))
    if hold < 1:
        raise ValueError(f"top1_hold_ticks must be >= 1, got {hold}")
    return {"seat_counts": [int(c) for c in counts], "top1_hold_ticks": hold}


def run_intruder_mode(
    candidates: Sequence[LoadedEvalPolicy],
    references: Sequence[LoadedEvalPolicy],
    scripted: Sequence[str],
    opts: Mapping[str, Any],
    *,
    num_envs: int,
    learner_slots: int,
    burnin_ticks: int,
    window_ticks: int,
    seed: int,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    should_stop: Callable[[], bool] | None = None,
    arena_radius: float | None = None,
) -> dict[str, Any]:
    """Evaluate every candidate against the same field; an ``arena_eval`` mode result."""
    if candidates:
        validate_compatible_policies([*candidates, *references], arena_radius=arena_radius)
    t0 = time.perf_counter()
    results = [
        evaluate_intruder(
            cand,
            references,
            list(scripted),
            list(opts["seat_counts"]),
            num_envs=int(num_envs),
            learner_slots=int(learner_slots),
            burnin_ticks=int(burnin_ticks),
            window_ticks=int(window_ticks),
            top1_hold_ticks=int(opts["top1_hold_ticks"]),
            seed=int(seed),
            bootstrap_samples=int(bootstrap_samples),
            should_stop=should_stop,
            arena_radius=arena_radius,
        )
        for cand in candidates
    ]
    out: dict[str, Any] = {
        "schema": V3_INTRUDER_EVAL_SCHEMA,
        "mode": "intruder",
        "code_commit": resolve_code_commit(),
        "seed": int(seed),
        "intruder_options": dict(opts),
        "results": results,
        "throughput": {"wall_seconds": round(time.perf_counter() - t0, 3)},
    }
    if arena_radius is not None:
        out["eval_world"] = eval_world_record(arena_radius, None)
        out["candidate_training_arena_radii"] = {
            c.label: float(c.ckpt_config.game_arena_radius) for c in candidates
        }
        out["reference_training_arena_radii"] = {
            r.label: float(r.ckpt_config.game_arena_radius) for r in references
        }
    return out


def format_intruder_markdown(result: Mapping[str, Any]) -> str:
    """Short Markdown summary of an ``intruder`` mode result (headline row per candidate,
    then every role of the first candidate's field)."""
    if result.get("intruder_version") == 2:
        from research.v3_ppo.intruder_v2 import format_intruder_v2_markdown

        return format_intruder_v2_markdown(result)
    res = list(result.get("results", []))
    lines = [
        "# Game V3.1 intruder evaluation (`intruder`)",
        "",
        f"- **Commit:** `{result.get('code_commit')}` | **Seed:** `{result.get('seed')}` | "
        f"**Options:** `{json.dumps(result.get('intruder_options', {}), sort_keys=True)}`",
    ]
    if res:
        c = res[0]["config"]
        lines.append(
            f"- **Worlds:** `{c['num_envs']}` x (`{c['burnin_ticks']}` + `{c['window_ticks']}`) "
            f"ticks, `{c['learner_slots']}` candidate seats of `{c['num_snakes']}`"
        )
    ew = result.get("eval_world")
    if isinstance(ew, Mapping) and ew.get("arena_radius") is not None:
        lines.append(f"- **Arena radius override:** `{float(ew['arena_radius']):g}`")
    head = (
        "| role | mass share [95%] | per-seat idx | K/D [95%] | deaths/1k | alive end | "
        "top-1 share | reach top-1 | mean t top-1 |"
    )
    lines += ["", head, "|---|---|---|---|---|---|---|---|---|"]

    def row(label: str, r: Mapping[str, Any]) -> str:
        return (
            f"| {label} | {100 * r['mass_share']:.2f}% [{100 * r['mass_share_ci95'][0]:.2f}, "
            f"{100 * r['mass_share_ci95'][1]:.2f}] | {r['mass_share_per_seat_index']} | "
            f"{r['kill_death_ratio_smoothed']:.2f} [{r['kill_death_ratio_ci95'][0]:.2f}, "
            f"{r['kill_death_ratio_ci95'][1]:.2f}] | {r['deaths_per_1k_agent_steps']} | "
            f"{r['alive_at_end_fraction']} | {r['top1_share_of_window_ticks']} | "
            f"{r['worlds_reaching_top1']} | {r['restricted_mean_ticks_to_top1']} |"
        )

    for r in res:
        lines.append(row(f"**{r['candidate']}**", r["roles"][0]))
    if res:
        lines += ["", f"Field as seen by `{res[0]['candidate']}`:", "", head]
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for r in res[0]["roles"][1:]:
            lines.append(row(str(r["opponent_key"]), r))
    lines.append("")
    return "\n".join(lines)


def _parse_labelled(items: Sequence[str]) -> list[tuple[str, str]]:
    out = []
    for it in items:
        label, sep, path = it.partition("=")
        if not sep:
            raise ValueError(f"expected label=path, got {it!r}")
        out.append((label, path))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: evaluate each candidate as an intruder against one fixed field; write JSON."""
    from research.v3_ppo.arena_eval_policies import load_eval_policy

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidate", action="append", required=True, help="label=path (repeatable)")
    ap.add_argument("--reference", action="append", default=[], help="label=path (repeatable)")
    ap.add_argument("--scripted", default="", help="comma list, e.g. cut_off,coiler")
    ap.add_argument("--seat-counts", required=True, help="comma list: references, then scripted")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--learner-slots", type=int, default=4)
    ap.add_argument("--burnin-ticks", type=int, default=3000)
    ap.add_argument("--window-ticks", type=int, default=6000)
    ap.add_argument("--top1-hold-ticks", type=int, default=50)
    ap.add_argument("--seed", type=int, default=DEFAULT_EVAL_SEED)
    ap.add_argument("--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    ap.add_argument("--arena-radius", type=float, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    path = Path(a.out)
    if path.exists():
        raise FileExistsError(f"{path} exists (create-only)")
    refs = [
        load_eval_policy(p, device=a.device, label=lb) for lb, p in _parse_labelled(a.reference)
    ]
    cands = [
        load_eval_policy(p, device=a.device, label=lb) for lb, p in _parse_labelled(a.candidate)
    ]
    if cands:
        validate_compatible_policies([*cands, *refs], arena_radius=a.arena_radius)
    scripted = [s for s in a.scripted.split(",") if s]
    counts = [int(c) for c in a.seat_counts.split(",") if c]
    results = []
    for cand in cands:
        lb = cand.label
        res = evaluate_intruder(
            cand,
            refs,
            scripted,
            counts,
            num_envs=a.num_envs,
            learner_slots=a.learner_slots,
            burnin_ticks=a.burnin_ticks,
            window_ticks=a.window_ticks,
            top1_hold_ticks=a.top1_hold_ticks,
            seed=a.seed,
            bootstrap_samples=a.bootstrap_samples,
            arena_radius=a.arena_radius,
        )
        results.append(res)
        print(json.dumps({"candidate": lb, **res["headline"]}), flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mode": "intruder", "results": results}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
