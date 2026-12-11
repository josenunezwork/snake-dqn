"""Rollout-search headroom probe for Game V3.1 (exploration lane, Fable plan 2026-12-10 item 1).

One policy (normally r3dqs) fills all ``N`` seats of every world. ``search_seats`` of them per world
(chosen by the anchor seat assignment, so spawn slots vary by world) additionally plan: every
``period`` ticks of the scoring window the simulator branches each world into ``K`` copies, one per
candidate, and plays ``horizon`` ticks in each copy with the policy modelling every snake
(greedy by default, so the copies share all randomness: the simulator RNG is keyed by world seed and
tick, so branch ``k`` differs from branch ``0`` only through the candidate action).

Candidate ``0`` is "follow the policy"; candidate ``k >= 1`` holds one fixed action for the first
``period`` ticks and then follows the policy. All search seats of a world take candidate ``k`` in
branch ``k`` together, so one set of ``K`` branches serves all of them (search seats are 4 of 24
in a radius-600 arena and rarely interact within 64 ticks). A seat's branch score is its length at
the end of the rollout, or 0 if it died in the rollout. The seat overrides the policy with the best
fixed action only when that action's score beats candidate 0 by more than ``margin``; otherwise it
keeps sampling the policy exactly like the plain seats, so search seats and plain seats differ only
where search overrode.

Statistics mirror ``arena_eval_h2h``: per-seat-normalized window mass per world, the
``_bootstrap_ratio_and_diff_ci`` share and its 95% world-bootstrap range, plus a one-sided 95% lower
bound. :func:`compare_to_control` pairs a search run with a no-search run on the same seeds.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from research.arena_ppo.runtime import configure_determinism, synchronize_device
from research.game_v3.config import NUM_ACTIONS, NUM_TURN_LEVELS
from research.game_v3.obs import ObservationBatch, allocate_obs_batch, build_obs
from research.game_v3.sim import _SAVED_STATE_FIELDS, GameV3Sim
from research.v3_ppo.anchor_eval import build_anchor_seat_assignment
from research.v3_ppo.arena_eval_common import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_EVAL_SEED,
    LoadedEvalPolicy,
    resolve_code_commit,
    validate_compatible_policies,
)
from research.v3_ppo.arena_eval_match import (
    _batched_policy_logits_and_probs,
    _make_action_generator,
    act_policy_chunked,
)
from research.v3_ppo.arena_eval_stats import _bootstrap_ratio_and_diff_ci
from research.v3_ppo.eval import derive_world_seeds, preserve_rng_state
from research.v3_ppo.trainer import StopRequestedError, seed_everything

V3_SEARCH_PROBE_SCHEMA: str = "v3-ppo-search-probe/v1"
CANDIDATE_SETS: dict[str, tuple[int, ...]] = {
    "all": tuple(range(NUM_ACTIONS)),
    "turns": tuple(range(NUM_TURN_LEVELS)),
}
_SEARCH_WORLD_SEED_STREAM: int = 701  # same world stream as head-to-head
_SEARCH_GEN_SALT: int = 0x5EA2_C401


@dataclass(frozen=True)
class SearchConfig:
    """Planner settings for the search seats."""

    horizon: int = 64
    period: int = 8
    candidates: str = "all"
    margin: float = 0.0
    rollout_greedy: bool = True
    plan_world_chunk: int = 0  # 0 = branch all worlds at once
    rollout_samples: int = 1  # sampled rollouts per candidate (T=1 only); score = their mean
    death_veto: bool = False  # a candidate with any dying sample may not override the policy

    def validate(self) -> None:
        """Raise ``ValueError`` on an unusable configuration."""
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if not (1 <= self.period <= self.horizon):
            raise ValueError(f"period must be in 1..horizon, got {self.period}")
        if self.candidates not in CANDIDATE_SETS:
            raise ValueError(f"candidates must be one of {sorted(CANDIDATE_SETS)}")
        if self.margin < 0.0:
            raise ValueError(f"margin must be >= 0, got {self.margin}")
        if self.plan_world_chunk < 0:
            raise ValueError(f"plan_world_chunk must be >= 0, got {self.plan_world_chunk}")
        if self.rollout_samples < 1:
            raise ValueError(f"rollout_samples must be >= 1, got {self.rollout_samples}")
        if self.rollout_greedy and self.rollout_samples != 1:
            raise ValueError("rollout_samples > 1 needs rollout_greedy=False (sampled rollouts)")

    @property
    def candidate_actions(self) -> tuple[int, ...]:
        """Fixed actions tried as candidates ``1..K-1`` (candidate 0 is the policy)."""
        return CANDIDATE_SETS[self.candidates]

    @property
    def num_branches(self) -> int:
        """Branches per world, including the follow-the-policy branch."""
        return 1 + len(self.candidate_actions)


def copy_worlds(src: GameV3Sim, dst: GameV3Sim, src_world_idx: torch.Tensor) -> None:
    """Overwrite every world of ``dst`` with world ``src_world_idx[i]`` of ``src``.

    Copies every saved state field plus the global tick counters, so ``dst`` world ``i`` then steps
    bit-identically to ``src`` world ``src_world_idx[i]`` under the same actions.
    """
    if src.cfg != dst.cfg:
        raise ValueError("copy_worlds needs identical GameV3Config")
    idx = src_world_idx.to(device=src.device, dtype=torch.int64)
    if idx.shape != (dst.E,):
        raise ValueError(f"src_world_idx must have shape ({dst.E},), got {tuple(idx.shape)}")
    for field in _SAVED_STATE_FIELDS:
        if field.sharded_4x:
            _copy_occ_4x(src, dst, idx)
        else:
            getattr(dst, field.name).copy_(getattr(src, field.name).index_select(0, idx))
    dst.tick = src.tick
    dst._subtick_offset = src._subtick_offset
    dst._clean_step_streak = src._clean_step_streak


def _copy_occ_4x(src: GameV3Sim, dst: GameV3Sim, idx: torch.Tensor) -> None:
    """Gather the sharded 4x occupancy rows ``idx`` of ``src`` into ``dst``'s shards."""
    s_bs = src.env_block_size
    d_bs = dst.env_block_size
    for d_b, d_blk in enumerate(dst._occ_4x_blocks):
        d0 = d_b * d_bs
        sub = idx[d0 : d0 + int(d_blk.shape[0])]
        if len(src._occ_4x_blocks) == 1:
            d_blk.copy_(src._occ_4x_blocks[0].index_select(0, sub))
            continue
        for s_b, s_blk in enumerate(src._occ_4x_blocks):
            s0 = s_b * s_bs
            in_blk = (sub >= s0) & (sub < s0 + int(s_blk.shape[0]))
            rows = torch.nonzero(in_blk, as_tuple=False).squeeze(1)
            if int(rows.numel()) == 0:
                continue
            d_blk.index_copy_(0, rows, s_blk.index_select(0, sub[rows] - s0))


def _policy_actions(
    policy: LoadedEvalPolicy,
    sim: GameV3Sim,
    obs: ObservationBatch,
    *,
    greedy: bool,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """All-seat actions ``(E, N)`` from one policy."""
    build_obs(sim, out=obs)
    acts = act_policy_chunked(
        policy,
        obs.raster_s1.flatten(0, 1),
        obs.raster_s4.flatten(0, 1),
        obs.raster_s16.flatten(0, 1),
        obs.scalars.flatten(0, 1),
        obs.action_mask.flatten(0, 1),
        greedy=greedy,
        generator=generator,
    )
    return acts.view(sim.E, sim.N)


def _crn_sampled_actions(
    policy: LoadedEvalPolicy,
    sim: GameV3Sim,
    obs: ObservationBatch,
    uniforms: torch.Tensor,
) -> torch.Tensor:
    """All-seat T=1 actions ``(E, N)`` by inverse-CDF sampling with the given ``(E, N)`` uniforms.

    Rows that share a uniform and a policy distribution draw the same action, so branches that
    share uniforms differ only where their observations (hence distributions) differ.
    """
    build_obs(sim, out=obs)
    _, probs = _batched_policy_logits_and_probs(
        policy,
        obs.raster_s1.flatten(0, 1),
        obs.raster_s4.flatten(0, 1),
        obs.raster_s16.flatten(0, 1),
        obs.scalars.flatten(0, 1),
        obs.action_mask.flatten(0, 1),
        greedy=False,
    )
    assert probs is not None
    cdf = probs.cumsum(dim=-1)
    u = uniforms.reshape(-1, 1).to(cdf.dtype) * cdf[:, -1:]
    acts = (cdf <= u).sum(dim=-1).clamp_max(probs.shape[-1] - 1)
    return acts.view(sim.E, sim.N)


class RolloutPlanner:
    """Branch-and-rollout planner; owns the branch simulator and its observation buffer.

    Branch worlds are laid out ``(world, candidate, sample)``. Greedy rollouts use one sample.
    Sampled rollouts (``rollout_greedy=False``) draw every snake's action at T=1 from the policy
    with common random numbers: sample ``j`` of every candidate of a world uses the same uniforms
    each tick, so candidates differ only through the candidate action and its consequences. The
    simulator's own randomness is keyed by world seed and tick, so it is shared by all branches.
    """

    def __init__(
        self,
        policy: LoadedEvalPolicy,
        src: GameV3Sim,
        search_mask: torch.Tensor,
        cfg: SearchConfig,
        *,
        seed: int,
    ) -> None:
        cfg.validate()
        self.policy = policy
        self.cfg = cfg
        self.k = cfg.num_branches
        self.s = cfg.rollout_samples
        self.chunk = cfg.plan_world_chunk if cfg.plan_world_chunk > 0 else src.E
        self.chunk = min(self.chunk, src.E)
        dev = src.device
        n_branch = self.chunk * self.k * self.s
        self.branch = GameV3Sim(src.cfg, num_envs=n_branch, device=dev, seeds=[0] * n_branch)
        self.obs = allocate_obs_batch(self.branch, obs_config=policy.obs_layout.obs_config)
        self.search_mask = search_mask
        cand = torch.full((self.k,), -1, dtype=torch.long, device=dev)
        cand[1:] = torch.as_tensor(cfg.candidate_actions, dtype=torch.long, device=dev)
        self.cand_action = cand  # (K,), -1 = follow the policy
        self.gen = (
            None
            if cfg.rollout_greedy
            else _make_action_generator(dev, int(seed) ^ _SEARCH_GEN_SALT)
        )
        self.rollout_world_ticks = 0
        self.seconds = 0.0

    @torch.no_grad()
    def plan(self, sim: GameV3Sim) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(choice, gain)``, both ``(E, N)``.

        ``choice`` is the fixed action each search seat should hold for the next ``period`` ticks,
        or -1 to follow the policy; ``gain`` is the predicted score gain over the policy (0 where
        no override).
        """
        t0 = time.perf_counter()
        e_cnt, n_cnt = sim.E, sim.N
        choice = torch.full((e_cnt, n_cnt), -1, dtype=torch.long, device=sim.device)
        gain = torch.zeros((e_cnt, n_cnt), dtype=torch.float32, device=sim.device)
        for e0 in range(0, e_cnt, self.chunk):
            e1 = min(e_cnt, e0 + self.chunk)
            c_e, c_g = self._plan_chunk(sim, e0, e1)
            choice[e0:e1] = c_e
            gain[e0:e1] = c_g
        synchronize_device(sim.device)
        self.seconds += time.perf_counter() - t0
        return choice, gain

    def _plan_chunk(self, sim: GameV3Sim, e0: int, e1: int) -> tuple[torch.Tensor, torch.Tensor]:
        k, ns, n_cnt, cfg = self.k, self.s, sim.N, self.cfg
        ks = k * ns
        m = e1 - e0
        b = self.branch
        dev = sim.device
        src_idx = torch.arange(e0, e1, dtype=torch.int64, device=dev).repeat_interleave(ks)
        if m < self.chunk:  # pad the last chunk by repeating its last world
            pad = torch.full(((self.chunk - m) * ks,), e1 - 1, dtype=torch.int64, device=dev)
            src_idx = torch.cat([src_idx, pad])
        copy_worlds(sim, b, src_idx)

        planning = (sim.alive & ~sim.truncated_pending & self.search_mask)[e0:e1]  # (m, N)
        seat_rows = planning.repeat_interleave(ks, dim=0)  # (m*K*S, N)
        if m < self.chunk:
            seat_rows = torch.cat(
                [
                    seat_rows,
                    torch.zeros(((self.chunk - m) * ks, n_cnt), dtype=torch.bool, device=dev),
                ]
            )
        cand_rows = (
            self.cand_action.repeat_interleave(ns).repeat(self.chunk)[:, None].expand(-1, n_cnt)
        )
        override = torch.where(seat_rows & (cand_rows >= 0), cand_rows, -1)  # (chunk*K*S, N)

        died_any = torch.zeros_like(seat_rows)
        for h in range(cfg.horizon):
            if cfg.rollout_greedy:
                acts = _policy_actions(self.policy, b, self.obs, greedy=True, generator=None)
            else:
                u = torch.rand((self.chunk, 1, ns, n_cnt), device=dev, generator=self.gen)
                u = u.expand(-1, k, -1, -1).reshape(b.E, n_cnt)
                acts = _crn_sampled_actions(self.policy, b, self.obs, u)
            if h < cfg.period:
                acts = torch.where(override >= 0, override, acts)
            info = b.step(acts)
            died_any |= info.died
        self.rollout_world_ticks += cfg.horizon * b.E

        per = torch.where(died_any, 0, b.length).to(torch.float32)[: m * ks].view(m, k, ns, n_cnt)
        score = per.mean(dim=2)  # (m, K, N)
        base = score[:, 0, :]
        cand = score[:, 1:, :]
        if cfg.death_veto:
            dead = died_any[: m * ks].view(m, k, ns, n_cnt).any(dim=2)[:, 1:, :]
            cand = torch.where(dead, torch.full_like(cand, -1.0), cand)
        best_val, best_k = cand.max(dim=1)  # first max wins ties
        take = planning & (best_val > base + float(cfg.margin))
        choice = torch.where(take, self.cand_action[1:][best_k], -1)
        gain = torch.where(take, best_val - base, torch.zeros_like(base))
        return choice, gain


@torch.no_grad()
def evaluate_search_probe(
    policy: LoadedEvalPolicy,
    *,
    num_envs: int = 32,
    search_seats: int = 4,
    burnin_ticks: int = 3000,
    window_ticks: int = 2000,
    search: bool = True,
    search_cfg: SearchConfig | None = None,
    seed: int = DEFAULT_EVAL_SEED,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    deterministic: bool = True,
    progress_every_sec: float = 60.0,
    search_start_tick: int | None = None,
    world_slice: tuple[int, int] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Play ``policy`` in every seat; ``search_seats`` seats per world plan during the window.

    With ``search=False`` the same worlds, seats and generator are played without planning: that
    is the paired control (identical to the search run up to the first override).

    ``search_start_tick`` (default: ``burnin_ticks``) is the first tick search seats plan, so
    search can also play the burn-in as the gate's candidates do. ``world_slice=(a, b)`` plays only
    worlds ``a..b-1`` of the ``num_envs``-world design (same world seeds and seats), so a large run
    can be split into independent resumable units; per-world rows are then that slice's.
    """
    s_cfg = search_cfg if search_cfg is not None else SearchConfig()
    s_cfg.validate()
    game_cfg = validate_compatible_policies([policy])
    dev = next(policy.model.parameters()).device
    policy.model.eval()
    e_total = int(num_envs)
    w0, w1 = world_slice if world_slice is not None else (0, e_total)
    if not (0 <= w0 < w1 <= e_total):
        raise ValueError(f"world_slice must satisfy 0 <= a < b <= {e_total}, got {world_slice}")
    e_cnt = w1 - w0
    start = int(burnin_ticks) if search_start_tick is None else int(search_start_tick)
    if start < 0:
        raise ValueError(f"search_start_tick must be >= 0, got {start}")
    burnin, window = int(burnin_ticks), int(window_ticks)
    t_wall0 = time.perf_counter()

    with preserve_rng_state():
        if dev.type == "cpu" and deterministic:
            configure_determinism(True)
        seed_everything(int(seed))
        world_seeds = derive_world_seeds(int(seed), e_total, stream_id=_SEARCH_WORLD_SEED_STREAM)[
            w0:w1
        ]
        sim = GameV3Sim(game_cfg, num_envs=e_cnt, device=dev, seeds=world_seeds)
        n_cnt = sim.N
        role = build_anchor_seat_assignment(
            e_total, n_cnt, int(search_seats), 1, seed=int(seed), device=dev
        )[w0:w1]
        search_mask = role == 0  # role 0 = search seats, role 1 = plain seats
        obs = allocate_obs_batch(sim, obs_config=policy.obs_layout.obs_config)
        gen = _make_action_generator(dev, int(seed) ^ 0x9E37_79B9)
        planner = (
            RolloutPlanner(policy, sim, search_mask, s_cfg, seed=int(seed)) if search else None
        )

        mass = torch.zeros((e_cnt, 2), dtype=torch.int64, device=dev)
        steps = torch.zeros_like(mass)
        deaths = torch.zeros_like(mass)
        kills = torch.zeros_like(mass)
        kills_on_other = torch.zeros_like(mass)  # kills of the other group's seats
        override_ticks = torch.zeros((e_cnt,), dtype=torch.int64, device=dev)
        decisions = torch.zeros((e_cnt,), dtype=torch.int64, device=dev)
        overrides = torch.zeros((e_cnt,), dtype=torch.int64, device=dev)
        gain_sum = torch.zeros((e_cnt,), dtype=torch.float64, device=dev)
        hold = torch.full((e_cnt, n_cnt), -1, dtype=torch.long, device=dev)
        hold_left = 0
        last_progress = time.perf_counter()

        for tick in range(burnin + window):
            in_window = tick >= burnin
            plan_now = planner is not None and tick >= start and (tick - start) % s_cfg.period == 0
            if should_stop is not None and (plan_now or tick % 16 == 0) and should_stop():
                raise StopRequestedError(f"Stop requested during search probe at tick {tick}")
            if plan_now:
                assert planner is not None
                hold, g = planner.plan(sim)
                hold_left = s_cfg.period
                planned = sim.alive & ~sim.truncated_pending & search_mask
                decisions += planned.sum(dim=1)
                overrides += (hold >= 0).sum(dim=1)
                gain_sum += g.to(torch.float64).sum(dim=1)
            acts = _policy_actions(policy, sim, obs, greedy=False, generator=gen)
            if hold_left > 0:
                acts = torch.where(hold >= 0, hold, acts)
                if in_window:
                    override_ticks += (hold >= 0).sum(dim=1)
                hold_left -= 1
            acted = sim.alive & ~sim.truncated_pending
            pre_len = sim.length.to(torch.int64)
            info = sim.step(acts)
            hold = torch.where(info.died, -1, hold)  # a dead seat's hold ends with its life
            if in_window:
                mass.scatter_add_(1, role, torch.where(acted, pre_len, 0))
                steps.scatter_add_(1, role, acted.to(torch.int64))
                died = acted & info.died
                deaths.scatter_add_(1, role, died.to(torch.int64))
                ks = info.killer_id
                killer_role = role.gather(1, ks.clamp(0, n_cnt - 1).to(torch.int64))
                credited = died & (ks >= 0)
                kills.scatter_add_(1, killer_role, credited.to(torch.int64))
                kills_on_other.scatter_add_(
                    1, killer_role, (credited & (killer_role != role)).to(torch.int64)
                )
            now = time.perf_counter()
            if now - last_progress >= progress_every_sec:
                print(
                    json.dumps(
                        {
                            "search_probe_progress": tick,
                            "total": burnin + window,
                            "elapsed_sec": round(now - t_wall0, 1),
                        }
                    ),
                    flush=True,
                )
                last_progress = now
        synchronize_device(dev)
        wall = time.perf_counter() - t_wall0

    seats = torch.stack([(role == r).sum(dim=1) for r in range(2)], dim=1)
    raw = {
        "seats": seats,
        "mass": mass,
        "steps": steps,
        "deaths": deaths,
        "kills": kills,
        "kills_on_other": kills_on_other,
        "override_ticks": override_ticks,
        "decisions": decisions,
        "overrides": overrides,
        "gain_sum": gain_sum,
    }
    meta = {
        "policy": policy.label,
        "checkpoint_sha256": policy.source_checkpoint_sha256,
        "num_envs": e_total,
        "world_slice": [w0, w1],
        "num_snakes": n_cnt,
        "arena_radius": float(game_cfg.arena_radius),
        "search_seats_per_world": int(search_seats),
        "burnin_ticks": burnin,
        "window_ticks": window,
        "search": bool(search),
        "search_start_tick": start,
        "search_cfg": asdict(s_cfg),
        "num_branches": s_cfg.num_branches,
        "plain_seat_temperature": 1.0,
        "bootstrap_samples": int(bootstrap_samples),
        "device": str(dev),
        "world_seed_stream": _SEARCH_WORLD_SEED_STREAM,
    }
    cost = {
        "wall_seconds": wall,
        "planning_seconds": planner.seconds if planner is not None else 0.0,
        "main_world_ticks": e_cnt * (burnin + window),
        "rollout_world_ticks": planner.rollout_world_ticks if planner is not None else 0,
    }
    return summarize_probe(
        meta, {k: v.cpu().numpy().tolist() for k, v in raw.items()}, cost, seed=int(seed)
    )


def one_sided_lower_95(
    num_a: np.ndarray, num_b: np.ndarray, *, n_bootstrap: int, seed: int
) -> float:
    """5th percentile of the world-bootstrap share ``A/(A+B)`` (same resampling as the gate)."""
    e_cnt = int(num_a.shape[0])
    tot = float(num_a.sum() + num_b.sum())
    if e_cnt <= 1 or n_bootstrap <= 0:
        return round(float(num_a.sum()) / tot if tot > 0 else 0.5, 6)
    rng = np.random.Generator(np.random.PCG64(int(seed) & 0xFFFF_FFFF_FFFF_FFFF))
    idx = rng.integers(0, e_cnt, size=(int(n_bootstrap), e_cnt))
    bs_a = num_a[idx].sum(axis=1)
    bs_d = bs_a + num_b[idx].sum(axis=1)
    share = np.where(bs_d > 0, bs_a / np.maximum(bs_d, 1e-12), 0.5)
    return round(float(np.percentile(share, 5.0)), 6)


def _group_row(label: str, g: int, **arrs: np.ndarray) -> dict[str, Any]:
    st = int(arrs["steps"][:, g].sum())
    d = int(arrs["deaths"][:, g].sum())
    k = int(arrs["kills"][:, g].sum())
    seats = int(arrs["seats"][:, g].sum())
    return {
        "group": label,
        "seats_total": seats,
        "acted_steps": st,
        "time_averaged_length": round(float(arrs["mass"][:, g].sum()) / max(1, st), 4),
        "deaths": d,
        "deaths_per_seat": round(d / max(1, seats), 4),
        "deaths_per_1k_agent_steps": round(d / max(1, st) * 1000.0, 4),
        "kills": k,
        "kills_per_seat": round(k / max(1, seats), 4),
        "kills_per_1k_agent_steps": round(k / max(1, st) * 1000.0, 4),
        "kills_of_other_group": int(arrs["kills_on_other"][:, g].sum()),
    }


def summarize_probe(
    meta: dict[str, Any], raw: dict[str, list[Any]], cost: dict[str, float], *, seed: int
) -> dict[str, Any]:
    """Build the result JSON from per-world raw rows (also used to merge world-slice units)."""
    arrs = {k: np.asarray(v) for k, v in raw.items()}
    seats = arrs["seats"].astype(np.float64)
    norm = arrs["mass"].astype(np.float64) / np.maximum(1.0, seats)
    bs = int(meta["bootstrap_samples"])
    ci = _bootstrap_ratio_and_diff_ci(
        norm[:, 0], norm[:, 1], n_bootstrap=bs, seed=seed ^ 0x517C_C1B7
    )
    lo1 = one_sided_lower_95(norm[:, 0], norm[:, 1], n_bootstrap=bs, seed=seed ^ 0x517C_C1B7)
    dec = int(arrs["decisions"].sum())
    n_over = int(arrs["overrides"].sum())
    plan_sec = float(cost["planning_seconds"])
    rollout_wt = int(cost["rollout_world_ticks"])
    main_wt = int(cost["main_world_ticks"])
    wall = float(cost["wall_seconds"])
    return {
        "schema": V3_SEARCH_PROBE_SCHEMA,
        "mode": "search-probe" if meta["search"] else "search-probe-control",
        "code_commit": resolve_code_commit(),
        "seed": int(seed),
        "config": meta,
        "headline": {
            "num_worlds": int(norm.shape[0]),
            "search_seat_mass_share": ci["share_a"],
            "search_seat_mass_share_ci95": [ci["share_a_ci95_low"], ci["share_a_ci95_high"]],
            "search_seat_mass_share_one_sided_lo95": lo1,
            "norm_mass_diff_per_world": ci["diff_a_minus_b_per_world"],
            "norm_mass_diff_per_world_ci95": [
                ci["diff_per_world_ci95_low"],
                ci["diff_per_world_ci95_high"],
            ],
            "world_wins_search": float(
                np.sum(norm[:, 0] > norm[:, 1]) + 0.5 * np.sum(norm[:, 0] == norm[:, 1])
            ),
        },
        "groups": [_group_row("search", 0, **arrs), _group_row("plain", 1, **arrs)],
        "planner": {
            "decisions": dec,
            "overrides": n_over,
            "override_rate": round(n_over / max(1, dec), 6),
            "override_seat_ticks": int(arrs["override_ticks"].sum()),
            "mean_predicted_gain_per_override": round(
                float(arrs["gain_sum"].sum()) / max(1, n_over), 4
            ),
        },
        "cost": {
            "wall_seconds": round(wall, 3),
            "planning_seconds": round(plan_sec, 3),
            "main_world_ticks": main_wt,
            "rollout_world_ticks": rollout_wt,
            "ms_per_rollout_world_tick": round(plan_sec / max(1, rollout_wt) * 1000.0, 4),
            "ms_per_main_world_tick": round((wall - plan_sec) / max(1, main_wt) * 1000.0, 4),
        },
        "per_world": {
            "norm_mass_search": [round(float(x), 4) for x in norm[:, 0]],
            "norm_mass_plain": [round(float(x), 4) for x in norm[:, 1]],
        },
        "raw": {k: list(v) for k, v in raw.items()},
        "cost_raw": dict(cost),
    }


def merge_units(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Merge world-slice units of one design (same seed and config) into one result."""
    if not units:
        raise ValueError("no units to merge")
    units = sorted(units, key=lambda u: u["config"]["world_slice"][0])
    base = {k: v for k, v in units[0]["config"].items() if k != "world_slice"}
    edge = 0
    for u in units:
        cfg = {k: v for k, v in u["config"].items() if k != "world_slice"}
        if cfg != base or u["seed"] != units[0]["seed"]:
            raise ValueError("units differ in config or seed")
        w0, w1 = u["config"]["world_slice"]
        if w0 != edge:
            raise ValueError(f"units do not tile the worlds: gap or overlap at {edge}")
        edge = w1
    meta = dict(units[0]["config"], world_slice=[0, edge])
    raw = {k: [row for u in units for row in u["raw"][k]] for k in units[0]["raw"]}
    cost = {k: sum(u["cost_raw"][k] for u in units) for k in units[0]["cost_raw"]}
    return summarize_probe(meta, raw, cost, seed=int(units[0]["seed"]))


def compare_to_control(
    result: dict[str, Any], control: dict[str, Any], *, n_bootstrap: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """Paired world-bootstrap of (search share - control share) on identical world seeds."""
    for key in (
        "num_envs",
        "world_slice",
        "burnin_ticks",
        "window_ticks",
        "search_seats_per_world",
    ):
        if result["config"][key] != control["config"][key]:
            raise ValueError(f"search and control differ in {key}")
    if result["seed"] != control["seed"]:
        raise ValueError("search and control need the same seed")

    def shares(r: dict[str, Any]) -> np.ndarray:
        a = np.asarray(r["per_world"]["norm_mass_search"], dtype=np.float64)
        b = np.asarray(r["per_world"]["norm_mass_plain"], dtype=np.float64)
        return np.where(a + b > 0, a / np.maximum(a + b, 1e-12), 0.5)

    d = shares(result) - shares(control)
    rng = np.random.Generator(np.random.PCG64(int(seed) & 0xFFFF_FFFF_FFFF_FFFF))
    idx = rng.integers(0, d.shape[0], size=(int(n_bootstrap), d.shape[0]))
    bs = d[idx].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {
        "paired_share_diff_mean": round(float(d.mean()), 6),
        "paired_share_diff_ci95": [round(float(lo), 6), round(float(hi), 6)],
        "paired_share_diff_one_sided_lo95": round(float(np.percentile(bs, 5.0)), 6),
        "worlds_search_better": int(np.sum(d > 0)),
        "num_worlds": int(d.shape[0]),
        "search_share": result["headline"]["search_seat_mass_share"],
        "control_share": control["headline"]["search_seat_mass_share"],
    }


SEARCH_OPTION_KEYS: frozenset[str] = frozenset(
    {
        "horizon",
        "period",
        "candidates",
        "margin",
        "rollout_greedy",
        "plan_world_chunk",
        "search_start_tick",
        "world_slice",
        "with_control",
        "search_seats",
        "rollout_samples",
        "death_veto",
    }
)
DEFAULT_SEARCH_NUM_ENVS: int = 32
DEFAULT_SEARCH_BURNIN_TICKS: int = 3000
DEFAULT_SEARCH_WINDOW_TICKS: int = 2000


def parse_search_options(raw: str | Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate the ``search-probe`` mode options (JSON text or mapping) and fill defaults.

    Keys: ``horizon``, ``period``, ``candidates``, ``margin``, ``rollout_greedy``,
    ``plan_world_chunk`` (see :class:`SearchConfig`), ``search_start_tick`` (``None`` = burn-in
    end), ``world_slice`` (``[a, b]`` or ``None``), ``with_control`` (default ``True``) and
    ``search_seats`` (default 4).
    """
    doc: dict[str, Any] = dict(json.loads(raw) if isinstance(raw, str) else (raw or {}))
    unknown = set(doc) - SEARCH_OPTION_KEYS
    if unknown:
        raise ValueError(f"unknown search-probe options: {sorted(unknown)}")
    base = SearchConfig()
    cfg = SearchConfig(
        horizon=int(doc.get("horizon", base.horizon)),
        period=int(doc.get("period", base.period)),
        candidates=str(doc.get("candidates", base.candidates)),
        margin=float(doc.get("margin", base.margin)),
        rollout_greedy=bool(doc.get("rollout_greedy", base.rollout_greedy)),
        plan_world_chunk=int(doc.get("plan_world_chunk", base.plan_world_chunk)),
        rollout_samples=int(doc.get("rollout_samples", base.rollout_samples)),
        death_veto=bool(doc.get("death_veto", base.death_veto)),
    )
    cfg.validate()
    ws = doc.get("world_slice")
    if ws is not None:
        if not (isinstance(ws, Sequence) and len(ws) == 2):
            raise ValueError(f"world_slice must be [a, b], got {ws!r}")
        ws = [int(ws[0]), int(ws[1])]
        if not (0 <= ws[0] < ws[1]):
            raise ValueError(f"world_slice must satisfy 0 <= a < b, got {ws}")
    start = doc.get("search_start_tick")
    if start is not None and int(start) < 0:
        raise ValueError(f"search_start_tick must be >= 0, got {start}")
    seats = int(doc.get("search_seats", 4))
    if seats < 1:
        raise ValueError(f"search_seats must be >= 1, got {seats}")
    return {
        **asdict(cfg),
        "search_start_tick": None if start is None else int(start),
        "world_slice": ws,
        "with_control": bool(doc.get("with_control", True)),
        "search_seats": seats,
    }


def search_config_from_options(opts: Mapping[str, Any]) -> SearchConfig:
    """The :class:`SearchConfig` part of parsed search-probe options."""
    return SearchConfig(
        horizon=int(opts["horizon"]),
        period=int(opts["period"]),
        candidates=str(opts["candidates"]),
        margin=float(opts["margin"]),
        rollout_greedy=bool(opts["rollout_greedy"]),
        plan_world_chunk=int(opts["plan_world_chunk"]),
        rollout_samples=int(opts.get("rollout_samples", 1)),
        death_veto=bool(opts.get("death_veto", False)),
    )


def slice_worlds(opts: Mapping[str, Any], num_envs: int) -> int:
    """Worlds actually played (the slice size, or ``num_envs``)."""
    ws = opts.get("world_slice")
    if ws is None:
        return int(num_envs)
    if int(ws[1]) > int(num_envs):
        raise ValueError(f"world_slice {ws} exceeds num_envs={num_envs}")
    return int(ws[1]) - int(ws[0])


def estimate_search_world_ticks(
    opts: Mapping[str, Any], *, num_envs: int, burnin_ticks: int, window_ticks: int
) -> dict[str, int]:
    """Main-game and rollout world-ticks one run of these options plays (for sizing)."""
    e_cnt = slice_worlds(opts, num_envs)
    total = int(burnin_ticks) + int(window_ticks)
    start = (
        int(burnin_ticks)
        if opts.get("search_start_tick") is None
        else int(opts["search_start_tick"])
    )
    period = int(opts["period"])
    plans = 0 if start >= total else (total - start + period - 1) // period
    k = 1 + len(CANDIDATE_SETS[str(opts["candidates"])])
    ns = int(opts.get("rollout_samples", 1))
    chunk = int(opts["plan_world_chunk"]) or e_cnt
    chunk = min(chunk, e_cnt)
    branch_worlds = ((e_cnt + chunk - 1) // chunk) * chunk * k * ns
    main = e_cnt * total * (2 if opts.get("with_control", True) else 1)
    return {
        "worlds": e_cnt,
        "plans": plans,
        "branches": k,
        "branch_worlds_per_plan": branch_worlds,
        "branch_sim_worlds": chunk * k * ns,
        "main_world_ticks": main,
        "rollout_world_ticks": plans * int(opts["horizon"]) * branch_worlds,
    }


def run_search_probe_mode(
    policy: LoadedEvalPolicy,
    opts: Mapping[str, Any],
    *,
    num_envs: int,
    burnin_ticks: int,
    window_ticks: int,
    seed: int,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run the search probe (and its paired control) as an ``arena_eval`` mode result."""
    t0 = time.perf_counter()
    ws = opts.get("world_slice")
    common: dict[str, Any] = {
        "num_envs": int(num_envs),
        "search_seats": int(opts.get("search_seats", 4)),
        "burnin_ticks": int(burnin_ticks),
        "window_ticks": int(window_ticks),
        "search_cfg": search_config_from_options(opts),
        "seed": int(seed),
        "bootstrap_samples": int(bootstrap_samples),
        "search_start_tick": opts.get("search_start_tick"),
        "world_slice": None if ws is None else (int(ws[0]), int(ws[1])),
        "should_stop": should_stop,
    }
    out: dict[str, Any] = {
        "schema": V3_SEARCH_PROBE_SCHEMA,
        "mode": "search-probe",
        "code_commit": resolve_code_commit(),
        "seed": int(seed),
        "search_options": dict(opts),
        "search": evaluate_search_probe(policy, search=True, **common),
    }
    if opts.get("with_control", True):
        out["control"] = evaluate_search_probe(policy, search=False, **common)
        out["paired"] = compare_to_control(out["search"], out["control"], seed=int(seed))
    wall = time.perf_counter() - t0
    out["throughput"] = {"wall_seconds": round(wall, 3)}
    return out


def format_search_probe_markdown(result: Mapping[str, Any]) -> str:
    """Short Markdown summary of a ``search-probe`` mode result."""
    s = result["search"]
    cfg = s["config"]
    lines = [
        "# Game V3.1 rollout-search probe (`search-probe`)",
        "",
        f"- **Commit:** `{result.get('code_commit')}` | **Seed:** `{result.get('seed')}` | "
        f"**Policy:** `{cfg['policy']}` | **Worlds:** `{cfg['world_slice']}` of "
        f"`{cfg['num_envs']}` | **Ticks:** `{cfg['burnin_ticks']}` + `{cfg['window_ticks']}` | "
        f"**Search from tick:** `{cfg['search_start_tick']}`",
        f"- **Search:** `{json.dumps(cfg['search_cfg'], sort_keys=True)}`",
        "",
        "| run | search-seat share | 95% CI | one-sided lo95 | overrides | wall s |",
        "|---|---|---|---|---|---|",
    ]
    for key in ("search", "control"):
        if key not in result:
            continue
        r = result[key]
        h = r["headline"]
        lines.append(
            f"| {key} | {100 * h['search_seat_mass_share']:.2f}% | "
            f"[{100 * h['search_seat_mass_share_ci95'][0]:.2f}, "
            f"{100 * h['search_seat_mass_share_ci95'][1]:.2f}] | "
            f"{100 * h['search_seat_mass_share_one_sided_lo95']:.2f}% | "
            f"{r['planner']['overrides']}/{r['planner']['decisions']} | "
            f"{r['cost']['wall_seconds']} |"
        )
    if "paired" in result:
        p = result["paired"]
        lines += [
            "",
            f"- **Paired search - control:** {100 * p['paired_share_diff_mean']:+.2f} pp "
            f"[{100 * p['paired_share_diff_ci95'][0]:+.2f}, "
            f"{100 * p['paired_share_diff_ci95'][1]:+.2f}], one-sided lo95 "
            f"{100 * p['paired_share_diff_one_sided_lo95']:+.2f} pp, "
            f"{p['worlds_search_better']}/{p['num_worlds']} worlds better",
        ]
    lines += ["", "| group | len | deaths/1k | kills/1k |", "|---|---|---|---|"]
    for g in s["groups"]:
        lines.append(
            f"| {g['group']} | {g['time_averaged_length']} | {g['deaths_per_1k_agent_steps']} | "
            f"{g['kills_per_1k_agent_steps']} |"
        )
    c = s["cost"]
    lines += [
        "",
        f"- **Cost:** {c['rollout_world_ticks']} rollout world-ticks at "
        f"{c['ms_per_rollout_world_tick']} ms; main {c['ms_per_main_world_tick']} ms/world-tick",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: run a search probe unit (and optionally its paired control), or merge units."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--world-slice", default="", help="a:b = play only worlds a..b-1")
    ap.add_argument("--search-seats", type=int, default=4)
    ap.add_argument("--burnin-ticks", type=int, default=3000)
    ap.add_argument("--window-ticks", type=int, default=2000)
    ap.add_argument("--search-start-tick", type=int, default=None, help="default: burn-in end")
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--period", type=int, default=8)
    ap.add_argument("--candidates", choices=sorted(CANDIDATE_SETS), default="all")
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--rollout-sampled", action="store_true", help="T=1 rollouts, not greedy")
    ap.add_argument("--plan-world-chunk", type=int, default=0)
    ap.add_argument("--rollout-samples", type=int, default=1, help="sampled rollouts/candidate")
    ap.add_argument("--death-veto", action="store_true", help="no override if any sample dies")
    ap.add_argument("--seed", type=int, default=DEFAULT_EVAL_SEED)
    ap.add_argument("--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    ap.add_argument("--with-control", action="store_true", help="also run the no-search control")
    ap.add_argument("--merge", nargs="+", default=None, help="unit JSONs to merge (no play)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    path = Path(a.out)
    if path.exists():
        raise FileExistsError(f"{path} exists (create-only)")

    out: dict[str, Any]
    if a.merge:
        units = [json.loads(Path(f).read_text()) for f in a.merge]
        out = {"search": merge_units([u["search"] for u in units])}
        if all("control" in u for u in units):
            out["control"] = merge_units([u["control"] for u in units])
            out["paired"] = compare_to_control(out["search"], out["control"], seed=a.seed)
    else:
        from research.v3_ppo.arena_eval_policies import load_eval_policy

        if not a.checkpoint:
            ap.error("--checkpoint is required unless --merge is given")
        pol = load_eval_policy(a.checkpoint, device=a.device, label="r3dqs")
        s_cfg = SearchConfig(
            horizon=a.horizon,
            period=a.period,
            candidates=a.candidates,
            margin=a.margin,
            rollout_greedy=not a.rollout_sampled,
            plan_world_chunk=a.plan_world_chunk,
            rollout_samples=a.rollout_samples,
            death_veto=a.death_veto,
        )
        w_slice = tuple(int(x) for x in a.world_slice.split(":")) if a.world_slice else None
        common: dict[str, Any] = {
            "num_envs": a.num_envs,
            "search_seats": a.search_seats,
            "burnin_ticks": a.burnin_ticks,
            "window_ticks": a.window_ticks,
            "search_cfg": s_cfg,
            "seed": a.seed,
            "bootstrap_samples": a.bootstrap_samples,
            "search_start_tick": a.search_start_tick,
            "world_slice": w_slice,
        }
        out = {"search": evaluate_search_probe(pol, search=True, **common)}
        if a.with_control:
            out["control"] = evaluate_search_probe(pol, search=False, **common)
            out["paired"] = compare_to_control(out["search"], out["control"], seed=a.seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    tmp.rename(path)
    print(json.dumps({k: v.get("headline", v) for k, v in out.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
