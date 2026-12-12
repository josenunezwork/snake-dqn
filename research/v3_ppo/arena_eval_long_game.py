"""Mature long-game evaluation of one Game V3.1 policy.

Runs one policy (in all seats or against scripted opponents) through a long burn-in and reports
metrics binned by world age and snake life age, plus death causes by victim length.
Re-exported by :mod:`research.v3_ppo.arena_eval`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch

from research.arena_ppo.runtime import configure_determinism, phase_stamp, synchronize_device
from research.game_v3.config import NUM_ACTIONS, NUM_TURN_LEVELS
from research.game_v3.obs import LearnerIndex, allocate_obs_batch, build_obs
from research.game_v3.sim import GameV3Sim
from research.v3_ppo.arena_eval_common import (
    DEATH_CAUSE_NAMES,
    DEFAULT_EVAL_SEED,
    DEFAULT_LIFE_AGE_EDGES,
    DEFAULT_LONG_GAME_BURNIN_TICKS,
    DEFAULT_LONG_GAME_NUM_ENVS,
    DEFAULT_LONG_GAME_WINDOW_TICKS,
    DEFAULT_LONG_GAME_WORLD_AGE_BINS,
    DEFAULT_VICTIM_LENGTH_EDGES,
    STUCK_MIN_LIFE_AGE_TICKS,
    STUCK_SPAWN_LENGTH_TOLERANCE,
    TURN_LEVEL_NAMES,
    V3_ARENA_EVAL_SCHEMA,
    LoadedEvalPolicy,
    eval_world_record,
    resolve_code_commit,
    validate_compatible_policies,
)
from research.v3_ppo.arena_eval_match import (
    _make_action_generator,
    act_policy_chunked,
    build_rotated_learner_mask,
    classify_step_deaths,
)
from research.v3_ppo.buffer import assert_obs_batch_matches_layout
from research.v3_ppo.config import V3_PPO_NAMESPACE, VALID_OPPONENT_POLICIES, OpponentPolicy
from research.v3_ppo.eval import derive_world_seeds, preserve_rng_state, scripted_opponent_actions
from research.v3_ppo.trainer import StopRequestedError, seed_everything


def _format_bin_Row(
    *,
    bin_label: str,
    acted_steps: int,
    alive_length_sum: int,
    net_alive_growth: int,
    deaths: int,
    kills: int,
    boost_ticks: int,
    mass_shed_boost: int,
    mass_eaten: int,
    turn_counts: Sequence[int],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one long-game metrics row for a world-age or life-age bin.

    Rates are per 1,000 acted agent steps; ``extra`` fields are merged into the row.
    """
    denom_steps = max(1, int(acted_steps))
    denom_1k = denom_steps / 1000.0
    t_counts = [int(x) for x in turn_counts]
    turn_shares = {TURN_LEVEL_NAMES[idx]: round(t_counts[idx] / denom_steps, 6) for idx in range(5)}
    row: dict[str, Any] = {
        "bin": bin_label,
        "acted_steps": int(acted_steps),
        "deaths": int(deaths),
        "kills": int(kills),
        "boost_ticks": int(boost_ticks),
        "mass_eaten": int(mass_eaten),
        "mass_shed_boost": int(mass_shed_boost),
        "net_alive_length_gain": int(net_alive_growth),
        "time_averaged_length": round(float(alive_length_sum) / denom_steps, 4),
        "growth_per_1k_ticks": round(float(net_alive_growth) / denom_1k, 4),
        "deaths_per_1k_ticks": round(float(deaths) / denom_1k, 4),
        "kills_per_1k_ticks": round(float(kills) / denom_1k, 4),
        "boost_share": round(float(boost_ticks) / denom_steps, 6),
        "mass_shed_boost_per_1k_ticks": round(float(mass_shed_boost) / denom_1k, 4),
        "mass_eaten_per_1k_ticks": round(float(mass_eaten) / denom_1k, 4),
        "turn_counts": {TURN_LEVEL_NAMES[idx]: t_counts[idx] for idx in range(5)},
        "turn_level_shares": turn_shares,
        "turn_direction_shares": {
            "left": round((t_counts[0] + t_counts[1]) / denom_steps, 6),
            "straight": round(t_counts[2] / denom_steps, 6),
            "right": round((t_counts[3] + t_counts[4]) / denom_steps, 6),
        },
    }
    if extra:
        row.update(extra)
    return row


@torch.no_grad()
def evaluate_long_game(
    policy: LoadedEvalPolicy,
    *,
    num_envs: int = DEFAULT_LONG_GAME_NUM_ENVS,
    burnin_ticks: int = DEFAULT_LONG_GAME_BURNIN_TICKS,
    window_ticks: int = DEFAULT_LONG_GAME_WINDOW_TICKS,
    learner_slots: int | None = None,
    opponent_policy: OpponentPolicy = "food_seeking",
    num_world_age_bins: int = DEFAULT_LONG_GAME_WORLD_AGE_BINS,
    life_age_edges: Sequence[int] = DEFAULT_LIFE_AGE_EDGES,
    victim_length_edges: Sequence[int] = DEFAULT_VICTIM_LENGTH_EDGES,
    greedy: bool = False,
    seed: int = DEFAULT_EVAL_SEED,
    deterministic: bool = True,
    should_stop: Callable[[], bool] | None = None,
    arena_radius: float | None = None,
    num_snakes: int | None = None,
) -> dict[str, Any]:
    """Evaluate a single policy over a mature long-game horizon binned by world age and life age.

    ``arena_radius`` / ``num_snakes`` (default ``None``: the checkpoint's world) set the eval
    world explicitly.
    """
    if num_envs < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs}")
    if burnin_ticks < 0:
        raise ValueError(f"burnin_ticks must be >= 0, got {burnin_ticks}")
    if window_ticks < 6:
        raise ValueError(f"window_ticks must be >= 6 (for >=6 world-age bins), got {window_ticks}")
    if num_world_age_bins < 6:
        raise ValueError(f"num_world_age_bins must be >= 6, got {num_world_age_bins}")
    if opponent_policy not in VALID_OPPONENT_POLICIES:
        raise ValueError(
            f"opponent_policy must be one of {VALID_OPPONENT_POLICIES}, got {opponent_policy!r}"
        )

    l_edges = tuple(int(x) for x in life_age_edges)
    if len(l_edges) < 5 or any(x <= 0 for x in l_edges) or list(l_edges) != sorted(set(l_edges)):
        raise ValueError(
            "life_age_edges must be >=5 strictly increasing positive ints (giving >=6 bins), got "
            f"{l_edges}"
        )
    v_edges = tuple(int(x) for x in victim_length_edges)
    if len(v_edges) < 1 or any(x <= 0 for x in v_edges) or list(v_edges) != sorted(set(v_edges)):
        raise ValueError(
            f"victim_length_edges must be strictly increasing positive ints, got {v_edges}"
        )

    game_cfg = validate_compatible_policies(
        [policy], arena_radius=arena_radius, num_snakes=num_snakes
    )
    n_snakes = int(game_cfg.num_snakes)
    k_slots = n_snakes if learner_slots is None else int(learner_slots)
    if not (1 <= k_slots <= n_snakes):
        raise ValueError(f"learner_slots must be in [1, {n_snakes}], got {k_slots}")

    dev = next(policy.model.parameters()).device
    policy.model.eval()
    t_wall0 = time.perf_counter()

    # Build burn-in world-age bins + >=6 post-burn-in window world-age bins
    win_bin_width = float(window_ticks) / float(num_world_age_bins)
    burn_bins = (
        max(1, int(math.ceil(float(burnin_ticks) / max(1.0, win_bin_width))))
        if burnin_ticks > 0
        else 0
    )
    world_bin_specs: list[tuple[int, int, str]] = []
    for b_i in range(burn_bins):
        t0 = int(round(b_i * float(burnin_ticks) / burn_bins))
        t1 = int(round((b_i + 1) * float(burnin_ticks) / burn_bins))
        if t1 > t0:
            world_bin_specs.append((t0, t1, "burnin"))
    for w_i in range(int(num_world_age_bins)):
        t0 = int(burnin_ticks) + int(round(w_i * float(window_ticks) / int(num_world_age_bins)))
        t1 = int(burnin_ticks) + int(
            round((w_i + 1) * float(window_ticks) / int(num_world_age_bins))
        )
        world_bin_specs.append((t0, t1, "window"))

    total_ticks = int(burnin_ticks) + int(window_ticks)
    tick_to_wbin = np.zeros((total_ticks,), dtype=np.int64)
    for b_idx, (t0, t1, _) in enumerate(world_bin_specs):
        tick_to_wbin[t0:t1] = b_idx
    num_wbins = len(world_bin_specs)
    num_lbins = len(l_edges) + 1
    num_vbins = len(v_edges) + 1

    with preserve_rng_state():
        if dev.type == "cpu" and deterministic:
            configure_determinism(True)
        seed_everything(int(seed))

        world_seeds = derive_world_seeds(int(seed), int(num_envs), stream_id=702)
        sim = GameV3Sim(game_cfg, num_envs=int(num_envs), device=dev, seeds=world_seeds)
        e_cnt = sim.E

        learner_mask = build_rotated_learner_mask(e_cnt, n_snakes, k_slots, device=dev)
        learner_idx = LearnerIndex(sim, learner_mask)
        obs_buf = allocate_obs_batch(sim, learner_idx, obs_config=policy.obs_layout.obs_config)
        assert_obs_batch_matches_layout(
            obs_buf,
            policy.obs_layout,
            batch_rows=learner_idx.count,
            context="arena_eval.long_game",
        )
        gen = _make_action_generator(dev, int(seed) ^ 0xC2B2_AE35)

        l_edges_t = torch.tensor(l_edges, dtype=torch.int64, device=dev)
        v_edges_t = torch.tensor(v_edges, dtype=torch.int64, device=dev)

        # Accumulator columns:
        # 0:acted, 1:len_sum, 2:net_alive_growth, 3:deaths, 4:kills, 5:boost, 6:shed, 7:eaten,
        # 8..12:turn_0..4, 13:older_500_ticks, 14:stuck_ticks
        n_stat_cols = 15
        wbin_stats = torch.zeros((num_wbins, n_stat_cols), dtype=torch.int64, device=dev)
        lbin_stats = torch.zeros((num_lbins, n_stat_cols), dtype=torch.int64, device=dev)

        # World max snake length per tick (small: total_ticks * E int32s -> quantiles per
        # world-age bin)
        world_max_len_te = torch.zeros((total_ticks, e_cnt), dtype=torch.int32, device=dev)
        learner_max_len_te = torch.zeros((total_ticks, e_cnt), dtype=torch.int32, device=dev)

        # Victim-length bin x 4 death causes in post-burn-in window
        victim_death_causes_1d = torch.zeros((num_vbins * 4,), dtype=torch.int64, device=dev)

        start_len = int(game_cfg.start_length)
        env_idx = learner_idx.env_idx
        slot_idx = learner_idx.slot_idx
        all_learners = k_slots == n_snakes
        last_progress_mono = time.perf_counter()

        for tick in range(total_ticks):
            if should_stop is not None and should_stop():
                raise StopRequestedError(f"Stop requested during long-game at tick {tick}")
            now_mono = time.perf_counter()
            if (now_mono - last_progress_mono) >= 90.0:
                phase_stamp(
                    "arena_eval_long_game",
                    "PROGRESS",
                    tick=tick,
                    total_ticks=total_ticks,
                    elapsed_sec=round(now_mono - t_wall0, 2),
                )
                last_progress_mono = now_mono

            build_obs(sim, learner_index=learner_idx, out=obs_buf)
            l_acts = act_policy_chunked(
                policy,
                obs_buf.raster_s1,
                obs_buf.raster_s4,
                obs_buf.raster_s16,
                obs_buf.scalars,
                obs_buf.action_mask,
                greedy=greedy,
                generator=gen,
            )
            if all_learners:
                world_actions = l_acts.view(e_cnt, n_snakes)
            else:
                world_actions = scripted_opponent_actions(sim, opponent_policy)
                world_actions[env_idx, slot_idx] = l_acts

            acted_es = sim.alive & (~sim.truncated_pending)
            pre_len = sim.length.clone()
            pre_life_age = sim.life_age.clone()
            pre_boost_ticks = sim.boost_ticks.clone()

            in_window = tick >= int(burnin_ticks)
            if in_window:
                pre_hx = sim.head_pos[:, :, 0].clone()
                pre_hy = sim.head_pos[:, :, 1].clone()
                pre_theta = sim.theta.clone()
                pre_accum = sim.dist_accum_fp.clone()

            alive_lens_all = torch.where(sim.alive, pre_len, torch.zeros_like(pre_len))
            world_max_len_te[tick] = alive_lens_all.amax(dim=1)
            learner_lens_all = torch.where(
                sim.alive & learner_mask, pre_len, torch.zeros_like(pre_len)
            )
            learner_max_len_te[tick] = learner_lens_all.amax(dim=1)

            info = sim.step(world_actions)

            # Extract learner-slot vectors of length M = E * K
            acted_m = acted_es[env_idx, slot_idx]
            acted_i64 = acted_m.to(torch.int64)
            pre_len_m = pre_len[env_idx, slot_idx].to(torch.int64)
            post_len_m = sim.length[env_idx, slot_idx].to(torch.int64)
            life_age_m = pre_life_age[env_idx, slot_idx].to(torch.int64)
            died_m = acted_m & info.died[env_idx, slot_idx]
            survived_m = acted_m & (~info.died[env_idx, slot_idx])
            kills_m = torch.where(acted_m, info.kill_credit[env_idx, slot_idx].to(torch.int64), 0)
            eaten_m = torch.where(acted_m, info.mass_eaten[env_idx, slot_idx].to(torch.int64), 0)

            act_m = l_acts.clamp(0, NUM_ACTIONS - 1)
            steer_m = act_m.remainder(NUM_TURN_LEVELS)
            boost_m = (
                acted_m & (act_m >= NUM_TURN_LEVELS) & (pre_len_m > int(sim.cfg.min_boost_length))
            )
            pre_bt_m = pre_boost_ticks[env_idx, slot_idx]
            inc_bt_m = torch.where(boost_m, pre_bt_m + 1, pre_bt_m)
            shed_m = (boost_m & (inc_bt_m >= int(sim.cfg.boost_shed_ticks))).to(torch.int64) * int(
                sim.cfg.boost_shed_mass
            )
            net_growth_m = torch.where(survived_m, post_len_m - pre_len_m, 0)

            older_500_m = acted_m & (life_age_m > STUCK_MIN_LIFE_AGE_TICKS)
            stuck_m = older_500_m & (
                torch.abs(pre_len_m - start_len) <= STUCK_SPAWN_LENGTH_TOLERANCE
            )

            wb = int(tick_to_wbin[tick])
            t0_m = acted_m & (steer_m == 0)
            t1_m = acted_m & (steer_m == 1)
            t2_m = acted_m & (steer_m == 2)
            t3_m = acted_m & (steer_m == 3)
            t4_m = acted_m & (steer_m == 4)

            step_vec = torch.stack(
                (
                    acted_i64.sum(),
                    torch.where(acted_m, pre_len_m, 0).sum(),
                    net_growth_m.sum(),
                    died_m.to(torch.int64).sum(),
                    kills_m.sum(),
                    boost_m.to(torch.int64).sum(),
                    shed_m.sum(),
                    eaten_m.sum(),
                    t0_m.to(torch.int64).sum(),
                    t1_m.to(torch.int64).sum(),
                    t2_m.to(torch.int64).sum(),
                    t3_m.to(torch.int64).sum(),
                    t4_m.to(torch.int64).sum(),
                    older_500_m.to(torch.int64).sum(),
                    stuck_m.to(torch.int64).sum(),
                )
            )
            wbin_stats[wb] += step_vec

            if in_window:
                lbin_m = torch.bucketize(life_age_m, l_edges_t, right=True)
                per_row = torch.stack(
                    (
                        acted_i64,
                        torch.where(acted_m, pre_len_m, 0),
                        net_growth_m,
                        died_m.to(torch.int64),
                        kills_m,
                        boost_m.to(torch.int64),
                        shed_m,
                        eaten_m,
                        t0_m.to(torch.int64),
                        t1_m.to(torch.int64),
                        t2_m.to(torch.int64),
                        t3_m.to(torch.int64),
                        t4_m.to(torch.int64),
                        older_500_m.to(torch.int64),
                        stuck_m.to(torch.int64),
                    ),
                    dim=1,
                )
                lbin_stats.index_add_(0, lbin_m, per_row)

                causes_es = classify_step_deaths(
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
                causes_m = causes_es[env_idx, slot_idx]
                valid_d = died_m & (causes_m >= 0)
                vbin_m = torch.bucketize(pre_len_m, v_edges_t, right=True)
                vd_key = vbin_m * 4 + causes_m.clamp_min(0)
                victim_death_causes_1d.index_put_(
                    (vd_key,), valid_d.to(torch.int64), accumulate=True
                )

        synchronize_device(dev)
        wall_seconds = time.perf_counter() - t_wall0

    wbin_np = wbin_stats.cpu().numpy()
    lbin_np = lbin_stats.cpu().numpy()
    wmax_np = world_max_len_te.cpu().numpy()
    lmax_np = learner_max_len_te.cpu().numpy()
    vdc_np = victim_death_causes_1d.view(num_vbins, 4).cpu().numpy()

    # Format world-age bins (burn-in + >=6 post-burn-in window bins) & largest snake per world
    world_age_bins: list[dict[str, Any]] = []
    largest_snake_over_time: list[dict[str, Any]] = []
    for b_idx, (t0, t1, phase) in enumerate(world_bin_specs):
        r = wbin_np[b_idx]
        older_cnt = int(r[13])
        stuck_cnt = int(r[14])
        slice_wmax = wmax_np[t0:t1].reshape(-1)
        slice_lmax = lmax_np[t0:t1].reshape(-1)
        max_stats = {
            "mean_world_max_length": round(float(slice_wmax.mean()), 4),
            "median_world_max_length": round(float(np.median(slice_wmax)), 4),
            "p90_world_max_length": round(float(np.percentile(slice_wmax, 90)), 4),
            "peak_world_max_length": int(slice_wmax.max()),
            "mean_learner_max_length": round(float(slice_lmax.mean()), 4),
        }
        lbl = f"[{t0}, {t1})"
        world_age_bins.append(
            _format_bin_Row(
                bin_label=lbl,
                acted_steps=int(r[0]),
                alive_length_sum=int(r[1]),
                net_alive_growth=int(r[2]),
                deaths=int(r[3]),
                kills=int(r[4]),
                boost_ticks=int(r[5]),
                mass_shed_boost=int(r[6]),
                mass_eaten=int(r[7]),
                turn_counts=r[8:13].tolist(),
                extra={
                    "tick_start": t0,
                    "tick_end": t1,
                    "phase": phase,
                    "older_than_500_snake_ticks": older_cnt,
                    "stuck_snake_ticks": stuck_cnt,
                    "stuck_share": (
                        round(stuck_cnt / max(1, older_cnt), 6) if older_cnt > 0 else 0.0
                    ),
                    **max_stats,
                },
            )
        )
        largest_snake_over_time.append(
            {
                "bin": lbl,
                "tick_start": t0,
                "tick_end": t1,
                "phase": phase,
                **max_stats,
            }
        )

    # Format life-age bins (post-burn-in window)
    life_bounds = [0, *l_edges, None]
    life_age_bins: list[dict[str, Any]] = []
    for lb_i in range(num_lbins):
        lo = life_bounds[lb_i]
        hi = life_bounds[lb_i + 1]
        lbl = f"[{lo}, +inf)" if hi is None else f"[{lo}, {hi})"
        r = lbin_np[lb_i]
        life_age_bins.append(
            _format_bin_Row(
                bin_label=lbl,
                acted_steps=int(r[0]),
                alive_length_sum=int(r[1]),
                net_alive_growth=int(r[2]),
                deaths=int(r[3]),
                kills=int(r[4]),
                boost_ticks=int(r[5]),
                mass_shed_boost=int(r[6]),
                mass_eaten=int(r[7]),
                turn_counts=r[8:13].tolist(),
                extra={
                    "life_age_min": int(lo),
                    "life_age_max": None if hi is None else int(hi),
                },
            )
        )

    # Overall post-burn-in window summary (sum over lbin_np, which partitions all window steps)
    win_tot = lbin_np.sum(axis=0)
    older_tot = int(win_tot[13])
    stuck_tot = int(win_tot[14])
    win_wmax_slice = wmax_np[int(burnin_ticks) : total_ticks].reshape(-1)
    window_summary = _format_bin_Row(
        bin_label=f"[{burnin_ticks}, {total_ticks})",
        acted_steps=int(win_tot[0]),
        alive_length_sum=int(win_tot[1]),
        net_alive_growth=int(win_tot[2]),
        deaths=int(win_tot[3]),
        kills=int(win_tot[4]),
        boost_ticks=int(win_tot[5]),
        mass_shed_boost=int(win_tot[6]),
        mass_eaten=int(win_tot[7]),
        turn_counts=win_tot[8:13].tolist(),
        extra={
            "older_than_500_snake_ticks": older_tot,
            "stuck_snake_ticks": stuck_tot,
            "stuck_share": round(stuck_tot / max(1, older_tot), 6) if older_tot > 0 else 0.0,
            "mean_world_max_length": round(float(win_wmax_slice.mean()), 4),
            "median_world_max_length": round(float(np.median(win_wmax_slice)), 4),
            "p90_world_max_length": round(float(np.percentile(win_wmax_slice, 90)), 4),
            "peak_world_max_length": int(win_wmax_slice.max()),
        },
    )

    # Death causes by victim length bin
    v_bounds = [0, *v_edges, None]
    death_causes_by_length: list[dict[str, Any]] = []
    for vb_i in range(num_vbins):
        lo = v_bounds[vb_i]
        hi = v_bounds[vb_i + 1]
        lbl = f"[{lo}, +inf)" if hi is None else f"[{lo}, {hi})"
        counts_c = {DEATH_CAUSE_NAMES[c_i]: int(vdc_np[vb_i, c_i]) for c_i in range(4)}
        tot_d = int(vdc_np[vb_i].sum())
        shares_c = {
            DEATH_CAUSE_NAMES[c_i]: (round(int(vdc_np[vb_i, c_i]) / tot_d, 6) if tot_d > 0 else 0.0)
            for c_i in range(4)
        }
        death_causes_by_length.append(
            {
                "victim_length_bin": lbl,
                "length_min": int(lo),
                "length_max": None if hi is None else int(hi),
                "total_deaths": tot_d,
                "counts": counts_c,
                "shares": shares_c,
            }
        )
    all_c_np = vdc_np.sum(axis=0)
    all_d_tot = int(all_c_np.sum())
    death_causes_total = {
        "total_deaths": all_d_tot,
        "counts": {DEATH_CAUSE_NAMES[c_i]: int(all_c_np[c_i]) for c_i in range(4)},
        "shares": {
            DEATH_CAUSE_NAMES[c_i]: (
                round(int(all_c_np[c_i]) / all_d_tot, 6) if all_d_tot > 0 else 0.0
            )
            for c_i in range(4)
        },
    }

    total_world_agent_steps = int(e_cnt * n_snakes * total_ticks)
    return {
        "schema": V3_ARENA_EVAL_SCHEMA,
        "namespace": V3_PPO_NAMESPACE,
        "mode": "long-game",
        "code_commit": resolve_code_commit(),
        "seed": int(seed),
        "greedy": bool(greedy),
        "metric_definitions": {
            "growth_per_1k_ticks": (
                "Net length gained on surviving learner ticks ((post_len - pre_len) * 1000 / "
                "acted_steps); "
                "equals mass_eaten_per_1k_ticks - mass_shed_boost_per_1k_ticks up to max_length "
                "clamping."
            ),
            "stuck_share": (
                f"Share of live learner snake-ticks with life_age > {STUCK_MIN_LIFE_AGE_TICKS} "
                f"whose |length - start_length({start_len})| <= {STUCK_SPAWN_LENGTH_TOLERANCE}."
            ),
            "self_deaths": "Always 0 in Game V3.1 (crossing own body is legal by game design).",
        },
        "eval_config": {
            "mode": "long-game",
            "num_envs": int(num_envs),
            "num_snakes": n_snakes,
            "learner_slots": k_slots,
            "opponent_policy": None if all_learners else opponent_policy,
            "arena_radius": float(game_cfg.arena_radius),
            **(
                {"eval_world": eval_world_record(arena_radius, num_snakes)}
                if arena_radius is not None or num_snakes is not None
                else {}
            ),
            "start_length": start_len,
            "burnin_ticks": int(burnin_ticks),
            "window_ticks": int(window_ticks),
            "total_ticks": total_ticks,
            "num_world_age_bins": int(num_world_age_bins),
            "life_age_edges": list(l_edges),
            "victim_length_edges": list(v_edges),
            "deterministic": bool(deterministic),
            "device": str(dev),
        },
        "policies": [policy.provenance_dict(policy_index=0)],
        "window_summary": window_summary,
        "stuck_metric": {
            "life_age_threshold_ticks": STUCK_MIN_LIFE_AGE_TICKS,
            "spawn_length": start_len,
            "length_tolerance": STUCK_SPAWN_LENGTH_TOLERANCE,
            "older_than_500_snake_ticks": older_tot,
            "stuck_snake_ticks": stuck_tot,
            "stuck_share": window_summary["stuck_share"],
        },
        "world_age_bins": world_age_bins,
        "life_age_bins": life_age_bins,
        "largest_snake_length_over_time": largest_snake_over_time,
        "death_causes": {
            "overall": death_causes_total,
            "by_victim_length_bin": death_causes_by_length,
        },
        "throughput": {
            "wall_seconds": round(wall_seconds, 4),
            "total_world_ticks": int(e_cnt * total_ticks),
            "total_world_agent_steps": total_world_agent_steps,
            "learner_agent_steps": int(e_cnt * k_slots * total_ticks),
            "world_ticks_per_sec": round((e_cnt * total_ticks) / max(1e-9, wall_seconds), 2),
            "agent_steps_per_sec": round(total_world_agent_steps / max(1e-9, wall_seconds), 2),
        },
    }
