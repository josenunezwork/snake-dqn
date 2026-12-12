"""Head-to-head and round-robin evaluation of Game V3.1 policies.

Head-to-head runs 2..6 policies in shared worlds with rotated spawn seats; round-robin runs every
pair (batched side by side in one simulator when it fits) with create-only per-pair units that can
be reused on resume, then ranks policies by mean pairwise mass share and Bradley-Terry Elo.
Re-exported by :mod:`research.v3_ppo.arena_eval`.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from research.arena_ppo.runtime import (
    configure_determinism,
    phase_stamp,
    synchronize_device,
    verify_completed_artifact,
)
from research.game_v3.config import NUM_TURN_LEVELS, GameV3Config
from research.game_v3.obs import ObservationBatch, allocate_obs_batch, build_obs
from research.game_v3.sim import GameV3Sim
from research.v3_ppo.arena_eval_common import (
    DEATH_CAUSE_NAMES,
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_BT_PRIOR_WINS,
    DEFAULT_EVAL_SEED,
    DEFAULT_H2H_BURNIN_TICKS,
    DEFAULT_H2H_MASS_BIN_TICKS,
    DEFAULT_H2H_NUM_ENVS,
    DEFAULT_H2H_WINDOW_TICKS,
    V3_ARENA_EVAL_PAIR_SCHEMA,
    V3_ARENA_EVAL_SCHEMA,
    LoadedEvalPolicy,
    eval_world_record,
    resolve_code_commit,
    validate_compatible_policies,
)
from research.v3_ppo.arena_eval_match import (
    _batched_policy_logits_and_probs,
    _make_action_generator,
    _sample_actions_from_probs_chunked,
    act_policy_chunked,
    build_pair_reuse_key,
    build_rotated_seat_assignment,
    classify_step_deaths,
    select_pairs_per_batch,
    validate_pair_unit_reuse,
)
from research.v3_ppo.arena_eval_stats import _bootstrap_ratio_and_diff_ci, fit_bradley_terry_elo
from research.v3_ppo.buffer import assert_obs_batch_matches_layout
from research.v3_ppo.config import V3_PPO_NAMESPACE, NetSize, ObsLayout
from research.v3_ppo.eval import derive_world_seeds, preserve_rng_state
from research.v3_ppo.exports import artifact_or_sidecar_exists, write_create_only_json
from research.v3_ppo.trainer import StopRequestedError, seed_everything


@torch.no_grad()
def evaluate_head_to_head(
    policies: Sequence[LoadedEvalPolicy],
    *,
    num_envs: int = DEFAULT_H2H_NUM_ENVS,
    burnin_ticks: int = DEFAULT_H2H_BURNIN_TICKS,
    window_ticks: int = DEFAULT_H2H_WINDOW_TICKS,
    mass_bin_ticks: int = DEFAULT_H2H_MASS_BIN_TICKS,
    greedy: bool = False,
    seed: int = DEFAULT_EVAL_SEED,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    deterministic: bool = True,
    should_stop: Callable[[], bool] | None = None,
    arena_radius: float | None = None,
    num_snakes: int | None = None,
) -> dict[str, Any]:
    """Run a 2-to-6 policy head-to-head match with rotated spawn seats across ``num_envs``.

    ``arena_radius`` / ``num_snakes`` (default ``None``: the policies' own, identical world)
    choose the eval world explicitly; policies may then differ in world size only
    (:func:`validate_compatible_policies`).
    """
    p_cnt = len(policies)
    if not (2 <= p_cnt <= 6):
        raise ValueError(f"Head-to-head requires 2 to 6 policies, got {p_cnt}")
    if num_envs < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs}")
    if burnin_ticks < 0:
        raise ValueError(f"burnin_ticks must be >= 0, got {burnin_ticks}")
    if window_ticks < 1:
        raise ValueError(f"window_ticks must be >= 1, got {window_ticks}")
    if mass_bin_ticks < 1:
        raise ValueError(f"mass_bin_ticks must be >= 1, got {mass_bin_ticks}")

    game_cfg = validate_compatible_policies(
        policies, arena_radius=arena_radius, num_snakes=num_snakes
    )
    dev = next(policies[0].model.parameters()).device
    for pol in policies:
        pol.model.eval()

    t_wall0 = time.perf_counter()
    total_ticks = int(burnin_ticks) + int(window_ticks)
    num_ts_bins = max(1, int(math.ceil(total_ticks / float(mass_bin_ticks))))

    with preserve_rng_state():
        if dev.type == "cpu" and deterministic:
            configure_determinism(True)
        seed_everything(int(seed))

        world_seeds = derive_world_seeds(int(seed), int(num_envs), stream_id=701)
        sim = GameV3Sim(game_cfg, num_envs=int(num_envs), device=dev, seeds=world_seeds)
        e_cnt, n_cnt = sim.E, sim.N

        seat_policy = build_rotated_seat_assignment(e_cnt, n_cnt, p_cnt, device=dev)
        seat_policy_flat = seat_policy.reshape(-1)
        flat_indices_by_p: list[torch.Tensor] = [
            torch.nonzero(seat_policy_flat == p_idx, as_tuple=False).squeeze(1)
            for p_idx in range(p_cnt)
        ]
        seats_per_world_np = (
            torch.stack([(seat_policy == p_idx).sum(dim=1) for p_idx in range(p_cnt)], dim=1)
            .cpu()
            .numpy()
        )
        gens = [
            _make_action_generator(dev, int(seed) ^ (0x9E37_79B9 * (p_idx + 1)))
            for p_idx in range(p_cnt)
        ]

        unique_h2h_layouts = list(dict.fromkeys(pol.obs_layout for pol in policies))
        single_h2h_obs: ObservationBatch | None = None
        # Mixed layouts: one all-seat batch per layout, rows picked per policy (as round-robin).
        h2h_layout_groups: list[tuple[ObservationBatch, list[int]]] = []
        if len(unique_h2h_layouts) == 1:
            single_h2h_obs = allocate_obs_batch(sim, obs_config=unique_h2h_layouts[0].obs_config)
            assert_obs_batch_matches_layout(
                ObservationBatch(
                    raster_s1=single_h2h_obs.raster_s1.flatten(0, 1),
                    raster_s4=single_h2h_obs.raster_s4.flatten(0, 1),
                    raster_s16=single_h2h_obs.raster_s16.flatten(0, 1),
                    scalars=single_h2h_obs.scalars.flatten(0, 1),
                    action_mask=single_h2h_obs.action_mask.flatten(0, 1),
                ),
                unique_h2h_layouts[0],
                batch_rows=e_cnt * n_cnt,
                context="arena_eval.head_to_head",
            )
        else:
            for grp_layout in unique_h2h_layouts:
                grp_pols = [p_i for p_i in range(p_cnt) if policies[p_i].obs_layout == grp_layout]
                grp_obs = allocate_obs_batch(sim, obs_config=grp_layout.obs_config)
                assert_obs_batch_matches_layout(
                    ObservationBatch(
                        raster_s1=grp_obs.raster_s1.flatten(0, 1),
                        raster_s4=grp_obs.raster_s4.flatten(0, 1),
                        raster_s16=grp_obs.raster_s16.flatten(0, 1),
                        scalars=grp_obs.scalars.flatten(0, 1),
                        action_mask=grp_obs.action_mask.flatten(0, 1),
                    ),
                    grp_layout,
                    batch_rows=e_cnt * n_cnt,
                    context="arena_eval.head_to_head_group",
                )
                h2h_layout_groups.append((grp_obs, grp_pols))

        # Device accumulators (zero host syncs during simulation loop)
        ts_mass_ep = torch.zeros((num_ts_bins, p_cnt), dtype=torch.int64, device=dev)
        ts_ticks = np.zeros((num_ts_bins,), dtype=np.int64)

        win_mass_ep = torch.zeros((e_cnt, p_cnt), dtype=torch.int64, device=dev)
        win_steps_ep = torch.zeros((e_cnt, p_cnt), dtype=torch.int64, device=dev)
        win_kills_ep = torch.zeros((e_cnt, p_cnt), dtype=torch.int64, device=dev)
        win_deaths_ep = torch.zeros((e_cnt, p_cnt), dtype=torch.int64, device=dev)
        win_boost_ep = torch.zeros((e_cnt, p_cnt), dtype=torch.int64, device=dev)
        win_eaten_ep = torch.zeros((e_cnt, p_cnt), dtype=torch.int64, device=dev)
        win_shed_ep = torch.zeros((e_cnt, p_cnt), dtype=torch.int64, device=dev)

        # Per-world victim-by-(killer_policy | wall | self) matrix: shape (E, P, P + 2)
        kill_cols = p_cnt + 2
        world_kill_mat_1d = torch.zeros((e_cnt * p_cnt * kill_cols,), dtype=torch.int64, device=dev)
        world_ids_en = torch.arange(e_cnt, dtype=torch.int64, device=dev)[:, None].expand(
            e_cnt, n_cnt
        )
        death_causes_pc = torch.zeros((p_cnt * 4,), dtype=torch.int64, device=dev)

        world_actions_flat = torch.empty((e_cnt * n_cnt,), dtype=torch.long, device=dev)
        last_progress_mono = time.perf_counter()

        for tick in range(total_ticks):
            if should_stop is not None and should_stop():
                raise StopRequestedError(f"Stop requested during head-to-head at tick {tick}")
            now_mono = time.perf_counter()
            if (now_mono - last_progress_mono) >= 90.0:
                phase_stamp(
                    "arena_eval_h2h",
                    "PROGRESS",
                    tick=tick,
                    total_ticks=total_ticks,
                    elapsed_sec=round(now_mono - t_wall0, 2),
                )
                last_progress_mono = now_mono

            if single_h2h_obs is not None:
                build_obs(sim, out=single_h2h_obs)
                r1 = single_h2h_obs.raster_s1.flatten(0, 1)
                r4 = single_h2h_obs.raster_s4.flatten(0, 1)
                r16 = single_h2h_obs.raster_s16.flatten(0, 1)
                sc = single_h2h_obs.scalars.flatten(0, 1)
                am = single_h2h_obs.action_mask.flatten(0, 1)

                for p_idx in range(p_cnt):
                    f_idx = flat_indices_by_p[p_idx]
                    acts_p = act_policy_chunked(
                        policies[p_idx],
                        r1.index_select(0, f_idx),
                        r4.index_select(0, f_idx),
                        r16.index_select(0, f_idx),
                        sc.index_select(0, f_idx),
                        am.index_select(0, f_idx),
                        greedy=greedy,
                        generator=gens[p_idx],
                    )
                    world_actions_flat.index_copy_(0, f_idx, acts_p)
            else:
                for grp_obs, grp_pols in h2h_layout_groups:
                    build_obs(sim, out=grp_obs)
                    g_r1 = grp_obs.raster_s1.flatten(0, 1)
                    g_r4 = grp_obs.raster_s4.flatten(0, 1)
                    g_r16 = grp_obs.raster_s16.flatten(0, 1)
                    g_sc = grp_obs.scalars.flatten(0, 1)
                    g_am = grp_obs.action_mask.flatten(0, 1)
                    for p_idx in grp_pols:
                        f_idx = flat_indices_by_p[p_idx]
                        acts_p = act_policy_chunked(
                            policies[p_idx],
                            g_r1.index_select(0, f_idx),
                            g_r4.index_select(0, f_idx),
                            g_r16.index_select(0, f_idx),
                            g_sc.index_select(0, f_idx),
                            g_am.index_select(0, f_idx),
                            greedy=greedy,
                            generator=gens[p_idx],
                        )
                        world_actions_flat.index_copy_(0, f_idx, acts_p)

            world_actions = world_actions_flat.view(e_cnt, n_cnt)
            acted_es = sim.alive & (~sim.truncated_pending)
            pre_len = sim.length.clone()
            pre_boost_ticks = sim.boost_ticks.clone()

            in_window = tick >= int(burnin_ticks)
            if in_window:
                pre_hx = sim.head_pos[:, :, 0].clone()
                pre_hy = sim.head_pos[:, :, 1].clone()
                pre_theta = sim.theta.clone()
                pre_accum = sim.dist_accum_fp.clone()

            live_len_i64 = torch.where(
                acted_es, pre_len.to(torch.int64), torch.zeros_like(seat_policy)
            )
            wp_mass_tick = torch.zeros((e_cnt, p_cnt), dtype=torch.int64, device=dev)
            wp_mass_tick.scatter_add_(1, seat_policy, live_len_i64)

            ts_idx = min(num_ts_bins - 1, tick // int(mass_bin_ticks))
            ts_mass_ep[ts_idx] += wp_mass_tick.sum(dim=0)
            ts_ticks[ts_idx] += 1

            info = sim.step(world_actions)

            if in_window:
                win_mass_ep += wp_mass_tick
                win_steps_ep.scatter_add_(1, seat_policy, acted_es.to(torch.int64))
                died_es = acted_es & info.died
                win_deaths_ep.scatter_add_(1, seat_policy, died_es.to(torch.int64))
                win_kills_ep.scatter_add_(1, seat_policy, info.kill_credit.to(torch.int64))

                boosting_es = (
                    acted_es
                    & (world_actions >= NUM_TURN_LEVELS)
                    & (pre_len > int(sim.cfg.min_boost_length))
                )
                inc_bt = torch.where(boosting_es, pre_boost_ticks + 1, pre_boost_ticks)
                shed_es = boosting_es & (inc_bt >= int(sim.cfg.boost_shed_ticks))
                win_boost_ep.scatter_add_(1, seat_policy, boosting_es.to(torch.int64))
                win_shed_ep.scatter_add_(
                    1, seat_policy, shed_es.to(torch.int64) * int(sim.cfg.boost_shed_mass)
                )
                win_eaten_ep.scatter_add_(1, seat_policy, info.mass_eaten.to(torch.int64))

                ks = info.killer_id
                killer_policy = seat_policy.gather(1, ks.clamp(0, n_cnt - 1).to(torch.int64))
                killer_col = torch.where(
                    ks >= 0,
                    killer_policy,
                    torch.full_like(seat_policy, p_cnt),
                )
                flat_km_key = (
                    world_ids_en * (p_cnt * kill_cols) + seat_policy * kill_cols + killer_col
                ).reshape(-1)
                world_kill_mat_1d.index_put_(
                    (flat_km_key,),
                    died_es.reshape(-1).to(torch.int64),
                    accumulate=True,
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
                valid_c = causes >= 0
                c_key = (seat_policy * 4 + causes.clamp_min(0)).reshape(-1)
                death_causes_pc.index_put_(
                    (c_key,), valid_c.reshape(-1).to(torch.int64), accumulate=True
                )

        synchronize_device(dev)
        wall_seconds = time.perf_counter() - t_wall0

    # Transfer compact summary arrays to CPU once
    ts_mass_np = ts_mass_ep.cpu().numpy()
    win_mass_np = win_mass_ep.cpu().numpy()
    win_steps_np = win_steps_ep.cpu().numpy()
    win_kills_np = win_kills_ep.cpu().numpy()
    win_deaths_np = win_deaths_ep.cpu().numpy()
    win_boost_np = win_boost_ep.cpu().numpy()
    win_eaten_np = win_eaten_ep.cpu().numpy()
    win_shed_np = win_shed_ep.cpu().numpy()
    world_kill_mat_np = world_kill_mat_1d.view(e_cnt, p_cnt, kill_cols).cpu().numpy()
    death_causes_np = death_causes_pc.view(p_cnt, 4).cpu().numpy()

    return _finalize_head_to_head_result(
        policies=policies,
        game_cfg=game_cfg,
        dev=dev,
        num_envs=int(num_envs),
        burnin_ticks=int(burnin_ticks),
        window_ticks=int(window_ticks),
        mass_bin_ticks=int(mass_bin_ticks),
        greedy=bool(greedy),
        seed=int(seed),
        bootstrap_samples=int(bootstrap_samples),
        deterministic=bool(deterministic),
        wall_seconds=wall_seconds,
        eval_world=eval_world_record(arena_radius, num_snakes),
        seats_per_world_np=seats_per_world_np,
        ts_mass_np=ts_mass_np,
        ts_ticks=ts_ticks,
        win_mass_np=win_mass_np,
        win_steps_np=win_steps_np,
        win_kills_np=win_kills_np,
        win_deaths_np=win_deaths_np,
        win_boost_np=win_boost_np,
        win_eaten_np=win_eaten_np,
        win_shed_np=win_shed_np,
        world_kill_mat_np=world_kill_mat_np,
        death_causes_np=death_causes_np,
    )


def _finalize_head_to_head_result(
    *,
    policies: Sequence[LoadedEvalPolicy],
    game_cfg: GameV3Config,
    dev: torch.device,
    num_envs: int,
    burnin_ticks: int,
    window_ticks: int,
    mass_bin_ticks: int,
    greedy: bool,
    seed: int,
    bootstrap_samples: int,
    deterministic: bool,
    wall_seconds: float,
    seats_per_world_np: np.ndarray,
    ts_mass_np: np.ndarray,
    ts_ticks: np.ndarray,
    win_mass_np: np.ndarray,
    win_steps_np: np.ndarray,
    win_kills_np: np.ndarray,
    win_deaths_np: np.ndarray,
    win_boost_np: np.ndarray,
    win_eaten_np: np.ndarray,
    win_shed_np: np.ndarray,
    world_kill_mat_np: np.ndarray,
    death_causes_np: np.ndarray,
    eval_world: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the canonical ``head-to-head`` JSON payload from per-world numpy accumulators.

    ``eval_world`` (an explicitly chosen world size) is recorded in ``eval_config`` only when
    set, so default payloads are unchanged.
    """
    p_cnt = len(policies)
    e_cnt = int(num_envs)
    n_cnt = int(game_cfg.num_snakes)
    total_ticks = int(burnin_ticks) + int(window_ticks)
    num_ts_bins = int(ts_mass_np.shape[0])
    kill_cols = p_cnt + 2

    total_arena_mass = float(win_mass_np.sum())
    labels = [pol.label for pol in policies]

    per_policy_summary: list[dict[str, Any]] = []
    for p_idx, pol in enumerate(policies):
        steps = int(win_steps_np[:, p_idx].sum())
        mass_sum = int(win_mass_np[:, p_idx].sum())
        deaths = int(win_deaths_np[:, p_idx].sum())
        kills = int(win_kills_np[:, p_idx].sum())
        boosts = int(win_boost_np[:, p_idx].sum())
        eaten = int(win_eaten_np[:, p_idx].sum())
        shed = int(win_shed_np[:, p_idx].sum())
        denom_1k = max(1, steps) / 1000.0
        cause_row = {DEATH_CAUSE_NAMES[c_i]: int(death_causes_np[p_idx, c_i]) for c_i in range(4)}
        per_policy_summary.append(
            {
                "policy_index": p_idx,
                "label": pol.label,
                "net_size": pol.net_size,
                "assigned_seats_total": int(seats_per_world_np[:, p_idx].sum()),
                "acted_steps": steps,
                "time_averaged_length": round(mass_sum / max(1, steps), 4),
                "arena_mass_share": round(
                    mass_sum / total_arena_mass if total_arena_mass > 0.0 else 1.0 / p_cnt, 6
                ),
                "deaths": deaths,
                "deaths_per_1k_agent_steps": round(deaths / denom_1k, 4),
                "kills": kills,
                "kills_per_1k_agent_steps": round(kills / denom_1k, 4),
                "boost_share": round(boosts / max(1, steps), 6),
                "mass_eaten_per_1k_agent_steps": round(eaten / denom_1k, 4),
                "mass_shed_boost_per_1k_agent_steps": round(shed / denom_1k, 4),
                "death_causes": cause_row,
            }
        )

    # Kill matrix: victim rows (0..P-1), killer columns (0..P-1 + wall + self), plus attacker view
    agg_kill_mat = world_kill_mat_np.sum(axis=0)  # (P, P + 2)
    col_names = [*labels, "wall", "self"]
    victim_by_killer: dict[str, dict[str, int]] = {}
    for v_idx, v_lbl in enumerate(labels):
        row_dict = {col_names[c_i]: int(agg_kill_mat[v_idx, c_i]) for c_i in range(kill_cols)}
        row_dict["total_deaths"] = int(agg_kill_mat[v_idx].sum())
        victim_by_killer[v_lbl] = row_dict

    killer_by_victim: dict[str, dict[str, int]] = {}
    for k_idx, k_lbl in enumerate(labels):
        row_dict = {labels[v_i]: int(agg_kill_mat[v_i, k_idx]) for v_i in range(p_cnt)}
        row_dict["enemy_policy_kills"] = int(
            sum(agg_kill_mat[v_i, k_idx] for v_i in range(p_cnt) if v_i != k_idx)
        )
        row_dict["friendly_seat_kills"] = int(agg_kill_mat[k_idx, k_idx])
        row_dict["total_kills"] = int(agg_kill_mat[:, k_idx].sum())
        killer_by_victim[k_lbl] = row_dict

    # Mass share over time bins
    mass_over_time: list[dict[str, Any]] = []
    for b_idx in range(num_ts_bins):
        t0 = b_idx * int(mass_bin_ticks)
        t1 = min(total_ticks, (b_idx + 1) * int(mass_bin_ticks))
        b_tot = float(ts_mass_np[b_idx].sum())
        b_ticks = int(ts_ticks[b_idx])
        shares = {
            labels[p_i]: round(
                float(ts_mass_np[b_idx, p_i]) / b_tot if b_tot > 0.0 else 1.0 / p_cnt, 6
            )
            for p_i in range(p_cnt)
        }
        mean_lens = {
            labels[p_i]: round(
                float(ts_mass_np[b_idx, p_i])
                / max(1, b_ticks * int(seats_per_world_np[:, p_i].sum())),
                4,
            )
            for p_i in range(p_cnt)
        }
        mass_over_time.append(
            {
                "tick_start": t0,
                "tick_end": t1,
                "phase": (
                    "burnin"
                    if t1 <= int(burnin_ticks)
                    else ("window" if t0 >= int(burnin_ticks) else "mixed")
                ),
                "ticks_in_bin": b_ticks,
                "mass_shares": shares,
                "mean_lengths": mean_lens,
            }
        )

    # Pairwise summaries with deterministic bootstrap 95% CIs over worlds
    pairwise_summaries: list[dict[str, Any]] = []
    for i in range(p_cnt):
        for j in range(i + 1, p_cnt):
            # Per-seat normalized mass per world handles P=5 (where one policy has 4 seats in a
            # world) and equals raw mass share up to a constant factor whenever seats are equal
            # (P in 2,3,4,6).
            seats_i = np.maximum(1.0, seats_per_world_np[:, i].astype(np.float64))
            seats_j = np.maximum(1.0, seats_per_world_np[:, j].astype(np.float64))
            norm_mass_i = win_mass_np[:, i].astype(np.float64) / seats_i
            norm_mass_j = win_mass_np[:, j].astype(np.float64) / seats_j

            mass_ci = _bootstrap_ratio_and_diff_ci(
                norm_mass_i,
                norm_mass_j,
                n_bootstrap=int(bootstrap_samples),
                seed=int(seed) ^ (0x517C_C1B7 * (i * 16 + j + 1)),
            )

            kills_i_on_j_w = world_kill_mat_np[:, j, i].astype(np.float64)
            kills_j_on_i_w = world_kill_mat_np[:, i, j].astype(np.float64)
            kill_ci = _bootstrap_ratio_and_diff_ci(
                kills_i_on_j_w,
                kills_j_on_i_w,
                n_bootstrap=int(bootstrap_samples),
                seed=int(seed) ^ (0x85EB_CA6B * (i * 16 + j + 1)),
            )

            world_wins_i = float(
                np.sum(norm_mass_i > norm_mass_j) + 0.5 * np.sum(norm_mass_i == norm_mass_j)
            )
            world_shares_i = np.where(
                (norm_mass_i + norm_mass_j) > 0.0,
                norm_mass_i / np.maximum(norm_mass_i + norm_mass_j, 1e-12),
                0.5,
            )
            world_share_std = float(np.std(world_shares_i, ddof=1)) if e_cnt > 1 else 0.0
            share_half_width = 0.5 * (
                float(mass_ci["share_a_ci95_high"]) - float(mass_ci["share_a_ci95_low"])
            )

            k_ij_tot = int(kills_i_on_j_w.sum())
            k_ji_tot = int(kills_j_on_i_w.sum())
            pairwise_summaries.append(
                {
                    "pair": f"{labels[i]} vs {labels[j]}",
                    "policy_a": labels[i],
                    "policy_b": labels[j],
                    "num_worlds": e_cnt,
                    "world_mass_wins_a": world_wins_i,
                    "world_mass_win_rate_a": round(world_wins_i / max(1, e_cnt), 6),
                    "per_world_mass_share_std": round(world_share_std, 6),
                    "mass_share_ci95_half_width": round(share_half_width, 6),
                    "mass_share_diff_ci95_half_width": round(2.0 * share_half_width, 6),
                    "mass_share_a": mass_ci["share_a"],
                    "mass_share_b": round(1.0 - mass_ci["share_a"], 6),
                    "mass_share_a_ci95": [
                        mass_ci["share_a_ci95_low"],
                        mass_ci["share_a_ci95_high"],
                    ],
                    "mass_share_diff_a_minus_b": round(2.0 * mass_ci["share_a"] - 1.0, 6),
                    "mass_share_diff_ci95": [
                        round(2.0 * mass_ci["share_a_ci95_low"] - 1.0, 6),
                        round(2.0 * mass_ci["share_a_ci95_high"] - 1.0, 6),
                    ],
                    "kills_a_on_b": k_ij_tot,
                    "kills_b_on_a": k_ji_tot,
                    "kill_balance_a_minus_b": k_ij_tot - k_ji_tot,
                    "kill_balance_per_world": kill_ci["diff_a_minus_b_per_world"],
                    "kill_balance_per_world_ci95": [
                        kill_ci["diff_per_world_ci95_low"],
                        kill_ci["diff_per_world_ci95_high"],
                    ],
                    "kill_share_a": kill_ci["share_a"],
                    "kill_share_a_ci95": [
                        kill_ci["share_a_ci95_low"],
                        kill_ci["share_a_ci95_high"],
                    ],
                    "per_world_norm_mass_a": [round(float(x), 6) for x in norm_mass_i.tolist()],
                    "per_world_norm_mass_b": [round(float(x), 6) for x in norm_mass_j.tolist()],
                }
            )

    total_agent_steps = int(e_cnt * n_cnt * total_ticks)
    return {
        "schema": V3_ARENA_EVAL_SCHEMA,
        "namespace": V3_PPO_NAMESPACE,
        "mode": "head-to-head",
        "code_commit": resolve_code_commit(),
        "seed": int(seed),
        "greedy": bool(greedy),
        "eval_config": {
            "mode": "head-to-head",
            "num_policies": p_cnt,
            "num_envs": int(num_envs),
            "num_snakes": int(n_cnt),
            "arena_radius": float(game_cfg.arena_radius),
            "burnin_ticks": int(burnin_ticks),
            "window_ticks": int(window_ticks),
            "total_ticks": int(total_ticks),
            "mass_bin_ticks": int(mass_bin_ticks),
            "bootstrap_samples": int(bootstrap_samples),
            "deterministic": bool(deterministic),
            "device": str(dev),
            "seat_rotation": "(slot + world_idx) % num_policies",
            **({"eval_world": dict(eval_world)} if eval_world is not None else {}),
        },
        "policies": [pol.provenance_dict(policy_index=i) for i, pol in enumerate(policies)],
        "per_policy": per_policy_summary,
        "kill_matrix": {
            "columns": col_names,
            "victim_by_killer": victim_by_killer,
            "killer_by_victim": killer_by_victim,
        },
        "mass_share_over_time": mass_over_time,
        "pairwise": pairwise_summaries,
        "throughput": {
            "wall_seconds": round(wall_seconds, 4),
            "total_world_ticks": int(e_cnt * total_ticks),
            "total_agent_steps": total_agent_steps,
            "world_ticks_per_sec": round((e_cnt * total_ticks) / max(1e-9, wall_seconds), 2),
            "agent_steps_per_sec": round(total_agent_steps / max(1e-9, wall_seconds), 2),
        },
    }


@torch.no_grad()
def _evaluate_pairs_batched(
    policies: Sequence[LoadedEvalPolicy],
    batch_pairs: Sequence[tuple[int, int]],
    *,
    num_envs: int,
    burnin_ticks: int,
    window_ticks: int,
    mass_bin_ticks: int,
    greedy: bool,
    seed: int,
    bootstrap_samples: int,
    deterministic: bool,
    should_stop: Callable[[], bool] | None = None,
    arena_radius: float | None = None,
    num_snakes: int | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Run ``len(batch_pairs)`` 2-policy matches simultaneously in one batched ``GameV3Sim``.

    Pair ``b`` owns worlds ``[b * num_envs, (b + 1) * num_envs)`` with identical per-pair world
    seeds and independent per-(pair, side) RNG streams, while batching each unique policy's
    network forward across every world it plays in during that tick.
    """
    b_cnt = len(batch_pairs)
    if b_cnt < 1:
        return [], 0.0
    w_cnt = int(num_envs)
    if w_cnt < 2 or w_cnt % 2 != 0:
        raise ValueError(
            f"Round-robin num_envs per pair ({w_cnt}) must be an even integer >= 2 "
            "so cyclic seat rotation (slot + world) % 2 cancels spawn-slot bias"
        )
    if burnin_ticks < 0:
        raise ValueError(f"burnin_ticks must be >= 0, got {burnin_ticks}")
    if window_ticks < 1:
        raise ValueError(f"window_ticks must be >= 1, got {window_ticks}")
    if mass_bin_ticks < 1:
        raise ValueError(f"mass_bin_ticks must be >= 1, got {mass_bin_ticks}")

    game_cfg = validate_compatible_policies(
        policies, arena_radius=arena_radius, num_snakes=num_snakes
    )
    dev = next(policies[0].model.parameters()).device
    for pol in policies:
        pol.model.eval()

    total_ticks = int(burnin_ticks) + int(window_ticks)
    num_ts_bins = max(1, int(math.ceil(total_ticks / float(mass_bin_ticks))))
    e_total = b_cnt * w_cnt

    t_wall0 = time.perf_counter()
    with preserve_rng_state():
        if dev.type == "cpu" and deterministic:
            configure_determinism(True)
        seed_everything(int(seed))

        pair_world_seeds = derive_world_seeds(int(seed), w_cnt, stream_id=701)
        all_world_seeds = pair_world_seeds * b_cnt
        sim = GameV3Sim(game_cfg, num_envs=e_total, device=dev, seeds=all_world_seeds)
        n_cnt = sim.N

        single_seat_side = build_rotated_seat_assignment(w_cnt, n_cnt, 2, device=dev)
        seats_per_world_single_np = (
            torch.stack([(single_seat_side == side).sum(dim=1) for side in range(2)], dim=1)
            .cpu()
            .numpy()
        )
        single_flat = single_seat_side.reshape(-1)
        local_f0 = torch.nonzero(single_flat == 0, as_tuple=False).squeeze(1)
        local_f1 = torch.nonzero(single_flat == 1, as_tuple=False).squeeze(1)
        local_seat_side = single_seat_side.repeat(b_cnt, 1)

        occurrences_by_pol: dict[int, list[tuple[torch.Tensor, torch.Generator | None]]] = {}
        for b_idx, (pol_i, pol_j) in enumerate(batch_pairs):
            base_flat = b_idx * w_cnt * n_cnt
            gen_0 = _make_action_generator(dev, int(seed) ^ (0x9E37_79B9 * 1))
            gen_1 = _make_action_generator(dev, int(seed) ^ (0x9E37_79B9 * 2))
            occurrences_by_pol.setdefault(pol_i, []).append((base_flat + local_f0, gen_0))
            occurrences_by_pol.setdefault(pol_j, []).append((base_flat + local_f1, gen_1))

        active_pol_plans: list[
            tuple[int, torch.Tensor, list[tuple[int, int, torch.Generator | None]]]
        ] = []
        for pol_idx in sorted(occurrences_by_pol.keys()):
            occ_list = occurrences_by_pol[pol_idx]
            cat_idx = torch.cat([f_idx for f_idx, _ in occ_list], dim=0)
            slices: list[tuple[int, int, torch.Generator | None]] = []
            cursor = 0
            for f_idx, gen_bs in occ_list:
                nxt = cursor + int(f_idx.shape[0])
                slices.append((cursor, nxt, gen_bs))
                cursor = nxt
            active_pol_plans.append((pol_idx, cat_idx, slices))

        unique_rr_layouts = list(
            dict.fromkeys(policies[pol_idx].obs_layout for pol_idx, _, _ in active_pol_plans)
        )
        rr_obs_by_layout: dict[ObsLayout, ObservationBatch] = {}
        for rr_lay in unique_rr_layouts:
            rr_obs = allocate_obs_batch(sim, obs_config=rr_lay.obs_config)
            assert_obs_batch_matches_layout(
                ObservationBatch(
                    raster_s1=rr_obs.raster_s1.flatten(0, 1),
                    raster_s4=rr_obs.raster_s4.flatten(0, 1),
                    raster_s16=rr_obs.raster_s16.flatten(0, 1),
                    scalars=rr_obs.scalars.flatten(0, 1),
                    action_mask=rr_obs.action_mask.flatten(0, 1),
                ),
                rr_lay,
                batch_rows=e_total * n_cnt,
                context="arena_eval.round_robin_batched",
            )
            rr_obs_by_layout[rr_lay] = rr_obs

        # Device accumulators across all B * W worlds (zero host syncs inside loop)
        ts_mass_bp = torch.zeros((b_cnt, num_ts_bins, 2), dtype=torch.int64, device=dev)
        ts_ticks = np.zeros((num_ts_bins,), dtype=np.int64)

        win_mass_ep = torch.zeros((e_total, 2), dtype=torch.int64, device=dev)
        win_steps_ep = torch.zeros((e_total, 2), dtype=torch.int64, device=dev)
        win_kills_ep = torch.zeros((e_total, 2), dtype=torch.int64, device=dev)
        win_deaths_ep = torch.zeros((e_total, 2), dtype=torch.int64, device=dev)
        win_boost_ep = torch.zeros((e_total, 2), dtype=torch.int64, device=dev)
        win_eaten_ep = torch.zeros((e_total, 2), dtype=torch.int64, device=dev)
        win_shed_ep = torch.zeros((e_total, 2), dtype=torch.int64, device=dev)

        kill_cols = 4
        world_kill_mat_1d = torch.zeros((e_total * 2 * kill_cols,), dtype=torch.int64, device=dev)
        world_ids_en = torch.arange(e_total, dtype=torch.int64, device=dev)[:, None].expand(
            e_total, n_cnt
        )
        pair_ids_en = torch.div(world_ids_en, w_cnt, rounding_mode="floor")
        death_causes_bpc_1d = torch.zeros((b_cnt * 2 * 4,), dtype=torch.int64, device=dev)

        world_actions_flat = torch.empty((e_total * n_cnt,), dtype=torch.long, device=dev)
        last_progress_mono = time.perf_counter()

        for tick in range(total_ticks):
            if should_stop is not None and should_stop():
                raise StopRequestedError(
                    f"Stop requested during batched round-robin ({b_cnt} pairs) at tick {tick}"
                )
            now_mono = time.perf_counter()
            if (now_mono - last_progress_mono) >= 90.0:
                phase_stamp(
                    "arena_eval_rr_batch",
                    "PROGRESS",
                    pairs_in_batch=b_cnt,
                    worlds=e_total,
                    tick=tick,
                    total_ticks=total_ticks,
                    elapsed_sec=round(now_mono - t_wall0, 2),
                )
                last_progress_mono = now_mono

            for rr_obs in rr_obs_by_layout.values():
                build_obs(sim, out=rr_obs)

            for pol_idx, pol_flat_idx, pol_slices in active_pol_plans:
                pol = policies[pol_idx]
                pol_obs = rr_obs_by_layout[pol.obs_layout]
                r1 = pol_obs.raster_s1.flatten(0, 1)
                r4 = pol_obs.raster_s4.flatten(0, 1)
                r16 = pol_obs.raster_s16.flatten(0, 1)
                sc = pol_obs.scalars.flatten(0, 1)
                am = pol_obs.action_mask.flatten(0, 1)
                m_logits, probs = _batched_policy_logits_and_probs(
                    pol,
                    r1.index_select(0, pol_flat_idx),
                    r4.index_select(0, pol_flat_idx),
                    r16.index_select(0, pol_flat_idx),
                    sc.index_select(0, pol_flat_idx),
                    am.index_select(0, pol_flat_idx),
                    greedy=bool(greedy),
                )
                if greedy:
                    acts_pol = m_logits.argmax(dim=-1)
                else:
                    assert probs is not None
                    acts_pol = torch.empty(
                        (int(pol_flat_idx.shape[0]),), dtype=torch.long, device=dev
                    )
                    for sl_start, sl_end, gen_bs in pol_slices:
                        acts_pol[sl_start:sl_end] = _sample_actions_from_probs_chunked(
                            probs[sl_start:sl_end],
                            actor_chunk_learners=pol.actor_chunk_learners,
                            generator=gen_bs,
                        )
                world_actions_flat.index_copy_(0, pol_flat_idx, acts_pol)

            world_actions = world_actions_flat.view(e_total, n_cnt)
            acted_es = sim.alive & (~sim.truncated_pending)
            pre_len = sim.length.clone()
            pre_boost_ticks = sim.boost_ticks.clone()

            in_window = tick >= int(burnin_ticks)
            if in_window:
                pre_hx = sim.head_pos[:, :, 0].clone()
                pre_hy = sim.head_pos[:, :, 1].clone()
                pre_theta = sim.theta.clone()
                pre_accum = sim.dist_accum_fp.clone()

            live_len_i64 = torch.where(
                acted_es, pre_len.to(torch.int64), torch.zeros_like(local_seat_side)
            )
            wp_mass_tick = torch.zeros((e_total, 2), dtype=torch.int64, device=dev)
            wp_mass_tick.scatter_add_(1, local_seat_side, live_len_i64)

            ts_idx = min(num_ts_bins - 1, tick // int(mass_bin_ticks))
            ts_mass_bp[:, ts_idx, :] += wp_mass_tick.view(b_cnt, w_cnt, 2).sum(dim=1)
            ts_ticks[ts_idx] += 1

            info = sim.step(world_actions)

            if in_window:
                win_mass_ep += wp_mass_tick
                win_steps_ep.scatter_add_(1, local_seat_side, acted_es.to(torch.int64))
                died_es = acted_es & info.died
                win_deaths_ep.scatter_add_(1, local_seat_side, died_es.to(torch.int64))
                win_kills_ep.scatter_add_(1, local_seat_side, info.kill_credit.to(torch.int64))

                boosting_es = (
                    acted_es
                    & (world_actions >= NUM_TURN_LEVELS)
                    & (pre_len > int(sim.cfg.min_boost_length))
                )
                inc_bt = torch.where(boosting_es, pre_boost_ticks + 1, pre_boost_ticks)
                shed_es = boosting_es & (inc_bt >= int(sim.cfg.boost_shed_ticks))
                win_boost_ep.scatter_add_(1, local_seat_side, boosting_es.to(torch.int64))
                win_shed_ep.scatter_add_(
                    1, local_seat_side, shed_es.to(torch.int64) * int(sim.cfg.boost_shed_mass)
                )
                win_eaten_ep.scatter_add_(1, local_seat_side, info.mass_eaten.to(torch.int64))

                ks = info.killer_id
                killer_side = local_seat_side.gather(1, ks.clamp(0, n_cnt - 1).to(torch.int64))
                killer_col = torch.where(
                    ks >= 0,
                    killer_side,
                    torch.full_like(local_seat_side, 2),
                )
                flat_km_key = (
                    world_ids_en * (2 * kill_cols) + local_seat_side * kill_cols + killer_col
                ).reshape(-1)
                world_kill_mat_1d.index_put_(
                    (flat_km_key,),
                    died_es.reshape(-1).to(torch.int64),
                    accumulate=True,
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
                valid_c = causes >= 0
                c_key = (pair_ids_en * 8 + local_seat_side * 4 + causes.clamp_min(0)).reshape(-1)
                death_causes_bpc_1d.index_put_(
                    (c_key,), valid_c.reshape(-1).to(torch.int64), accumulate=True
                )

        synchronize_device(dev)
        batch_wall_seconds = time.perf_counter() - t_wall0

    ts_mass_bp_np = ts_mass_bp.cpu().numpy()
    win_mass_all = win_mass_ep.view(b_cnt, w_cnt, 2).cpu().numpy()
    win_steps_all = win_steps_ep.view(b_cnt, w_cnt, 2).cpu().numpy()
    win_kills_all = win_kills_ep.view(b_cnt, w_cnt, 2).cpu().numpy()
    win_deaths_all = win_deaths_ep.view(b_cnt, w_cnt, 2).cpu().numpy()
    win_boost_all = win_boost_ep.view(b_cnt, w_cnt, 2).cpu().numpy()
    win_eaten_all = win_eaten_ep.view(b_cnt, w_cnt, 2).cpu().numpy()
    win_shed_all = win_shed_ep.view(b_cnt, w_cnt, 2).cpu().numpy()
    world_kill_all = world_kill_mat_1d.view(b_cnt, w_cnt, 2, kill_cols).cpu().numpy()
    death_causes_all = death_causes_bpc_1d.view(b_cnt, 2, 4).cpu().numpy()

    per_pair_wall = batch_wall_seconds / float(max(1, b_cnt))
    h2h_list: list[dict[str, Any]] = []
    for b_idx, (pol_i, pol_j) in enumerate(batch_pairs):
        h2h_list.append(
            _finalize_head_to_head_result(
                policies=[policies[pol_i], policies[pol_j]],
                game_cfg=game_cfg,
                dev=dev,
                num_envs=w_cnt,
                burnin_ticks=int(burnin_ticks),
                window_ticks=int(window_ticks),
                mass_bin_ticks=int(mass_bin_ticks),
                greedy=bool(greedy),
                seed=int(seed),
                bootstrap_samples=int(bootstrap_samples),
                deterministic=bool(deterministic),
                wall_seconds=per_pair_wall,
                eval_world=eval_world_record(arena_radius, num_snakes),
                seats_per_world_np=seats_per_world_single_np,
                ts_mass_np=ts_mass_bp_np[b_idx],
                ts_ticks=ts_ticks,
                win_mass_np=win_mass_all[b_idx],
                win_steps_np=win_steps_all[b_idx],
                win_kills_np=win_kills_all[b_idx],
                win_deaths_np=win_deaths_all[b_idx],
                win_boost_np=win_boost_all[b_idx],
                win_eaten_np=win_eaten_all[b_idx],
                win_shed_np=win_shed_all[b_idx],
                world_kill_mat_np=world_kill_all[b_idx],
                death_causes_np=death_causes_all[b_idx],
            )
        )
    return h2h_list, batch_wall_seconds


def evaluate_round_robin(
    policies: Sequence[LoadedEvalPolicy],
    *,
    num_envs: int = DEFAULT_H2H_NUM_ENVS,
    burnin_ticks: int = DEFAULT_H2H_BURNIN_TICKS,
    window_ticks: int = DEFAULT_H2H_WINDOW_TICKS,
    mass_bin_ticks: int = DEFAULT_H2H_MASS_BIN_TICKS,
    greedy: bool = False,
    seed: int = DEFAULT_EVAL_SEED,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bt_prior_wins: float = DEFAULT_BT_PRIOR_WINS,
    deterministic: bool = True,
    batched: bool = True,
    max_pairs_per_batch: int | None = None,
    vram_budget_bytes: int | None = None,
    output_dir: Path | None = None,
    verified_pair_paths: Mapping[str, Path] | None = None,
    max_wall_seconds: float | None = None,
    should_stop: Callable[[], bool] | None = None,
    arena_radius: float | None = None,
    num_snakes: int | None = None,
) -> dict[str, Any]:
    """Play every unordered pair of ``policies`` (batched in one simulator by default).

    ``arena_radius`` / ``num_snakes`` choose the eval world as in :func:`evaluate_head_to_head`;
    a chosen world is part of the pair reuse key.

    Ranks policies primarily by mean pairwise mass share (with synchronous paired world-bootstrap
    95% CIs) and reports regularized Bradley-Terry Elo on per-world wins as a secondary column.
    """
    m_cnt = len(policies)
    if m_cnt < 2:
        raise ValueError(f"Round-robin requires >= 2 policies, got {m_cnt}")
    if int(num_envs) < 2 or int(num_envs) % 2 != 0:
        raise ValueError(
            f"num_envs ({num_envs}) must be a multiple of 2 in round-robin "
            "so cyclic seat rotation (slot + world) % 2 cancels spawn-slot bias"
        )
    if max_pairs_per_batch is not None and int(max_pairs_per_batch) < 1:
        raise ValueError(f"max_pairs_per_batch must be >= 1, got {max_pairs_per_batch}")
    game_cfg = validate_compatible_policies(
        policies, arena_radius=arena_radius, num_snakes=num_snakes
    )
    eval_world = eval_world_record(arena_radius, num_snakes)
    dev = next(policies[0].model.parameters()).device
    labels = [p.label for p in policies]

    t_start = time.perf_counter()
    pairs_dir = (Path(output_dir) / "pairs") if output_dir is not None else None
    if pairs_dir is not None:
        pairs_dir.mkdir(parents=True, exist_ok=True)

    all_pairs: list[tuple[int, int]] = [(i, j) for i in range(m_cnt) for j in range(i + 1, m_cnt)]
    total_pairs = len(all_pairs)
    reused_pairs: list[str] = []
    h2h_by_pair: dict[tuple[int, int], dict[str, Any]] = {}
    pending_pairs: list[tuple[int, int]] = []

    for i, j in all_pairs:
        unit_id = f"pair_{i:02d}_{j:02d}"
        expected_key = build_pair_reuse_key(
            num_envs=int(num_envs),
            burnin_ticks=int(burnin_ticks),
            window_ticks=int(window_ticks),
            greedy=bool(greedy),
            seed=int(seed),
            policy_a_sha256=policies[i].source_checkpoint_sha256,
            policy_b_sha256=policies[j].source_checkpoint_sha256,
            eval_world=eval_world,
        )
        loaded_unit: dict[str, Any] | None = None
        if verified_pair_paths and unit_id in verified_pair_paths:
            vp = Path(verified_pair_paths[unit_id])
            verify_completed_artifact(vp)
            loaded_unit = json.loads(vp.read_text(encoding="utf-8"))
        elif (
            pairs_dir is not None
            and (pairs_dir / f"{unit_id}.json").is_file()
            and (pairs_dir / f"{unit_id}.json.complete").is_file()
        ):
            vp = pairs_dir / f"{unit_id}.json"
            verify_completed_artifact(vp)
            loaded_unit = json.loads(vp.read_text(encoding="utf-8"))

        if loaded_unit is not None:
            validate_pair_unit_reuse(unit_id, loaded_unit, expected_key)
            reused_pairs.append(unit_id)
            h2h_by_pair[(i, j)] = loaded_unit["match"]
        else:
            pending_pairs.append((i, j))

    def _coop_stop() -> bool:
        """Return True on an external stop request or once ``max_wall_seconds`` has elapsed."""
        if should_stop is not None and should_stop():
            return True
        if max_wall_seconds is not None:
            return (time.perf_counter() - t_start) >= float(max_wall_seconds)
        return False

    def _export_pair_unit(i: int, j: int, h2h_payload: dict[str, Any]) -> None:
        """Write the create-only ``pairs/pair_II_JJ.json`` unit for pair ``(i, j)``, if enabled."""
        if pairs_dir is None:
            return
        unit_id = f"pair_{i:02d}_{j:02d}"
        unit_file = pairs_dir / f"{unit_id}.json"
        if not artifact_or_sidecar_exists(unit_file):
            write_create_only_json(
                unit_file,
                {
                    "schema": V3_ARENA_EVAL_PAIR_SCHEMA,
                    "unit_id": unit_id,
                    "pair_indices": [i, j],
                    "seed": int(seed),
                    "reuse_key": build_pair_reuse_key(
                        num_envs=int(num_envs),
                        burnin_ticks=int(burnin_ticks),
                        window_ticks=int(window_ticks),
                        greedy=bool(greedy),
                        seed=int(seed),
                        policy_a_sha256=policies[i].source_checkpoint_sha256,
                        policy_b_sha256=policies[j].source_checkpoint_sha256,
                        eval_world=eval_world,
                    ),
                    "policies": h2h_payload["policies"],
                    "match": h2h_payload,
                },
            )

    net_sizes_all: list[NetSize] = [p.net_size for p in policies]
    eff_amp = any(bool(p.model.cfg.use_bf16_autocast) for p in policies) and dev.type == "cuda"
    if not batched:
        eff_pairs_per_batch = 1
    elif pending_pairs:
        if vram_budget_bytes is not None or dev.type == "cuda":
            if vram_budget_bytes is not None:
                eff_budget = int(vram_budget_bytes)
            else:
                total_vram = int(torch.cuda.get_device_properties(dev).total_memory)
                eff_budget = int(total_vram * 0.92)
            eff_pairs_per_batch, _ = select_pairs_per_batch(
                game_cfg=game_cfg,
                net_sizes=net_sizes_all,
                num_envs_per_pair=int(num_envs),
                total_pairs_to_run=len(pending_pairs),
                vram_budget_bytes=eff_budget,
                amp=eff_amp,
                max_pairs_override=max_pairs_per_batch,
                gpu_label=str(dev),
            )
        elif max_pairs_per_batch is not None:
            eff_pairs_per_batch = min(len(pending_pairs), int(max_pairs_per_batch))
        else:
            eff_pairs_per_batch = len(pending_pairs)
    else:
        eff_pairs_per_batch = (
            int(max_pairs_per_batch) if max_pairs_per_batch is not None else max(1, total_pairs)
        )

    batches_executed = 0
    sim_compute_wall_sec = 0.0
    if pending_pairs:
        if batched:
            total_batches = int(math.ceil(len(pending_pairs) / float(eff_pairs_per_batch)))
            for b_ord, start_idx in enumerate(
                range(0, len(pending_pairs), eff_pairs_per_batch), start=1
            ):
                batch_slice = pending_pairs[start_idx : start_idx + eff_pairs_per_batch]
                first_uid = f"pair_{batch_slice[0][0]:02d}_{batch_slice[0][1]:02d}"
                if should_stop is not None and should_stop():
                    raise StopRequestedError(
                        f"Stop requested before round-robin batch {b_ord}/{total_batches} "
                        f"({first_uid})"
                    )
                if (
                    max_wall_seconds is not None
                    and (time.perf_counter() - t_start) >= max_wall_seconds
                ):
                    raise StopRequestedError(
                        f"Wall guard ({max_wall_seconds:.1f}s) reached before batch "
                        f"{b_ord}/{total_batches} "
                        f"({len(h2h_by_pair)}/{total_pairs} pairs completed)"
                    )
                phase_stamp(
                    "arena_eval_round_robin",
                    "BATCH_START",
                    batch_ordinal=b_ord,
                    total_batches=total_batches,
                    pairs_in_batch=len(batch_slice),
                    worlds_in_batch=len(batch_slice) * int(num_envs),
                )
                batch_h2h, batch_wall = _evaluate_pairs_batched(
                    policies,
                    batch_slice,
                    num_envs=num_envs,
                    burnin_ticks=burnin_ticks,
                    window_ticks=window_ticks,
                    mass_bin_ticks=mass_bin_ticks,
                    greedy=greedy,
                    seed=seed,
                    bootstrap_samples=bootstrap_samples,
                    deterministic=deterministic,
                    should_stop=_coop_stop,
                    arena_radius=arena_radius,
                    num_snakes=num_snakes,
                )
                batches_executed += 1
                sim_compute_wall_sec += batch_wall
                for (i, j), h2h_item in zip(batch_slice, batch_h2h):
                    h2h_by_pair[(i, j)] = h2h_item
                    _export_pair_unit(i, j, h2h_item)
        else:
            for p_ord, (i, j) in enumerate(pending_pairs, start=1):
                unit_id = f"pair_{i:02d}_{j:02d}"
                if should_stop is not None and should_stop():
                    raise StopRequestedError(f"Stop requested before round-robin {unit_id}")
                if (
                    max_wall_seconds is not None
                    and (time.perf_counter() - t_start) >= max_wall_seconds
                ):
                    raise StopRequestedError(
                        f"Wall guard ({max_wall_seconds:.1f}s) reached before {unit_id} "
                        f"({len(h2h_by_pair)}/{total_pairs} pairs completed)"
                    )
                phase_stamp(
                    "arena_eval_round_robin",
                    "PAIR_START",
                    pair_ordinal=p_ord,
                    pending_pairs=len(pending_pairs),
                    pair=f"{labels[i]} vs {labels[j]}",
                )
                h2h_item = evaluate_head_to_head(
                    [policies[i], policies[j]],
                    num_envs=num_envs,
                    burnin_ticks=burnin_ticks,
                    window_ticks=window_ticks,
                    mass_bin_ticks=mass_bin_ticks,
                    greedy=greedy,
                    seed=seed,
                    bootstrap_samples=bootstrap_samples,
                    deterministic=deterministic,
                    should_stop=_coop_stop,
                    arena_radius=arena_radius,
                    num_snakes=num_snakes,
                )
                batches_executed += 1
                sim_compute_wall_sec += float(h2h_item["throughput"]["wall_seconds"])
                h2h_by_pair[(i, j)] = h2h_item
                _export_pair_unit(i, j, h2h_item)

    pair_results: list[dict[str, Any]] = []
    wins_mat = np.zeros((m_cnt, m_cnt), dtype=np.float64)
    games_mat = np.zeros((m_cnt, m_cnt), dtype=np.float64)
    mass_share_mat = np.full((m_cnt, m_cnt), np.nan, dtype=np.float64)
    per_world_wins_dict: dict[tuple[int, int], np.ndarray] = {}
    per_world_norm_mass_dict: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    agg_steps = np.zeros((m_cnt,), dtype=np.int64)
    agg_mass_sum = np.zeros((m_cnt,), dtype=np.float64)
    agg_kills = np.zeros((m_cnt,), dtype=np.int64)
    agg_deaths = np.zeros((m_cnt,), dtype=np.int64)
    agg_net_kill_bal = np.zeros((m_cnt,), dtype=np.int64)
    pair_shares_list: list[list[float]] = [[] for _ in range(m_cnt)]

    for i, j in all_pairs:
        unit_id = f"pair_{i:02d}_{j:02d}"
        h2h = h2h_by_pair[(i, j)]
        pw = dict(h2h["pairwise"][0])
        if "mass_share_ci95_half_width" not in pw:
            ci_s = pw["mass_share_a_ci95"]
            hw = 0.5 * (float(ci_s[1]) - float(ci_s[0]))
            pw["mass_share_ci95_half_width"] = round(hw, 6)
            pw["mass_share_diff_ci95_half_width"] = round(2.0 * hw, 6)
        pair_results.append(
            {
                "unit_id": unit_id,
                "i": i,
                "j": j,
                **pw,
                "wall_seconds": h2h["throughput"]["wall_seconds"],
            }
        )

        e_w = int(pw["num_worlds"])
        w_ij = float(pw["world_mass_wins_a"])
        wins_mat[i, j] = w_ij
        wins_mat[j, i] = float(e_w) - w_ij
        games_mat[i, j] = float(e_w)
        games_mat[j, i] = float(e_w)

        sh_i = float(pw["mass_share_a"])
        mass_share_mat[i, j] = sh_i
        mass_share_mat[j, i] = 1.0 - sh_i
        pair_shares_list[i].append(sh_i)
        pair_shares_list[j].append(1.0 - sh_i)

        ma = np.asarray(pw["per_world_norm_mass_a"], dtype=np.float64)
        mb = np.asarray(pw["per_world_norm_mass_b"], dtype=np.float64)
        per_world_norm_mass_dict[(i, j)] = (ma, mb)
        per_world_wins_dict[(i, j)] = np.where(ma > mb, 1.0, np.where(ma == mb, 0.5, 0.0))

        p0, p1 = h2h["per_policy"][0], h2h["per_policy"][1]
        agg_steps[i] += int(p0["acted_steps"])
        agg_steps[j] += int(p1["acted_steps"])
        agg_mass_sum[i] += float(p0["time_averaged_length"]) * int(p0["acted_steps"])
        agg_mass_sum[j] += float(p1["time_averaged_length"]) * int(p1["acted_steps"])
        agg_kills[i] += int(p0["kills"])
        agg_kills[j] += int(p1["kills"])
        agg_deaths[i] += int(p0["deaths"])
        agg_deaths[j] += int(p1["deaths"])
        bal = int(pw["kill_balance_a_minus_b"])
        agg_net_kill_bal[i] += bal
        agg_net_kill_bal[j] -= bal

    mean_share_pt = np.array(
        [float(np.mean(pair_shares_list[p_i])) for p_i in range(m_cnt)], dtype=np.float64
    )
    elo_pt = fit_bradley_terry_elo(wins_mat, games_mat, prior_wins=bt_prior_wins)

    # Synchronous paired world-bootstrap 95% CIs for BOTH headline Mean Pairwise Mass Share and
    # BT Elo
    e_worlds = int(num_envs)
    if e_worlds > 1 and int(bootstrap_samples) > 0:
        rng = np.random.Generator(
            np.random.PCG64((int(seed) ^ 0xA5A5_5A5A) & 0xFFFF_FFFF_FFFF_FFFF)
        )
        bs_mean_shares = np.zeros((int(bootstrap_samples), m_cnt), dtype=np.float64)
        bs_elos = np.empty((int(bootstrap_samples), m_cnt), dtype=np.float64)
        denom_opp = float(max(1, m_cnt - 1))
        for b_idx in range(int(bootstrap_samples)):
            w_sample = rng.integers(0, e_worlds, size=(e_worlds,))
            bs_w = np.zeros((m_cnt, m_cnt), dtype=np.float64)
            for (i, j), w_vec in per_world_wins_dict.items():
                s_ij = float(w_vec[w_sample].sum())
                bs_w[i, j] = s_ij
                bs_w[j, i] = float(e_worlds) - s_ij
                ma, mb = per_world_norm_mass_dict[(i, j)]
                sa = float(ma[w_sample].sum())
                sb = float(mb[w_sample].sum())
                sh_ij = sa / (sa + sb) if (sa + sb) > 0.0 else 0.5
                bs_mean_shares[b_idx, i] += sh_ij
                bs_mean_shares[b_idx, j] += 1.0 - sh_ij
            bs_mean_shares[b_idx] /= denom_opp
            bs_elos[b_idx] = fit_bradley_terry_elo(bs_w, games_mat, prior_wins=bt_prior_wins)
        share_lo = np.percentile(bs_mean_shares, 2.5, axis=0)
        share_hi = np.percentile(bs_mean_shares, 97.5, axis=0)
        elo_lo = np.percentile(bs_elos, 2.5, axis=0)
        elo_hi = np.percentile(bs_elos, 97.5, axis=0)
    else:
        share_lo = mean_share_pt.copy()
        share_hi = mean_share_pt.copy()
        elo_lo = elo_pt.copy()
        elo_hi = elo_pt.copy()

    # Headline ranking by Mean Pairwise Mass Share descending (tie-break by BT Elo, then
    # policy_index)
    order = sorted(
        range(m_cnt),
        key=lambda p_i: (-round(float(mean_share_pt[p_i]), 9), -float(elo_pt[p_i]), p_i),
    )
    standings: list[dict[str, Any]] = []
    for rank_idx, p_i in enumerate(order, start=1):
        tot_w = float(wins_mat[p_i].sum())
        tot_g = float(games_mat[p_i].sum())
        steps_i = int(agg_steps[p_i])
        d1k = max(1, steps_i) / 1000.0
        sh_lo_i = round(float(share_lo[p_i]), 6)
        sh_hi_i = round(float(share_hi[p_i]), 6)
        standings.append(
            {
                "rank": rank_idx,
                "policy_index": p_i,
                "label": labels[p_i],
                "net_size": policies[p_i].net_size,
                "mean_pairwise_mass_share": round(float(mean_share_pt[p_i]), 6),
                "mean_pairwise_mass_share_ci95": [sh_lo_i, sh_hi_i],
                "mean_pairwise_mass_share_ci95_half_width": round(0.5 * (sh_hi_i - sh_lo_i), 6),
                "elo": round(float(elo_pt[p_i]), 2),
                "elo_ci95": [round(float(elo_lo[p_i]), 2), round(float(elo_hi[p_i]), 2)],
                "world_wins": round(tot_w, 1),
                "world_games": int(tot_g),
                "world_win_rate": round(tot_w / max(1.0, tot_g), 6),
                "time_averaged_length": round(agg_mass_sum[p_i] / max(1, steps_i), 4),
                "kills_per_1k_agent_steps": round(int(agg_kills[p_i]) / d1k, 4),
                "deaths_per_1k_agent_steps": round(int(agg_deaths[p_i]) / d1k, 4),
                "net_kill_balance": int(agg_net_kill_bal[p_i]),
            }
        )

    wall_total = time.perf_counter() - t_start
    ticks_per_pair = int(burnin_ticks) + int(window_ticks)
    total_sim_ticks_executed = int(batches_executed * ticks_per_pair)
    total_steps_all = int(total_pairs * num_envs * game_cfg.num_snakes * ticks_per_pair)
    pairwise_mass_grid = {
        labels[i]: {
            labels[j]: (None if i == j else round(float(mass_share_mat[i, j]), 6))
            for j in range(m_cnt)
        }
        for i in range(m_cnt)
    }

    return {
        "schema": V3_ARENA_EVAL_SCHEMA,
        "namespace": V3_PPO_NAMESPACE,
        "mode": "round-robin",
        "code_commit": resolve_code_commit(),
        "seed": int(seed),
        "greedy": bool(greedy),
        "primary_ranking_metric": "mean_pairwise_mass_share",
        "rating_model": (
            "Headline ranking: mean pairwise mass share with synchronous paired world-bootstrap "
            "95% CIs. Secondary column: regularized Bradley-Terry Elo on per-world mass-share "
            "wins "
            f"(prior_wins={bt_prior_wins}; secondary only because per-world win counts saturate "
            "under sweeps when world-to-world mass-share spread is ~0.5%)."
        ),
        "eval_config": {
            "mode": "round-robin",
            "num_policies": m_cnt,
            "num_pairs": total_pairs,
            "num_envs": int(num_envs),
            "num_snakes": int(game_cfg.num_snakes),
            "arena_radius": float(game_cfg.arena_radius),
            "burnin_ticks": int(burnin_ticks),
            "window_ticks": int(window_ticks),
            "mass_bin_ticks": int(mass_bin_ticks),
            "bootstrap_samples": int(bootstrap_samples),
            "bt_prior_wins": float(bt_prior_wins),
            "deterministic": bool(deterministic),
            "batched_pairs": bool(batched),
            "pairs_per_batch": int(eff_pairs_per_batch),
            "device": str(dev),
            **({"eval_world": dict(eval_world)} if eval_world is not None else {}),
        },
        "policies": [pol.provenance_dict(policy_index=i) for i, pol in enumerate(policies)],
        "standings": standings,
        "pairwise_mass_share_matrix": pairwise_mass_grid,
        "pairs": pair_results,
        "reused_pair_units": reused_pairs,
        "throughput": {
            "wall_seconds": round(wall_total, 4),
            "sim_compute_wall_seconds": round(sim_compute_wall_sec, 4),
            "total_pairs": total_pairs,
            "reused_pairs": len(reused_pairs),
            "computed_pairs": total_pairs - len(reused_pairs),
            "batches_executed": batches_executed,
            "total_sim_ticks_executed": total_sim_ticks_executed,
            "ms_per_sim_tick": (
                round(1000.0 * sim_compute_wall_sec / float(total_sim_ticks_executed), 4)
                if total_sim_ticks_executed > 0
                else 0.0
            ),
            "nominal_total_agent_steps": total_steps_all,
        },
    }
