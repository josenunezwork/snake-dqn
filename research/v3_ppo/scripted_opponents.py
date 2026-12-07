"""Stronger tensorised fixed-point scripted opponents for Game V3.1 (`research/v3_ppo`).

Built on the public helpers of :mod:`research.game_v3.scripted` (and public fixed-point tables in
:mod:`research.game_v3.config`, :mod:`research.game_v3.rng`, and :mod:`research.game_v3.sim`), with
zero per-snake Python loops and zero device-to-host synchronizations:

- ``head_evader`` (:func:`head_evader_actions`): Integrates curved multi-horizon normal/boost
  trajectories with 3-point head-disc body/wall safety, obstacle-gated food/corpse valuation, and
  pairwise enemy-head ``k``-tick reachability-cone avoidance before seeking food.
- ``cut_off`` (:func:`cut_off_actions`): Stalks nearby enemy heads onto a flanking shoulder offset
  and boosts across their projected forward path whenever its boost arc crosses ``3..13`` cells
  ahead of an enemy nose with safe post-crossing clearance, while avoiding losing head-ons and
  harvesting dropped corpses.
- ``coiler`` (:func:`coiler_actions`): Grows via corpse/ambient foraging with close-range
  counter-cut defense, and once much longer than a nearby smaller snake, steers onto a tangent
  orbit around the victim's 4-point spine centroid and progressively tightens the circle.
- ``corpse_vulture`` (:func:`corpse_vulture_actions`): Patrols near large snakes and sprints to
  corpse piles, but when a rival approaches the same pile, steers and boosts perpendicular across
  the rival's approach line ("The Cross") instead of diving into the pile center.
- ``wall_pincher`` (:func:`wall_pincher_actions`): Hunts the outer arena ring, runs on the inside
  radial track of enemies caught between it and the boundary, and boosts ahead to wedge them
  outward against the wall.
- ``ambusher`` (:func:`ambusher_actions`): Giant slayer — when small with boost fuel, overtakes a
  much larger snake to an ahead-shoulder ambush perch and boost-cuts sharply across its path; when
  large or far from giants, forages evasively to consolidate mass.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from research.game_v3.config import (
    TRIG_SHIFT,
    GameV3Config,
    build_length_tables_np,
    build_trig_tables_np,
)
from research.game_v3.scripted import (
    FP_ONE,
    FP_SHIFT,
    NUM_TURN_LEVELS,
    PURPOSE_SCRIPTED,
    cardinal6_safe_actions,
    decode_occ_owner_hi,
    decode_occ_owner_lo,
    decode_occ_subtick,
    food_seeking_actions,
    random_safe_actions,
    rng_int_torch,
    step_delta_fp_torch,
)
from research.game_v3.sim import GameV3Sim

__all__ = [
    "SCRIPTED_OPPONENT_REGISTRY",
    "TACTICAL_SCRIPTED_OPPONENTS",
    "ambusher_actions",
    "cardinal6_safe_actions",
    "coiler_actions",
    "corpse_vulture_actions",
    "cut_off_actions",
    "food_seeking_actions",
    "head_evader_actions",
    "random_safe_actions",
    "scripted_multi_opponent_actions",
    "wall_pincher_actions",
]

# Incremental segment durations (ticks); cumulative horizons = (2, 4, 7, 11, 16, 22).
_ARC_SEGMENT_TICKS: tuple[int, ...] = (2, 2, 3, 4, 5, 6)
_ARC_HORIZONS: tuple[int, ...] = (2, 4, 7, 11, 16, 22)
_THREAT_HORIZONS: tuple[int, ...] = (2, 4, 7, 11, 16)
_STRIKE_HORIZONS: tuple[int, ...] = (2, 4, 7, 11)
_FAR_FOOD_EXTRA_CELLS: tuple[int, ...] = (12, 30)
_FOOD_SAMPLE_WEIGHTS: tuple[int, ...] = (110, 95, 80, 65, 50, 38, 26, 16)
_MAX_NEAREST_ENEMIES: int = 6
_MAX_CORPSE_PILES: int = 8
_INF_DIST_SQ: int = 1 << 60
_ISQRT_MAX_BIT: int = 22  # Covers x < 2^46 (coordinates <= 2000 * 1024 => r^2 < 2^44).

_STATIC_TABLES_CACHE: dict[tuple[GameV3Config, torch.device, int], dict[str, torch.Tensor]] = {}


@dataclass(frozen=True)
class _TacticalBaseFrame:
    """Shared per-tick curved-arc, food, and enemy-kinematics tensors for tactical bots."""

    tables: dict[str, torch.Tensor]
    px_n: torch.Tensor
    py_n: torch.Tensor
    th_n: torch.Tensor
    cum_c_n: torch.Tensor
    c_safe_n: torch.Tensor
    d_safe_n: torch.Tensor
    px_b: torch.Tensor
    py_b: torch.Tensor
    th_b: torch.Tensor
    cum_c_b: torch.Tensor
    c_safe_b: torch.Tensor
    d_safe_b: torch.Tensor
    food_score: torch.Tensor
    near_cor4: torch.Tensor
    wall_pen: torch.Tensor
    nn: dict[str, Any]
    threat_norm: torch.Tensor
    near_hits_norm: torch.Tensor
    threat_bst: torch.Tensor
    near_hits_bst: torch.Tensor


def _get_static_tables(sim: GameV3Sim) -> dict[str, torch.Tensor]:
    """Return cached public integer trig/length lookup tensors on ``sim.device``."""
    key = (sim.cfg, sim.device, int(sim.N))
    cached = _STATIC_TABLES_CACHE.get(key)
    if cached is not None:
        return cached

    sin_np, cos_np = build_trig_tables_np(sim.cfg.angle_steps)
    lt_np = build_length_tables_np(sim.cfg)
    n_snakes = int(sim.N)
    tables: dict[str, torch.Tensor] = {
        "sin_table": torch.as_tensor(sin_np, dtype=torch.int32, device=sim.device),
        "cos_table": torch.as_tensor(cos_np, dtype=torch.int32, device=sim.device),
        "speed_fp": torch.as_tensor(lt_np["speed_fp"], dtype=torch.int32, device=sim.device),
        "boost_speed_fp": torch.as_tensor(
            lt_np["boost_speed_fp"], dtype=torch.int32, device=sim.device
        ),
        "turn_deltas": torch.as_tensor(lt_np["turn_deltas"], dtype=torch.int32, device=sim.device),
        "turn_quantum": torch.as_tensor(
            lt_np["turn_quantum"], dtype=torch.int32, device=sim.device
        ),
        "radius_fp": torch.as_tensor(lt_np["radius_fp"], dtype=torch.int32, device=sim.device),
        "snake_ids": torch.arange(n_snakes, dtype=torch.int32, device=sim.device)[None, :],
        "eye_mask": torch.eye(n_snakes, dtype=torch.bool, device=sim.device)[None, :, :],
        "food_weights": torch.tensor(_FOOD_SAMPLE_WEIGHTS, dtype=torch.int64, device=sim.device),
        "threat_horizons": torch.tensor(_THREAT_HORIZONS, dtype=torch.int64, device=sim.device),
        "threat_cone_weights": torch.tensor(
            (3_400_000, 2_000_000, 950_000, 420_000, 160_000),
            dtype=torch.int64,
            device=sim.device,
        ),
        "threat_direct_weights": torch.tensor(
            (3_200_000, 1_800_000, 750_000, 200_000, 0),
            dtype=torch.int64,
            device=sim.device,
        ),
        "strike_horizons": torch.tensor(_STRIKE_HORIZONS, dtype=torch.int64, device=sim.device),
        "strike_weights": torch.tensor(
            (2_900_000, 2_500_000, 2_000_000, 1_450_000),
            dtype=torch.int64,
            device=sim.device,
        ),
        "tight_strike_weights": torch.tensor(
            (5_400_000, 4_600_000, 3_600_000, 2_400_000),
            dtype=torch.int64,
            device=sim.device,
        ),
        "imminent_cur_weights": torch.tensor(
            (18_000_000, 8_500_000, 2_800_000, 900_000),
            dtype=torch.int64,
            device=sim.device,
        ),
    }
    if len(_STATIC_TABLES_CACHE) >= 32:
        _STATIC_TABLES_CACHE.clear()
    _STATIC_TABLES_CACHE[key] = tables
    return tables


def _isqrt_i64(x: torch.Tensor) -> torch.Tensor:
    """Compute exact integer ``floor(sqrt(clamp_min(x, 0)))`` for ``0 <= x < 2^46`` (0 floats)."""
    rem = x.clamp(0, (1 << (2 * (_ISQRT_MAX_BIT + 1))) - 1).to(torch.int64)
    res = torch.zeros_like(rem)
    for bit in range(_ISQRT_MAX_BIT, -1, -1):
        cand = res | (1 << bit)
        res = torch.where(cand * cand <= rem, cand, res)
    return res


def _rollout_curved_arcs(
    sim: GameV3Sim,
    tables: dict[str, torch.Tensor],
    *,
    boost: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Integrate 5 curved steering arcs across 6 horizons with center + 3-point disc safety."""
    cfg = sim.cfg
    dev = sim.device
    e_cnt = int(sim.E)
    n_cnt = int(sim.N)
    h_cnt = len(_ARC_SEGMENT_TICKS)
    angle_mask = int(cfg.angle_steps - 1)

    len_i64 = sim.length.clamp(0, cfg.max_length).to(torch.int64)
    dtheta = tables["turn_deltas"][len_i64]  # (E, N, 5)
    spd_tbl = tables["boost_speed_fp"] if boost else tables["speed_fp"]
    spd_fp = spd_tbl[len_i64]  # (E, N)
    rad_fp = tables["radius_fp"][len_i64]  # (E, N)
    sin_tbl = tables["sin_table"]
    cos_tbl = tables["cos_table"]

    cur_theta = sim.theta[:, :, None].expand(e_cnt, n_cnt, NUM_TURN_LEVELS).clone()
    cur_x = sim.head_pos[:, :, 0, None].expand(e_cnt, n_cnt, NUM_TURN_LEVELS).clone()
    cur_y = sim.head_pos[:, :, 1, None].expand(e_cnt, n_cnt, NUM_TURN_LEVELS).clone()

    px_all = torch.empty((e_cnt, n_cnt, NUM_TURN_LEVELS, h_cnt), dtype=torch.int32, device=dev)
    py_all = torch.empty((e_cnt, n_cnt, NUM_TURN_LEVELS, h_cnt), dtype=torch.int32, device=dev)
    th_all = torch.empty((e_cnt, n_cnt, NUM_TURN_LEVELS, h_cnt), dtype=torch.int32, device=dev)

    for k_step, dh in enumerate(_ARC_SEGMENT_TICKS):
        mid_ang = (cur_theta + ((dtheta * dh) >> 1)) & angle_mask
        cur_theta = (cur_theta + dtheta * dh) & angle_mask
        mid_i64 = mid_ang.to(torch.int64)
        seg_dist = spd_fp[:, :, None] * dh
        cur_x = cur_x + step_delta_fp_torch(seg_dist, cos_tbl[mid_i64])
        cur_y = cur_y + step_delta_fp_torch(seg_dist, sin_tbl[mid_i64])
        px_all[:, :, :, k_step] = cur_x
        py_all[:, :, :, k_step] = cur_y
        th_all[:, :, :, k_step] = cur_theta

    margin_fp = int(round((1.75 / cfg.cell_size) * FP_ONE))
    r_eff_fp = (int(cfg.arena_radius_fp) - rad_fp - margin_fp).clamp_min(0).to(torch.int64)
    r_eff_sq = r_eff_fp * r_eff_fp
    d_sq = px_all.to(torch.int64).square() + py_all.to(torch.int64).square()
    in_arena = d_sq < r_eff_sq[:, :, None, None]

    th_i64 = th_all.to(torch.int64)
    nx_q14 = -sin_tbl[th_i64]
    ny_q14 = cos_tbl[th_i64]
    lat_fp = rad_fp[:, :, None, None]
    off_x = step_delta_fp_torch(lat_fp, nx_q14)
    off_y = step_delta_fp_torch(lat_fp, ny_q14)

    probe_x = torch.stack((px_all, px_all + off_x, px_all - off_x), dim=-1)  # (E, N, 5, H, 3)
    probe_y = torch.stack((py_all, py_all + off_y, py_all - off_y), dim=-1)

    gx = (probe_x >> FP_SHIFT) + sim.half_grid
    gy = (probe_y >> FP_SHIFT) + sim.half_grid
    in_grid = (gx >= 0) & (gx < sim.G) & (gy >= 0) & (gy < sim.G)

    gx_c = gx.clamp(0, sim.G - 1).to(torch.int64)
    gy_c = gy.clamp(0, sim.G - 1).to(torch.int64)
    flat = (gy_c * sim.G + gx_c).view(e_cnt, -1)

    self_ids = tables["snake_ids"][:, :, None, None, None]
    occ_hi = sim.occ_hi.view(e_cnt, -1).gather(1, flat).view_as(gx)
    ow_hi = decode_occ_owner_hi(occ_hi)
    st_hi = sim.oldest_active_subtick.gather(
        1, ow_hi.clamp(0, n_cnt - 1).to(torch.int64).view(e_cnt, -1)
    ).view_as(gx)
    enemy_hi = (occ_hi >= 0) & (ow_hi != self_ids) & (decode_occ_subtick(occ_hi) >= st_hi)

    occ_lo = sim.occ_lo.view(e_cnt, -1).gather(1, flat).view_as(gx)
    ow_lo = decode_occ_owner_lo(occ_lo)
    st_lo = sim.oldest_active_subtick.gather(
        1, ow_lo.clamp(0, n_cnt - 1).to(torch.int64).view(e_cnt, -1)
    ).view_as(gx)
    enemy_lo = (occ_lo >= 0) & (ow_lo != self_ids) & (decode_occ_subtick(occ_lo) >= st_lo)

    pt_clear = in_grid & (~(enemy_hi | enemy_lo))  # (E, N, 5, H, 3)
    center_step_safe = in_arena & pt_clear[:, :, :, :, 0]
    disc_step_safe = in_arena & pt_clear.all(dim=-1)

    cum_center_safe = center_step_safe.to(torch.int32).cumprod(dim=-1)  # (E, N, 5, H)
    cum_disc_safe = disc_step_safe.to(torch.int32).cumprod(dim=-1)
    center_safety = cum_center_safe.sum(dim=-1)  # (E, N, 5)
    disc_safety = cum_disc_safe.sum(dim=-1)  # (E, N, 5)
    return px_all, py_all, th_all, cum_center_safe, center_safety, disc_safety


def _score_reachable_food(
    sim: GameV3Sim,
    px_norm: torch.Tensor,
    py_norm: torch.Tensor,
    th_norm: torch.Tensor,
    cum_center_safe: torch.Tensor,
    tables: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Score obstacle-gated ambient + corpse food along each curved steering arc."""
    cfg = sim.cfg
    e_cnt = int(sim.E)
    cell_fp = max(1, int(round((1.0 / cfg.cell_size) * FP_ONE)))
    end_th_i64 = th_norm[:, :, :, -1].to(torch.int64)
    cos_end = tables["cos_table"][end_th_i64]
    sin_end = tables["sin_table"][end_th_i64]

    d1_fp = _FAR_FOOD_EXTRA_CELLS[0] * cell_fp
    d2_fp = _FAR_FOOD_EXTRA_CELLS[1] * cell_fp
    far1_x = px_norm[:, :, :, -1] + step_delta_fp_torch(d1_fp, cos_end)
    far1_y = py_norm[:, :, :, -1] + step_delta_fp_torch(d1_fp, sin_end)
    far2_x = px_norm[:, :, :, -1] + step_delta_fp_torch(d2_fp, cos_end)
    far2_y = py_norm[:, :, :, -1] + step_delta_fp_torch(d2_fp, sin_end)

    fx_fp = torch.cat((px_norm, far1_x.unsqueeze(-1), far2_x.unsqueeze(-1)), dim=-1)  # (E,N,5,8)
    fy_fp = torch.cat((py_norm, far1_y.unsqueeze(-1), far2_y.unsqueeze(-1)), dim=-1)
    far_gate = cum_center_safe[:, :, :, -1:]
    reach_gate = torch.cat((cum_center_safe, far_gate, far_gate), dim=-1).to(torch.int64)

    gx = (fx_fp >> FP_SHIFT) + sim.half_grid
    gy = (fy_fp >> FP_SHIFT) + sim.half_grid
    in_g = (gx >= 0) & (gx < sim.G) & (gy >= 0) & (gy < sim.G)

    gx_c = gx.clamp(0, sim.G - 1).to(torch.int64)
    gy_c = gy.clamp(0, sim.G - 1).to(torch.int64)

    flat4 = ((gy_c >> 2) * sim.G4 + (gx_c >> 2)).view(e_cnt, -1)
    amb4 = sim.ambient_grid_4x.view(e_cnt, -1).gather(1, flat4).view_as(gx)
    cor4 = sim.corpse_grid_4x.view(e_cnt, -1).gather(1, flat4).view_as(gx)

    flat16 = ((gy_c >> 4) * sim.G16 + (gx_c >> 4)).view(e_cnt, -1)
    amb16 = sim.ambient_grid_16x.view(e_cnt, -1).gather(1, flat16).view_as(gx)
    cor16 = sim.corpse_grid_16x.view(e_cnt, -1).gather(1, flat16).view_as(gx)

    local_val = 100 * (amb4 + 4 * cor4) + 18 * (amb16 + 4 * cor16)
    local_val = torch.where(in_g, local_val.clamp_max(60_000), torch.zeros_like(local_val))
    gated_val = local_val.to(torch.int64) * reach_gate
    food_score = (gated_val * tables["food_weights"][None, None, None, :]).sum(dim=-1)
    near_cor4 = (cor4[:, :, :, :4].to(torch.int64) * reach_gate[:, :, :, :4]).sum(dim=-1)

    r84_fp = int(round(0.84 * cfg.arena_radius_fp))
    r84_sq = int(r84_fp) * int(r84_fp)
    end_x = px_norm[:, :, :, -1].to(torch.int64)
    end_y = py_norm[:, :, :, -1].to(torch.int64)
    wall_pen = (end_x * end_x + end_y * end_y - r84_sq).clamp_min(0) >> 13
    return food_score, near_cor4, wall_pen


def _gather_nearest_enemies(
    sim: GameV3Sim,
    tables: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """Gather state of the ``K`` nearest alive enemy heads per snake ``(E, N, K)``."""
    cfg = sim.cfg
    n_cnt = int(sim.N)
    k_near = min(_MAX_NEAREST_ENEMIES, max(1, n_cnt - 1))

    hx = sim.head_pos[:, :, 0].to(torch.int64)  # (E, N)
    hy = sim.head_pos[:, :, 1].to(torch.int64)
    dx_ij = hx[:, :, None] - hx[:, None, :]  # (E, N, N)
    dy_ij = hy[:, :, None] - hy[:, None, :]
    d2_ij = dx_ij * dx_ij + dy_ij * dy_ij

    valid_enemy_ij = sim.alive[:, None, :] & (~tables["eye_mask"])
    inf_d2 = torch.full_like(d2_ij, _INF_DIST_SQ)
    d2_masked = torch.where(valid_enemy_ij, d2_ij, inf_d2)
    nn_d2, nn_idx = torch.topk(d2_masked, k=k_near, dim=-1, largest=False)
    nn_valid = nn_d2 < _INF_DIST_SQ  # (E, N, K)

    th_i64 = sim.theta.to(torch.int64)
    ux = tables["cos_table"][th_i64].to(torch.int64)
    uy = tables["sin_table"][th_i64].to(torch.int64)
    len_clamped = sim.length.clamp(0, cfg.max_length).to(torch.int64)
    spd = tables["speed_fp"][len_clamped].to(torch.int64)
    bst = tables["boost_speed_fp"][len_clamped].to(torch.int64)
    rad = tables["radius_fp"][len_clamped].to(torch.int64)

    def _gather_k(vec_en: torch.Tensor) -> torch.Tensor:
        return vec_en[:, None, :].expand(-1, n_cnt, -1).gather(2, nn_idx)

    return {
        "k_near": k_near,
        "nn_d2": nn_d2,
        "nn_idx": nn_idx,
        "nn_valid": nn_valid,
        "d2_ij": d2_ij,
        "valid_enemy_ij": valid_enemy_ij,
        "hx_i": hx,
        "hy_i": hy,
        "th_i": th_i64,
        "ux_i": ux,
        "uy_i": uy,
        "len_i": len_clamped,
        "spd_i": spd,
        "bst_i": bst,
        "rad_i": rad,
        "hx_k": _gather_k(hx),
        "hy_k": _gather_k(hy),
        "ux_k": _gather_k(ux),
        "uy_k": _gather_k(uy),
        "spd_k": _gather_k(spd),
        "bst_k": _gather_k(bst),
        "rad_k": _gather_k(rad),
        "len_k": _gather_k(len_clamped),
    }


def _compute_head_reach_threat(
    px_arcs: torch.Tensor,
    py_arcs: torch.Tensor,
    nn: dict[str, Any],
    tables: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute enemy-head ``k``-tick reachability cone & direct-collision threat per steer."""
    m_cnt = len(_THREAT_HORIZONS)
    px_m = px_arcs[:, :, :, :m_cnt].to(torch.int64).unsqueeze(-1)  # (E, N, 5, M, 1)
    py_m = py_arcs[:, :, :, :m_cnt].to(torch.int64).unsqueeze(-1)

    hx_k = nn["hx_k"][:, :, None, None, :]  # (E, N, 1, 1, K)
    hy_k = nn["hy_k"][:, :, None, None, :]
    ux_k = nn["ux_k"][:, :, None, None, :]
    uy_k = nn["uy_k"][:, :, None, None, :]
    spd_k = nn["spd_k"][:, :, None, None, :]
    bst_k = nn["bst_k"][:, :, None, None, :]
    rad_k = nn["rad_k"][:, :, None, None, :]
    rad_i = nn["rad_i"][:, :, None, None, None]
    valid_k = nn["nn_valid"][:, :, None, None, :]
    taus = tables["threat_horizons"][None, None, None, :, None]  # (1, 1, 1, M, 1)

    rx = px_m - hx_k
    ry = py_m - hy_k
    proj_fwd = (rx * ux_k + ry * uy_k) >> TRIG_SHIFT

    # Forward-shifted boost reachability cone at horizon tau.
    shift_fp = (taus * spd_k) >> 1
    cx = hx_k + ((shift_fp * ux_k) >> TRIG_SHIFT)
    cy = hy_k + ((shift_fp * uy_k) >> TRIG_SHIFT)
    dx_c = px_m - cx
    dy_c = py_m - cy
    cone_r = ((taus * bst_k * 3) >> 2) + rad_i + rad_k + (3 * FP_ONE // 2)
    in_cone = valid_k & (proj_fwd >= -2 * FP_ONE) & (dx_c * dx_c + dy_c * dy_c <= cone_r * cone_r)

    # Direct straight-line enemy head projection (both normal and boost speed).
    ex_norm = hx_k + ((taus * spd_k * ux_k) >> TRIG_SHIFT)
    ey_norm = hy_k + ((taus * spd_k * uy_k) >> TRIG_SHIFT)
    ex_bst = hx_k + ((taus * bst_k * ux_k) >> TRIG_SHIFT)
    ey_bst = hy_k + ((taus * bst_k * uy_k) >> TRIG_SHIFT)
    direct_r = rad_i + rad_k + (5 * FP_ONE // 2)
    direct_r_sq = direct_r * direct_r
    in_direct = valid_k & (
        ((px_m - ex_norm).square() + (py_m - ey_norm).square() <= direct_r_sq)
        | ((px_m - ex_bst).square() + (py_m - ey_bst).square() <= direct_r_sq)
    )

    cone_hits_m = in_cone.to(torch.int64).sum(dim=-1)  # (E, N, 5, M)
    direct_hits_m = in_direct.to(torch.int64).sum(dim=-1)
    cone_w = tables["threat_cone_weights"][None, None, None, :]
    direct_w = tables["threat_direct_weights"][None, None, None, :]
    threat_pen = (cone_hits_m * cone_w + direct_hits_m * direct_w).sum(dim=-1)  # (E, N, 5)
    near_hits = (cone_hits_m[:, :, :, :2] + direct_hits_m[:, :, :, :2]).sum(dim=-1)
    return threat_pen, near_hits


def _build_tactical_base_frame(sim: GameV3Sim) -> _TacticalBaseFrame:
    """Compute the shared curved-arc, food, and nearest-enemy frame once for ``sim``."""
    tables = _get_static_tables(sim)
    px_n, py_n, th_n, cum_c_n, c_safe_n, d_safe_n = _rollout_curved_arcs(sim, tables, boost=False)
    px_b, py_b, th_b, cum_c_b, c_safe_b, d_safe_b = _rollout_curved_arcs(sim, tables, boost=True)
    food_score, near_cor4, wall_pen = _score_reachable_food(sim, px_n, py_n, th_n, cum_c_n, tables)
    nn = _gather_nearest_enemies(sim, tables)
    threat_norm, near_hits_norm = _compute_head_reach_threat(px_n, py_n, nn, tables)
    threat_bst, near_hits_bst = _compute_head_reach_threat(px_b, py_b, nn, tables)
    return _TacticalBaseFrame(
        tables=tables,
        px_n=px_n,
        py_n=py_n,
        th_n=th_n,
        cum_c_n=cum_c_n,
        c_safe_n=c_safe_n,
        d_safe_n=d_safe_n,
        px_b=px_b,
        py_b=py_b,
        th_b=th_b,
        cum_c_b=cum_c_b,
        c_safe_b=c_safe_b,
        d_safe_b=d_safe_b,
        food_score=food_score,
        near_cor4=near_cor4,
        wall_pen=wall_pen,
        nn=nn,
        threat_norm=threat_norm,
        near_hits_norm=near_hits_norm,
        threat_bst=threat_bst,
        near_hits_bst=near_hits_bst,
    )


def head_evader_actions(
    sim: GameV3Sim,
    *,
    stream_offset: int = 3000,
    _base: _TacticalBaseFrame | None = None,
) -> torch.Tensor:
    """Avoid arcs reachable by any enemy head within ``k`` ticks, then harvest food/corpses."""
    if int(sim.N) <= 1:
        return food_seeking_actions(sim, stream_offset=stream_offset)

    cfg = sim.cfg
    base = _base if _base is not None else _build_tactical_base_frame(sim)
    cum_c_n = base.cum_c_n
    c_safe_n = base.c_safe_n
    d_safe_n = base.d_safe_n
    c_safe_b = base.c_safe_b
    d_safe_b = base.d_safe_b
    food_score = base.food_score
    near_cor4 = base.near_cor4
    wall_pen = base.wall_pen
    nn = base.nn
    threat_norm = base.threat_norm
    near_hits_norm = base.near_hits_norm
    threat_bst = base.threat_bst
    near_hits_bst = base.near_hits_bst

    jitter_slots = (
        int(stream_offset)
        + torch.arange(sim.N * NUM_TURN_LEVELS, dtype=torch.int64, device=sim.device)[None, :]
    )
    jitter = rng_int_torch(
        sim.seeds[:, None], sim.world_ticks[:, None] + 1, PURPOSE_SCRIPTED, jitter_slots, 64
    ).view(sim.E, sim.N, NUM_TURN_LEVELS)

    # Immediate (t=2, 4) body/wall survival takes absolute priority over everything; beyond that,
    # enemy-head k-tick reachability cones strongly steer away from contested space before food.
    imm_safe_n = cum_c_n[:, :, :, 0].to(torch.int64) * 40_000_000 + (
        cum_c_n[:, :, :, 1].to(torch.int64) * 20_000_000
    )
    arc_safe_score = (
        imm_safe_n + c_safe_n.to(torch.int64) * 4_200_000 + d_safe_n.to(torch.int64) * 1_900_000
    )
    total_score = arc_safe_score - threat_norm + food_score * 12 - wall_pen + jitter
    steer = total_score.argmax(dim=-1)

    max_safety = len(_ARC_HORIZONS)
    chosen_c_bst = c_safe_b.gather(2, steer[:, :, None]).squeeze(2)
    chosen_d_bst = d_safe_b.gather(2, steer[:, :, None]).squeeze(2)
    chosen_near_bst = near_hits_bst.gather(2, steer[:, :, None]).squeeze(2)
    chosen_near_norm = near_hits_norm.gather(2, steer[:, :, None]).squeeze(2)
    chosen_threat_bst = threat_bst.gather(2, steer[:, :, None]).squeeze(2)
    chosen_threat_norm = threat_norm.gather(2, steer[:, :, None]).squeeze(2)
    chosen_cor4 = near_cor4.gather(2, steer[:, :, None]).squeeze(2)

    corpse_sprint = (
        (sim.length > int(cfg.min_boost_length) + 6)
        & (chosen_c_bst >= max_safety)
        & (chosen_d_bst >= max_safety - 1)
        & (chosen_near_bst == 0)
        & (chosen_cor4 >= 2)
    )
    close_enemy = nn["nn_valid"][:, :, 0] & (nn["nn_d2"][:, :, 0] <= (13 * FP_ONE) ** 2)
    escape_boost = (
        close_enemy
        & (sim.length > int(cfg.min_boost_length) + 3)
        & (chosen_c_bst >= max_safety - 1)
        & (chosen_d_bst >= max_safety - 2)
        & (
            (chosen_near_bst < chosen_near_norm)
            | (chosen_threat_bst + 800_000 < chosen_threat_norm)
        )
    )
    boost = sim.alive & (corpse_sprint | escape_boost)
    actions = steer + torch.where(
        boost, torch.full_like(steer, NUM_TURN_LEVELS), torch.zeros_like(steer)
    )
    return torch.where(sim.alive, actions, torch.full_like(actions, 2))


def cut_off_actions(
    sim: GameV3Sim,
    *,
    stream_offset: int = 4000,
    _base: _TacticalBaseFrame | None = None,
) -> torch.Tensor:
    """Stalk nearby enemy heads onto a flanking line and boost across their path to cut them off."""
    if int(sim.N) <= 1:
        return food_seeking_actions(sim, stream_offset=stream_offset)

    cfg = sim.cfg
    base = _base if _base is not None else _build_tactical_base_frame(sim)
    tables = base.tables
    px_n = base.px_n
    py_n = base.py_n
    cum_c_n = base.cum_c_n
    c_safe_n = base.c_safe_n
    d_safe_n = base.d_safe_n
    px_b = base.px_b
    py_b = base.py_b
    cum_c_b = base.cum_c_b
    c_safe_b = base.c_safe_b
    d_safe_b = base.d_safe_b
    food_score = base.food_score
    near_cor4 = base.near_cor4
    wall_pen = base.wall_pen
    nn = base.nn
    threat_norm = base.threat_norm
    threat_bst = base.threat_bst
    near_hits_bst = base.near_hits_bst

    # Evaluate bow-crossing cut-off strikes across the 4 boost horizons tau = (2, 4, 7, 11).
    s_cnt = len(_STRIKE_HORIZONS)
    px_bs = px_b[:, :, :, :s_cnt].to(torch.int64).unsqueeze(-1)  # (E, N, 5, S, 1)
    py_bs = py_b[:, :, :, :s_cnt].to(torch.int64).unsqueeze(-1)

    hx_i = nn["hx_i"][:, :, None]  # (E, N, 1)
    hy_i = nn["hy_i"][:, :, None]
    ux_i = nn["ux_i"][:, :, None]
    uy_i = nn["uy_i"][:, :, None]
    hx_k = nn["hx_k"]  # (E, N, K)
    hy_k = nn["hy_k"]
    ux_k = nn["ux_k"]
    uy_k = nn["uy_k"]
    spd_k = nn["spd_k"]
    rad_k = nn["rad_k"]
    rad_i = nn["rad_i"][:, :, None]

    cur_dx = hx_i - hx_k  # (E, N, K): our head in enemy k's frame
    cur_dy = hy_i - hy_k
    cur_s = (cur_dx * ux_k + cur_dy * uy_k) >> TRIG_SHIFT
    cur_lat = (-cur_dx * uy_k + cur_dy * ux_k) >> TRIG_SHIFT
    heading_dot = (ux_i * ux_k + uy_i * uy_k) >> TRIG_SHIFT

    hunt_range = nn["nn_valid"] & (nn["nn_d2"] <= (46 * FP_ONE) ** 2)
    not_narrow_head_on = ~((cur_s > 0) & (cur_lat.abs() < 3 * FP_ONE) & (heading_dot < -5500))
    eligible_k = hunt_range & not_narrow_head_on  # (E, N, K)

    rx_b = px_bs - hx_k[:, :, None, None, :]
    ry_b = py_bs - hy_k[:, :, None, None, :]
    s_along = (rx_b * ux_k[:, :, None, None, :] + ry_b * uy_k[:, :, None, None, :]) >> TRIG_SHIFT
    lat_abs = (
        (-rx_b * uy_k[:, :, None, None, :] + ry_b * ux_k[:, :, None, None, :]) >> TRIG_SHIFT
    ).abs()

    s_taus = tables["strike_horizons"][None, None, None, :, None]  # (1, 1, 1, S, 1)
    d_enemy = s_taus * spd_k[:, :, None, None, :]
    lead_fp = s_along - d_enemy
    sum_rad = rad_i[:, :, None, None, :] + rad_k[:, :, None, None, :]
    min_lead_fp = sum_rad + (5 * FP_ONE // 2)
    max_lead_fp = sum_rad + 13 * FP_ONE
    max_lat_fp = 4 * FP_ONE + rad_i[:, :, None, None, :]

    m_idx = torch.arange(s_cnt, dtype=torch.int32, device=sim.device)[None, None, None, :, None]
    safe_after_cross = (
        (cum_c_b[:, :, :, :s_cnt, None] == 1)
        & (c_safe_b[:, :, :, None, None] >= m_idx + 2)
        & (d_safe_b[:, :, :, None, None] >= m_idx + 1)
    )
    strike_hit = (
        eligible_k[:, :, None, None, :]
        & safe_after_cross
        & (lead_fp >= min_lead_fp)
        & (lead_fp <= max_lead_fp)
        & (lat_abs <= max_lat_fp)
    )  # (E, N, 5, S, K)

    center_tightness = ((5 * FP_ONE - lat_abs).clamp_min(0) * 60).to(torch.int64)
    strike_val = torch.where(
        strike_hit,
        tables["strike_weights"][None, None, None, :, None] + center_tightness,
        torch.zeros((1,), dtype=torch.int64, device=sim.device),
    )
    # Best strike opportunity across horizons S and nearby enemies K per steer (E, N, 5).
    can_hunt_boost = sim.alive & (sim.length > int(cfg.min_boost_length) + 4)
    strike_score = torch.where(
        can_hunt_boost[:, :, None],
        strike_val.amax(dim=(-2, -1)),
        torch.zeros((sim.E, sim.N, NUM_TURN_LEVELS), dtype=torch.int64, device=sim.device),
    )
    has_strike = strike_score > 0  # (E, N, 5)

    # Flanking stalk shaping: pull alongside nearest eligible enemy's shoulder (11 cells ahead,
    # 6 cells laterally on our current side) so the next ticks set up a clean bow crossing.
    side_sign = torch.where(cur_lat >= 0, torch.ones_like(cur_lat), -torch.ones_like(cur_lat))
    lead_dist = 11 * spd_k
    flank_off = 6 * FP_ONE * side_sign
    target_x = hx_k + ((lead_dist * ux_k - flank_off * uy_k) >> TRIG_SHIFT)  # (E, N, K)
    target_y = hy_k + ((lead_dist * uy_k + flank_off * ux_k) >> TRIG_SHIFT)

    # Evaluate distance reduction at normal horizon m=2 (t=7) toward nearest eligible enemy k=0.
    k0_stalk = eligible_k[:, :, 0] & can_hunt_boost & (near_cor4.amax(dim=-1) < 3)
    p7_x = px_n[:, :, :, 2].to(torch.int64)  # (E, N, 5)
    p7_y = py_n[:, :, :, 2].to(torch.int64)
    cur_d2_t0 = (hx_i[:, :, 0] - target_x[:, :, 0]).square() + (
        hy_i[:, :, 0] - target_y[:, :, 0]
    ).square()
    arc_d2_t0 = (p7_x - target_x[:, :, 0, None]).square() + (
        p7_y - target_y[:, :, 0, None]
    ).square()
    stalk_gain = ((cur_d2_t0[:, :, None] - arc_d2_t0) >> 12).clamp(-150_000, 350_000)
    stalk_score = torch.where(k0_stalk[:, :, None], stalk_gain, torch.zeros_like(stalk_gain))

    jitter_slots = (
        int(stream_offset)
        + torch.arange(sim.N * NUM_TURN_LEVELS, dtype=torch.int64, device=sim.device)[None, :]
    )
    jitter = rng_int_torch(
        sim.seeds[:, None], sim.world_ticks[:, None] + 1, PURPOSE_SCRIPTED, jitter_slots, 64
    ).view(sim.E, sim.N, NUM_TURN_LEVELS)

    imm_safe_n = cum_c_n[:, :, :, 0].to(torch.int64) * 40_000_000 + (
        cum_c_n[:, :, :, 1].to(torch.int64) * 20_000_000
    )
    base_safe_score = (
        imm_safe_n + c_safe_n.to(torch.int64) * 4_000_000 + d_safe_n.to(torch.int64) * 1_750_000
    )
    # On steers where a boost strike is active, evaluate boost-arc head-on safety; otherwise normal.
    eff_threat = torch.where(has_strike, threat_bst, threat_norm)
    total_score = (
        base_safe_score
        - eff_threat
        + strike_score
        + stalk_score
        + food_score * 11
        - wall_pen
        + jitter
    )
    steer = total_score.argmax(dim=-1)

    max_safety = len(_ARC_HORIZONS)
    chosen_strike = has_strike.gather(2, steer[:, :, None]).squeeze(2)
    chosen_c_bst = c_safe_b.gather(2, steer[:, :, None]).squeeze(2)
    chosen_d_bst = d_safe_b.gather(2, steer[:, :, None]).squeeze(2)
    chosen_near_bst = near_hits_bst.gather(2, steer[:, :, None]).squeeze(2)
    chosen_cor4 = near_cor4.gather(2, steer[:, :, None]).squeeze(2)

    strike_boost = chosen_strike & (chosen_near_bst == 0) & (chosen_c_bst >= 3)
    corpse_boost = (
        (sim.length > int(cfg.min_boost_length) + 5)
        & (chosen_c_bst >= max_safety)
        & (chosen_d_bst >= max_safety - 1)
        & (chosen_near_bst == 0)
        & (chosen_cor4 >= 2)
    )
    boost = sim.alive & (strike_boost | corpse_boost)
    actions = steer + torch.where(
        boost, torch.full_like(steer, NUM_TURN_LEVELS), torch.zeros_like(steer)
    )
    return torch.where(sim.alive, actions, torch.full_like(actions, 2))


# ---------------------------------------------------------------------------
# Shared tactical kinematics & tight causal bow-cut helpers for v2 bots
# ---------------------------------------------------------------------------


def _gather_extended_kinematics(
    sim: GameV3Sim,
    base: _TacticalBaseFrame,
) -> dict[str, torch.Tensor]:
    """Gather boosting state, angular velocity, radial distance, and 4-point spine samples."""
    cfg = sim.cfg
    n_cnt = int(sim.N)
    max_len = int(cfg.max_length)
    angle_mask = int(cfg.angle_steps - 1)
    half_ang = int(cfg.angle_steps // 2)
    tables = base.tables
    nn = base.nn
    nn_idx = nn["nn_idx"]

    hx = nn["hx_i"]  # (E, N)
    hy = nn["hy_i"]
    r_center = _isqrt_i64(hx * hx + hy * hy)

    th = nn["th_i"]
    prev_th = sim.prev_theta.to(torch.int64)
    raw_dth = ((th - prev_th + half_ang) & angle_mask) - half_ang
    turn_q = tables["turn_quantum"][nn["len_i"]].to(torch.int64)
    dth = torch.where(sim.life_age > 0, raw_dth.clamp(-turn_q, turn_q), torch.zeros_like(raw_dth))

    is_bst = sim.alive & sim.boosting
    cur_spd = torch.where(is_bst, nn["bst_i"], nn["spd_i"])

    # 4-point spine sample per snake: [0% head, 25% neck/upper, 50% mid, 100% tail].
    seg_m1 = (sim.seg_count.to(torch.int64) - 1).clamp_min(0)
    z_seg = torch.zeros_like(seg_m1)
    offs = torch.stack((z_seg, seg_m1 >> 2, seg_m1 >> 1, seg_m1), dim=-1)  # (E, N, 4)
    ring_idx = (sim.head_ptr.to(torch.int64)[:, :, None] - offs).remainder(max_len)
    spine_pts = sim.ring_pos.gather(2, ring_idx[..., None].expand(-1, -1, -1, 2)).to(torch.int64)
    centroid_x = spine_pts[:, :, :, 0].sum(dim=2) >> 2  # (E, N)
    centroid_y = spine_pts[:, :, :, 1].sum(dim=2) >> 2
    mid_x = spine_pts[:, :, 2, 0]
    mid_y = spine_pts[:, :, 2, 1]
    tail_x = spine_pts[:, :, 3, 0]
    tail_y = spine_pts[:, :, 3, 1]

    def _gather_k(vec_en: torch.Tensor) -> torch.Tensor:
        return vec_en[:, None, :].expand(-1, n_cnt, -1).gather(2, nn_idx)

    return {
        "r_center": r_center,
        "th": th,
        "dth": dth,
        "is_bst": is_bst,
        "cur_spd": cur_spd,
        "centroid_x": centroid_x,
        "centroid_y": centroid_y,
        "mid_x": mid_x,
        "mid_y": mid_y,
        "tail_x": tail_x,
        "tail_y": tail_y,
        "th_k": _gather_k(th),
        "dth_k": _gather_k(dth),
        "is_bst_k": _gather_k(is_bst),
        "cur_spd_k": _gather_k(cur_spd),
    }


def _evaluate_imminent_curved_danger_and_bow_cuts(
    sim: GameV3Sim,
    base: _TacticalBaseFrame,
    ext: dict[str, torch.Tensor],
    *,
    priority_k: torch.Tensor,
    allow_opportunistic_cuts: bool,
    min_boost_margin: int = 3,
    max_lead_cells: int = 7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate curved/boost imminent collision danger and tight causal bow-cut strikes.

    Returns ``(imm_danger_n, imm_danger_b, strike_score, has_strike, follow_through_boost)``.
    """
    cfg = sim.cfg
    angle_mask = int(cfg.angle_steps - 1)
    tables = base.tables
    nn = base.nn
    s_cnt = len(_STRIKE_HORIZONS)
    taus = tables["strike_horizons"][None, None, :, None]  # (1, 1, S, 1)

    hx_k = nn["hx_k"][:, :, None, :]  # (E, N, 1, K)
    hy_k = nn["hy_k"][:, :, None, :]
    th_k = ext["th_k"][:, :, None, :]
    dth_k = ext["dth_k"][:, :, None, :]
    cur_spd_k = ext["cur_spd_k"][:, :, None, :]
    bst_k = nn["bst_k"][:, :, None, :]
    is_bst_k = ext["is_bst_k"][:, :, None, :]
    rad_k = nn["rad_k"][:, :, None, :]
    rad_i = nn["rad_i"][:, :, None, None]
    len_k = nn["len_k"][:, :, None, :]
    valid_k = nn["nn_valid"][:, :, None, :]

    # Damped angular velocity extrapolation (1/2 decay) for curved enemy prediction (2..11 ticks).
    mid_th_k = (th_k + ((dth_k * taus) >> 2)) & angle_mask
    end_th_k = (th_k + ((dth_k * taus) >> 1)) & angle_mask
    cos_mid_k = tables["cos_table"][mid_th_k]
    sin_mid_k = tables["sin_table"][mid_th_k]
    ux_end_k = tables["cos_table"][end_th_k].to(torch.int64)
    uy_end_k = tables["sin_table"][end_th_k].to(torch.int64)

    dist_cur_k = (taus * cur_spd_k).to(torch.int32)
    ex_cur = hx_k + step_delta_fp_torch(dist_cur_k, cos_mid_k).to(torch.int64)  # (E, N, S, K)
    ey_cur = hy_k + step_delta_fp_torch(dist_cur_k, sin_mid_k).to(torch.int64)

    dist_bst_k = (taus * bst_k).to(torch.int32)
    ex_bst = hx_k + step_delta_fp_torch(dist_bst_k, cos_mid_k).to(torch.int64)
    ey_bst = hy_k + step_delta_fp_torch(dist_bst_k, sin_mid_k).to(torch.int64)

    px_ns = base.px_n[:, :, :, :s_cnt].to(torch.int64).unsqueeze(-1)  # (E, N, 5, S, 1)
    py_ns = base.py_n[:, :, :, :s_cnt].to(torch.int64).unsqueeze(-1)
    px_bs = base.px_b[:, :, :, :s_cnt].to(torch.int64).unsqueeze(-1)
    py_bs = base.py_b[:, :, :, :s_cnt].to(torch.int64).unsqueeze(-1)

    sum_rad = rad_i[:, :, None, :, :] + rad_k[:, :, None, :, :]  # (E, N, 1, 1, K)
    hit_r = sum_rad + (9 * FP_ONE // 4)
    hit_r_sq = hit_r * hit_r

    hit_n_cur = valid_k[:, :, None, :, :] & (
        (px_ns - ex_cur[:, :, None, :, :]).square() + (py_ns - ey_cur[:, :, None, :, :]).square()
        <= hit_r_sq
    )
    hit_n_bst = valid_k[:, :, None, :, :] & (
        (px_ns - ex_bst[:, :, None, :, :]).square() + (py_ns - ey_bst[:, :, None, :, :]).square()
        <= hit_r_sq
    )
    hit_b_cur = valid_k[:, :, None, :, :] & (
        (px_bs - ex_cur[:, :, None, :, :]).square() + (py_bs - ey_cur[:, :, None, :, :]).square()
        <= hit_r_sq
    )

    imm_w = tables["imminent_cur_weights"][None, None, None, :]  # (1, 1, 1, S)
    imm_danger_n = (
        (hit_n_cur.to(torch.int64) * 2 + hit_n_bst.to(torch.int64)).sum(dim=-1) * imm_w
    ).sum(dim=-1) >> 1
    imm_danger_b = (hit_b_cur.to(torch.int64).sum(dim=-1) * imm_w).sum(dim=-1)

    # Current geometry in enemy k's heading frame (E, N, K)
    cur_dx = nn["hx_i"][:, :, None] - nn["hx_k"]
    cur_dy = nn["hy_i"][:, :, None] - nn["hy_k"]
    cur_s = (cur_dx * nn["ux_k"] + cur_dy * nn["uy_k"]) >> TRIG_SHIFT
    cur_lat = (-cur_dx * nn["uy_k"] + cur_dy * nn["ux_k"]) >> TRIG_SHIFT
    heading_dot = (nn["ux_i"][:, :, None] * nn["ux_k"] + nn["uy_i"][:, :, None] * nn["uy_k"]) >> (
        TRIG_SHIFT
    )

    # Tight causal bow-cut window across enemy k's curved predicted nose:
    rx_b = px_bs - ex_cur[:, :, None, :, :]
    ry_b = py_bs - ey_cur[:, :, None, :, :]
    ux_e = ux_end_k[:, :, None, :, :]
    uy_e = uy_end_k[:, :, None, :, :]
    lead_fp = (rx_b * ux_e + ry_b * uy_e) >> TRIG_SHIFT
    lat_signed = (-rx_b * uy_e + ry_b * ux_e) >> TRIG_SHIFT
    lat_abs = lat_signed.abs()

    # Non-boosting enemy loses s=0 < s=1 causal overlap right ahead of nose; boosting enemy needs
    # a wider positive lead so we place a body segment ahead of its s=0 sub-step safely.
    min_lead_fp = torch.where(
        is_bst_k[:, :, None, :, :],
        sum_rad + (5 * FP_ONE // 2),
        sum_rad + (3 * FP_ONE // 2),
    )
    giant_bonus_lead = torch.where(len_k[:, :, None, :, :] >= 160, 3 * FP_ONE, 0)
    max_lead_fp = sum_rad + int(max_lead_cells) * FP_ONE + giant_bonus_lead
    max_lat_fp = sum_rad + 3 * FP_ONE

    # Require crossing toward or across the enemy's centerline (not peeling away), and avoid
    # narrow symmetric head-on charges.
    cur_lat_5 = cur_lat[:, :, None, None, :]
    crossing_across = (cur_lat_5 * lat_signed <= cur_lat_5.abs() * FP_ONE) | (
        cur_lat_5.abs() <= 4 * FP_ONE
    )
    not_head_on = ~(
        (cur_s > 0)
        & (cur_lat.abs() < (nn["rad_i"][:, :, None] + nn["rad_k"] + 2 * FP_ONE))
        & (heading_dot < -8200)
    )

    opp_mask = nn["nn_valid"] & (nn["nn_d2"] <= (34 * FP_ONE) ** 2) & not_head_on
    target_k = (priority_k & not_head_on) | (
        opp_mask if allow_opportunistic_cuts else torch.zeros_like(opp_mask)
    )

    m_idx = torch.arange(s_cnt, dtype=torch.int32, device=sim.device)[None, None, None, :, None]
    safe_after_cross = (
        (base.cum_c_b[:, :, :, :s_cnt, None] == 1)
        & (base.c_safe_b[:, :, :, None, None] >= m_idx + 2)
        & (base.d_safe_b[:, :, :, None, None] >= m_idx + 1)
        & (~hit_b_cur)
    )
    strike_hit = (
        target_k[:, :, None, None, :]
        & safe_after_cross
        & crossing_across
        & (lead_fp >= min_lead_fp)
        & (lead_fp <= max_lead_fp)
        & (lat_abs <= max_lat_fp)
    )  # (E, N, 5, S, K)

    prio_mult = torch.where(
        priority_k[:, :, None, None, :],
        torch.full((1,), 3, dtype=torch.int64, device=sim.device),
        torch.full((1,), 2, dtype=torch.int64, device=sim.device),
    )
    tight_bonus = ((6 * FP_ONE - lat_abs).clamp_min(0) * 120).to(torch.int64)
    raw_val = (
        (tables["tight_strike_weights"][None, None, None, :, None] + tight_bonus) * prio_mult
    ) >> 1
    strike_val = torch.where(
        strike_hit,
        raw_val,
        torch.zeros((1,), dtype=torch.int64, device=sim.device),
    )

    can_boost = sim.alive & (sim.length > int(cfg.min_boost_length) + int(min_boost_margin))
    strike_score = torch.where(
        can_boost[:, :, None],
        strike_val.amax(dim=(-2, -1)),
        torch.zeros((sim.E, sim.N, NUM_TURN_LEVELS), dtype=torch.int64, device=sim.device),
    )
    has_strike = strike_score > 0

    # Follow-through boost: once our head has just crossed in front of an enemy's bow, keep
    # boosting for 1-3 ticks so our body seals off both left and right dodge turns.
    just_crossed_k = (
        nn["nn_valid"]
        & (cur_s >= -2 * FP_ONE)
        & (cur_s <= 8 * FP_ONE)
        & (cur_lat.abs() <= nn["rad_i"][:, :, None] + nn["rad_k"] + 7 * FP_ONE)
        & (heading_dot > -9500)
    )
    follow_through_boost = can_boost & just_crossed_k.any(dim=-1)
    return imm_danger_n, imm_danger_b, strike_score, has_strike, follow_through_boost


def _score_point_pursuit(
    hx_i: torch.Tensor,
    hy_i: torch.Tensor,
    px_arc: torch.Tensor,
    py_arc: torch.Tensor,
    target_x: torch.Tensor,
    target_y: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    shift: int = 11,
    min_clamp: int = -300_000,
    max_clamp: int = 900_000,
) -> torch.Tensor:
    """Score squared-distance reduction toward ``(target_x, target_y)`` per steering level."""
    cur_d2 = (hx_i - target_x).square() + (hy_i - target_y).square()  # (E, N)
    arc_d2 = (px_arc.to(torch.int64) - target_x[:, :, None]).square() + (
        py_arc.to(torch.int64) - target_y[:, :, None]
    ).square()  # (E, N, 5)
    gain = ((cur_d2[:, :, None] - arc_d2) >> shift).clamp(min_clamp, max_clamp)
    return torch.where(active_mask[:, :, None], gain, torch.zeros_like(gain))


# ---------------------------------------------------------------------------
# New v2 tactical scripted bots
# ---------------------------------------------------------------------------


def coiler_actions(
    sim: GameV3Sim,
    *,
    stream_offset: int = 5000,
    _base: _TacticalBaseFrame | None = None,
) -> torch.Tensor:
    """Orbit nearby smaller snakes around their spine centroid and tighten the circle."""
    if int(sim.N) <= 1:
        return food_seeking_actions(sim, stream_offset=stream_offset)

    cfg = sim.cfg
    n_cnt = int(sim.N)
    base = _base if _base is not None else _build_tactical_base_frame(sim)
    ext = _gather_extended_kinematics(sim, base)
    nn = base.nn

    hx_i = nn["hx_i"]
    hy_i = nn["hy_i"]
    ux_i = nn["ux_i"]
    uy_i = nn["uy_i"]
    len_i = nn["len_i"]

    # Select isolated smaller prey across all N snakes using 4-point spine centroids.
    cx_all = ext["centroid_x"]  # (E, N)
    cy_all = ext["centroid_y"]
    dcx_ij = hx_i[:, :, None] - cx_all[:, None, :]  # (E, N, N)
    dcy_ij = hy_i[:, :, None] - cy_all[:, None, :]
    dc2_ij = dcx_ij * dcx_ij + dcy_ij * dcy_ij

    smaller_ij = (
        nn["valid_enemy_ij"]
        & (len_i[:, :, None] >= 95)
        & (nn["len_i"][:, None, :] * 100 <= len_i[:, :, None] * 75)
        & (dc2_ij <= (60 * FP_ONE) ** 2)
    )
    prey_d2_masked = torch.where(smaller_ij, dc2_ij, torch.full_like(dc2_ij, _INF_DIST_SQ))
    best_prey_d2, best_prey_idx = prey_d2_masked.min(dim=-1)  # (E, N)
    has_prey = sim.alive & (best_prey_d2 < _INF_DIST_SQ)

    prey_cx = cx_all.gather(1, best_prey_idx)
    prey_cy = cy_all.gather(1, best_prey_idx)
    prey_hx = hx_i.gather(1, best_prey_idx)
    prey_hy = hy_i.gather(1, best_prey_idx)

    # Radial & tangent frame from prey centroid to our head.
    rx = hx_i - prey_cx
    ry = hy_i - prey_cy
    r_cur = _isqrt_i64(rx * rx + ry * ry).clamp_min(FP_ONE)
    er_x = (rx << TRIG_SHIFT) // r_cur
    er_y = (ry << TRIG_SHIFT) // r_cur
    # Pick CW/CCW tangent matching our current heading angular momentum around prey_c.
    ang_mom = rx * uy_i - ry * ux_i
    orb_sign = torch.where(ang_mom >= 0, torch.ones_like(ang_mom), -torch.ones_like(ang_mom))
    et_x = -er_y * orb_sign
    et_y = er_x * orb_sign

    # Detect partial (>180 deg) and full loop closure using our midpoint and tail spine samples.
    rmid_x = ext["mid_x"] - prey_cx
    rmid_y = ext["mid_y"] - prey_cy
    wrap_half = (rx * rmid_x + ry * rmid_y) < 0
    d_head_tail = _isqrt_i64((hx_i - ext["tail_x"]).square() + (hy_i - ext["tail_y"]).square())
    wrap_full = wrap_half & (d_head_tail <= 28 * FP_ONE) & (sim.seg_count.to(torch.int64) >= 80)

    r_open = ((len_i * FP_ONE) // 7).clamp(13 * FP_ONE, 32 * FP_ONE)
    r_half = (r_open - 6 * FP_ONE).clamp_min(9 * FP_ONE)
    r_tight = (r_open - 12 * FP_ONE).clamp_min(6 * FP_ONE)
    r_orbit = torch.where(wrap_full, r_tight, torch.where(wrap_half, r_half, r_open))

    # Tangent orbit target 14 cells ahead along the constricting circle.
    orbit_aim_x = prey_cx + ((r_orbit * er_x + 14 * FP_ONE * et_x) >> TRIG_SHIFT)
    orbit_aim_y = prey_cy + ((r_orbit * er_y + 14 * FP_ONE * et_y) >> TRIG_SHIFT)

    # Gap-slam override: if prey rushes the gap between our head and our tail while closing,
    # aim directly at the midpoint between prey head and our tail to seal the exit.
    gap_mx = (prey_hx + ext["tail_x"]) >> 1
    gap_my = (prey_hy + ext["tail_y"]) >> 1
    d_prey_tail = _isqrt_i64(
        (prey_hx - ext["tail_x"]).square() + (prey_hy - ext["tail_y"]).square()
    )
    slam_gap = has_prey & wrap_half & (~wrap_full) & (d_prey_tail < d_head_tail + 6 * FP_ONE)
    coil_aim_x = torch.where(slam_gap, gap_mx, orbit_aim_x)
    coil_aim_y = torch.where(slam_gap, gap_my, orbit_aim_y)

    # When not actively coiling a smaller snake, shadow any nearby enemy within 38 cells onto a
    # tight outer-shoulder arc (9 cells ahead, 7 cells laterally) so encroachers get snap-cut.
    k0_dx = hx_i - nn["hx_k"][:, :, 0]
    k0_dy = hy_i - nn["hy_k"][:, :, 0]
    k0_lat = (-k0_dx * nn["uy_k"][:, :, 0] + k0_dy * nn["ux_k"][:, :, 0]) >> TRIG_SHIFT
    k0_side = torch.where(k0_lat >= 0, torch.ones_like(k0_lat), -torch.ones_like(k0_lat))
    k0_spd = ext["cur_spd_k"][:, :, 0]
    flank_x = nn["hx_k"][:, :, 0] + (
        (9 * k0_spd * nn["ux_k"][:, :, 0] - 7 * FP_ONE * k0_side * nn["uy_k"][:, :, 0])
        >> TRIG_SHIFT
    )
    flank_y = nn["hy_k"][:, :, 0] + (
        (9 * k0_spd * nn["uy_k"][:, :, 0] + 7 * FP_ONE * k0_side * nn["ux_k"][:, :, 0])
        >> TRIG_SHIFT
    )
    has_flank = (
        sim.alive
        & (~has_prey)
        & nn["nn_valid"][:, :, 0]
        & (nn["nn_d2"][:, :, 0] <= (38 * FP_ONE) ** 2)
        & (sim.length > int(cfg.min_boost_length) + 6)
        & (base.near_cor4.amax(dim=-1) < 3)
    )
    aim_x = torch.where(has_prey, coil_aim_x, flank_x)
    aim_y = torch.where(has_prey, coil_aim_y, flank_y)
    nav_active = has_prey | has_flank

    coil_steer_score = _score_point_pursuit(
        hx_i,
        hy_i,
        base.px_n[:, :, :, 2],
        base.py_n[:, :, :, 2],
        aim_x,
        aim_y,
        nav_active,
        shift=10,
        min_clamp=-350_000,
        max_clamp=1_050_000,
    )
    coil_steer_score = torch.where(has_prey[:, :, None], coil_steer_score, coil_steer_score >> 1)

    # Also prioritize bow-cuts against the encircled prey (or close encroachers when foraging).
    prey_is_nn_k = has_prey[:, :, None] & (nn["nn_idx"] == best_prey_idx[:, :, None])
    imm_d_n, imm_d_b, strike_score, has_strike, follow_bst = (
        _evaluate_imminent_curved_danger_and_bow_cuts(
            sim,
            base,
            ext,
            priority_k=prey_is_nn_k,
            allow_opportunistic_cuts=True,
            min_boost_margin=4,
            max_lead_cells=6,
        )
    )

    jitter_slots = (
        int(stream_offset)
        + torch.arange(n_cnt * NUM_TURN_LEVELS, dtype=torch.int64, device=sim.device)[None, :]
    )
    jitter = rng_int_torch(
        sim.seeds[:, None], sim.world_ticks[:, None] + 1, PURPOSE_SCRIPTED, jitter_slots, 64
    ).view(sim.E, n_cnt, NUM_TURN_LEVELS)

    imm_safe_n = base.cum_c_n[:, :, :, 0].to(torch.int64) * 40_000_000 + (
        base.cum_c_n[:, :, :, 1].to(torch.int64) * 20_000_000
    )
    arc_safe_score = (
        imm_safe_n
        + base.c_safe_n.to(torch.int64) * 4_100_000
        + base.d_safe_n.to(torch.int64) * 1_850_000
    )
    eff_threat = torch.where(has_strike, base.threat_bst + imm_d_b, base.threat_norm + imm_d_n)
    # Stronger corpse appetite when growing toward coiling size; attenuated while actively coiling.
    food_mult = torch.where(has_prey[:, :, None], 5, 16)
    corpse_bonus = torch.where(
        has_prey[:, :, None], base.near_cor4 * 10_000, base.near_cor4 * 65_000
    )

    total_score = (
        arc_safe_score
        - eff_threat
        + coil_steer_score
        + strike_score
        + base.food_score * food_mult
        + corpse_bonus
        - base.wall_pen
        + jitter
    )
    steer = total_score.argmax(dim=-1)

    max_safety = len(_ARC_HORIZONS)
    chosen_strike = has_strike.gather(2, steer[:, :, None]).squeeze(2)
    chosen_c_bst = base.c_safe_b.gather(2, steer[:, :, None]).squeeze(2)
    chosen_d_bst = base.d_safe_b.gather(2, steer[:, :, None]).squeeze(2)
    chosen_near_bst = base.near_hits_bst.gather(2, steer[:, :, None]).squeeze(2)
    chosen_imm_b = imm_d_b.gather(2, steer[:, :, None]).squeeze(2)
    chosen_cor4 = base.near_cor4.gather(2, steer[:, :, None]).squeeze(2)

    orbit_seal_boost = (
        has_prey
        & (~wrap_full)
        & (len_i >= 105)
        & (r_cur >= 11 * FP_ONE)
        & (r_cur <= 44 * FP_ONE)
        & (chosen_c_bst >= max_safety - 1)
        & (chosen_d_bst >= max_safety - 2)
        & (chosen_near_bst == 0)
        & (chosen_imm_b == 0)
    )
    strike_or_follow = (chosen_strike | follow_bst) & (chosen_c_bst >= 3) & (chosen_imm_b == 0)
    corpse_sprint = (
        (~has_prey)
        & (sim.length > int(cfg.min_boost_length) + 5)
        & (chosen_c_bst >= max_safety)
        & (chosen_d_bst >= max_safety - 1)
        & (chosen_near_bst == 0)
        & (chosen_imm_b == 0)
        & (chosen_cor4 >= 2)
    )
    boost = sim.alive & (orbit_seal_boost | strike_or_follow | corpse_sprint)
    actions = steer + torch.where(
        boost, torch.full_like(steer, NUM_TURN_LEVELS), torch.zeros_like(steer)
    )
    return torch.where(sim.alive, actions, torch.full_like(actions, 2))


def corpse_vulture_actions(
    sim: GameV3Sim,
    *,
    stream_offset: int = 6000,
    _base: _TacticalBaseFrame | None = None,
) -> torch.Tensor:
    """Target corpse piles, cutting perpendicular across any rival rushing the same pile."""
    if int(sim.N) <= 1:
        return food_seeking_actions(sim, stream_offset=stream_offset)

    cfg = sim.cfg
    e_cnt = int(sim.E)
    n_cnt = int(sim.N)
    base = _base if _base is not None else _build_tactical_base_frame(sim)
    ext = _gather_extended_kinematics(sim, base)
    nn = base.nn

    hx_i = nn["hx_i"]
    hy_i = nn["hy_i"]

    # Locate top-P richest 16x16 corpse blocks in each world with zero loops.
    p_cnt = min(_MAX_CORPSE_PILES, sim.G16 * sim.G16)
    flat_cor16 = sim.corpse_grid_16x.reshape(e_cnt, -1)
    top_mass, top_idx = torch.topk(flat_cor16, k=p_cnt, dim=-1, largest=True)  # (E, P)
    gy16 = torch.div(top_idx, sim.G16, rounding_mode="floor")
    gx16 = top_idx - gy16 * sim.G16
    pile_x_ep = (((gx16 << 4) + 8) - sim.half_grid).to(torch.int64) << FP_SHIFT  # (E, P)
    pile_y_ep = (((gy16 << 4) + 8) - sim.half_grid).to(torch.int64) << FP_SHIFT
    valid_pile_ep = top_mass >= 6

    dx_ip = pile_x_ep[:, None, :] - hx_i[:, :, None]  # (E, N, P)
    dy_ip = pile_y_ep[:, None, :] - hy_i[:, :, None]
    d_ip = _isqrt_i64(dx_ip * dx_ip + dy_ip * dy_ip)
    pile_util = torch.where(
        valid_pile_ep[:, None, :] & (d_ip <= 220 * FP_ONE),
        (top_mass[:, None, :].to(torch.int64) * (1024 * FP_ONE)) // (d_ip + 18 * FP_ONE),
        torch.zeros_like(d_ip),
    )
    best_util, best_p_idx = pile_util.max(dim=-1)  # (E, N)
    has_pile = sim.alive & (best_util > 0)
    px_pile = pile_x_ep.gather(1, best_p_idx)  # (E, N)
    py_pile = pile_y_ep.gather(1, best_p_idx)
    d_self_pile = d_ip.gather(2, best_p_idx[:, :, None]).squeeze(2)

    # Detect rivals among K nearest enemies that are approaching the same corpse pile.
    v_kx = px_pile[:, :, None] - nn["hx_k"]  # (E, N, K)
    v_ky = py_pile[:, :, None] - nn["hy_k"]
    d_kp = _isqrt_i64(v_kx * v_kx + v_ky * v_ky).clamp_min(FP_ONE)
    align_k = (v_kx * nn["ux_k"] + v_ky * nn["uy_k"]) >> TRIG_SHIFT
    rival_rushing_k = (
        nn["nn_valid"]
        & has_pile[:, :, None]
        & (d_self_pile[:, :, None] <= 105 * FP_ONE)
        & (d_kp <= 85 * FP_ONE)
        & (align_k * 10 >= d_kp * 6)
    )  # Rival within 85 cells of pile & headed within ~53 deg of pile!

    rival_d2 = torch.where(rival_rushing_k, nn["nn_d2"], torch.full_like(nn["nn_d2"], _INF_DIST_SQ))
    best_riv_d2, best_riv_k = rival_d2.min(dim=-1)
    has_rival = has_pile & (best_riv_d2 < _INF_DIST_SQ)

    riv_hx = nn["hx_k"].gather(2, best_riv_k[:, :, None]).squeeze(2)
    riv_hy = nn["hy_k"].gather(2, best_riv_k[:, :, None]).squeeze(2)
    riv_ux = nn["ux_k"].gather(2, best_riv_k[:, :, None]).squeeze(2)
    riv_uy = nn["uy_k"].gather(2, best_riv_k[:, :, None]).squeeze(2)
    riv_spd = ext["cur_spd_k"].gather(2, best_riv_k[:, :, None]).squeeze(2)
    riv_rad = nn["rad_k"].gather(2, best_riv_k[:, :, None]).squeeze(2)

    # Perpendicular cross-cut target ("The Cross"): compute lateral crossing time t_intercept and
    # only cut in front when our forward projection can beat the rival's nose to the crossing point;
    # if the rival is already ahead of us, hold a 24-cell perimeter tangent off the pile.
    rel_rx = hx_i - riv_hx
    rel_ry = hy_i - riv_hy
    riv_s = (rel_rx * riv_ux + rel_ry * riv_uy) >> TRIG_SHIFT
    riv_lat = (-rel_rx * riv_uy + rel_ry * riv_ux) >> TRIG_SHIFT
    riv_side = torch.where(riv_lat >= 0, torch.ones_like(riv_lat), -torch.ones_like(riv_lat))
    can_beat_rival = has_rival & (riv_s >= (riv_lat.abs() >> 1) + 2 * FP_ONE)
    t_intercept = torch.div(riv_lat.abs(), (3 * FP_ONE) // 2, rounding_mode="floor").clamp(3, 13)
    opp_lat = -riv_side * 10 * FP_ONE
    fwd_lead = t_intercept * riv_spd + nn["rad_i"] + riv_rad + 4 * FP_ONE
    cross_x = riv_hx + ((fwd_lead * riv_ux - opp_lat * riv_uy) >> TRIG_SHIFT)
    cross_y = riv_hy + ((fwd_lead * riv_uy + opp_lat * riv_ux) >> TRIG_SHIFT)

    # Perimeter standoff around contested pile when rival is ahead of us:
    pr_dx = hx_i - px_pile
    pr_dy = hy_i - py_pile
    pr_d = d_self_pile.clamp_min(FP_ONE)
    pr_ux = (pr_dx << TRIG_SHIFT) // pr_d
    pr_uy = (pr_dy << TRIG_SHIFT) // pr_d
    perim_x = px_pile + ((24 * FP_ONE * pr_ux - 12 * FP_ONE * pr_uy * riv_side) >> TRIG_SHIFT)
    perim_y = py_pile + ((24 * FP_ONE * pr_uy + 12 * FP_ONE * pr_ux * riv_side) >> TRIG_SHIFT)
    contested_x = torch.where(can_beat_rival, cross_x, perim_x)
    contested_y = torch.where(can_beat_rival, cross_y, perim_y)

    # When no corpse pile exists, patrol at safe 44-cell perimeter standoff around the largest
    # nearby snake waiting for fights to bloom corpses.
    big_score_ij = torch.where(
        nn["valid_enemy_ij"] & (nn["d2_ij"] <= (170 * FP_ONE) ** 2),
        nn["len_i"][:, None, :],
        torch.zeros_like(nn["d2_ij"]),
    )
    max_big_len, big_idx = big_score_ij.max(dim=-1)
    has_big_lurk = sim.alive & (~has_pile) & (max_big_len >= 70)
    big_cx = ext["centroid_x"].gather(1, big_idx)
    big_cy = ext["centroid_y"].gather(1, big_idx)
    lbx = hx_i - big_cx
    lby = hy_i - big_cy
    r_big = _isqrt_i64(lbx * lbx + lby * lby).clamp_min(FP_ONE)
    eb_rx = (lbx << TRIG_SHIFT) // r_big
    eb_ry = (lby << TRIG_SHIFT) // r_big
    lurk_sign = torch.where(
        lbx * nn["uy_i"] - lby * nn["ux_i"] >= 0,
        torch.ones_like(r_big),
        -torch.ones_like(r_big),
    )
    lurk_x = big_cx + ((44 * FP_ONE * eb_rx - 14 * FP_ONE * eb_ry * lurk_sign) >> TRIG_SHIFT)
    lurk_y = big_cy + ((44 * FP_ONE * eb_ry + 14 * FP_ONE * eb_rx * lurk_sign) >> TRIG_SHIFT)

    nav_active = has_pile | has_big_lurk
    nav_x = torch.where(has_rival, contested_x, torch.where(has_pile, px_pile, lurk_x))
    nav_y = torch.where(has_rival, contested_y, torch.where(has_pile, py_pile, lurk_y))

    nav_score = _score_point_pursuit(
        hx_i,
        hy_i,
        base.px_n[:, :, :, 2],
        base.py_n[:, :, :, 2],
        nav_x,
        nav_y,
        nav_active,
        shift=10,
        min_clamp=-350_000,
        max_clamp=950_000,
    )

    imm_d_n, imm_d_b, strike_score, has_strike, follow_bst = (
        _evaluate_imminent_curved_danger_and_bow_cuts(
            sim,
            base,
            ext,
            priority_k=rival_rushing_k,
            allow_opportunistic_cuts=True,
            min_boost_margin=3,
            max_lead_cells=8,
        )
    )

    jitter_slots = (
        int(stream_offset)
        + torch.arange(n_cnt * NUM_TURN_LEVELS, dtype=torch.int64, device=sim.device)[None, :]
    )
    jitter = rng_int_torch(
        sim.seeds[:, None], sim.world_ticks[:, None] + 1, PURPOSE_SCRIPTED, jitter_slots, 64
    ).view(sim.E, n_cnt, NUM_TURN_LEVELS)

    imm_safe_n = base.cum_c_n[:, :, :, 0].to(torch.int64) * 40_000_000 + (
        base.cum_c_n[:, :, :, 1].to(torch.int64) * 20_000_000
    )
    arc_safe_score = (
        imm_safe_n
        + base.c_safe_n.to(torch.int64) * 4_100_000
        + base.d_safe_n.to(torch.int64) * 1_850_000
    )
    eff_threat = torch.where(has_strike, base.threat_bst + imm_d_b, base.threat_norm + imm_d_n)
    # Suppress blind corpse-center greed when a rival contests the pile so perpendicular cut wins!
    corpse_w = torch.where(has_rival[:, :, None], 10_000, 80_000)
    food_w = torch.where(has_rival[:, :, None], 6, 13)

    total_score = (
        arc_safe_score
        - eff_threat
        + nav_score
        + strike_score
        + base.food_score * food_w
        + base.near_cor4 * corpse_w
        - base.wall_pen
        + jitter
    )
    steer = total_score.argmax(dim=-1)

    max_safety = len(_ARC_HORIZONS)
    chosen_strike = has_strike.gather(2, steer[:, :, None]).squeeze(2)
    chosen_c_bst = base.c_safe_b.gather(2, steer[:, :, None]).squeeze(2)
    chosen_d_bst = base.d_safe_b.gather(2, steer[:, :, None]).squeeze(2)
    chosen_near_bst = base.near_hits_bst.gather(2, steer[:, :, None]).squeeze(2)
    chosen_imm_b = imm_d_b.gather(2, steer[:, :, None]).squeeze(2)
    chosen_cor4 = base.near_cor4.gather(2, steer[:, :, None]).squeeze(2)

    strike_or_follow = (chosen_strike | follow_bst) & (chosen_c_bst >= 3) & (chosen_imm_b == 0)
    intercept_rival_sprint = (
        can_beat_rival
        & (best_riv_d2 <= (44 * FP_ONE) ** 2)
        & (sim.length > int(cfg.min_boost_length) + 5)
        & (chosen_c_bst >= max_safety - 1)
        & (chosen_d_bst >= max_safety - 2)
        & (chosen_near_bst == 0)
        & (chosen_imm_b == 0)
    )
    uncontested_pile_sprint = (
        has_pile
        & (~has_rival)
        & (d_self_pile <= 36 * FP_ONE)
        & (sim.length > int(cfg.min_boost_length) + 6)
        & (chosen_c_bst >= max_safety)
        & (chosen_d_bst >= max_safety - 1)
        & (chosen_near_bst == 0)
        & (chosen_imm_b == 0)
    )
    local_corpse_sprint = (
        (~has_rival)
        & (sim.length > int(cfg.min_boost_length) + 6)
        & (chosen_c_bst >= max_safety)
        & (chosen_d_bst >= max_safety - 1)
        & (chosen_near_bst == 0)
        & (chosen_imm_b == 0)
        & (chosen_cor4 >= 2)
    )
    boost = sim.alive & (
        strike_or_follow | intercept_rival_sprint | uncontested_pile_sprint | local_corpse_sprint
    )
    actions = steer + torch.where(
        boost, torch.full_like(steer, NUM_TURN_LEVELS), torch.zeros_like(steer)
    )
    return torch.where(sim.alive, actions, torch.full_like(actions, 2))


def wall_pincher_actions(
    sim: GameV3Sim,
    *,
    stream_offset: int = 7000,
    _base: _TacticalBaseFrame | None = None,
) -> torch.Tensor:
    """Run on the inside track of enemies near the arena border and boost to squeeze them."""
    if int(sim.N) <= 1:
        return food_seeking_actions(sim, stream_offset=stream_offset)

    cfg = sim.cfg
    n_cnt = int(sim.N)
    base = _base if _base is not None else _build_tactical_base_frame(sim)
    ext = _gather_extended_kinematics(sim, base)
    nn = base.nn

    hx_i = nn["hx_i"]
    hy_i = nn["hy_i"]
    rad_i = nn["rad_i"]
    r_i = ext["r_center"]  # (E, N)
    r_arena_fp = int(cfg.arena_radius_fp)
    r_outer_fp = (r_arena_fp * 66) // 100
    r_deep_outer_fp = (r_arena_fp * 78) // 100

    # Identify pinchable enemies across all N snakes in the outer 34% border ring.
    r_j_all = r_i[:, None, :].expand(int(sim.E), n_cnt, n_cnt)
    d2_ij = nn["d2_ij"]
    d_ij = _isqrt_i64(d2_ij)
    on_inside_or_close = (r_j_all >= r_i[:, :, None] - 4 * FP_ONE) | (
        (r_j_all >= r_deep_outer_fp) & (d2_ij <= (48 * FP_ONE) ** 2)
    )
    pinch_elig_ij = (
        nn["valid_enemy_ij"]
        & (r_j_all >= r_outer_fp)
        & (d2_ij <= (95 * FP_ONE) ** 2)
        & on_inside_or_close
    )
    pinch_score_ij = torch.where(
        pinch_elig_ij,
        ((r_j_all - r_outer_fp + 8 * FP_ONE) * (1024 * FP_ONE)) // (d_ij + 14 * FP_ONE),
        torch.zeros_like(d_ij),
    )
    best_pinch_val, pinch_idx = pinch_score_ij.max(dim=-1)  # (E, N)
    has_pinch = sim.alive & (best_pinch_val > 0)

    vic_hx = hx_i.gather(1, pinch_idx)
    vic_hy = hy_i.gather(1, pinch_idx)
    vic_ux = nn["ux_i"].gather(1, pinch_idx)
    vic_uy = nn["uy_i"].gather(1, pinch_idx)
    vic_rad = rad_i.gather(1, pinch_idx)
    vic_r = r_i.gather(1, pinch_idx).clamp_min(FP_ONE)
    vic_d = d_ij.gather(2, pinch_idx[:, :, None]).squeeze(2)

    # Polar unit frame (er outward, et along victim's tangential travel direction).
    er_x = (vic_hx << TRIG_SHIFT) // vic_r
    er_y = (vic_hy << TRIG_SHIFT) // vic_r
    et_ccw_x = -er_y
    et_ccw_y = er_x
    tan_dot = (vic_ux * et_ccw_x + vic_uy * et_ccw_y) >> TRIG_SHIFT
    tan_sign = torch.where(tan_dot >= 0, torch.ones_like(tan_dot), -torch.ones_like(tan_dot))
    et_x = et_ccw_x * tan_sign
    et_y = et_ccw_y * tan_sign

    # Tangential lead of our head relative to victim along the wall: require clearing victim's
    # head disc (+ 4 cells) before angling outward to close the wall wedge cleanly without ramming.
    s_tan = ((hx_i - vic_hx) * et_x + (hy_i - vic_hy) * et_y) >> TRIG_SHIFT
    clear_lead = rad_i + vic_rad + 4 * FP_ONE
    ahead_on_inside = (s_tan >= clear_lead) & (s_tan <= 26 * FP_ONE) & (vic_r >= r_i - FP_ONE)

    max_safe_r = (max(FP_ONE, r_arena_fp - 6 * FP_ONE) - rad_i).clamp_min(FP_ONE)
    inside_r = torch.minimum((vic_r - rad_i - vic_rad - 5 * FP_ONE).clamp_min(FP_ONE), max_safe_r)
    wedge_r = torch.minimum((vic_r + 4 * FP_ONE).clamp_min(FP_ONE), max_safe_r)
    aim_r = torch.where(ahead_on_inside, wedge_r, inside_r)
    aim_tan_lead = torch.where(
        ahead_on_inside,
        torch.full_like(s_tan, 10 * FP_ONE),
        torch.full_like(s_tan, 14 * FP_ONE),
    )

    # Victim's angular ray + tangential lead projected at radius aim_r:
    raw_px = (aim_r * er_x + aim_tan_lead * et_x) >> TRIG_SHIFT
    raw_py = (aim_r * er_y + aim_tan_lead * et_y) >> TRIG_SHIFT

    pinch_nav_score = _score_point_pursuit(
        hx_i,
        hy_i,
        base.px_n[:, :, :, 2],
        base.py_n[:, :, :, 2],
        raw_px,
        raw_py,
        has_pinch,
        shift=10,
        min_clamp=-300_000,
        max_clamp=1_150_000,
    )

    pinch_is_nn_k = has_pinch[:, :, None] & (nn["nn_idx"] == pinch_idx[:, :, None])
    imm_d_n, imm_d_b, strike_score, has_strike, follow_bst = (
        _evaluate_imminent_curved_danger_and_bow_cuts(
            sim,
            base,
            ext,
            priority_k=pinch_is_nn_k,
            allow_opportunistic_cuts=True,
            min_boost_margin=3,
            max_lead_cells=7,
        )
    )

    # Custom tight wall margin (0.935 R instead of 0.84 R) so wall_pincher operates comfortably
    # near the border while _rollout_curved_arcs enforces hard boundary clearance.
    r935_fp = (r_arena_fp * 935) // 1000
    r935_sq = int(r935_fp) * int(r935_fp)
    end_x = base.px_n[:, :, :, -1].to(torch.int64)
    end_y = base.py_n[:, :, :, -1].to(torch.int64)
    edge_wall_pen = (end_x * end_x + end_y * end_y - r935_sq).clamp_min(0) >> 12

    jitter_slots = (
        int(stream_offset)
        + torch.arange(n_cnt * NUM_TURN_LEVELS, dtype=torch.int64, device=sim.device)[None, :]
    )
    jitter = rng_int_torch(
        sim.seeds[:, None], sim.world_ticks[:, None] + 1, PURPOSE_SCRIPTED, jitter_slots, 64
    ).view(sim.E, n_cnt, NUM_TURN_LEVELS)

    imm_safe_n = base.cum_c_n[:, :, :, 0].to(torch.int64) * 40_000_000 + (
        base.cum_c_n[:, :, :, 1].to(torch.int64) * 20_000_000
    )
    arc_safe_score = (
        imm_safe_n
        + base.c_safe_n.to(torch.int64) * 4_100_000
        + base.d_safe_n.to(torch.int64) * 1_850_000
    )
    eff_threat = torch.where(has_strike, base.threat_bst + imm_d_b, base.threat_norm + imm_d_n)
    food_w = torch.where(has_pinch[:, :, None], 7, 13)

    total_score = (
        arc_safe_score
        - eff_threat
        + pinch_nav_score
        + strike_score
        + base.food_score * food_w
        + base.near_cor4 * 50_000
        - edge_wall_pen
        + jitter
    )
    steer = total_score.argmax(dim=-1)

    max_safety = len(_ARC_HORIZONS)
    chosen_strike = has_strike.gather(2, steer[:, :, None]).squeeze(2)
    chosen_c_bst = base.c_safe_b.gather(2, steer[:, :, None]).squeeze(2)
    chosen_d_bst = base.d_safe_b.gather(2, steer[:, :, None]).squeeze(2)
    chosen_near_bst = base.near_hits_bst.gather(2, steer[:, :, None]).squeeze(2)
    chosen_imm_b = imm_d_b.gather(2, steer[:, :, None]).squeeze(2)
    chosen_cor4 = base.near_cor4.gather(2, steer[:, :, None]).squeeze(2)

    chosen_threat_bst = base.threat_bst.gather(2, steer[:, :, None]).squeeze(2)
    squeeze_boost = (
        has_pinch
        & (sim.length > int(cfg.min_boost_length) + 5)
        & (vic_d <= 44 * FP_ONE)
        & (r_i <= vic_r)
        & (s_tan >= -10 * FP_ONE)
        & (s_tan <= 22 * FP_ONE)
        & (chosen_c_bst >= max_safety - 1)
        & (chosen_d_bst >= max_safety - 2)
        & (chosen_near_bst == 0)
        & (chosen_imm_b == 0)
        & (chosen_threat_bst < 1_800_000)
    )
    strike_or_follow = (chosen_strike | follow_bst) & (chosen_c_bst >= 3) & (chosen_imm_b == 0)
    corpse_sprint = (
        (sim.length > int(cfg.min_boost_length) + 5)
        & (chosen_c_bst >= max_safety)
        & (chosen_d_bst >= max_safety - 1)
        & (chosen_near_bst == 0)
        & (chosen_imm_b == 0)
        & (chosen_cor4 >= 2)
    )
    boost = sim.alive & (squeeze_boost | strike_or_follow | corpse_sprint)
    actions = steer + torch.where(
        boost, torch.full_like(steer, NUM_TURN_LEVELS), torch.zeros_like(steer)
    )
    return torch.where(sim.alive, actions, torch.full_like(actions, 2))


def ambusher_actions(
    sim: GameV3Sim,
    *,
    stream_offset: int = 8000,
    _base: _TacticalBaseFrame | None = None,
) -> torch.Tensor:
    """Giant slayer: when small, position ahead of a much larger snake and boost across its path."""
    if int(sim.N) <= 1:
        return food_seeking_actions(sim, stream_offset=stream_offset)

    cfg = sim.cfg
    n_cnt = int(sim.N)
    base = _base if _base is not None else _build_tactical_base_frame(sim)
    ext = _gather_extended_kinematics(sim, base)
    nn = base.nn

    hx_i = nn["hx_i"]
    hy_i = nn["hy_i"]
    len_i = nn["len_i"]

    # Small hunter window: nimble (L <= 160) with boost fuel available (L >= min_boost_length + 2).
    is_small_hunter = sim.alive & (len_i >= int(cfg.min_boost_length) + 2) & (len_i <= 160)
    d2_ij = nn["d2_ij"]
    d_ij = _isqrt_i64(d2_ij)
    len_j_all = len_i[:, None, :].expand(int(sim.E), n_cnt, n_cnt)

    # Target much larger snakes (>= 1.8x our length and >= 40).
    giant_elig_ij = (
        nn["valid_enemy_ij"]
        & is_small_hunter[:, :, None]
        & (len_j_all >= 40)
        & (len_j_all * 10 >= len_i[:, :, None] * 18)
        & (d2_ij <= (150 * FP_ONE) ** 2)
    )
    giant_score_ij = torch.where(
        giant_elig_ij,
        (len_j_all * (1024 * FP_ONE)) // (d_ij + 22 * FP_ONE),
        torch.zeros_like(d_ij),
    )
    best_giant_val, giant_idx = giant_score_ij.max(dim=-1)  # (E, N)
    hunting_giant = is_small_hunter & (best_giant_val > 0)

    g_hx = hx_i.gather(1, giant_idx)
    g_hy = hy_i.gather(1, giant_idx)
    g_ux = nn["ux_i"].gather(1, giant_idx)
    g_uy = nn["uy_i"].gather(1, giant_idx)
    g_spd = ext["cur_spd"].gather(1, giant_idx)
    g_rad = nn["rad_i"].gather(1, giant_idx)
    g_dist = d_ij.gather(2, giant_idx[:, :, None]).squeeze(2)

    # Position in giant's forward heading frame:
    rel_gx = hx_i - g_hx
    rel_gy = hy_i - g_hy
    s_g = (rel_gx * g_ux + rel_gy * g_uy) >> TRIG_SHIFT
    lat_g = (-rel_gx * g_uy + rel_gy * g_ux) >> TRIG_SHIFT
    side_g = torch.where(lat_g >= 0, torch.ones_like(lat_g), -torch.ones_like(lat_g))

    # Phase 1: Overtake to ahead-shoulder perch (22 ticks ahead of giant, 11 cells off flank).
    perch_fwd = 22 * g_spd
    perch_lat = 11 * FP_ONE * side_g
    perch_x = g_hx + ((perch_fwd * g_ux - perch_lat * g_uy) >> TRIG_SHIFT)
    perch_y = g_hy + ((perch_fwd * g_uy + perch_lat * g_ux) >> TRIG_SHIFT)

    # Phase 2: Turn inward across the giant's path ONLY once far enough ahead of its head that our
    # 2x boost speed beats the giant's nose to the centerline by >= sum_rad + 3 cells!
    sum_rad_ig = nn["rad_i"] + g_rad
    req_ahead = ((lat_g.abs() * 3) >> 2) + sum_rad_ig + 2 * FP_ONE
    in_ambush_box = (s_g >= req_ahead) & (s_g <= 30 * FP_ONE) & (lat_g.abs() <= 20 * FP_ONE)
    t_cross = torch.div(lat_g.abs(), (3 * FP_ONE) // 2, rounding_mode="floor").clamp(2, 12)
    cut_fwd = t_cross * g_spd + sum_rad_ig + 3 * FP_ONE
    cut_lat = -side_g * 10 * FP_ONE
    cut_x = g_hx + ((cut_fwd * g_ux - cut_lat * g_uy) >> TRIG_SHIFT)
    cut_y = g_hy + ((cut_fwd * g_uy + cut_lat * g_ux) >> TRIG_SHIFT)

    ambush_aim_x = torch.where(in_ambush_box, cut_x, perch_x)
    ambush_aim_y = torch.where(in_ambush_box, cut_y, perch_y)

    ambush_nav_score = _score_point_pursuit(
        hx_i,
        hy_i,
        base.px_n[:, :, :, 2],
        base.py_n[:, :, :, 2],
        ambush_aim_x,
        ambush_aim_y,
        hunting_giant,
        shift=10,
        min_clamp=-350_000,
        max_clamp=1_050_000,
    )

    giant_is_nn_k = hunting_giant[:, :, None] & (nn["nn_idx"] == giant_idx[:, :, None])
    imm_d_n, imm_d_b, strike_score, has_strike, follow_bst = (
        _evaluate_imminent_curved_danger_and_bow_cuts(
            sim,
            base,
            ext,
            priority_k=giant_is_nn_k,
            allow_opportunistic_cuts=False,
            min_boost_margin=1,
            max_lead_cells=8,
        )
    )
    # Only execute aggressive strikes while in small giant-slayer mode; when large, play evasive!
    strike_score = torch.where(
        hunting_giant[:, :, None], strike_score, torch.zeros_like(strike_score)
    )
    has_strike = hunting_giant[:, :, None] & has_strike
    follow_bst = hunting_giant & follow_bst

    jitter_slots = (
        int(stream_offset)
        + torch.arange(n_cnt * NUM_TURN_LEVELS, dtype=torch.int64, device=sim.device)[None, :]
    )
    jitter = rng_int_torch(
        sim.seeds[:, None], sim.world_ticks[:, None] + 1, PURPOSE_SCRIPTED, jitter_slots, 64
    ).view(sim.E, n_cnt, NUM_TURN_LEVELS)

    imm_safe_n = base.cum_c_n[:, :, :, 0].to(torch.int64) * 40_000_000 + (
        base.cum_c_n[:, :, :, 1].to(torch.int64) * 20_000_000
    )
    arc_safe_score = (
        imm_safe_n
        + base.c_safe_n.to(torch.int64) * 4_200_000
        + base.d_safe_n.to(torch.int64) * 1_900_000
    )
    eff_threat = torch.where(has_strike, base.threat_bst + imm_d_b, base.threat_norm + imm_d_n)
    food_w = torch.where(hunting_giant[:, :, None], 5, 14)

    total_score = (
        arc_safe_score
        - eff_threat
        + ambush_nav_score
        + strike_score
        + base.food_score * food_w
        + base.near_cor4 * 55_000
        - base.wall_pen
        + jitter
    )
    steer = total_score.argmax(dim=-1)

    max_safety = len(_ARC_HORIZONS)
    chosen_strike = has_strike.gather(2, steer[:, :, None]).squeeze(2)
    chosen_c_bst = base.c_safe_b.gather(2, steer[:, :, None]).squeeze(2)
    chosen_d_bst = base.d_safe_b.gather(2, steer[:, :, None]).squeeze(2)
    chosen_near_bst = base.near_hits_bst.gather(2, steer[:, :, None]).squeeze(2)
    chosen_Near_norm = base.near_hits_norm.gather(2, steer[:, :, None]).squeeze(2)
    chosen_imm_b = imm_d_b.gather(2, steer[:, :, None]).squeeze(2)
    chosen_cor4 = base.near_cor4.gather(2, steer[:, :, None]).squeeze(2)

    overtake_sprint = (
        hunting_giant
        & (~in_ambush_box)
        & (len_i >= int(cfg.min_boost_length) + 6)
        & (g_dist <= 65 * FP_ONE)
        & (s_g >= -28 * FP_ONE)
        & (chosen_c_bst >= max_safety - 1)
        & (chosen_d_bst >= max_safety - 2)
        & (chosen_near_bst == 0)
        & (chosen_imm_b == 0)
    )
    ambush_cross_boost = (
        hunting_giant
        & in_ambush_box
        & (s_g <= 24 * FP_ONE)
        & (lat_g.abs() <= 16 * FP_ONE)
        & (chosen_c_bst >= 4)
        & (chosen_d_bst >= 3)
        & (chosen_near_bst == 0)
        & (chosen_imm_b == 0)
    )
    strike_or_follow = (chosen_strike | follow_bst) & (chosen_c_bst >= 3) & (chosen_imm_b == 0)
    corpse_sprint = (
        (~hunting_giant)
        & (sim.length > int(cfg.min_boost_length) + 6)
        & (chosen_c_bst >= max_safety)
        & (chosen_d_bst >= max_safety - 1)
        & (chosen_near_bst == 0)
        & (chosen_imm_b == 0)
        & (chosen_cor4 >= 2)
    )
    close_enemy = nn["nn_valid"][:, :, 0] & (nn["nn_d2"][:, :, 0] <= (13 * FP_ONE) ** 2)
    escape_boost = (
        (~hunting_giant)
        & close_enemy
        & (sim.length > int(cfg.min_boost_length) + 3)
        & (chosen_c_bst >= max_safety - 1)
        & (chosen_d_bst >= max_safety - 2)
        & (chosen_near_bst < chosen_Near_norm)
        & (chosen_imm_b == 0)
    )
    boost = sim.alive & (
        overtake_sprint | ambush_cross_boost | strike_or_follow | corpse_sprint | escape_boost
    )
    actions = steer + torch.where(
        boost, torch.full_like(steer, NUM_TURN_LEVELS), torch.zeros_like(steer)
    )
    return torch.where(sim.alive, actions, torch.full_like(actions, 2))


# ---------------------------------------------------------------------------
# Public scripted-opponent registry & shared-frame multi-opponent dispatcher
# ---------------------------------------------------------------------------

TACTICAL_SCRIPTED_OPPONENTS: frozenset[str] = frozenset(
    {
        "head_evader",
        "cut_off",
        "coiler",
        "corpse_vulture",
        "wall_pincher",
        "ambusher",
    }
)

SCRIPTED_OPPONENT_REGISTRY: dict[str, Callable[..., torch.Tensor]] = {
    "food_seeking": food_seeking_actions,
    "random_safe": random_safe_actions,
    "cardinal6_safe": cardinal6_safe_actions,
    "head_evader": head_evader_actions,
    "cut_off": cut_off_actions,
    "coiler": coiler_actions,
    "corpse_vulture": corpse_vulture_actions,
    "wall_pincher": wall_pincher_actions,
    "ambusher": ambusher_actions,
}


def scripted_multi_opponent_actions(
    sim: GameV3Sim,
    role_masks: Mapping[str, torch.Tensor],
    base_actions: torch.Tensor,
) -> torch.Tensor:
    """Fill ``(E, N)`` actions for multiple scripted policies sharing one ``_TacticalBaseFrame``."""
    if not role_masks:
        return base_actions

    tactical_count = sum(
        1 for name in role_masks if name in TACTICAL_SCRIPTED_OPPONENTS and int(sim.N) > 1
    )
    shared_base = _build_tactical_base_frame(sim) if tactical_count >= 2 else None

    out = base_actions
    for name, mask in role_masks.items():
        fn = SCRIPTED_OPPONENT_REGISTRY.get(name)
        if fn is None:
            raise ValueError(f"Unsupported opponent_policy {name!r}")
        if shared_base is not None and name in TACTICAL_SCRIPTED_OPPONENTS:
            acts = fn(sim, _base=shared_base)
        else:
            acts = fn(sim)
        out = torch.where(mask, acts, out)
    return out
