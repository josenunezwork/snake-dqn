"""Tests for opt-in Game V3 observation upgrades: TTV channels, s16 corpse LUT, and head splats."""

from __future__ import annotations

import numpy as np
import torch

from research.game_v3.config import FP_SHIFT, GameV3Config
from research.game_v3.obs import (
    CH_CORPSE_FOOD,
    CH_ENEMY_BODY,
    CH_ENEMY_BODY_TTV,
    CH_ENEMY_BOOST_T0,
    CH_ENEMY_DX_T0,
    CH_ENEMY_DY_T0,
    CH_ENEMY_HEADS_T0,
    CH_OWN_BODY,
    CH_OWN_BODY_TTV,
    DEFAULT_OBS_CONFIG,
    DEFAULT_TTV_HORIZON,
    NUM_RASTER_CHANNELS_WITH_TTV,
    LearnerIndex,
    ObsConfig,
    allocate_obs_batch,
    build_obs,
    build_obs_reference,
)
from research.game_v3.reference import ReferenceWorld
from research.game_v3.scripted import food_seeking_actions
from research.game_v3.sim import GameV3Sim
from tests.test_game_v3_invariants import (
    _clear_world,
    _place_food_cell,
    _place_snake,
    _stamp_placed_snakes,
)


def test_ttv_exact_straight_snake_pixel_clearance_countdown() -> None:
    """Hand-made straight snake: every occupied pixel clears on the exact tick predicted by TTV."""
    cfg = GameV3Config(arena_radius=120.0, num_snakes=6, ambient_food_density=0.0)
    sim = GameV3Sim(cfg, num_envs=1, device="cpu", seeds=[101])
    _clear_world(sim)

    # Spawn slot 0 at (-20.5, 0.5) facing +x (theta=0) with target length=12, seg_count=1,
    # and slot 1 nearby at (-14.5, -8.5) facing +x as a stationary-relative observer.
    _place_snake(sim, 0, 0, [(-20.5, 0.5)], theta_idx=0, length=12)
    _place_snake(sim, 0, 1, [(-14.5, -8.5)], theta_idx=0, length=10)
    _stamp_placed_snakes(sim, subtick_val=1)

    straight = torch.full((1, cfg.num_snakes), 2, dtype=torch.int64)
    # Advance 15 ticks at speed 1.0 so slot 0 reaches steady state (seg_count == length == 12).
    for _ in range(15):
        info = sim.step(straight)
        assert not bool(info.died.any().item())

    assert int(sim.length[0, 0].item()) == 12
    assert int(sim.seg_count[0, 0].item()) == 12

    ttv_cfg = ObsConfig(ttv_channels=True, ttv_horizon=255)
    obs0 = build_obs(sim, obs_config=ttv_cfg)
    assert obs0.raster_s1.shape == (1, 6, NUM_RASTER_CHANNELS_WITH_TTV, 64, 64)
    assert obs0.raster_s4.shape == (1, 6, NUM_RASTER_CHANNELS_WITH_TTV, 32, 32)
    assert obs0.raster_s16.shape == (1, 6, NUM_RASTER_CHANNELS_WITH_TTV, 32, 32)

    # Check exact world-coordinate TTV values on slot 0's s1 ego raster:
    # For theta=0 (+x), ego +y (up, decreasing row) is +x (ahead), ego +x (right) is -y.
    own_body_s1 = obs0.raster_s1[0, 0, CH_OWN_BODY].numpy()
    own_ttv_s1 = obs0.raster_s1[0, 0, CH_OWN_BODY_TTV].numpy()
    assert np.array_equal(own_body_s1 > 0, own_ttv_s1 > 0)

    # Head disc has max TTV == length == 12; tail tip has TTV == 1; all 1..12 appear!
    unique_pos_ttv = sorted(int(v) for v in np.unique(own_ttv_s1) if v > 0)
    assert unique_pos_ttv == list(
        range(1, 13)
    ), f"Expected exact TTV set 1..12, got {unique_pos_ttv}"

    # Observer slot 1 sees slot 0 in CH_ENEMY_BODY_TTV with the exact same values 1..12.
    enemy_ttv_obs1 = obs0.raster_s1[0, 1, CH_ENEMY_BODY_TTV].numpy()
    assert sorted(int(v) for v in np.unique(enemy_ttv_obs1) if v > 0) == list(range(1, 13))

    # Record world cells (gy, gx) currently occupied by slot 0 and their predicted TTV from obs0.
    hx_fp = int(sim.head_pos[0, 0, 0].item())
    hy_fp = int(sim.head_pos[0, 0, 1].item())
    cache_sz = 64
    idx_1d = np.arange(cache_sz, dtype=np.int32)
    ego_x_2x = 2 * idx_1d - (cache_sz - 1)
    ego_y_2x = (cache_sz - 1) - 2 * idx_1d
    # For theta=0: cos=32768, sin=0 -> wx_fp = hx + (ego_y_2x << 9), wy_fp = hy - (ego_x_2x << 9)
    wx_fp = np.broadcast_to(hx_fp + (ego_y_2x[:, None] << (FP_SHIFT - 1)), (cache_sz, cache_sz))
    wy_fp = np.broadcast_to(hy_fp - (ego_x_2x[None, :] << (FP_SHIFT - 1)), (cache_sz, cache_sz))
    gx_map = (wx_fp >> FP_SHIFT) + sim.half_grid
    gy_map = (wy_fp >> FP_SHIFT) + sim.half_grid

    head_gx = (hx_fp >> FP_SHIFT) + sim.half_grid
    head_gy = (hy_fp >> FP_SHIFT) + sim.half_grid
    tracked_cells: list[tuple[int, int, int]] = []
    for r in range(cache_sz):
        for c in range(cache_sz):
            t_val = int(own_ttv_s1[r, c])
            if t_val > 0:
                gx_i, gy_i = int(gx_map[r, c]), int(gy_map[r, c])
                # Current segments clear in `t_val` ticks; the two centerline cells at/ahead of
                # `head_gx` are re-stamped as the +x head moves through them (+1 at head_gx,
                # +2 at head_gx + 1).
                re_stamp = 0
                if gy_i == head_gy and gx_i == head_gx:
                    re_stamp = 1
                elif gy_i == head_gy and gx_i == head_gx + 1:
                    re_stamp = 2
                tracked_cells.append((gy_i, gx_i, t_val + re_stamp))
    assert len(tracked_cells) >= 36

    for step_d in range(1, 16):
        sim.step(straight)
        occ_grid = sim.active_occupancy_grid()[0].numpy()
        for gy_c, gx_c, clear_step in tracked_cells:
            still_occ = occ_grid[gy_c, gx_c] == 0
            if step_d < clear_step:
                assert (
                    still_occ
                ), f"Cell ({gx_c},{gy_c}) with clear_step={clear_step} cleared early at {step_d}"
            else:
                assert (
                    not still_occ
                ), f"Cell ({gx_c},{gy_c}) with clear_step={clear_step} still occupied at {step_d}"


def test_ttv_exact_snake_that_just_ate_growth_backlog() -> None:
    """A snake eating mass M pins its tail for M ticks, jumping every body cell's TTV by +M."""
    cfg = GameV3Config(arena_radius=120.0, num_snakes=6, ambient_food_density=0.0)
    sim_eat = GameV3Sim(cfg, num_envs=1, device="cpu", seeds=[202])
    sim_dry = GameV3Sim(cfg, num_envs=1, device="cpu", seeds=[202])
    for s in (sim_eat, sim_dry):
        _clear_world(s)
        _place_snake(s, 0, 0, [(-25.5, 0.5)], theta_idx=0, length=12)
        _stamp_placed_snakes(s, subtick_val=1)

    straight = torch.full((1, cfg.num_snakes), 2, dtype=torch.int64)
    for _ in range(14):
        sim_eat.step(straight)
        sim_dry.step(straight)

    assert int(sim_eat.length[0, 0].item()) == 12
    assert int(sim_eat.seg_count[0, 0].item()) == 12

    # Place a 5-mass corpse orb 1 cell directly ahead of sim_eat's head so the next step eats +5.
    head_gx = (int(sim_eat.head_pos[0, 0, 0].item()) >> FP_SHIFT) + sim_eat.half_grid
    head_gy = (int(sim_eat.head_pos[0, 0, 1].item()) >> FP_SHIFT) + sim_eat.half_grid
    _place_food_cell(sim_eat, 0, head_gx + 1, head_gy, mass=5, corpse=True)

    ttv_cfg = ObsConfig(ttv_channels=True, ttv_horizon=255)
    info_eat = sim_eat.step(straight)
    info_dry = sim_dry.step(straight)
    assert int(info_eat.mass_eaten[0, 0].item()) == 5
    assert int(info_dry.mass_eaten[0, 0].item()) == 0
    assert int(sim_eat.length[0, 0].item()) == 17
    assert int(sim_eat.seg_count[0, 0].item()) == 12  # growth backlog == 5!

    obs_eat = build_obs(sim_eat, obs_config=ttv_cfg).raster_s1[0, 0, CH_OWN_BODY_TTV].numpy()
    obs_dry = build_obs(sim_dry, obs_config=ttv_cfg).raster_s1[0, 0, CH_OWN_BODY_TTV].numpy()

    # Both snakes have the exact same head position, heading, and 12 ring segments, so they occupy
    # the exact same pixels, and EVERY occupied pixel on sim_eat has TTV == sim_dry TTV + 5!
    occ_mask = obs_dry > 0
    assert np.array_equal(obs_eat > 0, occ_mask)
    assert np.array_equal(obs_eat[occ_mask], obs_dry[occ_mask] + 5)
    assert int(obs_eat.max()) == 17
    assert int(obs_eat[occ_mask].min()) == 6  # tail clears in 1 + 5 = 6 ticks!

    # Confirm empirically: tail clears on tick 6 (occupied for 5 ticks, clear on 6th)!
    tail_r, tail_c = np.argwhere(obs_eat == 6)[0]
    hx_fp = int(sim_eat.head_pos[0, 0, 0].item())
    hy_fp = int(sim_eat.head_pos[0, 0, 1].item())
    tail_gx = ((hx_fp + ((63 - 2 * int(tail_r)) << (FP_SHIFT - 1))) >> FP_SHIFT) + sim_eat.half_grid
    tail_gy = ((hy_fp - ((2 * int(tail_c) - 63) << (FP_SHIFT - 1))) >> FP_SHIFT) + sim_eat.half_grid
    for step_d in range(1, 8):
        sim_eat.step(straight)
        still_occ = sim_eat.active_occupancy_grid()[0, tail_gy, tail_gx].item() == 0
        if step_d < 6:
            assert still_occ
        else:
            assert not still_occ


def test_ttv_dying_snake_clears_immediately_across_all_scales() -> None:
    """When a snake dies, both its own TTV and enemies' view of its body TTV drop to 0 at once."""
    cfg = GameV3Config(arena_radius=32.0, num_snakes=6, ambient_food_density=0.0)
    sim = GameV3Sim(cfg, num_envs=1, device="cpu", seeds=[303])
    _clear_world(sim)

    # Slot 0 (observer) safe near origin; slot 1 (dying snake, L=24) heading straight into +x wall.
    _place_snake(sim, 0, 0, [(-5.5, 0.5), (-4.5, 0.5), (-3.5, 0.5)], theta_idx=0, length=20)
    pts_dying = [(18.5 + float(k), 0.5) for k in range(11)]  # head at 28.5, wall at 32.0
    _place_snake(sim, 0, 1, pts_dying, theta_idx=0, length=24)
    _stamp_placed_snakes(sim, subtick_val=1)

    ttv_cfg = ObsConfig(ttv_channels=True, ttv_horizon=255)
    straight = torch.full((1, cfg.num_snakes), 2, dtype=torch.int64)

    # Step once while slot 1 is still alive -> observer slot 0 sees slot 1's TTV > 0.
    info_alive = sim.step(straight)
    assert not bool(info_alive.died[0, 1].item())
    obs_pre = build_obs(sim, obs_config=ttv_cfg)
    assert int(obs_pre.raster_s1[0, 0, CH_ENEMY_BODY_TTV].max().item()) > 0
    assert int(obs_pre.raster_s4[0, 0, CH_ENEMY_BODY_TTV].max().item()) > 0
    assert int(obs_pre.raster_s16[0, 0, CH_ENEMY_BODY_TTV].max().item()) > 0
    assert int(obs_pre.raster_s1[0, 1, CH_OWN_BODY_TTV].max().item()) == 24

    # Step until slot 1 hits the wall and dies.
    died = False
    for _ in range(5):
        info = sim.step(straight)
        if bool(info.died[0, 1].item()):
            died = True
            break
    assert died
    assert not bool(sim.alive[0, 1].item())

    obs_post = build_obs(sim, obs_config=ttv_cfg)
    # Dead snake's own rasters are completely zeroed.
    assert int(obs_post.raster_s1[0, 1].max().item()) == 0
    assert int(obs_post.raster_s4[0, 1].max().item()) == 0
    assert int(obs_post.raster_s16[0, 1].max().item()) == 0
    # Observer slot 0 sees 0 enemy body and 0 enemy TTV across all 3 scales, while corpse food > 0.
    for ras in (obs_post.raster_s1, obs_post.raster_s4, obs_post.raster_s16):
        assert int(ras[0, 0, CH_ENEMY_BODY].max().item()) == 0
        assert int(ras[0, 0, CH_ENEMY_BODY_TTV].max().item()) == 0
        assert int(ras[0, 0, CH_CORPSE_FOOD].max().item()) > 0


def test_s16_corpse_lut_fix_and_enemy_head_visibility_opt_in() -> None:
    """Verify opt-in s16 corpse LUT desaturation and max-bucket + 3x3 s1 enemy head splatting."""
    cfg = GameV3Config(arena_radius=240.0, num_snakes=8, ambient_food_density=0.0)
    sim = GameV3Sim(cfg, num_envs=1, device="cpu", seeds=[404])
    ref = ReferenceWorld(cfg, seed=404)
    _clear_world(sim)
    ref.alive.fill(False)
    ref.length.fill(0)
    ref.seg_count.fill(0)
    ref.respawn_timer.fill(10_000)
    ref.ambient_grid.fill(0)
    ref.corpse_grid.fill(0)
    ref.ambient_count = 0

    # Observer in slot 2 at origin facing +x.
    _place_snake(sim, 0, 2, [(0.5, 0.5)], theta_idx=0, length=20)
    # Small enemy in slot 0 (L=10, non-boosting, heading +x) and giant enemy in slot 5
    # (L=450, boosting, heading -x) placed within the same 4x4 / 16x16 pixel (and same 1x pixel).
    _place_snake(sim, 0, 0, [(8.6, 0.6)], theta_idx=0, length=10)
    _place_snake(sim, 0, 5, [(8.9, 0.8)], theta_idx=cfg.angle_steps // 2, length=450)
    sim.boosting[0, 5] = True
    _stamp_placed_snakes(sim, subtick_val=1)

    # Mirror snakes into ReferenceWorld for exact parity check.
    for slot in (2, 0, 5):
        ref.alive[slot] = True
        ref.boosting[slot] = bool(sim.boosting[0, slot].item())
        ref.length[slot] = int(sim.length[0, slot].item())
        ref.seg_count[slot] = 1
        ref.head_ptr[slot] = 0
        ref.theta[slot] = int(sim.theta[0, slot].item())
        ref.head_pos[slot] = sim.head_pos[0, slot].numpy()
        ref.ring_pos[slot, 0] = ref.head_pos[slot]
        ref.ring_cell[slot, 0] = sim.ring_cell[0, slot, 0].numpy()
        ref.ring_r_sq[slot, 0] = int(sim.ring_r_sq[0, slot, 0].item())
    ref._rebuild_occ_mask_and_grid()

    # Place corpse piles of mass 10..4096 in 5 distinct 16x16 blocks in front of slot 2.
    c0 = sim.half_grid
    masses = [10, 50, 250, 2048, 4096]
    for idx_m, m_val in enumerate(masses):
        gx = c0 + 32 + idx_m * 16
        gy = c0 + 16
        _place_food_cell(sim, 0, gx, gy, mass=m_val, corpse=True)
        ref.corpse_grid[gy, gx] = np.int16(m_val)

    obs_def = build_obs(sim, obs_config=DEFAULT_OBS_CONFIG)
    obs_cor = build_obs(sim, obs_config=ObsConfig(s16_corpse_lut_fix=True))
    obs_hd = build_obs(sim, obs_config=ObsConfig(enemy_head_visibility=True))
    obs_all = build_obs(
        sim,
        obs_config=ObsConfig(
            ttv_channels=True,
            ttv_horizon=DEFAULT_TTV_HORIZON,
            s16_corpse_lut_fix=True,
            enemy_head_visibility=True,
        ),
    )
    ref_all = build_obs_reference(
        ref,
        obs_config=ObsConfig(
            ttv_channels=True,
            ttv_horizon=DEFAULT_TTV_HORIZON,
            s16_corpse_lut_fix=True,
            enemy_head_visibility=True,
        ),
    )
    assert np.array_equal(obs_all.raster_s1[0].numpy(), ref_all.raster_s1)
    assert np.array_equal(obs_all.raster_s4[0].numpy(), ref_all.raster_s4)
    assert np.array_equal(obs_all.raster_s16[0].numpy(), ref_all.raster_s16)

    # 1. Verify s16 corpse LUT desaturates high-mass corpses while s1 and s4 stay untouched.
    assert torch.equal(obs_def.raster_s1, obs_cor.raster_s1)
    assert torch.equal(obs_def.raster_s4, obs_cor.raster_s4)
    def_cor_vals = sorted(
        int(v) for v in np.unique(obs_def.raster_s16[0, 2, CH_CORPSE_FOOD].numpy()) if v > 0
    )
    fix_cor_vals = sorted(
        int(v) for v in np.unique(obs_cor.raster_s16[0, 2, CH_CORPSE_FOOD].numpy()) if v > 0
    )
    # In default LUT (FOOD_LUT_MAX=2048, half_sat=4), 2048 and 4096 collide at 255 (only 4 unique)!
    assert len(def_cor_vals) == 4 and def_cor_vals[0] >= 180
    # In fixed s16 LUT (half_sat=64, max=16384), all 5 masses produce 5 strictly increasing values!
    assert fix_cor_vals == [34, 112, 203, 247, 251]

    # 2. Verify enemy head collision & 3x3 s1 kernel:
    # Both enemies (slot 0 L=10 and slot 5 L=450) map to the EXACT same pixel on s1, s4, and s16!
    bkt_small = int(sim._size_bucket_table[10].item())
    bkt_giant = int(sim._size_bucket_table[450].item())
    assert bkt_giant > bkt_small

    # Default overwrites giant slot 5 with tiny slot 0 (boost=0).
    assert int(obs_def.raster_s1[0, 2, CH_ENEMY_HEADS_T0].max().item()) == bkt_small
    assert int(obs_def.raster_s1[0, 2, CH_ENEMY_BOOST_T0].max().item()) == 0
    assert int((obs_def.raster_s1[0, 2, CH_ENEMY_HEADS_T0] > 0).sum().item()) == 1

    # Opt-in enemy_head_visibility selects giant slot 5 (boost=255, heading -x -> dy_u8 == 1)
    # on all 3 scales AND splats a 3x3 = 9-pixel patch on s1!
    for scale_ras, exp_count in (
        (obs_hd.raster_s1, 9),
        (obs_hd.raster_s4, 1),
        (obs_hd.raster_s16, 1),
    ):
        head_ch = scale_ras[0, 2, CH_ENEMY_HEADS_T0]
        nz = head_ch > 0
        assert int(nz.sum().item()) == exp_count
        assert torch.all(head_ch[nz] == bkt_giant)
        assert torch.all(scale_ras[0, 2, CH_ENEMY_BOOST_T0][nz] == 255)
        assert torch.all(scale_ras[0, 2, CH_ENEMY_DX_T0][nz] == 128)
        assert torch.all(scale_ras[0, 2, CH_ENEMY_DY_T0][nz] == 1)


def test_obs_upgrade_mps_parity_and_no_host_sync(
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    """Verify zero host syncs on prebound LearnerIndex and MPS==CPU bitwise parity."""
    cfg = GameV3Config(arena_radius=90.0, num_snakes=12, ambient_food_density=0.02)
    full_cfg = ObsConfig(
        ttv_channels=True,
        ttv_horizon=255,
        s16_corpse_lut_fix=True,
        enemy_head_visibility=True,
    )
    sim_cpu = GameV3Sim(cfg, num_envs=3, device="cpu", seeds=[11, 22, 33])
    for _ in range(10):
        sim_cpu.step(food_seeking_actions(sim_cpu))

    mask_cpu = torch.zeros((3, 12), dtype=torch.bool)
    mask_cpu[:, :6] = True
    idx_cpu = LearnerIndex(sim_cpu, mask_cpu)
    out_cpu = allocate_obs_batch(sim_cpu, idx_cpu, obs_config=full_cfg)
    # Warm static cache once before forbidding host syncs.
    build_obs(sim_cpu, idx_cpu, out=out_cpu, obs_config=full_cfg)

    if torch.backends.mps.is_available():
        sim_mps = GameV3Sim(cfg, num_envs=3, device="mps", seeds=[11, 22, 33])
        sim_mps.load_state_dict(sim_cpu.state_dict())
        idx_mps = LearnerIndex(sim_mps, mask_cpu.to("mps"))
        out_mps = allocate_obs_batch(sim_mps, idx_mps, obs_config=full_cfg)
        build_obs(sim_mps, idx_mps, out=out_mps, obs_config=full_cfg)
        for attr in ("raster_s1", "raster_s4", "raster_s16"):
            assert torch.equal(getattr(out_mps, attr).cpu(), getattr(out_cpu, attr))

    def _forbid_sync(self: torch.Tensor) -> object:
        raise AssertionError("Unexpected host synchronization inside build_obs!")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_sync)
    monkeypatch.setattr(torch.Tensor, "__bool__", _forbid_sync)
    build_obs(sim_cpu, idx_cpu, out=out_cpu, obs_config=full_cfg)
    assert out_cpu.raster_s1.shape == (18, NUM_RASTER_CHANNELS_WITH_TTV, 64, 64)


def test_ttv_lut_scratch_buffer_cached_and_reused_with_exact_hand_made_parity(
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    """TTV int32 LUT buffer is lazy (None on default 13ch) and reused in-place with exact parity."""
    from research.game_v3.obs import _get_obs_cache

    cfg = GameV3Config(arena_radius=120.0, num_snakes=6, ambient_food_density=0.0)
    sim = GameV3Sim(cfg, num_envs=1, device="cpu", seeds=[707])
    _clear_world(sim)
    _place_snake(sim, 0, 0, [(-20.5, 0.5)], theta_idx=0, length=14)
    _place_snake(sim, 0, 1, [(-14.5, -8.5)], theta_idx=0, length=10)
    _stamp_placed_snakes(sim, subtick_val=1)

    straight = torch.full((1, cfg.num_snakes), 2, dtype=torch.int64)
    for _ in range(10):
        sim.step(straight)

    # 1. Default 13-channel build_obs does NOT allocate the TTV scratch buffers.
    obs_def_a = build_obs(sim, obs_config=DEFAULT_OBS_CONFIG)
    cache = _get_obs_cache(sim)
    assert getattr(cache, "_ttv_lut_i32", None) is None
    assert getattr(cache, "_ttv_lut_u8", None) is None
    obs_def_b = build_obs(sim, obs_config=DEFAULT_OBS_CONFIG)
    assert torch.equal(obs_def_a.raster_s1, obs_def_b.raster_s1)
    assert torch.equal(obs_def_a.raster_s4, obs_def_b.raster_s4)
    assert torch.equal(obs_def_a.raster_s16, obs_def_b.raster_s16)
    assert torch.equal(obs_def_a.scalars, obs_def_b.scalars)
    assert torch.equal(obs_def_a.action_mask, obs_def_b.action_mask)

    # 2. First TTV build_obs allocates the cached LUT buffer; subsequent calls reuse it in-place
    # without allocating a new (E * N * lut_w) int32 tensor and match fresh uncached sims exactly.
    ttv_cfg = ObsConfig(ttv_channels=True, ttv_horizon=255)
    idx = LearnerIndex(sim, torch.ones((1, cfg.num_snakes), dtype=torch.bool))
    out_reuse = allocate_obs_batch(sim, idx, obs_config=ttv_cfg)
    build_obs(sim, idx, out=out_reuse, obs_config=ttv_cfg)

    lut_elems = sim.E * sim.N * cache.ttv_lut_width
    assert cache._ttv_lut_i32 is not None and cache._ttv_lut_i32.numel() == lut_elems
    assert cache._ttv_lut_u8 is not None
    ptr_i32 = cache._ttv_lut_i32.data_ptr()
    ptr_u8 = cache._ttv_lut_u8.data_ptr()

    orig_zeros = torch.zeros

    def _guard_large_ttv_zeros(*args: object, **kwargs: object) -> torch.Tensor:
        size_arg = args[0] if args else kwargs.get("size")
        if isinstance(size_arg, tuple) and len(size_arg) == 1 and int(size_arg[0]) >= lut_elems:
            raise AssertionError(f"Allocated uncached large TTV zeros tensor of size {size_arg}")
        if isinstance(size_arg, int) and size_arg >= lut_elems:
            raise AssertionError(f"Allocated uncached large TTV zeros tensor of size {size_arg}")
        return orig_zeros(*args, **kwargs)  # type: ignore[arg-type]

    for tick_i in range(6):
        if tick_i == 2:
            hx = (int(sim.head_pos[0, 0, 0].item()) >> FP_SHIFT) + sim.half_grid
            hy = (int(sim.head_pos[0, 0, 1].item()) >> FP_SHIFT) + sim.half_grid
            _place_food_cell(sim, 0, hx + 1, hy, mass=4, corpse=True)
        sim.step(straight)

        fresh_sim = GameV3Sim(cfg, num_envs=1, device="cpu", seeds=[707])
        fresh_sim.load_state_dict(sim.state_dict())
        fresh_obs = build_obs(fresh_sim, obs_config=ttv_cfg)

        with monkeypatch.context() as mp:
            mp.setattr(torch, "zeros", _guard_large_ttv_zeros)
            build_obs(sim, idx, out=out_reuse, obs_config=ttv_cfg)

        assert cache._ttv_lut_i32.data_ptr() == ptr_i32
        assert cache._ttv_lut_u8.data_ptr() == ptr_u8
        assert torch.equal(out_reuse.raster_s1, fresh_obs.raster_s1.flatten(0, 1))
        assert torch.equal(out_reuse.raster_s4, fresh_obs.raster_s4.flatten(0, 1))
        assert torch.equal(out_reuse.raster_s16, fresh_obs.raster_s16.flatten(0, 1))
        assert torch.equal(out_reuse.scalars, fresh_obs.scalars.flatten(0, 1))
        assert torch.equal(out_reuse.action_mask, fresh_obs.action_mask.flatten(0, 1))
