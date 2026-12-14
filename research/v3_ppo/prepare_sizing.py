"""Per-mode sizing (stage 2) and export caps / wall headroom (stage 3) for ``prepare``.

``_stage_size_and_memory_checks`` dispatches to the canary, ruler, train or eval sizer;
``_stage_export_caps`` validates train checkpoint export caps and the wall-guard headroom and
prints the ``V3_PPO_HEADROOM`` / ``V3_PPO_HEADROOM_BY_MODE`` / ``V3_PPO_PLAN`` lines.
Mac-side only; not shipped to Colab.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from typing import Any

from research.arena_ppo.prepare import (
    CANARY_BASE_MINUTES,
    CANARY_TIMEOUT_MINUTES,
    CANARY_WALL_GUARD_SECONDS,
    RULER_BASE_MINUTES,
    RULER_TIMEOUT_MINUTES,
    RULER_WALL_GUARD_SECONDS,
)
from research.game_v3.config import GameV3Config
from research.v3_ppo.arena_eval import EVAL_REQUIRED_EXPORTS
from research.v3_ppo.config import (
    GPU_VRAM_BUDGET_BYTES,
    FullExportMode,
    ObsLayout,
    V3PPOConfig,
    assert_resume_config_compatible,
    build_recipe_change_record,
    check_minibatch_divisibility,
    default_train_envs_for_gpu,
    estimate_train_wall_headroom,
    estimate_train_wall_headroom_by_mode,
    estimate_training_memory,
    format_minibatch_remainder_warning,
    format_recipe_overrides,
    game_config_dict_without_world_size,
    get_net_preset,
    merge_and_append_recipe_history,
    obs_layout_from_ppo_config,
    validate_checkpoint_export_caps,
    validate_memory_budget,
    validate_train_wall_headroom,
    world_size_overrides,
)
from research.v3_ppo.job import resolve_effective_train_config
from research.v3_ppo.prepare_anchor import (
    _compute_anchor_capacity_summary,
    _print_anchor_capacity_stderr,
)
from research.v3_ppo.prepare_eval import (
    _eval_mode_env,
    _resolve_and_validate_eval_layout,
    _size_eval_mode,
)
from research.v3_ppo.prepare_options import (
    FAMILY_PACKAGE,
    UNLIMITED_HOURS_TOTAL_UPDATES,
    PreparePacketOptions,
    _CappedModePlan,
    _on_by_default,
    _resume_block,
    _SizedModePlan,
    _ValidatedPacketContext,
)
from research.v3_ppo.ruler import (
    CANARY_REQUIRED_EXPORTS,
    DEFAULT_CANARY_ENVS,
    DEFAULT_CANARY_EVAL_TIMED_TICKS,
    DEFAULT_RULER_ENVS,
    DEFAULT_RULER_LEARNERS,
    DEFAULT_RULER_NETS,
    DEFAULT_RULER_ROLLOUT_LEN,
    DEFAULT_RULER_TIMED_UPDATES,
    DEFAULT_RULER_WARMUP_UPDATES,
    RULER_REQUIRED_EXPORTS,
    TRAIN_REQUIRED_EXPORTS,
    _parse_int_csv,
    _parse_nets_csv,
)
from research.v3_ppo.scripted_opponents import TACTICAL_SCRIPTED_OPPONENTS

# Per-file export caps (bytes) for the non-train modes.
_CANARY_MAX_EXPORT_BYTES: int = 320 * 1024 * 1024
_RULER_EVAL_MAX_EXPORT_BYTES: int = 128 * 1024 * 1024


def build_training_plan(
    cfg: V3PPOConfig,
    *,
    hours: float,
    expected_steps_per_sec: float,
    max_wall_seconds: float,
) -> dict[str, Any]:
    """Compute forecasted update rate and horizon for a ``train`` session.

    Args:
        cfg: Effective training config.
        hours: Session length in hours.
        expected_steps_per_sec: Forecast agent steps per second.
        max_wall_seconds: Wall guard for training.

    Returns:
        Steps per update, seconds per update, and expected updates/steps in the session.
    """
    agent_steps_per_update = int(cfg.rollout_len) * int(cfg.num_envs) * int(cfg.num_snakes)
    learner_steps_per_update = int(cfg.rollout_len) * int(cfg.total_learners)
    sec_per_update = float(agent_steps_per_update) / float(expected_steps_per_sec)
    expected_updates = int(max(1.0, math.floor(float(max_wall_seconds) / sec_per_update)))
    return {
        "hours": float(hours),
        "max_wall_seconds": float(max_wall_seconds),
        "expected_agent_steps_per_sec": float(expected_steps_per_sec),
        "agent_steps_per_update": agent_steps_per_update,
        "learner_steps_per_update": learner_steps_per_update,
        "expected_seconds_per_update": round(sec_per_update, 3),
        "expected_updates_in_session": expected_updates,
        "expected_agent_steps_in_session": expected_updates * agent_steps_per_update,
    }


def _resolve_measured_world_bytes(
    opts: PreparePacketOptions,
    cfg_obj: V3PPOConfig,
) -> int | None:
    """Resolve optional per-world packed checkpoint byte measurement from ``opts``.

    Args:
        opts: Packet options (``measured_packed_bytes_per_world`` wins over
            ``measured_checkpoint_bytes / num_envs``).
        cfg_obj: Effective training config.

    Returns:
        Measured bytes per world, or ``None`` when neither measurement was given.
    """
    eff_world_bytes = opts.measured_packed_bytes_per_world
    if eff_world_bytes is None and opts.measured_checkpoint_bytes is not None:
        if int(opts.measured_checkpoint_bytes) < 1:
            raise ValueError(
                f"measured_checkpoint_bytes must be >= 1, got {opts.measured_checkpoint_bytes}"
            )
        eff_world_bytes = max(
            1, int(math.ceil(int(opts.measured_checkpoint_bytes) / cfg_obj.num_envs))
        )
    return eff_world_bytes


_DEFAULT_TRAIN_EVAL_CFG: V3PPOConfig = V3PPOConfig()


def _train_eval_cost_scale_vs_default(
    cfg_obj: V3PPOConfig,
    *,
    default_cfg: V3PPOConfig = _DEFAULT_TRAIN_EVAL_CFG,
) -> float:
    """Return exact 1.0 for default train eval settings, else proportional wall-time multiplier.

    Args:
        cfg_obj: Effective training config.
        default_cfg: Config whose eval settings define cost 1.0.

    Returns:
        ``max(0.05, env_ratio * tick_ratio * opponent_ratio)``, or exactly ``1.0``.
    """
    default_envs = int(default_cfg.eval_envs)
    default_burnin = int(default_cfg.eval_burnin_ticks)
    default_ticks = int(default_cfg.eval_ticks)
    default_opponents = tuple(default_cfg.eval_opponents)
    if (
        int(cfg_obj.eval_envs) == default_envs
        and int(cfg_obj.eval_burnin_ticks) == default_burnin
        and int(cfg_obj.eval_ticks) == default_ticks
        and tuple(cfg_obj.eval_opponents) == default_opponents
    ):
        return 1.0
    env_ratio = float(cfg_obj.eval_envs) / float(max(1, default_envs))
    default_total_ticks = float(max(1, default_burnin + default_ticks))
    tick_ratio = (
        float(int(cfg_obj.eval_burnin_ticks) + int(cfg_obj.eval_ticks)) / default_total_ticks
    )
    opp_weights = [
        1.15 if op in TACTICAL_SCRIPTED_OPPONENTS else 1.0 for op in cfg_obj.eval_opponents
    ]
    default_opp_weights = [
        1.15 if op in TACTICAL_SCRIPTED_OPPONENTS else 1.0 for op in default_opponents
    ]
    opp_ratio = float(sum(opp_weights)) / float(max(1e-9, sum(default_opp_weights)))
    return max(0.05, env_ratio * tick_ratio * opp_ratio)


def _scale_train_canary_eval_wall_seconds(
    cfg_obj: V3PPOConfig,
    raw_canary_eval_wall: float | None,
) -> float | None:
    """Scale measured default-eval canary wall time when train eval settings are customized.

    Args:
        cfg_obj: Effective training config.
        raw_canary_eval_wall: Canary-measured default eval wall seconds, if any.

    Returns:
        The wall time unchanged for default settings, scaled (4 decimals) otherwise, or
        ``None`` without a measurement.
    """
    if raw_canary_eval_wall is None:
        return None
    scale = _train_eval_cost_scale_vs_default(cfg_obj)
    if scale == 1.0:
        return float(raw_canary_eval_wall)
    return round(float(raw_canary_eval_wall) * scale, 4)


def _canary_eval_wall_for(
    ctx: _ValidatedPacketContext,
    cfg_obj: V3PPOConfig,
) -> float | None:
    """Return the bound canary's eval wall seconds scaled to ``cfg_obj``'s eval settings."""
    return _scale_train_canary_eval_wall_seconds(
        cfg_obj,
        (
            float(ctx.canary_eval_metrics["wall_seconds"])
            if ctx.canary_eval_metrics is not None
            else None
        ),
    )


def _staged_checkpoint_bytes(ctx: _ValidatedPacketContext) -> int:
    """Return the staged prior checkpoint and historical pool bundle byte total (0 for fresh)."""
    ckpt_bytes = (
        int(ctx.prior.chosen_checkpoint["size_bytes"])
        if ctx.prior.kind == "checkpoint" and ctx.prior.chosen_checkpoint is not None
        else 0
    )
    pool_bytes = (
        len(ctx.historical_pool_spec["bundle_bytes"]) if ctx.historical_pool_spec is not None else 0
    )
    return ckpt_bytes + pool_bytes


def _size_and_validate_canary_runtime_memory(
    opts: PreparePacketOptions,
    ctx: _ValidatedPacketContext,
    *,
    canary_train_envs: int,
) -> tuple[dict[str, Any], bool]:
    """Validate GPU VRAM across canary stages (staged verify, ruler/resume, default-eval).

    Returns ``(memory_estimate, report_in_summary)`` where ``report_in_summary`` is ``True``
    when ``--mode canary`` stages a reduced-``num_envs`` LIGHT checkpoint, a FULL checkpoint,
    or a historical pool bundle (preserving byte-identical summaries for default no-prior
    packets and ``num_envs <= DEFAULT_CANARY_ENVS`` golden fixtures).
    """
    compile_on = bool(opts.compile_model)
    fast_on = _on_by_default(opts.fast_learner_ops)
    default_eval_stage_est = validate_memory_budget(
        V3PPOConfig(
            num_envs=int(canary_train_envs),
            compile_model=compile_on,
            fast_learner_ops=fast_on,
        ),
        ctx.gpu_norm,
    )
    ruler_stage_est = validate_memory_budget(
        V3PPOConfig(
            game_config=GameV3Config(arena_radius=120.0, num_snakes=12),
            num_envs=int(DEFAULT_CANARY_ENVS),
            net_size="M",
            rollout_len=4,
            compile_model=compile_on,
            fast_learner_ops=fast_on,
            eval_every_minutes=0.0,
            eval_every_updates=0,
        ),
        ctx.gpu_norm,
    )

    budget_bytes = GPU_VRAM_BUDGET_BYTES[ctx.gpu_norm]
    pool_verify_peak_bytes = 0
    if ctx.historical_pool_spec is not None:
        pool_weights_bytes = sum(
            get_net_preset(ns).memory_model_param_count * 4
            for ns in ctx.historical_pool_spec["net_sizes"]
        )
        pool_verify_peak_bytes = int(
            pool_weights_bytes + int(default_eval_stage_est["cuda_runtime_reserve_bytes"])
        )
        if pool_verify_peak_bytes > budget_bytes:
            raise ValueError(
                f"Refusing canary packet on {ctx.gpu_norm}: staged historical_pool verification "
                f"({pool_verify_peak_bytes / 1e9:.2f} GB) exceeds "
                f"{budget_bytes / 1e9:.2f} GB budget."
            )

    stage1_est: dict[str, Any] | None = None
    staged_cfg = ctx.prior.staged_base_cfg if ctx.prior.kind == "checkpoint" else None
    ckpt_kind = "none"
    verified_num_envs = 0
    if staged_cfg is not None:
        if staged_cfg.league_enabled and "research/v3_ppo/league.py" not in ctx.source_paths:
            raise ValueError(
                f"Pinned commit {ctx.resolved_commit} is missing research/v3_ppo/league.py "
                "required for opponent league"
            )
        if (
            any(
                op in TACTICAL_SCRIPTED_OPPONENTS
                for op in staged_cfg.resolved_league_scripted_opponents
            )
            and "research/v3_ppo/scripted_opponents.py" not in ctx.source_paths
        ):
            raise ValueError(
                f"Pinned commit {ctx.resolved_commit} is missing "
                "research/v3_ppo/scripted_opponents.py required for tactical "
                "league_scripted_opponents"
            )
        ckpt_kind = str((ctx.prior.chosen_checkpoint or {}).get("kind", "light"))
        if ckpt_kind == "full":
            verified_num_envs = int(staged_cfg.num_envs)
        else:
            verify_cap = min(max(2, int(DEFAULT_CANARY_ENVS)), max(1, int(canary_train_envs)))
            verified_num_envs = min(int(staged_cfg.num_envs), verify_cap)
        stage1_verify_cfg = replace(
            staged_cfg,
            num_envs=verified_num_envs,
            eval_every_minutes=0.0,
            eval_every_updates=0,
            compile_model=False,
        )
        stage1_est = validate_memory_budget(stage1_verify_cfg, ctx.gpu_norm)

    peak_bytes = max(
        int(default_eval_stage_est["estimated_peak_bytes"]),
        int(ruler_stage_est["estimated_peak_bytes"]),
        int(stage1_est["estimated_peak_bytes"]) if stage1_est is not None else 0,
        int(pool_verify_peak_bytes),
    )
    canary_mem_est: dict[str, Any] = {
        "gpu": ctx.gpu_norm,
        "gpu_budget_bytes": int(budget_bytes),
        "gpu_budget_gb": round(budget_bytes / 1.0e9, 3),
        "fits_gpu_budget": bool(peak_bytes <= budget_bytes),
        "estimated_peak_bytes": int(peak_bytes),
        "estimated_peak_gb": round(peak_bytes / 1.0e9, 3),
        "estimated_peak_gib": round(peak_bytes / float(1024**3), 3),
        "headroom_bytes": int(budget_bytes - peak_bytes),
        "canary_resident_train_envs": int(canary_train_envs),
        "default_eval_stage_peak_bytes": int(default_eval_stage_est["estimated_peak_bytes"]),
        "default_eval_stage_peak_gb": float(default_eval_stage_est["estimated_peak_gb"]),
        "ruler_stage_peak_bytes": int(ruler_stage_est["estimated_peak_bytes"]),
    }
    if stage1_est is not None and staged_cfg is not None:
        canary_mem_est["staged_checkpoint_kind"] = ckpt_kind
        canary_mem_est["staged_checkpoint_num_envs"] = int(staged_cfg.num_envs)
        canary_mem_est["staged_verify_num_envs"] = int(verified_num_envs)
        canary_mem_est["staged_verify_peak_bytes"] = int(stage1_est["estimated_peak_bytes"])
        canary_mem_est["staged_verify_peak_gb"] = float(stage1_est["estimated_peak_gb"])
    if pool_verify_peak_bytes > 0:
        canary_mem_est["historical_pool_verify_peak_bytes"] = int(pool_verify_peak_bytes)

    if staged_cfg is not None or ctx.historical_pool_spec is not None:
        print(
            f"V3_PPO_CANARY_MEMORY {json.dumps(canary_mem_est, sort_keys=True)}",
            file=sys.stderr,
            flush=True,
        )
    report_in_summary = bool(
        ctx.historical_pool_spec is not None
        or (
            staged_cfg is not None
            and (verified_num_envs < int(staged_cfg.num_envs) or ckpt_kind == "full")
        )
    )
    return canary_mem_est, report_in_summary


def _size_canary_mode(
    opts: PreparePacketOptions,
    ctx: _ValidatedPacketContext,
) -> _SizedModePlan:
    """Size a family canary, optionally with an eval smoke for the given eval policies.

    Args:
        opts: Packet options.
        ctx: Validated packet context.

    Returns:
        The sized canary plan (fixed 15 min base / 30 min timeout, short-canary exemption).
    """
    est_minutes = CANARY_BASE_MINUTES
    timeout_minutes = CANARY_TIMEOUT_MINUTES
    base_sec = est_minutes * 60.0
    eff_sec = timeout_minutes * 60.0
    max_wall_sec_int = int(CANARY_WALL_GUARD_SECONDS)
    canary_train_envs = int(default_train_envs_for_gpu(ctx.gpu_norm))
    extra_env: dict[str, str] = {
        "V3_PPO_MAX_WALL_SECONDS": str(max_wall_sec_int),
        "V3_PPO_CANARY_TRAIN_ENVS": str(canary_train_envs),
        "SNAKE_COLAB_CANARY": "1",
        "SNAKE_COLAB_CANARY_PACKAGE": FAMILY_PACKAGE,
    }
    if opts.compile_model is True:
        extra_env["V3_PPO_COMPILE"] = "1"
    elif opts.compile_model is False:
        extra_env["V3_PPO_COMPILE"] = "0"
    if opts.fast_learner_ops is False:
        extra_env["V3_PPO_FAST_LEARNER_OPS"] = "0"

    canary_runtime_mem, report_canary_mem = _size_and_validate_canary_runtime_memory(
        opts,
        ctx,
        canary_train_envs=canary_train_envs,
    )

    required_exports = list(CANARY_REQUIRED_EXPORTS)
    eval_policy_specs: tuple[dict[str, Any], ...] = ()
    memory_estimate: dict[str, Any] | None = canary_runtime_mem if report_canary_mem else None
    anchor_ledger_spec: dict[str, Any] | None = None
    anchor_capacity: dict[str, Any] | None = None
    if opts.has_eval_inputs:
        layout = _resolve_and_validate_eval_layout(opts, ctx)
        policy_specs = layout["policy_specs"]
        use_weights_only = bool(layout["use_weights_only"])
        eff_eval_mode = str(layout["eff_eval_mode"])
        anchor_ledger_spec = (
            dict(layout["anchor_ledger_spec"]) if eff_eval_mode in ("anchor", "intruder") else None
        )
        extra_env["V3_PPO_EVAL_MODE"] = eff_eval_mode
        extra_env["V3_PPO_EVAL_NUM_ENVS"] = str(int(layout["eff_envs"]))
        extra_env["V3_PPO_CANARY_EVAL_TICKS"] = str(int(DEFAULT_CANARY_EVAL_TIMED_TICKS))
        extra_env["V3_PPO_AMP"] = "1" if _on_by_default(opts.amp) else "0"
        extra_env["V3_PPO_CHANNELS_LAST"] = "1" if _on_by_default(opts.use_channels_last) else "0"
        extra_env.update(
            _eval_mode_env(
                opts,
                eff_eval_mode=eff_eval_mode,
                eff_learner_slots=int(layout["eff_learner_slots"]),
                eff_pairs_per_batch=int(layout["eff_pairs_per_batch"]),
                anchor_ledger_spec=anchor_ledger_spec,
                mode_options=layout.get("mode_options"),
            )
        )
        if opts.arena_radius is not None:
            extra_env["V3_PPO_EVAL_ARENA_RADIUS"] = repr(float(opts.arena_radius))
        if opts.num_snakes is not None:
            extra_env["V3_PPO_EVAL_NUM_SNAKES"] = str(int(opts.num_snakes))
        if anchor_ledger_spec is not None and eff_eval_mode == "anchor":
            anchor_capacity = _compute_anchor_capacity_summary(
                gpu_norm=ctx.gpu_norm,
                candidate_net_sizes=layout["candidate_net_sizes"],
                reference_net_sizes=layout["reference_net_sizes"],
                scripted_opponents=tuple(anchor_ledger_spec["scripted_opponents"]),
                opponent_seat_counts=anchor_ledger_spec.get("opponent_seat_counts"),
                eff_envs=int(layout["eff_envs"]),
                eff_learner_slots=int(layout["eff_learner_slots"]),
                eff_burnin=int(layout["eff_burnin"]),
                eff_window=int(layout["eff_window"]),
                n_snakes=int(layout["n_snakes"]),
                use_weights_only=use_weights_only,
                session_cap_min=float(opts.eval_session_minutes),
                measured_or_assumed_ms_per_tick=None,
                prior_unit_sizes=[int(p.stat().st_size) for p in ctx.prior.eval_candidate_paths],
                is_canary=True,
                temperatures_per_checkpoint=int(layout.get("temperatures_per_checkpoint", 1)),
                timing_source="canary_stage_model",
            )
            _print_anchor_capacity_stderr(anchor_capacity)
        required_exports = [*CANARY_REQUIRED_EXPORTS, *EVAL_REQUIRED_EXPORTS]
        eval_policy_specs = tuple(
            {
                **sp,
                "weights_only": use_weights_only,
                **({"trunk_bf16": True} if opts.eval_trunk_bf16 else {}),
            }
            for sp in policy_specs
        )
        memory_estimate = dict(layout["memory_estimate"])

    return _SizedModePlan(
        job_id=f"v3-ppo-canary-{ctx.gpu_slug}-{opts.attempt}",
        est_minutes=est_minutes,
        timeout_minutes=timeout_minutes,
        base_sec=base_sec,
        eff_sec=eff_sec,
        max_wall_sec_int=max_wall_sec_int,
        extra_env=extra_env,
        required_exports=required_exports,
        resume_fields={
            "resume_exemption": {
                "kind": "short-canary",
                "reason": (
                    f"Game V3.1 PPO {ctx.gpu_norm} family canary probe (15 min base / 30 min "
                    "timeout): tiny S/M ruler + 2-update FULL-resume + 1 default eval"
                ),
            }
        },
        canary_block=ctx.canary_block,
        memory_estimate=memory_estimate,
        eval_policy_specs=eval_policy_specs,
        anchor_ledger_spec=anchor_ledger_spec,
        anchor_capacity=anchor_capacity,
    )


def _size_ruler_mode(
    opts: PreparePacketOptions,
    ctx: _ValidatedPacketContext,
) -> _SizedModePlan:
    """Size a throughput/VRAM ruler over the requested envs x nets x learners grid.

    Args:
        opts: Packet options.
        ctx: Validated packet context.

    Returns:
        The sized ruler plan (acceptance exemption, <= 60 min runaway guard by default).

    Raises:
        ValueError: Invalid ruler settings or no requested cell fits the GPU VRAM budget.
    """
    if opts.ruler_base_minutes is not None:
        if not math.isfinite(opts.ruler_base_minutes) or not (
            3.0 <= float(opts.ruler_base_minutes) <= 30.0
        ):
            raise ValueError(
                f"--ruler-base-minutes must be in [3.0, 30.0], got {opts.ruler_base_minutes}"
            )
        est_minutes = round(float(opts.ruler_base_minutes), 2)
        timeout_minutes = round(2.0 * est_minutes, 2)
        headroom_min = min(8.0, max(2.0, 0.2 * timeout_minutes))
        wall_guard_sec = int(max(60.0, (timeout_minutes - headroom_min) * 60.0))
    else:
        est_minutes = RULER_BASE_MINUTES
        timeout_minutes = RULER_TIMEOUT_MINUTES
        wall_guard_sec = int(RULER_WALL_GUARD_SECONDS)

    parsed_envs = (
        list(DEFAULT_RULER_ENVS) if opts.ruler_envs is None else _parse_int_csv(opts.ruler_envs)
    )
    parsed_nets = (
        list(DEFAULT_RULER_NETS) if opts.ruler_nets is None else _parse_nets_csv(opts.ruler_nets)
    )
    parsed_learners = (
        list(DEFAULT_RULER_LEARNERS)
        if opts.ruler_learners is None
        else _parse_int_csv(opts.ruler_learners)
    )
    eff_r_snakes = 24 if opts.num_snakes is None else int(opts.num_snakes)
    eff_r_radius = 600.0 if opts.arena_radius is None else float(opts.arena_radius)
    eff_r_rollout = int(opts.ruler_rollout_len)
    eff_r_warmup = int(opts.ruler_warmup_updates)
    eff_r_timed = int(opts.ruler_timed_updates)
    if eff_r_rollout < 1:
        raise ValueError(f"--ruler-rollout-len must be >= 1, got {eff_r_rollout}")
    if eff_r_warmup < 0:
        raise ValueError(f"--ruler-warmup-updates must be >= 0, got {eff_r_warmup}")
    if eff_r_timed < 1:
        raise ValueError(f"--ruler-timed-updates must be >= 1, got {eff_r_timed}")

    eff_r_amp = _on_by_default(opts.amp)
    eff_r_cl = _on_by_default(opts.use_channels_last)
    eff_r_fast = _on_by_default(opts.fast_learner_ops)

    if any(k < 1 or k > eff_r_snakes for k in parsed_learners):
        raise ValueError(f"ruler learners {parsed_learners} must be within [1, {eff_r_snakes}]")

    ruler_game_cfg = GameV3Config(
        arena_radius=eff_r_radius,
        num_snakes=eff_r_snakes,
        max_life_ticks=0,
    )
    budget_bytes = GPU_VRAM_BUDGET_BYTES[ctx.gpu_norm]
    fitting_cells: list[str] = []
    smallest_est_bytes: int | None = None
    for e_val in parsed_envs:
        for n_sz in parsed_nets:
            for k_val in parsed_learners:
                cell_cfg = V3PPOConfig(
                    game_config=ruler_game_cfg,
                    num_envs=int(e_val),
                    learner_slots=int(k_val),
                    net_size=n_sz,
                    amp=eff_r_amp,
                    use_channels_last=eff_r_cl,
                    fast_learner_ops=eff_r_fast,
                    rollout_len=eff_r_rollout,
                    eval_every_minutes=0.0,
                    eval_every_updates=0,
                )
                est = estimate_training_memory(cell_cfg)
                tot_b = int(est["estimated_peak_bytes"])
                if smallest_est_bytes is None or tot_b < smallest_est_bytes:
                    smallest_est_bytes = tot_b
                if tot_b <= budget_bytes:
                    fitting_cells.append(f"E{e_val}_{n_sz}_L{k_val}")

    if not fitting_cells:
        raise ValueError(
            f"Refusing ruler packet on {ctx.gpu_norm}: zero requested ruler cells fit within "
            f"{budget_bytes / 1e9:.2f} GB budget (smallest cell estimated at "
            f"{(smallest_est_bytes or 0) / 1e9:.2f} GB)."
        )
    memory_estimate = {
        "gpu": ctx.gpu_norm,
        "budget_bytes": budget_bytes,
        "fitting_cells": fitting_cells,
        "total_requested_cells": len(parsed_envs) * len(parsed_nets) * len(parsed_learners),
    }

    extra_env: dict[str, str] = {"V3_PPO_MAX_WALL_SECONDS": str(wall_guard_sec)}
    if opts.ruler_envs is not None:
        extra_env["V3_PPO_RULER_ENVS"] = ",".join(str(v) for v in parsed_envs)
    if opts.ruler_nets is not None:
        extra_env["V3_PPO_RULER_NETS"] = ",".join(parsed_nets)
    if opts.ruler_learners is not None:
        extra_env["V3_PPO_RULER_LEARNERS"] = ",".join(str(v) for v in parsed_learners)
    if opts.arena_radius is not None:
        extra_env["V3_PPO_ARENA_RADIUS"] = str(eff_r_radius)
    if opts.num_snakes is not None:
        extra_env["V3_PPO_NUM_SNAKES"] = str(eff_r_snakes)
    if eff_r_rollout != DEFAULT_RULER_ROLLOUT_LEN:
        extra_env["V3_PPO_RULER_ROLLOUT_LEN"] = str(eff_r_rollout)
    if eff_r_warmup != DEFAULT_RULER_WARMUP_UPDATES:
        extra_env["V3_PPO_RULER_WARMUP_UPDATES"] = str(eff_r_warmup)
    if eff_r_timed != DEFAULT_RULER_TIMED_UPDATES:
        extra_env["V3_PPO_RULER_TIMED_UPDATES"] = str(eff_r_timed)
    extra_env["V3_PPO_AMP"] = "1" if eff_r_amp else "0"
    extra_env["V3_PPO_CHANNELS_LAST"] = "1" if eff_r_cl else "0"
    if opts.include_fp32:
        extra_env["V3_PPO_INCLUDE_FP32"] = "1"
    if opts.compile_model is True:
        extra_env["V3_PPO_COMPILE"] = "1"
    elif opts.compile_model is False:
        extra_env["V3_PPO_COMPILE"] = "0"
    if not eff_r_fast:
        extra_env["V3_PPO_FAST_LEARNER_OPS"] = "0"

    return _SizedModePlan(
        job_id=f"v3-ppo-ruler-{ctx.gpu_slug}-{opts.attempt}",
        est_minutes=est_minutes,
        timeout_minutes=timeout_minutes,
        base_sec=est_minutes * 60.0,
        eff_sec=timeout_minutes * 60.0,
        max_wall_sec_int=wall_guard_sec,
        extra_env=extra_env,
        required_exports=list(RULER_REQUIRED_EXPORTS),
        resume_fields={
            "resume_exemption": {
                "kind": "acceptance",
                "reason": (
                    f"Game V3.1 PPO {ctx.gpu_norm} throughput, stage-split & VRAM ruler "
                    "(<=60m runaway guard; per-cell create-only JSONs + signal-safe result)"
                ),
            }
        },
        canary_block=ctx.canary_block,
        memory_estimate=memory_estimate,
    )


def _train_cli_namespace(
    opts: PreparePacketOptions,
    ctx: _ValidatedPacketContext,
    *,
    eval_estimated_seconds: float | None,
) -> argparse.Namespace:
    """Build the ``ppo`` CLI namespace that ``resolve_effective_train_config`` resolves.

    Only flags ``prepare`` forwards are set; every other ``ppo`` flag stays ``None`` so the
    base config (``--ppo-config-json``, prior checkpoint, or defaults) applies.

    Args:
        opts: Packet options.
        ctx: Validated packet context (output path).
        eval_estimated_seconds: Effective eval wall estimate to forward (or ``None``).

    Returns:
        The namespace.
    """
    return argparse.Namespace(
        output_dir=ctx.out_path,
        work_dir=None,
        device="cuda",
        input_dir=None,
        ledger=None,
        config_json=None,
        recipe_json=opts.recipe_json,
        num_envs=opts.num_envs,
        num_snakes=opts.num_snakes,
        arena_radius=opts.arena_radius,
        learner_slots=opts.learner_slots,
        opponent_policy=opts.opponent_policy,
        net_size=opts.net_size,
        rollout_len=opts.rollout_len,
        total_updates=None,
        ppo_epochs=None,
        minibatch_size=None,
        lr=None,
        light_checkpoint_interval_sec=None,
        full_checkpoint_interval_sec=None,
        full_exports=opts.full_exports,
        max_periodic_full_exports=opts.max_periodic_full_exports,
        light_resume_margin_minutes=opts.light_resume_margin_minutes,
        checkpoint_shard_bytes=None,
        checkpoint_every_updates=None,
        full_checkpoint_every_updates=None,
        eval_every_minutes=opts.eval_every_minutes,
        eval_every_updates=opts.eval_every_updates,
        eval_envs=opts.eval_envs,
        eval_burnin_ticks=opts.eval_burnin_ticks,
        eval_ticks=(opts.eval_ticks if opts.eval_ticks is not None else opts.eval_window_ticks),
        eval_opponents=opts.eval_opponents,
        eval_estimated_seconds=eval_estimated_seconds,
        seed=None,
        compile=opts.compile_model,
        fast_learner_ops=opts.fast_learner_ops,
        amp=opts.amp,
        use_channels_last=opts.use_channels_last,
        obs_ttv_channels=opts.obs_ttv_channels,
        obs_ttv_horizon=opts.obs_ttv_horizon,
        obs_s16_corpse_lut_fix=opts.obs_s16_corpse_lut_fix,
        obs_enemy_head_visibility=opts.obs_enemy_head_visibility,
        obs_warm_start_adapter=opts.obs_warm_start_adapter,
        max_wall_seconds=None,
        max_session_export_bytes=None,
    )


def _size_train_mode(
    opts: PreparePacketOptions,
    ctx: _ValidatedPacketContext,
) -> _SizedModePlan:
    """Resolve the effective train config and size the session's wall guard and VRAM.

    Args:
        opts: Packet options.
        ctx: Validated packet context (prior checkpoint, canary eval metrics).

    Returns:
        The sized train plan (timeout = ``hours``, est = half, headroom-derived wall guard).

    Raises:
        ValueError: Invalid hours/forecast, incompatible continuation config, or VRAM.
    """
    if not math.isfinite(opts.hours) or opts.hours <= 0:
        raise ValueError(f"--hours must be finite and positive, got {opts.hours}")
    timeout_minutes = round(float(opts.hours) * 60.0, 2)
    if timeout_minutes < 6.0:
        raise ValueError(f"--hours results in timeout_minutes={timeout_minutes} < 6.0 min")
    est_minutes = round(timeout_minutes / 2.0, 2)
    base_sec = est_minutes * 60.0
    eff_sec = timeout_minutes * 60.0

    staged_base_cfg = ctx.prior.staged_base_cfg
    base_cfg = opts.ppo_config or staged_base_cfg or V3PPOConfig()
    # Only an explicit `--full-exports` or `--max-periodic-full-exports` flag selects a non-`none`
    # export mode; config dumps (`--ppo-config-json` / prior checkpoint config) never silently
    # opt into `periodic` or `final`.
    default_full_mode: FullExportMode = "none"

    default_eval_est = float(V3PPOConfig().eval_estimated_seconds)
    caller_overrode_eval_est = (
        opts.eval_estimated_seconds is not None
        or bool(opts.explicit_eval_estimated_seconds)
        or (
            opts.ppo_config is not None
            and float(opts.ppo_config.eval_estimated_seconds) != default_eval_est
        )
    )
    eff_eval_est: float | None = None
    if opts.eval_estimated_seconds is not None:
        eff_eval_est = float(opts.eval_estimated_seconds)
    elif not caller_overrode_eval_est and ctx.canary_eval_metrics is not None:
        eff_eval_est = float(ctx.canary_eval_metrics["wall_seconds"])

    eff_train = resolve_effective_train_config(
        _train_cli_namespace(opts, ctx, eval_estimated_seconds=eff_eval_est),
        environ={},
        base_cfg=base_cfg,
        recipe_overrides=opts.recipe_overrides,
        default_full_exports=default_full_mode,
        forbid_recipe_scalar_conflict=True,
    )
    cfg_obj = eff_train.cfg
    eval_scale = _train_eval_cost_scale_vs_default(cfg_obj)
    if eval_scale != 1.0 and not caller_overrode_eval_est:
        cfg_obj = replace(
            cfg_obj,
            eval_estimated_seconds=round(float(cfg_obj.eval_estimated_seconds) * eval_scale, 2),
        )

    recipe_change_rec: dict[str, Any] | None = None
    if staged_base_cfg is not None:
        prior_is_light = (
            ctx.prior.chosen_checkpoint is not None
            and ctx.prior.chosen_checkpoint.get("kind") == "light"
        )
        assert_resume_config_compatible(
            staged_base_cfg,
            cfg_obj,
            allow_recipe_change=bool(opts.allow_recipe_change),
            allow_num_envs_change=prior_is_light,
            allow_world_size_change=prior_is_light,
            context="Continuation checkpoint config mismatch",
            reference_label="ckpt",
            candidate_label="requested",
        )
        if (
            ctx.prior.chosen_checkpoint is not None
            and ctx.prior.chosen_checkpoint.get("kind") == "full"
            and (
                staged_base_cfg.resolved_learner_slots != cfg_obj.resolved_learner_slots
                or staged_base_cfg.league_enabled != cfg_obj.league_enabled
                or staged_base_cfg.league_historical_slots != cfg_obj.league_historical_slots
                or staged_base_cfg.league_scripted_slots != cfg_obj.league_scripted_slots
            )
        ):
            raise ValueError(
                "Changing learner_slots or league_*_slots on continuation requires a LIGHT "
                "checkpoint (not a simulator FULL checkpoint)."
            )
        chosen_u = int((ctx.prior.chosen_checkpoint or {}).get("updates_completed", 0))
        recipe_change_rec = (
            build_recipe_change_record(
                update=chosen_u,
                reference=staged_base_cfg,
                candidate=cfg_obj,
                include_num_envs=prior_is_light,
            )
            if (opts.allow_recipe_change or prior_is_light)
            else None
        )
        if staged_base_cfg.recipe_change_history or recipe_change_rec is not None:
            cfg_obj = merge_and_append_recipe_history(
                prior_history=staged_base_cfg.recipe_change_history,
                current_cfg=cfg_obj,
                new_record=recipe_change_rec,
            )

    if cfg_obj.league_enabled and "research/v3_ppo/league.py" not in ctx.source_paths:
        raise ValueError(
            f"Pinned commit {ctx.resolved_commit} is missing research/v3_ppo/league.py "
            "required for opponent league"
        )
    if (
        any(op in TACTICAL_SCRIPTED_OPPONENTS for op in cfg_obj.resolved_league_scripted_opponents)
        and "research/v3_ppo/scripted_opponents.py" not in ctx.source_paths
    ):
        raise ValueError(
            f"Pinned commit {ctx.resolved_commit} is missing research/v3_ppo/scripted_opponents.py "
            "required for tactical league_scripted_opponents"
        )
    pool_obs_layouts: list[ObsLayout] | None = None
    if ctx.historical_pool_spec is not None:
        if int(cfg_obj.league_historical_slots) <= 0:
            raise ValueError(
                "--historical-pool requires league_historical_slots > 0 in the training recipe"
            )
        if ctx.historical_pool_spec.get("trunk_bf16") and not bool(cfg_obj.amp):
            raise ValueError(
                "--historical-pool-trunk-bf16 needs amp on in the training config (frozen "
                "opponents must run under CUDA bf16 autocast)"
            )
        if game_config_dict_without_world_size(
            ctx.historical_pool_spec["game_config"]
        ) != game_config_dict_without_world_size(cfg_obj.game_config):
            raise ValueError(
                "Incompatible game_config between --historical-pool checkpoints and training config"
            )
        expected_pool_geom = obs_layout_from_ppo_config(cfg_obj).geometry_key()
        pool_obs_layouts = []
        for rec in ctx.historical_pool_spec["records"]:
            raw_rec_layout = rec.get("obs_layout")
            rec_layout = (
                ObsLayout.from_dict(raw_rec_layout) if isinstance(raw_rec_layout, dict) else None
            )
            if rec_layout is None or rec_layout.geometry_key() != expected_pool_geom:
                raise ValueError(
                    "Incompatible obs_layout geometry between --historical-pool checkpoints and "
                    "training config"
                )
            pool_obs_layouts.append(rec_layout)
    elif (
        int(cfg_obj.league_historical_slots) > 0
        and int(cfg_obj.league_self_snapshot_every_updates) <= 0
    ):
        raise ValueError(
            "league_historical_slots > 0 requires --historical-pool checkpoints and/or "
            "league_self_snapshot_every_updates > 0"
        )

    memory_estimate = validate_memory_budget(
        cfg_obj,
        ctx.gpu_norm,
        historical_pool_net_sizes=(
            ctx.historical_pool_spec["net_sizes"] if ctx.historical_pool_spec is not None else None
        ),
        historical_pool_obs_layouts=pool_obs_layouts,
    )
    minibatch_remainder = check_minibatch_divisibility(cfg_obj)

    wall_headroom = estimate_train_wall_headroom(
        cfg_obj,
        gpu=ctx.gpu_norm,
        session_seconds=eff_sec,
        canary_eval_wall_seconds=_canary_eval_wall_for(ctx, cfg_obj),
        measured_packed_bytes_per_world=_resolve_measured_world_bytes(opts, cfg_obj),
        staged_input_bytes=_staged_checkpoint_bytes(ctx),
    )
    max_wall_sec_int = max(1, int(wall_headroom["max_wall_seconds"]))

    training_plan: dict[str, Any] | None = None
    if opts.expected_steps_per_sec is not None:
        if (
            not math.isfinite(opts.expected_steps_per_sec)
            or float(opts.expected_steps_per_sec) <= 0.0
        ):
            raise ValueError(
                "expected_steps_per_sec must be finite and > 0, "
                f"got {opts.expected_steps_per_sec}"
            )
        steps_per_update = (
            int(cfg_obj.rollout_len) * int(cfg_obj.num_envs) * int(cfg_obj.num_snakes)
        )
        expected_sec_per_update = float(steps_per_update) / float(opts.expected_steps_per_sec)
        if expected_sec_per_update > 0.5 * eff_sec:
            raise ValueError(
                f"Refusing train packet whose single update "
                f"({expected_sec_per_update:.1f} s at {opts.expected_steps_per_sec:.1f} "
                f"steps/s) exceeds half the {opts.hours:g} h session ({0.5 * eff_sec:.1f} s)."
            )
        training_plan = build_training_plan(
            cfg_obj,
            hours=float(opts.hours),
            expected_steps_per_sec=float(opts.expected_steps_per_sec),
            max_wall_seconds=float(max_wall_sec_int),
        )

    train_extra_env = {"V3_PPO_MAX_WALL_SECONDS": str(max_wall_sec_int)}
    if opts.log_update_times:
        train_extra_env["V3_PPO_LOG_UPDATE_TIMES"] = "1"

    return _SizedModePlan(
        job_id=f"v3-ppo-train-{ctx.gpu_slug}-{opts.attempt}",
        est_minutes=est_minutes,
        timeout_minutes=timeout_minutes,
        base_sec=base_sec,
        eff_sec=eff_sec,
        max_wall_sec_int=max_wall_sec_int,
        extra_env=train_extra_env,
        required_exports=list(TRAIN_REQUIRED_EXPORTS),
        resume_fields=_resume_block("checkpoint"),
        canary_block=ctx.canary_block,
        train_cfg=cfg_obj,
        training_plan=training_plan,
        memory_estimate=memory_estimate,
        wall_headroom=wall_headroom,
        recipe_overrides=eff_train.recipe_overrides,
        recipe_change=recipe_change_rec,
        minibatch_remainder=minibatch_remainder,
    )


def _stage_size_and_memory_checks(
    opts: PreparePacketOptions,
    ctx: _ValidatedPacketContext,
) -> _SizedModePlan:
    """Stage 2: Resolve mode configuration, forecasted horizon, and GPU VRAM budget.

    Args:
        opts: Packet options.
        ctx: Validated packet context.

    Returns:
        The sized plan for ``opts.mode``.
    """
    if opts.mode == "canary":
        return _size_canary_mode(opts, ctx)
    if opts.mode == "ruler":
        return _size_ruler_mode(opts, ctx)
    if opts.mode == "eval":
        return _size_eval_mode(opts, ctx)
    return _size_train_mode(opts, ctx)


def _expected_updates_for_export_cap(
    opts: PreparePacketOptions,
    sized: _SizedModePlan,
    cfg_obj: V3PPOConfig,
) -> int | None:
    """Return the update count used to bound update-cadence checkpoint exports (or ``None``).

    Uses the forecast plan when given (capped by an explicit ``total_updates``), else an
    explicit ``total_updates``, else -- only when checkpoints are update-cadenced -- an
    optimistic 50k agent-steps/s bound over the wall guard.
    """
    if sized.training_plan is not None:
        expected = int(sized.training_plan["expected_updates_in_session"])
        if opts.explicit_total_updates and int(cfg_obj.total_updates) > 0:
            expected = min(expected, int(cfg_obj.total_updates))
        return expected
    if opts.explicit_total_updates and int(cfg_obj.total_updates) > 0:
        return int(cfg_obj.total_updates)
    if int(cfg_obj.checkpoint_every_updates) > 0 or int(cfg_obj.full_checkpoint_every_updates) > 0:
        steps_per_upd = int(cfg_obj.rollout_len) * int(cfg_obj.num_envs) * int(cfg_obj.num_snakes)
        fast_sec_per_upd = max(1.0, float(steps_per_upd) / 50_000.0)
        return max(1, int(math.ceil(float(sized.max_wall_sec_int) / fast_sec_per_upd)))
    return None


def _print_train_sizing_report(
    cfg_obj: V3PPOConfig,
    sized: _SizedModePlan,
    wall_headroom: dict[str, Any],
    wall_headroom_by_mode: dict[FullExportMode, dict[str, Any]],
) -> None:
    """Print train warnings, recipe overrides, and headroom/plan lines to stderr.

    Args:
        cfg_obj: Final training config.
        sized: Sized train plan (minibatch remainder, recipe overrides, training plan).
        wall_headroom: Validated headroom for the selected export mode.
        wall_headroom_by_mode: Headroom for every export mode.
    """
    if cfg_obj.full_exports == "periodic":
        print(
            "WARNING [V3_PPO_PERIODIC_FULL_EXPORTS]: --full-exports periodic is enabled! "
            "Periodic simulator FULL exports have KILLED 8-hour L4 and A100 runs mid-training "
            "on this Colab CLI transport by exhausting the Mac supervisor transfer-time cap "
            "(UPLOAD_CAP), losing all training progress after the last LIGHT checkpoint. "
            "Prefer the default --full-exports none (LIGHT checkpoints only; resumes cleanly "
            "with fresh worlds) or --full-exports final.",
            file=sys.stderr,
            flush=True,
        )
    if sized.minibatch_remainder is not None:
        print(
            format_minibatch_remainder_warning(sized.minibatch_remainder),
            file=sys.stderr,
            flush=True,
        )
    print(
        f"recipe overrides: {format_recipe_overrides(sized.recipe_overrides)}",
        file=sys.stderr,
        flush=True,
    )
    world_ov = world_size_overrides(cfg_obj)
    if world_ov:
        print(f"recipe world: {format_recipe_overrides(world_ov)}", file=sys.stderr, flush=True)
    print(
        f"V3_PPO_HEADROOM {json.dumps(wall_headroom, sort_keys=True)}",
        file=sys.stderr,
        flush=True,
    )
    print(
        "V3_PPO_HEADROOM_BY_MODE "
        + json.dumps(
            {
                m: {
                    "headroom_seconds": round(float(d["headroom_seconds"]), 2),
                    "headroom_minutes": d["headroom_minutes"],
                    "max_wall_seconds": d["max_wall_seconds"],
                    "final_export_bytes": d["final_export_bytes"],
                    "fits_max_headroom_fraction": d["fits_max_headroom_fraction"],
                }
                for m, d in wall_headroom_by_mode.items()
            },
            sort_keys=True,
        ),
        file=sys.stderr,
        flush=True,
    )
    if sized.training_plan is not None:
        print(
            f"V3_PPO_PLAN {json.dumps(sized.training_plan, sort_keys=True)}",
            file=sys.stderr,
            flush=True,
        )


def _stage_export_caps(
    opts: PreparePacketOptions,
    ctx: _ValidatedPacketContext,
    sized: _SizedModePlan,
) -> _CappedModePlan:
    """Stage 3: Validate per-file and total-session export byte caps.

    Non-train modes get fixed per-file caps. Train validates checkpoint export caps and the
    wall-guard headroom, prints the sizing report, and adds the train job env (flags,
    session export cap, ``V3_PPO_CONFIG_JSON``).

    Args:
        opts: Packet options.
        ctx: Validated packet context.
        sized: Stage-2 plan.

    Returns:
        The capped plan.

    Raises:
        ValueError: Export caps or headroom fraction exceeded.
    """
    if opts.mode == "canary":
        return _CappedModePlan(
            sized=sized,
            extra_env=dict(sized.extra_env),
            max_export_bytes=_CANARY_MAX_EXPORT_BYTES,
        )
    if opts.mode in ("ruler", "eval"):
        return _CappedModePlan(
            sized=sized,
            extra_env=dict(sized.extra_env),
            max_export_bytes=_RULER_EVAL_MAX_EXPORT_BYTES,
        )

    assert sized.train_cfg is not None
    cfg_obj = sized.train_cfg
    eff_world_bytes = _resolve_measured_world_bytes(opts, cfg_obj)

    if opts.ppo_config is None or not opts.explicit_total_updates:
        cfg_obj = replace(
            cfg_obj,
            total_updates=max(int(cfg_obj.total_updates), UNLIMITED_HOURS_TOTAL_UPDATES),
        )

    checkpoint_export_caps = validate_checkpoint_export_caps(
        cfg_obj,
        ctx.gpu_norm,
        max_wall_seconds=sized.eff_sec,
        expected_updates=_expected_updates_for_export_cap(opts, sized, cfg_obj),
        measured_packed_bytes_per_world=eff_world_bytes,
    )

    canary_eval_wall_sec = _canary_eval_wall_for(ctx, cfg_obj)
    staged_input_bytes = _staged_checkpoint_bytes(ctx)
    wall_headroom = validate_train_wall_headroom(
        cfg_obj,
        ctx.gpu_norm,
        session_seconds=sized.eff_sec,
        canary_eval_wall_seconds=canary_eval_wall_sec,
        measured_packed_bytes_per_world=eff_world_bytes,
        staged_input_bytes=staged_input_bytes,
    )
    wall_headroom_by_mode = estimate_train_wall_headroom_by_mode(
        cfg_obj,
        gpu=ctx.gpu_norm,
        session_seconds=sized.eff_sec,
        canary_eval_wall_seconds=canary_eval_wall_sec,
        measured_packed_bytes_per_world=eff_world_bytes,
        staged_input_bytes=staged_input_bytes,
    )
    _print_train_sizing_report(cfg_obj, sized, wall_headroom, wall_headroom_by_mode)

    extra_env = dict(sized.extra_env)
    extra_env["V3_PPO_AMP"] = "1" if bool(cfg_obj.amp) else "0"
    extra_env["V3_PPO_CHANNELS_LAST"] = "1" if bool(cfg_obj.use_channels_last) else "0"
    if bool(cfg_obj.compile_model):
        extra_env["V3_PPO_COMPILE"] = "1"
    elif opts.compile_model is False:
        extra_env["V3_PPO_COMPILE"] = "0"
    if not bool(cfg_obj.fast_learner_ops):
        extra_env["V3_PPO_FAST_LEARNER_OPS"] = "0"
    if bool(opts.allow_recipe_change):
        extra_env["V3_PPO_ALLOW_RECIPE_CHANGE"] = "1"
    extra_env["V3_PPO_MAX_SESSION_EXPORT_BYTES"] = str(
        int(checkpoint_export_caps["session_total_export_cap_bytes"])
    )
    staged_cfg_dict = cfg_obj.to_dict()
    if cfg_obj.full_exports == "none":
        staged_cfg_dict.pop("max_periodic_full_exports", None)
    extra_env["V3_PPO_CONFIG_JSON"] = json.dumps(staged_cfg_dict, sort_keys=True)

    return _CappedModePlan(
        sized=replace(
            sized,
            train_cfg=cfg_obj,
            wall_headroom=wall_headroom,
            wall_headroom_by_mode=wall_headroom_by_mode,
        ),
        extra_env=extra_env,
        max_export_bytes=int(checkpoint_export_caps["per_file_max_export_bytes"]),
        checkpoint_export_caps=checkpoint_export_caps,
    )
