"""Measure live per-tick wall cost of the exact-stop-l1-os Watch controller on Mac CPU.

Calls the existing ``research.watch_replay.engine_l1_os.run_arm`` controller loop
unchanged by import. Records per-hero-decision-tick wall time (policy forward + any
search), whether exact search ran, hero length, and exact horizon used with
``time.perf_counter_ns``. Writes compressed raw per-tick records and JSON summaries to
``--out-dir`` (outside git).
"""

from __future__ import annotations

import argparse
import cProfile
import gzip
import io
import json
import os
import platform
import pstats
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BAR_24FPS_MS = 1000.0 / 24.0  # 41.666666666666664 ms
BAR_20MS = 20.0
LENGTH_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("<300", 0, 300),
    ("300-599", 300, 600),
    ("600-799", 600, 800),
    ("800-1199", 800, 1200),
    (">=1200", 1200, None),
    (">=800 (combined)", 800, None),
)


class _WallBudgetExpired(Exception):
    """Raised cleanly at a frame boundary (or hard safety grace) when wall budget expires."""


def summarize_ticks(ticks: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute percentile, exceedance, and search-rate statistics for a list of ticks."""
    n = len(ticks)
    if n == 0:
        return {
            "count": 0,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "max_ms": None,
            "mean_ms": None,
            "total_s": 0.0,
            "policy_p50_ms": None,
            "policy_p95_ms": None,
            "search_p50_ms": None,
            "search_p95_ms": None,
            "frac_over_20ms": None,
            "frac_over_41_67ms": None,
            "factor_p95_vs_41_67ms": None,
            "exact_fired_count": 0,
            "exact_fired_frac": None,
            "any_search_fired_count": 0,
            "any_search_fired_frac": None,
            "open_stop_count": 0,
            "open_stop_frac": None,
            "mean_branches_evaluated": None,
            "mean_branch_frames": None,
            "exact_horizons_used": [],
        }
    dec_ms = np.asarray([t["decision_ns"] / 1e6 for t in ticks], dtype=np.float64)
    pol_ms = np.asarray([t["policy_ns"] / 1e6 for t in ticks], dtype=np.float64)
    srch_ms = np.asarray([t["search_ns"] / 1e6 for t in ticks], dtype=np.float64)
    exact_mask = np.asarray([bool(t["exact_search_ran"]) for t in ticks], dtype=bool)
    any_mask = np.asarray([t["search_kind"] != "none" for t in ticks], dtype=bool)
    ostop_mask = np.asarray([t["search_kind"] == "open_stop" for t in ticks], dtype=bool)
    branches = np.asarray([int(t["branches_evaluated"]) for t in ticks], dtype=np.float64)
    bframes = np.asarray([int(t["branch_frames"]) for t in ticks], dtype=np.float64)
    horizons = sorted({int(t["exact_horizon"]) for t in ticks if t["exact_search_ran"]})
    p95 = float(np.percentile(dec_ms, 95))
    return {
        "count": n,
        "p50_ms": float(np.percentile(dec_ms, 50)),
        "p95_ms": p95,
        "p99_ms": float(np.percentile(dec_ms, 99)),
        "max_ms": float(np.max(dec_ms)),
        "mean_ms": float(np.mean(dec_ms)),
        "total_s": float(np.sum(dec_ms) / 1000.0),
        "policy_p50_ms": float(np.percentile(pol_ms, 50)),
        "policy_p95_ms": float(np.percentile(pol_ms, 95)),
        "search_p50_ms": float(np.percentile(srch_ms, 50)),
        "search_p95_ms": float(np.percentile(srch_ms, 95)),
        "frac_over_20ms": float(np.mean(dec_ms > BAR_20MS)),
        "frac_over_41_67ms": float(np.mean(dec_ms > BAR_24FPS_MS)),
        "factor_p95_vs_41_67ms": float(p95 / BAR_24FPS_MS),
        "exact_fired_count": int(np.sum(exact_mask)),
        "exact_fired_frac": float(np.mean(exact_mask)),
        "any_search_fired_count": int(np.sum(any_mask)),
        "any_search_fired_frac": float(np.mean(any_mask)),
        "open_stop_count": int(np.sum(ostop_mask)),
        "open_stop_frac": float(np.mean(ostop_mask)),
        "mean_branches_evaluated": float(np.mean(branches)),
        "mean_branch_frames": float(np.mean(bframes)),
        "exact_horizons_used": [horizons[0], horizons[-1]] if horizons else [],
    }


def run_seed_audit(namespace: str, count: int) -> dict[str, Any]:
    """Verify namespace seeds collide with no prior study, replay bank, or fixture seed."""
    from research.watch_replay import seed_audit

    warmup_ns = f"{namespace}-warmup"
    report = seed_audit.audit(
        namespaces=[namespace, warmup_ns],
        count=max(count, 4),
        controller="exact-stop-l1-os",
        repo=ROOT,
        read_live_bank=True,
    )
    candidate_seeds = {
        int(row["seed"]) for ns in (namespace, warmup_ns) for row in report["banks"][ns]
    }
    extra_namespaces = (
        *seed_audit.LATER_STUDY_NAMESPACES,
        *seed_audit.BANK_V2_NAMESPACES,
        *seed_audit.L1_OS_NAMESPACES,
    )
    extra_collisions: list[dict[str, Any]] = []
    for other_ns, limit in extra_namespaces:
        overlap = candidate_seeds & {seed_audit.seed_for(other_ns, i) for i in range(limit)}
        if overlap:
            extra_collisions.append({"source": f"namespace:{other_ns}", "seeds": sorted(overlap)})
    if extra_collisions:
        raise ValueError(f"seed audit failed against later/l1-os namespaces: {extra_collisions}")
    return {
        "status": report["status"],
        "namespace": namespace,
        "warmup_namespace": warmup_ns,
        "seeds": [int(r["seed"]) for r in report["banks"][namespace][:count]],
        "warmup_seed": int(report["banks"][warmup_ns][0]["seed"]),
        "checked_namespaces_base": len(report["checked_namespaces"]),
        "checked_namespaces_extra": len(extra_namespaces),
        "live_bank_sessions_checked": report["live_bank_sessions_checked"],
        "training_inventory_count": report["training_inventory_count"],
    }


def _extract_pstats_top(
    prof: cProfile.Profile, sort_key: str, limit: int = 15
) -> list[dict[str, Any]]:
    stream = io.StringIO()
    ps = pstats.Stats(prof, stream=stream).sort_stats(sort_key)
    fcn_list = ps.fcn_list[:] if getattr(ps, "fcn_list", None) else list(ps.stats.keys())
    rows: list[dict[str, Any]] = []
    for func in fcn_list[:limit]:
        cc, nc, tt, ct, _ = ps.stats[func]
        filename, line, name = func
        short_file = filename
        if str(ROOT) in filename:
            short_file = str(Path(filename).relative_to(ROOT))
        elif "site-packages/" in filename:
            short_file = filename.split("site-packages/", 1)[1]
        rows.append(
            {
                "function": f"{short_file}:{line}({name})",
                "func_name": name,
                "file": short_file,
                "line": line,
                "ncalls": int(nc),
                "primitive_calls": int(cc),
                "tottime_s": float(tt),
                "tottime_pct": float(100.0 * tt / max(1e-9, ps.total_tt)),
                "cumtime_s": float(ct),
                "cumtime_pct": float(100.0 * ct / max(1e-9, ps.total_tt)),
            }
        )
    return rows


def profile_long_hero_stretch(
    captured_root: dict[str, Any] | None, fallback_seed: int, steps: int = 10
) -> dict[str, Any]:
    """Run cProfile over a long-hero (L >= 800) controller decision stretch."""
    import src.simd_env.ego_raster as ego_raster_mod
    from research.bl_served_search import ceiling
    from research.bl_served_search.ruler_operator import _clone_root
    from research.t3_rollout_labels_20261015.bank_engine import prepared_q
    from research.t3_rollout_labels_20261015.trigger import DenseTrigger
    from research.watch_replay import engine, engine_l1_os
    from research.watch_replay.product import open_watch
    from src.simd_env.ego_raster import EgoRasterConfig
    from src.simd_env.eval_engine import _dispatch_actions
    from src.simd_env.grid_scenarios import inject_serpentines

    session = None
    try:
        if captured_root is not None:
            world = _clone_root(captured_root["world"])
            world.sim._policy_phase_prepared = False
            base_decision = int(captured_root["decision"])
            source = (
                f"natural_world_{captured_root['world_index']}_"
                f"seed_{captured_root['seed']}_frame_{captured_root['frame']}"
            )
            initial_length = int(world.sim.length[0, 0])
        else:
            session = open_watch({"seed": int(fallback_seed)}, 24, "bare")
            world = session.world
            target_len = 960
            box = max(8, -(-target_len // (int(world.sim.grid_w) - 4)))
            inject_serpentines([world.sim], (target_len, 500, 400, 300, 150, 150), box_height=box)
            world.sim._policy_phase_prepared = False
            base_decision = 0
            initial_length = int(world.sim.length[0, 0])
            source = f"serpentine_fallback_seed_{fallback_seed}_L{initial_length}"

        trigger = DenseTrigger(min_length=1, interval=5)
        prof = cProfile.Profile()
        exact_runs = 0
        open_stop_runs = 0
        executed_steps = 0
        t0 = time.perf_counter()

        for offset in range(steps):
            if not bool(world.sim.alive[0, 0]):
                break
            dec = base_decision + offset

            def choose(sim: Any, _dec: int = dec, _offset: int = offset) -> np.ndarray:
                nonlocal exact_runs, open_stop_runs
                world.runtime.prepare(sim)
                actions = np.ones((1, sim.S), dtype=np.int64)
                if bool(sim.alive[0, 0]):
                    length = int(sim.length[0, 0])
                    prof.enable()
                    try:
                        obs = ego_raster_mod.build_ego_raster(
                            sim,
                            EgoRasterConfig(version="bv8"),
                            backend="numba",
                            rows=np.array([[0, 0]]),
                        )
                        q = np.asarray(prepared_q(world, obs), dtype=np.float32)
                        advisory = sim.get_advisory_action_mask()[0, 0]
                        legal, bare = ceiling._legal(q, advisory)
                        chosen = int(bare)
                        real = trigger.fires(_offset, length, True)
                        if bool(advisory.any()):
                            if real:
                                exact_h = engine_l1_os.exact_horizon_for(
                                    engine_l1_os.L1_OS_CONTROLLER, length, int(sim.cap)
                                )
                                batch = (
                                    engine.dense_batch(world, _dec, q, legal)
                                    if exact_h == engine_l1_os.EXACT_BASE_HORIZON
                                    else engine_l1_os.dense_batch_h(world, _dec, q, legal, exact_h)
                                )
                                exact_runs += 1
                            else:
                                batch = engine_l1_os.open_stop_batch(world, _dec, q, legal)
                                open_stop_runs += 1
                            chosen = int(batch["chosen"])
                    finally:
                        prof.disable()
                else:
                    chosen = 1
                _dispatch_actions(
                    sim,
                    sim.get_resolved_action_mask(),
                    actions,
                    [world.hero],
                    [world.opponents],
                )
                actions[0, 0] = chosen
                return actions

            world.sim.step_with_policy(choose)
            world.runtime.observe_step(world.sim)
            executed_steps += 1

        wall_s = time.perf_counter() - t0
        stats = pstats.Stats(prof)
        total_tt = max(1e-9, float(stats.total_tt))

        def _cumtime_of(file_substr: str, func_name: str) -> float:
            total = 0.0
            for (fn_file, _line, fn_name), (_cc, _nc, _tt, ct, _callers) in stats.stats.items():
                if fn_name == func_name and file_substr in fn_file:
                    total += float(ct)
            return total

        opp_actions_s = _cumtime_of("vector61_policy.py", "actions")
        opp_prepare_s = _cumtime_of("vector61_policy.py", "prepare")
        opp_observe_s = _cumtime_of("vector61_policy.py", "observe_step")
        opp_total_s = opp_actions_s + opp_prepare_s + opp_observe_s

        hero_branch_actions_s = _cumtime_of("ego2s_policy.py", "actions")
        hero_root_q_s = _cumtime_of("bank_engine.py", "prepared_q")
        hero_total_s = _cumtime_of("ego_raster.py", "build_ego_raster") + _cumtime_of(
            "ego2s_policy.py", "forward_q"
        )

        sim_step_s = _cumtime_of("grid_sim.py", "step")
        sim_prepare_phase_s = _cumtime_of("grid_sim.py", "_prepare_policy_phase")
        sim_total_s = sim_step_s + sim_prepare_phase_s

        clone_s = _cumtime_of("bank_engine.py", "clone")
        root_bytes_s = _cumtime_of("ruler_operator.py", "_root_bytes")
        openness_s = _cumtime_of("open_stop.py", "evaluate_terminal_openness")

        component_breakdown = {
            "opponent_policy_forwards_and_v8_veto_s": opp_total_s,
            "opponent_policy_forwards_and_v8_veto_pct": 100.0 * opp_total_s / total_tt,
            "opponent_subcomponents_s": {
                "Vector61SimdPolicy.actions (MLP + v8 veto)": opp_actions_s,
                "Vector61Runtime.prepare (pre-step featurize)": opp_prepare_s,
                "Vector61Runtime.observe_step (post-step featurize)": opp_observe_s,
            },
            "hero_policy_forwards_and_ego2s_raster_s": hero_total_s,
            "hero_policy_forwards_and_ego2s_raster_pct": 100.0 * hero_total_s / total_tt,
            "hero_subcomponents_s": {
                "Ego2sSimdPolicy.actions (branch hero)": hero_branch_actions_s,
                "prepared_q (root hero forward)": hero_root_q_s,
                "build_ego_raster (all hero obs)": _cumtime_of("ego_raster.py", "build_ego_raster"),
                "forward_q (all hero CNN forwards)": _cumtime_of("ego2s_policy.py", "forward_q"),
            },
            "simulator_stepping_s": sim_total_s,
            "simulator_stepping_pct": 100.0 * sim_total_s / total_tt,
            "simulator_subcomponents_s": {
                "GridBatchSim.step": sim_step_s,
                "GridBatchSim._prepare_policy_phase": sim_prepare_phase_s,
            },
            "cloning_and_root_digest_s": clone_s + root_bytes_s,
            "cloning_and_root_digest_pct": 100.0 * (clone_s + root_bytes_s) / total_tt,
            "open_stop_terminal_openness_s": openness_s,
            "open_stop_terminal_openness_pct": 100.0 * openness_s / total_tt,
        }

        return {
            "source": source,
            "initial_hero_length": initial_length,
            "steps_requested": steps,
            "steps_executed": executed_steps,
            "exact_search_ticks": exact_runs,
            "open_stop_ticks": open_stop_runs,
            "profiled_wall_s": wall_s,
            "total_pstats_s": float(stats.total_tt),
            "component_breakdown": component_breakdown,
            "top15_by_tottime": _extract_pstats_top(prof, "tottime", 15),
            "top15_by_cumtime": _extract_pstats_top(prof, "cumtime", 15),
        }
    finally:
        if session is not None:
            session.close()


def measure_supplementary_long_hero(
    seed: int, target_lengths: tuple[int, ...] = (900, 1250), ticks_per_length: int = 10
) -> list[dict[str, Any]]:
    """If natural worlds did not populate >=800 or >=1200, measure a supplementary stretch."""
    import src.simd_env.ego_raster as ego_raster_mod
    from research.bl_served_search import ceiling
    from research.t3_rollout_labels_20261015.bank_engine import prepared_q
    from research.t3_rollout_labels_20261015.trigger import DenseTrigger
    from research.watch_replay import engine, engine_l1_os
    from research.watch_replay.product import open_watch
    from src.simd_env.ego_raster import EgoRasterConfig
    from src.simd_env.eval_engine import _dispatch_actions
    from src.simd_env.grid_scenarios import inject_serpentines

    supplementary_ticks: list[dict[str, Any]] = []
    for target_len in target_lengths:
        session = open_watch({"seed": int(seed)}, 24, "bare")
        try:
            world = session.world
            box = max(8, -(-int(target_len) // (int(world.sim.grid_w) - 4)))
            inject_serpentines(
                [world.sim], (int(target_len), 500, 400, 300, 150, 150), box_height=box
            )
            world.sim._policy_phase_prepared = False
            trigger = DenseTrigger(min_length=1, interval=5)
            for offset in range(ticks_per_length):
                if not bool(world.sim.alive[0, 0]):
                    break

                def choose(
                    sim: Any, _offset: int = offset, _tlen: int = int(target_len)
                ) -> np.ndarray:
                    world.runtime.prepare(sim)
                    actions = np.ones((1, sim.S), dtype=np.int64)
                    length = int(sim.length[0, 0])
                    t0 = time.perf_counter_ns()
                    obs = ego_raster_mod.build_ego_raster(
                        sim,
                        EgoRasterConfig(version="bv8"),
                        backend="numba",
                        rows=np.array([[0, 0]]),
                    )
                    q = np.asarray(prepared_q(world, obs), dtype=np.float32)
                    advisory = sim.get_advisory_action_mask()[0, 0]
                    legal, bare = ceiling._legal(q, advisory)
                    chosen = int(bare)
                    real = trigger.fires(_offset, length, True)
                    s0 = time.perf_counter_ns()
                    if real:
                        exact_h = engine_l1_os.exact_horizon_for(
                            engine_l1_os.L1_OS_CONTROLLER, length, int(sim.cap)
                        )
                        batch = (
                            engine.dense_batch(world, _offset, q, legal)
                            if exact_h == engine_l1_os.EXACT_BASE_HORIZON
                            else engine_l1_os.dense_batch_h(world, _offset, q, legal, exact_h)
                        )
                        kind = "exact"
                        s_h = int(exact_h)
                        ex_h = int(exact_h)
                    else:
                        batch = engine_l1_os.open_stop_batch(world, _offset, q, legal)
                        kind = "open_stop"
                        s_h = 32
                        ex_h = 0
                    s1 = time.perf_counter_ns()
                    chosen = int(batch["chosen"])
                    t1 = time.perf_counter_ns()
                    bf = sum(
                        int(o.get("frames_executed", 0))
                        for o in batch["outcomes"].values()
                        if isinstance(o, dict) and "frames_executed" in o
                    )
                    supplementary_ticks.append(
                        {
                            "world_index": -1,
                            "seed": int(seed),
                            "frame": _offset + 1,
                            "decision_index": _offset,
                            "life": 1,
                            "hero_length": length,
                            "decision_ns": t1 - t0,
                            "policy_ns": (t1 - t0) - (s1 - s0),
                            "search_ns": s1 - s0,
                            "exact_search_ran": kind == "exact",
                            "search_kind": kind,
                            "exact_horizon": ex_h,
                            "exact_horizon_scheduled": engine_l1_os.exact_horizon_for(
                                engine_l1_os.L1_OS_CONTROLLER, length, int(sim.cap)
                            ),
                            "search_horizon": s_h,
                            "branches_evaluated": int(batch["branches_evaluated"]),
                            "branches_skipped": int(batch["branches_skipped"]),
                            "branch_frames": bf,
                            "chosen": chosen,
                            "bare": int(bare),
                            "overrode_bare": bool(chosen != int(bare)),
                            "supplementary_target_length": _tlen,
                        }
                    )
                    _dispatch_actions(
                        sim,
                        sim.get_resolved_action_mask(),
                        actions,
                        [world.hero],
                        [world.opponents],
                    )
                    actions[0, 0] = chosen
                    return actions

                world.sim.step_with_policy(choose)
                world.runtime.observe_step(world.sim)
        finally:
            session.close()
    return supplementary_ticks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--namespace", default="live-l1os-timing-20261109-v1")
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=6000)
    parser.add_argument("--wall-budget-seconds", type=float, default=3300.0)
    parser.add_argument("--profile-steps", type=int, default=10)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove any prior output files in out_dir before seed_audit scans artifacts
    for stale_name in (
        "seed_audit.json",
        "summary.json",
        "cprofile_long_hero.json",
        "per_tick.jsonl.gz",
        "per_tick_supplementary_long_hero.jsonl.gz",
    ):
        stale = out_dir / stale_name
        if stale.exists():
            stale.unlink()

    os.environ.setdefault("SNAKE_CKPT_DIR", str(ROOT / "saved_snakes"))
    os.environ.setdefault("SNAKE_DQN_DEVICE", "cpu")

    import src.simd_env.ego2s_policy as _ego2s_policy_mod  # noqa: F401 - bind before patching
    import src.simd_env.ego_raster as ego_raster_mod
    import src.simd_env.eval_engine as eval_engine_mod
    from research.bl_served_search.ruler_operator import _clone_root
    from research.t1_commitment_20261015.replay import configure_cpu
    from research.watch_replay import engine, engine_l1_os

    configure_cpu()

    print(f"[1/4] Auditing seed namespace {args.namespace!r}...", flush=True)
    audit_report = run_seed_audit(args.namespace, max(args.worlds, 4))
    (out_dir / "seed_audit.json").write_text(json.dumps(audit_report, indent=2) + "\n")
    seeds = audit_report["seeds"][: args.worlds]
    warmup_seed = audit_report["warmup_seed"]
    print(f"      Seed audit: {audit_report['status']} | seeds={seeds}", flush=True)

    print(
        f"[2/4] Prewarming Numba & PyTorch kernels (6 frames, warmup_seed={warmup_seed})...",
        flush=True,
    )
    engine_l1_os.run_arm(warmup_seed, lambda: None, horizon=6, record=None)

    orig_build = ego_raster_mod.build_ego_raster
    orig_dispatch = eval_engine_mod._dispatch_actions
    orig_dense = engine.dense_batch
    orig_dense_h = engine_l1_os.dense_batch_h
    orig_ostop = engine_l1_os.open_stop_batch

    load_avg_start = list(os.getloadavg())
    contaminated = bool(load_avg_start[0] > 6.0)
    print(
        f"[3/4] Starting measurement: load_avg_start={load_avg_start} "
        f"(contaminated={contaminated}), worlds={args.worlds}, horizon={args.horizon}, "
        f"wall_budget_s={args.wall_budget_seconds}",
        flush=True,
    )

    all_ticks: list[dict[str, Any]] = []
    world_summaries: list[dict[str, Any]] = []
    captured_long_root: dict[str, Any] | None = None
    suite_started = time.perf_counter()

    for world_idx, seed in enumerate(seeds):
        elapsed_before = time.perf_counter() - suite_started
        if elapsed_before >= args.wall_budget_seconds:
            world_summaries.append(
                {
                    "world_index": world_idx,
                    "seed": int(seed),
                    "target_horizon": args.horizon,
                    "frames_reached": 0,
                    "completed": False,
                    "stopped_reason": (
                        f"wall_budget_reached_before_start "
                        f"({elapsed_before:.1f}s >= {args.wall_budget_seconds:.1f}s)"
                    ),
                    "decision_ticks": 0,
                    "world_wall_s": 0.0,
                    "decision_wall_s": 0.0,
                    "realtime_24fps_s": 0.0,
                    "wall_vs_24fps_ratio": None,
                    "decision_vs_24fps_ratio": None,
                    "max_hero_length": 0,
                    "load_avg_before": list(os.getloadavg()),
                    "load_avg_after": list(os.getloadavg()),
                }
            )
            continue

        state: dict[str, Any] = {
            "in_decision": False,
            "in_search": False,
            "in_dispatch": False,
            "decision_idx": 0,
            "frames_completed": 0,
            "pending_tick": None,
            "world_obj": None,
            "last_print": time.perf_counter(),
        }
        world_ticks: list[dict[str, Any]] = []
        load_before = list(os.getloadavg())
        world_t0 = time.perf_counter()

        def w_build(sim: Any, *a: Any, **kw: Any) -> Any:
            if not state["in_search"] and not state["in_dispatch"] and not state["in_decision"]:
                state["in_decision"] = True
                state["t0"] = time.perf_counter_ns()
                state["length"] = int(sim.length[0, 0])
                state["cap"] = int(sim.cap)
                state["search"] = None
            return orig_build(sim, *a, **kw)

        def _wrap_search(fn: Any, kind: str, fixed_h: int | None = None) -> Any:
            def wrapper(
                world: Any, decision: int, q: np.ndarray, legal: np.ndarray, *rest: Any, **kw: Any
            ) -> dict[str, Any]:
                state["world_obj"] = world
                state["in_search"] = True
                s0 = time.perf_counter_ns()
                try:
                    res = fn(world, decision, q, legal, *rest, **kw)
                finally:
                    s1 = time.perf_counter_ns()
                    state["in_search"] = False
                h = int(rest[0]) if rest else int(fixed_h or 0)
                bf = sum(
                    int(o.get("frames_executed", 0))
                    for o in res["outcomes"].values()
                    if isinstance(o, dict) and "frames_executed" in o
                )
                bare = int(np.where(legal, q.astype(np.float64), -np.inf).argmax())
                state["search"] = {
                    "exact_search_ran": kind == "exact",
                    "search_kind": kind,
                    "exact_horizon": h if kind == "exact" else 0,
                    "search_horizon": h,
                    "search_ns": s1 - s0,
                    "branches_evaluated": int(res["branches_evaluated"]),
                    "branches_skipped": int(res["branches_skipped"]),
                    "branch_frames": bf,
                    "chosen": int(res["chosen"]),
                    "bare": bare,
                    "decision_frame": int(decision) + 1,
                }
                return res

            return wrapper

        def w_dispatch(sim: Any, *a: Any, **kw: Any) -> Any:
            if state["in_decision"] and not state["in_search"] and not state["in_dispatch"]:
                t1 = time.perf_counter_ns()
                state["in_decision"] = False
                dec_ns = t1 - state["t0"]
                s = state["search"] or {
                    "exact_search_ran": False,
                    "search_kind": "none",
                    "exact_horizon": 0,
                    "search_horizon": 0,
                    "search_ns": 0,
                    "branches_evaluated": 0,
                    "branches_skipped": 0,
                    "branch_frames": 0,
                    "chosen": -1,
                    "bare": -1,
                    "decision_frame": state["frames_completed"] + 1,
                }
                sched_h = engine_l1_os.exact_horizon_for(
                    engine_l1_os.L1_OS_CONTROLLER, state["length"], state["cap"]
                )
                state["pending_tick"] = {
                    "world_index": world_idx,
                    "seed": int(seed),
                    "frame": int(s["decision_frame"]),
                    "decision_index": state["decision_idx"],
                    "life": 1,
                    "hero_length": state["length"],
                    "decision_ns": dec_ns,
                    "policy_ns": dec_ns - int(s["search_ns"]),
                    "search_ns": int(s["search_ns"]),
                    "exact_search_ran": bool(s["exact_search_ran"]),
                    "search_kind": str(s["search_kind"]),
                    "exact_horizon": int(s["exact_horizon"]),
                    "exact_horizon_scheduled": int(sched_h),
                    "search_horizon": int(s["search_horizon"]),
                    "branches_evaluated": int(s["branches_evaluated"]),
                    "branches_skipped": int(s["branches_skipped"]),
                    "branch_frames": int(s["branch_frames"]),
                    "chosen": int(s["chosen"]),
                    "bare": int(s["bare"]),
                    "overrode_bare": bool(s["chosen"] != s["bare"] and s["chosen"] >= 0),
                }
                state["decision_idx"] += 1
            state["in_dispatch"] = True
            try:
                return orig_dispatch(sim, *a, **kw)
            finally:
                state["in_dispatch"] = False

        def record_cb(snapshot: dict[str, Any]) -> None:
            nonlocal captured_long_root
            state["frames_completed"] += 1
            hero_dec = snapshot.get("events", {}).get("hero_decision") or {}
            pt = state["pending_tick"]
            if pt is not None:
                if hero_dec:
                    pt["frame"] = int(hero_dec.get("frame", state["frames_completed"]))
                    pt["life"] = int(hero_dec.get("life", 1))
                    if pt["chosen"] < 0:
                        pt["chosen"] = int(hero_dec.get("chosen", -1))
                        pt["bare"] = int(hero_dec.get("bare", -1))
                        pt["overrode_bare"] = bool(pt["chosen"] != pt["bare"])
                world_ticks.append(pt)
                state["pending_tick"] = None

            w_obj = state["world_obj"]
            if w_obj is not None and bool(w_obj.sim.alive[0, 0]):
                cur_len = int(w_obj.sim.length[0, 0])
                if cur_len >= 800 and (
                    captured_long_root is None
                    or (captured_long_root["hero_length"] < 1000 and cur_len >= 1000)
                ):
                    captured_long_root = {
                        "world": _clone_root(w_obj),
                        "decision": state["frames_completed"],
                        "world_index": world_idx,
                        "seed": int(seed),
                        "frame": state["frames_completed"],
                        "hero_length": cur_len,
                    }

            now = time.perf_counter()
            if now - state["last_print"] >= 30.0:
                max_l = max((t["hero_length"] for t in world_ticks), default=0)
                print(
                    f"      world={world_idx} seed={seed} "
                    f"frame={state['frames_completed']}/{args.horizon} "
                    f"ticks={len(world_ticks)} max_L={max_l} "
                    f"world_elapsed={now - world_t0:.1f}s "
                    f"total_elapsed={now - suite_started:.1f}s "
                    f"load={list(os.getloadavg())}",
                    flush=True,
                )
                state["last_print"] = now

        def check_cb() -> None:
            elapsed = time.perf_counter() - suite_started
            if not state["in_search"] and not state["in_decision"] and not state["in_dispatch"]:
                if elapsed >= args.wall_budget_seconds:
                    raise _WallBudgetExpired(
                        f"wall_budget_reached_at_frame_{state['frames_completed']} "
                        f"({elapsed:.1f}s >= {args.wall_budget_seconds:.1f}s)"
                    )
            elif elapsed >= args.wall_budget_seconds + 25.0:
                raise _WallBudgetExpired(
                    f"hard_wall_budget_reached_mid_frame_{state['frames_completed'] + 1} "
                    f"({elapsed:.1f}s >= {args.wall_budget_seconds + 25.0:.1f}s)"
                )

        stopped_reason: str | None = None
        try:
            with (
                patch.object(ego_raster_mod, "build_ego_raster", w_build),
                patch.object(eval_engine_mod, "_dispatch_actions", w_dispatch),
                patch.object(engine, "dense_batch", _wrap_search(orig_dense, "exact", 300)),
                patch.object(
                    engine_l1_os, "dense_batch_h", _wrap_search(orig_dense_h, "exact", None)
                ),
                patch.object(
                    engine_l1_os, "open_stop_batch", _wrap_search(orig_ostop, "open_stop", 32)
                ),
            ):
                raw = engine_l1_os.run_arm(
                    int(seed), check_cb, horizon=args.horizon, record=record_cb
                )
                if len(world_ticks) != len(raw["decisions"]):
                    raise RuntimeError(
                        f"tick count mismatch: {len(world_ticks)} != {len(raw['decisions'])}"
                    )
        except _WallBudgetExpired as exc:
            stopped_reason = str(exc)
            state["pending_tick"] = None

        world_wall_s = time.perf_counter() - world_t0
        load_after = list(os.getloadavg())
        frames_reached = int(state["frames_completed"])
        decision_wall_s = float(sum(t["decision_ns"] for t in world_ticks) / 1e9)
        realtime_24fps_s = float(frames_reached / 24.0)
        max_l = max((t["hero_length"] for t in world_ticks), default=0)
        all_ticks.extend(world_ticks)

        w_summary = {
            "world_index": world_idx,
            "seed": int(seed),
            "target_horizon": args.horizon,
            "frames_reached": frames_reached,
            "completed": frames_reached == args.horizon and stopped_reason is None,
            "stopped_reason": stopped_reason,
            "decision_ticks": len(world_ticks),
            "world_wall_s": world_wall_s,
            "decision_wall_s": decision_wall_s,
            "realtime_24fps_s": realtime_24fps_s,
            "wall_vs_24fps_ratio": (
                float(world_wall_s / realtime_24fps_s) if realtime_24fps_s > 0 else None
            ),
            "decision_vs_24fps_ratio": (
                float(decision_wall_s / realtime_24fps_s) if realtime_24fps_s > 0 else None
            ),
            "max_hero_length": max_l,
            "load_avg_before": load_before,
            "load_avg_after": load_after,
            "overall": summarize_ticks(world_ticks),
            "exact_fired": summarize_ticks([t for t in world_ticks if t["exact_search_ran"]]),
            "exact_not_fired": summarize_ticks(
                [t for t in world_ticks if not t["exact_search_ran"]]
            ),
        }
        world_summaries.append(w_summary)
        print(
            f"      [World {world_idx} done] frames={frames_reached}/{args.horizon} "
            f"completed={w_summary['completed']} ticks={len(world_ticks)} max_L={max_l} "
            f"world_wall={world_wall_s:.2f}s decision_wall={decision_wall_s:.2f}s "
            f"(24fps={realtime_24fps_s:.2f}s)",
            flush=True,
        )

    total_suite_wall_s = time.perf_counter() - suite_started
    load_avg_end = list(os.getloadavg())

    # Check if supplementary long-hero measurement is needed (if natural worlds did not reach >=800 or >=1200)
    natural_ge800 = [t for t in all_ticks if t["hero_length"] >= 800]
    natural_ge1200 = [t for t in all_ticks if t["hero_length"] >= 1200]
    supplementary_ticks: list[dict[str, Any]] = []
    if len(natural_ge800) < 10 or len(natural_ge1200) < 10:
        print(
            f"[3b/4] Natural ticks at >=800 ({len(natural_ge800)}) / >=1200 ({len(natural_ge1200)}); "
            "running supplementary long-hero measurement at L=900 and L=1250...",
            flush=True,
        )
        supplementary_ticks = measure_supplementary_long_hero(
            warmup_seed, target_lengths=(900, 1250), ticks_per_length=10
        )

    print(
        f"[4/4] Running cProfile on long-hero stretch (steps={args.profile_steps})...",
        flush=True,
    )
    cprofile_report = profile_long_hero_stretch(
        captured_long_root, warmup_seed, steps=args.profile_steps
    )
    (out_dir / "cprofile_long_hero.json").write_text(json.dumps(cprofile_report, indent=2) + "\n")

    # Write compressed per-tick JSONL
    gz_path = out_dir / "per_tick.jsonl.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8", compresslevel=6) as gz:
        for row in all_ticks:
            gz.write(json.dumps(row, sort_keys=True) + "\n")
    if supplementary_ticks:
        supp_gz = out_dir / "per_tick_supplementary_long_hero.jsonl.gz"
        with gzip.open(supp_gz, "wt", encoding="utf-8", compresslevel=6) as gz:
            for row in supplementary_ticks:
                gz.write(json.dumps(row, sort_keys=True) + "\n")

    # Build length-bucket breakdowns
    by_length_bucket: dict[str, dict[str, Any]] = {}
    for label, lo, hi in LENGTH_BUCKETS:
        bucket_ticks = [
            t for t in all_ticks if t["hero_length"] >= lo and (hi is None or t["hero_length"] < hi)
        ]
        by_length_bucket[label] = {
            "overall": summarize_ticks(bucket_ticks),
            "exact_fired": summarize_ticks([t for t in bucket_ticks if t["exact_search_ran"]]),
            "exact_not_fired": summarize_ticks(
                [t for t in bucket_ticks if not t["exact_search_ran"]]
            ),
        }

    supplementary_by_bucket: dict[str, dict[str, Any]] = {}
    if supplementary_ticks:
        for label, lo, hi in LENGTH_BUCKETS:
            if lo < 800:
                continue
            b_ticks = [
                t
                for t in supplementary_ticks
                if t["hero_length"] >= lo and (hi is None or t["hero_length"] < hi)
            ]
            supplementary_by_bucket[label] = {
                "overall": summarize_ticks(b_ticks),
                "exact_fired": summarize_ticks([t for t in b_ticks if t["exact_search_ran"]]),
                "exact_not_fired": summarize_ticks(
                    [t for t in b_ticks if not t["exact_search_ran"]]
                ),
            }

    total_frames = sum(w["frames_reached"] for w in world_summaries)
    total_realtime_24fps_s = float(total_frames / 24.0)
    total_decision_wall_s = float(sum(t["decision_ns"] for t in all_ticks) / 1e9)

    summary = {
        "schema": "live-l1os-timing-summary/v1",
        "controller": "exact-stop-l1-os",
        "namespace": args.namespace,
        "seeds": seeds,
        "warmup_seed": warmup_seed,
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "host": {
            "node": platform.node(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_brand": subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip(),
            "cpu_count": os.cpu_count(),
            "python": sys.version,
        },
        "envelope": {
            "workers_W": 1,
            "threads_per_worker": 1,
            "open_stop_K": 1,
            "w_le_4_k_le_8_supported_without_edits": False,
            "w_le_4_k_le_8_note": (
                "research/watch_replay/engine_l1_os.py, open_stop.py, and "
                "research/bl_served_search/exact_stop.py execute branch rollouts "
                "synchronously and sequentially in-process (W=1, K=1 for open-stop) "
                "with no multi-process or K>1 served-search worker parameter."
            ),
        },
        "load_average": {
            "start": load_avg_start,
            "end": load_avg_end,
            "contaminated_start_gt_6": contaminated,
        },
        "totals": {
            "worlds_requested": args.worlds,
            "worlds_completed_full_horizon": sum(1 for w in world_summaries if w["completed"]),
            "worlds_started": sum(1 for w in world_summaries if w["frames_reached"] > 0),
            "target_horizon_per_world": args.horizon,
            "total_frames_reached": total_frames,
            "total_decision_ticks": len(all_ticks),
            "total_realtime_24fps_s": total_realtime_24fps_s,
            "one_world_6000_frames_24fps_s": 250.0,
            "total_world_wall_s": total_suite_wall_s,
            "total_decision_wall_s": total_decision_wall_s,
            "world_wall_vs_24fps_ratio": (
                float(total_suite_wall_s / total_realtime_24fps_s)
                if total_realtime_24fps_s > 0
                else None
            ),
            "decision_wall_vs_24fps_ratio": (
                float(total_decision_wall_s / total_realtime_24fps_s)
                if total_realtime_24fps_s > 0
                else None
            ),
        },
        "overall": summarize_ticks(all_ticks),
        "by_exact_search_fired": {
            "exact_fired": summarize_ticks([t for t in all_ticks if t["exact_search_ran"]]),
            "exact_not_fired": summarize_ticks([t for t in all_ticks if not t["exact_search_ran"]]),
        },
        "by_search_kind": {
            "exact": summarize_ticks([t for t in all_ticks if t["search_kind"] == "exact"]),
            "open_stop": summarize_ticks([t for t in all_ticks if t["search_kind"] == "open_stop"]),
            "any_search": summarize_ticks([t for t in all_ticks if t["search_kind"] != "none"]),
            "none": summarize_ticks([t for t in all_ticks if t["search_kind"] == "none"]),
        },
        "by_length_bucket": by_length_bucket,
        "supplementary_long_hero_by_bucket": supplementary_by_bucket,
        "worlds": world_summaries,
        "cprofile_long_hero": cprofile_report,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Done. Wrote {out_dir / 'summary.json'} and {gz_path}", flush=True)


if __name__ == "__main__":
    main()
