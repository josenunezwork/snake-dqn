"""Anchor-eval timing model and candidate-capacity report for ``research.v3_ppo.prepare``.

``_compute_anchor_capacity_summary`` answers "how many candidates fit one session and the
upload cap" for the packet being prepared and, for reference, at 24, 48, and 64 worlds.
Mac-side only; not shipped to Colab.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from typing import Any

from research.colab_cli import canary as colab_canary
from research.colab_cli import transfer_policy as colab_transfer_policy
from research.v3_ppo.anchor_eval import (
    DEFAULT_ANCHOR_BURNIN_TICKS,
    DEFAULT_ANCHOR_LEARNER_SLOTS,
    DEFAULT_ANCHOR_NUM_ENVS,
    DEFAULT_ANCHOR_SCRIPTED_OPPONENTS,
    DEFAULT_ANCHOR_WINDOW_TICKS,
)
from research.v3_ppo.config import GPU_ANCHOR_MS_SCALE, NetSize, OpponentPolicy, get_net_preset
from research.v3_ppo.prepare_options import (
    EVAL_DEFAULT_SESSION_MINUTES,
    EVAL_TIMING_SAFETY_FACTOR,
)
from research.v3_ppo.prepare_upload import _est_compressed_policy_bytes, _eval_upload_estimate
from research.v3_ppo.scripted_opponents import TACTICAL_SCRIPTED_OPPONENTS

# Fixed per-session staging/setup/teardown allowance (seconds) used by eval sizing.
EVAL_SESSION_OVERHEAD_SECONDS: float = 210.0

# Each of the 4 multi-pass tactical bots costs ~1.3x `cut_off`'s per-tick scripted overhead.
HEAVY_TACTICAL_SCRIPTED_OPPONENTS: frozenset[str] = frozenset(
    {"coiler", "corpse_vulture", "wall_pincher", "ambusher"}
)
HEAVY_TACTICAL_BOT_COST_WEIGHT: float = 1.3


def _largest_net_size(net_sizes: Sequence[NetSize]) -> NetSize:
    """Return the preset with the most parameters in ``net_sizes`` (``"S"`` when empty)."""
    return max(net_sizes, key=lambda sz: get_net_preset(sz).exact_param_count) if net_sizes else "S"


def _estimate_anchor_ms_per_tick(
    gpu_norm: str,
    *,
    num_envs: int,
    num_snakes: int,
    learner_slots: int,
    cand_net_size: NetSize,
    ref_net_sizes: Sequence[NetSize],
    scripted_opponents: Sequence[OpponentPolicy],
    opponent_seat_counts: Sequence[int] | None = None,
) -> float:
    """Calibrated GPU per-tick estimate for anchor evaluation (anchored to L4/A100 eval logs)."""
    gpu_scale = float(GPU_ANCHOR_MS_SCALE.get(str(gpu_norm).strip().upper(), 1.00))
    row_ms_map: dict[str, float] = {"S": 0.018, "M": 0.042, "L": 0.095}

    e_cnt = max(1, int(num_envs))
    n_cnt = max(1, int(num_snakes))
    ls_cnt = max(1, min(n_cnt, int(learner_slots)))
    opp_seats = max(0, n_cnt - ls_cnt)
    num_opp_types = len(ref_net_sizes) + len(scripted_opponents)

    cand_rows = float(e_cnt * ls_cnt)
    cand_ms = cand_rows * row_ms_map[str(cand_net_size)]

    ref_ms = 0.0
    if opp_seats > 0 and num_opp_types > 0 and ref_net_sizes:
        if opponent_seat_counts is not None and len(opponent_seat_counts) == num_opp_types:
            for r_net, r_seats in zip(ref_net_sizes, opponent_seat_counts[: len(ref_net_sizes)]):
                ref_ms += float(e_cnt) * float(r_seats) * row_ms_map[str(r_net)]
        else:
            seats_per_opp = float(opp_seats) / float(num_opp_types)
            for r_net in ref_net_sizes:
                ref_ms += float(e_cnt) * seats_per_opp * row_ms_map[str(r_net)]

    hard_weights = [
        HEAVY_TACTICAL_BOT_COST_WEIGHT if op in HEAVY_TACTICAL_SCRIPTED_OPPONENTS else 1.0
        for op in scripted_opponents
        if op in TACTICAL_SCRIPTED_OPPONENTS
    ]
    num_hard_scripted = len(hard_weights)
    num_easy_scripted = len(scripted_opponents) - num_hard_scripted
    mean_hard_weight = (
        sum(hard_weights) / float(num_hard_scripted) if num_hard_scripted > 0 else 0.0
    )
    world_sim_ms = float(e_cnt) * (0.80 + 0.35 * mean_hard_weight)
    base_hard = min(2, num_hard_scripted)
    extra_hard = max(0, num_hard_scripted - 2)
    launch_ms = (
        38.0
        + mean_hard_weight * (11.5 * float(base_hard) + 3.5 * float(extra_hard))
        + 3.0 * float(num_easy_scripted)
    )
    return round(gpu_scale * (launch_ms + world_sim_ms + cand_ms + ref_ms), 4)


def _count_fitting_anchor_candidates(
    *,
    cand_net_sizes_seq: Sequence[NetSize],
    fallback_cand_net: NetSize,
    ref_net_sizes: Sequence[NetSize],
    use_weights_only: bool,
    ms_per_tick: float,
    ticks_per_cand: int,
    safety_factor: float,
    session_cap_min: float,
    transfer_cap_sec: float,
    prior_unit_sizes: Sequence[int] = (),
    temperatures_per_checkpoint: int = 1,
    max_probe: int = 128,
) -> dict[str, Any]:
    """Compute how many candidate entries fit ``session_cap_min`` and ``transfer_cap_sec``."""
    ref_bundle_b = sum(
        _est_compressed_policy_bytes(rn, use_weights_only=use_weights_only) for rn in ref_net_sizes
    )
    cand_sec = float(ticks_per_cand) * (float(ms_per_tick) / 1000.0) * float(safety_factor)
    max_session_sec = float(session_cap_min) * 60.0
    t_per_ckpt = max(1, int(temperatures_per_checkpoint))

    fit_session_k = 0
    fit_upload_k = 0
    fit_both_k = 0
    cand_bundle_b = 0
    num_unique_cand_ckpts = 0
    for k in range(1, max_probe + 1):
        c_net = (
            cand_net_sizes_seq[k - 1] if (k - 1) < len(cand_net_sizes_seq) else fallback_cand_net
        )
        if (k - 1) % t_per_ckpt == 0:
            cand_bundle_b += _est_compressed_policy_bytes(c_net, use_weights_only=use_weights_only)
            num_unique_cand_ckpts += 1
        bundle_b = 4096 + ref_bundle_b + cand_bundle_b
        ledger_b = 4096 + 320 * (len(ref_net_sizes) + num_unique_cand_ckpts)
        up_est = _eval_upload_estimate(
            [bundle_b, ledger_b, *prior_unit_sizes],
            transfer_cap_seconds=float(transfer_cap_sec),
        )
        up_sec = float(up_est["estimated_upload_seconds"])
        tot_sec = EVAL_SESSION_OVERHEAD_SECONDS + up_sec + float(k) * cand_sec
        fits_sess = tot_sec <= max_session_sec
        fits_up = bool(up_est["fits_transfer_cap"])
        if fits_sess:
            fit_session_k = k
        if fits_up:
            fit_upload_k = k
        if fits_sess and fits_up:
            fit_both_k = k
        if not fits_sess and not fits_up:
            break

    return {
        "ms_per_tick": round(float(ms_per_tick), 4),
        "seconds_per_candidate_with_margin": round(cand_sec, 2),
        "fit_session_cap": int(fit_session_k),
        "fit_upload_cap": int(fit_upload_k),
        "fit_effective": int(fit_both_k),
    }


def _compute_anchor_capacity_summary(
    *,
    gpu_norm: str,
    candidate_net_sizes: Sequence[NetSize],
    reference_net_sizes: Sequence[NetSize],
    scripted_opponents: Sequence[OpponentPolicy],
    opponent_seat_counts: Sequence[int] | None = None,
    eff_envs: int,
    eff_learner_slots: int,
    eff_burnin: int,
    eff_window: int,
    n_snakes: int,
    use_weights_only: bool,
    session_cap_min: float,
    measured_or_assumed_ms_per_tick: float | None,
    prior_unit_sizes: Sequence[int],
    is_canary: bool,
    temperatures_per_checkpoint: int = 1,
    timing_source: str = "canary_stage_model",
    measured_envs: int | None = None,
) -> dict[str, Any]:
    """Compute candidate capacity for the packet AND at 24, 48, and 64 worlds."""
    transfer_cap = (
        float(colab_canary.MAX_UPLOAD_SECONDS)
        if is_canary
        else float(colab_transfer_policy.DEFAULT_TRANSFER_SECONDS)
    )
    safety_factor = float(EVAL_TIMING_SAFETY_FACTOR)
    worst_cand_net: NetSize = _largest_net_size(candidate_net_sizes)
    eff_measured_envs = int(eff_envs) if measured_envs is None else max(1, int(measured_envs))
    canary_stage_model_ms = _estimate_anchor_ms_per_tick(
        gpu_norm,
        num_envs=eff_measured_envs,
        num_snakes=n_snakes,
        learner_slots=eff_learner_slots,
        cand_net_size=worst_cand_net,
        ref_net_sizes=reference_net_sizes,
        scripted_opponents=scripted_opponents,
        opponent_seat_counts=opponent_seat_counts,
    )
    pkt_model_ms = _estimate_anchor_ms_per_tick(
        gpu_norm,
        num_envs=eff_envs,
        num_snakes=n_snakes,
        learner_slots=eff_learner_slots,
        cand_net_size=worst_cand_net,
        ref_net_sizes=reference_net_sizes,
        scripted_opponents=scripted_opponents,
        opponent_seat_counts=opponent_seat_counts,
    )
    if measured_or_assumed_ms_per_tick is not None:
        timing_scale = float(measured_or_assumed_ms_per_tick) / max(1e-6, canary_stage_model_ms)
        pkt_ms = (
            float(measured_or_assumed_ms_per_tick)
            if eff_measured_envs == int(eff_envs)
            else max(0.01, round(pkt_model_ms * timing_scale, 4))
        )
    else:
        timing_scale = 1.0
        pkt_ms = pkt_model_ms

    packet_cap = _count_fitting_anchor_candidates(
        cand_net_sizes_seq=candidate_net_sizes,
        fallback_cand_net=worst_cand_net,
        ref_net_sizes=reference_net_sizes,
        use_weights_only=use_weights_only,
        ms_per_tick=pkt_ms,
        ticks_per_cand=int(eff_burnin + eff_window),
        safety_factor=safety_factor,
        session_cap_min=session_cap_min,
        transfer_cap_sec=transfer_cap,
        prior_unit_sizes=prior_unit_sizes,
        temperatures_per_checkpoint=temperatures_per_checkpoint,
    )

    def_ticks = int(DEFAULT_ANCHOR_BURNIN_TICKS + DEFAULT_ANCHOR_WINDOW_TICKS)
    def_envs = int(DEFAULT_ANCHOR_NUM_ENVS)
    def_ls = int(DEFAULT_ANCHOR_LEARNER_SLOTS)
    def_session_min = float(EVAL_DEFAULT_SESSION_MINUTES)
    def_transfer_cap = float(colab_transfer_policy.DEFAULT_TRANSFER_SECONDS)
    def_scripted = DEFAULT_ANCHOR_SCRIPTED_OPPONENTS

    def _scaled_ms(model_val: float) -> float:
        return max(0.01, round(float(model_val) * timing_scale, 4))

    def _world_grid_entry(w_cnt: int) -> dict[str, Any]:
        s_cur_model_ms = _estimate_anchor_ms_per_tick(
            gpu_norm,
            num_envs=w_cnt,
            num_snakes=n_snakes,
            learner_slots=def_ls,
            cand_net_size="S",
            ref_net_sizes=reference_net_sizes,
            scripted_opponents=scripted_opponents,
            opponent_seat_counts=opponent_seat_counts,
        )
        m_cur_model_ms = _estimate_anchor_ms_per_tick(
            gpu_norm,
            num_envs=w_cnt,
            num_snakes=n_snakes,
            learner_slots=def_ls,
            cand_net_size="M",
            ref_net_sizes=reference_net_sizes,
            scripted_opponents=scripted_opponents,
            opponent_seat_counts=opponent_seat_counts,
        )
        s_2s_model_ms = _estimate_anchor_ms_per_tick(
            gpu_norm,
            num_envs=w_cnt,
            num_snakes=n_snakes,
            learner_slots=def_ls,
            cand_net_size="S",
            ref_net_sizes=("S", "S"),
            scripted_opponents=def_scripted,
        )
        m_2m_model_ms = _estimate_anchor_ms_per_tick(
            gpu_norm,
            num_envs=w_cnt,
            num_snakes=n_snakes,
            learner_slots=def_ls,
            cand_net_size="M",
            ref_net_sizes=("M", "M"),
            scripted_opponents=def_scripted,
        )
        s_cur_ms = _scaled_ms(s_cur_model_ms)
        m_cur_ms = _scaled_ms(m_cur_model_ms)
        s_2s_ms = _scaled_ms(s_2s_model_ms)
        m_2m_ms = _scaled_ms(m_2m_model_ms)
        return {
            "num_envs": w_cnt,
            "timing_scale_vs_model": round(timing_scale, 6),
            "small_with_current_references": {
                **_count_fitting_anchor_candidates(
                    cand_net_sizes_seq=(),
                    fallback_cand_net="S",
                    ref_net_sizes=reference_net_sizes,
                    use_weights_only=True,
                    ms_per_tick=s_cur_ms,
                    ticks_per_cand=def_ticks,
                    safety_factor=safety_factor,
                    session_cap_min=def_session_min,
                    transfer_cap_sec=def_transfer_cap,
                ),
                "model_ms_per_tick": round(s_cur_model_ms, 4),
            },
            "medium_with_current_references": {
                **_count_fitting_anchor_candidates(
                    cand_net_sizes_seq=(),
                    fallback_cand_net="M",
                    ref_net_sizes=reference_net_sizes,
                    use_weights_only=True,
                    ms_per_tick=m_cur_ms,
                    ticks_per_cand=def_ticks,
                    safety_factor=safety_factor,
                    session_cap_min=def_session_min,
                    transfer_cap_sec=def_transfer_cap,
                ),
                "model_ms_per_tick": round(m_cur_model_ms, 4),
            },
            "small_with_2S_references": {
                **_count_fitting_anchor_candidates(
                    cand_net_sizes_seq=(),
                    fallback_cand_net="S",
                    ref_net_sizes=("S", "S"),
                    use_weights_only=True,
                    ms_per_tick=s_2s_ms,
                    ticks_per_cand=def_ticks,
                    safety_factor=safety_factor,
                    session_cap_min=def_session_min,
                    transfer_cap_sec=def_transfer_cap,
                ),
                "model_ms_per_tick": round(s_2s_model_ms, 4),
            },
            "medium_with_2M_references": {
                **_count_fitting_anchor_candidates(
                    cand_net_sizes_seq=(),
                    fallback_cand_net="M",
                    ref_net_sizes=("M", "M"),
                    use_weights_only=True,
                    ms_per_tick=m_2m_ms,
                    ticks_per_cand=def_ticks,
                    safety_factor=safety_factor,
                    session_cap_min=def_session_min,
                    transfer_cap_sec=def_transfer_cap,
                ),
                "model_ms_per_tick": round(m_2m_model_ms, 4),
            },
        }

    by_worlds = {str(w): _world_grid_entry(w) for w in (24, 48, 64)}
    w24 = by_worlds["24"]
    measured_differs = (
        measured_or_assumed_ms_per_tick is not None
        and abs(float(measured_or_assumed_ms_per_tick) - canary_stage_model_ms) > 1e-6
    )
    if measured_or_assumed_ms_per_tick is not None and timing_source in (
        "canary_measured",
        "assumed_override",
    ):
        estimate_note = (
            f"Canary-stage model estimate changed: recalibrated eager GPU model predicted "
            f"{canary_stage_model_ms:.2f} ms/tick at {eff_measured_envs}w, {timing_source} "
            f"observed {float(measured_or_assumed_ms_per_tick):.2f} ms/tick "
            f"(scale {timing_scale:.3f}x applied to 24/48/64w capacity rows)."
        )
    else:
        estimate_note = (
            f"Canary-stage model estimate changed to recalibrated eager L4/A100 launch+sim "
            f"timing ({canary_stage_model_ms:.2f} ms/tick at {eff_envs}w, replacing pre-v2 "
            "6ms-launch model; 24/48/64w rows scale once canary ms/tick is measured)."
        )

    return {
        "gpu": gpu_norm,
        "timing_source": timing_source,
        "canary_stage_model_ms_per_tick": round(canary_stage_model_ms, 4),
        "packet_ms_per_tick": round(pkt_ms, 4),
        "timing_scale_vs_model": round(timing_scale, 6),
        "canary_stage_model_estimate_changed": True,
        "measured_changed_from_canary_model": bool(measured_differs),
        "estimate_note": estimate_note,
        "defaults": {
            "num_envs": def_envs,
            "learner_slots": def_ls,
            "burnin_ticks": int(DEFAULT_ANCHOR_BURNIN_TICKS),
            "window_ticks": int(DEFAULT_ANCHOR_WINDOW_TICKS),
            "ticks_per_candidate": def_ticks,
            "session_cap_minutes": def_session_min,
            "transfer_cap_seconds": def_transfer_cap,
        },
        "packet": packet_cap,
        "all_small_at_defaults_with_current_references": w24["small_with_current_references"],
        "all_medium_at_defaults_with_current_references": w24["medium_with_current_references"],
        "all_small_at_defaults_with_2S_references": w24["small_with_2S_references"],
        "all_medium_at_defaults_with_2M_references": w24["medium_with_2M_references"],
        "by_worlds": by_worlds,
    }


def _print_anchor_capacity_stderr(cap: Mapping[str, Any]) -> None:
    """Print mandatory 24/48/64-world small and medium anchor capacity report to stderr."""
    defs = cap["defaults"]
    pkt = cap["packet"]
    s_cur = cap["all_small_at_defaults_with_current_references"]
    m_cur = cap["all_medium_at_defaults_with_current_references"]
    s_hom = cap["all_small_at_defaults_with_2S_references"]
    m_hom = cap["all_medium_at_defaults_with_2M_references"]
    by_w = cap.get("by_worlds", {})
    w_parts: list[str] = []
    for w_key in ("24", "48", "64"):
        if w_key in by_w:
            w_row = by_w[w_key]
            ws = w_row["small_with_current_references"]
            wm = w_row["medium_with_current_references"]
            w_parts.append(
                f"{w_key}w={ws['fit_effective']}S@{ws['ms_per_tick']:.1f}ms/"
                f"{wm['fit_effective']}M@{wm['ms_per_tick']:.1f}ms"
            )
    worlds_clause = f"; fit_by_worlds({', '.join(w_parts)})" if w_parts else ""
    t_src = str(cap.get("timing_source", "canary_stage_model"))
    t_scale = float(cap.get("timing_scale_vs_model", 1.0))
    model_ms = float(cap.get("canary_stage_model_ms_per_tick", pkt["ms_per_tick"]))
    pkt_ms = float(cap.get("packet_ms_per_tick", pkt["ms_per_tick"]))
    note_clause = (
        f"; timing_source={t_src}, canary_stage_model_changed="
        f"{model_ms:.1f}ms->{pkt_ms:.1f}ms(scale={t_scale:.3f}x,recalibrated_eager_model)"
    )
    print(
        f"V3_PPO_ANCHOR_CAPACITY gpu={cap['gpu']} "
        f"defaults(envs={defs['num_envs']},burnin={defs['burnin_ticks']},"
        f"window={defs['window_ticks']},session={defs['session_cap_minutes']:.1f}m,"
        f"upload_cap={defs['transfer_cap_seconds']:.1f}s): "
        f"packet_fits={pkt['fit_effective']} "
        f"(60m_session_cap={pkt['fit_session_cap']}, upload_cap={pkt['fit_upload_cap']}); "
        f"all_small_at_defaults={s_cur['fit_effective']} with_current_refs "
        f"(60m={s_cur['fit_session_cap']}, upload={s_cur['fit_upload_cap']}) / "
        f"{s_hom['fit_effective']} with_2S_refs "
        f"(60m={s_hom['fit_session_cap']}, upload={s_hom['fit_upload_cap']}); "
        f"all_medium_at_defaults={m_cur['fit_effective']} with_current_refs "
        f"(60m={m_cur['fit_session_cap']}, upload={m_cur['fit_upload_cap']}) / "
        f"{m_hom['fit_effective']} with_2M_refs "
        f"(60m={m_hom['fit_session_cap']}, upload={m_hom['fit_upload_cap']})"
        f"{worlds_clause}{note_clause}",
        file=sys.stderr,
        flush=True,
    )
