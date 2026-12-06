"""Anchor-eval timing model and candidate-capacity report for ``research.v3_ppo.prepare``.

``_compute_anchor_capacity_summary`` answers "how many candidates fit one session and the
upload cap" for the packet being prepared and, for reference, for all-small and all-medium
candidate lists at the default anchor settings. Mac-side only; not shipped to Colab.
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
from research.v3_ppo.config import NetSize, OpponentPolicy, get_net_preset
from research.v3_ppo.prepare_options import (
    EVAL_DEFAULT_SESSION_MINUTES,
    EVAL_TIMING_SAFETY_FACTOR,
)
from research.v3_ppo.prepare_upload import _est_compressed_policy_bytes, _eval_upload_estimate

# Fixed per-session staging/setup/teardown allowance (seconds) used by eval sizing.
EVAL_SESSION_OVERHEAD_SECONDS: float = 210.0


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
) -> float:
    """Calibrated GPU per-tick estimate for anchor evaluation (anchored to L4/A100 canary logs).

    Args:
        gpu_norm: Upper-case GPU label (``L4``, ``A100``, ``H100``; others scale like L4).
        num_envs: Worlds per candidate.
        num_snakes: Snakes per world.
        learner_slots: Candidate seats per world.
        cand_net_size: Candidate network preset.
        ref_net_sizes: Reference policy presets sharing the opponent seats.
        scripted_opponents: Scripted opponent policies sharing the opponent seats.

    Returns:
        Estimated milliseconds per simulator tick, rounded to 4 decimals.
    """
    gpu_scale_map = {"L4": 1.00, "A100": 0.48, "H100": 0.30}
    gpu_scale = float(gpu_scale_map.get(str(gpu_norm).strip().upper(), 1.00))
    row_ms_map: dict[str, float] = {"S": 0.040, "M": 0.088, "L": 0.165}

    e_cnt = max(1, int(num_envs))
    n_cnt = max(1, int(num_snakes))
    ls_cnt = max(1, min(n_cnt, int(learner_slots)))
    opp_seats = max(0, n_cnt - ls_cnt)
    num_opp_types = len(ref_net_sizes) + len(scripted_opponents)

    cand_rows = float(e_cnt * ls_cnt)
    cand_ms = cand_rows * row_ms_map[str(cand_net_size)]

    ref_ms = 0.0
    if opp_seats > 0 and num_opp_types > 0 and ref_net_sizes:
        seats_per_opp = float(opp_seats) / float(num_opp_types)
        for r_net in ref_net_sizes:
            ref_ms += float(e_cnt) * seats_per_opp * row_ms_map[str(r_net)]

    has_hard_scripted = any(op in ("cut_off", "head_evader") for op in scripted_opponents)
    world_sim_ms = float(e_cnt) * (0.45 if has_hard_scripted else 0.32)
    launch_ms = 6.0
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
    max_probe: int = 128,
) -> dict[str, Any]:
    """Compute how many candidates fit ``session_cap_min`` and ``transfer_cap_sec``.

    Args:
        cand_net_sizes_seq: Candidate presets in order; positions past its end use
            ``fallback_cand_net``.
        fallback_cand_net: Preset assumed for candidates beyond ``cand_net_sizes_seq``.
        ref_net_sizes: Reference policy presets (always staged).
        use_weights_only: Policy-only staging for the byte estimate.
        ms_per_tick: Simulator ms per tick (before the safety factor).
        ticks_per_cand: Burn-in plus window ticks per candidate.
        safety_factor: Multiplier on compute time.
        session_cap_min: Session cap in minutes.
        transfer_cap_sec: Upload cap in seconds.
        prior_unit_sizes: Sizes of reused prior unit files that are also uploaded.
        max_probe: Largest candidate count probed.

    Returns:
        ``ms_per_tick``, ``seconds_per_candidate_with_margin``, and the largest counts fitting
        the session cap, the upload cap, and both (``fit_effective``).
    """
    ref_bundle_b = sum(
        _est_compressed_policy_bytes(rn, use_weights_only=use_weights_only) for rn in ref_net_sizes
    )
    cand_sec = float(ticks_per_cand) * (float(ms_per_tick) / 1000.0) * float(safety_factor)
    max_session_sec = float(session_cap_min) * 60.0

    fit_session_k = 0
    fit_upload_k = 0
    fit_both_k = 0
    cand_bundle_b = 0
    for k in range(1, max_probe + 1):
        c_net = (
            cand_net_sizes_seq[k - 1] if (k - 1) < len(cand_net_sizes_seq) else fallback_cand_net
        )
        cand_bundle_b += _est_compressed_policy_bytes(c_net, use_weights_only=use_weights_only)
        bundle_b = 4096 + ref_bundle_b + cand_bundle_b
        ledger_b = 4096 + 320 * (len(ref_net_sizes) + k)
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
) -> dict[str, Any]:
    """Compute candidate capacity for the packet AND for all-small / all-medium at defaults.

    Args:
        gpu_norm: Upper-case GPU label.
        candidate_net_sizes: Candidate presets in packet order.
        reference_net_sizes: Reference policy presets.
        scripted_opponents: Scripted opponents in the anchor pool.
        eff_envs: Packet worlds per candidate.
        eff_learner_slots: Packet candidate seats per world.
        eff_burnin: Packet burn-in ticks.
        eff_window: Packet window ticks.
        n_snakes: Snakes per world.
        use_weights_only: Policy-only staging.
        session_cap_min: Packet session cap in minutes.
        measured_or_assumed_ms_per_tick: Measured or assumed ms/tick; ``None`` uses the model.
        prior_unit_sizes: Sizes of reused prior candidate units staged with the packet.
        is_canary: Size the packet against the canary upload cap.

    Returns:
        ``gpu``, ``defaults``, ``packet`` capacity, and the four all-small / all-medium
        reference capacities (with current references and with 2 same-size references).
    """
    transfer_cap = (
        float(colab_canary.MAX_UPLOAD_SECONDS)
        if is_canary
        else float(colab_transfer_policy.DEFAULT_TRANSFER_SECONDS)
    )
    safety_factor = float(EVAL_TIMING_SAFETY_FACTOR)
    worst_cand_net: NetSize = _largest_net_size(candidate_net_sizes)
    pkt_ms = (
        float(measured_or_assumed_ms_per_tick)
        if measured_or_assumed_ms_per_tick is not None
        else _estimate_anchor_ms_per_tick(
            gpu_norm,
            num_envs=eff_envs,
            num_snakes=n_snakes,
            learner_slots=eff_learner_slots,
            cand_net_size=worst_cand_net,
            ref_net_sizes=reference_net_sizes,
            scripted_opponents=scripted_opponents,
        )
    )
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
    )

    def_ticks = int(DEFAULT_ANCHOR_BURNIN_TICKS + DEFAULT_ANCHOR_WINDOW_TICKS)
    def_envs = int(DEFAULT_ANCHOR_NUM_ENVS)
    def_ls = int(DEFAULT_ANCHOR_LEARNER_SLOTS)
    def_session_min = float(EVAL_DEFAULT_SESSION_MINUTES)
    def_transfer_cap = float(colab_transfer_policy.DEFAULT_TRANSFER_SECONDS)

    def _ms_at_defaults(
        cand_net: NetSize,
        ref_nets: Sequence[NetSize],
        scripted: Sequence[OpponentPolicy],
    ) -> float:
        return _estimate_anchor_ms_per_tick(
            gpu_norm,
            num_envs=def_envs,
            num_snakes=n_snakes,
            learner_slots=def_ls,
            cand_net_size=cand_net,
            ref_net_sizes=ref_nets,
            scripted_opponents=scripted,
        )

    def _fit_at_defaults(
        cand_net: NetSize,
        ref_nets: Sequence[NetSize],
        ms_per_tick: float,
    ) -> dict[str, Any]:
        return _count_fitting_anchor_candidates(
            cand_net_sizes_seq=(),
            fallback_cand_net=cand_net,
            ref_net_sizes=ref_nets,
            use_weights_only=True,
            ms_per_tick=ms_per_tick,
            ticks_per_cand=def_ticks,
            safety_factor=safety_factor,
            session_cap_min=def_session_min,
            transfer_cap_sec=def_transfer_cap,
        )

    # All-small & all-medium at defaults against current references AND homogeneous 2-ref pool.
    s_with_cur_refs_ms = _ms_at_defaults("S", reference_net_sizes, scripted_opponents)
    m_with_cur_refs_ms = _ms_at_defaults("M", reference_net_sizes, scripted_opponents)
    # If caller/canary provided a measured ms/tick at default envs/ls, anchor the S/M delta to it!
    if (
        measured_or_assumed_ms_per_tick is not None
        and eff_envs == def_envs
        and eff_learner_slots == def_ls
    ):
        model_base = _ms_at_defaults(worst_cand_net, reference_net_sizes, scripted_opponents)
        delta_from_model = float(measured_or_assumed_ms_per_tick) - model_base
        s_with_cur_refs_ms = max(1.0, round(s_with_cur_refs_ms + delta_from_model, 4))
        m_with_cur_refs_ms = max(1.0, round(m_with_cur_refs_ms + delta_from_model, 4))

    def_scripted = DEFAULT_ANCHOR_SCRIPTED_OPPONENTS
    pure_s_ms = _ms_at_defaults("S", ("S", "S"), def_scripted)
    pure_m_ms = _ms_at_defaults("M", ("M", "M"), def_scripted)

    return {
        "gpu": gpu_norm,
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
        "all_small_at_defaults_with_current_references": _fit_at_defaults(
            "S", reference_net_sizes, s_with_cur_refs_ms
        ),
        "all_medium_at_defaults_with_current_references": _fit_at_defaults(
            "M", reference_net_sizes, m_with_cur_refs_ms
        ),
        "all_small_at_defaults_with_2S_references": _fit_at_defaults("S", ("S", "S"), pure_s_ms),
        "all_medium_at_defaults_with_2M_references": _fit_at_defaults("M", ("M", "M"), pure_m_ms),
    }


def _print_anchor_capacity_stderr(cap: Mapping[str, Any]) -> None:
    """Print mandatory all-small and all-medium default anchor capacity report to stderr.

    Args:
        cap: Record returned by ``_compute_anchor_capacity_summary``.
    """
    defs = cap["defaults"]
    pkt = cap["packet"]
    s_cur = cap["all_small_at_defaults_with_current_references"]
    m_cur = cap["all_medium_at_defaults_with_current_references"]
    s_hom = cap["all_small_at_defaults_with_2S_references"]
    m_hom = cap["all_medium_at_defaults_with_2M_references"]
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
        f"(60m={m_hom['fit_session_cap']}, upload={m_hom['fit_upload_cap']})",
        file=sys.stderr,
        flush=True,
    )
