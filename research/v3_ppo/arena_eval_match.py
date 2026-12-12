"""Match machinery shared by the ``arena_eval`` modes.

Memory estimation and pair batching for round-robin planning, pair-unit reuse keys, chunked
policy action selection, rotated seat assignment, and per-tick death classification.
Re-exported by :mod:`research.v3_ppo.arena_eval`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F

from research.arena_ppo.runtime import normalize_device
from research.game_v3.config import NUM_ACTIONS, NUM_TURN_LEVELS, GameV3Config
from research.game_v3.sim import FP_SHIFT, GameV3Sim, step_delta_fp_torch
from research.v3_ppo.arena_eval_common import EVAL_MODES, PAIR_REUSE_KEY_FIELDS, LoadedEvalPolicy
from research.v3_ppo.config import (
    _CUDA_RUNTIME_RESERVE_BYTES,
    _OBS_BUILD_TEMP_BYTES,
    GPU_VRAM_BUDGET_BYTES,
    NetSize,
    estimate_actor_chunk_temp_bytes,
    estimate_sim_memory_bytes,
    get_net_preset,
    obs_layout_from_game_config,
)


def estimate_eval_memory(
    *,
    game_cfg: GameV3Config,
    net_sizes: Sequence[NetSize],
    eval_mode: str,
    num_envs_per_match: int,
    pairs_per_batch: int = 1,
    learner_slots: int | None = None,
    num_reference_policies: int | None = None,
    num_scripted_opponents: int | None = None,
    opponent_seat_counts: Sequence[int] | None = None,
    amp: bool = True,
    gpu: str | None = None,
) -> dict[str, Any]:
    """Estimate GPU VRAM footprint for standalone arena evaluation (including batched pairs)."""
    if eval_mode not in EVAL_MODES:
        raise ValueError(f"eval_mode must be one of {EVAL_MODES}, got {eval_mode!r}")
    if not net_sizes:
        raise ValueError("net_sizes must be non-empty")
    w_per_match = int(num_envs_per_match)
    if w_per_match < 1:
        raise ValueError(f"num_envs_per_match must be >= 1, got {w_per_match}")
    b_pairs = max(1, int(pairs_per_batch)) if eval_mode == "round-robin" else 1
    total_worlds = w_per_match * b_pairs
    n_snakes = int(game_cfg.num_snakes)
    layout = obs_layout_from_game_config(game_cfg)

    sim_mem = estimate_sim_memory_bytes(game_cfg, total_worlds)
    if eval_mode in ("anchor", "intruder"):
        m_cand = max(1, min(n_snakes, int(learner_slots or 8)))
        n_refs = max(0, int(num_reference_policies or 0))
        n_scr = max(0, int(num_scripted_opponents or 0))
        tot_opps = n_refs + n_scr
        if opponent_seat_counts is not None and tot_opps > 0:
            ref_seat_counts = [int(c) for c in opponent_seat_counts[:n_refs]]
            obs_rows_per_world = min(n_snakes, m_cand + sum(ref_seat_counts))
            max_pol_rows = total_worlds * max([m_cand, *ref_seat_counts])
        elif tot_opps > 0 and (
            num_reference_policies is not None or num_scripted_opponents is not None
        ):
            opp_seats = max(0, n_snakes - m_cand)
            max_seats_per_opp = int(math.ceil(opp_seats / float(tot_opps)))
            obs_rows_per_world = min(n_snakes, m_cand + n_refs * max_seats_per_opp)
            max_pol_rows = total_worlds * max(m_cand, max_seats_per_opp if n_refs > 0 else 1)
        else:
            obs_rows_per_world = n_snakes
            max_pol_rows = total_worlds * max(m_cand, max(1, n_snakes - m_cand))
    else:
        obs_rows_per_world = (
            n_snakes
            if (eval_mode != "long-game" or learner_slots is None)
            else max(1, min(n_snakes, int(learner_slots)))
        )
        max_pol_rows = 0

    total_obs_rows = total_worlds * obs_rows_per_world
    obs_batch_bytes = total_obs_rows * int(layout.obs_batch_bytes_per_row)

    policy_weights_bytes = sum(
        int(get_net_preset(sz).memory_model_param_count) * 4 for sz in net_sizes
    )

    if eval_mode in ("long-game", "search-probe"):
        max_pol_rows = total_obs_rows
    elif eval_mode in ("anchor", "intruder"):
        pass
    elif eval_mode == "head-to-head":
        max_pol_rows = int(math.ceil(total_obs_rows / float(max(1, len(net_sizes)))))
    else:
        max_pairs_for_one_policy = min(b_pairs, max(1, len(net_sizes) - 1))
        seats_per_pair_side = (w_per_match * n_snakes + 1) // 2
        max_pol_rows = max_pairs_for_one_policy * seats_per_pair_side

    fwd_workspace_bytes = 0
    for sz in set(net_sizes):
        preset = get_net_preset(sz)
        chunk_rows = min(max(1, max_pol_rows), int(preset.default_actor_chunk_learners))
        chunk_temp = estimate_actor_chunk_temp_bytes(
            actor_chunk_rows=chunk_rows,
            net_size=sz,
            amp=bool(amp),
            game_cfg=game_cfg,
        )
        gather_slice_bytes = max_pol_rows * int(layout.obs_batch_bytes_per_row)
        fwd_workspace_bytes = max(fwd_workspace_bytes, int(chunk_temp + gather_slice_bytes))

    accumulators_bytes = total_worlds * 4096
    obs_build_temp_bytes = int(_OBS_BUILD_TEMP_BYTES)
    cuda_runtime_reserve_bytes = int(_CUDA_RUNTIME_RESERVE_BYTES)

    estimated_peak_bytes = int(
        sim_mem["sim_peak_bytes"]
        + obs_batch_bytes
        + obs_build_temp_bytes
        + policy_weights_bytes
        + fwd_workspace_bytes
        + accumulators_bytes
        + cuda_runtime_reserve_bytes
    )
    out: dict[str, Any] = {
        "eval_mode": eval_mode,
        "num_policies": len(net_sizes),
        "net_sizes": [str(sz) for sz in net_sizes],
        "num_envs_per_match": w_per_match,
        "pairs_per_batch": b_pairs,
        "total_worlds": total_worlds,
        "total_obs_rows": total_obs_rows,
        "max_policy_rows_per_tick": max_pol_rows,
        "persistent_per_world_bytes": int(sim_mem["persistent_per_world_bytes"]),
        "peak_per_world_bytes": int(sim_mem["peak_per_world_bytes"]),
        "sim_persistent_bytes": int(sim_mem["sim_persistent_bytes"]),
        "sim_peak_bytes": int(sim_mem["sim_peak_bytes"]),
        "obs_batch_bytes": int(obs_batch_bytes),
        "obs_build_temp_bytes": obs_build_temp_bytes,
        "policy_weights_bytes": int(policy_weights_bytes),
        "fwd_workspace_bytes": int(fwd_workspace_bytes),
        "accumulators_bytes": int(accumulators_bytes),
        "cuda_runtime_reserve_bytes": cuda_runtime_reserve_bytes,
        "estimated_peak_bytes": estimated_peak_bytes,
    }
    if gpu is not None:
        gpu_key = str(gpu).strip().upper()
        if gpu_key in GPU_VRAM_BUDGET_BYTES:
            budget = int(GPU_VRAM_BUDGET_BYTES[gpu_key])
            out["gpu"] = gpu_key
            out["budget_bytes"] = budget
            out["fits_budget"] = bool(estimated_peak_bytes <= budget)
            out["headroom_bytes"] = int(budget - estimated_peak_bytes)
    return out


def select_pairs_per_batch(
    *,
    game_cfg: GameV3Config,
    net_sizes: Sequence[NetSize],
    num_envs_per_pair: int,
    total_pairs_to_run: int,
    vram_budget_bytes: int,
    amp: bool = True,
    max_pairs_override: int | None = None,
    gpu_label: str = "GPU",
) -> tuple[int, dict[str, Any]]:
    """Choose the largest number of round-robin pairs per batch fitting ``vram_budget_bytes``."""
    if max_pairs_override is not None and int(max_pairs_override) < 1:
        raise ValueError(f"max_pairs_per_batch must be >= 1, got {max_pairs_override}")
    budget = int(vram_budget_bytes)
    single_mem = estimate_eval_memory(
        game_cfg=game_cfg,
        net_sizes=net_sizes,
        eval_mode="round-robin",
        num_envs_per_match=int(num_envs_per_pair),
        pairs_per_batch=1,
        amp=amp,
        gpu=gpu_label if gpu_label in GPU_VRAM_BUDGET_BYTES else None,
    )
    if int(single_mem["estimated_peak_bytes"]) > budget:
        raise ValueError(
            f"Refusing round-robin configuration on {gpu_label}: even 1 pair "
            f"({num_envs_per_pair} worlds) requires "
            f"{single_mem['estimated_peak_bytes'] / 1e9:.2f} GB "
            f"peak VRAM, exceeding {budget / 1e9:.2f} GB budget."
        )

    upper = max(1, int(total_pairs_to_run))
    if max_pairs_override is not None:
        upper = min(upper, int(max_pairs_override))

    lo, hi = 1, upper
    best_b = 1
    best_mem = single_mem
    while lo <= hi:
        mid = (lo + hi) // 2
        cand_mem = estimate_eval_memory(
            game_cfg=game_cfg,
            net_sizes=net_sizes,
            eval_mode="round-robin",
            num_envs_per_match=int(num_envs_per_pair),
            pairs_per_batch=mid,
            amp=amp,
            gpu=gpu_label if gpu_label in GPU_VRAM_BUDGET_BYTES else None,
        )
        if int(cand_mem["estimated_peak_bytes"]) <= budget:
            best_b = mid
            best_mem = cand_mem
            lo = mid + 1
        else:
            hi = mid - 1

    best_mem = dict(best_mem)
    best_mem["budget_bytes"] = budget
    best_mem["fits_budget"] = True
    best_mem["headroom_bytes"] = int(budget - int(best_mem["estimated_peak_bytes"]))
    return best_b, best_mem


def build_pair_reuse_key(
    *,
    num_envs: int,
    burnin_ticks: int,
    window_ticks: int,
    greedy: bool,
    seed: int,
    policy_a_sha256: str,
    policy_b_sha256: str,
    eval_world: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the complete reuse key governing round-robin pair artifact skipping.

    ``eval_world`` (an explicitly chosen eval world size) is added only when set, so default
    keys keep their exact field set.
    """
    out: dict[str, Any] = {
        "num_envs": int(num_envs),
        "burnin_ticks": int(burnin_ticks),
        "window_ticks": int(window_ticks),
        "greedy": bool(greedy),
        "seed": int(seed),
        "policy_a_sha256": str(policy_a_sha256),
        "policy_b_sha256": str(policy_b_sha256),
    }
    if eval_world is not None:
        out["eval_world"] = dict(eval_world)
    return out


def extract_pair_reuse_key(unit_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the full pair reuse key from a completed ``pairs/pair_XX_YY.json`` payload."""
    if not isinstance(unit_payload, Mapping):
        raise ValueError(f"Pair unit payload must be a dict, got {type(unit_payload)!r}")
    rk = unit_payload.get("reuse_key")
    if isinstance(rk, Mapping):
        missing = [k for k in PAIR_REUSE_KEY_FIELDS if k not in rk]
        if missing:
            raise ValueError(f"Pair unit reuse_key missing required fields: {missing}")
        if not isinstance(rk["greedy"], bool):
            raise ValueError(f"Pair unit reuse_key.greedy must be bool, got {rk['greedy']!r}")
        return build_pair_reuse_key(
            num_envs=int(rk["num_envs"]),
            burnin_ticks=int(rk["burnin_ticks"]),
            window_ticks=int(rk["window_ticks"]),
            greedy=bool(rk["greedy"]),
            seed=int(rk["seed"]),
            policy_a_sha256=str(rk["policy_a_sha256"]),
            policy_b_sha256=str(rk["policy_b_sha256"]),
            eval_world=rk.get("eval_world"),
        )

    match_obj = unit_payload.get("match")
    if not isinstance(match_obj, Mapping):
        raise ValueError("Pair unit payload missing 'match' mapping")
    ecfg = match_obj.get("eval_config")
    if not isinstance(ecfg, Mapping):
        raise ValueError("Pair unit match missing 'eval_config' mapping")
    for req_k in ("num_envs", "burnin_ticks", "window_ticks"):
        if req_k not in ecfg:
            raise ValueError(f"Pair unit eval_config missing required field {req_k!r}")
    if "greedy" not in match_obj or not isinstance(match_obj["greedy"], bool):
        raise ValueError("Pair unit match missing boolean 'greedy' field")
    if "seed" not in unit_payload:
        raise ValueError("Pair unit payload missing 'seed' field")
    pols = unit_payload.get("policies")
    if not isinstance(pols, Sequence) or len(pols) != 2:
        raise ValueError("Pair unit payload must record exactly 2 policies")
    return build_pair_reuse_key(
        num_envs=int(ecfg["num_envs"]),
        burnin_ticks=int(ecfg["burnin_ticks"]),
        window_ticks=int(ecfg["window_ticks"]),
        greedy=bool(match_obj["greedy"]),
        seed=int(unit_payload["seed"]),
        policy_a_sha256=str(pols[0]["checkpoint_sha256"]),
        policy_b_sha256=str(pols[1]["checkpoint_sha256"]),
        eval_world=ecfg.get("eval_world"),
    )


def validate_pair_unit_reuse(
    unit_id: str,
    unit_payload: Mapping[str, Any],
    expected_key: Mapping[str, Any],
) -> None:
    """Raise ``ValueError`` if ``unit_payload`` disagrees with ``expected_key`` on a reuse field."""
    actual = extract_pair_reuse_key(unit_payload)
    mismatches = {
        k: (actual.get(k), expected_key.get(k))
        for k in (*PAIR_REUSE_KEY_FIELDS, "eval_world")
        if actual.get(k) != expected_key.get(k)
    }
    if mismatches:
        detail = ", ".join(
            f"{k}={got!r} != expected {exp!r}" for k, (got, exp) in mismatches.items()
        )
        raise ValueError(f"Staged/existing pair unit {unit_id} reuse-key mismatch: {detail}")


@torch.no_grad()
def act_policy_chunked(
    policy: LoadedEvalPolicy,
    obs_s1: torch.Tensor,
    obs_s4: torch.Tensor,
    obs_s16: torch.Tensor,
    obs_scalars: torch.Tensor,
    obs_mask: torch.Tensor,
    *,
    greedy: bool = False,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Select actions using the exact chunked ``EgoMultiScaleNet.act`` path from training."""
    m_total = int(obs_s1.shape[0])
    if m_total == 0:
        return torch.empty((0,), dtype=torch.long, device=obs_s1.device)
    chunk = max(1, min(m_total, int(policy.actor_chunk_learners)))
    if chunk == m_total:
        return policy.model.act(
            obs_s1,
            obs_s4,
            obs_s16,
            obs_scalars,
            action_mask=obs_mask,
            greedy=greedy,
            temperature=temperature,
            generator=generator,
            compute_values=False,
        ).actions

    actions = torch.empty((m_total,), dtype=torch.long, device=obs_s1.device)
    for start in range(0, m_total, chunk):
        end = min(m_total, start + chunk)
        actions[start:end] = policy.model.act(
            obs_s1[start:end],
            obs_s4[start:end],
            obs_s16[start:end],
            obs_scalars[start:end],
            action_mask=obs_mask[start:end],
            greedy=greedy,
            temperature=temperature,
            generator=generator,
            compute_values=False,
        ).actions
    return actions


@torch.no_grad()
def _batched_policy_logits_and_probs(
    policy: LoadedEvalPolicy,
    obs_s1: torch.Tensor,
    obs_s4: torch.Tensor,
    obs_s16: torch.Tensor,
    obs_scalars: torch.Tensor,
    obs_mask: torch.Tensor,
    *,
    greedy: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run one chunked forward for ``policy`` across all seats it plays in across a pair batch."""
    m_total = int(obs_s1.shape[0])
    dev = obs_s1.device
    if m_total == 0:
        empty = torch.empty((0, NUM_ACTIONS), dtype=torch.float32, device=dev)
        return empty, (None if greedy else empty)

    chunk = max(1, min(m_total, int(policy.actor_chunk_learners)))
    model = policy.model
    masked_logits_out = torch.empty((m_total, NUM_ACTIONS), dtype=torch.float32, device=dev)
    probs_out = (
        None if greedy else torch.empty((m_total, NUM_ACTIONS), dtype=torch.float32, device=dev)
    )
    for start in range(0, m_total, chunk):
        end = min(m_total, start + chunk)
        with model._autocast_ctx(dev):
            trunk, _ = model.encode_trunk(
                obs_s1[start:end],
                obs_s4[start:end],
                obs_s16[start:end],
                obs_scalars[start:end],
            )
        if dev.type == "cuda":
            with torch.amp.autocast(device_type="cuda", enabled=False):
                raw_logits = model.policy_head(trunk.float())
                m_logits, safe_mask = model.mask_policy_logits(raw_logits, obs_mask[start:end])
                masked_logits_out[start:end] = m_logits
                if probs_out is not None:
                    p_chunk = F.softmax(m_logits, dim=-1).masked_fill(~safe_mask, 0.0)
                    probs_out[start:end] = p_chunk / p_chunk.sum(dim=-1, keepdim=True).clamp_min(
                        1e-12
                    )
        else:
            raw_logits = model.policy_head(trunk.float())
            m_logits, safe_mask = model.mask_policy_logits(raw_logits, obs_mask[start:end])
            masked_logits_out[start:end] = m_logits
            if probs_out is not None:
                p_chunk = F.softmax(m_logits, dim=-1).masked_fill(~safe_mask, 0.0)
                probs_out[start:end] = p_chunk / p_chunk.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return masked_logits_out, probs_out


@torch.no_grad()
def _sample_actions_from_probs_chunked(
    probs: torch.Tensor,
    *,
    actor_chunk_learners: int,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Sample actions from ``probs`` using the exact per-chunk ``torch.multinomial`` sequence."""
    m_side = int(probs.shape[0])
    dev = probs.device
    if m_side == 0:
        return torch.empty((0,), dtype=torch.long, device=dev)
    chunk = max(1, min(m_side, int(actor_chunk_learners)))
    out = torch.empty((m_side,), dtype=torch.long, device=dev)
    for start in range(0, m_side, chunk):
        end = min(m_side, start + chunk)
        p_slice = probs[start:end]
        if generator is not None and generator.device.type == "cpu" and dev.type != "cpu":
            act_cpu = torch.multinomial(p_slice.detach().cpu(), num_samples=1, generator=generator)
            out[start:end] = act_cpu.squeeze(-1).to(device=dev, dtype=torch.long)
        else:
            out[start:end] = torch.multinomial(p_slice, num_samples=1, generator=generator).squeeze(
                -1
            )
    return out


def build_rotated_seat_assignment(
    num_envs: int,
    num_snakes: int,
    num_policies: int,
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Assign each ``(world, slot)`` to a policy index ``0..P-1`` with cyclic world rotation.

    Uses ``seat_policy[w, s] = (s + w) % P``, which:
    1. Splits the ``N`` seats in every world as evenly as possible (exact ``N // P`` when ``P | N``,
       e.g., ``12, 8, 6, 4`` seats for ``P = 2, 3, 4, 6`` on ``N = 24``; ``5`` or ``4`` for
       ``P = 5``).
    2. Interleaves policies across slot indices within every world (avoiding slot-index tie bias).
    3. Rotates spawn slot assignments across worlds with period ``P`` so every policy occupies
       every spawn slot ``s`` equally often when ``num_envs`` is a multiple of ``P``.
    """
    if num_envs < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs}")
    if num_snakes < 2:
        raise ValueError(f"num_snakes must be >= 2, got {num_snakes}")
    if not (2 <= num_policies <= 6):
        raise ValueError(f"head-to-head requires 2 to 6 policies, got {num_policies}")
    if num_policies > num_snakes:
        raise ValueError(f"num_policies ({num_policies}) cannot exceed num_snakes ({num_snakes})")
    if int(num_envs) % int(num_policies) != 0:
        raise ValueError(
            f"num_envs ({num_envs}) must be a multiple of num_policies ({num_policies}) "
            "so cyclic seat rotation (slot + world) % P cancels spawn-slot bias"
        )
    dev = normalize_device(device)
    w_idx = torch.arange(int(num_envs), dtype=torch.int64, device=dev)[:, None]
    s_idx = torch.arange(int(num_snakes), dtype=torch.int64, device=dev)[None, :]
    return (s_idx + w_idx).remainder(int(num_policies))


def build_rotated_learner_mask(
    num_envs: int,
    num_snakes: int,
    learner_slots: int,
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build ``(E, N)`` boolean mask for ``K`` learner seats rotated evenly across worlds."""
    if not (1 <= int(learner_slots) <= int(num_snakes)):
        raise ValueError(f"learner_slots must be in [1, {num_snakes}], got {learner_slots}")
    dev = normalize_device(device)
    if int(learner_slots) == int(num_snakes):
        return torch.ones((int(num_envs), int(num_snakes)), dtype=torch.bool, device=dev)
    w_idx = torch.arange(int(num_envs), dtype=torch.int64, device=dev)[:, None]
    s_idx = torch.arange(int(num_snakes), dtype=torch.int64, device=dev)[None, :]
    return ((s_idx + w_idx).remainder(int(num_snakes))) < int(learner_slots)


def classify_step_deaths(
    sim: GameV3Sim,
    *,
    acted_es: torch.Tensor,
    world_actions: torch.Tensor,
    pre_hx: torch.Tensor,
    pre_hy: torch.Tensor,
    pre_theta: torch.Tensor,
    pre_len: torch.Tensor,
    pre_accum: torch.Tensor,
    pre_boost_ticks: torch.Tensor,
    died: torch.Tensor,
    killer_id: torch.Tensor,
) -> torch.Tensor:
    """Classify every ``(E, N)`` slot's death cause for the just-completed ``sim.step``.

    Returns an ``int64`` tensor of shape ``(E, N)`` with:
    - ``-1``: did not die on this tick
    - ``0``: ``head_into_body`` (killed by enemy retained body or earlier boost sub-step)
    - ``1``: ``wall`` (arena boundary collision without enemy collision)
    - ``2``: ``self`` (always ``0`` occurrences in Game V3.1 because own-body crossings are legal)
    - ``3``: ``head_on`` (simultaneous sub-step head-to-head collision ``s_i == s_k``)
    """
    cause = torch.full(died.shape, -1, dtype=torch.int64, device=sim.device)
    actual_died = acted_es & died
    wall_died = actual_died & (killer_id < 0)
    enemy_died = actual_died & (killer_id >= 0)

    # Reconstruct exact sub-step points (mirrors GameV3Sim._phase_move + _phase_collide)
    act = world_actions.to(torch.int32).clamp(0, NUM_ACTIONS - 1)
    steer = act.remainder(NUM_TURN_LEVELS).to(torch.int64)
    want_boost = act >= NUM_TURN_LEVELS

    max_len = int(sim.cfg.max_length)
    cur_len_i64 = pre_len.clamp(0, max_len).to(torch.int64)
    dtheta = sim._turn_deltas_table[cur_len_i64].gather(2, steer[:, :, None]).squeeze(2)
    angle_mask = int(sim.cfg.angle_steps - 1)
    new_theta = torch.where(acted_es, (pre_theta + dtheta) & angle_mask, pre_theta)

    boosting = acted_es & want_boost & (pre_len > int(sim.cfg.min_boost_length))
    base_spd_fp = sim._speed_fp_table[cur_len_i64]
    boost_spd_fp = sim._boost_speed_fp_table[cur_len_i64]
    step_fp = torch.where(boosting, boost_spd_fp, base_spd_fp)

    th_i64 = new_theta.to(torch.int64)
    sin_t = sim._sin_table[th_i64]
    cos_t = sim._cos_table[th_i64]

    tot_dist = pre_accum + step_fp
    num_pts = torch.where(
        acted_es,
        torch.div(tot_dist, base_spd_fp, rounding_mode="floor"),
        torch.zeros_like(tot_dist),
    )
    d_pts = ((sim._pts_idx + 1) * base_spd_fp[:, :, None] - pre_accum[:, :, None]).clamp_min(0)
    pt_x = pre_hx[:, :, None] + step_delta_fp_torch(d_pts, cos_t[:, :, None])
    pt_y = pre_hy[:, :, None] + step_delta_fp_torch(d_pts, sin_t[:, :, None])
    pt_gx = (pt_x >> FP_SHIFT) + sim.half_grid
    pt_gy = (pt_y >> FP_SHIFT) + sim.half_grid

    inc_boost = torch.where(boosting, pre_boost_ticks + 1, pre_boost_ticks)
    shed = boosting & (inc_boost >= int(sim.cfg.boost_shed_ticks))
    len_post_shed = torch.where(
        acted_es & shed,
        pre_len - int(sim.cfg.boost_shed_mass),
        pre_len,
    )
    r_tier = sim._r_tier_table[len_post_shed.clamp(0, max_len).to(torch.int64)]

    k_idx = killer_id.clamp(0, sim.N - 1).to(torch.int64)
    num_pts_k = num_pts.gather(1, k_idx)
    r_tier_k = r_tier.gather(1, k_idx)
    pt_gx_k = pt_gx.gather(1, k_idx[:, :, None].expand(-1, -1, sim.max_pts))
    pt_gy_k = pt_gy.gather(1, k_idx[:, :, None].expand(-1, -1, sim.max_pts))

    simultaneous_head = torch.zeros_like(enemy_died)
    max_diam = int(sim._max_diam)
    for sub_s in range(sim.max_pts):
        ki = sub_s - (sim.max_pts - num_pts)
        kk = sub_s - (sim.max_pts - num_pts_k)
        vi = acted_es & (ki >= 0) & (ki < num_pts)
        vk = (kk >= 0) & (kk < num_pts_k)
        ki_c = ki.clamp(0, sim.max_pts - 1).to(torch.int64)
        kk_c = kk.clamp(0, sim.max_pts - 1).to(torch.int64)
        gxi = pt_gx.gather(2, ki_c[:, :, None]).squeeze(2)
        gyi = pt_gy.gather(2, ki_c[:, :, None]).squeeze(2)
        gxk = pt_gx_k.gather(2, kk_c[:, :, None]).squeeze(2)
        gyk = pt_gy_k.gather(2, kk_c[:, :, None]).squeeze(2)
        dgx = gxk - gxi
        dgy = gyk - gyi
        near = (
            vi
            & vk
            & (dgx >= -max_diam)
            & (dgx <= max_diam)
            & (dgy >= -max_diam)
            & (dgy <= max_diam)
        )
        dgx_idx = (dgx + max_diam).clamp(0, 2 * max_diam).to(torch.int64)
        dgy_idx = (dgy + max_diam).clamp(0, 2 * max_diam).to(torch.int64)
        ov = sim._overlap_lut[r_tier, r_tier_k, dgx_idx, dgy_idx]
        simultaneous_head = simultaneous_head | (near & ov)

    cause = torch.where(wall_died, torch.ones_like(cause), cause)
    cause = torch.where(
        enemy_died & simultaneous_head,
        torch.full_like(cause, 3),
        cause,
    )
    cause = torch.where(
        enemy_died & (~simultaneous_head),
        torch.zeros_like(cause),
        cause,
    )
    return cause


def _make_action_generator(device: torch.device, seed_val: int) -> torch.Generator | None:
    """Create a deterministic PyTorch RNG generator for ``device``."""
    masked = int(seed_val) & 0x7FFF_FFFF_FFFF_FFFF
    if device.type == "cuda":
        gen = torch.Generator(device=device)
        gen.manual_seed(masked)
        return gen
    if device.type == "cpu":
        gen = torch.Generator(device="cpu")
        gen.manual_seed(masked)
        return gen
    return None
