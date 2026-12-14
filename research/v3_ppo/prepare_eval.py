"""Standalone-eval sizing for ``research.v3_ppo.prepare --mode eval`` (and eval canaries).

Resolves the eval sub-mode (``head-to-head``, ``round-robin``, ``long-game``, ``anchor``) and
its checkpoints, validates world/seat layout, prior unit reuse and the VRAM budget, then sizes
the session from a measured (canary), assumed, or modelled ms/tick. Mac-side only; not shipped
to Colab.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from research.colab_cli import transfer_policy as colab_transfer_policy
from research.game_v3.config import GameV3Config
from research.v3_ppo.anchor_eval import (
    DEFAULT_ANCHOR_BURNIN_TICKS,
    DEFAULT_ANCHOR_HEADLINE_METRIC,
    DEFAULT_ANCHOR_LEARNER_SLOTS,
    DEFAULT_ANCHOR_NUM_ENVS,
    DEFAULT_ANCHOR_REFERENCE_TEMPERATURE,
    DEFAULT_ANCHOR_SCRIPTED_OPPONENTS,
    DEFAULT_ANCHOR_WINDOW_TICKS,
    build_anchor_candidate_reuse_key,
    candidate_unit_id,
    format_anchor_temperature,
    get_anchor_pool_spec,
    normalize_anchor_headline_metric,
    normalize_anchor_opponent_seat_counts,
    normalize_anchor_pool,
    parse_anchor_scripted_opponents,
    parse_anchor_temperatures,
    resolve_anchor_pool_items,
    resolve_anchor_seed,
    validate_anchor_candidate_unit_reuse,
    validate_anchor_temperature,
)
from research.v3_ppo.arena_eval import (
    DEFAULT_EVAL_SEED,
    DEFAULT_H2H_BURNIN_TICKS,
    DEFAULT_H2H_NUM_ENVS,
    DEFAULT_H2H_WINDOW_TICKS,
    DEFAULT_LONG_GAME_BURNIN_TICKS,
    DEFAULT_LONG_GAME_NUM_ENVS,
    DEFAULT_LONG_GAME_WINDOW_TICKS,
    EVAL_MODES,
    EVAL_REQUIRED_EXPORTS,
    _load_checkpoint_payload,
    build_pair_reuse_key,
    discover_eval_checkpoints,
    discover_round_robin_checkpoints,
    estimate_eval_memory,
    extract_eval_policy_bundle_record,
    pack_eval_policy_bundle_records,
    resolve_unique_labels,
    select_pairs_per_batch,
    validate_pair_unit_reuse,
)
from research.v3_ppo.arena_eval_common import eval_world_game_config, eval_world_record
from research.v3_ppo.config import (
    GPU_VRAM_BUDGET_BYTES,
    NetSize,
    ObsLayout,
    V3PPOConfig,
    game_config_dict_without_world_size,
    obs_layout_from_ppo_config,
)
from research.v3_ppo.prepare_anchor import (
    EVAL_SESSION_OVERHEAD_SECONDS,
    _compute_anchor_capacity_summary,
    _estimate_anchor_ms_per_tick,
    _largest_net_size,
    _print_anchor_capacity_stderr,
)
from research.v3_ppo.prepare_options import (
    EVAL_TIMING_SAFETY_FACTOR,
    PreparePacketOptions,
    _on_by_default,
    _resume_block,
    _SizedModePlan,
    _ValidatedPacketContext,
)
from research.v3_ppo.prepare_upload import _est_compressed_policy_bytes, _eval_upload_estimate

_INTRUDER_DEFAULT_LEARNER_SLOTS: int = 4


def _parse_mode_options(eval_mode: str, raw: str | None) -> dict[str, Any] | None:
    """Parsed ``--eval-mode-options`` for search-probe/intruder (``None`` for other modes)."""
    if eval_mode == "search-probe":
        from research.v3_ppo.search_probe import parse_search_options

        return parse_search_options(raw)
    if eval_mode == "intruder":
        from research.v3_ppo.intruder_eval import parse_intruder_options

        return parse_intruder_options(raw)
    return None


_SEARCH_COST_KEYS: frozenset[str] = frozenset(
    {
        "horizon",
        "period",
        "candidates",
        "plan_world_chunk",
        "world_slice",
        "search_seats",
        "rollout_samples",
    }
)


def _search_cost_signature(opts: dict[str, Any], num_envs: int) -> dict[str, Any]:
    """Options that set the per-tick cost of a search-probe unit; the slice counts by width only,
    so one canary sizes every equal-width world slice."""
    sig = {k: v for k, v in opts.items() if k in _SEARCH_COST_KEYS and k != "world_slice"}
    ws = opts.get("world_slice")
    sig["slice_worlds"] = int(ws[1]) - int(ws[0]) if ws is not None else int(num_envs)
    return json.loads(_canonical_options_json(sig))


def _search_probe_compute_ms(
    layout: dict[str, Any],
    plain_ms_per_tick: float,
    search_ms_per_tick: float | None,
) -> tuple[float, str]:
    """Raw compute ms of one search-probe run: plain ticks at the plain rate, searched ticks at
    the searched rate (measured, or modelled as plain x (1 + rollout world-ticks per searched
    tick / worlds) when only a plain rate is known)."""
    from research.v3_ppo.search_probe import estimate_search_world_ticks

    opts = dict(layout["mode_options"])
    burnin, window = int(layout["eff_burnin"]), int(layout["eff_window"])
    total = burnin + window
    start = burnin if opts.get("search_start_tick") is None else int(opts["search_start_tick"])
    searched = max(0, total - start)
    plain = total - searched + (total if opts.get("with_control", True) else 0)
    if search_ms_per_tick is None:
        wt = estimate_search_world_ticks(
            opts, num_envs=int(layout["eff_envs"]), burnin_ticks=burnin, window_ticks=window
        )
        per_tick = (
            int(opts["horizon"]) * int(wt["branch_worlds_per_plan"]) / int(opts["period"])
        ) / max(1, int(wt["worlds"]))
        search_ms_per_tick = plain_ms_per_tick * (1.0 + per_tick)
        how = "modelled"
    else:
        how = "measured"
    ms = plain * plain_ms_per_tick + searched * float(search_ms_per_tick)
    text = (
        f"{plain} plain ticks * {plain_ms_per_tick:.3f} ms + {searched} searched ticks * "
        f"{float(search_ms_per_tick):.3f} ms ({how})"
    )
    return ms, text


def _canonical_options_json(opts: dict[str, Any]) -> str:
    """Compact, key-sorted JSON for the job env (round-trips through the parsers)."""
    return json.dumps(opts, sort_keys=True, separators=(",", ":"))


def _is_intruder_v2(eval_mode: str, mode_options: dict[str, Any] | None) -> bool:
    """Whether the eval is the opt-in intruder v2 (``"version": 2`` in the mode options)."""
    return eval_mode == "intruder" and mode_options is not None and mode_options.get("version") == 2


def _intruder_v2_plan(
    anchor_meta: dict[str, Any], mode_options: dict[str, Any]
) -> list[tuple[str, tuple[int, int], int]]:
    """Canonical ``(leg, block, candidate index)`` units of an intruder v2 packet."""
    from research.v3_ppo.intruder_v2 import plan_units

    shas = [str(r["src_sha256"]) for r in anchor_meta["candidate_records"]]
    return plan_units(shas, mode_options)


def _intruder_v2_pending_units(
    ctx: _ValidatedPacketContext,
    anchor_meta: dict[str, Any],
    mode_options: dict[str, Any],
) -> list[tuple[str, tuple[int, int], int]]:
    """Planned units not covered by verified prior ``candidates/cand_iv2_*.json`` units."""
    from research.v3_ppo.intruder_v2 import unit_id

    done = {p.stem for p in ctx.prior.eval_candidate_paths}
    shas = [str(r["src_sha256"]) for r in anchor_meta["candidate_records"]]
    return [
        (leg, blk, c)
        for leg, blk, c in _intruder_v2_plan(anchor_meta, mode_options)
        if unit_id(leg, shas[c], blk) not in done
    ]


def _validate_prior_intruder_v2_units(
    ctx: _ValidatedPacketContext,
    *,
    anchor_meta: dict[str, Any],
    mode_options: dict[str, Any],
    eval_game_cfg: GameV3Config,
    eff_learner_slots: int,
    eff_eval_seed: int,
) -> None:
    """Check reused intruder v2 units belong to this plan and match its reuse keys."""
    from research.v3_ppo.intruder_v2 import unit_id, unit_reuse_key, validate_unit_reuse

    shas = [str(r["src_sha256"]) for r in anchor_meta["candidate_records"]]
    ref_shas = [str(r["src_sha256"]) for r in anchor_meta["reference_records"]]
    keys = {
        unit_id(leg, shas[c], blk): unit_reuse_key(
            opts=mode_options,
            leg=leg,
            block=blk,
            base_game_cfg=eval_game_cfg,
            learner_slots=eff_learner_slots,
            seed=eff_eval_seed,
            candidate_sha256=shas[c],
            reference_sha256s=ref_shas,
            scripted=anchor_meta["scripted_opponents"],
        )
        for leg, blk, c in _intruder_v2_plan(anchor_meta, mode_options)
    }
    for unit_json in ctx.prior.eval_candidate_paths:
        uid = unit_json.stem
        if uid not in keys:
            raise ValueError(
                f"Prior unit {unit_json} ({uid!r}) does not belong to this intruder v2 plan "
                f"({len(keys)} units)"
            )
        validate_unit_reuse(uid, json.loads(unit_json.read_text(encoding="utf-8")), keys[uid])


# Intruder v2: a unit (one world block of one leg for one candidate) is the resume unit, so it
# must fit the loss bound for an interruption (AGENTS.md: at most about 45 minutes).
INTRUDER_V2_MAX_UNIT_MINUTES: float = 45.0


# (num_envs, burnin_ticks, window_ticks) defaults per eval sub-mode; other modes use H2H.
_EVAL_WINDOW_DEFAULTS: dict[str, tuple[int, int, int]] = {
    "search-probe": (32, 3000, 2000),
    "intruder": (64, 3000, 6000),
    "anchor": (DEFAULT_ANCHOR_NUM_ENVS, DEFAULT_ANCHOR_BURNIN_TICKS, DEFAULT_ANCHOR_WINDOW_TICKS),
    "long-game": (
        DEFAULT_LONG_GAME_NUM_ENVS,
        DEFAULT_LONG_GAME_BURNIN_TICKS,
        DEFAULT_LONG_GAME_WINDOW_TICKS,
    ),
}
_H2H_WINDOW_DEFAULTS: tuple[int, int, int] = (
    DEFAULT_H2H_NUM_ENVS,
    DEFAULT_H2H_BURNIN_TICKS,
    DEFAULT_H2H_WINDOW_TICKS,
)


def _eval_world_chosen(opts: PreparePacketOptions) -> bool:
    """Whether ``--arena-radius``/``--num-snakes`` choose the eval world explicitly."""
    return opts.arena_radius is not None or opts.num_snakes is not None


def _load_and_validate_checkpoint_records(
    ckpt_paths: Sequence[Path],
    *,
    ref_game_dict: dict[str, Any] | None = None,
    ref_layout_dict: dict[str, Any] | None = None,
    ref_first_path: Path | None = None,
    ignore_world_size: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None]:
    """Load and verify checkpoint records on Mac while checking game/obs compatibility.

    Args:
        ckpt_paths: Checkpoints (or staged eval policy files) to load.
        ref_game_dict: ``game_config`` all checkpoints must match (``None``: take the first).
        ref_layout_dict: Observation layout all checkpoints must match.
        ref_first_path: Path named in mismatch errors as the reference.
        ignore_world_size: Compare ``game_config`` without ``arena_radius``/``num_snakes``
            (an explicitly chosen eval world, or a historical pool).

    Returns:
        ``(records, game_dict, layout_dict)`` where each record holds input/source path,
        source sha256, raw size, ``net_size`` and ``game_config``.

    Raises:
        ValueError: A checkpoint's obs layout or game config is incompatible.
    """
    records: list[dict[str, Any]] = []
    cur_game_dict = ref_game_dict
    cur_layout_dict = ref_layout_dict
    first_p = ref_first_path
    for c_path in ckpt_paths:
        payload, c_sha, c_size = _load_checkpoint_payload(c_path)
        c_cfg = V3PPOConfig.from_dict(payload["config"])
        c_layout_obj = obs_layout_from_ppo_config(c_cfg)
        c_layout = c_layout_obj.to_dict()
        if payload.get("obs_layout") is not None:
            parsed_obs_layout = ObsLayout.from_dict(payload["obs_layout"])
            if parsed_obs_layout != c_layout_obj:
                raise ValueError(f"Checkpoint {c_path} obs_layout does not match its config")
        g_dict = c_cfg.game_config.to_dict()
        geom_key = {
            "fine_size": c_layout_obj.fine_size,
            "mid_size": c_layout_obj.mid_size,
            "wide_size": c_layout_obj.wide_size,
            "scales": list(c_layout_obj.scales),
            "scalar_dim": c_layout_obj.base_scalar_dim,
            "num_actions": c_layout_obj.num_actions,
        }
        if cur_game_dict is None:
            cur_game_dict = g_dict
            cur_layout_dict = geom_key
            first_p = c_path
        elif (
            (
                game_config_dict_without_world_size(g_dict)
                != game_config_dict_without_world_size(cur_game_dict)
            )
            if ignore_world_size
            else g_dict != cur_game_dict
        ) or geom_key != cur_layout_dict:
            raise ValueError(f"Incompatible game_config/obs_layout in {c_path} vs {first_p}")
        orig_path = str(payload.get("source_checkpoint_path") or c_path)
        orig_sha = str(payload.get("source_checkpoint_sha256") or c_sha)
        orig_size = int(payload.get("source_checkpoint_size_bytes") or c_size)
        records.append(
            {
                "input_path": str(c_path),
                "src_path": orig_path,
                "src_sha256": orig_sha,
                "raw_size_bytes": orig_size,
                "net_size": c_cfg.net_size,
                "game_config": g_dict,
                "obs_layout": c_layout,
            }
        )
    return records, cur_game_dict, cur_layout_dict


def _resolve_historical_pool_spec(opts: PreparePacketOptions) -> dict[str, Any] | None:
    """Validate and losslessly pack ``--historical-pool`` checkpoints into memory."""
    if not opts.historical_pool:
        if opts.historical_pool_trunk_bf16:
            raise ValueError("--historical-pool-trunk-bf16 requires --historical-pool")
        return None
    pool_trunk_bf16 = bool(opts.historical_pool_trunk_bf16)
    if pool_trunk_bf16 and not _on_by_default(opts.amp):
        raise ValueError(
            "--historical-pool-trunk-bf16 needs amp on: the bf16 trunk equals the float32 "
            "checkpoint only under CUDA bf16 autocast; drop --no-amp"
        )
    if opts.mode not in ("train", "canary"):
        raise ValueError(
            f"--historical-pool is only supported in --mode train or --mode canary, "
            f"got --mode {opts.mode}"
        )
    ckpt_paths = discover_eval_checkpoints(opts.historical_pool, min_checkpoints=1)
    loaded_records, ref_game_dict, _ = _load_and_validate_checkpoint_records(
        ckpt_paths, ignore_world_size=True
    )
    seen_sha: set[str] = set()
    unique_records: list[dict[str, Any]] = []
    for rec in loaded_records:
        sha = str(rec["src_sha256"])
        if sha not in seen_sha:
            seen_sha.add(sha)
            unique_records.append(rec)
    labels = resolve_unique_labels([Path(rec["src_path"]) for rec in unique_records], None)
    bundle_records = [
        extract_eval_policy_bundle_record(
            Path(rec.get("input_path") or rec["src_path"]),
            weights_only=True,
            **({"trunk_bf16": True} if pool_trunk_bf16 else {}),
        )
        for rec in unique_records
    ]
    bundle_bytes, bundle_summary = pack_eval_policy_bundle_records(bundle_records)
    return {
        "records": unique_records,
        "labels": labels,
        "net_sizes": tuple(str(rec["net_size"]) for rec in unique_records),
        "game_config": dict(ref_game_dict or {}),
        "bundle_records": bundle_records,
        "bundle_bytes": bundle_bytes,
        "bundle_summary": bundle_summary,
        "raw_total_bytes": sum(int(rec["raw_size_bytes"]) for rec in unique_records),
        **({"trunk_bf16": True} if pool_trunk_bf16 else {}),
    }


def _policy_specs_from_records(
    records: Sequence[dict[str, Any]],
    labels: Sequence[str],
) -> list[dict[str, Any]]:
    """Number checkpoint records and attach their label and a filesystem-safe slug.

    Args:
        records: Records from ``_load_and_validate_checkpoint_records``.
        labels: One unique label per record.

    Returns:
        ``{"index", "label", "safe_slug", **record}`` per record (slug <= 40 chars).
    """
    policy_specs: list[dict[str, Any]] = []
    for idx, (rec, lbl) in enumerate(zip(records, labels)):
        safe_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", lbl).strip("_") or f"p{idx:02d}"
        policy_specs.append(
            {
                "index": idx,
                "label": lbl,
                "safe_slug": safe_slug[:40],
                **rec,
            }
        )
    return policy_specs


def _add_bundle_records(
    records: Sequence[dict[str, Any]],
    labels: Sequence[str],
    *,
    bundle_idx_by_sha: dict[str, int],
    unique_records: list[dict[str, Any]],
    unique_default_labels: list[str],
) -> list[int]:
    """Add records to the de-duplicated bundle list (keyed by source sha256).

    Args:
        records: Candidate or reference records, in order.
        labels: Their labels.
        bundle_idx_by_sha: Running source-sha256 -> bundle index map (updated in place).
        unique_records: Running unique record list (appended in place).
        unique_default_labels: Running label list matching ``unique_records``.

    Returns:
        The bundle index of every record in ``records``.
    """
    bundle_indices: list[int] = []
    for rec, lbl in zip(records, labels):
        sha = str(rec["src_sha256"])
        if sha not in bundle_idx_by_sha:
            bundle_idx_by_sha[sha] = len(unique_records)
            unique_records.append(rec)
            unique_default_labels.append(lbl)
        bundle_indices.append(bundle_idx_by_sha[sha])
    return bundle_indices


def _resolve_anchor_policy_specs(
    opts: PreparePacketOptions,
    use_weights_only: bool,
) -> tuple[str, list[dict[str, Any]], GameV3Config, int, bool, dict[str, Any] | None]:
    """Resolve anchor candidates/references into one de-duplicated policy bundle.

    Args:
        opts: Packet options (``eval_candidates`` or ``eval_policies``, ``eval_references``,
            labels, ``anchor_scripted``).
        use_weights_only: Policy-only staging flag, passed through.

    Returns:
        The ``_resolve_eval_policy_specs`` tuple for ``eval_mode="anchor"``; ``anchor_meta``
        holds candidate/reference records, labels, bundle indices and scripted opponents.
    """
    cand_sources = opts.eval_candidates if opts.eval_candidates else opts.eval_policies
    if not cand_sources:
        raise ValueError("--eval-mode anchor requires --candidates DIR_OR_LIST")
    norm_pool = normalize_anchor_pool(opts.anchor_pool)
    cand_paths = discover_eval_checkpoints(cand_sources, min_checkpoints=1)
    ref_paths = (
        discover_eval_checkpoints(opts.eval_references, min_checkpoints=0)
        if opts.eval_references
        else []
    )
    if norm_pool is not None and opts.eval_reference_labels is not None:
        raise ValueError(
            "Cannot combine --anchor-pool with --reference-labels; "
            "named anchor pools reorder references by SHA-256 and use pool labels."
        )
    if norm_pool is not None and not ref_paths:
        raise ValueError(
            f"--anchor-pool {norm_pool} requires --references supplying checkpoint paths "
            "matching the pool's committed SHA-256s"
        )
    if opts.eval_labels is not None:
        resolve_unique_labels(cand_paths, opts.eval_labels)
    if norm_pool is None and opts.eval_reference_labels is not None and ref_paths:
        resolve_unique_labels(ref_paths, opts.eval_reference_labels)

    world_chosen = _eval_world_chosen(opts)
    cand_records, ref_game_dict, ref_layout_dict = _load_and_validate_checkpoint_records(
        cand_paths, ignore_world_size=world_chosen
    )
    all_ref_records, ref_game_dict, ref_layout_dict = _load_and_validate_checkpoint_records(
        ref_paths,
        ref_game_dict=ref_game_dict,
        ref_layout_dict=ref_layout_dict,
        ref_first_path=cand_paths[0],
        ignore_world_size=world_chosen,
    )
    opponent_seat_counts: list[int] | None = None
    if norm_pool is not None:
        pool_spec = get_anchor_pool_spec(norm_pool)
        if opts.anchor_scripted is not None:
            req_scr = parse_anchor_scripted_opponents(opts.anchor_scripted)
            if req_scr != pool_spec["scripted_opponents"]:
                raise ValueError(
                    f"Conflicting anchor_scripted={opts.anchor_scripted!r} for "
                    f"anchor_pool={norm_pool!r} (expected {pool_spec['scripted_opponents']!r})"
                )
        ref_records = resolve_anchor_pool_items(
            norm_pool,
            [*all_ref_records, *cand_records],
            get_sha256=lambda rec: str(rec["src_sha256"]),
            source_label="--references",
        )
        scripted_ops = pool_spec["scripted_opponents"]
        opponent_seat_counts = [int(c) for c in pool_spec["opponent_seat_counts"]]
    else:
        ref_records = all_ref_records
        scripted_ops = parse_anchor_scripted_opponents(opts.anchor_scripted)

    cand_labels = resolve_unique_labels(
        [Path(rec["src_path"]) for rec in cand_records],
        opts.eval_labels,
    )
    ref_labels = (
        resolve_unique_labels(
            [Path(rec["src_path"]) for rec in ref_records],
            opts.eval_reference_labels,
        )
        if ref_records
        else []
    )

    # Deduplicate bundle entries by original checkpoint SHA-256 (candidates first, then refs).
    bundle_idx_by_sha: dict[str, int] = {}
    unique_records: list[dict[str, Any]] = []
    unique_default_labels: list[str] = []
    cand_bundle_indices = _add_bundle_records(
        cand_records,
        cand_labels,
        bundle_idx_by_sha=bundle_idx_by_sha,
        unique_records=unique_records,
        unique_default_labels=unique_default_labels,
    )
    ref_bundle_indices = _add_bundle_records(
        ref_records,
        ref_labels,
        bundle_idx_by_sha=bundle_idx_by_sha,
        unique_records=unique_records,
        unique_default_labels=unique_default_labels,
    )

    bundle_labels = resolve_unique_labels(
        [Path(rec["src_path"]) for rec in unique_records],
        None,
    )
    raw_total_bytes = sum(int(rec["raw_size_bytes"]) for rec in unique_records)
    policy_specs = _policy_specs_from_records(unique_records, bundle_labels)
    assert ref_game_dict is not None
    eval_game_cfg = (
        eval_world_game_config(
            [rec["game_config"] for rec in [*cand_records, *ref_records]],
            arena_radius=opts.arena_radius,
            num_snakes=opts.num_snakes,
        )
        if world_chosen
        else GameV3Config.from_dict({**ref_game_dict, "max_life_ticks": 0})
    )
    anchor_meta = {
        "candidate_records": cand_records,
        "reference_records": ref_records,
        "candidate_labels": cand_labels,
        "reference_labels": ref_labels,
        "candidate_bundle_indices": cand_bundle_indices,
        "reference_bundle_indices": ref_bundle_indices,
        "scripted_opponents": list(scripted_ops),
        "anchor_pool": norm_pool,
        "opponent_seat_counts": opponent_seat_counts,
    }
    return (
        "anchor",
        policy_specs,
        eval_game_cfg,
        raw_total_bytes,
        use_weights_only,
        anchor_meta,
    )


def _resolve_eval_policy_specs(
    opts: PreparePacketOptions,
) -> tuple[str, list[dict[str, Any]], GameV3Config, int, bool, dict[str, Any] | None]:
    """Validate and resolve eval mode, checkpoint metadata, game_config, and weights-only flag.

    Args:
        opts: Packet options.

    Returns:
        ``(eval_mode, policy_specs, eval_game_cfg, raw_total_bytes, use_weights_only,
        anchor_meta)``; ``anchor_meta`` is ``None`` outside anchor mode.

    Raises:
        ValueError: Invalid ``eval_weights_only``/``eval_mode`` or wrong checkpoint count.
    """
    if opts.eval_weights_only not in ("auto", "true", "false"):
        raise ValueError(
            f"eval_weights_only must be 'auto', 'true', or 'false', got {opts.eval_weights_only!r}"
        )

    eff_eval_mode = opts.eval_mode
    if eff_eval_mode is not None and eff_eval_mode not in EVAL_MODES:
        raise ValueError(f"eval_mode must be one of {EVAL_MODES}, got {eff_eval_mode!r}")

    if eff_eval_mode is None:
        if opts.eval_candidates:
            eff_eval_mode = "anchor"
        elif opts.eval_round_robin:
            eff_eval_mode = "round-robin"
        elif len(opts.eval_policies) == 1:
            eff_eval_mode = "long-game"
        elif len(opts.eval_policies) >= 2:
            eff_eval_mode = "head-to-head"
        else:
            raise ValueError(
                "--mode eval requires --eval-policies (1 for long-game, 2..6 for head-to-head), "
                "--eval-round-robin DIR_OR_LIST, or --candidates DIR_OR_LIST"
            )

    use_weights_only = opts.eval_weights_only != "false"

    if _eval_world_chosen(opts) and eff_eval_mode == "search-probe":
        raise ValueError(
            "--arena-radius/--num-snakes (eval world) are not supported in --eval-mode "
            "search-probe"
        )
    if opts.num_snakes is not None and eff_eval_mode == "intruder":
        raise ValueError("--num-snakes (eval world) is not supported in --eval-mode intruder")
    if eff_eval_mode == "anchor":
        return _resolve_anchor_policy_specs(opts, use_weights_only)

    if eff_eval_mode == "intruder":
        if opts.anchor_pool is not None:
            raise ValueError("--eval-mode intruder does not take --anchor-pool")
        if opts.anchor_scripted is None:
            raise ValueError("--eval-mode intruder needs an explicit --anchor-scripted list")
        i_opts = _parse_mode_options("intruder", opts.eval_mode_options)
        assert i_opts is not None
        _, specs, game_cfg, raw_bytes, wo, meta = _resolve_anchor_policy_specs(
            opts, use_weights_only
        )
        assert meta is not None
        meta["opponent_seat_counts"] = list(i_opts["seat_counts"])
        return "intruder", specs, game_cfg, raw_bytes, wo, meta

    if eff_eval_mode == "round-robin":
        sources = opts.eval_round_robin if opts.eval_round_robin else opts.eval_policies
        if not sources:
            raise ValueError(
                "--eval-mode round-robin requires --eval-round-robin or --eval-policies"
            )
        ckpt_paths = discover_round_robin_checkpoints(sources)
    elif eff_eval_mode in ("long-game", "search-probe"):
        if len(opts.eval_policies) != 1:
            raise ValueError(
                f"--eval-mode {eff_eval_mode} requires exactly 1 checkpoint via --eval-policies, "
                f"got {len(opts.eval_policies)}"
            )
        ckpt_paths = [Path(opts.eval_policies[0]).resolve()]
    else:
        if not (2 <= len(opts.eval_policies) <= 6):
            raise ValueError(
                f"--eval-mode head-to-head requires 2 to 6 checkpoints via --eval-policies, "
                f"got {len(opts.eval_policies)}"
            )
        ckpt_paths = [Path(p).resolve() for p in opts.eval_policies]

    if opts.eval_labels is not None:
        resolve_unique_labels(ckpt_paths, opts.eval_labels)

    world_chosen = _eval_world_chosen(opts)
    loaded_records, ref_game_dict, _ = _load_and_validate_checkpoint_records(
        ckpt_paths, ignore_world_size=world_chosen
    )
    raw_total_bytes = sum(int(rec["raw_size_bytes"]) for rec in loaded_records)
    labels = resolve_unique_labels(
        [Path(rec["src_path"]) for rec in loaded_records],
        opts.eval_labels,
    )
    policy_specs = _policy_specs_from_records(loaded_records, labels)

    assert ref_game_dict is not None
    eval_game_cfg = (
        eval_world_game_config(
            [rec["game_config"] for rec in loaded_records],
            arena_radius=opts.arena_radius,
            num_snakes=opts.num_snakes,
        )
        if world_chosen
        else GameV3Config.from_dict({**ref_game_dict, "max_life_ticks": 0})
    )
    return eff_eval_mode, policy_specs, eval_game_cfg, raw_total_bytes, use_weights_only, None


def _require_fits_vram(
    mem_est: dict[str, Any],
    budget_bytes: int,
    gpu_norm: str,
    *,
    what: str = "estimated peak VRAM",
) -> None:
    """Refuse an eval packet whose estimated peak VRAM exceeds the GPU budget.

    Args:
        mem_est: ``estimate_eval_memory`` record.
        budget_bytes: GPU VRAM budget.
        gpu_norm: GPU label for the message.
        what: Description of the estimate used in the message.

    Raises:
        ValueError: ``mem_est["estimated_peak_bytes"] > budget_bytes``.
    """
    if int(mem_est["estimated_peak_bytes"]) > budget_bytes:
        raise ValueError(
            f"Refusing eval packet on {gpu_norm}: {what} "
            f"{int(mem_est['estimated_peak_bytes']) / 1e9:.2f} GB exceeds "
            f"{budget_bytes / 1e9:.2f} GB budget."
        )


def _validate_prior_eval_pairs(
    opts: PreparePacketOptions,
    ctx: _ValidatedPacketContext,
    *,
    eff_eval_mode: str,
    policy_specs: Sequence[dict[str, Any]],
    eff_envs: int,
    eff_burnin: int,
    eff_window: int,
    eff_eval_seed: int,
) -> None:
    """Check reused round-robin pair units belong to this allocation and reuse key."""
    if eff_eval_mode != "round-robin":
        raise ValueError(
            f"prior eval_pairs continuation is only supported in round-robin mode, "
            f"got {eff_eval_mode!r}"
        )
    valid_pairs = {
        f"pair_{i:02d}_{j:02d}": (i, j)
        for i in range(len(policy_specs))
        for j in range(i + 1, len(policy_specs))
    }
    for pair_json in ctx.prior.eval_pair_paths:
        uid = pair_json.stem
        if uid not in valid_pairs:
            raise ValueError(
                f"Prior pair artifact {pair_json} ({uid!r}) does not belong to "
                f"{len(policy_specs)}-policy round-robin allocation"
            )
        idx_a, idx_b = valid_pairs[uid]
        expected_rk = build_pair_reuse_key(
            num_envs=eff_envs,
            burnin_ticks=eff_burnin,
            window_ticks=eff_window,
            greedy=bool(opts.eval_greedy),
            seed=eff_eval_seed,
            policy_a_sha256=str(policy_specs[idx_a]["src_sha256"]),
            policy_b_sha256=str(policy_specs[idx_b]["src_sha256"]),
            eval_world=eval_world_record(opts.arena_radius, opts.num_snakes),
        )
        parsed_pair = json.loads(pair_json.read_text(encoding="utf-8"))
        validate_pair_unit_reuse(uid, parsed_pair, expected_rk)


def _validate_prior_eval_candidates(
    opts: PreparePacketOptions,
    ctx: _ValidatedPacketContext,
    *,
    eff_eval_mode: str,
    anchor_meta: dict[str, Any] | None,
    eval_game_cfg: GameV3Config,
    eff_envs: int,
    n_snakes: int,
    eff_learner_slots: int,
    eff_burnin: int,
    eff_window: int,
    eff_eval_seed: int,
    eff_anchor_temps: tuple[float, ...],
    eff_anchor_ref_temp: float,
) -> None:
    """Check reused anchor candidate units belong to this allocation and reuse key."""
    if eff_eval_mode != "anchor":
        raise ValueError(
            f"prior eval_candidates continuation is only supported in anchor mode, "
            f"got {eff_eval_mode!r}"
        )
    assert anchor_meta is not None
    cand_records = anchor_meta["candidate_records"]
    ref_records = anchor_meta["reference_records"]
    scripted_ops = anchor_meta["scripted_opponents"]
    valid_cands: dict[str, tuple[str, float]] = {}
    for rec in cand_records:
        src_sha = str(rec["src_sha256"])
        for cand_t in eff_anchor_temps:
            uid_t = candidate_unit_id(
                src_sha,
                temperature=(1.0 if opts.eval_greedy else cand_t),
                reference_temperature=(1.0 if opts.eval_greedy else eff_anchor_ref_temp),
            )
            valid_cands[uid_t] = (src_sha, cand_t)
    ref_shas = [str(rec["src_sha256"]) for rec in ref_records]
    for cand_json in ctx.prior.eval_candidate_paths:
        uid = cand_json.stem
        if uid not in valid_cands:
            raise ValueError(
                f"Prior anchor candidate artifact {cand_json} ({uid!r}) does not belong to "
                f"{len(valid_cands)}-entry anchor allocation"
            )
        exp_cand_sha, exp_cand_t = valid_cands[uid]
        expected_rk = build_anchor_candidate_reuse_key(
            arena_radius=float(eval_game_cfg.arena_radius),
            num_envs=eff_envs,
            num_snakes=n_snakes,
            learner_slots=eff_learner_slots,
            burnin_ticks=eff_burnin,
            window_ticks=eff_window,
            greedy=bool(opts.eval_greedy),
            seed=eff_eval_seed,
            candidate_sha256=exp_cand_sha,
            reference_sha256s=ref_shas,
            scripted_opponents=scripted_ops,
            temperature=(1.0 if opts.eval_greedy else exp_cand_t),
            reference_temperature=(1.0 if opts.eval_greedy else eff_anchor_ref_temp),
            opponent_seat_counts=anchor_meta.get("opponent_seat_counts"),
            anchor_pool=anchor_meta.get("anchor_pool"),
        )
        parsed_cand = json.loads(cand_json.read_text(encoding="utf-8"))
        validate_anchor_candidate_unit_reuse(
            uid,
            parsed_cand,
            expected_rk,
            require_telemetry=bool(opts.anchor_telemetry),
        )


def _resolve_and_validate_eval_layout(
    opts: PreparePacketOptions,
    ctx: _ValidatedPacketContext,
) -> dict[str, Any]:
    """Validate eval divisibility, prior unit reuse keys, VRAM budget, and batch layout.

    Args:
        opts: Packet options.
        ctx: Validated packet context (GPU, prior units).

    Returns:
        Layout record: eval mode, policy specs, game config, effective worlds/seats/ticks,
        pair/batch counts, memory estimate, anchor ledger spec and net sizes.

    Raises:
        ValueError: Invalid ticks/seats/world divisibility, foreign prior units, or VRAM.
    """
    (
        eff_eval_mode,
        policy_specs,
        eval_game_cfg,
        raw_total_bytes,
        use_weights_only,
        anchor_meta,
    ) = _resolve_eval_policy_specs(opts)
    n_snakes = int(eval_game_cfg.num_snakes)

    if eff_eval_mode == "anchor":
        eff_eval_seed, norm_seed_bank = resolve_anchor_seed(
            seed=opts.eval_seed,
            anchor_seed=opts.anchor_seed,
            seed_bank=opts.anchor_seed_bank,
        )
    else:
        norm_seed_bank = None
        eff_eval_seed = (
            int(opts.anchor_seed)
            if opts.anchor_seed is not None
            else (int(opts.eval_seed) if opts.eval_seed is not None else int(DEFAULT_EVAL_SEED))
        )
    eff_anchor_temps = parse_anchor_temperatures(opts.anchor_temperature, opts.anchor_temperatures)
    eff_anchor_ref_temp = (
        DEFAULT_ANCHOR_REFERENCE_TEMPERATURE
        if opts.anchor_reference_temperature is None
        else validate_anchor_temperature(
            opts.anchor_reference_temperature,
            field_name="anchor_reference_temperature",
        )
    )
    eff_anchor_headline = normalize_anchor_headline_metric(opts.anchor_headline_metric)

    def_envs, def_burnin, def_window = _EVAL_WINDOW_DEFAULTS.get(
        eff_eval_mode, _H2H_WINDOW_DEFAULTS
    )
    req_envs = (
        (opts.anchor_worlds if opts.anchor_worlds is not None else opts.num_envs)
        if eff_eval_mode == "anchor"
        else opts.num_envs
    )
    eff_envs = def_envs if req_envs is None else int(req_envs)
    eff_burnin = def_burnin if opts.eval_burnin_ticks is None else int(opts.eval_burnin_ticks)
    eff_window = def_window if opts.eval_window_ticks is None else int(opts.eval_window_ticks)
    mode_options = _parse_mode_options(eff_eval_mode, opts.eval_mode_options)
    def_learner_slots = (
        DEFAULT_ANCHOR_LEARNER_SLOTS
        if eff_eval_mode == "anchor"
        else (_INTRUDER_DEFAULT_LEARNER_SLOTS if eff_eval_mode == "intruder" else n_snakes)
    )
    req_ls = (
        (opts.anchor_learner_slots if opts.anchor_learner_slots is not None else opts.learner_slots)
        if eff_eval_mode == "anchor"
        else opts.learner_slots
    )
    eff_learner_slots = def_learner_slots if req_ls is None else int(req_ls)
    is_v2 = _is_intruder_v2(eff_eval_mode, mode_options)
    if is_v2:
        assert mode_options is not None
        # v2 options own the worlds and ticks; a session plays one world block at a time.
        for flag, req, want in (
            ("--num-envs", opts.num_envs, mode_options["world_block"]),
            ("--eval-burnin-ticks", opts.eval_burnin_ticks, mode_options["burnin_ticks"]),
            ("--eval-window-ticks", opts.eval_window_ticks, mode_options["window_ticks"]),
        ):
            if req is not None and int(req) != int(want):
                raise ValueError(f"intruder v2: {flag} {req} differs from the options ({want})")
        eff_envs = int(mode_options["world_block"])
        eff_burnin = int(mode_options["burnin_ticks"])
        eff_window = int(mode_options["window_ticks"])

    if eff_envs < 1:
        raise ValueError(f"eval num_envs must be >= 1, got {eff_envs}")
    if eff_burnin < 0:
        raise ValueError(f"eval burnin_ticks must be >= 0, got {eff_burnin}")
    if eff_window < 6:
        raise ValueError(f"eval window_ticks must be >= 6, got {eff_window}")

    if eff_eval_mode in ("anchor", "intruder"):
        assert anchor_meta is not None
        if not (1 <= eff_learner_slots <= n_snakes):
            raise ValueError(
                f"anchor learner_slots must be in [1, {n_snakes}], got {eff_learner_slots}"
            )
        ref_records = anchor_meta["reference_records"]
        scripted_ops = anchor_meta["scripted_opponents"]
        if eff_learner_slots < n_snakes and (len(ref_records) + len(scripted_ops)) < 1:
            raise ValueError(
                f"anchor mode with learner_slots={eff_learner_slots} < {n_snakes} requires "
                "at least one reference checkpoint or scripted opponent"
            )
        if anchor_meta.get("opponent_seat_counts") is not None:
            normalize_anchor_opponent_seat_counts(
                anchor_meta["opponent_seat_counts"],
                num_opponents=len(ref_records) + len(scripted_ops),
                opp_seats=n_snakes - eff_learner_slots,
            )

    if eff_eval_mode in ("search-probe", "intruder") and opts.eval_greedy:
        raise ValueError(f"--eval-mode {eff_eval_mode} plays T=1 sampled actions; drop --greedy")
    if eff_eval_mode == "intruder":
        assert anchor_meta is not None and mode_options is not None
        if anchor_meta.get("opponent_seat_counts") is None:
            raise ValueError("intruder needs seat_counts in --eval-mode-options")
    if eff_eval_mode == "search-probe":
        from research.v3_ppo.search_probe import slice_worlds

        assert mode_options is not None
        slice_worlds(mode_options, eff_envs)
        if int(mode_options["search_seats"]) >= n_snakes:
            raise ValueError("search-probe search_seats must leave at least one plain seat")
        if opts.learner_slots is not None:
            raise ValueError("search-probe takes search_seats in --eval-mode-options")

    if eff_eval_mode == "head-to-head" and eff_envs % len(policy_specs) != 0:
        raise ValueError(
            f"head-to-head requires num_envs ({eff_envs}) to be a multiple of the number of "
            f"policies sharing a world ({len(policy_specs)}) so rotated seats cancel slot bias."
        )
    if eff_eval_mode == "round-robin" and eff_envs % 2 != 0:
        raise ValueError(
            f"round-robin requires num_envs ({eff_envs}) per pair to be a multiple of 2 "
            "policies sharing a world so rotated seats cancel slot bias."
        )

    if ctx.prior.kind == "eval_pairs":
        _validate_prior_eval_pairs(
            opts,
            ctx,
            eff_eval_mode=eff_eval_mode,
            policy_specs=policy_specs,
            eff_envs=eff_envs,
            eff_burnin=eff_burnin,
            eff_window=eff_window,
            eff_eval_seed=eff_eval_seed,
        )

    if ctx.prior.kind == "eval_candidates" and is_v2:
        assert anchor_meta is not None and mode_options is not None
        _validate_prior_intruder_v2_units(
            ctx,
            anchor_meta=anchor_meta,
            mode_options=mode_options,
            eval_game_cfg=eval_game_cfg,
            eff_learner_slots=eff_learner_slots,
            eff_eval_seed=eff_eval_seed,
        )
    elif ctx.prior.kind == "eval_candidates":
        _validate_prior_eval_candidates(
            opts,
            ctx,
            eff_eval_mode=eff_eval_mode,
            anchor_meta=anchor_meta,
            eval_game_cfg=eval_game_cfg,
            eff_envs=eff_envs,
            n_snakes=n_snakes,
            eff_learner_slots=eff_learner_slots,
            eff_burnin=eff_burnin,
            eff_window=eff_window,
            eff_eval_seed=eff_eval_seed,
            eff_anchor_temps=eff_anchor_temps,
            eff_anchor_ref_temp=eff_anchor_ref_temp,
        )

    budget_bytes = int(GPU_VRAM_BUDGET_BYTES[ctx.gpu_norm])
    net_sizes: list[NetSize] = [sp["net_size"] for sp in policy_specs]
    eff_amp = _on_by_default(opts.amp)
    if opts.eval_trunk_bf16 and not (eff_amp and use_weights_only):
        raise ValueError(
            "--eval-trunk-bf16 needs weights-only staging and amp on (bf16 autocast eval); "
            "drop --no-amp / --eval-weights-only false"
        )
    vram_max_ppb: int | None = None
    anchor_ledger_spec: dict[str, Any] | None = None
    cand_net_sizes: list[NetSize] = []
    ref_net_sizes: list[NetSize] = []

    if eff_eval_mode == "round-robin":
        reused_pair_ids = {p.stem for p in ctx.prior.eval_pair_paths}
        total_pairs = (len(policy_specs) * (len(policy_specs) - 1)) // 2
        remaining_pairs = total_pairs - len(reused_pair_ids)
        sizing_pairs = max(1, remaining_pairs)
        if opts.eval_sequential_pairs:
            eff_pairs_per_batch = 1
            num_batches = remaining_pairs
            batch_worlds = eff_envs
            mem_est = estimate_eval_memory(
                game_cfg=eval_game_cfg,
                net_sizes=net_sizes,
                eval_mode="round-robin",
                num_envs_per_match=eff_envs,
                pairs_per_batch=1,
                amp=eff_amp,
                gpu=ctx.gpu_norm,
            )
            _require_fits_vram(
                mem_est, budget_bytes, ctx.gpu_norm, what="sequential single-pair peak VRAM"
            )
        else:
            vram_max_ppb, _ = select_pairs_per_batch(
                game_cfg=eval_game_cfg,
                net_sizes=net_sizes,
                num_envs_per_pair=eff_envs,
                total_pairs_to_run=sizing_pairs,
                vram_budget_bytes=budget_bytes,
                amp=eff_amp,
                max_pairs_override=None,
                gpu_label=ctx.gpu_norm,
            )
            eff_pairs_per_batch, mem_est = select_pairs_per_batch(
                game_cfg=eval_game_cfg,
                net_sizes=net_sizes,
                num_envs_per_pair=eff_envs,
                total_pairs_to_run=sizing_pairs,
                vram_budget_bytes=budget_bytes,
                amp=eff_amp,
                max_pairs_override=opts.eval_max_pairs_per_batch,
                gpu_label=ctx.gpu_norm,
            )
            num_batches = (
                int(math.ceil(remaining_pairs / eff_pairs_per_batch)) if remaining_pairs > 0 else 0
            )
            batch_worlds = eff_pairs_per_batch * eff_envs
    elif eff_eval_mode == "anchor":
        assert anchor_meta is not None
        cand_records = anchor_meta["candidate_records"]
        ref_records = anchor_meta["reference_records"]
        cand_net_sizes = [rec["net_size"] for rec in cand_records for _ in eff_anchor_temps]
        ref_net_sizes = [rec["net_size"] for rec in ref_records]
        reused_cand_ids = {p.stem for p in ctx.prior.eval_candidate_paths}
        total_pairs = len(cand_records) * len(eff_anchor_temps)
        remaining_pairs = sum(
            1
            for rec in cand_records
            for cand_t in eff_anchor_temps
            if candidate_unit_id(
                str(rec["src_sha256"]),
                temperature=(1.0 if opts.eval_greedy else cand_t),
                reference_temperature=(1.0 if opts.eval_greedy else eff_anchor_ref_temp),
            )
            not in reused_cand_ids
        )
        eff_pairs_per_batch = 1
        num_batches = remaining_pairs
        batch_worlds = eff_envs
        mem_est = estimate_eval_memory(
            game_cfg=eval_game_cfg,
            net_sizes=net_sizes,
            eval_mode="anchor",
            num_envs_per_match=eff_envs,
            pairs_per_batch=1,
            learner_slots=eff_learner_slots,
            num_reference_policies=len(ref_records),
            num_scripted_opponents=len(anchor_meta["scripted_opponents"]),
            opponent_seat_counts=anchor_meta.get("opponent_seat_counts"),
            amp=eff_amp,
            gpu=ctx.gpu_norm,
        )
        _require_fits_vram(mem_est, budget_bytes, ctx.gpu_norm)
        anchor_ledger_spec = {
            "candidate_bundle_indices": list(anchor_meta["candidate_bundle_indices"]),
            "reference_bundle_indices": list(anchor_meta["reference_bundle_indices"]),
            "candidate_labels": list(anchor_meta["candidate_labels"]),
            "reference_labels": list(anchor_meta["reference_labels"]),
            "candidate_sha256s": [str(r["src_sha256"]) for r in cand_records],
            "reference_sha256s": [str(r["src_sha256"]) for r in ref_records],
            "scripted_opponents": list(anchor_meta["scripted_opponents"]),
            "learner_slots": int(eff_learner_slots),
        }
        if anchor_meta.get("anchor_pool") is not None:
            anchor_ledger_spec["anchor_pool"] = str(anchor_meta["anchor_pool"])
        if anchor_meta.get("opponent_seat_counts") is not None:
            anchor_ledger_spec["opponent_seat_counts"] = [
                int(c) for c in anchor_meta["opponent_seat_counts"]
            ]
        if norm_seed_bank is not None:
            anchor_ledger_spec["seed_bank"] = norm_seed_bank
        if not opts.eval_greedy and eff_anchor_temps != (1.0,):
            anchor_ledger_spec["temperatures"] = [float(t) for t in eff_anchor_temps]
        if not opts.eval_greedy and eff_anchor_ref_temp != 1.0:
            anchor_ledger_spec["reference_temperature"] = float(eff_anchor_ref_temp)
        if eff_anchor_headline != DEFAULT_ANCHOR_HEADLINE_METRIC:
            anchor_ledger_spec["headline_metric"] = eff_anchor_headline
        if opts.anchor_telemetry:
            anchor_ledger_spec["telemetry"] = True
    elif eff_eval_mode == "intruder":
        assert anchor_meta is not None
        cand_records = anchor_meta["candidate_records"]
        ref_records = anchor_meta["reference_records"]
        cand_net_sizes = [rec["net_size"] for rec in cand_records]
        ref_net_sizes = [rec["net_size"] for rec in ref_records]
        total_pairs = len(cand_records)
        remaining_pairs = total_pairs
        if is_v2:
            assert mode_options is not None
            v2_pending = _intruder_v2_pending_units(ctx, anchor_meta, mode_options)
            total_pairs = len(_intruder_v2_plan(anchor_meta, mode_options))
            remaining_pairs = len(v2_pending)
        eff_pairs_per_batch = 1
        num_batches = remaining_pairs
        batch_worlds = eff_envs
        mem_est = estimate_eval_memory(
            game_cfg=eval_game_cfg,
            net_sizes=net_sizes,
            eval_mode="intruder",
            num_envs_per_match=eff_envs,
            pairs_per_batch=1,
            learner_slots=eff_learner_slots,
            num_reference_policies=len(ref_records),
            num_scripted_opponents=len(anchor_meta["scripted_opponents"]),
            opponent_seat_counts=anchor_meta.get("opponent_seat_counts"),
            amp=eff_amp,
            gpu=ctx.gpu_norm,
        )
        _require_fits_vram(mem_est, budget_bytes, ctx.gpu_norm)
        anchor_ledger_spec = {
            "candidate_bundle_indices": list(anchor_meta["candidate_bundle_indices"]),
            "reference_bundle_indices": list(anchor_meta["reference_bundle_indices"]),
            "candidate_labels": list(anchor_meta["candidate_labels"]),
            "reference_labels": list(anchor_meta["reference_labels"]),
            "candidate_sha256s": [str(r["src_sha256"]) for r in cand_records],
            "reference_sha256s": [str(r["src_sha256"]) for r in ref_records],
            "scripted_opponents": list(anchor_meta["scripted_opponents"]),
            "learner_slots": int(eff_learner_slots),
            "opponent_seat_counts": [int(c) for c in anchor_meta["opponent_seat_counts"]],
        }
    elif eff_eval_mode == "search-probe":
        from research.v3_ppo.search_probe import estimate_search_world_ticks

        assert mode_options is not None
        wt = estimate_search_world_ticks(
            mode_options, num_envs=eff_envs, burnin_ticks=eff_burnin, window_ticks=eff_window
        )
        total_pairs = 1
        remaining_pairs = 1
        eff_pairs_per_batch = 1
        num_batches = 1
        batch_worlds = int(wt["worlds"])
        # Main sim + the branch sim live at once; every seat is a policy row in both.
        mem_est = estimate_eval_memory(
            game_cfg=eval_game_cfg,
            net_sizes=net_sizes,
            eval_mode="search-probe",
            num_envs_per_match=int(wt["worlds"]) + int(wt["branch_sim_worlds"]),
            pairs_per_batch=1,
            amp=eff_amp,
            gpu=ctx.gpu_norm,
        )
        _require_fits_vram(mem_est, budget_bytes, ctx.gpu_norm)
    else:
        total_pairs = 1
        remaining_pairs = 1
        eff_pairs_per_batch = 1
        num_batches = 1
        batch_worlds = eff_envs
        mem_est = estimate_eval_memory(
            game_cfg=eval_game_cfg,
            net_sizes=net_sizes,
            eval_mode=eff_eval_mode,
            num_envs_per_match=eff_envs,
            pairs_per_batch=1,
            learner_slots=opts.learner_slots,
            amp=eff_amp,
            gpu=ctx.gpu_norm,
        )
        _require_fits_vram(mem_est, budget_bytes, ctx.gpu_norm)

    memory_estimate: dict[str, Any] = {
        "gpu": ctx.gpu_norm,
        "budget_bytes": budget_bytes,
        "fits_vram_budget": True,
        **mem_est,
    }
    if vram_max_ppb is not None:
        memory_estimate["vram_max_pairs_per_batch"] = vram_max_ppb

    return {
        "eff_eval_mode": eff_eval_mode,
        "policy_specs": policy_specs,
        "eval_game_cfg": eval_game_cfg,
        "n_snakes": n_snakes,
        "raw_total_bytes": raw_total_bytes,
        "use_weights_only": use_weights_only,
        "eff_envs": eff_envs,
        "eff_learner_slots": eff_learner_slots,
        "eff_burnin": eff_burnin,
        "eff_window": eff_window,
        "total_pairs": total_pairs,
        "remaining_pairs": remaining_pairs,
        "eff_pairs_per_batch": eff_pairs_per_batch,
        "num_batches": num_batches,
        "batch_worlds": batch_worlds,
        "memory_estimate": memory_estimate,
        "anchor_ledger_spec": anchor_ledger_spec,
        "candidate_net_sizes": cand_net_sizes,
        "reference_net_sizes": ref_net_sizes,
        "eff_eval_seed": eff_eval_seed,
        "temperatures_per_checkpoint": len(eff_anchor_temps),
        "mode_options": mode_options,
        "intruder_v2_pending_legs": (
            [leg for leg, _, _ in _intruder_v2_pending_units(ctx, anchor_meta, mode_options)]
            if is_v2 and anchor_meta is not None and mode_options is not None
            else None
        ),
    }


def _eval_mode_env(
    opts: PreparePacketOptions,
    *,
    eff_eval_mode: str,
    eff_learner_slots: int,
    eff_pairs_per_batch: int,
    anchor_ledger_spec: dict[str, Any] | None,
    mode_options: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Job env entries shared by eval packets and eval canaries (seats, opponents, batching).

    Args:
        opts: Packet options.
        eff_eval_mode: Resolved eval sub-mode.
        eff_learner_slots: Resolved learner seats (exported only in anchor mode by default).
        eff_pairs_per_batch: Resolved round-robin pairs per batch.
        anchor_ledger_spec: Anchor ledger spec (scripted opponents) in anchor mode.

    Returns:
        ``V3_PPO_EVAL_LEARNER_SLOTS`` / ``..._OPPONENT_POLICY`` / ``..._GREEDY`` / pair batching /
        ``V3_PPO_ANCHOR_SCRIPTED`` entries that apply.
    """
    env: dict[str, str] = {}
    if mode_options is not None:
        env["V3_PPO_EVAL_MODE_OPTIONS_JSON"] = _canonical_options_json(mode_options)
    if eff_eval_mode == "intruder":
        assert anchor_ledger_spec is not None
        env["V3_PPO_EVAL_LEARNER_SLOTS"] = str(int(eff_learner_slots))
        scripted_i = anchor_ledger_spec["scripted_opponents"]
        env["V3_PPO_ANCHOR_SCRIPTED"] = ",".join(scripted_i) if scripted_i else "none"
        return env
    if opts.learner_slots is not None and eff_eval_mode != "anchor":
        env["V3_PPO_EVAL_LEARNER_SLOTS"] = str(int(opts.learner_slots))
    elif eff_eval_mode == "anchor":
        env["V3_PPO_EVAL_LEARNER_SLOTS"] = str(int(eff_learner_slots))
    if opts.opponent_policy is not None:
        env["V3_PPO_EVAL_OPPONENT_POLICY"] = str(opts.opponent_policy)
    if opts.eval_greedy:
        env["V3_PPO_EVAL_GREEDY"] = "1"
    if eff_eval_mode == "round-robin":
        if opts.eval_sequential_pairs:
            env["V3_PPO_EVAL_SEQUENTIAL_PAIRS"] = "1"
        else:
            env["V3_PPO_EVAL_MAX_PAIRS_PER_BATCH"] = str(int(eff_pairs_per_batch))
    elif eff_eval_mode == "anchor":
        assert anchor_ledger_spec is not None
        scripted_ops = anchor_ledger_spec["scripted_opponents"]
        env["V3_PPO_ANCHOR_SCRIPTED"] = ",".join(scripted_ops) if scripted_ops else "none"
        if "anchor_pool" in anchor_ledger_spec:
            env["V3_PPO_ANCHOR_POOL"] = str(anchor_ledger_spec["anchor_pool"])
        if "seed_bank" in anchor_ledger_spec:
            env["V3_PPO_ANCHOR_SEED_BANK"] = str(anchor_ledger_spec["seed_bank"])
        if "temperatures" in anchor_ledger_spec:
            env["V3_PPO_ANCHOR_TEMPERATURES"] = ",".join(
                format_anchor_temperature(float(t)) for t in anchor_ledger_spec["temperatures"]
            )
        if "reference_temperature" in anchor_ledger_spec:
            env["V3_PPO_ANCHOR_REFERENCE_TEMPERATURE"] = format_anchor_temperature(
                float(anchor_ledger_spec["reference_temperature"])
            )
        if "headline_metric" in anchor_ledger_spec:
            env["V3_PPO_ANCHOR_HEADLINE_METRIC"] = str(anchor_ledger_spec["headline_metric"])
        if anchor_ledger_spec.get("telemetry"):
            env["V3_PPO_ANCHOR_TELEMETRY"] = "1"
    return env


def _size_intruder_v2_session(
    layout: dict[str, Any],
    ctx: _ValidatedPacketContext,
    *,
    base_ms_per_tick: float,
    timing_source: str,
    safety_factor: float,
    available_sec: float,
) -> dict[str, Any]:
    """Size an intruder v2 session: per-leg ms/tick, the unit bound and the units that fit.

    The standard and long legs play the standard game at the measured (or assumed) rate; the
    dense leg uses the canary's dense rate when it measured one. Units run in canonical order,
    so the session plays the longest prefix of pending units that fits; the rest resume in a
    follow-up packet from the verified units (``--prior-output-dir``).

    Raises:
        ValueError: A unit's estimate exceeds the 45-minute resume bound, or none fits.
    """
    from research.v3_ppo.intruder_v2 import leg_ticks

    m_opts = dict(layout["mode_options"])
    smoke = ctx.canary_eval_smoke if timing_source == "canary_measured" else None
    dense_ms = None if smoke is None else smoke.get("intruder_v2_dense_ms_per_tick")
    ms_by_leg = {
        "standard": float(base_ms_per_tick),
        "long": float(base_ms_per_tick),
        "dense": float(dense_ms) if dense_ms is not None else float(base_ms_per_tick),
    }
    pending = list(layout["intruder_v2_pending_legs"])
    unit_ticks = [leg_ticks(m_opts, leg) for leg in pending]
    unit_sec = [t * ms_by_leg[leg] / 1000.0 for t, leg in zip(unit_ticks, pending)]
    unit_min_by_leg = {
        leg: round(leg_ticks(m_opts, leg) * ms_by_leg[leg] * safety_factor / 60000.0, 2)
        for leg in m_opts["legs"]
    }
    worst = max(unit_min_by_leg.values())
    if worst > INTRUDER_V2_MAX_UNIT_MINUTES:
        raise ValueError(
            f"intruder v2 units take up to {worst:.1f} min (with the {safety_factor:.2f}x "
            f"margin; per leg {unit_min_by_leg}) > {INTRUDER_V2_MAX_UNIT_MINUTES:.0f} min resume "
            "bound; use a faster GPU (G4) or a smaller world_block"
        )
    fit, used = 0, 0.0
    for sec in unit_sec:
        if (used + sec) * safety_factor > available_sec:
            break
        used += sec
        fit += 1
    if pending and fit == 0:
        raise ValueError(
            f"no intruder v2 unit fits the session ({available_sec / 60.0:.1f} min available); "
            "raise --eval-session-minutes"
        )
    blocks_per_leg = int(m_opts["worlds"]) // int(m_opts["world_block"])
    total_unit_sec = sum(unit_sec)
    per_session = max(1e-9, available_sec / safety_factor)
    return {
        "units_planned": int(layout["total_pairs"]),
        "units_pending": len(pending),
        "units_this_session": fit,
        "units_after_this_session": len(pending) - fit,
        "sessions_needed_estimate": int(math.ceil(total_unit_sec / per_session)) if pending else 0,
        "ms_per_tick_by_leg": {k: round(v, 4) for k, v in ms_by_leg.items()},
        "dense_rate_source": "canary_measured" if dense_ms is not None else "standard_rate",
        "unit_minutes_by_leg_with_margin": unit_min_by_leg,
        "gpu_hours_per_candidate_by_leg": {
            leg: float(f"{blocks_per_leg * leg_ticks(m_opts, leg) * ms_by_leg[leg] / 3.6e6:.4g}")
            for leg in m_opts["legs"]
        },
        "session_raw_compute_seconds": round(used, 2),
        "session_sim_ticks": int(sum(unit_ticks[:fit])),
        "max_unit_ticks": int(max(unit_ticks)) if unit_ticks else 0,
        "sizing_text": (
            f"{fit} of {len(pending)} pending units this session "
            f"({sum(unit_ticks[:fit])} sim ticks of {int(m_opts['world_block'])} worlds; "
            f"ms/tick by leg {ms_by_leg})"
        ),
    }


def _resolve_eval_ms_per_tick(
    opts: PreparePacketOptions,
    ctx: _ValidatedPacketContext,
    layout: dict[str, Any],
) -> tuple[float, str]:
    """Choose the ms/tick used to size an eval session and record where it came from.

    Precedence: ``--assume-ms-per-tick``; the bound canary's ``eval_canary_smoke`` (which must
    match the eval mode, pair batching and world count); for anchor without a receipt, the
    calibrated GPU model.

    Args:
        opts: Packet options.
        ctx: Validated packet context (canary smoke metrics, GPU).
        layout: Record from ``_resolve_and_validate_eval_layout``.

    Returns:
        ``(ms_per_tick, timing_source)``.

    Raises:
        ValueError: Invalid assumption, mismatched canary smoke, or no timing source.
    """
    eff_eval_mode = str(layout["eff_eval_mode"])
    if opts.assume_ms_per_tick is not None:
        if (
            not math.isfinite(float(opts.assume_ms_per_tick))
            or float(opts.assume_ms_per_tick) <= 0.0
        ):
            raise ValueError(
                f"--assume-ms-per-tick must be finite and > 0, got {opts.assume_ms_per_tick}"
            )
        return float(opts.assume_ms_per_tick), "assumed_override"
    if ctx.canary_eval_smoke is not None:
        smoke = ctx.canary_eval_smoke
        smoke_mode = str(smoke.get("smoke_mode", ""))
        if smoke_mode != eff_eval_mode:
            raise ValueError(
                f"Bound canary eval_canary_smoke mode={smoke_mode!r} does not match "
                f"eval_mode={eff_eval_mode!r}; run an eval canary for this mode or pass "
                "--assume-ms-per-tick."
            )
        if eff_eval_mode == "round-robin":
            want_batched = not bool(opts.eval_sequential_pairs)
            if bool(smoke.get("batched_pairs", False)) != want_batched:
                raise ValueError(
                    f"Bound canary eval_canary_smoke batched_pairs={smoke.get('batched_pairs')} "
                    f"does not match batched_pairs={want_batched}; re-run eval canary or pass "
                    "--assume-ms-per-tick."
                )
        elif eff_eval_mode == "anchor":
            anchor_ledger_spec = layout["anchor_ledger_spec"]
            assert anchor_ledger_spec is not None
            want_pool = normalize_anchor_pool(anchor_ledger_spec.get("anchor_pool"))
            want_scripted = [str(s) for s in anchor_ledger_spec["scripted_opponents"]]
            smoke_pool = (
                normalize_anchor_pool(smoke.get("anchor_pool")) if "anchor_pool" in smoke else None
            )
            if smoke_pool != want_pool:
                raise ValueError(
                    f"Bound canary eval_canary_smoke anchor_pool={smoke_pool!r} does not match "
                    f"packet anchor_pool={want_pool!r}; re-run eval canary for this pool or pass "
                    "--assume-ms-per-tick."
                )
            raw_smoke_scripted = smoke.get("scripted_opponents")
            if isinstance(raw_smoke_scripted, Sequence) and not isinstance(
                raw_smoke_scripted, (str, bytes)
            ):
                smoke_scripted = [str(s) for s in raw_smoke_scripted]
            elif "scripted_opponents" not in smoke and smoke_pool is None:
                smoke_scripted = [str(s) for s in DEFAULT_ANCHOR_SCRIPTED_OPPONENTS]
            else:
                raise ValueError(
                    "Bound canary eval_canary_smoke is missing a valid scripted_opponents list; "
                    "re-run eval canary or pass --assume-ms-per-tick."
                )
            if smoke_scripted != want_scripted:
                raise ValueError(
                    f"Bound canary eval_canary_smoke scripted_opponents={smoke_scripted!r} does "
                    f"not match packet scripted_opponents={want_scripted!r}; re-run eval canary "
                    "for this opponent list or pass --assume-ms-per-tick."
                )
        elif eff_eval_mode == "search-probe":
            want = _search_cost_signature(dict(layout["mode_options"]), int(layout["eff_envs"]))
            got = _search_cost_signature(
                dict(smoke.get("search_options") or {}), int(smoke.get("num_envs_per_pair", 0))
            )
            if want != got or "search_ms_per_tick" not in smoke:
                raise ValueError(
                    f"Bound canary search smoke options {got!r} do not match packet {want!r}; "
                    "re-run the eval canary with the same --eval-mode-options or pass "
                    "--assume-ms-per-tick."
                )
        smoke_worlds = int(smoke.get("timed_worlds", 0))
        batch_worlds = int(layout["batch_worlds"])
        if int(layout["remaining_pairs"]) > 0 and smoke_worlds < batch_worlds:
            raise ValueError(
                f"Bound canary eval_canary_smoke timed_worlds={smoke_worlds} is smaller than "
                f"packet batch_worlds={batch_worlds}; re-run eval canary at target world count "
                "or pass --assume-ms-per-tick."
            )
        return float(smoke["ms_per_tick"]), "canary_measured"
    if eff_eval_mode == "anchor" and opts.allow_missing_canary_receipt:
        anchor_ledger_spec = layout["anchor_ledger_spec"]
        assert anchor_ledger_spec is not None
        ms_per_tick = _estimate_anchor_ms_per_tick(
            ctx.gpu_norm,
            num_envs=int(layout["eff_envs"]),
            num_snakes=int(layout["n_snakes"]),
            learner_slots=int(layout["eff_learner_slots"]),
            cand_net_size=_largest_net_size(layout["candidate_net_sizes"]),
            ref_net_sizes=layout["reference_net_sizes"],
            scripted_opponents=anchor_ledger_spec["scripted_opponents"],
            opponent_seat_counts=anchor_ledger_spec.get("opponent_seat_counts"),
        )
        return ms_per_tick, "calibrated_gpu_model"
    raise ValueError(
        "--mode eval requires a bound canary receipt containing eval_canary_smoke.ms_per_tick "
        "(prepared with --mode canary and the target eval policies/world count), or explicit "
        "--assume-ms-per-tick <MS>."
    )


def _size_eval_mode(
    opts: PreparePacketOptions,
    ctx: _ValidatedPacketContext,
) -> _SizedModePlan:
    """Resolve and validate standalone policy evaluation packet (`round-robin`, `anchor`, etc.).

    Args:
        opts: Packet options.
        ctx: Validated packet context.

    Returns:
        The sized eval plan (timeouts, wall guard, job env, ``eval_plan`` summary).

    Raises:
        ValueError: Invalid layout or timing, or the estimate exceeds the session cap.
    """
    layout = _resolve_and_validate_eval_layout(opts, ctx)
    eff_eval_mode = str(layout["eff_eval_mode"])
    policy_specs: list[dict[str, Any]] = layout["policy_specs"]
    n_snakes = int(layout["n_snakes"])
    raw_total_bytes = int(layout["raw_total_bytes"])
    use_weights_only = bool(layout["use_weights_only"])
    eff_envs = int(layout["eff_envs"])
    eff_learner_slots = int(layout["eff_learner_slots"])
    eff_burnin = int(layout["eff_burnin"])
    eff_window = int(layout["eff_window"])
    total_pairs = int(layout["total_pairs"])
    remaining_pairs = int(layout["remaining_pairs"])
    eff_pairs_per_batch = int(layout["eff_pairs_per_batch"])
    num_batches = int(layout["num_batches"])
    batch_worlds = int(layout["batch_worlds"])
    memory_estimate: dict[str, Any] = layout["memory_estimate"]
    anchor_ledger_spec: dict[str, Any] | None = layout["anchor_ledger_spec"]

    est_staged_bytes = (
        sum(
            _est_compressed_policy_bytes(sp["net_size"], use_weights_only=use_weights_only)
            for sp in policy_specs
        )
        + 4096
    )
    prior_unit_sizes = [
        int(p.stat().st_size) for p in (*ctx.prior.eval_pair_paths, *ctx.prior.eval_candidate_paths)
    ]
    stage2_upload_est = _eval_upload_estimate(
        [est_staged_bytes, 4096, *prior_unit_sizes],
        transfer_cap_seconds=float(colab_transfer_policy.DEFAULT_TRANSFER_SECONDS),
    )

    base_ms_per_tick, timing_source = _resolve_eval_ms_per_tick(opts, ctx, layout)

    session_cap_min = float(opts.eval_session_minutes)
    if session_cap_min <= 0 or not math.isfinite(session_cap_min):
        raise ValueError(f"eval_session_minutes must be finite and > 0, got {session_cap_min}")

    anchor_capacity: dict[str, Any] | None = None
    if eff_eval_mode == "anchor":
        assert anchor_ledger_spec is not None
        measured_worlds = (
            int(ctx.canary_eval_smoke["timed_worlds"])
            if (
                timing_source == "canary_measured"
                and ctx.canary_eval_smoke is not None
                and int(ctx.canary_eval_smoke.get("timed_worlds", 0)) > 0
            )
            else eff_envs
        )
        anchor_capacity = _compute_anchor_capacity_summary(
            gpu_norm=ctx.gpu_norm,
            candidate_net_sizes=layout["candidate_net_sizes"],
            reference_net_sizes=layout["reference_net_sizes"],
            scripted_opponents=tuple(anchor_ledger_spec["scripted_opponents"]),
            opponent_seat_counts=anchor_ledger_spec.get("opponent_seat_counts"),
            eff_envs=eff_envs,
            eff_learner_slots=eff_learner_slots,
            eff_burnin=eff_burnin,
            eff_window=eff_window,
            n_snakes=n_snakes,
            use_weights_only=use_weights_only,
            session_cap_min=session_cap_min,
            measured_or_assumed_ms_per_tick=base_ms_per_tick,
            prior_unit_sizes=prior_unit_sizes,
            is_canary=False,
            temperatures_per_checkpoint=int(layout.get("temperatures_per_checkpoint", 1)),
            timing_source=timing_source,
            measured_envs=measured_worlds,
        )
        if measured_worlds != eff_envs:
            base_ms_per_tick = float(anchor_capacity["packet"]["ms_per_tick"])
        _print_anchor_capacity_stderr(anchor_capacity)

    ticks_per_match = int(eff_burnin + eff_window)
    ticks_per_batch = ticks_per_match
    steps_per_match = int(eff_envs) * n_snakes * ticks_per_match
    total_sim_ticks = int(num_batches * ticks_per_batch)
    safety_factor = float(EVAL_TIMING_SAFETY_FACTOR)
    effective_ms_per_tick = base_ms_per_tick * safety_factor
    raw_compute_sec = float(total_sim_ticks) * (base_ms_per_tick / 1000.0)
    search_cost_text: str | None = None
    if eff_eval_mode == "search-probe":
        smoke_search_ms = (
            float(ctx.canary_eval_smoke["search_ms_per_tick"])
            if timing_source == "canary_measured" and ctx.canary_eval_smoke is not None
            else None
        )
        search_ms, search_cost_text = _search_probe_compute_ms(
            layout, base_ms_per_tick, smoke_search_ms
        )
        raw_compute_sec = search_ms / 1000.0
    v2_info: dict[str, Any] | None = None
    if layout.get("intruder_v2_pending_legs") is not None:
        v2_info = _size_intruder_v2_session(
            layout,
            ctx,
            base_ms_per_tick=base_ms_per_tick,
            timing_source=timing_source,
            safety_factor=safety_factor,
            available_sec=session_cap_min * 60.0
            - EVAL_SESSION_OVERHEAD_SECONDS
            - float(stage2_upload_est["estimated_upload_seconds"]),
        )
        raw_compute_sec = float(v2_info["session_raw_compute_seconds"])
        num_batches = int(v2_info["units_this_session"])
        total_sim_ticks = int(v2_info["session_sim_ticks"])
        ticks_per_batch = int(v2_info["max_unit_ticks"])
    est_compute_sec = raw_compute_sec * safety_factor

    upload_allowance_sec = float(stage2_upload_est["estimated_upload_seconds"])
    setup_and_export_sec = EVAL_SESSION_OVERHEAD_SECONDS + upload_allowance_sec
    max_session_sec = session_cap_min * 60.0
    available_compute_sec = max_session_sec - setup_and_export_sec
    compute_text = (
        f"{num_batches} batch(es) * {ticks_per_batch} ticks/batch = {total_sim_ticks} sim ticks; "
        f"{total_sim_ticks} ticks * {base_ms_per_tick:.3f} ms/tick ({timing_source})"
        if search_cost_text is None
        else f"search-probe: {search_cost_text} ({timing_source})"
    )
    if v2_info is not None:
        compute_text = f"intruder v2: {v2_info['sizing_text']} ({timing_source})"
    sizing_arithmetic = (
        f"{compute_text} * "
        f"{safety_factor:.2f}x margin = {est_compute_sec:.2f} s ({est_compute_sec / 60.0:.2f} min) "
        f"compute + {setup_and_export_sec:.2f} s ({setup_and_export_sec / 60.0:.2f} min) "
        f"staging/teardown = {(est_compute_sec + setup_and_export_sec) / 60.0:.2f} min vs "
        f"{session_cap_min:.2f} min session cap"
    )
    if est_compute_sec > available_compute_sec:
        if eff_eval_mode == "anchor" and anchor_capacity is not None:
            pkt_cap = anchor_capacity["packet"]
            s_cap = anchor_capacity["all_small_at_defaults_with_current_references"]
            m_cap = anchor_capacity["all_medium_at_defaults_with_current_references"]
            raise ValueError(
                f"Refusing anchor eval packet ({total_pairs} candidates, "
                f"{remaining_pairs} pending, worlds={batch_worlds}, {sizing_arithmetic}): "
                f"estimated {ctx.gpu_norm} compute {est_compute_sec / 60.0:.1f} min + "
                f"staging/teardown {setup_and_export_sec / 60.0:.1f} min exceeds "
                f"{session_cap_min:.1f} min session cap; at most {pkt_cap['fit_session_cap']} "
                f"candidates fit {session_cap_min:.1f} min ({pkt_cap['fit_effective']} also "
                f"fitting the {colab_transfer_policy.DEFAULT_TRANSFER_SECONDS:.1f} s upload cap; "
                f"all-small at defaults fits {s_cap['fit_effective']}, "
                f"all-medium at defaults fits {m_cap['fit_effective']})."
            )
        raise ValueError(
            f"Refusing eval packet ({eff_eval_mode}, {len(policy_specs)} policies, "
            f"batch_worlds={batch_worlds}, {sizing_arithmetic}): estimated {ctx.gpu_norm} compute "
            f"{est_compute_sec / 60.0:.1f} min + staging/teardown "
            f"{setup_and_export_sec / 60.0:.1f} min "
            f"exceeds {session_cap_min:.1f} min session cap. Lower --num-envs / ticks, pass fewer "
            "policies, or raise --eval-session-minutes."
        )

    base_total_min = max(4.0, (est_compute_sec + setup_and_export_sec) / 60.0)
    est_minutes = round(base_total_min, 2)
    # supervisor.validate() enforces timeout_minutes >= 2 * est_minutes (Owner's 2x rule)
    timeout_minutes = round(max(15.0, 2.0 * est_minutes), 2)
    headroom_sec = min(360.0, max(120.0, setup_and_export_sec))
    wall_guard_sec = int(max(60.0, timeout_minutes * 60.0 - headroom_sec))

    eff_amp = _on_by_default(opts.amp)
    eff_cl = _on_by_default(opts.use_channels_last)
    eff_fast = _on_by_default(opts.fast_learner_ops)
    batched_pairs_flag = eff_eval_mode == "round-robin" and not bool(opts.eval_sequential_pairs)

    eff_eval_seed = int(layout["eff_eval_seed"])
    extra_env: dict[str, str] = {
        "V3_PPO_EVAL_MODE": eff_eval_mode,
        "V3_PPO_EVAL_NUM_ENVS": str(eff_envs),
        "V3_PPO_EVAL_BURNIN_TICKS": str(eff_burnin),
        "V3_PPO_EVAL_WINDOW_TICKS": str(eff_window),
        "V3_PPO_EVAL_MASS_BIN_TICKS": str(int(opts.eval_mass_bin_ticks)),
        "V3_PPO_EVAL_WORLD_AGE_BINS": str(int(opts.eval_world_age_bins)),
        "V3_PPO_EVAL_SEED": str(eff_eval_seed),
        "V3_PPO_AMP": "1" if eff_amp else "0",
        "V3_PPO_CHANNELS_LAST": "1" if eff_cl else "0",
        "V3_PPO_MAX_WALL_SECONDS": str(wall_guard_sec),
        **_eval_mode_env(
            opts,
            eff_eval_mode=eff_eval_mode,
            eff_learner_slots=eff_learner_slots,
            eff_pairs_per_batch=eff_pairs_per_batch,
            anchor_ledger_spec=anchor_ledger_spec,
            mode_options=(
                layout.get("mode_options")
                if v2_info is None
                else {**layout["mode_options"], "unit_limit": int(v2_info["units_this_session"])}
            ),
        ),
    }
    if opts.arena_radius is not None:
        extra_env["V3_PPO_EVAL_ARENA_RADIUS"] = repr(float(opts.arena_radius))
    if opts.num_snakes is not None:
        extra_env["V3_PPO_EVAL_NUM_SNAKES"] = str(int(opts.num_snakes))
    if opts.compile_model is True:
        extra_env["V3_PPO_COMPILE"] = "1"
    elif opts.compile_model is False:
        extra_env["V3_PPO_COMPILE"] = "0"
    if not eff_fast:
        extra_env["V3_PPO_FAST_LEARNER_OPS"] = "0"

    eval_plan = {
        "eval_mode": eff_eval_mode,
        "batched_pairs": batched_pairs_flag,
        "num_policies": len(policy_specs),
        "total_pairs": total_pairs,
        "reused_pairs": total_pairs - remaining_pairs,
        "remaining_pairs": remaining_pairs,
        "num_envs": eff_envs,
        "pairs_per_batch": eff_pairs_per_batch,
        "batch_worlds": batch_worlds,
        "num_batches": num_batches,
        "burnin_ticks": eff_burnin,
        "window_ticks": eff_window,
        "ticks_per_match": ticks_per_match,
        "ticks_per_batch": ticks_per_batch,
        "total_sim_ticks": total_sim_ticks,
        "agent_steps_per_match": steps_per_match,
        "total_agent_steps": remaining_pairs * steps_per_match,
        "timing_source": timing_source,
        "measured_or_assumed_ms_per_tick": round(base_ms_per_tick, 4),
        "timing_safety_factor": safety_factor,
        "effective_ms_per_tick": round(effective_ms_per_tick, 4),
        "raw_compute_seconds": round(raw_compute_sec, 2),
        "estimated_compute_seconds": round(est_compute_sec, 2),
        "estimated_compute_minutes": round(est_compute_sec / 60.0, 2),
        "estimated_staging_and_teardown_seconds": round(setup_and_export_sec, 2),
        "sizing_arithmetic": sizing_arithmetic,
        "raw_checkpoints_total_bytes": raw_total_bytes,
        "estimated_staged_inputs_bytes": est_staged_bytes,
        "weights_only_staged": use_weights_only,
        "session_cap_minutes": session_cap_min,
    }
    if anchor_ledger_spec is not None:
        eval_plan["num_candidate_policies"] = len(anchor_ledger_spec["candidate_bundle_indices"])
        eval_plan["num_candidates"] = total_pairs
        eval_plan["reused_candidates"] = total_pairs - remaining_pairs
        eval_plan["remaining_candidates"] = remaining_pairs
        eval_plan["num_reference_policies"] = len(anchor_ledger_spec["reference_bundle_indices"])
        eval_plan["scripted_opponents"] = list(anchor_ledger_spec["scripted_opponents"])
        eval_plan["learner_slots"] = eff_learner_slots
        if "anchor_pool" in anchor_ledger_spec:
            eval_plan["anchor_pool"] = str(anchor_ledger_spec["anchor_pool"])
        if "opponent_seat_counts" in anchor_ledger_spec:
            eval_plan["opponent_seat_counts"] = list(anchor_ledger_spec["opponent_seat_counts"])
        if "seed_bank" in anchor_ledger_spec:
            eval_plan["seed_bank"] = str(anchor_ledger_spec["seed_bank"])
        if "temperatures" in anchor_ledger_spec:
            eval_plan["temperatures"] = list(anchor_ledger_spec["temperatures"])
        if "reference_temperature" in anchor_ledger_spec:
            eval_plan["reference_temperature"] = float(anchor_ledger_spec["reference_temperature"])
        if "headline_metric" in anchor_ledger_spec:
            eval_plan["headline_metric"] = str(anchor_ledger_spec["headline_metric"])
        if anchor_ledger_spec.get("telemetry"):
            eval_plan["telemetry"] = True
    if layout.get("mode_options") is not None:
        eval_plan["mode_options"] = dict(layout["mode_options"])
    if anchor_capacity is not None:
        eval_plan["anchor_capacity"] = anchor_capacity
    if v2_info is not None:
        eval_plan["intruder_v2"] = v2_info
    if ctx.canary_eval_smoke is not None:
        eval_plan["canary_eval_smoke"] = dict(ctx.canary_eval_smoke)

    return _SizedModePlan(
        job_id=f"v3-ppo-eval-{ctx.gpu_slug}-{opts.attempt}",
        est_minutes=est_minutes,
        timeout_minutes=timeout_minutes,
        base_sec=est_minutes * 60.0,
        eff_sec=timeout_minutes * 60.0,
        max_wall_sec_int=wall_guard_sec,
        extra_env=extra_env,
        required_exports=list(EVAL_REQUIRED_EXPORTS),
        resume_fields=_resume_block("eval_unit"),
        canary_block=ctx.canary_block,
        memory_estimate=memory_estimate,
        eval_plan=eval_plan,
        eval_policy_specs=tuple(
            {
                **sp,
                "weights_only": use_weights_only,
                **({"trunk_bf16": True} if opts.eval_trunk_bf16 else {}),
            }
            for sp in policy_specs
        ),
        anchor_ledger_spec=anchor_ledger_spec,
        anchor_capacity=anchor_capacity,
    )
