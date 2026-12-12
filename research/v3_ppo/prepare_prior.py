"""Discovery of earlier-run evidence for ``research.v3_ppo.prepare``.

Covers verified prior continuation artifacts under ``--prior-output-dir`` (checkpoints, ruler
cells, round-robin eval pairs, anchor candidates) and the measured metrics read from a bound
``--canary-receipt``. Mac-side only; not shipped to Colab.
"""

from __future__ import annotations

import io
import json
import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from research.arena_ppo.runtime import sha256_file, verify_completed_artifact
from research.v3_ppo.config import (
    V3_PPO_NAMESPACE,
    WEIGHTS_ONLY_PRIOR_KIND,
    V3PPOConfig,
    validate_recorded_hardware_for_gpu,
    weights_only_prior_marker,
)
from research.v3_ppo.prepare_options import PRIOR_KINDS, PreparePacketOptions, _PriorSpec
from research.v3_ppo.resume import resolve_resume_checkpoint

# prior_kind values each mode accepts when ``--prior-output-dir`` is given.
_MODE_PRIOR_KINDS: dict[str, tuple[str, ...]] = {
    "train": ("auto", "checkpoint"),
    "ruler": ("auto", "ruler_cells"),
    "eval": ("auto", "eval_pairs", "eval_candidates"),
}


def _prior_search_roots(prior_dir: Path) -> list[Path]:
    """Return ``prior_dir`` followed by ``prior_dir/exports`` when that folder exists.

    Args:
        prior_dir: Prior run output directory.

    Returns:
        Directories to search, in priority order.
    """
    search_roots = [prior_dir]
    if (prior_dir / "exports").is_dir():
        search_roots.append(prior_dir / "exports")
    return search_roots


def _iter_completed(sub_dir: Path, pattern: str) -> Iterator[Path]:
    """Yield sorted ``pattern`` matches in ``sub_dir`` that have ``.complete`` and ``.sha256``.

    Args:
        sub_dir: Directory to glob.
        pattern: Glob pattern, e.g. ``"*.pt"``.

    Yields:
        Paths whose completion marker and hash sidecar both exist (not yet hash-verified).
    """
    for cand in sorted(sub_dir.glob(pattern)):
        if Path(f"{cand}.complete").is_file() and Path(f"{cand}.sha256").is_file():
            yield cand


def _check_foreign_checkpoints(ckpt_sub: Path) -> None:
    """Raise ``ValueError`` if completed checkpoints in ``ckpt_sub`` have a foreign namespace.

    Args:
        ckpt_sub: A ``checkpoints/`` directory of a prior run.

    Raises:
        ValueError: A completed index or ``.pt`` file carries a non-V3-PPO namespace.
    """
    for idx_cand in _iter_completed(ckpt_sub, "*.index.json"):
        verify_completed_artifact(idx_cand)
        obj = json.loads(idx_cand.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and obj.get("namespace") != V3_PPO_NAMESPACE:
            raise ValueError(f"Foreign checkpoint namespace at {idx_cand}")
    for pt_cand in _iter_completed(ckpt_sub, "*.pt"):
        verify_completed_artifact(pt_cand)
        obj = torch.load(pt_cand, map_location="cpu", weights_only=False)
        if isinstance(obj, dict) and obj.get("namespace") != V3_PPO_NAMESPACE:
            raise ValueError(f"Foreign checkpoint schema/namespace at {pt_cand}")


def _resolve_verified_prior_checkpoint(
    prior_dir: Path,
    *,
    light_resume_margin_minutes: float = 45.0,
) -> dict[str, Any] | None:
    """Locate newest verified V3 PPO checkpoint set (preferring LIGHT only past margin).

    Args:
        prior_dir: Prior run output directory (``checkpoints/`` or ``exports/checkpoints/``).
        light_resume_margin_minutes: Minutes a LIGHT checkpoint must be newer than the newest
            FULL set to be preferred.

    Returns:
        The ``resolve_resume_checkpoint`` record of the chosen checkpoint, or ``None``.
    """
    for root_cand in _prior_search_roots(prior_dir):
        ckpt_sub = root_cand / "checkpoints"
        if not ckpt_sub.is_dir():
            continue
        _check_foreign_checkpoints(ckpt_sub)
        resolved = resolve_resume_checkpoint(
            ckpt_sub,
            require_markers=True,
            light_resume_margin_minutes=light_resume_margin_minutes,
        )
        if resolved is not None:
            return resolved
    return None


def _find_verified_prior_units(
    prior_dir: Path,
    *,
    subdir: str,
    pattern: str,
    accept: Callable[[Path, Any], bool],
) -> list[Path]:
    """Return hash-verified JSON unit files from the first search root that has any.

    Args:
        prior_dir: Prior run output directory.
        subdir: Unit folder name under each search root (``cells``, ``pairs``, ...).
        pattern: Glob pattern for unit files inside ``subdir``.
        accept: Called with ``(path, parsed_json)``; returns whether to keep the unit and
            raises ``ValueError`` on a foreign namespace.

    Returns:
        Accepted unit paths (sorted), or ``[]`` when no search root has any.
    """
    for root_cand in _prior_search_roots(prior_dir):
        unit_sub = root_cand / subdir
        if not unit_sub.is_dir():
            continue
        found: list[Path] = []
        for unit_json in _iter_completed(unit_sub, pattern):
            verify_completed_artifact(unit_json)
            parsed = json.loads(unit_json.read_text(encoding="utf-8"))
            if accept(unit_json, parsed):
                found.append(unit_json)
        if found:
            return found
    return []


def _accept_ruler_cell(cell_json: Path, parsed: Any) -> bool:
    """Keep a non-error ruler cell; refuse a foreign namespace."""
    if isinstance(parsed, dict) and parsed.get("namespace") not in (None, V3_PPO_NAMESPACE):
        raise ValueError(f"Foreign ruler cell namespace at {cell_json}")
    if isinstance(parsed, dict) and "error" in parsed:
        return False
    return True


def _accept_eval_pair(pair_json: Path, parsed: Any) -> bool:
    """Keep an eval pair; refuse a foreign ``match.namespace``."""
    match_ns = parsed.get("match", {}).get("namespace") if isinstance(parsed, dict) else None
    if match_ns not in (None, V3_PPO_NAMESPACE):
        raise ValueError(f"Foreign eval pair namespace at {pair_json}")
    return True


def _accept_eval_candidate(cand_json: Path, parsed: Any) -> bool:
    """Keep an anchor candidate unit; refuse a foreign namespace."""
    cand_ns = parsed.get("namespace") if isinstance(parsed, dict) else None
    if cand_ns not in (None, V3_PPO_NAMESPACE):
        raise ValueError(f"Foreign anchor candidate namespace at {cand_json}")
    return True


def _find_verified_prior_cells(prior_dir: Path) -> list[Path]:
    """Locate verified ``cells/*.json`` ruler artifacts under ``prior_dir``."""
    return _find_verified_prior_units(
        prior_dir, subdir="cells", pattern="*.json", accept=_accept_ruler_cell
    )


def _find_verified_prior_eval_pairs(prior_dir: Path) -> list[Path]:
    """Locate verified ``pairs/pair_*.json`` artifacts under ``prior_dir``."""
    return _find_verified_prior_units(
        prior_dir, subdir="pairs", pattern="pair_*.json", accept=_accept_eval_pair
    )


def _find_verified_prior_eval_candidates(prior_dir: Path) -> list[Path]:
    """Locate verified ``candidates/cand_*.json`` anchor artifacts under ``prior_dir``."""
    return _find_verified_prior_units(
        prior_dir, subdir="candidates", pattern="cand_*.json", accept=_accept_eval_candidate
    )


# Unit-file prior kinds: finder, "nothing found" message prefix, and _PriorSpec field.
_PRIOR_UNIT_KINDS: dict[str, tuple[Callable[[Path], list[Path]], str, str]] = {
    "eval_candidates": (
        _find_verified_prior_eval_candidates,
        "No verified V3 PPO anchor candidates/cand_*.json found under",
        "eval_candidate_paths",
    ),
    "eval_pairs": (
        _find_verified_prior_eval_pairs,
        "No verified V3 PPO eval pairs/*.json found under",
        "eval_pair_paths",
    ),
    "ruler_cells": (
        _find_verified_prior_cells,
        "No verified V3 PPO ruler cells/*.json found under",
        "ruler_cell_paths",
    ),
}


def _detect_prior_kind(prior_output_dir: Path) -> str:
    """Infer the single artifact kind present under ``prior_output_dir``.

    Args:
        prior_output_dir: Prior run output directory.

    Returns:
        One of ``checkpoint``, ``ruler_cells``, ``eval_pairs``, ``eval_candidates``.

    Raises:
        FileNotFoundError: The directory is missing or holds no verified artifacts.
        ValueError: More than one artifact kind is present.
    """
    prior_dir = Path(prior_output_dir).resolve()
    if not prior_dir.is_dir():
        raise FileNotFoundError(f"prior_output_dir does not exist: {prior_dir}")
    has_ckpt = _resolve_verified_prior_checkpoint(prior_dir) is not None
    has_cells = bool(_find_verified_prior_cells(prior_dir))
    has_pairs = bool(_find_verified_prior_eval_pairs(prior_dir))
    has_cands = bool(_find_verified_prior_eval_candidates(prior_dir))
    if sum(bool(x) for x in (has_ckpt, has_cells, has_pairs, has_cands)) > 1:
        raise ValueError(
            f"Ambiguous prior_output_dir {prior_dir} contains multiple artifact kinds; "
            "pass explicit --prior-kind checkpoint, ruler_cells, eval_pairs, or eval_candidates."
        )
    if has_ckpt:
        return "checkpoint"
    if has_cells:
        return "ruler_cells"
    if has_pairs:
        return "eval_pairs"
    if has_cands:
        return "eval_candidates"
    raise FileNotFoundError(
        f"No verified V3 PPO checkpoints, ruler cells/*.json, eval pairs/*.json, or "
        f"candidates/*.json found under {prior_dir}"
    )


def _is_intruder_v2_request(opts: PreparePacketOptions) -> bool:
    """Whether the eval request is intruder with ``"version": 2`` mode options."""
    if opts.eval_mode != "intruder" or opts.eval_mode_options is None:
        return False
    from research.v3_ppo.intruder_eval import parse_intruder_options

    return parse_intruder_options(opts.eval_mode_options).get("version") == 2


def _effective_prior_kind(opts: PreparePacketOptions, prior_dir: Path) -> str:
    """Resolve ``--prior-kind auto`` to the kind implied by the mode (or by detection).

    Args:
        opts: Packet options.
        prior_dir: Resolved prior run output directory.

    Returns:
        A concrete prior kind.
    """
    if opts.prior_kind != "auto":
        return opts.prior_kind
    if opts.mode == "train":
        return "checkpoint"
    if opts.mode == "ruler":
        return "ruler_cells"
    if opts.mode == "eval":
        # Intruder v2 units are candidates/cand_*.json like anchor candidates; v1 keeps its path.
        wants_cands = opts.wants_anchor or _is_intruder_v2_request(opts)
        return "eval_candidates" if wants_cands else "eval_pairs"
    return _detect_prior_kind(prior_dir)


WEIGHTS_ONLY_PRIOR_NAME = "light_u0000000_weights_only.pt"
# LIGHT keys a weights-only warm start drops (fresh league, world-reset and scaler state).
_WEIGHTS_ONLY_DROPPED_KEYS = frozenset(
    {"league_state", "league_self_snapshots", "world_reset_state"}
)


def build_weights_only_prior(chosen: Mapping[str, Any]) -> tuple[bytes, dict[str, Any]]:
    """Derive a fresh-start LIGHT checkpoint holding only the prior's network weights.

    Keeps ``model_state_dict`` (float32, unchanged), ``config``, ``obs_layout``, ``learner_mask``
    and RNG state. The optimizer has no state (Adam moments and step counts start fresh; param
    groups are kept so the load path is unchanged), counters are 0, episode accumulators are 0,
    there is no grad-scaler, league or world-reset state, and ``recipe_change_history`` gains a
    ``prior`` marker ``{"kind": "weights_only", "sha256", "updates_completed"}`` at update 0.

    Args:
        chosen: ``resolve_resume_checkpoint`` record of a LIGHT prior.

    Returns:
        ``(payload_bytes, source)`` where ``source`` is the marker dict plus ``relpath``.

    Raises:
        ValueError: FULL prior, or a prior that already descends from a weights-only warm start.
    """
    if chosen.get("kind") != "light":
        raise ValueError(
            "--prior-weights-only needs a LIGHT prior checkpoint, but the newest verified prior "
            f"is {chosen.get('kind')!r} ({Path(chosen['path']).name})"
        )
    src = Path(chosen["path"])
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    src_cfg = V3PPOConfig.from_dict(ckpt["config"])
    if weights_only_prior_marker(src_cfg) is not None:
        raise ValueError(
            f"--prior-weights-only refused: {src.name} already descends from a weights-only warm "
            "start (resume chaining). Later sessions resume their own LIGHT checkpoints; drop "
            "--prior-weights-only"
        )
    marker = {
        "kind": WEIGHTS_ONLY_PRIOR_KIND,
        "sha256": str(chosen["sha256"]),
        "updates_completed": int(ckpt["counters"]["updates_completed"]),
    }
    new_cfg = replace(
        src_cfg,
        recipe_change_history=(
            *src_cfg.recipe_change_history,
            {"update": 0, "changed_fields": {}, "prior": marker},
        ),
    )
    opt_sd = ckpt["optimizer_state_dict"]
    payload: dict[str, Any] = {k: v for k, v in ckpt.items() if k not in _WEIGHTS_ONLY_DROPPED_KEYS}
    payload.update(
        restart_generation=0,
        config=new_cfg.to_dict(),
        optimizer_state_dict={
            "state": {},
            "param_groups": [dict(g) for g in opt_sd["param_groups"]],
        },
        grad_scaler_state_dict=None,
        counters={
            "updates_completed": 0,
            "world_steps_collected": 0,
            "agent_steps_collected": 0,
            "learner_steps_collected": 0,
            "episodes_completed": 0,
            "obs_builds_executed": 0,
            "last_rollout_mean_ep_return": 0.0,
        },
        episode_return_acc=torch.zeros_like(ckpt["episode_return_acc"]),
        last_eval_metrics=None,
        recipe_change_history=[dict(r) for r in new_cfg.recipe_change_history],
    )
    buf = io.BytesIO()
    torch.save(payload, buf)
    return buf.getvalue(), {**marker, "relpath": src.name}


def _resolve_prior_spec(opts: PreparePacketOptions) -> _PriorSpec:
    """Resolve and verify ``prior_output_dir`` artifacts before staging or sizing.

    Args:
        opts: Packet options.

    Returns:
        ``_PriorSpec(kind="none")`` without a prior dir, else the verified prior artifacts.

    Raises:
        ValueError: Unsupported or mode-incompatible ``prior_kind``.
        FileNotFoundError: Missing directory or no verified artifacts of the requested kind.
    """
    if opts.prior_weights_only:
        if opts.mode not in ("canary", "train"):
            raise ValueError(
                f"--prior-weights-only is only supported in --mode canary/train, got {opts.mode}"
            )
        if opts.prior_output_dir is None:
            raise ValueError("--prior-weights-only requires --prior-output-dir")
        if opts.mode == "train" and not opts.allow_recipe_change:
            raise ValueError("--prior-weights-only in --mode train requires --allow-recipe-change")
    if opts.prior_output_dir is None:
        return _PriorSpec(kind="none")

    if opts.prior_kind not in PRIOR_KINDS:
        raise ValueError(f"Unsupported prior_kind={opts.prior_kind!r}")
    allowed_kinds = _MODE_PRIOR_KINDS.get(opts.mode)
    if allowed_kinds is not None and opts.prior_kind not in allowed_kinds:
        allowed_txt = ", ".join(repr(k) for k in allowed_kinds)
        raise ValueError(f"mode={opts.mode!r} requires prior_kind in {{{allowed_txt}}}")

    prior_dir = Path(opts.prior_output_dir).resolve()
    if not prior_dir.is_dir():
        raise FileNotFoundError(f"prior_output_dir does not exist: {prior_dir}")

    eff_prior_kind = _effective_prior_kind(opts, prior_dir)
    if eff_prior_kind in _PRIOR_UNIT_KINDS:
        finder, missing_msg, spec_field = _PRIOR_UNIT_KINDS[eff_prior_kind]
        if opts.prior_weights_only:
            raise ValueError(
                "--prior-weights-only requires a checkpoint prior, "
                f"got prior kind {eff_prior_kind!r}"
            )
        found_units = finder(prior_dir)
        if not found_units:
            raise FileNotFoundError(f"{missing_msg} {prior_dir}")
        return _PriorSpec(
            kind=eff_prior_kind,
            prior_dir=prior_dir,
            **{spec_field: tuple(found_units)},
        )

    eff_stage_margin = (
        float(opts.light_resume_margin_minutes)
        if opts.light_resume_margin_minutes is not None
        else (
            float(opts.ppo_config.light_resume_margin_minutes)
            if opts.ppo_config is not None
            else 45.0
        )
    )
    chosen = _resolve_verified_prior_checkpoint(
        prior_dir,
        light_resume_margin_minutes=eff_stage_margin,
    )
    if chosen is None:
        raise FileNotFoundError(f"No verified V3 PPO checkpoint found under {prior_dir}")
    if opts.prior_weights_only:
        wo_bytes, wo_source = build_weights_only_prior(chosen)
        wo_payload = torch.load(io.BytesIO(wo_bytes), map_location="cpu", weights_only=False)
        chosen = {
            **chosen,
            "path": prior_dir / WEIGHTS_ONLY_PRIOR_NAME,
            "files": [prior_dir / WEIGHTS_ONLY_PRIOR_NAME],
            "sha256": None,
            "size_bytes": len(wo_bytes),
            "updates_completed": 0,
            "world_steps_collected": 0,
            "agent_steps_collected": 0,
            "restart_generation": 0,
            "config": wo_payload["config"],
        }
        return _PriorSpec(
            kind="checkpoint",
            prior_dir=prior_dir,
            chosen_checkpoint=chosen,
            staged_base_cfg=V3PPOConfig.from_dict(wo_payload["config"]),
            weights_only_bytes=wo_bytes,
            weights_only_source=wo_source,
        )
    staged_base_cfg = (
        V3PPOConfig.from_dict(chosen["config"]) if isinstance(chosen.get("config"), dict) else None
    )
    return _PriorSpec(
        kind="checkpoint",
        prior_dir=prior_dir,
        chosen_checkpoint=chosen,
        staged_base_cfg=staged_base_cfg,
    )


def _build_canary_receipt_binding(
    canary_receipt: Path | str,
    gpu_norm: str,
) -> dict[str, Any]:
    """Bind and hardware-verify a family canary ``receipt.json`` and sibling ``hardware.json``."""
    rcpt_path = Path(canary_receipt).resolve()
    if not rcpt_path.is_file():
        raise FileNotFoundError(f"Canary receipt not found: {rcpt_path}")
    rcpt_data = json.loads(rcpt_path.read_text(encoding="utf-8"))
    if not isinstance(rcpt_data, Mapping):
        raise ValueError(f"Canary receipt root must be a JSON object: {rcpt_path}")
    rcpt_hw = str((rcpt_data.get("canary_evidence") or {}).get("hardware") or "").strip()
    if not rcpt_hw or rcpt_hw.upper() != gpu_norm:
        raise ValueError(f"--gpu {gpu_norm!r} does not match canary receipt hardware {rcpt_hw!r}")
    hw_path = rcpt_path.parent / "hardware.json"
    if hw_path.is_file():
        hw_doc = json.loads(hw_path.read_text(encoding="utf-8"))
        if not isinstance(hw_doc, Mapping):
            raise ValueError(f"Canary hardware.json must be a JSON object: {hw_path}")
        validate_recorded_hardware_for_gpu(hw_doc, gpu_norm)
    return {
        "receipt": {
            "path": str(rcpt_path),
            "sha256": sha256_file(rcpt_path),
        }
    }


def _is_positive_finite_number(raw: Any) -> bool:
    """Return whether ``raw`` is a non-bool int/float that is finite and ``> 0``."""
    return (
        not isinstance(raw, bool)
        and isinstance(raw, (int, float))
        and math.isfinite(float(raw))
        and float(raw) > 0.0
    )


def _load_canary_receipt_checks(
    canary_receipt: Path | str,
) -> tuple[dict[str, Any], dict[str, Any] | None] | None:
    """Load a canary receipt and its hash-verified ``canary_checks.json`` export.

    ``canary_checks.json`` is read from ``exports/`` next to the receipt (or from the receipt's
    folder) and must match the sha256 the receipt lists for it, when it lists one.

    Args:
        canary_receipt: Path to the canary ``receipt.json``.

    Returns:
        ``(receipt, checks)`` where ``checks`` may be ``None``; ``None`` if the receipt is
        missing or not a JSON object.

    Raises:
        ValueError: ``canary_checks.json`` does not match the receipt's recorded hash.
    """
    rcpt_path = Path(canary_receipt).expanduser().resolve()
    if not rcpt_path.is_file():
        return None
    rcpt_obj = json.loads(rcpt_path.read_text(encoding="utf-8"))
    if not isinstance(rcpt_obj, dict):
        return None

    expected_export_shas: dict[str, str] = {}
    exports_list = rcpt_obj.get("exports")
    if isinstance(exports_list, list):
        for row in exports_list:
            if isinstance(row, dict) and isinstance(row.get("path"), str) and row.get("sha256"):
                expected_export_shas[row["path"]] = str(row["sha256"])

    checks_obj: dict[str, Any] | None = None
    for cand in (
        rcpt_path.parent / "exports" / "canary_checks.json",
        rcpt_path.parent / "canary_checks.json",
    ):
        if cand.is_file():
            exp_sha = expected_export_shas.get("canary_checks.json")
            if exp_sha is not None and sha256_file(cand) != exp_sha:
                raise ValueError(f"Canary export hash mismatch for {cand}: expected {exp_sha}")
            loaded = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                checks_obj = loaded
                break
    return rcpt_obj, checks_obj


def _extract_canary_eval_metrics(canary_receipt: Path | str) -> dict[str, Any] | None:
    """Read measured default-eval wall seconds and combined peak bytes from a canary receipt.

    Args:
        canary_receipt: Path to the canary ``receipt.json``.

    Returns:
        ``{"wall_seconds", ["peak_memory_bytes"], ["resident_train_envs"]}`` or ``None`` when
        no positive finite wall time was recorded.
    """
    loaded = _load_canary_receipt_checks(canary_receipt)
    if loaded is None:
        return None
    rcpt_obj, checks_obj = loaded

    bench = (
        checks_obj.get("default_eval_benchmark")
        if isinstance(checks_obj, dict)
        and isinstance(checks_obj.get("default_eval_benchmark"), dict)
        else {}
    )
    raw_wall = (
        checks_obj.get("default_eval_wall_seconds")
        if isinstance(checks_obj, dict) and checks_obj.get("default_eval_wall_seconds") is not None
        else (
            bench.get("wall_seconds")
            if bench.get("wall_seconds") is not None
            else rcpt_obj.get("default_eval_wall_seconds")
        )
    )
    if not _is_positive_finite_number(raw_wall):
        return None

    raw_peak = (
        checks_obj.get("default_eval_peak_memory_bytes")
        if isinstance(checks_obj, dict)
        and checks_obj.get("default_eval_peak_memory_bytes") is not None
        else (
            bench.get("peak_memory_bytes")
            if bench.get("peak_memory_bytes") is not None
            else rcpt_obj.get("default_eval_peak_memory_bytes")
        )
    )
    raw_res_envs = (
        checks_obj.get("default_eval_resident_train_envs")
        if isinstance(checks_obj, dict)
        and checks_obj.get("default_eval_resident_train_envs") is not None
        else bench.get("resident_train_envs")
    )
    out_metrics: dict[str, Any] = {"wall_seconds": float(raw_wall)}
    if not isinstance(raw_peak, bool) and isinstance(raw_peak, (int, float)) and int(raw_peak) > 0:
        out_metrics["peak_memory_bytes"] = int(raw_peak)
    if (
        not isinstance(raw_res_envs, bool)
        and isinstance(raw_res_envs, (int, float))
        and int(raw_res_envs) > 0
    ):
        out_metrics["resident_train_envs"] = int(raw_res_envs)
    return out_metrics


def _extract_canary_eval_smoke_metrics(canary_receipt: Path | str) -> dict[str, Any] | None:
    """Read hash-verified ``eval_canary_smoke`` timing/world metrics from a canary receipt.

    Args:
        canary_receipt: Path to the canary ``receipt.json``.

    Returns:
        A copy of ``canary_checks.json["eval_canary_smoke"]`` when it has a positive finite
        ``ms_per_tick``, else ``None``.
    """
    loaded = _load_canary_receipt_checks(canary_receipt)
    if loaded is None:
        return None
    _, checks_obj = loaded
    if not isinstance(checks_obj, dict):
        return None
    smoke = checks_obj.get("eval_canary_smoke")
    if not isinstance(smoke, dict):
        return None
    if not _is_positive_finite_number(smoke.get("ms_per_tick")):
        return None
    return dict(smoke)
