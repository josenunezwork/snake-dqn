"""Input staging (stage 4) and manifest writing (stage 5) for ``research.v3_ppo.prepare``.

Stage 4 copies prior continuation units and the eval policy bundle into ``packet/inputs`` as
create-only artifacts and writes the verified ledger. Stage 5 checks the staged upload against
the transfer caps, builds the technical envelope and ``dispatch-manifest.json``, runs the
Colab canary admission check, and returns the printed summary. Mac-side only; not shipped.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from research.arena_ppo.prepare import _write_json_create_only
from research.arena_ppo.runtime import sha256_file
from research.colab_cli import canary as colab_canary
from research.v3_ppo.arena_eval import (
    V3_EVAL_POLICY_BUNDLE_SCHEMA,
    pack_eval_policy_bundle_records,
    write_eval_policy_bundle,
)
from research.v3_ppo.config import (
    ASSUMED_STAGED_INPUT_UPLOAD_RATE_BYTES_PER_SEC,
    ASSUMED_STAGED_INPUT_UPLOAD_RATE_MBPS,
    CANARY_MAX_ESTIMATED_UPLOAD_SECONDS,
    GPU_FORECAST_RATES_UPH,
    MAX_SUPERVISOR_EXPORT_BYTES,
    V3_PPO_NAMESPACE,
)
from research.v3_ppo.exports import write_create_only_artifact
from research.v3_ppo.prepare_options import (
    FAMILY_SCRIPT,
    REQUIREMENTS_RELPATH,
    PreparePacketOptions,
    _CappedModePlan,
    _PriorSpec,
    _StagedInputs,
    _ValidatedPacketContext,
)
from research.v3_ppo.prepare_upload import (
    EVAL_POLICY_BUNDLE_RELPATH,
    _compute_eval_bundle_fitting_policies,
    _estimate_eval_packet_upload,
)

VERIFIED_LEDGER_NAME = "verified-ledger.json"


def _copy_create_only(src: Path, dst: Path) -> str:
    """Copy ``src`` to ``dst`` as a create-only artifact and return its sha256."""
    return write_create_only_artifact(dst, lambda tmp: shutil.copyfile(src, tmp))


def _stage_eval_policy_bundle(
    capped: _CappedModePlan,
    pkt_inputs_dir: Path,
    inputs_list: list[dict[str, str]],
    ledger: dict[str, Any],
) -> None:
    """Write the eval policy bundle and record it in ``inputs_list`` and ``ledger``.

    Args:
        capped: Capped plan holding ``eval_policy_specs`` and the anchor ledger spec.
        pkt_inputs_dir: ``packet/inputs`` directory.
        inputs_list: Manifest inputs (appended in place).
        ledger: Verified ledger (updated in place).
    """
    specs = capped.sized.eval_policy_specs
    dst_bundle = pkt_inputs_dir / EVAL_POLICY_BUNDLE_RELPATH
    src_ckpt_paths = [Path(sp.get("input_path") or sp["src_path"]) for sp in specs]
    bundle_weights_only = all(bool(sp["weights_only"]) for sp in specs)
    trunk_bf16 = any(bool(sp.get("trunk_bf16", False)) for sp in specs)
    bundle_summary = write_eval_policy_bundle(
        src_ckpt_paths,
        dst_bundle,
        weights_only=bundle_weights_only,
        **({"trunk_bf16": True} if trunk_bf16 else {}),
    )
    bundle_sha = str(bundle_summary["sha256"])
    bundle_size = int(bundle_summary["size_bytes"])
    inputs_list.append(
        {"path": str(dst_bundle), "dest": EVAL_POLICY_BUNDLE_RELPATH, "sha256": bundle_sha}
    )
    ledger["eval_policy_bundle"] = {
        "schema": V3_EVAL_POLICY_BUNDLE_SCHEMA,
        "relpath": EVAL_POLICY_BUNDLE_RELPATH,
        "sha256": bundle_sha,
        "size_bytes": bundle_size,
        "num_policies": len(specs),
        "weights_only": bundle_weights_only,
        **({"trunk_bf16": True} if trunk_bf16 else {}),
    }
    ledger["verified_units"].append(
        {
            "unit_id": "policy_bundle",
            "relpath": EVAL_POLICY_BUNDLE_RELPATH,
            "sha256": bundle_sha,
            "size_bytes": bundle_size,
        }
    )
    ledger["eval_policies"] = [
        {
            "index": int(sp["index"]),
            "label": str(sp["label"]),
            "relpath": EVAL_POLICY_BUNDLE_RELPATH,
            "bundle_policy_index": int(pol_meta["policy_index"]),
            "sha256": bundle_sha,
            "policy_sha256": str(pol_meta["policy_sha256"]),
            "source_checkpoint_path": str(sp["src_path"]),
            "source_checkpoint_sha256": str(sp["src_sha256"]),
            "raw_checkpoint_size_bytes": int(sp["raw_size_bytes"]),
            "weights_only": bool(sp["weights_only"]),
        }
        for sp, pol_meta in zip(specs, bundle_summary["policies"])
    ]
    if capped.sized.anchor_ledger_spec is not None:
        ledger["anchor_eval"] = dict(capped.sized.anchor_ledger_spec)


def _stage_historical_pool_bundle(
    hist_pool_spec: dict[str, Any],
    pkt_inputs_dir: Path,
    inputs_list: list[dict[str, str]],
    ledger: dict[str, Any],
) -> None:
    """Write ``historical_pool.bundle.pt`` and record it in ``inputs_list`` and ``ledger``."""
    pool_rel_dest = "historical_pool.bundle.pt"
    dst_pool_bundle = pkt_inputs_dir / pool_rel_dest
    pool_bytes = hist_pool_spec["bundle_bytes"]
    pool_summary = hist_pool_spec["bundle_summary"]
    pool_sha = write_create_only_artifact(dst_pool_bundle, pool_bytes)
    pool_size = int(pool_summary["size_bytes"])
    inputs_list.append({"path": str(dst_pool_bundle), "dest": pool_rel_dest, "sha256": pool_sha})
    ledger["historical_pool_bundle"] = {
        "schema": V3_EVAL_POLICY_BUNDLE_SCHEMA,
        "relpath": pool_rel_dest,
        "sha256": pool_sha,
        "size_bytes": pool_size,
        "num_policies": len(hist_pool_spec["records"]),
        "weights_only": True,
        **({"trunk_bf16": True} if hist_pool_spec.get("trunk_bf16") else {}),
    }
    ledger["verified_units"].append(
        {
            "unit_id": "historical_pool_bundle",
            "relpath": pool_rel_dest,
            "sha256": pool_sha,
            "size_bytes": pool_size,
        }
    )
    pool_entries: list[dict[str, Any]] = []
    for idx_p, (rec, lbl, pol_meta) in enumerate(
        zip(
            hist_pool_spec["records"],
            hist_pool_spec["labels"],
            pool_summary["policies"],
        )
    ):
        pool_entries.append(
            {
                "index": int(idx_p),
                "label": str(lbl),
                "relpath": pool_rel_dest,
                "bundle_policy_index": int(pol_meta["policy_index"]),
                "sha256": pool_sha,
                "policy_sha256": str(pol_meta["policy_sha256"]),
                "source_checkpoint_path": str(rec["src_path"]),
                "source_checkpoint_sha256": str(rec["src_sha256"]),
                "raw_checkpoint_size_bytes": int(rec["raw_size_bytes"]),
                "weights_only": True,
            }
        )
    ledger["historical_pool_policies"] = pool_entries


def _stage_prior_unit_files(
    unit_paths: Sequence[Path],
    *,
    subdir: str,
    unit_prefix: str,
    pkt_inputs_dir: Path,
    inputs_list: list[dict[str, str]],
    ledger: dict[str, Any],
) -> None:
    """Copy verified prior unit JSONs into ``inputs/<subdir>/`` and mark them verified.

    Args:
        unit_paths: Prior unit files (ruler cells, eval pairs, or anchor candidates).
        subdir: Destination folder under ``inputs``.
        unit_prefix: Ledger ``unit_id`` prefix (``cell``, ``pair``, ``cand``).
        pkt_inputs_dir: ``packet/inputs`` directory.
        inputs_list: Manifest inputs (appended in place).
        ledger: Verified ledger (updated in place).
    """
    for unit_json in unit_paths:
        rel_dest = f"{subdir}/{unit_json.name}"
        dst_file = pkt_inputs_dir / subdir / unit_json.name
        u_sha = _copy_create_only(unit_json, dst_file)
        inputs_list.append({"path": str(dst_file), "dest": rel_dest, "sha256": u_sha})
        ledger["verified_units"].append(
            {
                "unit_id": f"{unit_prefix}:{unit_json.stem}",
                "relpath": rel_dest,
                "sha256": u_sha,
                "size_bytes": int(dst_file.stat().st_size),
            }
        )


def _stage_prior_checkpoint(
    chosen: dict[str, Any],
    pkt_inputs_dir: Path,
    inputs_list: list[dict[str, str]],
    ledger: dict[str, Any],
) -> None:
    """Copy the chosen prior checkpoint (and FULL companions) and set ``resume_checkpoint``.

    Args:
        chosen: ``resolve_resume_checkpoint`` record (``path``, ``files``, ``kind``).
        pkt_inputs_dir: ``packet/inputs`` directory.
        inputs_list: Manifest inputs (appended in place).
        ledger: Verified ledger (updated in place).
    """
    primary_src = Path(chosen["path"])
    dst_primary = pkt_inputs_dir / primary_src.name
    primary_sha = _copy_create_only(primary_src, dst_primary)
    inputs_list.append({"path": str(dst_primary), "dest": primary_src.name, "sha256": primary_sha})

    companion_entries: list[dict[str, Any]] = []
    for comp_src in chosen.get("files", [])[1:]:
        c_src = Path(comp_src)
        dst_comp = pkt_inputs_dir / c_src.name
        c_sha = _copy_create_only(c_src, dst_comp)
        c_size = int(dst_comp.stat().st_size)
        inputs_list.append({"path": str(dst_comp), "dest": c_src.name, "sha256": c_sha})
        comp_rec = {"relpath": c_src.name, "sha256": c_sha, "size_bytes": c_size}
        companion_entries.append(comp_rec)
        ledger["verified_units"].append({"unit_id": f"staged:{c_src.stem}", **comp_rec})

    entry: dict[str, Any] = {
        "relpath": primary_src.name,
        "checkpoint_kind": str(chosen["kind"]),
        "sha256": primary_sha,
        "size_bytes": int(dst_primary.stat().st_size),
    }
    if companion_entries:
        entry["companion_files"] = companion_entries

    ledger["resume_checkpoint"] = entry
    ledger["verified_units"].append(
        {
            "unit_id": f"staged:{primary_src.stem}",
            "relpath": primary_src.name,
            "sha256": primary_sha,
            "size_bytes": int(dst_primary.stat().st_size),
        }
    )


def _stage_weights_only_prior(
    prior: _PriorSpec,
    pkt_inputs_dir: Path,
    inputs_list: list[dict[str, str]],
    ledger: dict[str, Any],
) -> None:
    """Write the ``--prior-weights-only`` LIGHT bytes and set ``resume_checkpoint``."""
    assert prior.weights_only_bytes is not None and prior.weights_only_source is not None
    rel = Path(prior.chosen_checkpoint["path"]).name  # type: ignore[index]
    dst = pkt_inputs_dir / rel
    sha = write_create_only_artifact(dst, prior.weights_only_bytes)
    size = int(dst.stat().st_size)
    inputs_list.append({"path": str(dst), "dest": rel, "sha256": sha})
    src = prior.weights_only_source
    ledger["resume_checkpoint"] = {
        "relpath": rel,
        "checkpoint_kind": "light",
        "sha256": sha,
        "size_bytes": size,
        "prior_weights_only": {
            "source_relpath": str(src["relpath"]),
            "source_sha256": str(src["sha256"]),
            "source_updates_completed": int(src["updates_completed"]),
        },
    }
    ledger["verified_units"].append(
        {"unit_id": f"staged:{Path(rel).stem}", "relpath": rel, "sha256": sha, "size_bytes": size}
    )


def _stage_inputs(
    ctx: _ValidatedPacketContext,
    capped: _CappedModePlan,
    pkt_dir: Path,
) -> _StagedInputs:
    """Stage 4: Stage prior continuation artifacts, write verified ledger, check input sizes.

    Args:
        ctx: Validated packet context (prior artifacts).
        capped: Capped plan (eval policy specs, resume fields, per-file export cap).
        pkt_dir: Fresh packet directory.

    Returns:
        Manifest inputs, the ledger, and the per-file export cap raised to fit inputs.

    Raises:
        ValueError: A staged input exceeds the supervisor's 2 GiB per-file limit.
    """
    pkt_inputs_dir = pkt_dir / "inputs"
    pkt_inputs_dir.mkdir(parents=True, exist_ok=True)
    unit_kind = (
        "eval_unit"
        if capped.sized.eval_policy_specs
        else (
            str(capped.sized.resume_fields["resume"]["unit_kind"])
            if "resume" in capped.sized.resume_fields
            else "checkpoint"
        )
    )
    ledger: dict[str, Any] = {
        "schema": "v3-ppo-verified-ledger/v1",
        "namespace": V3_PPO_NAMESPACE,
        "unit_kind": unit_kind,
        "skip_verified": True,
        "verified_units": [],
    }
    inputs_list: list[dict[str, str]] = []

    if capped.sized.eval_policy_specs:
        _stage_eval_policy_bundle(capped, pkt_inputs_dir, inputs_list, ledger)
    if ctx.historical_pool_spec is not None:
        _stage_historical_pool_bundle(ctx.historical_pool_spec, pkt_inputs_dir, inputs_list, ledger)

    prior_units: dict[str, tuple[Sequence[Path], str, str]] = {
        "eval_candidates": (ctx.prior.eval_candidate_paths, "candidates", "cand"),
        "eval_pairs": (ctx.prior.eval_pair_paths, "pairs", "pair"),
        "ruler_cells": (ctx.prior.ruler_cell_paths, "cells", "cell"),
    }
    if ctx.prior.kind in prior_units:
        unit_paths, subdir, unit_prefix = prior_units[ctx.prior.kind]
        _stage_prior_unit_files(
            unit_paths,
            subdir=subdir,
            unit_prefix=unit_prefix,
            pkt_inputs_dir=pkt_inputs_dir,
            inputs_list=inputs_list,
            ledger=ledger,
        )
    elif ctx.prior.kind == "checkpoint":
        assert ctx.prior.chosen_checkpoint is not None
        if ctx.prior.weights_only_bytes is not None:
            _stage_weights_only_prior(ctx.prior, pkt_inputs_dir, inputs_list, ledger)
        else:
            _stage_prior_checkpoint(
                ctx.prior.chosen_checkpoint, pkt_inputs_dir, inputs_list, ledger
            )

    ledger_path = pkt_inputs_dir / VERIFIED_LEDGER_NAME
    ledger_bytes = (json.dumps(ledger, indent=2, sort_keys=True) + "\n").encode("utf-8")
    ledger_sha = write_create_only_artifact(ledger_path, ledger_bytes)
    _write_json_create_only(pkt_dir / VERIFIED_LEDGER_NAME, ledger)
    inputs_list.append(
        {"path": str(ledger_path), "dest": VERIFIED_LEDGER_NAME, "sha256": ledger_sha}
    )

    max_export_bytes = int(capped.max_export_bytes)
    largest_input_bytes = max(
        (int(Path(inp["path"]).stat().st_size) for inp in inputs_list),
        default=0,
    )
    if largest_input_bytes > MAX_SUPERVISOR_EXPORT_BYTES:
        raise ValueError(
            f"Staged input file ({largest_input_bytes / 2**30:.2f} GiB) exceeds supervisor "
            f"2.00 GiB per-file limit."
        )
    if largest_input_bytes > max_export_bytes:
        max_export_bytes = min(
            MAX_SUPERVISOR_EXPORT_BYTES, int(math.ceil(largest_input_bytes * 1.10))
        )

    return _StagedInputs(
        inputs_list=inputs_list,
        ledger=ledger,
        max_export_bytes=max_export_bytes,
    )


def _refuse_eval_upload_over_cap(
    opts: PreparePacketOptions,
    capped: _CappedModePlan,
    staged: _StagedInputs,
    eval_upload_est: dict[str, Any],
    *,
    staged_upload_bytes: int,
    staged_upload_file_count: int,
) -> None:
    """Raise the over-cap refusal naming how many policies would have fit.

    Args:
        opts: Packet options.
        capped: Capped plan (eval policy specs).
        staged: Staged inputs and ledger.
        eval_upload_est: Upload estimate that failed the transfer cap.
        staged_upload_bytes: Total staged bytes.
        staged_upload_file_count: Number of staged files.

    Raises:
        ValueError: Always.
    """
    est_upload_seconds = float(eval_upload_est["estimated_upload_seconds"])
    eval_entries = list(staged.ledger.get("eval_policies", []))
    other_sizes = [
        int(Path(inp["path"]).stat().st_size)
        for inp in staged.inputs_list
        if inp.get("dest") not in {EVAL_POLICY_BUNDLE_RELPATH, VERIFIED_LEDGER_NAME}
    ]
    fit_prefix_k, fit_prefix_est, fit_worst_k, max_pol_b = _compute_eval_bundle_fitting_policies(
        staged.ledger,
        capped.sized.eval_policy_specs,
        eval_entries,
        other_file_sizes=other_sizes,
        is_canary=(opts.mode == "canary"),
    )
    cap_sec = float(eval_upload_est["transfer_cap_seconds"])
    fit_b = int(fit_prefix_est["total_bytes"])
    fit_f = int(fit_prefix_est["file_count"])
    fit_s = float(fit_prefix_est["estimated_upload_seconds"])
    if eval_entries:
        if fit_prefix_k == fit_worst_k:
            fit_clause = (
                f"at most {fit_prefix_k} of the {len(eval_entries)} policies would fit "
                f"({fit_b:,} bytes across {fit_f} files, {fit_s:.2f} s <= {cap_sec:.1f} s)"
            )
        else:
            fit_clause = (
                f"at most {fit_prefix_k} of the {len(eval_entries)} supplied policies in "
                f"order would fit ({fit_b:,} bytes across {fit_f} files, "
                f"{fit_s:.2f} s <= {cap_sec:.1f} s; {fit_worst_k} policies at the largest "
                f"policy compressed size of {max_pol_b:,} bytes)"
            )
    else:
        fit_clause = "0 policies would fit"
    pkt_label = "canary" if opts.mode == "canary" else "eval"
    raise ValueError(
        f"Refusing {pkt_label} packet: staged upload is {staged_upload_bytes:,} bytes "
        f"({staged_upload_bytes / 1_000_000.0:.2f} MB across {staged_upload_file_count} "
        f"files: {eval_upload_est['small_file_count']} <=2MiB + "
        f"{eval_upload_est['chunked_file_count']} >2MiB, "
        f"{eval_upload_est['staging_control_calls']} staging control calls), "
        f"estimated at {est_upload_seconds:.2f} s "
        f"(clean {eval_upload_est['clean_transfer_seconds']:.2f} s at "
        f"{eval_upload_est['chunk_rate_mbps']:.2f} MB/s + "
        f"hang allowance {eval_upload_est['hang_allowance_seconds']:.2f} s at "
        f"p_hang={eval_upload_est['control_hang_prob']:.3f}), "
        f"exceeding the {cap_sec:.1f} s Colab CLI transfer cap; "
        f"{fit_clause}."
    )


def _eval_upload_summary(
    staged: _StagedInputs,
    eval_upload_est: dict[str, Any],
    *,
    staged_upload_bytes: int,
    staged_upload_file_count: int,
    est_upload_seconds: float,
) -> dict[str, Any]:
    """Return the staged-upload fields reported in ``eval_plan`` / ``eval_canary_upload``."""
    bundle_info = staged.ledger.get("eval_policy_bundle") or {}
    return {
        "staged_inputs_total_bytes": staged_upload_bytes,
        "staged_inputs_file_count": staged_upload_file_count,
        "staged_policies_bytes": int(bundle_info.get("size_bytes", 0)),
        "small_file_count": int(eval_upload_est["small_file_count"]),
        "chunked_file_count": int(eval_upload_est["chunked_file_count"]),
        "staging_control_calls": int(eval_upload_est["staging_control_calls"]),
        "clean_transfer_seconds": round(float(eval_upload_est["clean_transfer_seconds"]), 2),
        "hang_allowance_seconds": round(float(eval_upload_est["hang_allowance_seconds"]), 2),
        "estimated_upload_seconds": round(est_upload_seconds, 2),
        "transfer_cap_seconds": float(eval_upload_est["transfer_cap_seconds"]),
        "chunk_rate_mbps": float(eval_upload_est["chunk_rate_mbps"]),
        "control_hang_prob": float(eval_upload_est["control_hang_prob"]),
    }


def _stage_write_manifest(
    opts: PreparePacketOptions,
    ctx: _ValidatedPacketContext,
    capped: _CappedModePlan,
    staged: _StagedInputs,
    pkt_dir: Path,
    *,
    root: Path,
) -> dict[str, Any]:
    """Stage 5: Build technical envelope, validate canary rules, write manifest, and summarize.

    Args:
        opts: Packet options.
        ctx: Validated packet context.
        capped: Capped plan.
        staged: Staged inputs.
        pkt_dir: Packet directory.
        root: Repository root passed to the Colab canary admission check.

    Returns:
        The packet summary printed by ``main``.

    Raises:
        ValueError: The staged upload exceeds the canary or transfer upload cap.
        research.colab_cli.canary.CanaryError: The canary admission check refuses.
    """
    sized = capped.sized
    staged_file_sizes = [int(Path(inp["path"]).stat().st_size) for inp in staged.inputs_list]
    staged_upload_file_count = len(staged_file_sizes)
    staged_upload_bytes = int(sum(staged_file_sizes))
    is_eval_upload_packet = bool(
        opts.mode == "eval" or (opts.mode == "canary" and sized.eval_policy_specs)
    )
    eval_upload_est: dict[str, Any] | None = None

    if is_eval_upload_packet:
        eval_upload_est = _estimate_eval_packet_upload(
            staged_file_sizes,
            is_canary=(opts.mode == "canary"),
        )
        est_upload_seconds = float(eval_upload_est["estimated_upload_seconds"])
        print(
            f"V3_PPO_STAGED_UPLOAD bytes={staged_upload_bytes} "
            f"mb={staged_upload_bytes / 1_000_000.0:.2f} "
            f"files={staged_upload_file_count} "
            f"small_files={eval_upload_est['small_file_count']} "
            f"chunked_files={eval_upload_est['chunked_file_count']} "
            f"control_calls={eval_upload_est['staging_control_calls']} "
            f"clean_seconds={eval_upload_est['clean_transfer_seconds']:.2f} "
            f"hang_allowance_seconds={eval_upload_est['hang_allowance_seconds']:.2f} "
            f"est_upload_seconds={est_upload_seconds:.2f} "
            f"cap_seconds={eval_upload_est['transfer_cap_seconds']:.1f} "
            f"chunk_rate_mbps={eval_upload_est['chunk_rate_mbps']:.2f}",
            file=sys.stderr,
            flush=True,
        )
        if not bool(eval_upload_est["fits_transfer_cap"]):
            _refuse_eval_upload_over_cap(
                opts,
                capped,
                staged,
                eval_upload_est,
                staged_upload_bytes=staged_upload_bytes,
                staged_upload_file_count=staged_upload_file_count,
            )
    else:
        est_upload_seconds = float(staged_upload_bytes) / float(
            ASSUMED_STAGED_INPUT_UPLOAD_RATE_BYTES_PER_SEC
        )
        print(
            f"V3_PPO_STAGED_UPLOAD bytes={staged_upload_bytes} "
            f"mb={staged_upload_bytes / 1_000_000.0:.2f} "
            f"files={staged_upload_file_count} "
            f"est_upload_seconds={est_upload_seconds:.2f} "
            f"assumed_rate_mbps={ASSUMED_STAGED_INPUT_UPLOAD_RATE_MBPS:.1f}",
            file=sys.stderr,
            flush=True,
        )
        if ctx.historical_pool_spec is not None:
            pool_upload_est = _estimate_eval_packet_upload(
                staged_file_sizes,
                is_canary=(opts.mode == "canary"),
            )
            if not bool(pool_upload_est["fits_transfer_cap"]):
                pool_records = ctx.historical_pool_spec["bundle_records"]
                other_sizes = [
                    int(Path(inp["path"]).stat().st_size)
                    for inp in staged.inputs_list
                    if inp.get("dest") != "historical_pool.bundle.pt"
                ]
                fit_k = 0
                for k_try in range(1, len(pool_records) + 1):
                    sub_b, _ = pack_eval_policy_bundle_records(pool_records[:k_try])
                    est_try = _estimate_eval_packet_upload(
                        [len(sub_b), *other_sizes],
                        is_canary=(opts.mode == "canary"),
                    )
                    if bool(est_try["fits_transfer_cap"]):
                        fit_k = k_try
                    else:
                        break
                cap_sec = float(pool_upload_est["transfer_cap_seconds"])
                raise ValueError(
                    f"Refusing {opts.mode} packet: historical_pool staged upload is "
                    f"{staged_upload_bytes:,} bytes ({staged_upload_bytes / 1_000_000.0:.2f} MB "
                    f"across {staged_upload_file_count} files, "
                    f"{pool_upload_est['staging_control_calls']} staging control calls), "
                    f"estimated at {pool_upload_est['estimated_upload_seconds']:.2f} s, "
                    f"exceeding the {cap_sec:.1f} s Colab CLI transfer cap; "
                    f"at most {fit_k} of the {len(pool_records)} historical pool checkpoints "
                    "would fit."
                )
        if opts.mode == "canary" and est_upload_seconds > CANARY_MAX_ESTIMATED_UPLOAD_SECONDS:
            raise ValueError(
                f"Refusing canary packet: staged upload is {staged_upload_bytes:,} bytes "
                f"({staged_upload_bytes / 1_000_000.0:.2f} MB across "
                f"{staged_upload_file_count} files), "
                f"estimated at {est_upload_seconds:.2f} s at "
                "ASSUMED_STAGED_INPUT_UPLOAD_RATE_MBPS="
                f"{ASSUMED_STAGED_INPUT_UPLOAD_RATE_MBPS:.1f} MB/s, "
                f"exceeding the {CANARY_MAX_ESTIMATED_UPLOAD_SECONDS:.1f} s canary upload cap "
                "(leaving margin under the 150 s transport canary cap for one hung call)."
            )
    rate_uph = GPU_FORECAST_RATES_UPH[ctx.gpu_norm]
    unit_cap = math.ceil(((sized.timeout_minutes * rate_uph) / 60.0 - 1e-12) * 10000.0) / 10000.0
    tech_envelope: dict[str, Any] = {
        "base_seconds": sized.base_sec,
        "effective_seconds": sized.eff_sec,
        "forecast_unit_cap": unit_cap,
        "mode": opts.mode,
        "gpu": ctx.gpu_norm,
    }
    if capped.checkpoint_export_caps is not None:
        tech_envelope["session_total_export_cap_bytes"] = int(
            capped.checkpoint_export_caps["session_total_export_cap_bytes"]
        )
        tech_envelope["worst_case_session_export_bytes"] = int(
            capped.checkpoint_export_caps["worst_case_session_export_bytes"]
        )
    if ctx.canary_eval_metrics is not None:
        tech_envelope["canary_eval_wall_seconds"] = float(ctx.canary_eval_metrics["wall_seconds"])
        if "peak_memory_bytes" in ctx.canary_eval_metrics:
            tech_envelope["canary_eval_peak_memory_bytes"] = int(
                ctx.canary_eval_metrics["peak_memory_bytes"]
            )
    if sized.wall_headroom is not None:
        tech_envelope["wall_headroom"] = sized.wall_headroom

    manifest: dict[str, Any] = {
        "job_id": sized.job_id[:64],
        "commit": ctx.resolved_commit,
        "script": FAMILY_SCRIPT,
        "device": "cuda",
        "source_paths": ctx.source_paths,
        "requirements": {
            "gpu": ctx.gpu_norm,
            "allowed_gpus": [ctx.gpu_norm],
            "min_vcpu": 2,
            "est_minutes": sized.est_minutes,
        },
        "timeout_minutes": sized.timeout_minutes,
        "output_dir": str(ctx.out_path),
        "max_export_bytes": int(staged.max_export_bytes),
        "inputs": staged.inputs_list,
        "env": {
            "COLAB_CLI_REQUIREMENTS": REQUIREMENTS_RELPATH,
            "V3_PPO_SOURCE_COMMIT": ctx.resolved_commit,
            "V3_PPO_MODE": opts.mode,
            "SNAKE_DQN_DEVICE": "cuda",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "MAX_JOBS": "4",
            **({"V3_PPO_TARGET_GPU": "G4"} if ctx.gpu_norm == "G4" else {}),
            **capped.extra_env,
        },
        "required_exports": sized.required_exports,
        "budget": {
            "rate_units_per_hour": rate_uph,
            "unit_cap": unit_cap,
            "reserve_units": 0,
            "other_assignments": {},
        },
        **sized.resume_fields,
        "requirements_file": REQUIREMENTS_RELPATH,
        "technical_envelope": tech_envelope,
    }
    if opts.allow_unmerged_commit:
        manifest["unmerged_dev_packet"] = True
    if sized.canary_block is not None:
        manifest["canary"] = sized.canary_block

    if opts.mode == "canary" or opts.canary_receipt is not None:
        if opts.retained_canary_handoff:
            from research.colab_cli.supervisor import check_retained_handoff_canary

            check_retained_handoff_canary(manifest, root)
        else:
            colab_canary.check(manifest, root)

    manifest_path = pkt_dir / "dispatch-manifest.json"
    _write_json_create_only(manifest_path, manifest)

    summary: dict[str, Any] = {
        "packet_dir": str(pkt_dir),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "mode": opts.mode,
        "job_id": manifest["job_id"],
        "commit": ctx.resolved_commit,
        "gpu": ctx.gpu_norm,
        "timeout_minutes": sized.timeout_minutes,
        "est_minutes": sized.est_minutes,
        "max_wall_seconds": int(capped.extra_env["V3_PPO_MAX_WALL_SECONDS"]),
        "max_export_bytes": int(staged.max_export_bytes),
        "unit_cap": unit_cap,
    }
    if sized.memory_estimate is not None:
        summary["memory_estimate"] = sized.memory_estimate
    if capped.checkpoint_export_caps is not None:
        summary["checkpoint_export_caps"] = capped.checkpoint_export_caps
    if sized.wall_headroom is not None:
        summary["wall_headroom"] = sized.wall_headroom
    if sized.wall_headroom_by_mode is not None:
        summary["wall_headroom_by_mode"] = sized.wall_headroom_by_mode
    if sized.training_plan is not None:
        summary["training_plan"] = sized.training_plan
    if ctx.canary_eval_metrics is not None:
        summary["canary_eval_metrics"] = ctx.canary_eval_metrics
    if sized.recipe_overrides:
        summary["recipe_overrides"] = dict(sized.recipe_overrides)
    if sized.minibatch_remainder is not None:
        summary["minibatch_remainder"] = dict(sized.minibatch_remainder)
    if opts.allow_recipe_change:
        summary["allow_recipe_change"] = True
        summary["recipe_change"] = sized.recipe_change
    elif sized.recipe_change is not None:
        summary["recipe_change"] = sized.recipe_change
    if sized.eval_plan is not None:
        assert eval_upload_est is not None
        summary["eval_plan"] = {
            **sized.eval_plan,
            **_eval_upload_summary(
                staged,
                eval_upload_est,
                staged_upload_bytes=staged_upload_bytes,
                staged_upload_file_count=staged_upload_file_count,
                est_upload_seconds=est_upload_seconds,
            ),
        }
    elif opts.mode == "canary" and sized.eval_policy_specs:
        assert eval_upload_est is not None
        summary["eval_canary_upload"] = _eval_upload_summary(
            staged,
            eval_upload_est,
            staged_upload_bytes=staged_upload_bytes,
            staged_upload_file_count=staged_upload_file_count,
            est_upload_seconds=est_upload_seconds,
        )
        if sized.anchor_capacity is not None:
            summary["eval_canary_upload"]["anchor_capacity"] = sized.anchor_capacity
    if sized.anchor_capacity is not None:
        summary["anchor_capacity"] = sized.anchor_capacity
    if ctx.historical_pool_spec is not None:
        pool_up = _estimate_eval_packet_upload(
            staged_file_sizes,
            is_canary=(opts.mode == "canary"),
        )
        summary["historical_pool_upload"] = {
            "num_policies": len(ctx.historical_pool_spec["records"]),
            "labels": list(ctx.historical_pool_spec["labels"]),
            "raw_checkpoints_total_bytes": int(ctx.historical_pool_spec["raw_total_bytes"]),
            "bundle_size_bytes": int(ctx.historical_pool_spec["bundle_summary"]["size_bytes"]),
            "staged_inputs_total_bytes": staged_upload_bytes,
            "staged_inputs_file_count": staged_upload_file_count,
            "estimated_upload_seconds": round(float(pool_up["estimated_upload_seconds"]), 2),
            "transfer_cap_seconds": float(pool_up["transfer_cap_seconds"]),
        }
    return summary
