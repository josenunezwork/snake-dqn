"""Upload-time sizing for eval and eval-canary packets built by ``research.v3_ppo.prepare``.

All estimates go through ``research.v3_ppo.config.estimate_eval_upload_time`` with the Colab CLI
transport constants (chunk size, staging control/recovery times, first backoff) read from
``research.colab_cli`` at call time. Mac-side only; not shipped to Colab.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from research.colab_cli import canary as colab_canary
from research.colab_cli import policy as colab_policy
from research.colab_cli import transfer_policy as colab_transfer_policy
from research.colab_cli import transfers as colab_transfers
from research.v3_ppo.arena_eval import (
    V3_EVAL_POLICY_BUNDLE_SCHEMA,
    extract_eval_policy_bundle_record,
    pack_eval_policy_bundle_records,
)
from research.v3_ppo.config import (
    EVAL_UPLOAD_CHUNK_RATE_BYTES_PER_SEC,
    EVAL_UPLOAD_CONTROL_HANG_PROB,
    NetSize,
    estimate_eval_upload_time,
    get_net_preset,
)

EVAL_POLICY_BUNDLE_RELPATH = "policies_bundle.eval.pt"


def _eval_upload_estimate(
    file_sizes_bytes: Sequence[int],
    *,
    transfer_cap_seconds: float,
) -> dict[str, Any]:
    """Estimate Colab CLI upload time for ``file_sizes_bytes`` against a transfer cap.

    Args:
        file_sizes_bytes: Size of every staged file.
        transfer_cap_seconds: Transfer cap the upload must fit.

    Returns:
        The ``estimate_eval_upload_time`` record (``estimated_upload_seconds``,
        ``fits_transfer_cap``, file counts, ...).
    """
    return estimate_eval_upload_time(
        file_sizes_bytes,
        transfer_cap_seconds=float(transfer_cap_seconds),
        upload_chunk_bytes=int(colab_transfers.UPLOAD_CHUNK_BYTES),
        staging_control_seconds=float(colab_policy.STAGING_CONTROL_SECONDS),
        staging_recovery_seconds=float(colab_policy.STAGING_RECOVERY_SECONDS),
        backoff_first_seconds=float(colab_policy.BACKOFF_SECONDS[0]),
        control_hang_prob=float(EVAL_UPLOAD_CONTROL_HANG_PROB),
        chunk_rate_bytes_per_sec=float(EVAL_UPLOAD_CHUNK_RATE_BYTES_PER_SEC),
    )


def _eval_transfer_cap_seconds(*, is_canary: bool) -> float:
    """Return the canary upload cap for canary packets, else the default transfer cap."""
    return (
        float(colab_canary.MAX_UPLOAD_SECONDS)
        if is_canary
        else float(colab_transfer_policy.DEFAULT_TRANSFER_SECONDS)
    )


def _estimate_eval_packet_upload(
    file_sizes_bytes: Sequence[int],
    *,
    is_canary: bool,
) -> dict[str, Any]:
    """Estimate eval/canary upload time from staged file sizes & count via `colab_cli` caps.

    Args:
        file_sizes_bytes: Size of every staged file.
        is_canary: Use the canary upload cap instead of the default transfer cap.

    Returns:
        The upload estimate record (see ``_eval_upload_estimate``).
    """
    return _eval_upload_estimate(
        file_sizes_bytes,
        transfer_cap_seconds=_eval_transfer_cap_seconds(is_canary=is_canary),
    )


def _est_compressed_policy_bytes(net_size: NetSize, *, use_weights_only: bool) -> int:
    """Conservative compressed bundle byte estimate for one policy of ``net_size``.

    Args:
        net_size: Network preset name.
        use_weights_only: Policy-only staging (smaller) instead of full checkpoint records.

    Returns:
        ``ceil(params * 4 bytes * 0.85)`` (weights-only) or ``* 0.90`` (full).
    """
    return int(
        math.ceil(
            get_net_preset(net_size).exact_param_count * 4 * (0.85 if use_weights_only else 0.90)
        )
    )


def _compute_eval_bundle_fitting_policies(
    ledger: Mapping[str, Any],
    eval_policy_specs: Sequence[Mapping[str, Any]],
    eval_entries: Sequence[Mapping[str, Any]],
    *,
    other_file_sizes: Sequence[int],
    is_canary: bool,
) -> tuple[int, dict[str, Any], int, int]:
    """Find how many policies would fit the upload cap, for an over-cap refusal message.

    Args:
        ledger: The staged verified ledger.
        eval_policy_specs: Staged policy specs (``input_path``/``src_path``, ``weights_only``).
        eval_entries: The ledger's ``eval_policies`` entries.
        other_file_sizes: Sizes of staged files other than the bundle and the ledger.
        is_canary: Use the canary upload cap.

    Returns:
        ``(fit_prefix_k, fit_prefix_est, fit_worst_k, max_single_policy_bundle_bytes)``: the
        longest fitting prefix of the supplied policies and its estimate, the count that fits
        if every policy had the largest compressed size, and that largest single bundle size.
    """

    def _ledger_bytes_for_subset(
        chosen_entries: Sequence[Mapping[str, Any]],
        bundle_size_bytes: int,
    ) -> int:
        non_bundle_units = [
            u
            for u in ledger.get("verified_units", [])
            if str(u.get("unit_id", "")) != "policy_bundle"
            and not str(u.get("unit_id", "")).startswith("policy:")
        ]
        if not chosen_entries:
            sub_ledger: dict[str, Any] = {
                "schema": ledger["schema"],
                "namespace": ledger["namespace"],
                "unit_kind": ledger["unit_kind"],
                "skip_verified": True,
                "verified_units": non_bundle_units,
            }
        else:
            dummy_sha = "0" * 64
            sub_bundle = {
                "schema": V3_EVAL_POLICY_BUNDLE_SCHEMA,
                "relpath": EVAL_POLICY_BUNDLE_RELPATH,
                "sha256": dummy_sha,
                "size_bytes": int(bundle_size_bytes),
                "num_policies": len(chosen_entries),
                "weights_only": all(bool(e.get("weights_only", True)) for e in chosen_entries),
            }
            sub_ledger = {
                **ledger,
                "eval_policy_bundle": sub_bundle,
                "eval_policies": [
                    {**dict(e), "bundle_policy_index": idx, "sha256": dummy_sha}
                    for idx, e in enumerate(chosen_entries)
                ],
                "verified_units": [
                    {
                        "unit_id": "policy_bundle",
                        "relpath": EVAL_POLICY_BUNDLE_RELPATH,
                        "sha256": dummy_sha,
                        "size_bytes": int(bundle_size_bytes),
                    },
                    *non_bundle_units,
                ],
            }
        return len((json.dumps(sub_ledger, indent=2, sort_keys=True) + "\n").encode("utf-8"))

    def _estimate(sizes: Sequence[int]) -> dict[str, Any]:
        return _estimate_eval_packet_upload([*sizes, *other_file_sizes], is_canary=is_canary)

    zero_ledger_b = _ledger_bytes_for_subset((), 0)
    fit_prefix_k = 0
    fit_prefix_est = _estimate([zero_ledger_b])
    if not eval_policy_specs:
        return 0, fit_prefix_est, 0, 0

    record_cache: dict[tuple[str, bool, bool], Any] = {}
    records: list[Any] = []
    for sp in eval_policy_specs:
        in_p = str(Path(sp.get("input_path") or sp["src_path"]).resolve())
        wo = bool(sp["weights_only"])
        t16 = bool(sp.get("trunk_bf16", False))
        key = (in_p, wo, t16)
        if key not in record_cache:
            record_cache[key] = extract_eval_policy_bundle_record(
                Path(in_p), weights_only=wo, **({"trunk_bf16": True} if t16 else {})
            )
        records.append(record_cache[key])

    lo, hi = 1, len(records)
    while lo <= hi:
        mid = (lo + hi) // 2
        sub_bytes, _ = pack_eval_policy_bundle_records(records[:mid])
        sub_ledger_b = _ledger_bytes_for_subset(eval_entries[:mid], len(sub_bytes))
        est_mid = _estimate([len(sub_bytes), sub_ledger_b])
        if bool(est_mid["fits_transfer_cap"]):
            fit_prefix_k = mid
            fit_prefix_est = est_mid
            lo = mid + 1
        else:
            hi = mid - 1

    standalone_by_pol_sha: dict[str, tuple[int, int, int]] = {}
    for rec in records:
        if rec.policy_sha256 not in standalone_by_pol_sha:
            one_bytes, one_sum = pack_eval_policy_bundle_records([rec])
            standalone_by_pol_sha[rec.policy_sha256] = (
                int(one_sum["compressed_nbytes"]),
                int(one_sum["header_nbytes"]),
                len(one_bytes),
            )
    max_comp_b, max_hdr_b, max_single_bundle_b = max(
        standalone_by_pol_sha.values(), key=lambda item: item[0]
    )

    fit_worst_k = 0
    for k in range(1, len(records) + 1):
        worst_bundle_b = 16 + k * max_hdr_b + k * max_comp_b
        worst_ledger_b = _ledger_bytes_for_subset(eval_entries[:k], worst_bundle_b)
        est_w = _estimate([worst_bundle_b, worst_ledger_b])
        if bool(est_w["fits_transfer_cap"]):
            fit_worst_k = k
        else:
            break

    return fit_prefix_k, fit_prefix_est, fit_worst_k, max_single_bundle_b
