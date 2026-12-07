"""Offline combiner for multi-session Game V3.1 fixed-opponent (``anchor``) evaluations.

Merges ``eval_result.json`` exports from multiple ``anchor`` evaluation sessions that were run with
identical world seeds, world counts, horizons, seat counts, frozen reference checkpoints, and
scripted opponents (refusing any mismatch), then writes a unified ``eval_result.json`` and
``summary.md`` with global standings and paired world-bootstrap 95% CIs across all entries.

Usage::

    python -m research.v3_ppo.anchor_combine OUT_DIR RESULT_DIR [RESULT_DIR ...]
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from research.arena_ppo.runtime import sha256_file, verify_completed_artifact
from research.v3_ppo.anchor_eval import (
    DEFAULT_ANCHOR_HEADLINE_METRIC,
    V3_ANCHOR_EVAL_SCHEMA,
    _compute_pairwise_anchor_comparisons,
    format_anchor_markdown,
    format_anchor_temperature,
    normalize_anchor_headline_metric,
    normalize_anchor_seed_bank,
    validate_anchor_temperature,
)
from research.v3_ppo.arena_eval import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_EVAL_SEED,
    resolve_code_commit,
)
from research.v3_ppo.config import V3_PPO_NAMESPACE
from research.v3_ppo.exports import (
    artifact_or_sidecar_exists,
    write_create_only_artifact,
    write_create_only_json,
)

_TEMP_SUFFIX_RE = re.compile(r"^(?P<base>.+)@T=[^@]+$")


def resolve_anchor_result_json(source: Path | str) -> Path:
    """Locate and hash-verify ``eval_result.json`` inside a session/output/exports directory."""
    resolved = Path(source).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Anchor result path does not exist: {resolved}")

    if resolved.is_file():
        json_path = resolved
    else:
        candidates = (
            resolved / "eval_result.json",
            resolved / "exports" / "eval_result.json",
            resolved / "output" / "exports" / "eval_result.json",
            resolved / "output" / "eval_result.json",
        )
        found = next((p for p in candidates if p.is_file()), None)
        if found is None:
            raise FileNotFoundError(
                f"Could not find eval_result.json under {resolved} "
                "(checked root, exports/, output/exports/, and output/)."
            )
        json_path = found

    if Path(f"{json_path}.sha256").is_file() and Path(f"{json_path}.complete").is_file():
        verify_completed_artifact(json_path)
    return json_path


def _extract_session_signature(payload: Mapping[str, Any], *, src_label: str) -> dict[str, Any]:
    """Validate an anchor session payload and return its canonical environment signature."""
    if payload.get("schema") != V3_ANCHOR_EVAL_SCHEMA:
        raise ValueError(
            f"{src_label}: expected schema {V3_ANCHOR_EVAL_SCHEMA!r}, "
            f"got {payload.get('schema')!r}"
        )
    if payload.get("namespace") not in (None, V3_PPO_NAMESPACE):
        raise ValueError(
            f"{src_label}: foreign namespace {payload.get('namespace')!r} != {V3_PPO_NAMESPACE!r}"
        )
    if payload.get("mode") != "anchor":
        raise ValueError(f"{src_label}: expected mode 'anchor', got {payload.get('mode')!r}")

    cfg = payload.get("eval_config")
    if not isinstance(cfg, Mapping):
        raise ValueError(f"{src_label}: missing 'eval_config' mapping")
    ref_pool = payload.get("reference_pool")
    if not isinstance(ref_pool, Mapping):
        raise ValueError(f"{src_label}: missing 'reference_pool' mapping")

    refs_raw = ref_pool.get("references", [])
    if not isinstance(refs_raw, Sequence) or isinstance(refs_raw, (str, bytes)):
        raise ValueError(f"{src_label}: reference_pool.references must be a list")
    ref_shas = [str(r["checkpoint_sha256"]) for r in refs_raw]
    if "num_references" in cfg and int(cfg["num_references"]) != len(ref_shas):
        raise ValueError(
            f"{src_label}: eval_config.num_references={cfg['num_references']} != "
            f"len(reference_pool.references)={len(ref_shas)}"
        )

    scripted_raw = ref_pool.get("scripted_opponents", cfg.get("scripted_opponents", []))
    if not isinstance(scripted_raw, Sequence) or isinstance(scripted_raw, (str, bytes)):
        raise ValueError(f"{src_label}: scripted_opponents must be a list")
    scripted_list = [str(s) for s in scripted_raw]

    is_greedy = bool(payload.get("greedy", False))
    eff_ref_temp = (
        0.0
        if is_greedy
        else validate_anchor_temperature(
            payload.get("reference_temperature", cfg.get("reference_temperature", 1.0)),
            field_name="reference_temperature",
        )
    )

    cands_raw = payload.get("candidates")
    if not isinstance(cands_raw, Sequence) or isinstance(cands_raw, (str, bytes)) or not cands_raw:
        raise ValueError(f"{src_label}: anchor result contains zero completed candidates")

    opps_raw = ref_pool.get("opponents", [])
    seats_by_opp = (
        [round(float(o["seats_per_world"]), 4) for o in opps_raw if "seats_per_world" in o]
        if isinstance(opps_raw, Sequence) and not isinstance(opps_raw, (str, bytes))
        else []
    )
    raw_seat_counts = cfg.get("opponent_seat_counts", ref_pool.get("opponent_seat_counts"))
    seed_val = int(payload["seed"])
    raw_seed_bank = payload.get("seed_bank", cfg.get("seed_bank"))
    norm_seed_bank = (
        normalize_anchor_seed_bank(str(raw_seed_bank)) if raw_seed_bank is not None else None
    )
    sig: dict[str, Any] = {
        "seed": seed_val,
        "seed_bank": norm_seed_bank,
        "canonical_seed_bank": _canonical_seed_bank(seed_val, norm_seed_bank),
        "code_commit": str(payload.get("code_commit", "unknown")),
        "anchor_pool": payload.get("anchor_pool", cfg.get("anchor_pool")),
        "num_envs": int(cfg["num_envs"]),
        "num_snakes": int(cfg["num_snakes"]),
        "learner_slots": int(cfg["learner_slots"]),
        "burnin_ticks": int(cfg["burnin_ticks"]),
        "window_ticks": int(cfg["window_ticks"]),
        "arena_radius": round(float(cfg["arena_radius"]), 4),
        "reference_sha256s": ref_shas,
        "reference_temperature": eff_ref_temp,
        "scripted_opponents": scripted_list,
        "opponent_seat_counts": (
            [int(x) for x in raw_seat_counts] if raw_seat_counts is not None else None
        ),
        "seats_per_world": seats_by_opp,
    }
    if cfg.get("obs_layout") is not None:
        sig["obs_layout"] = dict(cfg["obs_layout"])
    return sig


def _canonical_seed_bank(seed: int, raw_seed_bank: Any) -> str | None:
    """Normalize ``seed_bank``, equating ``--anchor-seed-bank dev`` with ``--seed 20261112``."""
    norm_bank = (
        normalize_anchor_seed_bank(str(raw_seed_bank)) if raw_seed_bank is not None else None
    )
    if norm_bank in (None, "dev") and int(seed) == int(DEFAULT_EVAL_SEED):
        return "dev"
    return norm_bank


def _strip_temp_suffix(label: str) -> str:
    match = _TEMP_SUFFIX_RE.match(str(label))
    return match.group("base") if match is not None else str(label)


def _cand_richness(entry: Mapping[str, Any]) -> tuple[int, int]:
    has_tel = int(isinstance(entry.get("telemetry"), Mapping))
    pw = entry.get("per_world")
    has_wam = int(isinstance(pw, Mapping) and pw.get("window_arena_mass") is not None)
    return (has_tel, has_wam)


def combine_anchor_results(
    out_dir: Path | str,
    result_sources: Sequence[Path | str],
    *,
    headline_metric: str | None = None,
    bootstrap_samples: int | None = None,
    allow_aborted: bool = False,
) -> dict[str, Any]:
    """Validate and combine multiple compatible anchor evaluation sessions into ``out_dir``."""
    if not result_sources:
        raise ValueError("combine_anchor_results requires at least one result directory or file")

    out_path = Path(out_dir).expanduser().resolve()
    out_json_path = out_path / "eval_result.json"
    out_md_path = out_path / "summary.md"
    for dst in (out_json_path, out_md_path):
        if artifact_or_sidecar_exists(dst):
            raise FileExistsError(f"Refusing to overwrite existing output artifact: {dst}")

    resolved_files: list[Path] = [resolve_anchor_result_json(src) for src in result_sources]
    loaded_sessions: list[tuple[Path, dict[str, Any], dict[str, Any]]] = []
    for json_file in resolved_files:
        payload = json.loads(json_file.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"{json_file}: expected JSON object, got {type(payload)!r}")
        if bool(payload.get("aborted", False)) and not allow_aborted:
            raise ValueError(
                f"{json_file}: session has aborted=True; resume/complete the session first or "
                "pass --allow-aborted to combine partial completed entries."
            )
        sig = _extract_session_signature(payload, src_label=str(json_file))
        loaded_sessions.append((json_file, payload, sig))

    ref_file, ref_payload, ref_sig = loaded_sessions[0]
    compare_keys = (
        "seed",
        "anchor_pool",
        "num_envs",
        "num_snakes",
        "learner_slots",
        "burnin_ticks",
        "window_ticks",
        "arena_radius",
        "reference_sha256s",
        "reference_temperature",
        "scripted_opponents",
        "opponent_seat_counts",
        "seats_per_world",
    )
    for cur_file, _, cur_sig in loaded_sessions[1:]:
        mismatches: list[str] = []
        for k in compare_keys:
            if cur_sig[k] != ref_sig[k]:
                mismatches.append(f"{k}: {cur_sig[k]!r} != {ref_sig[k]!r}")
        if cur_sig["canonical_seed_bank"] != ref_sig["canonical_seed_bank"]:
            mismatches.append(
                f"seed_bank: {cur_sig['seed_bank']!r} != {ref_sig['seed_bank']!r}"
            )
        if (
            "obs_layout" in ref_sig
            and "obs_layout" in cur_sig
            and cur_sig["obs_layout"] != ref_sig["obs_layout"]
        ):
            mismatches.append("obs_layout differs")
        if mismatches:
            raise ValueError(
                f"Incompatible anchor evaluation settings between {ref_file} and {cur_file}: "
                + "; ".join(mismatches)
            )

    commits_seen: list[str] = []
    for _, _, sess_sig in loaded_sessions:
        c_str = str(sess_sig["code_commit"])
        if c_str not in commits_seen:
            commits_seen.append(c_str)
    warnings_list: list[str] = []
    if len(commits_seen) > 1:
        commit_details = ", ".join(
            f"{f_path.name}={s_sig['code_commit']}" for f_path, _, s_sig in loaded_sessions
        )
        warn_msg = (
            "WARNING [V3_PPO_ANCHOR_COMBINE_COMMIT_MISMATCH]: "
            f"sessions have differing code_commit values ({commit_details})"
        )
        warnings_list.append(warn_msg)
        print(warn_msg, file=sys.stderr, flush=True)

    if headline_metric is not None:
        eff_headline = normalize_anchor_headline_metric(headline_metric)
    else:
        sess_headlines = {
            normalize_anchor_headline_metric(
                str(
                    p.get(
                        "headline_metric", p.get("eval_config", {}).get("headline_metric", "window")
                    )
                )
            )
            for _, p, _ in loaded_sessions
        }
        eff_headline = (
            next(iter(sess_headlines))
            if len(sess_headlines) == 1
            else DEFAULT_ANCHOR_HEADLINE_METRIC
        )

    eff_bootstrap = (
        int(bootstrap_samples)
        if bootstrap_samples is not None
        else int(ref_payload.get("bootstrap_samples", DEFAULT_BOOTSTRAP_SAMPLES))
    )
    if eff_bootstrap < 0:
        raise ValueError(f"bootstrap_samples must be >= 0, got {eff_bootstrap}")

    num_envs = int(ref_sig["num_envs"])
    num_snakes = int(ref_sig["num_snakes"])
    learner_slots = int(ref_sig["learner_slots"])
    seed = int(ref_sig["seed"])
    eff_ref_temp = float(ref_sig["reference_temperature"])

    entries_by_key: dict[tuple[str, float], dict[str, Any]] = {}
    ordered_keys: list[tuple[str, float]] = []
    base_label_by_sha: dict[str, str] = {}
    policies_by_sha: dict[str, dict[str, Any]] = {}
    source_sessions_meta: list[dict[str, Any]] = []
    total_wall = 0.0
    devices_seen: list[str] = []

    for json_file, payload, _ in loaded_sessions:
        sess_greedy = bool(payload.get("greedy", False))
        sess_wall = float(payload.get("wall_seconds", 0.0))
        total_wall += sess_wall
        dev_str = str(payload.get("device", "unknown"))
        if dev_str not in devices_seen:
            devices_seen.append(dev_str)

        for pol_doc in payload.get("policies", ()):
            if isinstance(pol_doc, Mapping) and "checkpoint_sha256" in pol_doc:
                p_sha = str(pol_doc["checkpoint_sha256"])
                if p_sha not in policies_by_sha:
                    policies_by_sha[p_sha] = copy.deepcopy(dict(pol_doc))

        sess_cands = payload["candidates"]
        source_sessions_meta.append(
            {
                "result_json": str(json_file),
                "result_sha256": sha256_file(json_file),
                "code_commit": str(payload.get("code_commit", "unknown")),
                "device": dev_str,
                "num_candidates_completed": len(sess_cands),
                "wall_seconds": round(sess_wall, 4),
            }
        )

        for raw_cand in sess_cands:
            if not isinstance(raw_cand, Mapping):
                raise ValueError(f"{json_file}: candidate entry must be a dict")
            c_sha = str(raw_cand["checkpoint_sha256"])
            eff_cand_t = (
                0.0
                if sess_greedy
                else validate_anchor_temperature(
                    raw_cand.get("temperature", 1.0),
                    field_name="candidate.temperature",
                )
            )
            pw = raw_cand.get("per_world")
            if isinstance(pw, Mapping):
                for pw_key in ("survived_length_sum", "final_candidate_mass"):
                    arr = pw.get(pw_key)
                    if isinstance(arr, Sequence) and len(arr) != num_envs:
                        raise ValueError(
                            f"{json_file}: candidate {raw_cand.get('label')!r} per_world.{pw_key} "
                            f"length {len(arr)} != num_envs={num_envs}"
                        )

            cand_copy = copy.deepcopy(dict(raw_cand))
            cand_copy["temperature"] = eff_cand_t
            cand_copy["reference_temperature"] = eff_ref_temp
            if c_sha not in base_label_by_sha:
                base_label_by_sha[c_sha] = _strip_temp_suffix(
                    str(cand_copy.get("label", c_sha[:12]))
                )
            if c_sha not in policies_by_sha and isinstance(cand_copy.get("policy"), Mapping):
                policies_by_sha[c_sha] = copy.deepcopy(dict(cand_copy["policy"]))

            entry_key = (c_sha, eff_cand_t)
            if entry_key in entries_by_key:
                prev_entry = entries_by_key[entry_key]
                if cand_copy.get("metrics") != prev_entry.get("metrics"):
                    raise ValueError(
                        f"Duplicate candidate entry ({c_sha[:12]}, T={eff_cand_t}) in {json_file} "
                        "has conflicting metrics vs earlier session"
                    )
                if _cand_richness(cand_copy) > _cand_richness(prev_entry):
                    entries_by_key[entry_key] = cand_copy
            else:
                entries_by_key[entry_key] = cand_copy
                ordered_keys.append(entry_key)

    # Disambiguate base labels if two distinct checkpoints share the same short label.
    label_counts: dict[str, int] = {}
    for b_lbl in base_label_by_sha.values():
        label_counts[b_lbl] = label_counts.get(b_lbl, 0) + 1
    unique_base_by_sha: dict[str, str] = {
        sha: (f"{b_lbl}:{sha[:8]}" if label_counts[b_lbl] > 1 else b_lbl)
        for sha, b_lbl in base_label_by_sha.items()
    }

    distinct_temps: list[float] = []
    for _, t_val in ordered_keys:
        if t_val not in distinct_temps:
            distinct_temps.append(t_val)
    multi_temp = len(distinct_temps) > 1
    all_sessions_greedy = all(bool(p.get("greedy", False)) for _, p, _ in loaded_sessions)

    cand_results: list[dict[str, Any]] = []
    results_by_sha256: dict[str, dict[str, Any]] = {}
    results_by_sha256_and_temp: dict[str, dict[str, dict[str, Any]]] = {}

    for idx, (c_sha, eff_cand_t) in enumerate(ordered_keys):
        entry = entries_by_key[(c_sha, eff_cand_t)]
        base_lbl = unique_base_by_sha[c_sha]
        t_str = format_anchor_temperature(eff_cand_t)
        entry["label"] = f"{base_lbl}@T={t_str}" if multi_temp else base_lbl
        entry["candidate_index"] = idx
        cand_results.append(entry)
        if c_sha not in results_by_sha256:
            results_by_sha256[c_sha] = entry
        results_by_sha256_and_temp.setdefault(c_sha, {})[t_str] = entry

    primary_key = (
        "window_arena_mass_share" if eff_headline == "window" else "final_arena_mass_share"
    )
    secondary_key = (
        "final_arena_mass_share" if eff_headline == "window" else "window_arena_mass_share"
    )
    standings = sorted(
        cand_results,
        key=lambda c: (
            float(c["metrics"][primary_key]),
            float(c["metrics"][secondary_key]),
            float(c["metrics"]["time_averaged_length"]),
            float(c["metrics"]["kill_death_ratio"]),
        ),
        reverse=True,
    )
    ranked_standings = [
        {
            "rank": rank_idx + 1,
            "label": row["label"],
            "checkpoint_sha256": row["checkpoint_sha256"],
            "temperature": row["temperature"],
            "reference_temperature": row["reference_temperature"],
            "net_size": row["net_size"],
            "updates_completed": row["updates_completed"],
            "agent_steps_collected": row["agent_steps_collected"],
            "window_arena_mass_share": row["metrics"]["window_arena_mass_share"],
            "window_arena_mass_share_ci95": row["metrics"]["window_arena_mass_share_ci95"],
            "final_arena_mass_share": row["metrics"]["final_arena_mass_share"],
            "final_arena_mass_share_ci95": row["metrics"]["final_arena_mass_share_ci95"],
            "time_averaged_length": row["metrics"]["time_averaged_length"],
            "time_averaged_length_ci95": row["metrics"]["time_averaged_length_ci95"],
            "alive_at_end": row["metrics"]["alive_at_end"],
            "candidate_seats_total": row["metrics"]["candidate_seats_total"],
            "alive_at_end_rate": row["metrics"]["alive_at_end_rate"],
            "alive_at_end_rate_ci95": row["metrics"]["alive_at_end_rate_ci95"],
            "alive_at_end_length": row["metrics"]["alive_at_end_length"],
            "alive_at_end_length_ci95": row["metrics"]["alive_at_end_length_ci95"],
            "deaths": row["metrics"]["deaths"],
            "deaths_per_1k_agent_steps": row["metrics"]["deaths_per_1k_agent_steps"],
            "deaths_per_1k_ci95": row["metrics"]["deaths_per_1k_ci95"],
            "deaths_by_opponent": row["metrics"]["deaths_by_opponent"],
            "deaths_by_opponent_per_1k_agent_steps": row["metrics"][
                "deaths_by_opponent_per_1k_agent_steps"
            ],
            "deaths_by_opponent_per_1k_ci95": row["metrics"]["deaths_by_opponent_per_1k_ci95"],
            "kills": row["metrics"]["kills"],
            "kills_per_1k_agent_steps": row["metrics"]["kills_per_1k_agent_steps"],
            "kills_per_1k_ci95": row["metrics"]["kills_per_1k_ci95"],
            "kill_death_ratio": row["metrics"]["kill_death_ratio"],
            "kill_death_ratio_ci95": row["metrics"]["kill_death_ratio_ci95"],
            "kill_death_ratio_kills": row["metrics"]["kill_death_ratio_kills"],
            "kill_death_ratio_deaths": row["metrics"]["kill_death_ratio_deaths"],
        }
        for rank_idx, row in enumerate(standings)
    ]

    pairwise_comparisons = _compute_pairwise_anchor_comparisons(
        standings,
        headline_metric=eff_headline,
        seed=seed,
        bootstrap_samples=eff_bootstrap,
        learner_slots=learner_slots,
        num_snakes=num_snakes,
    )

    ref_cfg = dict(ref_payload["eval_config"])
    combined_policies = []
    for p_idx, (p_sha, p_doc) in enumerate(policies_by_sha.items()):
        p_copy = dict(p_doc)
        p_copy["policy_index"] = p_idx
        p_copy["label"] = unique_base_by_sha.get(p_sha, p_copy.get("label", p_sha[:12]))
        combined_policies.append(p_copy)

    any_telemetry = any(isinstance(c.get("telemetry"), Mapping) for c in cand_results)
    combined_payload: dict[str, Any] = {
        "schema": V3_ANCHOR_EVAL_SCHEMA,
        "namespace": V3_PPO_NAMESPACE,
        "mode": "anchor",
        "combined": True,
        "num_source_sessions": len(loaded_sessions),
        "source_sessions": source_sessions_meta,
        "code_commit": resolve_code_commit(),
        "device": devices_seen[0] if len(devices_seen) == 1 else ",".join(devices_seen),
        "greedy": bool(all_sessions_greedy and distinct_temps == [0.0] and eff_ref_temp == 0.0),
        "headline_metric": primary_key,
        "telemetry": any_telemetry,
        "temperatures": distinct_temps,
        "reference_temperature": eff_ref_temp,
        "seed": seed,
        "bootstrap_samples": eff_bootstrap,
        "aborted": False,
        "wall_seconds": round(total_wall, 4),
        "eval_config": {
            **ref_cfg,
            "num_candidate_policies": len(unique_base_by_sha),
            "num_candidates_requested": len(cand_results),
            "num_candidates_completed": len(cand_results),
            "num_candidates_reused": 0,
            "num_candidates_computed": len(cand_results),
            "temperatures": distinct_temps,
            "reference_temperature": eff_ref_temp,
            "headline_metric": primary_key,
            "telemetry": any_telemetry,
        },
        "reference_pool": copy.deepcopy(dict(ref_payload["reference_pool"])),
        "policies": combined_policies,
        "candidates": cand_results,
        "results_by_sha256": results_by_sha256,
        "results_by_sha256_and_temperature": results_by_sha256_and_temp,
        "standings": ranked_standings,
        "pairwise_comparisons": pairwise_comparisons,
    }
    if ref_sig.get("anchor_pool") is not None:
        combined_payload["anchor_pool"] = ref_sig["anchor_pool"]
    explicit_banks = [
        str(s_sig["seed_bank"])
        for _, _, s_sig in loaded_sessions
        if s_sig.get("seed_bank") is not None
    ]
    if explicit_banks:
        combined_payload["seed_bank"] = explicit_banks[0]
        combined_payload["eval_config"]["seed_bank"] = explicit_banks[0]
    if warnings_list:
        combined_payload["warnings"] = list(warnings_list)

    out_path.mkdir(parents=True, exist_ok=True)
    json_sha = write_create_only_json(out_json_path, combined_payload)
    md_text = format_anchor_markdown(combined_payload)
    md_sha = write_create_only_artifact(out_md_path, md_text.encode("utf-8"))

    summary_out: dict[str, Any] = {
        "out_dir": str(out_path),
        "eval_result_json": str(out_json_path),
        "eval_result_sha256": json_sha,
        "summary_md": str(out_md_path),
        "summary_md_sha256": md_sha,
        "num_source_sessions": len(loaded_sessions),
        "num_entries": len(cand_results),
        "num_pairs": len(pairwise_comparisons),
        "headline_metric": primary_key,
        "seed": seed,
        "num_envs": num_envs,
    }
    if warnings_list:
        summary_out["warnings"] = list(warnings_list)
    return summary_out


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for ``python -m research.v3_ppo.anchor_combine``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "out_dir",
        metavar="OUT_DIR",
        type=Path,
        help="Target directory for create-only combined summary.md and eval_result.json.",
    )
    parser.add_argument(
        "result_dirs",
        metavar="RESULT_DIR",
        nargs="+",
        type=Path,
        help="Session, output, exports directories or eval_result.json files to combine.",
    )
    parser.add_argument(
        "--headline-metric",
        choices=("window", "final"),
        default=None,
        help="Optional override for headline metric and sort key (default: session or window).",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=None,
        help="Optional override for paired world-bootstrap resamples (default: session or 2000).",
    )
    parser.add_argument(
        "--allow-aborted",
        action="store_true",
        help="Allow combining completed entries from sessions marked aborted=True.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m research.v3_ppo.anchor_combine``."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    info = combine_anchor_results(
        args.out_dir,
        args.result_dirs,
        headline_metric=args.headline_metric,
        bootstrap_samples=args.bootstrap_samples,
        allow_aborted=bool(args.allow_aborted),
    )
    print(json.dumps(info, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
