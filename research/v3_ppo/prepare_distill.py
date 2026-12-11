"""``prepare --mode distill`` helpers: teacher/student-init staging and the VRAM add-on.

A distill packet is a train packet (same sizing, wall guard, export caps, prior continuation,
historical pool and job loop) plus: the teacher (and optional student init) staged losslessly
with value heads as single-policy eval bundles, verified-ledger entries ``distill_teacher`` /
``distill_student_init``, the ``V3_PPO_DISTILL_JSON`` env var, and a VRAM check that adds the
frozen teacher. Mac-side only; not shipped to Colab.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from research.v3_ppo.arena_eval import (
    V3_EVAL_POLICY_BUNDLE_SCHEMA,
    extract_eval_policy_bundle_record,
    pack_eval_policy_bundle_records,
)
from research.v3_ppo.config import GPU_VRAM_BUDGET_BYTES, ObsLayout, V3PPOConfig
from research.v3_ppo.distill import (
    DISTILL_STUDENT_INIT_BUNDLE_RELPATH,
    DISTILL_TEACHER_BUNDLE_RELPATH,
    DistillConfig,
    estimate_distill_extra_memory_bytes,
    parse_distill_json,
)
from research.v3_ppo.exports import write_create_only_artifact
from research.v3_ppo.prepare_options import PreparePacketOptions

DISTILL_MODE = "distill"


def is_train_like_mode(mode: str) -> bool:
    """Return ``True`` for modes that run the training job loop (``train``, ``distill``)."""
    return mode in ("train", DISTILL_MODE)


def _pack_single_policy(path: Path, relpath: str) -> dict[str, Any]:
    """Validate ``path`` and pack it (value head kept) into one-policy bundle bytes."""
    rec = extract_eval_policy_bundle_record(Path(path), weights_only=False)
    bundle_bytes, summary = pack_eval_policy_bundle_records([rec])
    return {
        "relpath": relpath,
        "src_path": str(Path(path).resolve()),
        "src_sha256": rec.source_checkpoint_sha256,
        "net_size": rec.net_size,
        "obs_layout": dict(rec.obs_layout),
        "game_config": dict(rec.game_config),
        "updates_completed": int(rec.counters["updates_completed"]),
        "bundle_bytes": bundle_bytes,
        "bundle_summary": summary,
    }


def resolve_distill_spec(opts: PreparePacketOptions) -> dict[str, Any] | None:
    """Validate the distill options and pack the teacher / student-init bundles in memory.

    Args:
        opts: Packet options.

    Returns:
        ``None`` for non-distill packets, else ``{"config", "teacher", "student_init"}``.

    Raises:
        ValueError: Distill options outside ``--mode distill``, a missing teacher, a student
            init combined with a prior continuation, or mismatched game configs.
    """
    has_opts = (
        opts.distill_teacher is not None
        or opts.distill_student_init is not None
        or opts.distill_json is not None
    )
    if opts.mode != DISTILL_MODE:
        if has_opts:
            raise ValueError(
                f"--distill-* options are only supported with --mode distill, got {opts.mode}"
            )
        return None
    if opts.distill_teacher is None:
        raise ValueError("--mode distill requires --distill-teacher <checkpoint>")
    if opts.distill_student_init is not None and opts.prior_output_dir is not None:
        raise ValueError(
            "--distill-student-init cannot be combined with --prior-output-dir "
            "(a continuation already carries the student weights)"
        )
    distill_cfg = parse_distill_json(opts.distill_json)
    teacher = _pack_single_policy(Path(opts.distill_teacher), DISTILL_TEACHER_BUNDLE_RELPATH)
    student_init = (
        _pack_single_policy(Path(opts.distill_student_init), DISTILL_STUDENT_INIT_BUNDLE_RELPATH)
        if opts.distill_student_init is not None
        else None
    )
    if student_init is not None and student_init["game_config"] != teacher["game_config"]:
        raise ValueError("--distill-student-init and --distill-teacher game_config differ")
    return {"config": distill_cfg, "teacher": teacher, "student_init": student_init}


def distill_staged_bytes(spec: dict[str, Any] | None) -> int:
    """Total staged bundle bytes of ``spec`` (0 without one)."""
    if spec is None:
        return 0
    parts = [spec["teacher"], spec["student_init"]]
    return sum(len(p["bundle_bytes"]) for p in parts if p is not None)


def check_distill_train_config(
    spec: dict[str, Any],
    cfg: V3PPOConfig,
    *,
    gpu: str,
    memory_estimate: dict[str, Any],
) -> dict[str, Any]:
    """Check the teacher fits the student's game and the GPU; return the extended estimate.

    Args:
        spec: :func:`resolve_distill_spec` result.
        cfg: Resolved student training config.
        gpu: Normalised GPU name.
        memory_estimate: ``validate_memory_budget`` result for ``cfg`` alone.

    Returns:
        ``memory_estimate`` plus ``distill_*`` byte fields and the updated peak.

    Raises:
        ValueError: Game config, student net size, or VRAM budget mismatch.
    """
    teacher = spec["teacher"]
    if teacher["game_config"] != cfg.game_config.to_dict():
        raise ValueError("--distill-teacher game_config differs from the training config")
    init = spec["student_init"]
    if init is not None and init["net_size"] != cfg.net_size:
        raise ValueError(
            f"--distill-student-init is net {init['net_size']!r}, student is {cfg.net_size!r}"
        )
    distill_cfg: DistillConfig = spec["config"]
    extra = estimate_distill_extra_memory_bytes(
        cfg,
        teacher_net_size=str(teacher["net_size"]),
        teacher_obs_layout=ObsLayout.from_dict(teacher["obs_layout"]),
        distill_cfg=distill_cfg,
    )
    peak = int(memory_estimate["estimated_peak_bytes"]) + int(extra["distill_extra_bytes"])
    budget = int(GPU_VRAM_BUDGET_BYTES[gpu])
    if peak > budget:
        raise ValueError(
            f"Refusing distill packet: estimated peak {peak / 1e9:.3f} GB (training "
            f"{int(memory_estimate['estimated_peak_bytes']) / 1e9:.3f} GB + teacher "
            f"{int(extra['distill_extra_bytes']) / 1e9:.3f} GB) exceeds the {gpu} budget "
            f"{budget / 1e9:.3f} GB; lower --num-envs or rollout_len"
        )
    out = dict(memory_estimate)
    out.update(extra)
    out["distill_teacher_net_size"] = str(teacher["net_size"])
    out["estimated_peak_bytes"] = peak
    out["estimated_peak_gb"] = round(peak / 1.0e9, 3)
    out["estimated_peak_gib"] = round(peak / float(1024**3), 3)
    out["headroom_bytes"] = int(budget - peak)
    out["fits_gpu_budget"] = True
    return out


def distill_env(spec: dict[str, Any]) -> dict[str, str]:
    """Return the job env added by a distill packet."""
    return {"V3_PPO_DISTILL_JSON": json.dumps(spec["config"].to_dict(), sort_keys=True)}


def stage_distill_inputs(
    spec: dict[str, Any],
    pkt_inputs_dir: Path,
    inputs_list: list[dict[str, str]],
    ledger: dict[str, Any],
) -> None:
    """Write the teacher / student-init bundles and record them in the inputs and ledger."""
    for key, part in (
        ("distill_teacher", spec["teacher"]),
        ("distill_student_init", spec["student_init"]),
    ):
        if part is None:
            continue
        rel = str(part["relpath"])
        dst = pkt_inputs_dir / rel
        sha = write_create_only_artifact(dst, part["bundle_bytes"])
        size = int(dst.stat().st_size)
        inputs_list.append({"path": str(dst), "dest": rel, "sha256": sha})
        ledger[key] = {
            "schema": V3_EVAL_POLICY_BUNDLE_SCHEMA,
            "relpath": rel,
            "sha256": sha,
            "size_bytes": size,
            "policy_sha256": str(part["bundle_summary"]["policies"][0]["policy_sha256"]),
            "source_checkpoint_path": str(part["src_path"]),
            "source_checkpoint_sha256": str(part["src_sha256"]),
            "net_size": str(part["net_size"]),
            "updates_completed": int(part["updates_completed"]),
        }
        ledger["verified_units"].append(
            {"unit_id": key, "relpath": rel, "sha256": sha, "size_bytes": size}
        )
    ledger["distill_config"] = spec["config"].to_dict()


def distill_summary(spec: dict[str, Any]) -> dict[str, Any]:
    """Return the ``distill`` block of the printed packet summary."""
    out: dict[str, Any] = {"config": spec["config"].to_dict()}
    for key, part in (("teacher", spec["teacher"]), ("student_init", spec["student_init"])):
        if part is None:
            continue
        out[key] = {
            "source_checkpoint_path": part["src_path"],
            "source_checkpoint_sha256": part["src_sha256"],
            "net_size": part["net_size"],
            "updates_completed": part["updates_completed"],
            "bundle_size_bytes": len(part["bundle_bytes"]),
        }
    return out
